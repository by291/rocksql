// =============================================================================
// tests/integration/json_table_test.cpp — PG 17/18 JSON_TABLE Integration Tests
// =============================================================================
//
// End-to-end integration tests verifying PostgreSQL 17/18 `JSON_TABLE`:
//   - All 5 column kinds (`FOR ORDINALITY`, `REGULAR`, `FORMATTED`, `EXISTS`,
//     recursive `NESTED [PATH]`)
//   - Sibling `NESTED` `UNION` + parent `LEFT OUTER` preservation + ordinality
//     reset/NULL rules
//   - Top-level vs column-level `ON ERROR` isolation, SQL `NULL` context, lazy
//     `DEFAULT (1/0)`, volatile `DEFAULT nextval`, and sound column pruning
//   - Implicit/explicit `LATERAL`, `LEFT`/`RIGHT`/`FULL` joins, multi-level
//     outer correlation, `$n` prepared params, `SET TimeZone`, `UPDATE ... FROM`,
//     CTE self-join inlining, `CREATE VIEW` restart persistence, `EXPLAIN`,
//     and multi-batch streaming (`> 2048` rows) + `LIMIT`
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

class JsonTableTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_json_table_" + std::string(info->name()) + "_" +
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

TEST_F(JsonTableTest, AllFiveColumnKindsFormattingPassingAndDefaultPaths) {
  Session s(db_.get());

  // Exercises ORDINALITY, REGULAR (explicit + omitted + special-char default
  // path), FORMATTED (wrappers, quotes, EMPTY ARRAY/OBJECT), EXISTS (bool,
  // int4, int8, text, ON ERROR), PASSING (scalar + FORMAT JSON), and aliases.
  auto res = ExecOk(
      s,
      "SELECT rn, id, \"my \"\"k\"\"\", tag_txt, tags_arr, has_tags_b, "
      "       has_tags_i, has_tags_t, over_min "
      "FROM JSON_TABLE("
      "  '["
      "    {\"id\":10,\"my \\\"k\\\"\":\"alpha\",\"tag\":\"hi\","
      "     \"tags\":[\"x\",\"y\"],\"price\":25},"
      "    {\"id\":20,\"my \\\"k\\\"\":\"beta\",\"tag\":\"lo\",\"price\":5}"
      "  ]'::jsonb, "
      "  '$[*]' PASSING 10 AS min_p "
      "  COLUMNS ("
      "    rn FOR ORDINALITY, "
      "    id INT, "
      "    \"my \"\"k\"\"\" TEXT, "
      "    tag_txt TEXT FORMAT JSON PATH '$.tag' WITHOUT WRAPPER OMIT QUOTES, "
      "    tags_arr JSONB FORMAT JSON PATH '$.tags[*]' "
      "      WITH UNCONDITIONAL WRAPPER EMPTY ARRAY ON EMPTY, "
      "    has_tags_b BOOLEAN EXISTS PATH '$.tags', "
      "    has_tags_i INT EXISTS PATH '$.tags', "
      "    has_tags_t TEXT EXISTS PATH '$.tags', "
      "    over_min INT8 EXISTS PATH '$ ? (@.price > $min_p)'"
      "  )"
      ") AS jt");

  ASSERT_EQ(res.rows.size(), 2u);
  EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(res.rows[0][1].GetInt4(), 10);
  EXPECT_EQ(res.rows[0][2].GetText(), "alpha");
  EXPECT_EQ(res.rows[0][3].GetText(), "hi");
  EXPECT_EQ(res.rows[0][4].ToPgText(), "[\"x\", \"y\"]");
  EXPECT_TRUE(res.rows[0][5].GetBool());
  EXPECT_EQ(res.rows[0][6].GetInt4(), 1);
  EXPECT_EQ(res.rows[0][7].GetText(), "t");
  EXPECT_EQ(res.rows[0][8].GetInt8(), 1);

  EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(res.rows[1][1].GetInt4(), 20);
  EXPECT_EQ(res.rows[1][2].GetText(), "beta");
  EXPECT_EQ(res.rows[1][3].GetText(), "lo");
  EXPECT_EQ(res.rows[1][4].ToPgText(), "[]");
  EXPECT_FALSE(res.rows[1][5].GetBool());
  EXPECT_EQ(res.rows[1][6].GetInt4(), 0);
  EXPECT_EQ(res.rows[1][7].GetText(), "f");
  EXPECT_EQ(res.rows[1][8].GetInt8(), 0);

  // EXISTS column ON ERROR behaviors: TRUE / UNKNOWN / ERROR.
  auto ex_beh =
      ExecOk(s,
             "SELECT e_t, e_u FROM JSON_TABLE("
             "  '{\"a\":1}'::jsonb, '$' COLUMNS ("
             "    e_t BOOLEAN EXISTS PATH 'strict $.missing' TRUE ON ERROR, "
             "    e_u BOOLEAN EXISTS PATH 'strict $.missing' UNKNOWN ON ERROR"
             "  ))");
  ASSERT_EQ(ex_beh.rows.size(), 1u);
  EXPECT_TRUE(ex_beh.rows[0][0].GetBool());
  EXPECT_TRUE(ex_beh.rows[0][1].IsNull());

  ExpectError(s,
              "SELECT * FROM JSON_TABLE("
              "  '{\"a\":1}'::jsonb, '$' COLUMNS ("
              "    e BOOLEAN EXISTS PATH 'strict $.missing' ERROR ON ERROR"
              "  ))",
              SqlState::SQL_JSON_MEMBER_NOT_FOUND);
}

TEST_F(JsonTableTest, NestedSiblingUnionLeftOuterAndOrdinality) {
  Session s(db_.get());

  // 3 orders:
  //   Order 1: sibling A has 2 items, sibling B has 3 notes -> 2 + 3 = 5 rows!
  //   Order 2: sibling A has 2 items, sibling B has 0 notes -> 2 rows!
  //   Order 3: sibling A has 0 items, sibling B has 0 notes -> 1 parent row
  //            with all child columns (including ordinality) NULL!
  auto res =
      ExecOk(s,
             "SELECT o_rn, oid, a_rn, sku, b_rn, note "
             "FROM JSON_TABLE("
             "  '["
             "    {\"oid\":1, \"items\":[{\"sku\":\"s1\"},{\"sku\":\"s2\"}], "
             "     \"notes\":[\"n1\",\"n2\",\"n3\"]},"
             "    {\"oid\":2, \"items\":[{\"sku\":\"s3\"},{\"sku\":\"s4\"}], "
             "     \"notes\":[]},"
             "    {\"oid\":3, \"items\":[], \"notes\":[]}"
             "  ]'::jsonb, "
             "  '$[*]' COLUMNS ("
             "    o_rn FOR ORDINALITY, "
             "    oid INT PATH '$.oid', "
             "    NESTED PATH '$.items[*]' COLUMNS ("
             "      a_rn FOR ORDINALITY, "
             "      sku TEXT PATH '$.sku'"
             "    ), "
             "    NESTED PATH '$.notes[*]' COLUMNS ("
             "      b_rn FOR ORDINALITY, "
             "      note TEXT PATH '$'"
             "    )"
             "  )"
             ")");

  ASSERT_EQ(res.rows.size(), 8u);

  // Order 1: A rows (2)
  EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(res.rows[0][1].GetInt4(), 1);
  EXPECT_EQ(res.rows[0][2].GetInt4(), 1);
  EXPECT_EQ(res.rows[0][3].GetText(), "s1");
  EXPECT_TRUE(res.rows[0][4].IsNull());
  EXPECT_TRUE(res.rows[0][5].IsNull());

  EXPECT_EQ(res.rows[1][0].GetInt4(), 1);
  EXPECT_EQ(res.rows[1][2].GetInt4(), 2);
  EXPECT_EQ(res.rows[1][3].GetText(), "s2");
  EXPECT_TRUE(res.rows[1][4].IsNull());
  EXPECT_TRUE(res.rows[1][5].IsNull());

  // Order 1: B rows (3)
  EXPECT_EQ(res.rows[2][0].GetInt4(), 1);
  EXPECT_TRUE(res.rows[2][2].IsNull());
  EXPECT_TRUE(res.rows[2][3].IsNull());
  EXPECT_EQ(res.rows[2][4].GetInt4(), 1);
  EXPECT_EQ(res.rows[2][5].GetText(), "n1");

  EXPECT_EQ(res.rows[4][0].GetInt4(), 1);
  EXPECT_EQ(res.rows[4][4].GetInt4(), 3);
  EXPECT_EQ(res.rows[4][5].GetText(), "n3");

  // Order 2: A rows only (2 rows, no blank row for empty B; a_rn resets to 1!)
  EXPECT_EQ(res.rows[5][0].GetInt4(), 2);
  EXPECT_EQ(res.rows[5][1].GetInt4(), 2);
  EXPECT_EQ(res.rows[5][2].GetInt4(), 1);
  EXPECT_EQ(res.rows[5][3].GetText(), "s3");
  EXPECT_TRUE(res.rows[5][4].IsNull());

  EXPECT_EQ(res.rows[6][0].GetInt4(), 2);
  EXPECT_EQ(res.rows[6][2].GetInt4(), 2);
  EXPECT_EQ(res.rows[6][3].GetText(), "s4");
  EXPECT_TRUE(res.rows[6][4].IsNull());

  // Order 3: 1 parent fallback row with all nested cols NULL.
  EXPECT_EQ(res.rows[7][0].GetInt4(), 3);
  EXPECT_EQ(res.rows[7][1].GetInt4(), 3);
  EXPECT_TRUE(res.rows[7][2].IsNull());
  EXPECT_TRUE(res.rows[7][3].IsNull());
  EXPECT_TRUE(res.rows[7][4].IsNull());
  EXPECT_TRUE(res.rows[7][5].IsNull());
}

TEST_F(JsonTableTest, ErrorIsolationLazyDefaultsVolatileAndSoundPruning) {
  Session s(db_.get());

  // 1. SQL NULL context -> 0 rows even with ERROR ON ERROR.
  auto null_ctx = ExecOk(s,
                         "SELECT * FROM JSON_TABLE(NULL::jsonb, '$' COLUMNS (a "
                         "INT) ERROR ON ERROR)");
  EXPECT_TRUE(null_ctx.rows.empty());

  // 2. Invalid FORMAT JSON context: default EMPTY -> 0 rows, ERROR -> 22032.
  auto bad_empty = ExecOk(
      s, "SELECT * FROM JSON_TABLE('{bad' FORMAT JSON, '$' COLUMNS (a INT))");
  EXPECT_TRUE(bad_empty.rows.empty());
  ExpectError(
      s,
      "SELECT * FROM JSON_TABLE('{bad' FORMAT JSON, '$' COLUMNS (a INT) "
      "ERROR ON ERROR)",
      SqlState::INVALID_JSON_TEXT);

  // 3. Failing root path & nested path: EMPTY vs ERROR ON ERROR.
  auto root_empty = ExecOk(
      s,
      "SELECT * FROM JSON_TABLE('{}'::jsonb, 'strict $.x[*]' COLUMNS (a INT))");
  EXPECT_TRUE(root_empty.rows.empty());
  ExpectError(
      s,
      "SELECT * FROM JSON_TABLE('{}'::jsonb, 'strict $.x[*]' COLUMNS (a INT) "
      "ERROR ON ERROR)",
      SqlState::SQL_JSON_MEMBER_NOT_FOUND);

  auto nested_empty = ExecOk(
      s,
      "SELECT a, b FROM JSON_TABLE('{\"a\":7}'::jsonb, '$' COLUMNS ("
      "  a INT, NESTED PATH 'strict $.missing[*]' COLUMNS (b INT PATH '$')"
      ") EMPTY ON ERROR)");
  ASSERT_EQ(nested_empty.rows.size(), 1u);
  EXPECT_EQ(nested_empty.rows[0][0].GetInt4(), 7);
  EXPECT_TRUE(nested_empty.rows[0][1].IsNull());

  ExpectError(
      s,
      "SELECT a, b FROM JSON_TABLE('{\"a\":7}'::jsonb, '$' COLUMNS ("
      "  a INT, NESTED PATH 'strict $.missing[*]' COLUMNS (b INT PATH '$')"
      ") ERROR ON ERROR)",
      SqlState::SQL_JSON_MEMBER_NOT_FOUND);

  // 4. Top-level EMPTY ON ERROR must NOT swallow column-level ERROR ON ERROR.
  ExpectError(
      s,
      "SELECT * FROM JSON_TABLE('{\"a\":\"not_int\"}'::jsonb, '$' COLUMNS ("
      "  a INT ERROR ON ERROR"
      ") EMPTY ON ERROR)",
      SqlState::INVALID_TEXT_REPRESENTATION);

  // 5. Lazy DEFAULT (1 / 0) ON EMPTY: skipped when matched, raises when empty.
  auto lazy_hit =
      ExecOk(s,
             "SELECT a FROM JSON_TABLE('{\"a\":42}'::jsonb, '$' COLUMNS ("
             "  a INT DEFAULT (1 / 0) ON EMPTY"
             "))");
  ASSERT_EQ(lazy_hit.rows.size(), 1u);
  EXPECT_EQ(lazy_hit.rows[0][0].GetInt4(), 42);

  ExpectError(s,
              "SELECT a FROM JSON_TABLE('{}'::jsonb, '$' COLUMNS ("
              "  a INT DEFAULT (1 / 0) ON EMPTY"
              "))",
              SqlState::DIVISION_BY_ZERO);

  // 6. Sound column pruning: unreferenced column with ERROR ON ERROR or
  //    faulting DEFAULT MUST still run and raise!
  ExpectError(s,
              "SELECT a FROM JSON_TABLE('{\"a\":1,\"b\":\"oops\"}'::jsonb, '$' "
              "COLUMNS (a INT, b INT ERROR ON ERROR))",
              SqlState::INVALID_TEXT_REPRESENTATION);
  ExpectError(s,
              "SELECT a FROM JSON_TABLE('{\"a\":1}'::jsonb, '$' "
              "COLUMNS (a INT, b INT DEFAULT (1 / 0) ON EMPTY))",
              SqlState::DIVISION_BY_ZERO);

  // 7. Volatile DEFAULT `nextval` on parent column across 3 nested child rows
  //    evaluates once per emitted child row (not cached across siblings!).
  ExecOk(s, "CREATE SEQUENCE jt_seq START 100");
  auto vol_res =
      ExecOk(s,
             "SELECT p, c FROM JSON_TABLE("
             "  '{\"items\":[1,2,3]}'::jsonb, '$' COLUMNS ("
             "    p INT8 PATH '$.missing' DEFAULT nextval('jt_seq') ON EMPTY, "
             "    NESTED PATH '$.items[*]' COLUMNS (c INT PATH '$')"
             "  ))");
  ASSERT_EQ(vol_res.rows.size(), 3u);
  EXPECT_EQ(vol_res.rows[0][0].GetInt8(), 100);
  EXPECT_EQ(vol_res.rows[1][0].GetInt8(), 101);
  EXPECT_EQ(vol_res.rows[2][0].GetInt8(), 102);
}

TEST_F(JsonTableTest, ImplicitLateralLeftJoinAndMultiLevelCorrelation) {
  Session s(db_.get());

  ExecOk(s,
         "CREATE TABLE orders (id INT PRIMARY KEY, doc JSONB, fallback INT)");
  ExecOk(s,
         "INSERT INTO orders VALUES "
         "(1, '{\"items\":[{\"v\":10},{\"v\":20}]}'::jsonb, 99), "
         "(2, '{\"items\":[]}'::jsonb, 88), "
         "(3, NULL, 77), "
         "(4, '{\"items\":[{}]}'::jsonb, 66)");

  // 1. Implicit LATERAL comma join + LHS reference in DEFAULT expression.
  auto comma_res = ExecOk(s,
                          "SELECT o.id, jt.v FROM orders o, "
                          "JSON_TABLE(o.doc, '$.items[*]' COLUMNS ("
                          "  v INT PATH '$.v' DEFAULT o.fallback ON EMPTY"
                          ")) AS jt ORDER BY o.id, jt.v");
  ASSERT_EQ(comma_res.rows.size(), 3u);
  EXPECT_EQ(comma_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(comma_res.rows[0][1].GetInt4(), 10);
  EXPECT_EQ(comma_res.rows[1][0].GetInt4(), 1);
  EXPECT_EQ(comma_res.rows[1][1].GetInt4(), 20);
  EXPECT_EQ(comma_res.rows[2][0].GetInt4(), 4);
  EXPECT_EQ(comma_res.rows[2][1].GetInt4(), 66);

  // 2. LEFT JOIN LATERAL preserves empty-array and SQL-NULL LHS rows.
  auto left_res =
      ExecOk(s,
             "SELECT o.id, jt.v FROM orders o "
             "LEFT JOIN LATERAL JSON_TABLE(o.doc, '$.items[*]' COLUMNS ("
             "  v INT PATH '$.v' DEFAULT o.fallback ON EMPTY"
             ")) AS jt ON TRUE ORDER BY o.id, jt.v NULLS FIRST");
  ASSERT_EQ(left_res.rows.size(), 5u);
  EXPECT_EQ(left_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(left_res.rows[0][1].GetInt4(), 10);
  EXPECT_EQ(left_res.rows[1][0].GetInt4(), 1);
  EXPECT_EQ(left_res.rows[1][1].GetInt4(), 20);
  EXPECT_EQ(left_res.rows[2][0].GetInt4(), 2);
  EXPECT_TRUE(left_res.rows[2][1].IsNull());
  EXPECT_EQ(left_res.rows[3][0].GetInt4(), 3);
  EXPECT_TRUE(left_res.rows[3][1].IsNull());
  EXPECT_EQ(left_res.rows[4][0].GetInt4(), 4);
  EXPECT_EQ(left_res.rows[4][1].GetInt4(), 66);

  // 3. RIGHT JOIN / FULL JOIN referencing LHS -> 42P01.
  ExpectError(s,
              "SELECT * FROM orders o RIGHT JOIN "
              "JSON_TABLE(o.doc, '$' COLUMNS (x INT)) AS jt ON TRUE",
              SqlState::UNDEFINED_TABLE);
  ExpectError(s,
              "SELECT * FROM orders o FULL JOIN "
              "JSON_TABLE(o.doc, '$' COLUMNS (x INT)) AS jt ON TRUE",
              SqlState::UNDEFINED_TABLE);

  // 4. Multi-level outer correlation: scalar subquery referencing BOTH outer
  //    `o.fallback` (depth 2) and inner sibling `o2.doc` (depth 1).
  auto multi_res =
      ExecOk(s,
             "SELECT o.id, ("
             "  SELECT SUM(jt.v) FROM orders o2, "
             "  JSON_TABLE(o2.doc, '$.items[*]' PASSING o.fallback AS lim "
             "    COLUMNS (v INT PATH '$.v ? (@ < $lim)' DEFAULT o.id ON EMPTY)"
             "  ) AS jt WHERE o2.id = o.id"
             ") AS tot FROM orders o ORDER BY o.id");
  ASSERT_EQ(multi_res.rows.size(), 4u);
  EXPECT_EQ(multi_res.rows[0][1].GetInt8(), 30);
  EXPECT_TRUE(multi_res.rows[1][1].IsNull());
  EXPECT_TRUE(multi_res.rows[2][1].IsNull());
  EXPECT_EQ(multi_res.rows[3][1].GetInt8(), 4);
}

TEST_F(JsonTableTest, ViewsParamsTimezoneDmlCteExplainAndStreamingLimit) {
  // 1. CREATE VIEW persistence across full Database restart.
  {
    Session s(db_.get());
    ExecOk(s, "CREATE TABLE docs (id INT PRIMARY KEY, payload JSONB)");
    ExecOk(s,
           "INSERT INTO docs VALUES "
           "(1, '{\"user\":\"alice\",\"roles\":[\"admin\",\"dev\"]}'::jsonb), "
           "(2, '{\"user\":\"bob\",\"roles\":[\"viewer\"]}'::jsonb)");
    ExecOk(s,
           "CREATE VIEW user_roles AS "
           "SELECT d.id, jt.usr, jt.rn, jt.role "
           "FROM docs d, JSON_TABLE("
           "  d.payload, '$' COLUMNS ("
           "    usr TEXT PATH '$.user', "
           "    NESTED PATH '$.roles[*]' COLUMNS ("
           "      rn FOR ORDINALITY, "
           "      role TEXT PATH '$'"
           "    )"
           "  )"
           ") AS jt");
  }

  ReopenDb();
  Session s2(db_.get());

  auto view_res =
      ExecOk(s2, "SELECT id, usr, rn, role FROM user_roles ORDER BY id, rn");
  ASSERT_EQ(view_res.rows.size(), 3u);
  EXPECT_EQ(view_res.rows[0][1].GetText(), "alice");
  EXPECT_EQ(view_res.rows[0][2].GetInt4(), 1);
  EXPECT_EQ(view_res.rows[0][3].GetText(), "admin");
  EXPECT_EQ(view_res.rows[1][2].GetInt4(), 2);
  EXPECT_EQ(view_res.rows[1][3].GetText(), "dev");
  EXPECT_EQ(view_res.rows[2][1].GetText(), "bob");
  EXPECT_EQ(view_res.rows[2][3].GetText(), "viewer");

  // 2. Prepared statement with `$1` context (inferred as JSONB OID 3802) and
  //    `$2` PASSING variable (INT4 OID 23).
  {
    auto parse_st = s2.Parse(
        "p_jt",
        "SELECT x FROM JSON_TABLE($1, '$[*] ? (@ > $min)' PASSING $2 AS min "
        "COLUMNS (x INT PATH '$')) AS jt ORDER BY x",
        {0u, 23u});
    ASSERT_TRUE(parse_st.ok()) << parse_st.message();
    auto desc = s2.DescribeStatement("p_jt");
    ASSERT_TRUE(desc.ok()) << desc.status().message();
    ASSERT_EQ(desc.value().param_types.size(), 2u);
    EXPECT_EQ(desc.value().param_types[0].PgOid(), 3802u);

    auto bind_st = s2.BindText("port_jt", "p_jt",
                               {std::optional<std::string>("[1, 5, 10, 20]"),
                                std::optional<std::string>("6")});
    ASSERT_TRUE(bind_st.ok()) << bind_st.message();
    auto exec_res = s2.ExecutePortal("port_jt", 0);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    ASSERT_EQ(exec_res.value().rows.size(), 2u);
    EXPECT_EQ(exec_res.value().rows[0][0].GetInt4(), 10);
    EXPECT_EQ(exec_res.value().rows[1][0].GetInt4(), 20);
    ASSERT_TRUE(s2.CloseStatement("p_jt").ok());
  }

  // 3. SET TimeZone + TIMESTAMPTZ column.
  ExecOk(s2, "SET TimeZone = 'Asia/Tokyo'");
  auto tz_res =
      ExecOk(s2,
             "SELECT to_char(ts, 'YYYY-MM-DD HH24:MI:SS') FROM JSON_TABLE("
             "  '{\"t\":\"2026-01-01T00:00:00Z\"}'::jsonb, '$' COLUMNS ("
             "    ts TIMESTAMPTZ PATH '$.t'"
             "  ))");
  ASSERT_EQ(tz_res.rows.size(), 1u);
  EXPECT_EQ(tz_res.rows[0][0].GetText(), "2026-01-01 09:00:00");
  ExecOk(s2, "RESET TimeZone");

  // 4. UPDATE ... FROM JSON_TABLE(...).
  ExecOk(s2, "CREATE TABLE prices (id INT PRIMARY KEY, price INT)");
  ExecOk(s2, "INSERT INTO prices VALUES (1, 10), (2, 20)");
  ExecOk(
      s2,
      "UPDATE prices SET price = jt.new_p "
      "FROM JSON_TABLE('[{\"id\":1,\"p\":100},{\"id\":2,\"p\":250}]'::jsonb, "
      "'$[*]' COLUMNS (id INT PATH '$.id', new_p INT PATH '$.p')) AS jt "
      "WHERE prices.id = jt.id");
  auto upd_res = ExecOk(s2, "SELECT id, price FROM prices ORDER BY id");
  ASSERT_EQ(upd_res.rows.size(), 2u);
  EXPECT_EQ(upd_res.rows[0][1].GetInt4(), 100);
  EXPECT_EQ(upd_res.rows[1][1].GetInt4(), 250);

  // 5. CTE self-join with JSON_TABLE.
  auto cte_res =
      ExecOk(s2,
             "WITH c AS ("
             "  SELECT v FROM JSON_TABLE('[1,2,3]'::jsonb, '$[*]' "
             "    COLUMNS (v INT PATH '$')) AS jt"
             ") SELECT a.v, b.v FROM c a JOIN c b ON a.v = b.v ORDER BY a.v");
  ASSERT_EQ(cte_res.rows.size(), 3u);
  EXPECT_EQ(cte_res.rows[2][0].GetInt4(), 3);

  // 6. EXPLAIN ANALYZE renders JsonTableScan cleanly.
  auto exp_res =
      ExecOk(s2,
             "EXPLAIN ANALYZE SELECT * FROM JSON_TABLE('[1,2]'::jsonb, '$[*]' "
             "COLUMNS (v INT PATH '$')) AS jt");
  bool saw_jt_scan = false;
  for (const auto& row : exp_res.rows) {
    if (!row.empty() &&
        row[0].GetText().find("JsonTableScan on jt") != std::string::npos) {
      saw_jt_scan = true;
    }
  }
  EXPECT_TRUE(saw_jt_scan);

  // 7. Multi-batch streaming (`> 2048` rows) + early LIMIT.
  auto big_count = ExecOk(
      s2,
      "WITH big AS ("
      "  SELECT JSON_ARRAYAGG(g) AS arr FROM generate_series(1, 3000) AS g"
      ") "
      "SELECT COUNT(*), MIN(jt.v), MAX(jt.v) FROM big, "
      "JSON_TABLE(big.arr, '$[*]' COLUMNS (v INT PATH '$')) AS jt");
  ASSERT_EQ(big_count.rows.size(), 1u);
  EXPECT_EQ(big_count.rows[0][0].GetInt8(), 3000);
  EXPECT_EQ(big_count.rows[0][1].GetInt4(), 1);
  EXPECT_EQ(big_count.rows[0][2].GetInt4(), 3000);

  auto big_lim = ExecOk(
      s2,
      "WITH big AS ("
      "  SELECT JSON_ARRAYAGG(g) AS arr FROM generate_series(1, 3000) AS g"
      ") "
      "SELECT jt.rn, jt.v FROM big, "
      "JSON_TABLE(big.arr, '$[*]' COLUMNS (rn FOR ORDINALITY, v INT PATH '$')) "
      "AS jt LIMIT 5");
  ASSERT_EQ(big_lim.rows.size(), 5u);
  EXPECT_EQ(big_lim.rows[4][0].GetInt4(), 5);
  EXPECT_EQ(big_lim.rows[4][1].GetInt4(), 5);
}

}  // namespace
}  // namespace rocksql
