// =============================================================================
// Integration tests for RockSQL virtual pg_catalog views:
//   - Virtual `pg_catalog` tables (`pg_class`, `pg_namespace`, `pg_attribute`,
//     `pg_type`, `pg_index`, `pg_am`, `pg_attrdef`, `pg_collation`,
//     `pg_constraint`, `pg_inherits`, `pg_tablespace`)
//   - PostgreSQL 18 `psql` metadata queries (`\dt`, `\d <table>` lookup, columns,
//     indexes) with `OPERATOR(pg_catalog.~)` & `COLLATE pg_catalog.default`
//   - Regex operators (`~`, `!~`, `~*`, `!~*`) & safe `2201B` handling
//   - Catalog metadata functions (`pg_get_userbyid`, `pg_table_is_visible`,
//     `format_type`, `pg_get_expr`, `pg_get_indexdef`, `current_schema`,
//     `current_database`, `version`, `array_to_string`)
//   - `::oid` / `::regclass` / `::regtype`, unqualified lookup & shadowing,
//     dynamic catalog reflection, column pruning, EXPLAIN, and write rejections
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

std::unique_ptr<Database> OpenTestDb(const ScopedTempDir& dir) {
  DbConfig cfg;
  cfg.data_dir = dir.path.string();
  cfg.gc_interval_ms = 0;
  return Database::Open(cfg).value();
}

QueryResult MustExecOne(Session* s, std::string_view sql) {
  auto res = s->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\nError: "
                        << (res.ok() ? "" : res.status().message());
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value()[0]);
}

std::string ExplainText(Session* s, std::string_view sql) {
  QueryResult exp = MustExecOne(s, std::string("EXPLAIN ") + std::string(sql));
  std::string out;
  for (const auto& row : exp.rows) {
    out += row[0].GetText() + "\n";
  }
  return out;
}

TEST(PgCatalogTest,
     VirtualCatalogTablesReflectSchemasTypesAttributesAndIndexes) {
  ScopedTempDir dir("rocksql_m4_pg_catalog_tables_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE users ("
                         "  id INT PRIMARY KEY,"
                         "  name TEXT NOT NULL,"
                         "  balance NUMERIC(10, 2),"
                         "  created_on DATE,"
                         "  active BOOLEAN"
                         ");"
                         "CREATE TABLE logs (msg TEXT);"
                         "CREATE TABLE plain (x INT);"
                         "CREATE UNIQUE INDEX idx_users_name ON users (name);"
                         "CREATE INDEX idx_logs_msg_desc ON logs (msg DESC);")
                  .ok());

  // 1. pg_namespace contains pg_catalog (11) and public (2200).
  QueryResult ns = MustExecOne(s.get(),
                               "SELECT oid, nspname, nspowner FROM "
                               "pg_catalog.pg_namespace ORDER BY oid");
  ASSERT_EQ(ns.rows.size(), 2u);
  EXPECT_EQ(ns.rows[0][0].GetInt8(), 11);
  EXPECT_EQ(ns.rows[0][1].GetText(), "pg_catalog");
  EXPECT_EQ(ns.rows[0][2].GetInt8(), 10);
  EXPECT_EQ(ns.rows[1][0].GetInt8(), 2200);
  EXPECT_EQ(ns.rows[1][1].GetText(), "public");
  EXPECT_EQ(ns.rows[1][2].GetInt8(), 10);

  // 2. pg_am contains at least heap (2), btree (403), hnsw (600), bm25 (601),
  //    trigram (602), graph (603), gist (783), gin (2742), and pax (3301),
  //    returned in ascending OID order.
  struct ExpectedAm {
    int64_t oid;
    std::string_view name;
    std::string_view type;
  };
  constexpr std::array<ExpectedAm, 9> kExpectedAms = {{
      {2, "heap", "t"},
      {403, "btree", "i"},
      {600, "hnsw", "i"},
      {601, "bm25", "i"},
      {602, "trigram", "i"},
      {603, "graph", "i"},
      {783, "gist", "i"},
      {2742, "gin", "i"},
      {3301, "pax", "t"},
  }};

  QueryResult am = MustExecOne(
      s.get(), "SELECT oid, amname, amtype FROM pg_catalog.pg_am ORDER BY oid");
  EXPECT_GE(am.rows.size(), kExpectedAms.size());

  std::unordered_map<std::string, std::pair<int64_t, std::string>> am_by_name;
  for (size_t i = 0; i < am.rows.size(); ++i) {
    const int64_t oid = am.rows[i][0].GetInt8();
    const std::string name = am.rows[i][1].GetText();
    const std::string type = am.rows[i][2].GetText();
    if (i > 0) {
      EXPECT_LT(am.rows[i - 1][0].GetInt8(), oid);
    }
    EXPECT_TRUE(am_by_name.emplace(name, std::make_pair(oid, type)).second)
        << "Duplicate pg_am entry: " << name;
  }

  std::string missing_ams;
  for (const ExpectedAm& expected : kExpectedAms) {
    const auto it = am_by_name.find(std::string(expected.name));
    if (it == am_by_name.end()) {
      if (!missing_ams.empty()) {
        missing_ams.append(", ");
      }
      missing_ams.append(expected.name);
      continue;
    }
    EXPECT_EQ(it->second.first, expected.oid) << expected.name;
    EXPECT_EQ(it->second.second, expected.type) << expected.name;
  }
  EXPECT_TRUE(missing_ams.empty()) << "Missing pg_am entries: " << missing_ams;

  // 3. pg_collation contains default (100).
  QueryResult coll = MustExecOne(
      s.get(),
      "SELECT oid, collname, collnamespace, collprovider, collisdeterministic "
      "FROM pg_catalog.pg_collation");
  ASSERT_EQ(coll.rows.size(), 1u);
  EXPECT_EQ(coll.rows[0][0].GetInt8(), 100);
  EXPECT_EQ(coll.rows[0][1].GetText(), "default");
  EXPECT_EQ(coll.rows[0][2].GetInt8(), 11);
  EXPECT_EQ(coll.rows[0][3].GetText(), "c");
  EXPECT_TRUE(coll.rows[0][4].GetBool());

  // 4. pg_type exposes all 8 RockSQL data types with exact PostgreSQL OIDs.
  QueryResult types =
      MustExecOne(s.get(),
                  "SELECT oid, typname FROM pg_catalog.pg_type "
                  "WHERE oid IN (16, 20, 23, 25, 701, 1082, 1114, 1700) "
                  "ORDER BY oid");
  ASSERT_EQ(types.rows.size(), 8u);
  EXPECT_EQ(types.rows[0][0].GetInt8(), 16);
  EXPECT_EQ(types.rows[0][1].GetText(), "bool");
  EXPECT_EQ(types.rows[1][0].GetInt8(), 20);
  EXPECT_EQ(types.rows[1][1].GetText(), "int8");
  EXPECT_EQ(types.rows[2][0].GetInt8(), 23);
  EXPECT_EQ(types.rows[2][1].GetText(), "int4");
  EXPECT_EQ(types.rows[3][0].GetInt8(), 25);
  EXPECT_EQ(types.rows[3][1].GetText(), "text");
  EXPECT_EQ(types.rows[4][0].GetInt8(), 701);
  EXPECT_EQ(types.rows[4][1].GetText(), "float8");
  EXPECT_EQ(types.rows[5][0].GetInt8(), 1082);
  EXPECT_EQ(types.rows[5][1].GetText(), "date");
  EXPECT_EQ(types.rows[6][0].GetInt8(), 1114);
  EXPECT_EQ(types.rows[6][1].GetText(), "timestamp");
  EXPECT_EQ(types.rows[7][0].GetInt8(), 1700);
  EXPECT_EQ(types.rows[7][1].GetText(), "numeric");

  // 5. pg_class exposes user tables (relkind='r') and indexes (relkind='i').
  QueryResult cls = MustExecOne(s.get(),
                                "SELECT oid, relname, relkind, relam, "
                                "relnatts, relhasindex, relnamespace "
                                "FROM pg_catalog.pg_class ORDER BY oid");
  // Expected:
  //   16385:      users (r, am=2, natts=5, hasindex=true)
  //   16386:      logs  (r, am=2, natts=1, hasindex=true)
  //   16387:      plain (r, am=2, natts=1, hasindex=false)
  //   100000001:  users_pkey (i, am=403, natts=1, hasindex=false)
  //   1000000001: idx_users_name (i, am=403, natts=1, hasindex=false)
  //   1000000002: idx_logs_msg_desc (i, am=403, natts=1, hasindex=false)
  ASSERT_EQ(cls.rows.size(), 6u);
  EXPECT_EQ(cls.rows[0][0].GetInt8(), 16385);
  EXPECT_EQ(cls.rows[0][1].GetText(), "users");
  EXPECT_EQ(cls.rows[0][2].GetText(), "r");
  EXPECT_EQ(cls.rows[0][3].GetInt8(), 2);
  EXPECT_EQ(cls.rows[0][4].GetInt4(), 5);
  EXPECT_TRUE(cls.rows[0][5].GetBool());
  EXPECT_EQ(cls.rows[0][6].GetInt8(), 2200);

  EXPECT_EQ(cls.rows[1][0].GetInt8(), 16386);
  EXPECT_EQ(cls.rows[1][1].GetText(), "logs");
  EXPECT_TRUE(cls.rows[1][5].GetBool());

  EXPECT_EQ(cls.rows[2][0].GetInt8(), 16387);
  EXPECT_EQ(cls.rows[2][1].GetText(), "plain");
  EXPECT_FALSE(cls.rows[2][5].GetBool());

  EXPECT_EQ(cls.rows[3][0].GetInt8(), 100000001);
  EXPECT_EQ(cls.rows[3][1].GetText(), "users_pkey");
  EXPECT_EQ(cls.rows[3][2].GetText(), "i");
  EXPECT_EQ(cls.rows[3][3].GetInt8(), 403);
  EXPECT_EQ(cls.rows[3][4].GetInt4(), 1);
  EXPECT_FALSE(cls.rows[3][5].GetBool());

  EXPECT_EQ(cls.rows[4][0].GetInt8(), 1000000001);
  EXPECT_EQ(cls.rows[4][1].GetText(), "idx_users_name");
  EXPECT_EQ(cls.rows[4][2].GetText(), "i");

  EXPECT_EQ(cls.rows[5][0].GetInt8(), 1000000002);
  EXPECT_EQ(cls.rows[5][1].GetText(), "idx_logs_msg_desc");
  EXPECT_EQ(cls.rows[5][2].GetText(), "i");

  // 6. pg_attribute: 1-based user columns ONLY, hidden _rowid excluded, and
  // NUMERIC(10,2) encoded in PostgreSQL atttypmod = ((10 << 16) | 2) + 4.
  QueryResult u_attrs = MustExecOne(
      s.get(),
      "SELECT attnum, attname, atttypid, atttypmod, attnotnull, attcollation "
      "FROM pg_catalog.pg_attribute WHERE attrelid = 16385 ORDER BY attnum");
  ASSERT_EQ(u_attrs.rows.size(), 5u);
  EXPECT_EQ(u_attrs.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(u_attrs.rows[0][1].GetText(), "id");
  EXPECT_EQ(u_attrs.rows[0][2].GetInt8(), 23);
  EXPECT_EQ(u_attrs.rows[0][3].GetInt4(), -1);
  EXPECT_TRUE(u_attrs.rows[0][4].GetBool());
  EXPECT_EQ(u_attrs.rows[0][5].GetInt8(), 0);

  EXPECT_EQ(u_attrs.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(u_attrs.rows[1][1].GetText(), "name");
  EXPECT_EQ(u_attrs.rows[1][2].GetInt8(), 25);
  EXPECT_EQ(u_attrs.rows[1][3].GetInt4(), -1);
  EXPECT_TRUE(u_attrs.rows[1][4].GetBool());
  EXPECT_EQ(u_attrs.rows[1][5].GetInt8(), 100);

  EXPECT_EQ(u_attrs.rows[2][0].GetInt4(), 3);
  EXPECT_EQ(u_attrs.rows[2][1].GetText(), "balance");
  EXPECT_EQ(u_attrs.rows[2][2].GetInt8(), 1700);
  EXPECT_EQ(u_attrs.rows[2][3].GetInt4(), ((10 << 16) | 2) + 4);
  EXPECT_FALSE(u_attrs.rows[2][4].GetBool());

  QueryResult logs_attrs =
      MustExecOne(s.get(),
                  "SELECT attnum, attname FROM pg_catalog.pg_attribute "
                  "WHERE attrelid = 16386 ORDER BY attnum");
  ASSERT_EQ(logs_attrs.rows.size(), 1u);
  EXPECT_EQ(logs_attrs.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(logs_attrs.rows[0][1].GetText(), "msg");

  // 7. pg_index exposes explicit PK + secondary indexes accurately.
  QueryResult idx = MustExecOne(s.get(),
                                "SELECT indexrelid, indrelid, indnatts, "
                                "indisunique, indisprimary, indkey "
                                "FROM pg_catalog.pg_index ORDER BY indexrelid");
  ASSERT_EQ(idx.rows.size(), 3u);
  EXPECT_EQ(idx.rows[0][0].GetInt8(), 100000001);
  EXPECT_EQ(idx.rows[0][1].GetInt8(), 16385);
  EXPECT_EQ(idx.rows[0][2].GetInt4(), 1);
  EXPECT_TRUE(idx.rows[0][3].GetBool());
  EXPECT_TRUE(idx.rows[0][4].GetBool());
  EXPECT_EQ(idx.rows[0][5].GetText(), "1");

  EXPECT_EQ(idx.rows[1][0].GetInt8(), 1000000001);
  EXPECT_EQ(idx.rows[1][1].GetInt8(), 16385);
  EXPECT_TRUE(idx.rows[1][3].GetBool());
  EXPECT_FALSE(idx.rows[1][4].GetBool());
  EXPECT_EQ(idx.rows[1][5].GetText(), "2");

  EXPECT_EQ(idx.rows[2][0].GetInt8(), 1000000002);
  EXPECT_EQ(idx.rows[2][1].GetInt8(), 16386);
  EXPECT_FALSE(idx.rows[2][3].GetBool());
  EXPECT_FALSE(idx.rows[2][4].GetBool());
  EXPECT_EQ(idx.rows[2][5].GetText(), "1");

  // 8. Live `pg_attrdef` / `pg_constraint` and empty compatibility virtual
  //    tables execute cleanly (`users` has 1 PK constraint; 0 column defaults).
  EXPECT_EQ(MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_attrdef")
                .rows[0][0]
                .GetInt8(),
            0);
  EXPECT_EQ(
      MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_constraint")
          .rows[0][0]
          .GetInt8(),
      1);
  EXPECT_EQ(MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_inherits")
                .rows[0][0]
                .GetInt8(),
            0);
  EXPECT_EQ(
      MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_tablespace")
          .rows[0][0]
          .GetInt8(),
      0);
}

TEST(PgCatalogTest, Psql18DescribeDtAndDTableQueriesWorkEndToEnd) {
  ScopedTempDir dir("rocksql_m4_pg_catalog_psql_queries_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE users ("
                 "  id INT PRIMARY KEY,"
                 "  name TEXT NOT NULL,"
                 "  balance NUMERIC(10, 2)"
                 ");"
                 "CREATE TABLE accounts (id INT PRIMARY KEY, owner TEXT);"
                 "CREATE UNIQUE INDEX idx_users_name ON users (name);")
          .ok());

  // 1. Exact PG 18 psql `\dt` query shape.
  QueryResult dt = MustExecOne(
      s.get(),
      "SELECT n.nspname as \"Schema\", c.relname as \"Name\", "
      "  CASE c.relkind WHEN 'r' THEN 'table' WHEN 'p' THEN 'partitioned "
      "table' "
      "       ELSE c.relkind END as \"Type\", "
      "  pg_catalog.pg_get_userbyid(c.relowner) as \"Owner\" "
      "FROM pg_catalog.pg_class c "
      "     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
      "     LEFT JOIN pg_catalog.pg_am am ON am.oid = c.relam "
      "WHERE c.relkind IN ('r','p','') "
      "  AND n.nspname <> 'pg_catalog' "
      "  AND n.nspname !~ '^pg_toast' "
      "  AND n.nspname <> 'information_schema' "
      "  AND pg_catalog.pg_table_is_visible(c.oid) "
      "ORDER BY 1,2");
  ASSERT_EQ(dt.rows.size(), 2u);
  EXPECT_EQ(dt.rows[0][0].GetText(), "public");
  EXPECT_EQ(dt.rows[0][1].GetText(), "accounts");
  EXPECT_EQ(dt.rows[0][2].GetText(), "table");
  EXPECT_EQ(dt.rows[0][3].GetText(), "rocksql");
  EXPECT_EQ(dt.rows[1][0].GetText(), "public");
  EXPECT_EQ(dt.rows[1][1].GetText(), "users");
  EXPECT_EQ(dt.rows[1][2].GetText(), "table");
  EXPECT_EQ(dt.rows[1][3].GetText(), "rocksql");

  // 2. Exact PG 18 psql `\d users` lookup query using OPERATOR(pg_catalog.~)
  // and COLLATE pg_catalog.default.
  QueryResult lookup = MustExecOne(
      s.get(),
      "SELECT c.oid, n.nspname, c.relname "
      "FROM pg_catalog.pg_class c "
      "     LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
      "WHERE c.relname OPERATOR(pg_catalog.~) '^(users)$' COLLATE "
      "pg_catalog.default "
      "  AND pg_catalog.pg_table_is_visible(c.oid) "
      "ORDER BY 2, 3");
  ASSERT_EQ(lookup.rows.size(), 1u);
  EXPECT_EQ(lookup.rows[0][0].GetInt8(), 16385);
  EXPECT_EQ(lookup.rows[0][1].GetText(), "public");
  EXPECT_EQ(lookup.rows[0][2].GetText(), "users");

  // 3. `\d users` columns query (correlated pg_attrdef / pg_collation
  // subqueries + format_type + pg_get_expr + string OID comparison).
  QueryResult cols = MustExecOne(
      s.get(),
      "SELECT a.attname, "
      "  pg_catalog.format_type(a.atttypid, a.atttypmod), "
      "  (SELECT pg_catalog.pg_get_expr(d.adbin, d.adrelid) "
      "   FROM pg_catalog.pg_attrdef d "
      "   WHERE d.adrelid = a.attrelid AND d.adnum = a.attnum AND "
      "a.atthasdef), "
      "  a.attnotnull, "
      "  (SELECT c.collname FROM pg_catalog.pg_collation c, pg_catalog.pg_type "
      "t "
      "   WHERE c.oid = a.attcollation AND t.oid = a.atttypid "
      "     AND a.attcollation <> t.typcollation) AS attcollation, "
      "  a.attidentity, "
      "  a.attgenerated "
      "FROM pg_catalog.pg_attribute a "
      "WHERE a.attrelid = '16385' AND a.attnum > 0 AND NOT a.attisdropped "
      "ORDER BY a.attnum");
  ASSERT_EQ(cols.rows.size(), 3u);

  EXPECT_EQ(cols.rows[0][0].GetText(), "id");
  EXPECT_EQ(cols.rows[0][1].GetText(), "integer");
  EXPECT_TRUE(cols.rows[0][2].IsNull());
  EXPECT_TRUE(cols.rows[0][3].GetBool());
  EXPECT_TRUE(cols.rows[0][4].IsNull());
  EXPECT_EQ(cols.rows[0][5].GetText(), "");
  EXPECT_EQ(cols.rows[0][6].GetText(), "");

  EXPECT_EQ(cols.rows[1][0].GetText(), "name");
  EXPECT_EQ(cols.rows[1][1].GetText(), "text");
  EXPECT_TRUE(cols.rows[1][2].IsNull());
  EXPECT_TRUE(cols.rows[1][3].GetBool());
  EXPECT_TRUE(cols.rows[1][4].IsNull());

  EXPECT_EQ(cols.rows[2][0].GetText(), "balance");
  EXPECT_EQ(cols.rows[2][1].GetText(), "numeric(10,2)");
  EXPECT_TRUE(cols.rows[2][2].IsNull());
  EXPECT_FALSE(cols.rows[2][3].GetBool());

  // 4. `\d users` indexes query with pg_get_indexdef.
  QueryResult idxs = MustExecOne(
      s.get(),
      "SELECT c2.relname, i.indisprimary, i.indisunique, "
      "  pg_catalog.pg_get_indexdef(i.indexrelid, 0, true), "
      "  pg_catalog.pg_get_indexdef(i.indexrelid, 1, true) "
      "FROM pg_catalog.pg_class c, pg_catalog.pg_class c2, pg_catalog.pg_index "
      "i "
      "WHERE c.oid = '16385' AND c.oid = i.indrelid AND i.indexrelid = c2.oid "
      "ORDER BY i.indisprimary DESC, c2.relname");
  ASSERT_EQ(idxs.rows.size(), 2u);
  EXPECT_EQ(idxs.rows[0][0].GetText(), "users_pkey");
  EXPECT_TRUE(idxs.rows[0][1].GetBool());
  EXPECT_TRUE(idxs.rows[0][2].GetBool());
  EXPECT_EQ(idxs.rows[0][3].GetText(),
            "CREATE UNIQUE INDEX users_pkey ON public.users USING btree (id)");
  EXPECT_EQ(idxs.rows[0][4].GetText(), "id");

  EXPECT_EQ(idxs.rows[1][0].GetText(), "idx_users_name");
  EXPECT_FALSE(idxs.rows[1][1].GetBool());
  EXPECT_TRUE(idxs.rows[1][2].GetBool());
  EXPECT_EQ(
      idxs.rows[1][3].GetText(),
      "CREATE UNIQUE INDEX idx_users_name ON public.users USING btree (name)");
  EXPECT_EQ(idxs.rows[1][4].GetText(), "name");
}

TEST(PgCatalogTest, RegexOperatorsCollateCastsAndMetadataFunctions) {
  ScopedTempDir dir("rocksql_m4_pg_catalog_ops_funcs_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE items (id INT PRIMARY KEY, tag TEXT); "
           "INSERT INTO items VALUES (1, 'Alpha'), (2, 'beta-2'), (3, NULL);")
          .ok());

  // Regex operators ~, !~, ~*, !~*, NULL handling, and OPERATOR(pg_catalog.~).
  QueryResult rx = MustExecOne(s.get(),
                               "SELECT "
                               "  'hello world' ~ 'wor', "
                               "  'hello' ~ '^H', "
                               "  'hello' ~* '^H', "
                               "  'hello' !~ '^H', "
                               "  'hello' !~* '^H', "
                               "  'abc' OPERATOR(pg_catalog.~) '^a', "
                               "  NULL ~ 'a', "
                               "  'a' ~ NULL");
  ASSERT_EQ(rx.rows.size(), 1u);
  EXPECT_TRUE(rx.rows[0][0].GetBool());
  EXPECT_FALSE(rx.rows[0][1].GetBool());
  EXPECT_TRUE(rx.rows[0][2].GetBool());
  EXPECT_TRUE(rx.rows[0][3].GetBool());
  EXPECT_FALSE(rx.rows[0][4].GetBool());
  EXPECT_TRUE(rx.rows[0][5].GetBool());
  EXPECT_TRUE(rx.rows[0][6].IsNull());
  EXPECT_TRUE(rx.rows[0][7].IsNull());

  QueryResult filtered = MustExecOne(
      s.get(), "SELECT id FROM items WHERE tag ~* '^alpha$' ORDER BY id");
  ASSERT_EQ(filtered.rows.size(), 1u);
  EXPECT_EQ(filtered.rows[0][0].GetInt4(), 1);

  // Invalid regex catches std::regex_error cleanly -> SQLSTATE 2201B.
  auto bad_const_rx = s->Execute("SELECT 'abc' ~ '['");
  ASSERT_FALSE(bad_const_rx.ok());
  EXPECT_EQ(bad_const_rx.status().sql_state(),
            SqlState::INVALID_REGULAR_EXPRESSION);

  auto bad_col_rx = s->Execute("SELECT id FROM items WHERE tag ~ '(unclosed'");
  ASSERT_FALSE(bad_col_rx.ok());
  EXPECT_EQ(bad_col_rx.status().sql_state(),
            SqlState::INVALID_REGULAR_EXPRESSION);

  // Collate pass-through for default/C/POSIX, rejecting custom collations (0A000).
  QueryResult col_ok = MustExecOne(
      s.get(),
      "SELECT 'abc' COLLATE pg_catalog.default, 'def' COLLATE \"C\", "
      "       'ghi' COLLATE \"POSIX\"");
  ASSERT_EQ(col_ok.rows.size(), 1u);
  EXPECT_EQ(col_ok.rows[0][0].GetText(), "abc");
  EXPECT_EQ(col_ok.rows[0][1].GetText(), "def");
  EXPECT_EQ(col_ok.rows[0][2].GetText(), "ghi");

  auto bad_collate = s->Execute("SELECT 'abc' COLLATE \"en_US\"");
  ASSERT_FALSE(bad_collate.ok());
  EXPECT_EQ(bad_collate.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  // Type aliases oid / regclass / regtype + string-OID comparisons.
  QueryResult casts = MustExecOne(
      s.get(),
      "SELECT '16385'::oid, '16385'::regclass, 'items'::regclass, "
      "       'public.items'::regclass, 'int4'::regtype, 'numeric'::regtype");
  ASSERT_EQ(casts.rows.size(), 1u);
  EXPECT_EQ(casts.rows[0][0].GetInt8(), 16385);
  EXPECT_EQ(casts.rows[0][1].GetInt8(), 16385);
  EXPECT_EQ(casts.rows[0][2].GetInt8(), 16385);
  EXPECT_EQ(casts.rows[0][3].GetInt8(), 16385);
  EXPECT_EQ(casts.rows[0][4].GetInt8(), 23);
  EXPECT_EQ(casts.rows[0][5].GetInt8(), 1700);

  auto missing_regclass = s->Execute("SELECT 'no_such_table'::regclass");
  ASSERT_FALSE(missing_regclass.ok());
  EXPECT_EQ(missing_regclass.status().sql_state(), SqlState::UNDEFINED_TABLE);

  QueryResult by_regclass = MustExecOne(
      s.get(),
      "SELECT relname FROM pg_catalog.pg_class WHERE oid = 'items'::regclass");
  ASSERT_EQ(by_regclass.rows.size(), 1u);
  EXPECT_EQ(by_regclass.rows[0][0].GetText(), "items");

  // Session & metadata built-in scalar functions.
  QueryResult funcs = MustExecOne(
      s.get(),
      "SELECT current_schema(), pg_catalog.current_schema(), "
      "       current_database(), pg_catalog.current_database(), "
      "       version(), pg_catalog.version(), "
      "       pg_get_userbyid(10), pg_get_userbyid(NULL), "
      "       pg_table_is_visible(16385), pg_table_is_visible(NULL), "
      "       format_type(16, -1), format_type(20, -1), format_type(23, -1), "
      "       format_type(25, -1), format_type(701, -1), "
      "       format_type(1082, -1), format_type(1114, -1), "
      "       format_type(1700, -1), format_type(1700, 655366), "
      "       format_type(NULL, -1), "
      "       pg_get_expr(NULL, 16385), pg_get_expr('x', 16385, true), "
      "       array_to_string(ARRAY['1', '2'], ','), array_to_string(NULL, "
      "',')");
  ASSERT_EQ(funcs.rows.size(), 1u);
  EXPECT_EQ(funcs.rows[0][0].GetText(), "public");
  EXPECT_EQ(funcs.rows[0][1].GetText(), "public");
  EXPECT_EQ(funcs.rows[0][2].GetText(), "rocksql");
  EXPECT_EQ(funcs.rows[0][3].GetText(), "rocksql");
  EXPECT_EQ(funcs.rows[0][4].GetText(), "PostgreSQL 16.0 (RockSQL 0.2.0)");
  EXPECT_EQ(funcs.rows[0][5].GetText(), "PostgreSQL 16.0 (RockSQL 0.2.0)");
  EXPECT_EQ(funcs.rows[0][6].GetText(), "rocksql");
  EXPECT_TRUE(funcs.rows[0][7].IsNull());
  EXPECT_TRUE(funcs.rows[0][8].GetBool());
  EXPECT_TRUE(funcs.rows[0][9].IsNull());
  EXPECT_EQ(funcs.rows[0][10].GetText(), "boolean");
  EXPECT_EQ(funcs.rows[0][11].GetText(), "bigint");
  EXPECT_EQ(funcs.rows[0][12].GetText(), "integer");
  EXPECT_EQ(funcs.rows[0][13].GetText(), "text");
  EXPECT_EQ(funcs.rows[0][14].GetText(), "double precision");
  EXPECT_EQ(funcs.rows[0][15].GetText(), "date");
  EXPECT_EQ(funcs.rows[0][16].GetText(), "timestamp without time zone");
  EXPECT_EQ(funcs.rows[0][17].GetText(), "numeric");
  EXPECT_EQ(funcs.rows[0][18].GetText(), "numeric(10,2)");
  EXPECT_TRUE(funcs.rows[0][19].IsNull());
  EXPECT_TRUE(funcs.rows[0][20].IsNull());
  EXPECT_EQ(funcs.rows[0][21].GetText(), "x");
  EXPECT_EQ(funcs.rows[0][22].GetText(), "1,2");
  EXPECT_TRUE(funcs.rows[0][23].IsNull());

  auto arr_str_err = s->Execute("SELECT array_to_string('1 2'::text, ',')");
  ASSERT_FALSE(arr_str_err.ok());
  EXPECT_EQ(arr_str_err.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

  auto arr_upper_err = s->Execute("SELECT array_upper('{1,2}'::text, 1)");
  ASSERT_FALSE(arr_upper_err.ok());
  EXPECT_EQ(arr_upper_err.status().sql_state(), SqlState::UNDEFINED_FUNCTION);
}

TEST(PgCatalogTest,
     ShadowingDynamicReflectionPruningExplainAndWriteRejections) {
  ScopedTempDir dir("rocksql_m4_pg_catalog_lifecycle_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE t1 (id INT PRIMARY KEY, v TEXT);"
                         "CREATE TABLE t2 (id INT PRIMARY KEY);")
                  .ok());

  // Unqualified lookup works cleanly.
  QueryResult ns_unqual =
      MustExecOne(s.get(), "SELECT nspname FROM pg_namespace ORDER BY oid");
  ASSERT_EQ(ns_unqual.rows.size(), 2u);
  EXPECT_EQ(ns_unqual.rows[0][0].GetText(), "pg_catalog");
  EXPECT_EQ(ns_unqual.rows[1][0].GetText(), "public");

  // CTE shadows unqualified virtual table name while pg_catalog.* stays intact.
  QueryResult cte_shadow =
      MustExecOne(s.get(),
                  "WITH pg_namespace AS (SELECT 'cte_ns' AS nspname) "
                  "SELECT nspname FROM pg_namespace");
  ASSERT_EQ(cte_shadow.rows.size(), 1u);
  EXPECT_EQ(cte_shadow.rows[0][0].GetText(), "cte_ns");

  EXPECT_EQ(MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_namespace")
                .rows[0][0]
                .GetInt8(),
            2);

  // User table in public shadows unqualified pg_catalog table name.
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE pg_tablespace (id INT PRIMARY KEY, spcname TEXT);"
           "INSERT INTO pg_tablespace VALUES (1, 'user_ts');")
          .ok());
  QueryResult pub_shadow =
      MustExecOne(s.get(), "SELECT spcname FROM pg_tablespace");
  ASSERT_EQ(pub_shadow.rows.size(), 1u);
  EXPECT_EQ(pub_shadow.rows[0][0].GetText(), "user_ts");
  EXPECT_EQ(
      MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_tablespace")
          .rows[0][0]
          .GetInt8(),
      0);

  // 0-column pruning & EXPLAIN on VirtualScan.
  // Tables: t1 (+t1_pkey), t2 (+t2_pkey), pg_tablespace (+pg_tablespace_pkey)
  // => 6 rows in pg_class.
  EXPECT_EQ(MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_class")
                .rows[0][0]
                .GetInt8(),
            6);
  std::string exp =
      ExplainText(s.get(), "SELECT relname FROM pg_catalog.pg_class");
  EXPECT_NE(exp.find("VirtualScan on pg_catalog.pg_class"), std::string::npos)
      << exp;

  // Dynamic DDL reflection: CREATE INDEX / DROP INDEX / DROP TABLE update
  // virtual catalog output immediately on the next query.
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_t1_v ON t1 (v);").ok());
  EXPECT_EQ(MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_class")
                .rows[0][0]
                .GetInt8(),
            7);
  QueryResult idx_def =
      MustExecOne(s.get(),
                  "SELECT pg_catalog.pg_get_indexdef(i.indexrelid, 0, true) "
                  "FROM pg_catalog.pg_index i JOIN pg_catalog.pg_class c ON "
                  "c.oid = i.indexrelid "
                  "WHERE c.relname = 'idx_t1_v'");
  ASSERT_EQ(idx_def.rows.size(), 1u);
  EXPECT_EQ(idx_def.rows[0][0].GetText(),
            "CREATE INDEX idx_t1_v ON public.t1 USING btree (v)");

  ASSERT_TRUE(s->Execute("DROP INDEX idx_t1_v; DROP TABLE t2;").ok());
  // Remaining: t1 (+t1_pkey), pg_tablespace (+pg_tablespace_pkey) => 4 rows.
  EXPECT_EQ(MustExecOne(s.get(), "SELECT COUNT(*) FROM pg_catalog.pg_class")
                .rows[0][0]
                .GetInt8(),
            4);

  // Unknown pg_catalog table fails with 42P01 (UNDEFINED_TABLE).
  auto unknown_sys = s->Execute("SELECT * FROM pg_catalog.does_not_exist");
  ASSERT_FALSE(unknown_sys.ok());
  EXPECT_EQ(unknown_sys.status().sql_state(), SqlState::UNDEFINED_TABLE);

  // All DML / DDL writes targeting pg_catalog.* reject cleanly with 0A000.
  const char* rejected_writes[] = {
      "INSERT INTO pg_catalog.pg_class (oid) VALUES (999)",
      "INSERT INTO pg_class (oid) VALUES (999)",
      "UPDATE pg_catalog.pg_namespace SET nspname = 'hacked'",
      "DELETE FROM pg_catalog.pg_type",
      "DROP TABLE pg_catalog.pg_class",
      "CREATE TABLE pg_catalog.custom (id INT PRIMARY KEY)",
      "CREATE INDEX idx_bad ON pg_catalog.pg_class (oid)",
      "ANALYZE pg_catalog.pg_class",
  };
  for (const char* sql : rejected_writes) {
    auto res = s->Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected failure for: " << sql;
    if (!res.ok()) {
      EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
          << "SQL: " << sql << " -> " << res.status().message();
    }
  }
}

TEST(PgCatalogTest, VirtualOidRangesRemainDisjointAbove8191) {
  EXPECT_NE(PgTableOid(10000), PgPkIndexOid(0));
  EXPECT_NE(PgPkIndexOid(10000), PgIndexOid(0));
  EXPECT_LT(PgTableOid(100000), PgPkIndexOid(0));
  EXPECT_LT(PgPkIndexOid(100000), PgIndexOid(0));
  EXPECT_LT(PgIndexOid(1000000), PgAttrdefOid(0, 0));
  EXPECT_LT(PgAttrdefOid(1000000, 65535), PgPkConstraintOid(0));
  EXPECT_LT(PgPkConstraintOid(1000000), PgUniqueConstraintOid(0));
  EXPECT_LT(PgUniqueConstraintOid(1000000), PgCheckConstraintOid(0, 0));
  EXPECT_LT(PgCheckConstraintOid(1000000, 65535), PgFkConstraintOid(0, 1));
}

TEST(PgCatalogTest, ForeignKeysAndCustomPkNamesInPgCatalog) {
  ScopedTempDir dir("rocksql_m4_pg_catalog_fk_pk_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  // 1. Custom PK constraint name + table rename preserving implicit `<old>_pkey`.
  ASSERT_TRUE(
      s->Execute("CREATE TABLE custom_pk_t (a INT, b INT, CONSTRAINT "
                 "my_custom_pk PRIMARY KEY (a, b));"
                 "CREATE TABLE orig_tbl (id INT PRIMARY KEY, code INT UNIQUE);"
                 "ALTER TABLE orig_tbl RENAME TO renamed_tbl;")
          .ok());

  QueryResult pk_class = MustExecOne(
      s.get(),
      "SELECT relname, pg_get_indexdef(oid, 0, true) FROM pg_class "
      "WHERE relkind = 'i' AND relname IN ('my_custom_pk', 'orig_tbl_pkey') "
      "ORDER BY relname");
  ASSERT_EQ(pk_class.rows.size(), 2u);
  EXPECT_EQ(pk_class.rows[0][0].GetText(), "my_custom_pk");
  EXPECT_EQ(pk_class.rows[0][1].GetText(),
            "CREATE UNIQUE INDEX my_custom_pk ON public.custom_pk_t USING "
            "btree (a, b)");
  EXPECT_EQ(pk_class.rows[1][0].GetText(), "orig_tbl_pkey");
  EXPECT_EQ(pk_class.rows[1][1].GetText(),
            "CREATE UNIQUE INDEX orig_tbl_pkey ON public.renamed_tbl USING "
            "btree (id)");

  QueryResult pk_con = MustExecOne(
      s.get(),
      "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
      "WHERE contype = 'p' ORDER BY conname");
  ASSERT_EQ(pk_con.rows.size(), 2u);
  EXPECT_EQ(pk_con.rows[0][0].GetText(), "my_custom_pk");
  EXPECT_EQ(pk_con.rows[0][1].GetText(), "PRIMARY KEY (a, b)");
  EXPECT_EQ(pk_con.rows[1][0].GetText(), "orig_tbl_pkey");
  EXPECT_EQ(pk_con.rows[1][1].GetText(), "PRIMARY KEY (id)");

  // 2. Foreign keys across all 5 actions, composite keys, and parent UNIQUE index.
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE fk_child ("
           "  id INT PRIMARY KEY, "
           "  pa INT, pb INT, "
           "  rcode INT, "
           "  rid1 INT, rid2 INT, rid3 INT, "
           "  CONSTRAINT fk_comp FOREIGN KEY (pa, pb) REFERENCES custom_pk_t "
           "(a, b) "
           "    ON UPDATE CASCADE ON DELETE RESTRICT, "
           "  CONSTRAINT fk_uq FOREIGN KEY (rcode) REFERENCES renamed_tbl "
           "(code) "
           "    ON UPDATE SET NULL ON DELETE SET DEFAULT, "
           "  CONSTRAINT fk_na FOREIGN KEY (rid1) REFERENCES renamed_tbl (id)"
           ");")
          .ok());

  QueryResult fks = MustExecOne(
      s.get(),
      "SELECT c.conname, c.contype, c.conrelid, c.confrelid, c.conindid, "
      "       c.confupdtype, c.confdeltype, c.confmatchtype, c.conkey, "
      "c.confkey, "
      "       pg_get_constraintdef(c.oid), p.relname "
      "FROM pg_constraint c "
      "JOIN pg_class p ON p.oid = c.confrelid "
      "WHERE c.contype = 'f' "
      "ORDER BY c.conname");
  ASSERT_EQ(fks.rows.size(), 3u);

  // fk_comp: composite PK ref, ON UPDATE CASCADE ('c'), ON DELETE RESTRICT ('r')
  EXPECT_EQ(fks.rows[0][0].GetText(), "fk_comp");
  EXPECT_EQ(fks.rows[0][1].GetText(), "f");
  EXPECT_GT(fks.rows[0][4].GetInt8(), 0);
  EXPECT_EQ(fks.rows[0][5].GetText(), "c");
  EXPECT_EQ(fks.rows[0][6].GetText(), "r");
  EXPECT_EQ(fks.rows[0][7].GetText(), "s");
  EXPECT_EQ(fks.rows[0][8].Type(),
            LogicalType::Array(LogicalType{TypeId::INT4}));
  EXPECT_EQ(fks.rows[0][8].ToPgText(), "{2,3}");
  EXPECT_EQ(fks.rows[0][9].Type(),
            LogicalType::Array(LogicalType{TypeId::INT4}));
  EXPECT_EQ(fks.rows[0][9].ToPgText(), "{1,2}");
  EXPECT_EQ(fks.rows[0][10].GetText(),
            "FOREIGN KEY (pa, pb) REFERENCES public.custom_pk_t(a, b) "
            "ON UPDATE CASCADE ON DELETE RESTRICT");
  EXPECT_EQ(fks.rows[0][11].GetText(), "custom_pk_t");

  // fk_na: default NO ACTION ('a', 'a') omitted from pg_get_constraintdef
  EXPECT_EQ(fks.rows[1][0].GetText(), "fk_na");
  EXPECT_EQ(fks.rows[1][5].GetText(), "a");
  EXPECT_EQ(fks.rows[1][6].GetText(), "a");
  EXPECT_EQ(fks.rows[1][8].ToPgText(), "{5}");
  EXPECT_EQ(fks.rows[1][9].ToPgText(), "{1}");
  EXPECT_EQ(fks.rows[1][10].GetText(),
            "FOREIGN KEY (rid1) REFERENCES public.renamed_tbl(id)");

  // fk_uq: parent UNIQUE index ref, ON UPDATE SET NULL ('n'), ON DELETE SET DEFAULT ('d')
  EXPECT_EQ(fks.rows[2][0].GetText(), "fk_uq");
  EXPECT_EQ(fks.rows[2][5].GetText(), "n");
  EXPECT_EQ(fks.rows[2][6].GetText(), "d");
  EXPECT_EQ(fks.rows[2][8].ToPgText(), "{4}");
  EXPECT_EQ(fks.rows[2][9].ToPgText(), "{2}");
  EXPECT_EQ(fks.rows[2][10].GetText(),
            "FOREIGN KEY (rcode) REFERENCES public.renamed_tbl(code) "
            "ON UPDATE SET NULL ON DELETE SET DEFAULT");
}

TEST(PgCatalogTest, LiveMultiSchemaViewsAndSearchPathMetadataFunctions) {
  ScopedTempDir dir("rocksql_p22c_live_pg_catalog_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE SCHEMA s1;"
                 "CREATE SCHEMA s2;"
                 "CREATE TABLE public.t (id INT PRIMARY KEY, val TEXT);"
                 "CREATE TABLE s1.t (id INT PRIMARY KEY, val TEXT);"
                 "CREATE VIEW s1.v_t (vid, vval) AS SELECT id, val FROM s1.t;"
                 "CREATE VIEW s2.v_only AS SELECT 42 AS answer;")
          .ok());

  // 1. Live `pg_namespace` reflects pg_catalog (11), public (2200), s1, s2.
  QueryResult ns = MustExecOne(
      s.get(), "SELECT nspname, oid FROM pg_catalog.pg_namespace ORDER BY oid");
  ASSERT_EQ(ns.rows.size(), 4u);
  EXPECT_EQ(ns.rows[0][0].GetText(), "pg_catalog");
  EXPECT_EQ(ns.rows[0][1].GetInt8(), 11);
  EXPECT_EQ(ns.rows[1][0].GetText(), "public");
  EXPECT_EQ(ns.rows[1][1].GetInt8(), 2200);
  EXPECT_EQ(ns.rows[2][0].GetText(), "s1");
  EXPECT_GT(ns.rows[2][1].GetInt8(), 300'000'000LL);
  EXPECT_EQ(ns.rows[3][0].GetText(), "s2");
  EXPECT_GT(ns.rows[3][1].GetInt8(), ns.rows[2][1].GetInt8());

  // 2. `pg_class` exposes views (`relkind = 'v'`) with accurate `relnamespace`
  //    joining cleanly with `pg_namespace`, and `pg_attribute` lists view cols.
  QueryResult vcls =
      MustExecOne(s.get(),
                  "SELECT n.nspname, c.relname, c.relkind, c.relnatts, c.oid "
                  "FROM pg_catalog.pg_class c "
                  "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                  "WHERE c.relkind = 'v' ORDER BY n.nspname, c.relname");
  ASSERT_EQ(vcls.rows.size(), 2u);
  EXPECT_EQ(vcls.rows[0][0].GetText(), "s1");
  EXPECT_EQ(vcls.rows[0][1].GetText(), "v_t");
  EXPECT_EQ(vcls.rows[0][2].GetText(), "v");
  EXPECT_EQ(vcls.rows[0][3].GetInt4(), 2);
  EXPECT_EQ(vcls.rows[1][0].GetText(), "s2");
  EXPECT_EQ(vcls.rows[1][1].GetText(), "v_only");
  EXPECT_EQ(vcls.rows[1][3].GetInt4(), 1);

  QueryResult vattrs = MustExecOne(
      s.get(),
      "SELECT a.attnum, a.attname, format_type(a.atttypid, a.atttypmod) "
      "FROM pg_catalog.pg_attribute a "
      "WHERE a.attrelid = 's1.v_t'::regclass ORDER BY a.attnum");
  ASSERT_EQ(vattrs.rows.size(), 2u);
  EXPECT_EQ(vattrs.rows[0][1].GetText(), "vid");
  EXPECT_EQ(vattrs.rows[0][2].GetText(), "integer");
  EXPECT_EQ(vattrs.rows[1][1].GetText(), "vval");
  EXPECT_EQ(vattrs.rows[1][2].GetText(), "text");

  // 3. `pg_views` and `pg_get_viewdef(oid)` / `pg_get_viewdef(text)` reflect
  //    persisted canonical SQL definitions.
  QueryResult pvs =
      MustExecOne(s.get(),
                  "SELECT schemaname, viewname, viewowner, definition "
                  "FROM pg_catalog.pg_views ORDER BY schemaname, viewname");
  ASSERT_EQ(pvs.rows.size(), 2u);
  EXPECT_EQ(pvs.rows[0][0].GetText(), "s1");
  EXPECT_EQ(pvs.rows[0][1].GetText(), "v_t");
  EXPECT_EQ(pvs.rows[0][2].GetText(), "rocksql");
  EXPECT_NE(pvs.rows[0][3].GetText().find("SELECT"), std::string::npos);

  QueryResult vdef_oid =
      MustExecOne(s.get(), "SELECT pg_get_viewdef('s1.v_t'::regclass)");
  EXPECT_EQ(vdef_oid.rows[0][0].GetText(), pvs.rows[0][3].GetText());

  QueryResult vdef_txt =
      MustExecOne(s.get(), "SELECT pg_get_viewdef('s1.v_t', true)");
  EXPECT_EQ(vdef_txt.rows[0][0].GetText(), pvs.rows[0][3].GetText());

  // 4. `current_schema()`, `current_schemas(bool)`, and `pg_table_is_visible`
  //    dynamically track `SET search_path` (never stale constant-folded!) and
  //    enforce schema shadowing.
  EXPECT_EQ(
      MustExecOne(s.get(), "SELECT current_schema()").rows[0][0].GetText(),
      "public");
  const Value cs_false_1 =
      MustExecOne(s.get(), "SELECT current_schemas(false)").rows[0][0];
  EXPECT_EQ(cs_false_1.Type(), LogicalType::Array(LogicalType{TypeId::TEXT}));
  EXPECT_EQ(cs_false_1.ToPgText(), "{public}");
  const Value cs_true_1 =
      MustExecOne(s.get(), "SELECT current_schemas(true)").rows[0][0];
  EXPECT_EQ(cs_true_1.Type(), LogicalType::Array(LogicalType{TypeId::TEXT}));
  EXPECT_EQ(cs_true_1.ToPgText(), "{pg_catalog,public}");

  // Under default `search_path`: `public.t` is visible; `s1.t` & `s1.v_t` are not.
  EXPECT_TRUE(
      MustExecOne(s.get(), "SELECT pg_table_is_visible('public.t'::regclass)")
          .rows[0][0]
          .GetBool());
  EXPECT_FALSE(
      MustExecOne(s.get(), "SELECT pg_table_is_visible('s1.t'::regclass)")
          .rows[0][0]
          .GetBool());
  EXPECT_FALSE(
      MustExecOne(s.get(), "SELECT pg_table_is_visible('s1.v_t'::regclass)")
          .rows[0][0]
          .GetBool());

  // Switch `search_path = s1, public`: `s1.t` shadows `public.t`!
  ASSERT_TRUE(s->Execute("SET search_path = s1, public").ok());
  EXPECT_EQ(
      MustExecOne(s.get(), "SELECT current_schema()").rows[0][0].GetText(),
      "s1");
  EXPECT_EQ(MustExecOne(s.get(), "SELECT current_schemas(false)")
                .rows[0][0]
                .ToPgText(),
            "{s1,public}");
  EXPECT_EQ(MustExecOne(s.get(), "SELECT current_schemas(true)")
                .rows[0][0]
                .ToPgText(),
            "{pg_catalog,s1,public}");
  EXPECT_TRUE(
      MustExecOne(s.get(), "SELECT pg_table_is_visible('s1.t'::regclass)")
          .rows[0][0]
          .GetBool());
  EXPECT_TRUE(
      MustExecOne(s.get(), "SELECT pg_table_is_visible('s1.v_t'::regclass)")
          .rows[0][0]
          .GetBool());
  EXPECT_FALSE(
      MustExecOne(s.get(), "SELECT pg_table_is_visible('public.t'::regclass)")
          .rows[0][0]
          .GetBool());

  // Empty effective search path (non-existent schema) -> `current_schema()` is NULL.
  ASSERT_TRUE(s->Execute("SET search_path = ghost_schema").ok());
  EXPECT_TRUE(
      MustExecOne(s.get(), "SELECT current_schema()").rows[0][0].IsNull());
  EXPECT_EQ(MustExecOne(s.get(), "SELECT current_schemas(false)")
                .rows[0][0]
                .ToPgText(),
            "{}");
}

TEST(PgCatalogTest, PsqlVerboseMetaCommandCatalogSupport) {
  ScopedTempDir dir("rocksql_psql_verbose_catalog_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE plain_t (id INT PRIMARY KEY, name TEXT NOT NULL);"
           "CREATE TABLE col_t (id BIGINT PRIMARY KEY, v DOUBLE PRECISION) "
           "  WITH (columnar_mode = 'replica', columnar_compression = 'lz4', "
           "        columnar_row_group_rows = 16384);"
           "CREATE SEQUENCE standalone_seq START 10 INCREMENT 2;"
           "CREATE TABLE serial_t (id SERIAL PRIMARY KEY, label TEXT);")
          .ok());

  // 1. `pg_class.reloptions` is `TEXT[]` so `psql \d+`'s `unnest(tc.reloptions)`
  //    and `array_to_string(c.reloptions || array(...), ', ')` bind and run.
  QueryResult relopts = MustExecOne(
      s.get(),
      "SELECT c.relname, "
      "  pg_catalog.array_to_string("
      "    c.reloptions || array(SELECT 'toast.' || x "
      "                          FROM pg_catalog.unnest(tc.reloptions) x), "
      "    ', ') "
      "FROM pg_catalog.pg_class c "
      "LEFT JOIN pg_catalog.pg_class tc ON c.reltoastrelid = tc.oid "
      "WHERE c.relname IN ('plain_t', 'col_t') "
      "ORDER BY c.relname");
  ASSERT_EQ(relopts.rows.size(), 2u);
  EXPECT_EQ(relopts.rows[0][0].GetText(), "col_t");
  EXPECT_EQ(relopts.rows[0][1].GetText(),
            "columnar_mode=replica, columnar_compression=lz4, "
            "columnar_row_group_rows=16384");
  EXPECT_EQ(relopts.rows[1][0].GetText(), "plain_t");
  EXPECT_TRUE(relopts.rows[1][1].IsNull() ||
              relopts.rows[1][1].GetText().empty());

  // 2. Description & size helper builtins required by `\d+`, `\dt+`, `\di+`,
  //    `\dv+`, `\ds+`, `\dn+`.
  QueryResult helpers = MustExecOne(
      s.get(),
      "SELECT pg_catalog.col_description('plain_t'::regclass, 1), "
      "       pg_catalog.obj_description('plain_t'::regclass, 'pg_class'), "
      "       pg_catalog.obj_description('plain_t'::regclass), "
      "       pg_catalog.shobj_description(10, 'pg_authid'), "
      "       pg_catalog.pg_table_size('plain_t'::regclass), "
      "       pg_catalog.pg_relation_size('plain_t'::regclass), "
      "       pg_catalog.pg_relation_size('plain_t'::regclass, 'main'), "
      "       pg_catalog.pg_total_relation_size('plain_t'::regclass), "
      "       pg_catalog.pg_indexes_size('plain_t'::regclass), "
      "       pg_catalog.pg_size_pretty(0), "
      "       pg_catalog.pg_size_pretty(10240), "
      "       pg_catalog.pg_size_pretty(10485760), "
      "       pg_catalog.pg_size_pretty(-20480)");
  ASSERT_EQ(helpers.rows.size(), 1u);
  EXPECT_TRUE(helpers.rows[0][0].IsNull());
  EXPECT_TRUE(helpers.rows[0][1].IsNull());
  EXPECT_TRUE(helpers.rows[0][2].IsNull());
  EXPECT_TRUE(helpers.rows[0][3].IsNull());
  EXPECT_EQ(helpers.rows[0][4].GetInt8(), 0);
  EXPECT_EQ(helpers.rows[0][5].GetInt8(), 0);
  EXPECT_EQ(helpers.rows[0][6].GetInt8(), 0);
  EXPECT_EQ(helpers.rows[0][7].GetInt8(), 0);
  EXPECT_EQ(helpers.rows[0][8].GetInt8(), 0);
  EXPECT_EQ(helpers.rows[0][9].GetText(), "0 bytes");
  EXPECT_EQ(helpers.rows[0][10].GetText(), "10 kB");
  EXPECT_EQ(helpers.rows[0][11].GetText(), "10 MB");
  EXPECT_EQ(helpers.rows[0][12].GetText(), "-20 kB");

  // 3. `quote_ident` and `pg_namespace.nspacl` (`TEXT[]`).
  QueryResult qi =
      MustExecOne(s.get(),
                  "SELECT pg_catalog.quote_ident('public'), "
                  "       pg_catalog.quote_ident('MixedCase'), "
                  "       pg_catalog.quote_ident('a\"b'), "
                  "       pg_catalog.array_length(n.nspacl, 1) "
                  "FROM pg_catalog.pg_namespace n WHERE n.nspname = 'public'");
  ASSERT_EQ(qi.rows.size(), 1u);
  EXPECT_EQ(qi.rows[0][0].GetText(), "public");
  EXPECT_EQ(qi.rows[0][1].GetText(), "\"MixedCase\"");
  EXPECT_EQ(qi.rows[0][2].GetText(), "\"a\"\"b\"");
  EXPECT_TRUE(qi.rows[0][3].IsNull());

  // 4. `pg_sequence`, `pg_depend`, and `'pg_catalog.pg_class'::regclass` for
  //    `\d+ <sequence>` (both standalone and SERIAL-owned sequences).
  QueryResult seq_meta = MustExecOne(
      s.get(),
      "SELECT pg_catalog.format_type(seqtypid, NULL), seqstart, seqincrement "
      "FROM pg_catalog.pg_sequence "
      "WHERE seqrelid = 'standalone_seq'::regclass");
  ASSERT_EQ(seq_meta.rows.size(), 1u);
  EXPECT_EQ(seq_meta.rows[0][0].GetText(), "bigint");
  EXPECT_EQ(seq_meta.rows[0][1].GetInt8(), 10);
  EXPECT_EQ(seq_meta.rows[0][2].GetInt8(), 2);

  QueryResult seq_owner = MustExecOne(
      s.get(),
      "SELECT pg_catalog.quote_ident(n.nspname) || '.' || "
      "       pg_catalog.quote_ident(c.relname) || '.' || "
      "       pg_catalog.quote_ident(a.attname), d.deptype "
      "FROM pg_catalog.pg_class c "
      "INNER JOIN pg_catalog.pg_depend d ON c.oid = d.refobjid "
      "INNER JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
      "INNER JOIN pg_catalog.pg_attribute a "
      "  ON a.attrelid = c.oid AND a.attnum = d.refobjsubid "
      "WHERE d.classid = 'pg_catalog.pg_class'::pg_catalog.regclass "
      "  AND d.refclassid = 'pg_catalog.pg_class'::pg_catalog.regclass "
      "  AND d.objid = 'serial_t_id_seq'::regclass "
      "  AND d.deptype IN ('a', 'i')");
  ASSERT_EQ(seq_owner.rows.size(), 1u);
  EXPECT_EQ(seq_owner.rows[0][0].GetText(), "public.serial_t.id");
  EXPECT_EQ(seq_owner.rows[0][1].GetText(), "a");
}

TEST(PgCatalogTest, PartitionHelpersAndMixedRangeBounds) {
  ScopedTempDir dir("rocksql_pg_catalog_partition_helpers_test");
  auto db = OpenTestDb(dir);
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE mr (a INT NOT NULL, b INT NOT NULL) "
                 "PARTITION BY RANGE (a, b);"
                 "CREATE TABLE mr_p1 PARTITION OF mr "
                 "FOR VALUES FROM (10, MINVALUE) TO (20, MAXVALUE);"
                 "CREATE TABLE mr_p2 PARTITION OF mr "
                 "FOR VALUES FROM (20, MAXVALUE) TO (30, MINVALUE);"
                 "CREATE TABLE mr_p3 PARTITION OF mr "
                 "FOR VALUES FROM (MINVALUE, MINVALUE) TO (10, MINVALUE);"
                 "CREATE TABLE mr_def PARTITION OF mr DEFAULT;")
          .ok());

  QueryResult keydef = MustExecOne(
      s.get(),
      "SELECT pg_catalog.pg_get_partkeydef('mr'::pg_catalog.regclass)");
  ASSERT_EQ(keydef.rows.size(), 1u);
  EXPECT_EQ(keydef.rows[0][0].GetText(), "RANGE (a, b)");

  QueryResult c1 =
      MustExecOne(s.get(),
                  "SELECT pg_catalog.pg_get_partition_constraintdef("
                  "  'mr_p1'::pg_catalog.regclass)");
  ASSERT_EQ(c1.rows.size(), 1u);
  EXPECT_EQ(
      c1.rows[0][0].GetText(),
      "((a IS NOT NULL) AND (b IS NOT NULL) AND (a >= 10) AND (a <= 20))");

  QueryResult c2 =
      MustExecOne(s.get(),
                  "SELECT pg_catalog.pg_get_partition_constraintdef("
                  "  'mr_p2'::pg_catalog.regclass)");
  ASSERT_EQ(c2.rows.size(), 1u);
  EXPECT_EQ(c2.rows[0][0].GetText(),
            "((a IS NOT NULL) AND (b IS NOT NULL) AND (a > 20) AND (a < 30))");

  QueryResult c3 =
      MustExecOne(s.get(),
                  "SELECT pg_catalog.pg_get_partition_constraintdef("
                  "  'mr_p3'::pg_catalog.regclass)");
  ASSERT_EQ(c3.rows.size(), 1u);
  EXPECT_EQ(c3.rows[0][0].GetText(),
            "((a IS NOT NULL) AND (b IS NOT NULL) AND (a < 10))");

  QueryResult def_c =
      MustExecOne(s.get(),
                  "SELECT pg_catalog.pg_get_partition_constraintdef("
                  "  'mr_def'::pg_catalog.regclass)");
  ASSERT_EQ(def_c.rows.size(), 1u);
  EXPECT_EQ(def_c.rows[0][0].GetText().rfind("NOT (", 0), 0u);
  EXPECT_EQ(def_c.rows[0][0].GetText().find("MINVALUE"), std::string::npos);
  EXPECT_EQ(def_c.rows[0][0].GetText().find("MAXVALUE"), std::string::npos);

  QueryResult anc =
      MustExecOne(s.get(),
                  "SELECT relid FROM pg_catalog.pg_partition_ancestors("
                  "  'mr_p1'::pg_catalog.regclass)");
  ASSERT_EQ(anc.rows.size(), 2u);
  EXPECT_NE(anc.rows[0][0].GetInt8(), anc.rows[1][0].GetInt8());

  // Scalar bridge returns the parent OID for a partition child and self OID for
  // a root table so PG18 `psql \d` covers both in `UNION ALL VALUES (...)`.
  QueryResult scalar_child = MustExecOne(
      s.get(), "SELECT pg_partition_ancestors('mr_p1'::pg_catalog.regclass)");
  ASSERT_EQ(scalar_child.rows.size(), 1u);
  EXPECT_EQ(scalar_child.rows[0][0].GetInt8(), anc.rows[1][0].GetInt8());

  QueryResult scalar_root = MustExecOne(
      s.get(), "SELECT pg_partition_ancestors('mr'::pg_catalog.regclass)");
  ASSERT_EQ(scalar_root.rows.size(), 1u);
  EXPECT_EQ(scalar_root.rows[0][0].GetInt8(), anc.rows[1][0].GetInt8());
}

}  // namespace
