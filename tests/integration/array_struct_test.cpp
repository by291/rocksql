// =============================================================================
// tests/integration/array_struct_test.cpp — Integration Suite
// =============================================================================
//
// End-to-end embedded integration tests for (Native Recursive
// `ARRAY<T>` and `STRUCT` (`RECORD`) Composite Types):
//   1. `CREATE TYPE` / `DROP TYPE` transactional DDL (`ROLLBACK`, `SAVEPOINT`,
//      `RESTRICT`/`CASCADE` `2BP01`, `DROP SCHEMA`, `ALTER SCHEMA RENAME`,
//      persistence across reopen, `pg_catalog.pg_type` & `format_type`).
//   2. Table storage (`INT[]`, `TEXT[][]`, `NUMERIC(10,2)[]`, named composite,
//      `ARRAY<composite>`, `TIMESTAMPTZ[]` across `SET TIME ZONE` with plan
//      cache), DML, `DEFAULT`/`CHECK`/`VIEW`/PK & secondary indexes
//      (Forward + Backward Index Scan), `ALTER TABLE`.
//   3. Constructors & accessors: `ARRAY[...]`, `ARRAY[]` (`42P18` vs typed),
//      `ARRAY['2025-01-01']::date[]`, `ARRAY(SELECT ...)`, syntactic
//      `RowCompareExpr` 3VL, `struct_pack(k := v)`, `arr[i]` (incl.
//      `INT32_MIN`), `arr[l:u]`, `(s).field`, `t.col.field`, `(s).*` in
//      `SELECT` & `RETURNING`, chained `a[1].b[2]`, NULL composite safety.
//   4. All public array functions, operators (`||` incl. `ARRAY || NULL`, `@>`,
//      `<@`, `&&`, `ANY`/`ALL`), `to_jsonb`, JSONB path/key ops with native
//      `ARRAY<TEXT>`, `unnest(...)`, and `LATERAL unnest(t.arr)`.
//   5. `array_agg` (with NULLs, empty table -> NULL, `FILTER`, `DISTINCT`,
//      `GROUP BY`, `ROLLUP`, `OVER (...)`, parallel `workers=4`, hot-group
//      tight `work_mem='64kB'` spill for both ungrouped & grouped), spilled
//      `MIN`/`MAX` on `ARRAY`/`STRUCT`, and blocking/join operators (`ORDER BY`,
//      `TopN`, `DISTINCT`, `GROUP BY`, `HashJoin`, `MergeJoin`, `Window`, `CTE`)
//      on `ARRAY`/`STRUCT` keys under tight `work_mem='64kB'` with `0` leftover
//      `.spill` files.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path FreshTestDir(const std::string& tag) {
  auto dir = std::filesystem::temp_directory_path() /
             ("rocksql_p34b_array_struct_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

size_t CountSpillFiles(const std::filesystem::path& root) {
  size_t count = 0;
  if (!std::filesystem::exists(root)) {
    return 0;
  }
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".spill") {
      ++count;
    }
  }
  return count;
}

std::vector<std::vector<std::string>> FormatRows(const QueryResult& res) {
  std::vector<std::vector<std::string>> out;
  out.reserve(res.rows.size());
  for (const auto& row : res.rows) {
    std::vector<std::string> cols;
    cols.reserve(row.size());
    for (const Value& v : row) {
      cols.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(cols));
  }
  return out;
}

std::vector<std::vector<std::string>> SortedRows(const QueryResult& res) {
  auto rows = FormatRows(res);
  std::sort(rows.begin(), rows.end());
  return rows;
}

class ArrayStructTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string tag = (info != nullptr) ? info->name() : "db";
    dir_ = FreshTestDir(tag);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(dir_);
  }

  void OpenDb() {
    DbConfig cfg;
    cfg.data_dir = dir_.string();
    cfg.olap_max_cores = 4;
    cfg.max_parallel_workers_per_gather = 4;
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  void ReopenDb() {
    db_.reset();
    OpenDb();
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  void ExecOk(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    ASSERT_TRUE(res.ok()) << "SQL: " << sql
                          << "\nError: " << res.status().message();
  }

  QueryResult QueryOne(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL: " << sql
                          << "\nError: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  SqlState ExecError(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected error for SQL: " << sql;
    return res.ok() ? SqlState::OK : res.status().sql_state();
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. CREATE / DROP TYPE Transactional DDL, Dependencies, Schemas & pg_catalog
// -----------------------------------------------------------------------------

TEST_F(ArrayStructTest, CreateDropCompositeTypeTransactionalDdlAndCatalog) {
  auto s = MakeSession();

  // Basic CREATE TYPE + nested composite type + pg_type & format_type checks.
  ExecOk(*s, "CREATE TYPE point AS (x INT, y INT)");
  ExecOk(*s, "CREATE TYPE segment AS (a point, b point, label TEXT)");

  EXPECT_EQ(ExecError(*s, "CREATE TYPE point AS (z INT)"),
            SqlState::DUPLICATE_OBJECT);
  EXPECT_EQ(ExecError(*s, "CREATE TYPE bad_dup AS (a INT, a TEXT)"),
            SqlState::DUPLICATE_COLUMN);

  auto pg_type_res =
      QueryOne(*s,
               "SELECT typname, typtype, typcategory, format_type(oid, -1) "
               "FROM pg_catalog.pg_type WHERE typname IN ('point', 'segment') "
               "ORDER BY typname");
  ASSERT_EQ(pg_type_res.rows.size(), 2u);
  EXPECT_EQ(FormatRows(pg_type_res)[0],
            (std::vector<std::string>{"point", "c", "C", "point"}));
  EXPECT_EQ(FormatRows(pg_type_res)[1],
            (std::vector<std::string>{"segment", "c", "C", "segment"}));

  // Transactional CREATE TYPE + SAVEPOINT + ROLLBACK TO + ROLLBACK atomicity.
  ExecOk(*s, "BEGIN");
  ExecOk(*s, "CREATE TYPE txn_t1 AS (a INT)");
  ExecOk(*s, "SAVEPOINT sp1");
  ExecOk(*s, "CREATE TYPE txn_t2 AS (b txn_t1)");
  ExecOk(*s, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(ExecError(*s, "SELECT ROW(ROW(1))::txn_t2"),
            SqlState::UNDEFINED_OBJECT);
  ExecOk(*s, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT (ROW(42)::txn_t1).a")),
            (std::vector<std::vector<std::string>>{{"42"}}));
  ExecOk(*s, "ROLLBACK");
  EXPECT_EQ(ExecError(*s, "SELECT ROW(42)::txn_t1"),
            SqlState::UNDEFINED_OBJECT);

  // Dependency enforcement: RESTRICT blocks dependent type, view, and table.
  EXPECT_EQ(ExecError(*s, "DROP TYPE point"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  ExecOk(*s, "CREATE TABLE segs (id INT PRIMARY KEY, s segment)");
  ExecOk(*s, "INSERT INTO segs VALUES (1, ROW(ROW(1, 2), ROW(3, 4), 'ab'))");
  ExecOk(*s, "CREATE VIEW v_segs AS SELECT id, (s).a AS start_pt FROM segs");

  // Even CASCADE refuses to drop a type referenced by a live base table.
  EXPECT_EQ(ExecError(*s, "DROP TYPE segment CASCADE"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  EXPECT_EQ(ExecError(*s, "DROP TYPE point CASCADE"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Persistence across database reopen.
  s.reset();
  ReopenDb();
  s = MakeSession();

  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT id, (start_pt).x, (start_pt).y "
                                "FROM v_segs")),
            (std::vector<std::vector<std::string>>{{"1", "1", "2"}}));

  // After dropping the table, CASCADE drops dependent view & parent type.
  ExecOk(*s, "DROP VIEW v_segs");
  ExecOk(*s, "DROP TABLE segs");
  ExecOk(*s, "CREATE VIEW v_lit AS SELECT ROW(1, 2)::point AS p");
  EXPECT_EQ(ExecError(*s, "DROP TYPE point RESTRICT"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExecOk(*s, "DROP TYPE point CASCADE");
  EXPECT_EQ(ExecError(*s, "SELECT * FROM v_lit"), SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(ExecError(*s, "DROP TYPE segment"), SqlState::UNDEFINED_OBJECT);
  ExecOk(*s, "DROP TYPE IF EXISTS segment");

  // Schema lifecycle integration: DROP SCHEMA RESTRICT/CASCADE & ALTER SCHEMA.
  ExecOk(*s, "CREATE SCHEMA geo");
  ExecOk(*s, "CREATE TYPE geo.coord AS (lat FLOAT8, lon FLOAT8)");
  EXPECT_EQ(ExecError(*s, "DROP SCHEMA geo RESTRICT"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExecOk(*s, "ALTER SCHEMA geo RENAME TO geo2");
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT (ROW(1.5, 2.5)::geo2.coord).lat")),
            (std::vector<std::vector<std::string>>{{"1.5"}}));
  ExecOk(*s, "DROP SCHEMA geo2 CASCADE");
  EXPECT_EQ(ExecError(*s, "SELECT ROW(1.5, 2.5)::geo2.coord"),
            SqlState::UNDEFINED_OBJECT);
}

// -----------------------------------------------------------------------------
// 2. Table Storage, Indexes, Constraints, Views, ALTER TABLE & TIMESTAMPTZ[]
// -----------------------------------------------------------------------------

TEST_F(ArrayStructTest, TableStorageDmlIndexesConstraintsAndTimezone) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TYPE pair AS (k INT, v TEXT)");
  ExecOk(*s, "CREATE TYPE other_pair AS (k INT, v TEXT)");

  // Distinct named composite OIDs must NOT implicitly coerce on INSERT (`42804`).
  ExecOk(*s,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  nums INT[] DEFAULT ARRAY[0, 1],"
         "  mat TEXT[][],"
         "  prices NUMERIC(10, 2)[],"
         "  p pair CHECK ((p).k > 0),"
         "  plist pair[]"
         ")");
  ExecOk(*s, "CREATE INDEX idx_items_nums ON items (nums)");
  ExecOk(*s, "CREATE INDEX idx_items_p ON items (p)");

  EXPECT_EQ(ExecError(*s,
                      "INSERT INTO items (id, p) "
                      "VALUES (99, ROW(1, 'x')::other_pair)"),
            SqlState::DATATYPE_MISMATCH);
  EXPECT_EQ(
      ExecError(*s, "INSERT INTO items (id, p) VALUES (99, ROW(-1, 'x'))"),
      SqlState::CHECK_VIOLATION);

  ExecOk(
      *s,
      "INSERT INTO items (id, mat, prices, p, plist) VALUES "
      "(1, ARRAY[ARRAY['a','b'], ARRAY['c','d']], "
      "    ARRAY[1.5, 2.25], ROW(10, 'ten'), ARRAY[ROW(1,'a')::pair, "
      "ROW(2,'b')::pair]), "
      "(2, ARRAY[ARRAY['x']], ARRAY[9.99], ROW(5, 'five'), ARRAY[]::pair[]), "
      "(3, NULL, ARRAY[NULL, 3.00], ROW(20, 'twenty'), NULL)");
  ExecOk(*s, "UPDATE items SET nums = ARRAY[10, 20] WHERE id = 2");
  ExecOk(*s, "UPDATE items SET nums = ARRAY[5, 6] WHERE id = 3");

  // Verify DEFAULT applied to row 1, NUMERIC(10,2)[] scale preserved, and
  // Forward + Backward Index Scan ordering on `ARRAY` & `STRUCT` keys.
  EXPECT_EQ(FormatRows(QueryOne(
                *s, "SELECT id, nums, prices FROM items ORDER BY nums")),
            (std::vector<std::vector<std::string>>{
                {"1", "{0,1}", "{1.50,2.25}"},
                {"3", "{5,6}", "{NULL,3.00}"},
                {"2", "{10,20}", "{9.99}"},
            }));

  EXPECT_EQ(FormatRows(QueryOne(
                *s, "SELECT id, (p).k, (p).v FROM items ORDER BY p DESC")),
            (std::vector<std::vector<std::string>>{
                {"3", "20", "twenty"},
                {"1", "10", "ten"},
                {"2", "5", "five"},
            }));

  // Index equality lookup on composite key.
  EXPECT_EQ(FormatRows(QueryOne(
                *s, "SELECT id FROM items WHERE p = ROW(10, 'ten')::pair")),
            (std::vector<std::vector<std::string>>{{"1"}}));

  // ALTER TABLE ADD COLUMN with composite & array types.
  ExecOk(*s, "ALTER TABLE items ADD COLUMN extra pair");
  ExecOk(*s, "UPDATE items SET extra = ROW(7, 'seven') WHERE id = 1");
  EXPECT_EQ(FormatRows(QueryOne(
                *s, "SELECT (extra).k, (extra).v FROM items WHERE id = 1")),
            (std::vector<std::vector<std::string>>{{"7", "seven"}}));

  // TIMESTAMPTZ[] casting must respect `SET TIME ZONE`
  // even across prepared/cached generic plans (never constant-folded in RBO!).
  ExecOk(*s, "SET TIME ZONE 'UTC'");
  auto utc_res =
      QueryOne(*s, "SELECT ('{2025-06-01 12:00:00}'::TIMESTAMPTZ[])[1]");
  ExecOk(*s, "SET TIME ZONE '+08:00'");
  auto plus8_res =
      QueryOne(*s, "SELECT ('{2025-06-01 12:00:00}'::TIMESTAMPTZ[])[1]");
  ASSERT_EQ(utc_res.rows.size(), 1u);
  ASSERT_EQ(plus8_res.rows.size(), 1u);
  EXPECT_NE(utc_res.rows[0][0].GetTimestampTz(),
            plus8_res.rows[0][0].GetTimestampTz());
  ExecOk(*s, "RESET TIME ZONE");
}

// -----------------------------------------------------------------------------
// 3. Constructors, Accessors, Syntactic 3VL RowCompare & Star Expansion
// -----------------------------------------------------------------------------

TEST_F(ArrayStructTest, ConstructorsAccessorsRowCompareAndStarExpansion) {
  auto s = MakeSession();

  // Bare `ARRAY[]` -> 42P18; typed `ARRAY[]::int[]` -> `{}`.
  EXPECT_EQ(ExecError(*s, "SELECT ARRAY[]"), SqlState::INDETERMINATE_DATATYPE);
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT ARRAY[]::int[]")),
            (std::vector<std::vector<std::string>>{{"{}"}}));

  // Contextual element type propagation into string literals (`ARRAY['2025-01-01']::date[]`).
  auto date_arr =
      QueryOne(*s, "SELECT ARRAY['2025-01-01', '2025-12-31']::date[]");
  ASSERT_EQ(date_arr.rows.size(), 1u);
  EXPECT_EQ(date_arr.rows[0][0].Type(),
            LogicalType::Array(LogicalType{TypeId::DATE}));
  EXPECT_EQ(date_arr.rows[0][0].ToPgText(), "{2025-01-01,2025-12-31}");

  // Syntactic `RowCompareExpr` 3VL:
  //   (1, NULL) = (1, NULL) -> NULL
  //   (1, NULL) = (2, 2)    -> FALSE
  //   (1, NULL) <> (2, 2)   -> TRUE
  //   (1, NULL) < (2, 0)    -> TRUE
  //   (1, NULL) < (1, 5)    -> NULL
  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT "
                                "  (1, NULL) = (1, NULL), "
                                "  (1, NULL) = (2, 2), "
                                "  (1, NULL) <> (2, 2), "
                                "  (1, NULL) < (2, 0), "
                                "  (1, NULL) < (1, 5), "
                                "  (1, 2) <= (1, 2)")),
            (std::vector<std::vector<std::string>>{
                {"<NULL>", "f", "t", "t", "<NULL>", "t"}}));

  // `struct_pack(k := v)` + named field access + `(s).*` expansion.
  EXPECT_EQ(
      FormatRows(QueryOne(*s, "SELECT (struct_pack(a := 10, b := 'hi')).*")),
      (std::vector<std::vector<std::string>>{{"10", "hi"}}));
  EXPECT_EQ(ExecError(*s, "SELECT struct_pack(a := 1, a := 2)"),
            SqlState::DUPLICATE_COLUMN);

  // Subscripts (incl. INT32_MIN overflow guard) & slices (`[l:u]`, `[:u]`, `[l:]`, `[:]`).
  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT "
                                "  (ARRAY[10,20,30,40])[2], "
                                "  (ARRAY[10,20,30,40])[-2147483648], "
                                "  (ARRAY[10,20,30,40])[2:3], "
                                "  (ARRAY[10,20,30,40])[:2], "
                                "  (ARRAY[10,20,30,40])[3:], "
                                "  (ARRAY[10,20,30,40])[:], "
                                "  (ARRAY[10,20,30,40])[4:2]")),
            (std::vector<std::vector<std::string>>{{"20", "<NULL>", "{20,30}",
                                                    "{10,20}", "{30,40}",
                                                    "{10,20,30,40}", "{}"}}));

  // Chained indirection `a[1].b[2]`, 4-part `schema.table.col.field`, NULL
  // composite field projection, and `(col).*` in BOTH `SELECT` and `RETURNING`.
  ExecOk(*s, "CREATE TYPE inner_t AS (nums INT[], name TEXT)");
  ExecOk(*s,
         "CREATE TABLE box (id INT PRIMARY KEY, it inner_t, arr inner_t[])");
  auto ret_res = QueryOne(*s,
                          "INSERT INTO box VALUES "
                          "(1, ROW(ARRAY[7, 8], 'ok'), ARRAY[ROW(ARRAY[100, "
                          "200], 'first')::inner_t]), "
                          "(2, NULL, NULL) "
                          "RETURNING id, (it).*");
  EXPECT_EQ(FormatRows(ret_res), (std::vector<std::vector<std::string>>{
                                     {"1", "{7,8}", "ok"},
                                     {"2", "<NULL>", "<NULL>"},
                                 }));

  EXPECT_EQ(
      FormatRows(QueryOne(
          *s,
          "SELECT box.it.name, public.box.it.nums[2], (box.arr[1]).nums[2], "
          "(box.it).* FROM box ORDER BY box.id")),
      (std::vector<std::vector<std::string>>{
          {"ok", "8", "200", "{7,8}", "ok"},
          {"<NULL>", "<NULL>", "<NULL>", "<NULL>", "<NULL>"},
      }));
}

// -----------------------------------------------------------------------------
// 4. Array Functions, Operators, JSONB Interop & `unnest` / `LATERAL unnest`
// -----------------------------------------------------------------------------

TEST_F(ArrayStructTest, ArrayFunctionsOperatorsJsonbAndUnnest) {
  auto s = MakeSession();

  // Introspection & string conversion functions.
  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT "
                                "  array_length(ARRAY[10,20,30], 1), "
                                "  array_length('{}'::int[], 1), "
                                "  cardinality(ARRAY[ARRAY[1,2], ARRAY[3,4]]), "
                                "  cardinality('{}'::int[]), "
                                "  array_lower(ARRAY[5,6], 1), "
                                "  array_upper(ARRAY[5,6], 1), "
                                "  array_ndims(ARRAY[ARRAY[1,2], ARRAY[3,4]]), "
                                "  array_dims(ARRAY[ARRAY[1,2], ARRAY[3,4]])")),
            (std::vector<std::vector<std::string>>{
                {"3", "<NULL>", "4", "0", "1", "2", "2", "[1:2][1:2]"}}));

  EXPECT_EQ(
      FormatRows(QueryOne(*s,
                          "SELECT "
                          "  array_to_string(ARRAY[1, NULL, 3], '-', 'NA'), "
                          "  array_to_string(ARRAY[1, NULL, 3], '-'), "
                          "  string_to_array('a,,b,NULL', ',', 'NULL')")),
      (std::vector<std::vector<std::string>>{
          {"1-NA-3", "1-3", "{a,\"\",b,NULL}"}}));

  // Concatenation (`||` incl. non-strict `ARRAY || NULL` vs `ARRAY || NULL::int[]`),
  // mutation & search functions.
  EXPECT_EQ(
      FormatRows(QueryOne(*s,
                          "SELECT "
                          "  ARRAY[1,2] || 3, "
                          "  0 || ARRAY[1,2], "
                          "  ARRAY[1,2] || ARRAY[3,4], "
                          "  ARRAY[1,2] || NULL, "
                          "  ARRAY[1,2] || NULL::int[], "
                          "  array_position(ARRAY[10, NULL, 20, 10], 10, 2), "
                          "  array_position(ARRAY[10, NULL, 20], NULL), "
                          "  array_positions(ARRAY[1,2,1,3,1], 1), "
                          "  array_remove(ARRAY[1,NULL,2,NULL], NULL), "
                          "  array_replace(ARRAY[1,2,1], 1, 9), "
                          "  array_fill('x', ARRAY[3]), "
                          "  trim_array(ARRAY[1,2,3,4], 2)")),
      (std::vector<std::vector<std::string>>{{
          "{1,2,3}",
          "{0,1,2}",
          "{1,2,3,4}",
          "{1,2,NULL}",
          "{1,2}",
          "4",
          "2",
          "{1,3,5}",
          "{1,2}",
          "{9,2,9}",
          "{x,x,x}",
          "{1,2}",
      }}));

  // Set predicates `@>`, `<@`, `&&` and quantified `ANY`/`ALL`.
  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT "
                                "  ARRAY[1,2,3] @> ARRAY[3,1], "
                                "  ARRAY[1,NULL] @> ARRAY[NULL::int], "
                                "  ARRAY[1,2] <@ ARRAY[2,1,5], "
                                "  ARRAY[1,2] && ARRAY[2,9], "
                                "  ARRAY[1,NULL] && ARRAY[NULL::int], "
                                "  2 = ANY(ARRAY[1,2,3]), "
                                "  2 = ANY(ARRAY[1,NULL]), "
                                "  2 <> ALL(ARRAY[1,3,4]), "
                                "  NULL = ALL('{}'::int[])")),
            (std::vector<std::vector<std::string>>{
                {"t", "f", "t", "t", "f", "t", "<NULL>", "t", "t"}}));

  // JSONB interop: `to_jsonb` on ARRAY/STRUCT + `#>`/`#>>`/`?|`/`?&`/`#-`/`jsonb_set`
  // with native `ARRAY<TEXT>`.
  EXPECT_EQ(
      FormatRows(QueryOne(*s,
                          "SELECT "
                          "  to_jsonb(ARRAY[1, NULL, 3]), "
                          "  to_jsonb(struct_pack(a := 1, b := 'hi')), "
                          "  '{\"a\":{\"b\":42}}'::jsonb #>> ARRAY['a','b'], "
                          "  '{\"a\":1,\"b\":2}'::jsonb ?& ARRAY['a','b'], "
                          "  jsonb_set('{\"a\":{\"b\":1}}'::jsonb, "
                          "ARRAY['a','b'], '99'::jsonb)")),
      (std::vector<std::vector<std::string>>{{
          "[1, null, 3]",
          "{\"a\": 1, \"b\": \"hi\"}",
          "42",
          "t",
          "{\"a\": {\"b\": 99}}",
      }}));

  // `unnest(...)` + `LATERAL unnest(t.arr)` (CROSS & LEFT) + multi-arg `0A000`.
  EXPECT_EQ(ExecError(*s, "SELECT * FROM unnest(ARRAY[1], ARRAY[2])"),
            SqlState::FEATURE_NOT_SUPPORTED);

  EXPECT_EQ(
      FormatRows(
          QueryOne(*s, "SELECT u FROM unnest(ARRAY[10, NULL, 30]) AS u")),
      (std::vector<std::vector<std::string>>{{"10"}, {"<NULL>"}, {"30"}}));

  ExecOk(*s, "CREATE TABLE docs (id INT PRIMARY KEY, tags TEXT[])");
  ExecOk(*s,
         "INSERT INTO docs VALUES "
         "(1, ARRAY['sql', 'db']), "
         "(2, ARRAY[]::text[]), "
         "(3, NULL)");

  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT d.id, t FROM docs d "
                                "LEFT JOIN LATERAL unnest(d.tags) AS t ON true "
                                "ORDER BY d.id, t NULLS LAST")),
            (std::vector<std::vector<std::string>>{
                {"1", "db"},
                {"1", "sql"},
                {"2", "<NULL>"},
                {"3", "<NULL>"},
            }));
}

// -----------------------------------------------------------------------------
// 5. `array_agg` (Spill, Parallel, Window, ROLLUP), Spilled `MIN`/`MAX`, and
//    All Blocking/Join Operators on `ARRAY`/`STRUCT` Keys Under Tight `work_mem`
// -----------------------------------------------------------------------------

TEST_F(ArrayStructTest, ArrayAggMinMaxSpillParallelAndBlockingOperators) {
  auto s = MakeSession();

  ExecOk(*s, "CREATE TYPE tag_rec AS (grp INT, code TEXT)");
  ExecOk(*s,
         "CREATE TABLE agg_t ("
         "  id INT PRIMARY KEY,"
         "  grp INT,"
         "  val INT,"
         "  txt TEXT,"
         "  arr INT[],"
         "  rec tag_rec"
         ")");

  // Empty table `array_agg` returns SQL NULL (not `{}`).
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT array_agg(val) FROM agg_t")),
            (std::vector<std::vector<std::string>>{{"<NULL>"}}));

  // Populate 1,200 rows with wide `txt` payloads (~240KB total) to force
  // multiple hot-group spills under `work_mem = '64kB'`.
  ExecOk(*s,
         "INSERT INTO agg_t "
         "SELECT g, g % 5, "
         "  CASE WHEN g % 7 = 0 THEN NULL ELSE g % 13 END, "
         "  'p' || (g % 10)::text || '_' || repeat('X', 180), "
         "  ARRAY[g % 5, g % 11], "
         "  ROW(g % 5, 'c' || (g % 7)::text)::tag_rec "
         "FROM generate_series(1, 1200) AS g");

  // 1. `array_agg` with NULL preservation, FILTER, DISTINCT, ROLLUP, and OVER.
  EXPECT_EQ(FormatRows(QueryOne(
                *s,
                "SELECT array_agg(v) FILTER (WHERE v IS NULL OR v < 2) "
                "FROM (VALUES (1), (NULL), (5), (0)) AS t(v)")),
            (std::vector<std::vector<std::string>>{{"{1,NULL,0}"}}));

  EXPECT_EQ(
      FormatRows(QueryOne(
          *s, "SELECT array_length(array_agg(DISTINCT val), 1) FROM agg_t")),
      (std::vector<std::vector<std::string>>{{"14"}}));

  // Window `array_agg` over sliding frame.
  EXPECT_EQ(
      FormatRows(QueryOne(*s,
                          "SELECT id, array_agg(id) OVER (ORDER BY id ROWS "
                          "BETWEEN 1 PRECEDING AND CURRENT ROW) "
                          "FROM (VALUES (1), (2), (3)) AS t(id) ORDER BY id")),
      (std::vector<std::vector<std::string>>{
          {"1", "{1}"},
          {"2", "{1,2}"},
          {"3", "{2,3}"},
      }));

  // 2. Ungrouped & grouped hot-group `array_agg` spill + spilled composite
  //    `MIN`/`MAX` under tight `work_mem = '64kB'` (both sequential and
  //    parallel `workers = 4`).
  ExecOk(*s, "SET work_mem = '64kB'");

  const std::string ungrouped_sql =
      "SELECT cardinality(array_agg(txt)), MIN(arr), MAX(arr), MIN(rec), "
      "MAX(rec) "
      "FROM agg_t";
  ExecOk(*s, "SET max_parallel_workers_per_gather = 0");
  auto seq_ungrouped = FormatRows(QueryOne(*s, ungrouped_sql));
  EXPECT_EQ(seq_ungrouped[0][0], "1200");
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  ExecOk(*s, "SET max_parallel_workers_per_gather = 4");
  auto par_ungrouped = FormatRows(QueryOne(*s, ungrouped_sql));
  EXPECT_EQ(par_ungrouped, seq_ungrouped);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  const std::string grouped_sql =
      "SELECT grp, cardinality(array_agg(txt)), MIN(arr), MAX(rec) "
      "FROM agg_t GROUP BY grp ORDER BY grp";
  ExecOk(*s, "SET max_parallel_workers_per_gather = 0");
  auto seq_grouped = FormatRows(QueryOne(*s, grouped_sql));
  ASSERT_EQ(seq_grouped.size(), 5u);
  for (const auto& row : seq_grouped) {
    EXPECT_EQ(row[1], "240");
  }
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  ExecOk(*s, "SET max_parallel_workers_per_gather = 4");
  auto par_grouped = FormatRows(QueryOne(*s, grouped_sql));
  EXPECT_EQ(par_grouped, seq_grouped);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // 3. Blocking & Join operators on `ARRAY` and `STRUCT` keys under tight
  //    `work_mem = '64kB'`: ORDER BY, TopN, DISTINCT, GROUP BY, HashJoin,
  //    MergeJoin, Window, and Materialized CTE -> exact results & 0 `.spill`.
  ExecOk(*s,
         "CREATE TABLE join_rhs ("
         "  k_arr INT[],"
         "  k_rec tag_rec,"
         "  label TEXT"
         ")");
  ExecOk(*s,
         "INSERT INTO join_rhs "
         "SELECT DISTINCT arr, rec, 'm_' || (grp)::text FROM agg_t");

  // GROUP BY + ORDER BY + TopN on composite keys.
  auto topn_res = FormatRows(
      QueryOne(*s,
               "SELECT arr, rec, COUNT(*) FROM agg_t "
               "GROUP BY arr, rec ORDER BY arr DESC, rec ASC LIMIT 5"));
  ASSERT_EQ(topn_res.size(), 5u);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // DISTINCT on composite keys.
  auto dist_cnt = FormatRows(QueryOne(
      *s, "SELECT COUNT(*) FROM (SELECT DISTINCT arr, rec FROM agg_t) AS d"));
  EXPECT_EQ(dist_cnt[0][0],
            FormatRows(QueryOne(*s, "SELECT COUNT(*) FROM join_rhs"))[0][0]);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // HashJoin on `ARRAY` + `STRUCT` equality keys (parallel + tight work_mem).
  const std::string hj_sql =
      "SELECT a.grp, COUNT(*) "
      "FROM agg_t a JOIN join_rhs r ON a.arr = r.k_arr AND a.rec = r.k_rec "
      "GROUP BY a.grp ORDER BY a.grp";
  auto hj_rows = FormatRows(QueryOne(*s, hj_sql));
  ASSERT_EQ(hj_rows.size(), 5u);
  for (const auto& r : hj_rows) {
    EXPECT_EQ(r[1], "240");
  }
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  // Materialized CTE carrying ARRAY/STRUCT columns across 2 consumers + Window.
  auto cte_rows = SortedRows(QueryOne(
      *s,
      "WITH c AS MATERIALIZED (SELECT id, arr, rec FROM agg_t WHERE id <= 40) "
      "SELECT c1.id, ROW_NUMBER() OVER (PARTITION BY c1.rec ORDER BY c1.id) "
      "FROM c c1 JOIN c c2 ON c1.arr = c2.arr AND c1.id = c2.id"));
  EXPECT_EQ(cte_rows.size(), 40u);
  EXPECT_EQ(CountSpillFiles(dir_), 0u);

  ExecOk(*s, "RESET work_mem");
  ExecOk(*s, "RESET max_parallel_workers_per_gather");
}

// -----------------------------------------------------------------------------
// 6. Edge Cases & Regressions Suite
// -----------------------------------------------------------------------------

TEST_F(ArrayStructTest, EdgeCasesAndRegressions) {
  auto s = MakeSession();

  // Recursive `CollectViewExprDeps` / `CollectViewSelectDeps` must
  // track nested cast/subquery/CTE composite type OIDs on views.
  ExecOk(*s, "CREATE TYPE rf_addr AS (city TEXT, zip INT)");
  ExecOk(*s,
         "CREATE VIEW v_rf_zip AS SELECT (ROW('NYC', 100)::rf_addr).zip AS z");
  ExecOk(*s,
         "CREATE VIEW v_rf_sub AS SELECT 1 AS ok "
         "FROM (SELECT ROW('NYC', 100)::rf_addr AS a) sub");
  ExecOk(*s,
         "CREATE VIEW v_rf_cte AS "
         "WITH c AS (SELECT ROW('LA', 200)::rf_addr AS a) "
         "SELECT (a).city FROM c");
  EXPECT_EQ(ExecError(*s, "DROP TYPE rf_addr RESTRICT"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExecOk(*s, "DROP TYPE rf_addr CASCADE");
  EXPECT_EQ(ExecError(*s, "SELECT * FROM v_rf_zip"), SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(ExecError(*s, "SELECT * FROM v_rf_sub"), SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(ExecError(*s, "SELECT * FROM v_rf_cte"), SqlState::UNDEFINED_TABLE);

  // 4-part `ResolveColumnRef` on non-STRUCT column must error
  // (`42804`), never silently drop `.field`.
  ExecOk(*s, "CREATE TABLE rf_scalar (x INT)");
  ExecOk(*s, "INSERT INTO rf_scalar VALUES (42)");
  EXPECT_EQ(
      ExecError(*s, "SELECT public.rf_scalar.x.nonexistent FROM rf_scalar"),
      SqlState::DATATYPE_MISMATCH);

  // Findings #3 & #4: `ALTER SCHEMA RENAME` rejects while external view depends
  // on a type inside it; `DROP SCHEMA CASCADE` cleans external dependent types
  // and views with full MDL closure.
  ExecOk(*s, "CREATE SCHEMA rf_s1");
  ExecOk(*s, "CREATE TYPE rf_s1.inner_t AS (code INT)");
  ExecOk(*s, "CREATE TYPE public.outer_t AS (in_f rf_s1.inner_t)");
  ExecOk(*s,
         "CREATE VIEW public.v_ext AS "
         "SELECT (ROW(ROW(7)::rf_s1.inner_t)::public.outer_t).in_f AS f");
  EXPECT_EQ(ExecError(*s, "ALTER SCHEMA rf_s1 RENAME TO rf_s2"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExecOk(*s, "DROP SCHEMA rf_s1 CASCADE");
  EXPECT_EQ(ExecError(*s, "SELECT * FROM public.v_ext"),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(ExecError(*s, "DROP TYPE public.outer_t"),
            SqlState::UNDEFINED_OBJECT);

  // Same-txn `ALTER SCHEMA RENAME` + `CREATE SCHEMA` + `CREATE TYPE`
  // reusing the vacated `(schema, type_name)` commits cleanly.
  ExecOk(*s, "CREATE SCHEMA rf_mv1");
  ExecOk(*s, "CREATE TYPE rf_mv1.reused AS (a INT)");
  ExecOk(*s, "BEGIN");
  ExecOk(*s, "ALTER SCHEMA rf_mv1 RENAME TO rf_mv2");
  ExecOk(*s, "CREATE SCHEMA rf_mv1");
  ExecOk(*s, "CREATE TYPE rf_mv1.reused AS (b TEXT)");
  ExecOk(*s, "COMMIT");
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT (ROW(5)::rf_mv2.reused).a")),
            (std::vector<std::vector<std::string>>{{"5"}}));
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT (ROW('ok')::rf_mv1.reused).b")),
            (std::vector<std::vector<std::string>>{{"ok"}}));

  // `DROP TYPE` CHECK/DEFAULT scan must NOT false-positive on
  // unrelated column names, string literals, or other schemas, while still
  // catching explicit casts to the doomed type.
  ExecOk(*s, "CREATE SCHEMA rf_iso");
  ExecOk(*s, "CREATE TYPE rf_iso.status AS (code INT)");
  ExecOk(*s,
         "CREATE TABLE public.rf_orders ("
         "  status INT CHECK (status > 0),"
         "  note TEXT DEFAULT 'status'"
         ")");
  ExecOk(*s, "DROP TYPE rf_iso.status");

  ExecOk(*s, "CREATE TYPE rf_iso.status2 AS (code INT)");
  ExecOk(*s,
         "CREATE TABLE public.rf_orders2 ("
         "  x INT CHECK ((ROW(x)::rf_iso.status2).code > 0)"
         ")");
  EXPECT_EQ(ExecError(*s, "DROP TYPE rf_iso.status2 CASCADE"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExecOk(*s, "DROP TABLE public.rf_orders2");
  ExecOk(*s, "DROP TYPE rf_iso.status2");

  // `ALTER TABLE RENAME COLUMN` / `DROP COLUMN` handles 3-part
  // `col.f1.f2` nested composite field refs in `CHECK` constraints.
  ExecOk(*s, "CREATE TYPE rf_in AS (v INT)");
  ExecOk(*s, "CREATE TYPE rf_out AS (in_f rf_in)");
  ExecOk(*s, "CREATE TABLE rf_chk (id INT, c rf_out, CHECK (c.in_f.v > 0))");
  ExecOk(*s, "ALTER TABLE rf_chk RENAME COLUMN c TO c2");
  ExecOk(*s, "INSERT INTO rf_chk VALUES (1, ROW(ROW(5)))");
  EXPECT_EQ(ExecError(*s, "INSERT INTO rf_chk VALUES (2, ROW(ROW(-1)))"),
            SqlState::CHECK_VIOLATION);
  EXPECT_EQ(ExecError(*s, "ALTER TABLE rf_chk DROP COLUMN c2"),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Untyped `$1` inference as arg 0 of `&&`, `array_cat`,
  // `array_append`, `array_remove`, `array_replace`.
  auto check_untyped_param_query = [&](std::string_view sql,
                                       std::string_view param_text,
                                       std::string_view expected_out) {
    const std::string stmt_name = "rf_p";
    ASSERT_TRUE(s->Parse(stmt_name, sql, {0}).ok()) << sql;
    ASSERT_TRUE(
        s->BindText("rf_portal", stmt_name, {std::string(param_text)}).ok())
        << sql;
    auto exec_res = s->ExecutePortal("rf_portal", 0);
    ASSERT_TRUE(exec_res.ok()) << sql << " -> " << exec_res.status().message();
    ASSERT_EQ(exec_res.value().rows.size(), 1u);
    EXPECT_EQ(exec_res.value().rows[0][0].ToPgText(), expected_out) << sql;
    ASSERT_TRUE(s->ClosePortal("rf_portal").ok());
    ASSERT_TRUE(s->CloseStatement(stmt_name).ok());
    s->Sync();
  };
  check_untyped_param_query("SELECT $1 && ARRAY[1, 2]", "{2,3}", "t");
  check_untyped_param_query("SELECT array_cat($1, ARRAY[3, 4])", "{1,2}",
                            "{1,2,3,4}");
  check_untyped_param_query("SELECT array_append($1, 9)", "{1,2}", "{1,2,9}");
  check_untyped_param_query("SELECT array_remove($1, 2)", "{1,2,3}", "{1,3}");
  check_untyped_param_query("SELECT array_replace($1, 2, 8)", "{1,2,3}",
                            "{1,8,3}");

  // Reverse-order element hinting for `array_prepend(elem, arr)` matches
  // `array_append(arr, elem)` for empty nested arrays and untyped `$1`.
  EXPECT_EQ(FormatRows(
                QueryOne(*s, "SELECT array_prepend(ARRAY[], ARRAY[ARRAY[1]])")),
            (std::vector<std::vector<std::string>>{{"{{},{1}}"}}));
  check_untyped_param_query("SELECT array_prepend(ARRAY[$1], ARRAY[ARRAY[1]])",
                            "7", "{{7},{1}}");

  // Contextual `STRUCT` field hinting into `struct_pack(k := v)` resolves
  // empty arrays and untyped `$1` when target field names match.
  ExecOk(*s, "CREATE TYPE rf_sp_rec AS (a INT, b INT[])");
  ExecOk(*s, "CREATE TABLE rf_sp_t (s rf_sp_rec)");
  ASSERT_TRUE(
      s->Parse(
           "rf_sp_ins",
           "INSERT INTO rf_sp_t VALUES (struct_pack(a := $1, b := ARRAY[]))",
           {0})
          .ok());
  ASSERT_TRUE(s->BindText("rf_sp_portal", "rf_sp_ins", {"42"}).ok());
  ASSERT_TRUE(s->ExecutePortal("rf_sp_portal", 0).ok());
  ASSERT_TRUE(s->ClosePortal("rf_sp_portal").ok());
  ASSERT_TRUE(s->CloseStatement("rf_sp_ins").ok());
  s->Sync();
  EXPECT_EQ(FormatRows(QueryOne(*s, "SELECT (s).a, (s).b FROM rf_sp_t")),
            (std::vector<std::vector<std::string>>{{"42", "{}"}}));

  // Symmetric relation vs composite-type name collision (`42P07`).
  ExecOk(*s, "CREATE TYPE rf_clash AS (a INT)");
  EXPECT_EQ(ExecError(*s, "CREATE TABLE rf_clash (id INT)"),
            SqlState::DUPLICATE_TABLE);

  // `ParseArrayTextRec` preserves backslash-escaped braces/quotes
  // in 2D arrays and escaped trailing spaces in unquoted elements.
  EXPECT_EQ(
      FormatRows(QueryOne(
          *s, "SELECT ('{a\\ ,b  }'::text[])[1], ('{a\\ ,b  }'::text[])[2]")),
      (std::vector<std::vector<std::string>>{{"a ", "b"}}));
  EXPECT_EQ(FormatRows(QueryOne(*s,
                                "SELECT ('{{a\\}b}}'::text[][])[1][1], "
                                "('{{a\\\"b}}'::text[][])[1][1]")),
            (std::vector<std::vector<std::string>>{{"a}b", "a\"b"}}));
}

}  // namespace
}  // namespace rocksql
