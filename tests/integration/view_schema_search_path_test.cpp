// =============================================================================
// tests/integration/view_schema_search_path_test.cpp
// =============================================================================
//
// end-to-end embedded integration test suite verifying:
//   1. Multi-schema DDL (`CREATE/DROP/ALTER SCHEMA`), `search_path` GUC
//      (`SET [LOCAL]`, `RESET`, `SHOW`, savepoint unwinding, shadowing),
//      `DROP SCHEMA public` persistence across reopen, and `ALTER SCHEMA RENAME`
//      including `SERIAL` default rewriting.
//   2. Read-only `VIEW` lifecycle (`CREATE [OR REPLACE] VIEW`, `DROP VIEW`,
//      `ALTER VIEW RENAME TO`), inline Binder expansion, CTE & `search_path`
//      isolation, CBO predicate pushdown / index selection through views via
//      `EXPLAIN`, DML rejection (`0A000`), and wrong-object-type errors (`42809`).
//   3. View dependency enforcement (`2BP01` RESTRICT vs reverse-topological
//      CASCADE) across `DROP TABLE`, `DROP VIEW`, `DROP SCHEMA`, `ALTER TABLE`
//      (`DROP COLUMN`, `ALTER COLUMN TYPE`, `RENAME TABLE`, `RENAME COLUMN`),
//      transactional DDL savepoint rollback, and RocksDB reopen persistence.
//   4. Concurrent Schema & View closure MDL serialization (`55P03` lock timeout
//      while a reader holds `SHARE` MDL on a view, releasing cleanly on COMMIT).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class ViewSchemaSearchPathTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_p22c_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void OpenDb() {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  void ExpectError(Session& sess, std::string_view sql, SqlState expected) {
    auto res = sess.Execute(sql);
    ASSERT_FALSE(res.ok()) << "Expected error for SQL: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected)
        << "SQL: " << sql << "\n  actual: " << res.status().message();
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Multi-Schema DDL, `search_path` GUC, Shadowing, Savepoints & Reopen
// =============================================================================

TEST_F(ViewSchemaSearchPathTest, MultiSchemaAndSearchPathLifecycle) {
  auto sess = MakeSession();

  // Default search_path is `"$user", public`.
  auto show_def = ExecOk(*sess, "SHOW search_path");
  ASSERT_EQ(show_def.rows.size(), 1u);
  EXPECT_EQ(show_def.rows[0][0].GetText(), "\"$user\", public");

  // Reserved prefix `pg_*` rejected with `42939`.
  ExpectError(*sess, "CREATE SCHEMA pg_custom", SqlState::RESERVED_NAME);
  ExpectError(*sess, "DROP SCHEMA pg_catalog", SqlState::FEATURE_NOT_SUPPORTED);

  // Create schemas, verify IF NOT EXISTS & duplicate `42P06`.
  EXPECT_EQ(ExecOk(*sess, "CREATE SCHEMA s1").command_tag, "CREATE SCHEMA");
  EXPECT_EQ(ExecOk(*sess, "CREATE SCHEMA IF NOT EXISTS s1").command_tag,
            "CREATE SCHEMA");
  ExpectError(*sess, "CREATE SCHEMA s1", SqlState::DUPLICATE_SCHEMA);
  EXPECT_EQ(ExecOk(*sess, "CREATE SCHEMA s2").command_tag, "CREATE SCHEMA");

  // Create tables with same name in `public`, `s1`, `s2` and verify shadowing.
  ExecOk(*sess, "CREATE TABLE public.items (id INT PRIMARY KEY, src TEXT)");
  ExecOk(*sess, "INSERT INTO public.items VALUES (1, 'public')");

  ExecOk(*sess, "SET search_path TO s1, public");
  auto show_s1 = ExecOk(*sess, "SHOW search_path");
  EXPECT_EQ(show_s1.rows[0][0].GetText(), "s1, public");

  // Unqualified CREATE TABLE / SEQUENCE / CTAS land in first existing schema `s1`.
  ExecOk(*sess, "CREATE TABLE items (id SERIAL PRIMARY KEY, src TEXT)");
  ExecOk(*sess, "INSERT INTO items (src) VALUES ('s1')");
  ExecOk(*sess, "CREATE SEQUENCE seq_local START 10");
  ExecOk(*sess, "CREATE TABLE items_copy AS SELECT src FROM items");

  auto q1 = ExecOk(*sess, "SELECT id, src FROM items");
  ASSERT_EQ(q1.rows.size(), 1u);
  EXPECT_EQ(q1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(q1.rows[0][1].GetText(), "s1");

  auto q_seq = ExecOk(*sess, "SELECT nextval('seq_local')");
  ASSERT_EQ(q_seq.rows.size(), 1u);
  EXPECT_EQ(q_seq.rows[0][0].GetInt8(), 10);

  auto q_copy = ExecOk(*sess, "SELECT src FROM s1.items_copy");
  ASSERT_EQ(q_copy.rows.size(), 1u);
  EXPECT_EQ(q_copy.rows[0][0].GetText(), "s1");

  // `SET LOCAL search_path` unwinds on `ROLLBACK TO SAVEPOINT` and `COMMIT`.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET LOCAL search_path = s2, public");
  ExecOk(*sess, "CREATE TABLE items (id INT PRIMARY KEY, src TEXT)");
  ExecOk(*sess, "INSERT INTO items VALUES (2, 's2')");
  ExecOk(*sess, "SAVEPOINT sp1");
  ExecOk(*sess, "SET LOCAL search_path = public");
  EXPECT_EQ(ExecOk(*sess, "SELECT src FROM items").rows[0][0].GetText(),
            "public");
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(ExecOk(*sess, "SELECT src FROM items").rows[0][0].GetText(), "s2");
  ExecOk(*sess, "COMMIT");

  // After COMMIT, session search_path returns to `s1, public`.
  EXPECT_EQ(ExecOk(*sess, "SELECT src FROM items").rows[0][0].GetText(), "s1");

  // `RESET search_path` restores default `"$user", public`.
  ExecOk(*sess, "RESET search_path");
  EXPECT_EQ(ExecOk(*sess, "SHOW search_path").rows[0][0].GetText(),
            "\"$user\", public");
  EXPECT_EQ(ExecOk(*sess, "SELECT src FROM items").rows[0][0].GetText(),
            "public");

  // `ALTER SCHEMA s1 RENAME TO s1_renamed` moves objects and rewrites SERIAL.
  EXPECT_EQ(ExecOk(*sess, "ALTER SCHEMA s1 RENAME TO s1_renamed").command_tag,
            "ALTER SCHEMA");
  ExpectError(*sess, "SELECT * FROM s1.items", SqlState::INVALID_SCHEMA_NAME);
  ExecOk(*sess, "INSERT INTO s1_renamed.items (src) VALUES ('s1_second')");
  auto q_renamed =
      ExecOk(*sess, "SELECT id, src FROM s1_renamed.items ORDER BY id");
  ASSERT_EQ(q_renamed.rows.size(), 2u);
  EXPECT_EQ(q_renamed.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(q_renamed.rows[1][1].GetText(), "s1_second");

  // `DROP SCHEMA RESTRICT` rejects non-empty schema (`2BP01`); `CASCADE` works.
  ExpectError(*sess, "DROP SCHEMA s1_renamed",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  EXPECT_EQ(ExecOk(*sess, "DROP SCHEMA s1_renamed CASCADE").command_tag,
            "DROP SCHEMA");
  EXPECT_EQ(ExecOk(*sess, "DROP SCHEMA IF EXISTS nonexistent_sch").command_tag,
            "DROP SCHEMA");
  ExpectError(*sess, "DROP SCHEMA nonexistent_sch",
              SqlState::INVALID_SCHEMA_NAME);

  // `DROP SCHEMA public CASCADE` persists across database reopen (never
  // resurrects on restart!).
  ExecOk(*sess, "DROP SCHEMA public CASCADE");
  ExpectError(*sess, "CREATE TABLE orphan_tbl (id INT)",
              SqlState::INVALID_SCHEMA_NAME);

  sess.reset();
  OpenDb();
  auto sess2 = MakeSession();
  ExpectError(*sess2, "CREATE TABLE orphan_tbl (id INT)",
              SqlState::INVALID_SCHEMA_NAME);
  EXPECT_EQ(ExecOk(*sess2, "SELECT src FROM s2.items").rows[0][0].GetText(),
            "s2");
}

// =============================================================================
// 2. View Lifecycle, Inline Expansion, Isolation, CBO Pushdown & DML Guards
// =============================================================================

TEST_F(ViewSchemaSearchPathTest, ViewLifecycleExpansionAndCboOptimization) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE SCHEMA s1");
  ExecOk(*sess, "CREATE SCHEMA s2");
  ExecOk(*sess,
         "CREATE TABLE s1.users (id INT PRIMARY KEY, name TEXT, age INT, "
         "city TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_s1_users_age ON s1.users (age)");
  ExecOk(*sess,
         "INSERT INTO s1.users VALUES "
         "(1, 'Alice', 30, 'NYC'), "
         "(2, 'Bob', 22, 'LA'), "
         "(3, 'Carol', 35, 'NYC')");

  ExecOk(*sess, "CREATE TABLE s2.users (id INT PRIMARY KEY, name TEXT)");
  ExecOk(*sess, "INSERT INTO s2.users VALUES (99, 'WrongSchema')");

  // Create view under `search_path = s1` with explicit column aliases.
  ExecOk(*sess, "SET search_path = s1");
  EXPECT_EQ(ExecOk(*sess,
                   "CREATE VIEW adult_users (uid, uname, uage) AS "
                   "SELECT id, name, age FROM users WHERE age >= 25")
                .command_tag,
            "CREATE VIEW");

  // Validation errors on CREATE VIEW: excess column aliases, duplicate column
  // names, and positional parameters.
  ExpectError(*sess, "CREATE VIEW bad_cols (a, b) AS SELECT 1",
              SqlState::SYNTAX_ERROR);
  ExpectError(*sess, "CREATE VIEW dup_cols (a, a) AS SELECT 1, 2",
              SqlState::DUPLICATE_COLUMN);
  ExpectError(*sess, "CREATE VIEW param_v AS SELECT $1",
              SqlState::INDETERMINATE_DATATYPE);

  // Untyped NULL column coerces to TEXT cleanly.
  ExecOk(*sess, "CREATE VIEW null_v AS SELECT NULL AS tag, 42 AS num");
  auto q_null = ExecOk(*sess, "SELECT tag, num FROM null_v");
  ASSERT_EQ(q_null.columns.size(), 2u);
  EXPECT_EQ(q_null.columns[0].type.id, TypeId::TEXT);
  EXPECT_TRUE(q_null.rows[0][0].IsNull());
  EXPECT_EQ(q_null.rows[0][1].GetInt4(), 42);

  // Switch `search_path = s2` (where `s2.users` shadows `s1.users`): querying
  // `s1.adult_users` MUST still bind `users` against `s1.users`!
  ExecOk(*sess, "SET search_path = s2");
  auto q_iso =
      ExecOk(*sess, "SELECT uid, uname FROM s1.adult_users ORDER BY uid");
  ASSERT_EQ(q_iso.rows.size(), 2u);
  EXPECT_EQ(q_iso.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(q_iso.rows[0][1].GetText(), "Alice");
  EXPECT_EQ(q_iso.rows[1][0].GetInt4(), 3);
  EXPECT_EQ(q_iso.rows[1][1].GetText(), "Carol");

  // Outer CTE with the same name as a base table (`users`) MUST NOT leak into
  // the view body (`cte_scope = nullptr`).
  auto q_cte_iso =
      ExecOk(*sess,
             "WITH users AS (SELECT 777 AS id, 'Fake' AS name, 99 AS age) "
             "SELECT uid, uname FROM s1.adult_users ORDER BY uid");
  ASSERT_EQ(q_cte_iso.rows.size(), 2u);
  EXPECT_EQ(q_cte_iso.rows[0][1].GetText(), "Alice");

  // Qualified `s1.adult_users.*` works cleanly.
  auto q_star =
      ExecOk(*sess, "SELECT s1.adult_users.* FROM s1.adult_users ORDER BY uid");
  ASSERT_EQ(q_star.columns.size(), 3u);
  EXPECT_EQ(q_star.columns[0].name, "uid");
  EXPECT_EQ(q_star.columns[1].name, "uname");
  EXPECT_EQ(q_star.columns[2].name, "uage");

  // CBO predicate pushdown, column pruning & base-table PK/secondary index scan
  // through inline view! Seed enough rows so CBO prefers secondary index scan
  // on `age` over a 3-row SeqScan.
  ExecOk(*sess,
         "INSERT INTO s1.users "
         "SELECT g, 'user_' || g::TEXT, 40 + (g % 50), 'BOS' "
         "FROM generate_series(10, 200) AS g");
  ExecOk(*sess, "ANALYZE s1.users");
  auto exp_pk =
      ExecOk(*sess, "EXPLAIN SELECT uname FROM s1.adult_users WHERE uid = 1");
  std::string pk_plan;
  for (const auto& row : exp_pk.rows) {
    pk_plan += row[0].GetText() + "\n";
  }
  EXPECT_NE(pk_plan.find("IndexScan"), std::string::npos) << pk_plan;

  auto exp_idx =
      ExecOk(*sess, "EXPLAIN SELECT uname FROM s1.adult_users WHERE uage = 35");
  std::string idx_plan;
  for (const auto& row : exp_idx.rows) {
    idx_plan += row[0].GetText() + "\n";
  }
  EXPECT_NE(idx_plan.find("idx_s1_users_age"), std::string::npos) << idx_plan;

  // Nested view `v2` referencing `s1.adult_users`.
  ExecOk(*sess, "SET search_path = s1");
  ExecOk(*sess,
         "CREATE VIEW senior_users AS "
         "SELECT uid, uname FROM adult_users WHERE uage = 35");
  auto q_nested = ExecOk(*sess, "SELECT * FROM senior_users");
  ASSERT_EQ(q_nested.rows.size(), 1u);
  EXPECT_EQ(q_nested.rows[0][1].GetText(), "Carol");

  // `CREATE OR REPLACE VIEW`:
  //   - Appending a trailing column succeeds.
  //   - Dropping/renaming/retyping leading columns fails with `42P16`.
  //   - Self-recursion & mutual recursion (`adult_users -> senior_users ->
  //     adult_users`) fail with `42P16`.
  EXPECT_EQ(
      ExecOk(*sess,
             "CREATE OR REPLACE VIEW adult_users (uid, uname, uage, ucity) AS "
             "SELECT id, name, age, city FROM users WHERE age >= 25")
          .command_tag,
      "CREATE VIEW");
  EXPECT_EQ(ExecOk(*sess, "SELECT ucity FROM adult_users WHERE uid = 1")
                .rows[0][0]
                .GetText(),
            "NYC");

  ExpectError(*sess,
              "CREATE OR REPLACE VIEW adult_users (uid, uname) AS "
              "SELECT id, name FROM users",
              SqlState::INVALID_TABLE_DEFINITION);
  ExpectError(*sess,
              "CREATE OR REPLACE VIEW adult_users (id2, uname, uage, ucity) AS "
              "SELECT id, name, age, city FROM users",
              SqlState::INVALID_TABLE_DEFINITION);
  ExpectError(*sess,
              "CREATE OR REPLACE VIEW adult_users (uid, uname, uage, ucity) AS "
              "SELECT id::BIGINT, name, age, city FROM users",
              SqlState::INVALID_TABLE_DEFINITION);
  ExpectError(*sess,
              "CREATE OR REPLACE VIEW adult_users (uid, uname, uage, ucity) AS "
              "SELECT uid, uname, uage, ucity FROM adult_users",
              SqlState::INVALID_TABLE_DEFINITION);
  ExpectError(*sess,
              "CREATE OR REPLACE VIEW adult_users (uid, uname, uage, ucity) AS "
              "SELECT uid, uname, 30, 'X' FROM senior_users",
              SqlState::INVALID_TABLE_DEFINITION);

  // Read-only view DML guards (`0A000`) & wrong-object-type DDL guards (`42809`).
  ExpectError(*sess, "INSERT INTO adult_users VALUES (10, 'Z', 40, 'SF')",
              SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*sess, "UPDATE adult_users SET uname = 'X'",
              SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*sess, "DELETE FROM adult_users WHERE uid = 1",
              SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*sess, "TRUNCATE adult_users", SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*sess, "ANALYZE adult_users", SqlState::FEATURE_NOT_SUPPORTED);

  ExpectError(*sess, "DROP TABLE adult_users", SqlState::WRONG_OBJECT_TYPE);
  ExpectError(*sess, "ALTER TABLE adult_users RENAME TO x",
              SqlState::WRONG_OBJECT_TYPE);
  ExpectError(*sess, "DROP VIEW users", SqlState::WRONG_OBJECT_TYPE);
  ExpectError(*sess, "ALTER VIEW users RENAME TO x",
              SqlState::WRONG_OBJECT_TYPE);
  ExpectError(*sess, "CREATE OR REPLACE VIEW users AS SELECT 1",
              SqlState::WRONG_OBJECT_TYPE);
}

// =============================================================================
// 3. View Dependencies across DROP / ALTER TABLE, Savepoints & Reopen
// =============================================================================

TEST_F(ViewSchemaSearchPathTest, ViewDependenciesDropAlterAndPersistence) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE t (id INT PRIMARY KEY, used_col INT, unused_col TEXT)");
  ExecOk(*sess, "INSERT INTO t VALUES (1, 100, 'drop_me')");
  ExecOk(*sess, "CREATE VIEW v1 AS SELECT id, used_col FROM t");
  ExecOk(*sess, "CREATE VIEW v2 AS SELECT id, used_col * 2 AS doubled FROM v1");
  ExecOk(*sess,
         "CREATE VIEW v3 AS SELECT id, doubled + 1 AS final_val FROM v2");

  // `ALTER TABLE`: unused column can be renamed, altered, and dropped cleanly!
  ExecOk(*sess, "ALTER TABLE t RENAME COLUMN unused_col TO unused_renamed");
  ExecOk(*sess, "ALTER TABLE t ALTER COLUMN unused_renamed TYPE VARCHAR(64)");
  ExecOk(*sess, "ALTER TABLE t DROP COLUMN unused_renamed");

  // `ALTER TABLE` on referenced table / column fails with `2BP01`.
  ExpectError(*sess, "ALTER TABLE t RENAME TO t_new",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "ALTER TABLE t RENAME COLUMN used_col TO used_new",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "ALTER TABLE t ALTER COLUMN used_col TYPE BIGINT",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "ALTER TABLE t DROP COLUMN used_col",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // `DROP TABLE` / `DROP VIEW` / `ALTER VIEW` dependency enforcement (`2BP01`).
  ExpectError(*sess, "DROP TABLE t", SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "DROP VIEW v1", SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "ALTER VIEW v1 RENAME TO v1_new",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Leaf view `v3` CAN be renamed cleanly (no view depends on it).
  EXPECT_EQ(ExecOk(*sess, "ALTER VIEW v3 RENAME TO v3_renamed").command_tag,
            "ALTER VIEW");
  EXPECT_EQ(
      ExecOk(*sess, "SELECT final_val FROM v3_renamed").rows[0][0].GetInt4(),
      201);
  EXPECT_EQ(ExecOk(*sess, "ALTER VIEW IF EXISTS no_such_view RENAME TO x")
                .command_tag,
            "ALTER VIEW");

  // Transactional `SAVEPOINT` + `ALTER TABLE DROP COLUMN ... CASCADE` drops
  // `v3_renamed`, `v2`, `v1` in reverse topological order, and `ROLLBACK TO
  // SAVEPOINT` restores all three views AND `used_col`!
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SAVEPOINT sp_drop_col");
  ExecOk(*sess, "ALTER TABLE t DROP COLUMN used_col CASCADE");
  ExecOk(*sess, "SAVEPOINT sp_chk");
  ExpectError(*sess, "SELECT * FROM v1", SqlState::UNDEFINED_TABLE);
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp_chk");
  ExpectError(*sess, "SELECT * FROM v2", SqlState::UNDEFINED_TABLE);
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp_chk");
  ExpectError(*sess, "SELECT * FROM v3_renamed", SqlState::UNDEFINED_TABLE);
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp_drop_col");
  EXPECT_EQ(
      ExecOk(*sess, "SELECT final_val FROM v3_renamed").rows[0][0].GetInt4(),
      201);
  ExecOk(*sess, "COMMIT");

  // Reopen RocksDB and verify views, dependencies, and query execution survive!
  sess.reset();
  OpenDb();
  auto sess2 = MakeSession();
  EXPECT_EQ(
      ExecOk(*sess2, "SELECT final_val FROM v3_renamed").rows[0][0].GetInt4(),
      201);
  ExpectError(*sess2, "DROP TABLE t", SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // `DROP TABLE t CASCADE` drops all 3 transitive views and `t` atomically.
  EXPECT_EQ(ExecOk(*sess2, "DROP TABLE t CASCADE").command_tag, "DROP TABLE");
  ExpectError(*sess2, "SELECT * FROM v1", SqlState::UNDEFINED_TABLE);
  ExpectError(*sess2, "SELECT * FROM v2", SqlState::UNDEFINED_TABLE);
  ExpectError(*sess2, "SELECT * FROM v3_renamed", SqlState::UNDEFINED_TABLE);
}

// =============================================================================
// 4. Concurrent Schema & View Closure MDL Serialization
// =============================================================================

TEST_F(ViewSchemaSearchPathTest, ConcurrentViewAndSchemaMdlSerialization) {
  auto s1 = MakeSession();
  auto s2 = MakeSession();

  ExecOk(*s1, "CREATE SCHEMA app");
  ExecOk(*s1, "CREATE TABLE app.base_t (id INT PRIMARY KEY, v INT)");
  ExecOk(*s1, "INSERT INTO app.base_t VALUES (1, 10)");
  ExecOk(*s1, "CREATE VIEW app.v_base AS SELECT id, v FROM app.base_t");

  // Session 1 holds `SHARE` MDL on `app.v_base`, `app.base_t`, and schema `app`.
  ExecOk(*s1, "BEGIN");
  auto r1 = ExecOk(*s1, "SELECT v FROM app.v_base WHERE id = 1");
  ASSERT_EQ(r1.rows.size(), 1u);
  EXPECT_EQ(r1.rows[0][0].GetInt4(), 10);

  // Session 2 with short `lock_timeout` must fail with `55P03` on conflicting
  // `DROP VIEW`, `DROP TABLE ... CASCADE`, and `DROP SCHEMA ... CASCADE`.
  ExecOk(*s2, "SET lock_timeout = '100ms'");
  ExpectError(*s2, "DROP VIEW app.v_base", SqlState::LOCK_NOT_AVAILABLE);
  ExpectError(*s2, "DROP TABLE app.base_t CASCADE",
              SqlState::LOCK_NOT_AVAILABLE);
  ExpectError(*s2, "DROP SCHEMA app CASCADE", SqlState::LOCK_NOT_AVAILABLE);

  // Once Session 1 commits, Session 2's `DROP SCHEMA app CASCADE` succeeds!
  ExecOk(*s1, "COMMIT");
  EXPECT_EQ(ExecOk(*s2, "DROP SCHEMA app CASCADE").command_tag, "DROP SCHEMA");
}

// =============================================================================
// 5. Edge Cases & Regressions Suite
// =============================================================================

TEST_F(ViewSchemaSearchPathTest, EdgeCasesAndRegressions) {
  auto sess = MakeSession();

  // Concurrent/back-to-back `DROP SCHEMA public` + `CREATE SCHEMA s2`
  // on a freshly opened DB never resurrects `public` upon reopen.
  {
    auto s_a = MakeSession();
    auto s_b = MakeSession();
    std::thread t1([&]() { (void)s_a->Execute("DROP SCHEMA public"); });
    std::thread t2([&]() { (void)s_b->Execute("CREATE SCHEMA s_concurrent"); });
    t1.join();
    t2.join();
  }
  sess.reset();
  OpenDb();
  sess = MakeSession();
  // `public` MUST remain dropped and `s_concurrent` MUST exist!
  ExpectError(*sess, "CREATE TABLE orphan (id INT)",
              SqlState::INVALID_SCHEMA_NAME);
  ExecOk(*sess, "CREATE SCHEMA public");
  ExecOk(*sess, "DROP SCHEMA s_concurrent");

  // `ALTER TABLE ADD COLUMN... SERIAL` followed by `ALTER SCHEMA
  // RENAME TO` rewrites the synthesized `nextval(...)` default cleanly.
  ExecOk(*sess, "CREATE SCHEMA ser_old");
  ExecOk(*sess, "CREATE TABLE ser_old.t (v INT)");
  ExecOk(*sess, "ALTER TABLE ser_old.t ADD COLUMN id SERIAL");
  ExecOk(*sess, "ALTER SCHEMA ser_old RENAME TO ser_new");
  ExecOk(*sess, "INSERT INTO ser_new.t (v) VALUES (10), (20)");
  auto ser_rows = ExecOk(*sess, "SELECT id, v FROM ser_new.t ORDER BY id");
  ASSERT_EQ(ser_rows.rows.size(), 2u);
  EXPECT_EQ(ser_rows.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(ser_rows.rows[1][0].GetInt4(), 2);

  // `ALTER TABLE ADD COLUMN... REFERENCES parent` under RR/SER
  // resolves `parent` via `search_path` for `GuardPostSnapshotWrites` (`40001`).
  ExecOk(*sess, "CREATE SCHEMA fk_s");
  ExecOk(*sess, "CREATE TABLE fk_s.parent (id INT PRIMARY KEY)");
  ExecOk(*sess, "INSERT INTO fk_s.parent VALUES (1), (2)");
  ExecOk(*sess, "CREATE TABLE fk_s.child (cid INT PRIMARY KEY)");
  ExecOk(*sess, "INSERT INTO fk_s.child VALUES (10)");
  {
    auto s_rr = MakeSession();
    auto s_w = MakeSession();
    ExecOk(*s_rr, "SET search_path = fk_s, public");
    ExecOk(*s_rr, "BEGIN ISOLATION LEVEL REPEATABLE READ");
    ExecOk(*s_rr, "SELECT * FROM fk_s.child");
    // Concurrent writer deletes parent row `1` after `s_rr` pinned its snapshot.
    ExecOk(*s_w, "DELETE FROM fk_s.parent WHERE id = 1");
    ExpectError(*s_rr,
                "ALTER TABLE fk_s.child ADD COLUMN pid INT DEFAULT 1 "
                "REFERENCES parent(id)",
                SqlState::SERIALIZATION_FAILURE);
    ExecOk(*s_rr, "ROLLBACK");
  }

  // `pg_table_is_visible` matches `Catalog::ResolveRelation` on
  // user table shadowing virtual `pg_catalog` AND ignores index names in an
  // earlier schema when checking table visibility.
  ExecOk(*sess, "CREATE TABLE public.pg_tablespace (id INT PRIMARY KEY)");
  EXPECT_TRUE(
      ExecOk(*sess,
             "SELECT pg_table_is_visible('public.pg_tablespace'::regclass)")
          .rows[0][0]
          .GetBool());
  ExecOk(*sess, "SET search_path = pg_catalog, public");
  EXPECT_FALSE(
      ExecOk(*sess,
             "SELECT pg_table_is_visible('public.pg_tablespace'::regclass)")
          .rows[0][0]
          .GetBool());
  ExecOk(*sess, "RESET search_path");

  ExecOk(*sess, "CREATE SCHEMA idx_s");
  ExecOk(*sess, "CREATE TABLE idx_s.base (a INT)");
  ExecOk(*sess, "CREATE INDEX dup_nm ON idx_s.base (a)");
  ExecOk(*sess, "CREATE TABLE public.dup_nm (x INT)");
  ExecOk(*sess, "SET search_path = idx_s, public");
  EXPECT_TRUE(
      ExecOk(*sess, "SELECT pg_table_is_visible('public.dup_nm'::regclass)")
          .rows[0][0]
          .GetBool());
  ExecOk(*sess, "RESET search_path");

  // `pg_get_viewdef(text)` handles quoted identifiers, embedded
  // dots, whitespace, and case folding identically to `regclass`.
  ExecOk(*sess, "CREATE SCHEMA \"MySchema\"");
  ExecOk(*sess, "CREATE VIEW \"MySchema\".\"My.View\" AS SELECT 7 AS n");
  ExecOk(*sess, "CREATE VIEW public.lower_v AS SELECT 8 AS m");
  auto vd_q =
      ExecOk(*sess, "SELECT pg_get_viewdef(' \"MySchema\".\"My.View\" ')");
  EXPECT_NE(vd_q.rows[0][0].GetText().find("SELECT"), std::string::npos);
  auto vd_u = ExecOk(*sess, "SELECT pg_get_viewdef('LOWER_V')");
  EXPECT_NE(vd_u.rows[0][0].GetText().find("SELECT"), std::string::npos);

  // `CREATE VIEW` with unreferenced `WITH` CTE still records
  // column-level `dep_table_cols`, blocking `ALTER TABLE DROP/RENAME/TYPE`.
  ExecOk(*sess, "CREATE TABLE cte_base (a INT, b INT)");
  ExecOk(*sess,
         "CREATE VIEW cte_unused_v AS "
         "WITH unused_c AS (SELECT b FROM cte_base) SELECT 1 AS ok");
  ExpectError(*sess, "ALTER TABLE cte_base DROP COLUMN b",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "ALTER TABLE cte_base RENAME COLUMN b TO b2",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExpectError(*sess, "ALTER TABLE cte_base ALTER COLUMN b TYPE BIGINT",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  // Column `a` is truly unreferenced even in the CTE, so dropping it succeeds!
  ExecOk(*sess, "ALTER TABLE cte_base DROP COLUMN a");
  EXPECT_EQ(ExecOk(*sess, "SELECT ok FROM cte_unused_v").rows[0][0].GetInt4(),
            1);

  // Unqualified `DROP TABLE [IF EXISTS] pg_class` returns `42809`.
  ExpectError(*sess, "DROP TABLE pg_class", SqlState::WRONG_OBJECT_TYPE);
  ExpectError(*sess, "DROP TABLE IF EXISTS pg_class",
              SqlState::WRONG_OBJECT_TYPE);

  // Recursive CTE `LIMIT` / `OFFSET` subqueries inside a `CREATE VIEW` must
  // propagate `view_expand_state` so view dependencies on referenced tables
  // are recorded and enforced on `DROP TABLE`.
  ExecOk(*sess, "CREATE TABLE rcte_dep_tbl (id INT PRIMARY KEY)");
  ExecOk(*sess, "INSERT INTO rcte_dep_tbl VALUES (2)");
  ExecOk(*sess,
         "CREATE VIEW rcte_dep_v AS "
         "WITH RECURSIVE r(n) AS ("
         "  SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5 "
         "  ORDER BY n LIMIT (SELECT MAX(id) FROM rcte_dep_tbl)"
         ") SELECT n FROM r");
  EXPECT_EQ(
      ExecOk(*sess, "SELECT COUNT(*) FROM rcte_dep_v").rows[0][0].GetInt8(), 2);
  ExpectError(*sess, "DROP TABLE rcte_dep_tbl",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  ExecOk(*sess, "DROP VIEW rcte_dep_v");
  ExecOk(*sess, "DROP TABLE rcte_dep_tbl");
}

TEST_F(ViewSchemaSearchPathTest, ConcurrentZeroTlsContextIsolation) {
  auto setup = MakeSession();

  // Seed two schemas with identically named tables (`items`) and a view in
  // `public` bound against `s_east` via `created_search_path`.
  ExecOk(*setup, "CREATE SCHEMA s_east");
  ExecOk(*setup, "CREATE SCHEMA s_west");
  ExecOk(*setup,
         "CREATE TABLE s_east.items (id INT PRIMARY KEY, label TEXT NOT NULL)");
  ExecOk(*setup,
         "CREATE TABLE s_west.items (id INT PRIMARY KEY, label TEXT NOT NULL)");

  ExecOk(*setup, "BEGIN");
  for (int i = 1; i <= 200; ++i) {
    ExecOk(*setup, "INSERT INTO s_east.items VALUES (" + std::to_string(i) +
                       ", 'east')");
    ExecOk(*setup, "INSERT INTO s_west.items VALUES (" + std::to_string(i) +
                       ", 'west')");
  }
  ExecOk(*setup, "COMMIT");

  ExecOk(*setup, "SET search_path = s_east, public");
  ExecOk(*setup,
         "CREATE VIEW public.v_east AS "
         "SELECT COUNT(*) AS cnt, MIN(label) AS lbl FROM items");
  ExecOk(*setup, "RESET search_path");

  // Launch 4 concurrent sessions sharing the same `Database`, interleaving
  // distinct `TimeZone`s, distinct `search_path`s (including explicit empty
  // `SET search_path = ''`), view expansion, parallel scans, `pg_catalog`
  // virtual scans, and uncommitted transactional DDL RYOW.
  constexpr int kIterations = 20;
  std::atomic<bool> failed{false};

  auto check = [&](bool cond, const std::string& msg) {
    if (!cond) {
      failed.store(true, std::memory_order_relaxed);
      ADD_FAILURE() << msg;
    }
  };

  // Worker 0: `Asia/Shanghai` (+08), `search_path = s_east, public`, parallel
  // scans enabled.
  std::thread t_east([&]() {
    auto s = MakeSession();
    ExecOk(*s, "SET TimeZone = 'Asia/Shanghai'");
    ExecOk(*s, "SET search_path = s_east, public");
    ExecOk(*s, "SET max_parallel_workers_per_gather = 2");
    ExecOk(*s, "SET parallel_setup_cost = 0");
    ExecOk(*s, "SET parallel_tuple_cost = 0");

    for (int i = 0; i < kIterations && !failed.load(); ++i) {
      auto r_tz = ExecOk(
          *s,
          "SELECT label, "
          "EXTRACT(HOUR FROM '2026-06-15 00:00:00+00'::timestamptz)::INT "
          "FROM items WHERE id = 1");
      check(r_tz.rows.size() == 1u && r_tz.rows[0][0].GetText() == "east" &&
                r_tz.rows[0][1].GetInt4() == 8,
            "east session observed wrong schema or timezone");

      auto r_agg = ExecOk(*s, "SELECT COUNT(*), MIN(label) FROM items");
      check(r_agg.rows.size() == 1u && r_agg.rows[0][0].GetInt8() == 200 &&
                r_agg.rows[0][1].GetText() == "east",
            "east parallel scan returned unexpected result");

      auto r_vis =
          ExecOk(*s,
                 "SELECT pg_table_is_visible('s_east.items'::regclass), "
                 "pg_table_is_visible('s_west.items'::regclass)");
      check(r_vis.rows.size() == 1u && r_vis.rows[0][0].GetBool() &&
                !r_vis.rows[0][1].GetBool(),
            "east pg_table_is_visible mismatch");

      auto r_cat = ExecOk(*s,
                          "SELECT COUNT(*) FROM pg_catalog.pg_class "
                          "WHERE relname = 'ryow_tmp'");
      check(r_cat.rows.size() == 1u && r_cat.rows[0][0].GetInt8() == 0,
            "east session observed uncommitted ryow_tmp");
    }
  });

  // Worker 1: `America/New_York` (EDT -04 in June), `search_path = s_west`,
  // expanding `public.v_east` (which must keep resolving `s_east.items`).
  std::thread t_west([&]() {
    auto s = MakeSession();
    ExecOk(*s, "SET TimeZone = 'America/New_York'");
    ExecOk(*s, "SET search_path = s_west, public");

    for (int i = 0; i < kIterations && !failed.load(); ++i) {
      auto r_tz = ExecOk(
          *s,
          "SELECT label, "
          "EXTRACT(HOUR FROM '2026-06-15 00:00:00+00'::timestamptz)::INT "
          "FROM items WHERE id = 1");
      check(r_tz.rows.size() == 1u && r_tz.rows[0][0].GetText() == "west" &&
                r_tz.rows[0][1].GetInt4() == 20,
            "west session observed wrong schema or timezone");

      auto r_view = ExecOk(*s, "SELECT cnt, lbl FROM public.v_east");
      check(r_view.rows.size() == 1u && r_view.rows[0][0].GetInt8() == 200 &&
                r_view.rows[0][1].GetText() == "east",
            "view expansion did not preserve created_search_path");

      auto r_cur = ExecOk(*s, "SELECT current_schema()");
      check(r_cur.rows.size() == 1u && r_cur.rows[0][0].GetText() == "s_west",
            "west current_schema mismatch");
    }
  });

  // Worker 2: explicit empty `search_path = ''` + `UTC` (must never fall back
  // to `public` while still allowing qualified view expansion).
  std::thread t_empty([&]() {
    auto s = MakeSession();
    ExecOk(*s, "SET TimeZone = 'UTC'");
    ExecOk(*s, "SET search_path = ''");

    for (int i = 0; i < kIterations && !failed.load(); ++i) {
      auto r_cur = ExecOk(*s, "SELECT current_schema()");
      check(r_cur.rows.size() == 1u && r_cur.rows[0][0].IsNull(),
            "empty search_path leaked non-null current_schema");

      auto r_tz = ExecOk(
          *s,
          "SELECT EXTRACT(HOUR FROM '2026-06-15 00:00:00+00'::timestamptz)"
          "::INT");
      check(r_tz.rows.size() == 1u && r_tz.rows[0][0].GetInt4() == 0,
            "UTC session observed wrong timezone");

      auto bad_create = s->Execute("CREATE TABLE orphan_empty_sp (id INT)");
      check(
          !bad_create.ok() &&
              bad_create.status().sql_state() == SqlState::INVALID_SCHEMA_NAME,
          "empty search_path unexpectedly permitted unqualified CREATE TABLE");

      auto r_view = ExecOk(*s, "SELECT cnt, lbl FROM public.v_east");
      check(r_view.rows.size() == 1u && r_view.rows[0][0].GetInt8() == 200 &&
                r_view.rows[0][1].GetText() == "east",
            "qualified view expansion failed under empty caller search_path");
    }
  });

  // Worker 3: transactional DDL RYOW + virtual `pg_class` scan + rollback.
  std::thread t_ryow([&]() {
    auto s = MakeSession();
    ExecOk(*s, "SET TimeZone = 'UTC'");

    for (int i = 0; i < kIterations && !failed.load(); ++i) {
      ExecOk(*s, "BEGIN");
      ExecOk(*s, "CREATE TABLE ryow_tmp (id INT PRIMARY KEY, v INT)");
      ExecOk(*s, "INSERT INTO ryow_tmp VALUES (1, 99)");

      auto r_val = ExecOk(*s, "SELECT v FROM ryow_tmp");
      check(r_val.rows.size() == 1u && r_val.rows[0][0].GetInt4() == 99,
            "ryow session failed to read uncommitted table");

      auto r_cat = ExecOk(*s,
                          "SELECT relname FROM pg_catalog.pg_class "
                          "WHERE relname = 'ryow_tmp'");
      check(r_cat.rows.size() == 1u && r_cat.rows[0][0].GetText() == "ryow_tmp",
            "ryow session did not see uncommitted table in pg_class");

      ExecOk(*s, "ROLLBACK");

      auto r_gone = ExecOk(*s,
                           "SELECT COUNT(*) FROM pg_catalog.pg_class "
                           "WHERE relname = 'ryow_tmp'");
      check(r_gone.rows.size() == 1u && r_gone.rows[0][0].GetInt8() == 0,
            "ryow_tmp leaked after ROLLBACK");
    }
  });

  t_east.join();
  t_west.join();
  t_empty.join();
  t_ryow.join();

  EXPECT_FALSE(failed.load());
}

}  // namespace
}  // namespace rocksql
