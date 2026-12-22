// =============================================================================
// tests/integration/generated_columns_test.cpp — GENERATED ALWAYS AS STORED
// End-to-End Integration Tests
// =============================================================================
//
// Verifies PostgreSQL-compatible `GENERATED ALWAYS AS (<expr>) STORED` columns:
//   - `CREATE TABLE`, `INSERT` (omitted, positional `DEFAULT`, `SELECT`,
//     `DEFAULT VALUES`, `RETURNING`), `UPDATE` automatic recomputation,
//     `NOT NULL` / `CHECK` validation, and `428C9` explicit write rejection.
//   - Base column -> generated column -> PK / UNIQUE index dirty cascade on
//     `UPDATE` (Review Focus #1) including `UpdatePlanBuffer` and
//     `ColumnPruning`.
//   - `INSERT ... ON CONFLICT DO UPDATE`, `COPY FROM` (default list, `428C9`
//     explicit list, `COPY ... WHERE`), `FK ON UPDATE CASCADE`, and PAX
//     columnar replica synchronization.
//   - `ALTER TABLE ADD COLUMN` backfill rewrite, `RENAME COLUMN`, `DROP COLUMN`
//     (`RESTRICT` `2BP01` vs `CASCADE`), `ALTER COLUMN ... DROP EXPRESSION [IF
//     EXISTS]`, `VIRTUAL` `0A000` / non-immutable `42P17` rejections, and
//     `pg_attribute` / `pg_attrdef` introspection.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class GeneratedColumnsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_gen_cols_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.copy_allowed_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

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
    ASSERT_FALSE(res.ok()) << "Expected SQL failure for: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected)
        << "SQL: " << sql << "\n  actual: " << res.status().message();
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(GeneratedColumnsTest, CreateInsertUpdateAndReturning) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE users ("
         "  id INT PRIMARY KEY,"
         "  doc JSONB NOT NULL,"
         "  email TEXT GENERATED ALWAYS AS (doc ->> 'email') STORED NOT NULL,"
         "  age INT GENERATED ALWAYS AS (CAST(doc ->> 'age' AS INT)) STORED "
         "    CHECK (age >= 0)"
         ")");

  // Omitted generated columns + RETURNING sees computed values.
  {
    auto r = ExecOk(*sess,
                    "INSERT INTO users (id, doc) VALUES "
                    "(1, '{\"email\":\"alice@x.com\",\"age\":30}'::jsonb) "
                    "RETURNING id, email, age");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(r.rows[0][1].GetText(), "alice@x.com");
    EXPECT_EQ(r.rows[0][2].GetInt4(), 30);
  }

  // Positional VALUES with DEFAULT keyword for generated columns succeeds.
  ExecOk(
      *sess,
      "INSERT INTO users VALUES "
      "(2, '{\"email\":\"bob@x.com\",\"age\":22}'::jsonb, DEFAULT, DEFAULT)");

  // INSERT ... SELECT omitting generated columns succeeds.
  ExecOk(*sess,
         "INSERT INTO users (id, doc) "
         "SELECT 3, '{\"email\":\"carol@x.com\",\"age\":40}'::jsonb");

  // Explicit non-DEFAULT write into generated column rejected with 428C9.
  ExpectError(*sess,
              "INSERT INTO users (id, doc, email) VALUES "
              "(4, '{\"email\":\"d@x.com\"}'::jsonb, 'override@x.com')",
              SqlState::GENERATED_ALWAYS);
  ExpectError(
      *sess,
      "INSERT INTO users VALUES "
      "(4, '{\"email\":\"d@x.com\"}'::jsonb, 'override@x.com', DEFAULT)",
      SqlState::GENERATED_ALWAYS);
  ExpectError(*sess, "UPDATE users SET email = 'hack@x.com' WHERE id = 1",
              SqlState::GENERATED_ALWAYS);

  // UPDATE modifying base `doc` recomputes `email` and `age` + enforces CHECK.
  {
    auto r = ExecOk(*sess,
                    "UPDATE users SET doc['age'] = '31'::jsonb, "
                    "doc['email'] = '\"alice2@x.com\"'::jsonb "
                    "WHERE id = 1 RETURNING email, age");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetText(), "alice2@x.com");
    EXPECT_EQ(r.rows[0][1].GetInt4(), 31);
  }

  // UPDATE SET gen_col = DEFAULT is allowed (no-op recompute).
  ExecOk(*sess, "UPDATE users SET email = DEFAULT WHERE id = 1");

  // CHECK constraint on generated column catches negative age after UPDATE.
  ExpectError(*sess, "UPDATE users SET doc['age'] = '-5'::jsonb WHERE id = 1",
              SqlState::CHECK_VIOLATION);

  // NOT NULL constraint on generated column catches missing email key.
  ExpectError(*sess,
              "INSERT INTO users (id, doc) VALUES (5, '{\"age\":10}'::jsonb)",
              SqlState::NOT_NULL_VIOLATION);

  auto verify = ExecOk(*sess, "SELECT id, email, age FROM users ORDER BY id");
  ASSERT_EQ(verify.rows.size(), 3u);
  EXPECT_EQ(verify.rows[0][1].GetText(), "alice2@x.com");
  EXPECT_EQ(verify.rows[0][2].GetInt4(), 31);
  EXPECT_EQ(verify.rows[1][1].GetText(), "bob@x.com");
  EXPECT_EQ(verify.rows[2][1].GetText(), "carol@x.com");
}

TEST_F(GeneratedColumnsTest, BaseColToGeneratedColToPkAndUniqueIndexCascade) {
  auto sess = db_->CreateSession();

  // Review Focus #1: Generated column participates in UNIQUE index & PK.
  ExecOk(*sess,
         "CREATE TABLE accounts ("
         "  id INT PRIMARY KEY,"
         "  doc JSONB NOT NULL,"
         "  email TEXT GENERATED ALWAYS AS (doc ->> 'email') STORED UNIQUE,"
         "  tenant_key TEXT GENERATED ALWAYS AS "
         "    (lower(doc ->> 'tenant')) STORED"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_tenant_key ON accounts (tenant_key)");

  ExecOk(*sess,
         "INSERT INTO accounts (id, doc) VALUES "
         "(1, '{\"email\":\"a@x.com\",\"tenant\":\"Acme\"}'::jsonb),"
         "(2, '{\"email\":\"b@x.com\",\"tenant\":\"Beta\"}'::jsonb)");

  // Duplicate generated unique key rejected on INSERT.
  ExpectError(*sess,
              "INSERT INTO accounts (id, doc) VALUES "
              "(3, '{\"email\":\"a@x.com\",\"tenant\":\"Gamma\"}'::jsonb)",
              SqlState::UNIQUE_VIOLATION);

  // Updating base `doc` cascades into UNIQUE `email` (collision -> 23505).
  ExpectError(*sess,
              "UPDATE accounts SET doc['email'] = '\"b@x.com\"'::jsonb "
              "WHERE id = 1",
              SqlState::UNIQUE_VIOLATION);

  // Multi-row swap via base `doc` must route through UpdatePlanBuffer cleanly.
  ExecOk(*sess,
         "UPDATE accounts SET doc = CASE WHEN id = 1 "
         "  THEN '{\"email\":\"b@x.com\",\"tenant\":\"Beta\"}'::jsonb "
         "  ELSE '{\"email\":\"a@x.com\",\"tenant\":\"Acme\"}'::jsonb END");

  // Index lookup on `email` and `tenant_key` reflects swapped generated values.
  auto r1 = ExecOk(*sess,
                   "SELECT id, email, tenant_key FROM accounts "
                   "WHERE email = 'b@x.com'");
  ASSERT_EQ(r1.rows.size(), 1u);
  EXPECT_EQ(r1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(r1.rows[0][2].GetText(), "beta");

  // Table with generated column as PRIMARY KEY itself.
  ExecOk(*sess,
         "CREATE TABLE kv_gen_pk ("
         "  doc JSONB NOT NULL,"
         "  k TEXT GENERATED ALWAYS AS (doc ->> 'k') STORED PRIMARY KEY"
         ")");
  ExecOk(
      *sess,
      "INSERT INTO kv_gen_pk (doc) VALUES ('{\"k\":\"k1\",\"v\":1}'::jsonb)");
  ExecOk(*sess,
         "UPDATE kv_gen_pk SET doc['k'] = '\"k2\"'::jsonb WHERE k = 'k1'");
  auto r2 = ExecOk(*sess, "SELECT k, doc ->> 'v' FROM kv_gen_pk");
  ASSERT_EQ(r2.rows.size(), 1u);
  EXPECT_EQ(r2.rows[0][0].GetText(), "k2");
  EXPECT_EQ(r2.rows[0][1].GetText(), "1");
}

TEST_F(GeneratedColumnsTest, OnConflictCopyFkCascadeAndPaxSync) {
  auto sess = db_->CreateSession();

  // 1. ON CONFLICT DO UPDATE recomputes generated columns.
  ExecOk(*sess,
         "CREATE TABLE upsert_t ("
         "  id INT PRIMARY KEY,"
         "  doc JSONB NOT NULL,"
         "  tag TEXT GENERATED ALWAYS AS (doc ->> 'tag') STORED UNIQUE"
         ")");
  ExecOk(
      *sess,
      "INSERT INTO upsert_t (id, doc) VALUES (1, '{\"tag\":\"v1\"}'::jsonb)");
  ExecOk(*sess,
         "INSERT INTO upsert_t (id, doc) VALUES (1, '{\"tag\":\"v2\"}'::jsonb) "
         "ON CONFLICT (id) DO UPDATE SET doc = EXCLUDED.doc");
  auto r_up = ExecOk(*sess, "SELECT id, tag FROM upsert_t WHERE tag = 'v2'");
  ASSERT_EQ(r_up.rows.size(), 1u);
  EXPECT_EQ(r_up.rows[0][0].GetInt4(), 1);

  // 2. COPY FROM: default column list skips generated col, COPY WHERE sees it,
  //    explicit generated col rejected with 428C9.
  ExecOk(*sess,
         "CREATE TABLE copy_t ("
         "  id INT PRIMARY KEY,"
         "  price INT NOT NULL,"
         "  doubled INT GENERATED ALWAYS AS (price * 2) STORED"
         ")");
  const std::filesystem::path csv_path = db_dir_ / "copy_gen.csv";
  {
    std::ofstream ofs(csv_path);
    ofs << "1,10\n2,25\n3,5\n";
  }
  ExecOk(*sess, "COPY copy_t FROM '" + csv_path.string() +
                    "' WITH (FORMAT csv) WHERE doubled >= 20");
  auto r_cp =
      ExecOk(*sess, "SELECT id, price, doubled FROM copy_t ORDER BY id");
  ASSERT_EQ(r_cp.rows.size(), 2u);
  EXPECT_EQ(r_cp.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(r_cp.rows[0][2].GetInt4(), 20);
  EXPECT_EQ(r_cp.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(r_cp.rows[1][2].GetInt4(), 50);

  ExpectError(*sess,
              "COPY copy_t (id, price, doubled) FROM '" + csv_path.string() +
                  "' WITH (FORMAT csv)",
              SqlState::GENERATED_ALWAYS);

  // 3. FK ON UPDATE CASCADE recomputes child generated column + child index.
  ExecOk(*sess, "CREATE TABLE parent_t (pid INT PRIMARY KEY)");
  ExecOk(*sess,
         "CREATE TABLE child_t ("
         "  cid INT PRIMARY KEY,"
         "  pid INT REFERENCES parent_t(pid) ON UPDATE CASCADE,"
         "  pid_tag TEXT GENERATED ALWAYS AS ('p_' || CAST(pid AS TEXT)) STORED"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_child_tag ON child_t (pid_tag)");
  ExecOk(*sess, "INSERT INTO parent_t VALUES (10)");
  ExecOk(*sess, "INSERT INTO child_t (cid, pid) VALUES (1, 10)");
  ExecOk(*sess, "UPDATE parent_t SET pid = 20 WHERE pid = 10");
  auto r_fk = ExecOk(
      *sess, "SELECT cid, pid, pid_tag FROM child_t WHERE pid_tag = 'p_20'");
  ASSERT_EQ(r_fk.rows.size(), 1u);
  EXPECT_EQ(r_fk.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(r_fk.rows[0][1].GetInt4(), 20);

  // 4. PAX columnar replica syncs generated columns cleanly.
  ExecOk(*sess, "ALTER TABLE copy_t SET (columnar_mode = 'replica')");
  auto r_pax = ExecOk(*sess, "SELECT SUM(doubled) FROM copy_t");
  ASSERT_EQ(r_pax.rows.size(), 1u);
  EXPECT_EQ(r_pax.rows[0][0].GetInt8(), 70);
}

TEST_F(GeneratedColumnsTest, AlterTableLifecycleAndPgCatalog) {
  auto sess = db_->CreateSession();

  // VIRTUAL / omitted storage rejected with 0A000; non-immutable / chaining
  // rejected with 42P17.
  ExpectError(
      *sess,
      "CREATE TABLE bad_v (id INT, x INT GENERATED ALWAYS AS (id + 1) VIRTUAL)",
      SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(
      *sess,
      "CREATE TABLE bad_default_v (id INT, x INT GENERATED ALWAYS AS (id + 1))",
      SqlState::FEATURE_NOT_SUPPORTED);
  ExpectError(*sess,
              "CREATE TABLE bad_vol (id INT, x DOUBLE PRECISION GENERATED "
              "ALWAYS AS (random()) STORED)",
              SqlState::INVALID_OBJECT_DEFINITION);
  ExpectError(*sess,
              "CREATE TABLE bad_chain ("
              "  id INT,"
              "  a INT GENERATED ALWAYS AS (id + 1) STORED,"
              "  b INT GENERATED ALWAYS AS (a + 1) STORED)",
              SqlState::INVALID_OBJECT_DEFINITION);

  ExecOk(*sess, "CREATE TABLE items (id INT PRIMARY KEY, doc JSONB)");
  ExecOk(*sess,
         "INSERT INTO items VALUES "
         "(1, '{\"sku\":\"s1\"}'::jsonb), (2, '{\"sku\":\"s2\"}'::jsonb)");

  // ALTER TABLE ADD COLUMN ... GENERATED STORED backfills existing rows.
  ExecOk(*sess,
         "ALTER TABLE items ADD COLUMN sku TEXT "
         "GENERATED ALWAYS AS (doc ->> 'sku') STORED");
  {
    auto r = ExecOk(*sess, "SELECT id, sku FROM items ORDER BY id");
    ASSERT_EQ(r.rows.size(), 2u);
    EXPECT_EQ(r.rows[0][1].GetText(), "s1");
    EXPECT_EQ(r.rows[1][1].GetText(), "s2");
  }

  // pg_attribute & pg_attrdef introspection.
  {
    auto r = ExecOk(*sess,
                    "SELECT a.attname, a.atthasdef, a.attgenerated, d.adbin "
                    "FROM pg_attribute a "
                    "JOIN pg_class c ON c.oid = a.attrelid "
                    "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND "
                    "d.adnum = a.attnum "
                    "WHERE c.relname = 'items' AND a.attname = 'sku'");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_TRUE(r.rows[0][1].GetBool());
    EXPECT_EQ(r.rows[0][2].GetText(), "s");
    EXPECT_FALSE(r.rows[0][3].IsNull());
  }

  // SET/DROP DEFAULT on generated column rejected.
  ExpectError(*sess, "ALTER TABLE items ALTER COLUMN sku SET DEFAULT 'x'",
              SqlState::WRONG_OBJECT_TYPE);
  ExpectError(*sess, "ALTER TABLE items ALTER COLUMN sku DROP DEFAULT",
              SqlState::WRONG_OBJECT_TYPE);

  // RENAME COLUMN referenced by generated column rewrites generated_expr_sql.
  ExecOk(*sess, "ALTER TABLE items RENAME COLUMN doc TO payload");
  ExecOk(
      *sess,
      "INSERT INTO items (id, payload) VALUES (3, '{\"sku\":\"s3\"}'::jsonb)");
  {
    auto r = ExecOk(*sess, "SELECT sku FROM items WHERE id = 3");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetText(), "s3");
  }

  // DROP COLUMN RESTRICT fails with 2BP01 while generated column depends on it.
  ExpectError(*sess, "ALTER TABLE items DROP COLUMN payload RESTRICT",
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // DROP EXPRESSION converts generated column into ordinary stored column.
  ExecOk(*sess, "ALTER TABLE items ALTER COLUMN sku DROP EXPRESSION");
  ExecOk(*sess, "ALTER TABLE items ALTER COLUMN sku DROP EXPRESSION IF EXISTS");
  ExpectError(*sess, "ALTER TABLE items ALTER COLUMN sku DROP EXPRESSION",
              SqlState::WRONG_OBJECT_TYPE);
  ExecOk(*sess, "UPDATE items SET sku = 'manual_s1' WHERE id = 1");
  {
    auto r = ExecOk(*sess, "SELECT sku FROM items WHERE id = 1");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetText(), "manual_s1");
  }

  // Now DROP COLUMN CASCADE test on a fresh dependent generated column.
  ExecOk(*sess,
         "ALTER TABLE items ADD COLUMN sku2 TEXT "
         "GENERATED ALWAYS AS (payload ->> 'sku') STORED");
  ExecOk(*sess, "ALTER TABLE items DROP COLUMN payload CASCADE");
  auto r_after = ExecOk(*sess, "SELECT id, sku FROM items WHERE id = 1");
  ASSERT_EQ(r_after.rows.size(), 1u);
  EXPECT_EQ(r_after.rows[0][1].GetText(), "manual_s1");
}

}  // namespace
}  // namespace rocksql
