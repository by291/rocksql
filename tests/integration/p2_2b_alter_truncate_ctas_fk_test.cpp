// =============================================================================
// tests/integration/p2_2b_alter_truncate_ctas_fk_test.cpp
// =============================================================================
//
// End-to-end embedded integration suite for Phase 2.2b:
//   - Task 3: `CREATE TABLE ... REFERENCES`, `DROP TABLE / DROP INDEX [RESTRICT
//     | CASCADE]`, `TRUNCATE [RESTART|CONTINUE IDENTITY] [RESTRICT|CASCADE]`,
//     and `CREATE TABLE AS [WITH [NO] DATA] [IF NOT EXISTS]`
//   - Task 4: Full `ALTER TABLE` actions, multi-action rollback, keyless table
//     evolution, PK add/drop, and `min_compatible_read_ts` snapshot guard
//   - Task 5: `FkEnforcer` runtime enforcement, cross-type lossless checks,
//     all 5 referential actions, self-FK/cycles, and SI write-skew concurrency
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "common/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct P22bTestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P22bTestDb(std::string_view suffix) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p2_2b_test_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    Open();
  }

  ~P22bTestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  void Open() {
    session.reset();
    db.reset();
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  QueryResult MustExec(std::string_view sql) {
    auto res = session->Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecStatus(std::string_view sql) {
    auto res = session->Execute(sql);
    return res.ok() ? Status::Ok() : res.status();
  }

  static QueryResult MustExecOn(Session* s, std::string_view sql) {
    auto res = s->Execute(sql);
    EXPECT_TRUE(res.ok()) << sql << " -> " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  static Status ExecStatusOn(Session* s, std::string_view sql) {
    auto res = s->Execute(sql);
    return res.ok() ? Status::Ok() : res.status();
  }
};

TEST(P22bAlterTruncateCtasFkTest, CreateTableForeignKeysAndDropCascadeRestrict) {
  P22bTestDb env("fk_ddl_drop_cascade");

  // 1. Parent with explicit named PK, UNIQUE constraint, standalone UNIQUE
  //    index, and a non-unique column.
  env.MustExec(
      "CREATE TABLE parents ("
      "  id INT CONSTRAINT parents_custom_pk PRIMARY KEY,"
      "  code TEXT UNIQUE,"
      "  alt_id BIGINT,"
      "  note TEXT"
      ")");
  env.MustExec("CREATE UNIQUE INDEX idx_parents_alt ON parents (alt_id)");

  // Invalid FK specs: non-unique parent column -> 42830, incompatible type ->
  // 42804, duplicate constraint name -> 42710, omitted ref cols on keyless
  // parent -> 42830.
  EXPECT_EQ(env.ExecStatus(
                   "CREATE TABLE bad1 (id INT PRIMARY KEY, n TEXT REFERENCES "
                   "parents(note))")
                .sql_state(),
            SqlState::INVALID_FOREIGN_KEY);
  EXPECT_EQ(env.ExecStatus(
                   "CREATE TABLE bad2 (id INT PRIMARY KEY, p TEXT REFERENCES "
                   "parents(id))")
                .sql_state(),
            SqlState::DATATYPE_MISMATCH);
  EXPECT_EQ(env.ExecStatus(
                   "CREATE TABLE bad3 (id INT PRIMARY KEY, a INT, "
                   "CONSTRAINT bad3_pkey FOREIGN KEY (a) REFERENCES parents(id))")
                .sql_state(),
            SqlState::DUPLICATE_OBJECT);

  env.MustExec("CREATE TABLE keyless_p (id INT)");
  EXPECT_EQ(env.ExecStatus(
                   "CREATE TABLE bad4 (id INT PRIMARY KEY, pid INT REFERENCES "
                   "keyless_p)")
                .sql_state(),
            SqlState::INVALID_FOREIGN_KEY);

  // 2. Valid inline, table-level, parent-omitted PK, cross-type INT4->INT8,
  //    and self-referencing FKs.
  env.MustExec(
      "CREATE TABLE children ("
      "  id INT PRIMARY KEY,"
      "  pid INT REFERENCES parents ON DELETE CASCADE,"
      "  pcode TEXT REFERENCES parents(code) ON DELETE SET NULL,"
      "  palt INT REFERENCES parents(alt_id) ON UPDATE RESTRICT,"
      "  self_id INT REFERENCES children(id)"
      ")");

  auto c_tbl = env.db->catalog()->GetTable("public", "children").value();
  ASSERT_EQ(c_tbl->foreign_keys.size(), 4u);
  EXPECT_EQ(c_tbl->foreign_keys[0].name, "children_pid_fkey");
  EXPECT_EQ(c_tbl->foreign_keys[0].on_delete, ForeignKeyAction::CASCADE);
  EXPECT_EQ(c_tbl->foreign_keys[3].ref_table_id, c_tbl->table_id);

  // 3. DROP INDEX RESTRICT vs CASCADE on standalone vs constraint-backed unique
  //    indexes.
  EXPECT_EQ(env.ExecStatus("DROP INDEX idx_parents_alt").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  EXPECT_EQ(env.ExecStatus("DROP INDEX parents_code_key CASCADE").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Standalone unique index DROP INDEX ... CASCADE strips referencing FK from
  // `children` cleanly (and supports transactional rollback!).
  env.MustExec("BEGIN");
  env.MustExec("DROP INDEX idx_parents_alt CASCADE");
  env.MustExec("ROLLBACK");
  EXPECT_EQ(env.db->catalog()->GetTable("public", "children").value()->foreign_keys.size(),
            4u);

  env.MustExec("DROP INDEX idx_parents_alt CASCADE");
  EXPECT_EQ(env.db->catalog()->GetTable("public", "children").value()->foreign_keys.size(),
            3u);

  // 4. DROP TABLE RESTRICT vs CASCADE + multi-table DROP TABLE.
  EXPECT_EQ(env.ExecStatus("DROP TABLE parents").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Transactional DROP TABLE CASCADE + ROLLBACK restores both parent and child FKs.
  env.MustExec("BEGIN");
  env.MustExec("DROP TABLE parents CASCADE");
  EXPECT_FALSE(env.ExecStatus("SELECT * FROM parents").ok());
  env.MustExec("ROLLBACK");
  EXPECT_TRUE(env.ExecStatus("SELECT * FROM parents").ok());
  EXPECT_EQ(env.db->catalog()->GetTable("public", "children").value()->foreign_keys.size(),
            3u);

  // Committed DROP TABLE parents CASCADE strips parent FKs from `children`
  // while keeping `children` and its self-FK intact!
  env.MustExec("DROP TABLE parents CASCADE");
  auto c_after = env.db->catalog()->GetTable("public", "children").value();
  ASSERT_EQ(c_after->foreign_keys.size(), 1u);
  EXPECT_EQ(c_after->foreign_keys[0].ref_table_id, c_after->table_id);

  // Multi-table DROP TABLE parent, child together succeeds even without CASCADE.
  env.MustExec("CREATE TABLE p2 (id INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE c2 (id INT PRIMARY KEY, pid INT REFERENCES p2(id))");
  env.MustExec("DROP TABLE p2, c2");
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "p2").ok());
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "c2").ok());

  // Persistence across reopen.
  env.Open();
  auto c_reopened = env.db->catalog()->GetTable("public", "children").value();
  ASSERT_EQ(c_reopened->foreign_keys.size(), 1u);
}

TEST(P22bAlterTruncateCtasFkTest, TruncateIdentityCascadeRollbackAndMvcc) {
  P22bTestDb env("truncate_suite");

  env.MustExec(
      "CREATE TABLE p (id SERIAL PRIMARY KEY, v INT)");
  env.MustExec("CREATE INDEX idx_p_v ON p (v)");
  env.MustExec(
      "CREATE TABLE c (id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY, "
      "pid INT REFERENCES p(id))");
  env.MustExec(
      "CREATE TABLE gc (id INT PRIMARY KEY, cid INT REFERENCES c(id))");

  env.MustExec("INSERT INTO p (v) VALUES (10), (20)");
  env.MustExec("INSERT INTO c (pid) VALUES (1), (2)");
  env.MustExec("INSERT INTO gc VALUES (100, 1)");

  // 1. TRUNCATE RESTRICT on referenced parent fails with 0A000.
  EXPECT_EQ(env.ExecStatus("TRUNCATE TABLE p").sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // 2. Transactional TRUNCATE ... RESTART IDENTITY CASCADE + ROLLBACK restores
  //    both rows and sequence state!
  env.MustExec("BEGIN");
  EXPECT_EQ(env.MustExec("TRUNCATE TABLE p RESTART IDENTITY CASCADE").command_tag,
            "TRUNCATE TABLE");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM p").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM c").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM gc").rows[0][0].GetInt8(), 0);
  env.MustExec("ROLLBACK");

  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM p").rows[0][0].GetInt8(), 2);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM c").rows[0][0].GetInt8(), 2);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM gc").rows[0][0].GetInt8(), 1);
  // Sequence was NOT restarted after ROLLBACK -> next insert gets id = 3.
  env.MustExec("INSERT INTO p (v) VALUES (30)");
  EXPECT_EQ(env.MustExec("SELECT MAX(id) FROM p").rows[0][0].GetInt4(), 3);

  // 3. MVCC isolation: older REPEATABLE READ snapshot (pinned on an unrelated
  //    table so it does not hold `SHARE` MDL on `p`) still sees pre-truncate
  //    rows after another session commits TRUNCATE!
  env.MustExec("CREATE TABLE other_t (id INT PRIMARY KEY)");
  auto reader = env.db->CreateSession();
  P22bTestDb::MustExecOn(reader.get(),
                         "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  P22bTestDb::MustExecOn(reader.get(), "SELECT COUNT(*) FROM other_t");

  // Commit TRUNCATE RESTART IDENTITY CASCADE on main session.
  env.MustExec("TRUNCATE TABLE p RESTART IDENTITY CASCADE");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM p").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM c").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM gc").rows[0][0].GetInt8(), 0);

  // Older snapshot still sees all 3 pre-truncate rows!
  EXPECT_EQ(
      P22bTestDb::MustExecOn(reader.get(), "SELECT COUNT(*) FROM p")
          .rows[0][0]
          .GetInt8(),
      3);
  P22bTestDb::MustExecOn(reader.get(), "COMMIT");

  // Sequence restarted -> new inserts start back at 1!
  env.MustExec("INSERT INTO p (v) VALUES (99)");
  EXPECT_EQ(env.MustExec("SELECT id, v FROM p WHERE v = 99").rows[0][0].GetInt4(),
            1);

  // 4. REPEATABLE READ TRUNCATE observing post-snapshot committed write -> 40001.
  auto rr_trunc = env.db->CreateSession();
  P22bTestDb::MustExecOn(rr_trunc.get(),
                         "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  // Pin snapshot with a read on another table or scalar query.
  P22bTestDb::MustExecOn(rr_trunc.get(), "SELECT COUNT(*) FROM gc");
  env.MustExec("INSERT INTO p (v) VALUES (100)");
  EXPECT_EQ(P22bTestDb::ExecStatusOn(rr_trunc.get(), "TRUNCATE TABLE p CASCADE")
                .sql_state(),
            SqlState::SERIALIZATION_FAILURE);
  P22bTestDb::MustExecOn(rr_trunc.get(), "ROLLBACK");
}

TEST(P22bAlterTruncateCtasFkTest, CreateTableAsSelectInferenceAndRollback) {
  P22bTestDb env("ctas_suite");

  env.MustExec("CREATE TABLE src (id INT PRIMARY KEY, name TEXT, score DOUBLE PRECISION)");
  env.MustExec("INSERT INTO src VALUES (1, 'a', 10.5), (2, 'b', 20.0), (3, 'c', NULL)");

  // 1. Basic CTAS with inferred column names, NULL -> TEXT coercion, and
  //    `SELECT <n>` command tag.
  auto res1 = env.MustExec(
      "CREATE TABLE snap1 AS SELECT id, name, NULL AS tag FROM src WHERE id <= 2 ORDER BY id");
  EXPECT_EQ(res1.command_tag, "SELECT 2");
  auto q1 = env.MustExec("SELECT id, name, tag FROM snap1 ORDER BY id");
  ASSERT_EQ(q1.rows.size(), 2u);
  EXPECT_EQ(q1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(q1.rows[0][1].GetText(), "a");
  EXPECT_TRUE(q1.rows[0][2].IsNull());
  EXPECT_EQ(env.db->catalog()->GetTable("public", "snap1").value()->columns[2].type.id,
            TypeId::TEXT);

  // 2. Explicit column alias list (partial leading override allowed, excess rejected).
  auto res2 = env.MustExec("CREATE TABLE snap2 (k) AS SELECT id, name FROM src");
  EXPECT_EQ(res2.command_tag, "SELECT 3");
  EXPECT_EQ(env.MustExec("SELECT k, name FROM snap2 ORDER BY k").rows.size(), 3u);
  EXPECT_EQ(env.ExecStatus("CREATE TABLE bad_alias (a, b, c) AS SELECT 1, 2")
                .sql_state(),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(env.ExecStatus("CREATE TABLE dup_alias (a, a) AS SELECT 1, 2")
                .sql_state(),
            SqlState::DUPLICATE_COLUMN);

  // 3. WITH NO DATA creates empty table with inferred schema and tag `SELECT 0`.
  auto res3 = env.MustExec("CREATE TABLE snap_empty AS SELECT id, score FROM src WITH NO DATA");
  EXPECT_EQ(res3.command_tag, "SELECT 0");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM snap_empty").rows[0][0].GetInt8(), 0);

  // 4. IF NOT EXISTS skips BOTH table creation and query execution (no 1/0 error).
  auto res4 = env.MustExec("CREATE TABLE IF NOT EXISTS snap1 AS SELECT 1 / 0");
  EXPECT_EQ(res4.command_tag, "SELECT 0");

  // 5. Mid-query runtime error rolls back table creation cleanly (standalone &
  //    inside BEGIN ... SAVEPOINT).
  EXPECT_EQ(env.ExecStatus("CREATE TABLE failed_ctas AS SELECT 1 / 0").sql_state(),
            SqlState::DIVISION_BY_ZERO);
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "failed_ctas").ok());

  env.MustExec("BEGIN");
  env.MustExec("SAVEPOINT sp_ctas");
  EXPECT_EQ(env.ExecStatus("CREATE TABLE failed_ctas2 AS SELECT 1 / 0").sql_state(),
            SqlState::DIVISION_BY_ZERO);
  env.MustExec("ROLLBACK TO SAVEPOINT sp_ctas");
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "failed_ctas2").ok());
  env.MustExec("CREATE TABLE ok_ctas AS SELECT id FROM src");
  env.MustExec("COMMIT");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM ok_ctas").rows[0][0].GetInt8(), 3);
}

TEST(P22bAlterTruncateCtasFkTest,
     AlterTableMetadataActionsAddDropColumnTypeRewriteAndPkRoundTrip) {
  P22bTestDb env("alter_table_full");

  // 1. Keyed table: RENAME TABLE (preserves PK name), RENAME COLUMN (rewrites
  //    CHECK constraint), SET/DROP DEFAULT, SET/DROP NOT NULL.
  env.MustExec(
      "CREATE TABLE items ("
      "  id INT PRIMARY KEY,"
      "  price INT DEFAULT 10 CHECK (price > 0),"
      "  label TEXT"
      ")");
  env.MustExec("INSERT INTO items VALUES (1, 20, 'a'), (2, 30, NULL)");

  // RENAME TABLE preserves `items_pkey` (matching PostgreSQL).
  EXPECT_EQ(env.MustExec("ALTER TABLE items RENAME TO products").command_tag,
            "ALTER TABLE");
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "items").ok());
  auto prod_tbl = env.db->catalog()->GetTable("public", "products").value();
  EXPECT_EQ(prod_tbl->EffectivePkName(), "items_pkey");

  // RENAME COLUMN rewrites CHECK constraint (`price > 0` -> `cost > 0`).
  env.MustExec("ALTER TABLE products RENAME COLUMN price TO cost");
  EXPECT_EQ(env.ExecStatus("INSERT INTO products VALUES (3, -5, 'bad')")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  env.MustExec("INSERT INTO products VALUES (3, 40, 'c')");

  // SET NOT NULL rejects when NULL exists (`label` has NULL on row 2), then
  // succeeds after backfilling.
  EXPECT_EQ(env.ExecStatus("ALTER TABLE products ALTER COLUMN label SET NOT NULL")
                .sql_state(),
            SqlState::NOT_NULL_VIOLATION);
  env.MustExec("UPDATE products SET label = 'b' WHERE id = 2");
  env.MustExec("ALTER TABLE products ALTER COLUMN label SET NOT NULL");
  EXPECT_EQ(env.ExecStatus("INSERT INTO products VALUES (4, 50, NULL)")
                .sql_state(),
            SqlState::NOT_NULL_VIOLATION);

  // DROP NOT NULL fails on PK column (`42P16`) and succeeds on regular column.
  EXPECT_EQ(env.ExecStatus("ALTER TABLE products ALTER COLUMN id DROP NOT NULL")
                .sql_state(),
            SqlState::INVALID_TABLE_DEFINITION);
  env.MustExec("ALTER TABLE products ALTER COLUMN label DROP NOT NULL");

  // SET DEFAULT / DROP DEFAULT.
  env.MustExec("ALTER TABLE products ALTER COLUMN cost SET DEFAULT 99");
  env.MustExec("INSERT INTO products (id) VALUES (4)");
  EXPECT_EQ(
      env.MustExec("SELECT cost FROM products WHERE id = 4").rows[0][0].GetInt4(),
      99);
  env.MustExec("ALTER TABLE products ALTER COLUMN cost DROP DEFAULT");
  env.MustExec("INSERT INTO products (id) VALUES (5)");
  EXPECT_TRUE(
      env.MustExec("SELECT cost FROM products WHERE id = 5").rows[0][0].IsNull());

  // 2. ADD COLUMN (with DEFAULT, SERIAL, CHECK, UNIQUE, IF NOT EXISTS) +
  //    DROP COLUMN (RESTRICT vs CASCADE, last column rejection).
  env.MustExec(
      "ALTER TABLE products "
      "  ADD COLUMN IF NOT EXISTS qty INT DEFAULT 7 NOT NULL CHECK (qty >= 0), "
      "  ADD COLUMN seq_no SERIAL UNIQUE");
  auto qty_res = env.MustExec("SELECT qty, seq_no FROM products ORDER BY id");
  ASSERT_EQ(qty_res.rows.size(), 5u);
  EXPECT_EQ(qty_res.rows[0][0].GetInt4(), 7);
  EXPECT_EQ(qty_res.rows[0][1].GetInt4(), 1);
  EXPECT_EQ(qty_res.rows[4][1].GetInt4(), 5);

  // IF NOT EXISTS on existing column is a clean no-op.
  env.MustExec("ALTER TABLE products ADD COLUMN IF NOT EXISTS qty INT");

  // DROP COLUMN RESTRICT fails when referenced by CHECK/UNIQUE, CASCADE drops
  // dependent constraint + index + owned sequence cleanly!
  EXPECT_EQ(env.ExecStatus("ALTER TABLE products DROP COLUMN seq_no").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  env.MustExec("ALTER TABLE products DROP COLUMN seq_no CASCADE");
  EXPECT_FALSE(
      env.db->catalog()->GetSequence("public", "products_seq_no_seq").ok());

  // 3. ALTER COLUMN TYPE [USING <expr>] including CHECK re-validation, index
  //    rebuild & PK rebuild!
  env.MustExec("CREATE INDEX idx_prod_cost ON products (cost)");
  // Row 5 has `cost IS NULL`; `COALESCE(cost, 0) * 10` produces 0 which
  // violates the renamed `CHECK (cost > 0)` constraint (`23514`).
  EXPECT_EQ(
      env.ExecStatus(
             "ALTER TABLE products ALTER COLUMN cost TYPE BIGINT "
             "USING COALESCE(cost, 0) * 10")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  env.MustExec(
      "ALTER TABLE products ALTER COLUMN cost TYPE BIGINT USING COALESCE(cost, 1) * 10");
  auto cost_res =
      env.MustExec("SELECT cost FROM products WHERE id = 1");
  EXPECT_EQ(cost_res.rows[0][0].GetInt8(), 200);
  // Index query works after rebuild with fresh index_id.
  EXPECT_EQ(
      env.MustExec("SELECT id FROM products WHERE cost = 300").rows[0][0].GetInt4(),
      2);

  // PK column type change (INT4 -> BIGINT).
  env.MustExec("ALTER TABLE products ALTER COLUMN id TYPE BIGINT");
  EXPECT_EQ(
      env.MustExec("SELECT id FROM products WHERE id = 3").rows[0][0].GetInt8(),
      3);

  // 4. Keyless (`_rowid`) table evolution: ADD COLUMN / DROP COLUMN keep hidden
  //    `_rowid` trailing, plus ADD PRIMARY KEY -> DROP CONSTRAINT -> ADD PRIMARY KEY!
  env.MustExec("CREATE TABLE kl (a INT, b TEXT)");
  env.MustExec("INSERT INTO kl VALUES (10, 'x'), (20, 'y')");
  env.MustExec("ALTER TABLE kl ADD COLUMN c INT DEFAULT 1");
  env.MustExec("ALTER TABLE kl DROP COLUMN b");
  auto kl_rows = env.MustExec("SELECT a, c FROM kl ORDER BY a");
  ASSERT_EQ(kl_rows.rows.size(), 2u);
  EXPECT_EQ(kl_rows.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(kl_rows.rows[0][1].GetInt4(), 1);
  EXPECT_TRUE(env.db->catalog()->GetTable("public", "kl").value()->has_hidden_rowid);

  // Reject dropping the last remaining user column (`42P16`).
  env.MustExec("ALTER TABLE kl DROP COLUMN c");
  EXPECT_EQ(env.ExecStatus("ALTER TABLE kl DROP COLUMN a").sql_state(),
            SqlState::INVALID_TABLE_DEFINITION);

  // ADD PRIMARY KEY migrates `_rowid` -> explicit PK (and rebuilds indexes),
  // DROP CONSTRAINT migrates explicit PK -> `_rowid` (keeping NOT NULL!),
  // and re-ADD PRIMARY KEY migrates back cleanly!
  env.MustExec("CREATE INDEX idx_kl_a ON kl (a)");
  env.MustExec("ALTER TABLE kl ADD CONSTRAINT kl_pk PRIMARY KEY (a)");
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "kl").value()->has_hidden_rowid);
  EXPECT_EQ(env.MustExec("SELECT a FROM kl WHERE a = 20").rows[0][0].GetInt4(), 20);

  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_pk");
  auto kl_after_drop = env.db->catalog()->GetTable("public", "kl").value();
  EXPECT_TRUE(kl_after_drop->has_hidden_rowid);
  EXPECT_FALSE(kl_after_drop->columns[0].nullable);  // PG keeps NOT NULL!

  env.MustExec("ALTER TABLE kl ADD PRIMARY KEY (a)");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM kl").rows[0][0].GetInt8(), 2);

  // 5. ADD CONSTRAINT CHECK / UNIQUE / FOREIGN KEY + DROP CONSTRAINT.
  env.MustExec("ALTER TABLE kl ADD CONSTRAINT kl_chk CHECK (a >= 10)");
  EXPECT_EQ(env.ExecStatus("ALTER TABLE kl ADD CONSTRAINT kl_bad CHECK (a > 15)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  env.MustExec("ALTER TABLE kl ADD CONSTRAINT kl_uq UNIQUE (a)");
  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_uq");
  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_chk");

  env.MustExec("CREATE TABLE p_fk (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_fk VALUES (10), (20)");
  env.MustExec(
      "ALTER TABLE kl ADD CONSTRAINT kl_fk FOREIGN KEY (a) REFERENCES p_fk(id)");
  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_fk");

  // 6. Multi-action ALTER TABLE mid-statement rollback inside BEGIN + SAVEPOINT.
  env.MustExec("BEGIN");
  env.MustExec("SAVEPOINT sp_alt");
  EXPECT_EQ(
      env.ExecStatus(
             "ALTER TABLE kl ADD COLUMN bad_col INT DEFAULT 5, "
             "ADD CONSTRAINT bad_chk CHECK (bad_col > 10)")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  env.MustExec("ROLLBACK TO SAVEPOINT sp_alt");
  EXPECT_FALSE(
      env.db->catalog()->GetTable("public", "kl").value()->FindColumnIndex("bad_col").has_value());
  env.MustExec("COMMIT");

  // 7. Concurrent older REPEATABLE READ snapshot hitting `min_compatible_read_ts`
  //    after row-rewriting ALTER TABLE returns clean `40001` (never RowCodec error).
  env.MustExec("CREATE TABLE anchor (id INT PRIMARY KEY)");
  auto old_rr = env.db->CreateSession();
  P22bTestDb::MustExecOn(old_rr.get(),
                         "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  P22bTestDb::MustExecOn(old_rr.get(), "SELECT COUNT(*) FROM anchor");

  env.MustExec("ALTER TABLE kl ADD COLUMN extra TEXT DEFAULT 'ok'");
  EXPECT_EQ(P22bTestDb::ExecStatusOn(old_rr.get(), "SELECT * FROM kl").sql_state(),
            SqlState::SERIALIZATION_FAILURE);
  P22bTestDb::MustExecOn(old_rr.get(), "ROLLBACK");
  old_rr.reset();

  // 8. Survives RocksDB restart cleanly.
  env.Open();
  auto kl_reopened = env.MustExec("SELECT a, extra FROM kl ORDER BY a");
  ASSERT_EQ(kl_reopened.rows.size(), 2u);
  EXPECT_EQ(kl_reopened.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(kl_reopened.rows[0][1].GetText(), "ok");
}

// =============================================================================
// Task 5: FOREIGN KEY Runtime Validation, Cross-Type Lossless Probes & Upsert
// =============================================================================

TEST(P22bAlterTruncateCtasFkTest, ForeignKeyChildValidationCrossTypeAndOnConflict) {
  P22bTestDb env("fk_runtime_child_crosstype");

  // 1. Basic child INSERT / UPDATE + MATCH SIMPLE composite NULL handling.
  env.MustExec("CREATE TABLE p (k1 INT, k2 TEXT, PRIMARY KEY (k1, k2))");
  env.MustExec("INSERT INTO p VALUES (1, 'a'), (2, 'b')");
  env.MustExec(
      "CREATE TABLE c ("
      "  id INT PRIMARY KEY, "
      "  pk1 INT, "
      "  pk2 TEXT, "
      "  note TEXT, "
      "  FOREIGN KEY (pk1, pk2) REFERENCES p (k1, k2)"
      ")");

  env.MustExec("INSERT INTO c VALUES (1, 1, 'a', 'ok')");
  // MATCH SIMPLE: partial or all NULL passes without matching parent.
  env.MustExec("INSERT INTO c VALUES (2, 1, NULL, 'partial_null')");
  env.MustExec("INSERT INTO c VALUES (3, NULL, 'zzz', 'partial_null2')");
  env.MustExec("INSERT INTO c VALUES (4, NULL, NULL, 'all_null')");

  // Missing parent rejected (`23503`).
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO c VALUES (5, 99, 'a', 'bad')").sql_state(),
      SqlState::FOREIGN_KEY_VIOLATION);

  // UPDATE changing non-FK column succeeds; changing FK column to invalid fails.
  env.MustExec("UPDATE c SET note = 'updated' WHERE id = 1");
  EXPECT_EQ(env.ExecStatus("UPDATE c SET pk1 = 99 WHERE id = 1").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);
  env.MustExec("UPDATE c SET pk1 = 2, pk2 = 'b' WHERE id = 1");

  // 2. Cross-type lossless probes:
  //    - INT8 <-> INT4 exact match passes; out-of-INT4-range fails `23503`.
  //    - FLOAT8(2.0) -> INT4(2) passes; FLOAT8(1.5) -> INT4(2) fails `23503`.
  //    - TIMESTAMP midnight -> DATE passes; non-midnight fails `23503`.
  env.MustExec("CREATE TABLE p_int4 (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_int4 VALUES (2)");
  env.MustExec("CREATE TABLE c_big (id INT PRIMARY KEY, pid BIGINT REFERENCES p_int4(id))");
  env.MustExec("INSERT INTO c_big VALUES (1, 2)");
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO c_big VALUES (2, 5000000000)").sql_state(),
      SqlState::FOREIGN_KEY_VIOLATION);

  env.MustExec("CREATE TABLE c_flt (id INT PRIMARY KEY, pid DOUBLE PRECISION REFERENCES p_int4(id))");
  env.MustExec("INSERT INTO c_flt VALUES (1, 2.0)");
  EXPECT_EQ(env.ExecStatus("INSERT INTO c_flt VALUES (2, 1.5)").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  env.MustExec("CREATE TABLE p_dt (d DATE PRIMARY KEY)");
  env.MustExec("INSERT INTO p_dt VALUES ('2026-11-30')");
  env.MustExec("CREATE TABLE c_ts (id INT PRIMARY KEY, ts TIMESTAMP REFERENCES p_dt(d))");
  env.MustExec("INSERT INTO c_ts VALUES (1, '2026-11-30 00:00:00')");
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO c_ts VALUES (2, '2026-11-30 12:34:56')")
          .sql_state(),
      SqlState::FOREIGN_KEY_VIOLATION);

  // ON UPDATE CASCADE overflow (`INT8 -> INT4` out of range -> `22003`).
  env.MustExec("CREATE TABLE p_big (id BIGINT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_big VALUES (1)");
  env.MustExec(
      "CREATE TABLE c_i4 (id INT PRIMARY KEY, pid INT REFERENCES p_big(id) ON UPDATE CASCADE)");
  env.MustExec("INSERT INTO c_i4 VALUES (1, 1)");
  EXPECT_EQ(
      env.ExecStatus("UPDATE p_big SET id = 5000000000 WHERE id = 1")
          .sql_state(),
      SqlState::NUMERIC_OUT_OF_RANGE);

  // 3. `INSERT ... ON CONFLICT DO UPDATE` enforces both child FK and parent cascade.
  env.MustExec("CREATE TABLE pu (id INT PRIMARY KEY, code INT UNIQUE)");
  env.MustExec("INSERT INTO pu VALUES (1, 10), (2, 20)");
  env.MustExec(
      "CREATE TABLE cu (id INT PRIMARY KEY, pcode INT REFERENCES pu(code) ON UPDATE CASCADE)");
  env.MustExec("INSERT INTO cu VALUES (1, 10)");

  // Child upsert setting invalid parent key fails `23503`.
  EXPECT_EQ(
      env.ExecStatus(
             "INSERT INTO cu VALUES (1, 999) ON CONFLICT (id) DO UPDATE SET pcode = EXCLUDED.pcode")
          .sql_state(),
      SqlState::FOREIGN_KEY_VIOLATION);
  // Parent upsert changing referenced `code` cascades to `cu`.
  env.MustExec(
      "INSERT INTO pu VALUES (1, 110) ON CONFLICT (id) DO UPDATE SET code = EXCLUDED.code");
  EXPECT_EQ(
      env.MustExec("SELECT pcode FROM cu WHERE id = 1").rows[0][0].GetInt4(),
      110);
}

// =============================================================================
// Task 5: All 5 Referential Actions, Multi-Hop, Self-FK, PK Shift & Cycles
// =============================================================================

TEST(P22bAlterTruncateCtasFkTest, ForeignKeyAllFiveActionsMultiHopAndSelfCyclic) {
  P22bTestDb env("fk_runtime_actions_cycles");

  // 1. Multi-hop `ON DELETE CASCADE` + `ON UPDATE CASCADE` (parent -> child ->
  //    grandchild) and verification that `rows_affected` / `RETURNING` reflect
  //    ONLY parent rows.
  env.MustExec("CREATE TABLE gp (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO gp VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE mid (id INT PRIMARY KEY, pid INT REFERENCES gp(id) "
      "ON DELETE CASCADE ON UPDATE CASCADE)");
  env.MustExec("INSERT INTO mid VALUES (10, 1), (20, 2)");
  env.MustExec(
      "CREATE TABLE leaf (id INT PRIMARY KEY, mid_id INT REFERENCES mid(id) "
      "ON DELETE CASCADE)");
  env.MustExec("INSERT INTO leaf VALUES (100, 10), (200, 20)");

  auto del_res = env.MustExec("DELETE FROM gp WHERE id = 1 RETURNING id");
  EXPECT_EQ(del_res.rows_affected, 1u);
  ASSERT_EQ(del_res.rows.size(), 1u);
  EXPECT_EQ(del_res.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM mid").rows[0][0].GetInt8(), 1);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM leaf").rows[0][0].GetInt8(), 1);

  auto upd_res = env.MustExec("UPDATE gp SET id = 22 WHERE id = 2 RETURNING id");
  EXPECT_EQ(upd_res.rows_affected, 1u);
  EXPECT_EQ(
      env.MustExec("SELECT pid FROM mid WHERE id = 20").rows[0][0].GetInt4(),
      22);

  // 2. `ON DELETE SET NULL` (including NOT NULL `23502` and CHECK `23514`).
  env.MustExec("CREATE TABLE p_sn (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_sn VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_sn (id INT PRIMARY KEY, pid INT REFERENCES p_sn(id) ON DELETE SET NULL)");
  env.MustExec("INSERT INTO c_sn VALUES (1, 1)");
  env.MustExec("DELETE FROM p_sn WHERE id = 1");
  EXPECT_TRUE(env.MustExec("SELECT pid FROM c_sn WHERE id = 1").rows[0][0].IsNull());

  env.MustExec(
      "CREATE TABLE c_sn_nn (id INT PRIMARY KEY, pid INT NOT NULL REFERENCES p_sn(id) ON DELETE SET NULL)");
  env.MustExec("INSERT INTO c_sn_nn VALUES (1, 2)");
  EXPECT_EQ(env.ExecStatus("DELETE FROM p_sn WHERE id = 2").sql_state(),
            SqlState::NOT_NULL_VIOLATION);

  // 3. `ON DELETE SET DEFAULT` (valid default passes; missing parent default fails `23503`).
  env.MustExec("CREATE TABLE p_sd (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_sd VALUES (0), (1), (2)");
  env.MustExec(
      "CREATE TABLE c_sd (id INT PRIMARY KEY, pid INT DEFAULT 0 REFERENCES p_sd(id) ON DELETE SET DEFAULT)");
  env.MustExec("INSERT INTO c_sd VALUES (1, 1)");
  env.MustExec("DELETE FROM p_sd WHERE id = 1");
  EXPECT_EQ(env.MustExec("SELECT pid FROM c_sd WHERE id = 1").rows[0][0].GetInt4(),
            0);
  // Deleting the default parent `0` itself would set `pid = 0` which no longer exists -> `23503`!
  EXPECT_EQ(env.ExecStatus("DELETE FROM p_sd WHERE id = 0").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  // 4. Self-referencing multi-row INSERT (`(2, 1), (1, NULL)`).
  env.MustExec(
      "CREATE TABLE emp (id INT PRIMARY KEY, mgr_id INT REFERENCES emp(id) ON DELETE CASCADE)");
  env.MustExec("INSERT INTO emp VALUES (2, 1), (1, NULL), (3, 2)");
  env.MustExec("DELETE FROM emp WHERE id = 1");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM emp").rows[0][0].GetInt8(), 0);

  // 5. PK shift `UPDATE SET id = id + 1`:
  //    - `NO ACTION` allows surviving key `2`;
  //    - `RESTRICT` rejects `23503`;
  //    - `ON UPDATE CASCADE` shifts children ONCE (`1->2, 2->3`) even with UNIQUE.
  env.MustExec("CREATE TABLE p_na (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_na VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_na (id INT PRIMARY KEY, pid INT REFERENCES p_na(id) ON UPDATE NO ACTION)");
  env.MustExec("INSERT INTO c_na VALUES (10, 2)");
  env.MustExec("UPDATE p_na SET id = id + 1");  // 1->2, 2->3: key 2 still exists!
  EXPECT_EQ(env.MustExec("SELECT pid FROM c_na WHERE id = 10").rows[0][0].GetInt4(),
            2);

  env.MustExec("CREATE TABLE p_re (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_re VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_re (id INT PRIMARY KEY, pid INT REFERENCES p_re(id) ON UPDATE RESTRICT)");
  env.MustExec("INSERT INTO c_re VALUES (10, 2)");
  EXPECT_EQ(env.ExecStatus("UPDATE p_re SET id = id + 1").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  env.MustExec("CREATE TABLE p_ca (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_ca VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_ca (id INT PRIMARY KEY, pid INT UNIQUE REFERENCES p_ca(id) ON UPDATE CASCADE)");
  env.MustExec("INSERT INTO c_ca VALUES (10, 1), (20, 2)");
  env.MustExec("UPDATE p_ca SET id = id + 1");
  auto ca_rows = env.MustExec("SELECT id, pid FROM c_ca ORDER BY id");
  ASSERT_EQ(ca_rows.rows.size(), 2u);
  EXPECT_EQ(ca_rows.rows[0][1].GetInt4(), 2);
  EXPECT_EQ(ca_rows.rows[1][1].GetInt4(), 3);

  // 6. Cyclic `A <-> B` `ON DELETE CASCADE` terminates cleanly.
  env.MustExec("CREATE TABLE cyc_a (id INT PRIMARY KEY, b_id INT)");
  env.MustExec(
      "CREATE TABLE cyc_b (id INT PRIMARY KEY, a_id INT REFERENCES cyc_a(id) ON DELETE CASCADE)");
  env.MustExec(
      "ALTER TABLE cyc_a ADD CONSTRAINT fk_ab FOREIGN KEY (b_id) REFERENCES cyc_b(id) ON DELETE CASCADE");
  env.MustExec("INSERT INTO cyc_a VALUES (1, NULL)");
  env.MustExec("INSERT INTO cyc_b VALUES (10, 1)");
  env.MustExec("UPDATE cyc_a SET b_id = 10 WHERE id = 1");
  env.MustExec("DELETE FROM cyc_a WHERE id = 1");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cyc_a").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cyc_b").rows[0][0].GetInt8(), 0);

  // 7. Deep cascade > 64 hops raises `54001 PROGRAM_LIMIT_EXCEEDED`.
  env.MustExec(
      "CREATE TABLE chain_t (id INT PRIMARY KEY, parent_id INT REFERENCES chain_t(id) ON DELETE CASCADE)");
  env.MustExec("INSERT INTO chain_t VALUES (0, NULL)");
  for (int i = 1; i <= 70; ++i) {
    env.MustExec("INSERT INTO chain_t VALUES (" + std::to_string(i) + ", " +
                 std::to_string(i - 1) + ")");
  }
  EXPECT_EQ(env.ExecStatus("DELETE FROM chain_t WHERE id = 0").sql_state(),
            SqlState::STATEMENT_TOO_COMPLEX);
}

// =============================================================================
// Task 5: Concurrent Parent DELETE vs Child INSERT (SI Write-Skew -> 0 Orphans)
// =============================================================================

TEST(P22bAlterTruncateCtasFkTest, ForeignKeyConcurrentWriteSkewZeroOrphans) {
  P22bTestDb env("fk_runtime_concurrency");

  env.MustExec("CREATE TABLE p (id INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE c (id INT PRIMARY KEY, pid INT REFERENCES p(id))");
  env.MustExec("INSERT INTO p VALUES (1), (2)");

  // Case A (REPEATABLE READ): T1 pins snapshot, T2 inserts child & commits,
  // then T1 attempts `DELETE FROM p WHERE id = 1`. Because T2's child has
  // `commit_ts > T1.read_ts`, T1 must NOT leave an orphan — it fails `40001`!
  auto t1 = env.db->CreateSession();
  auto t2 = env.db->CreateSession();
  P22bTestDb::MustExecOn(t1.get(),
                         "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  P22bTestDb::MustExecOn(t1.get(), "SELECT id FROM p WHERE id = 1");

  P22bTestDb::MustExecOn(t2.get(), "INSERT INTO c VALUES (10, 1)");

  const Status del_st =
      P22bTestDb::ExecStatusOn(t1.get(), "DELETE FROM p WHERE id = 1");
  EXPECT_TRUE(del_st.sql_state() == SqlState::SERIALIZATION_FAILURE ||
              del_st.sql_state() == SqlState::FOREIGN_KEY_VIOLATION);
  P22bTestDb::MustExecOn(t1.get(), "ROLLBACK");

  // Parent `1` is still alive -> zero orphans.
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM p WHERE id = 1").rows[0][0].GetInt8(),
            1);

  // Case B (Interleaved concurrent threads under READ COMMITTED):
  // T_del deletes parent `2` inside a txn (holding EXCLUSIVE row lock on `p(2)`),
  // T_ins concurrently runs `INSERT INTO c VALUES (20, 2)` under READ COMMITTED
  // (blocks on SHARE lock on `p(2)`), then T_del commits -> T_ins wakes up and
  // MUST fail `23503` (zero orphans)!
  env.MustExec("INSERT INTO p VALUES (3)");
  auto t_del = env.db->CreateSession();
  auto t_ins = env.db->CreateSession();
  P22bTestDb::MustExecOn(t_del.get(), "BEGIN");
  P22bTestDb::MustExecOn(t_del.get(), "DELETE FROM p WHERE id = 2");

  std::atomic<bool> ins_started{false};
  Status ins_status = Status::Ok();
  std::thread ins_thread([&]() {
    P22bTestDb::MustExecOn(t_ins.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL READ COMMITTED");
    ins_started.store(true, std::memory_order_release);
    ins_status =
        P22bTestDb::ExecStatusOn(t_ins.get(), "INSERT INTO c VALUES (20, 2)");
    (void)P22bTestDb::ExecStatusOn(t_ins.get(), "ROLLBACK");
  });

  while (!ins_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  P22bTestDb::MustExecOn(t_del.get(), "COMMIT");
  ins_thread.join();

  EXPECT_EQ(ins_status.sql_state(), SqlState::FOREIGN_KEY_VIOLATION);
  EXPECT_EQ(
      env.MustExec("SELECT COUNT(*) FROM c WHERE pid = 2").rows[0][0].GetInt8(),
      0);

  // Case C (Interleaved concurrent threads under REPEATABLE READ):
  // T_del2 deletes parent `3`, T_ins2 (RR) blocks on SHARE lock on `p(3)`,
  // T_del2 commits -> T_ins2 wakes up and MUST fail `40001` (zero orphans)!
  auto t_del2 = env.db->CreateSession();
  auto t_ins2 = env.db->CreateSession();
  P22bTestDb::MustExecOn(t_del2.get(), "BEGIN");
  P22bTestDb::MustExecOn(t_del2.get(), "DELETE FROM p WHERE id = 3");

  std::atomic<bool> ins2_started{false};
  Status ins2_status = Status::Ok();
  std::thread ins2_thread([&]() {
    P22bTestDb::MustExecOn(t_ins2.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
    ins2_started.store(true, std::memory_order_release);
    ins2_status =
        P22bTestDb::ExecStatusOn(t_ins2.get(), "INSERT INTO c VALUES (30, 3)");
    (void)P22bTestDb::ExecStatusOn(t_ins2.get(), "ROLLBACK");
  });

  while (!ins2_started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  P22bTestDb::MustExecOn(t_del2.get(), "COMMIT");
  ins2_thread.join();

  EXPECT_EQ(ins2_status.sql_state(), SqlState::SERIALIZATION_FAILURE);
  EXPECT_EQ(
      env.MustExec("SELECT COUNT(*) FROM c WHERE pid = 3").rows[0][0].GetInt8(),
      0);
}

// =============================================================================
// Whole-Branch Code Review Regression Suite (Findings #1–#13)
// =============================================================================

TEST(P22bAlterTruncateCtasFkTest, ReviewFindingsRegressionSuite) {
  P22bTestDb env("p2_2b_review_findings");

  // Finding #1: Same-transaction swap-rename & rename-then-create name reuse.
  env.MustExec("CREATE TABLE swap_a (v INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE swap_b (v INT PRIMARY KEY)");
  env.MustExec("INSERT INTO swap_a VALUES (1)");
  env.MustExec("INSERT INTO swap_b VALUES (2)");
  env.MustExec("BEGIN");
  env.MustExec("ALTER TABLE swap_a RENAME TO swap_tmp");
  env.MustExec("ALTER TABLE swap_b RENAME TO swap_a");
  env.MustExec("ALTER TABLE swap_tmp RENAME TO swap_b");
  env.MustExec("COMMIT");
  EXPECT_EQ(env.MustExec("SELECT v FROM swap_a").rows[0][0].GetInt4(), 2);
  EXPECT_EQ(env.MustExec("SELECT v FROM swap_b").rows[0][0].GetInt4(), 1);

  env.MustExec("BEGIN");
  env.MustExec("ALTER TABLE swap_a RENAME TO swap_a_old");
  env.MustExec(
      "CREATE TABLE swap_a (k INT CONSTRAINT swap_a_new_pk PRIMARY KEY)");
  env.MustExec("INSERT INTO swap_a VALUES (99)");
  env.MustExec("COMMIT");
  EXPECT_EQ(env.MustExec("SELECT k FROM swap_a").rows[0][0].GetInt4(), 99);

  // Finding #2: Cross-namespace PK vs UNIQUE collision rejected immediately
  // (including across tables created inside the same explicit transaction).
  env.MustExec("BEGIN");
  env.MustExec("CREATE TABLE ns_t1 (id INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE ns_t2 (x INT)");
  EXPECT_EQ(env.ExecStatus("ALTER TABLE ns_t2 ADD CONSTRAINT ns_t1_pkey UNIQUE (x)")
                .sql_state(),
            SqlState::DUPLICATE_TABLE);
  env.MustExec("ROLLBACK");

  // Finding #3: Keyless `ADD COLUMN ... PRIMARY KEY` gets `<tbl>_pkey` (not
  // `_pkey1`), and explicit `CONSTRAINT <tbl>_pkey PRIMARY KEY` succeeds.
  env.MustExec("CREATE TABLE kl_pk1 (a INT)");
  env.MustExec("INSERT INTO kl_pk1 VALUES (10)");
  env.MustExec("ALTER TABLE kl_pk1 ADD COLUMN id INT DEFAULT 1 PRIMARY KEY");
  EXPECT_EQ(env.db->catalog()->GetTable("public", "kl_pk1").value()->EffectivePkName(),
            "kl_pk1_pkey");

  env.MustExec("CREATE TABLE kl_pk2 (a INT)");
  env.MustExec(
      "ALTER TABLE kl_pk2 ADD COLUMN id INT CONSTRAINT kl_pk2_pkey PRIMARY KEY");
  EXPECT_EQ(env.db->catalog()->GetTable("public", "kl_pk2").value()->EffectivePkName(),
            "kl_pk2_pkey");

  // Finding #4: `RENAME TABLE` rewrites qualified `old_tbl.col` in CHECK.
  env.MustExec("CREATE TABLE chk_old (x INT CHECK (chk_old.x > 0))");
  env.MustExec("ALTER TABLE chk_old RENAME TO chk_new");
  env.MustExec("INSERT INTO chk_new VALUES (5)");
  EXPECT_EQ(env.ExecStatus("INSERT INTO chk_new VALUES (-1)").sql_state(),
            SqlState::CHECK_VIOLATION);
  env.MustExec("ALTER TABLE chk_new RENAME COLUMN x TO y");
  EXPECT_EQ(env.ExecStatus("INSERT INTO chk_new VALUES (0)").sql_state(),
            SqlState::CHECK_VIOLATION);
  // `DROP COLUMN y` (RESTRICT) detects CHECK dependency on renamed table.
  env.MustExec("ALTER TABLE chk_new ADD COLUMN z INT");
  EXPECT_EQ(env.ExecStatus("ALTER TABLE chk_new DROP COLUMN y").sql_state(),
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST);

  // Finding #5: Same-wave `RESTRICT` runs BEFORE sibling `CASCADE` even when
  // the `CASCADE` FK was declared first!
  env.MustExec("CREATE TABLE w_parent (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO w_parent VALUES (1)");
  env.MustExec(
      "CREATE TABLE w_child ("
      "  id INT PRIMARY KEY, "
      "  p1 INT REFERENCES w_parent(id) ON DELETE CASCADE, "
      "  p2 INT REFERENCES w_parent(id) ON DELETE RESTRICT"
      ")");
  env.MustExec("INSERT INTO w_child VALUES (10, 1, 1)");
  EXPECT_EQ(env.ExecStatus("DELETE FROM w_parent WHERE id = 1").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM w_child").rows[0][0].GetInt8(), 1);

  // Finding #10: Extended Query (`Parse` / `Bind` / `ExecutePortal`) works for
  // `ALTER TABLE` and `CREATE TABLE AS`.
  ASSERT_TRUE(
      env.session->Parse("st_alt", "ALTER TABLE w_parent ADD COLUMN tag TEXT", {})
          .ok());
  ASSERT_TRUE(env.session->Bind("p_alt", "st_alt", {}, {}, {}).ok());
  auto alt_exec = env.session->ExecutePortal("p_alt", 0);
  ASSERT_TRUE(alt_exec.ok()) << alt_exec.status().message();
  EXPECT_EQ(alt_exec.value().command_tag, "ALTER TABLE");

  ASSERT_TRUE(
      env.session
          ->Parse("st_ctas", "CREATE TABLE ext_ctas AS SELECT id FROM w_parent", {})
          .ok());
  ASSERT_TRUE(env.session->Bind("p_ctas", "st_ctas", {}, {}, {}).ok());
  auto ctas_exec = env.session->ExecutePortal("p_ctas", 0);
  ASSERT_TRUE(ctas_exec.ok()) << ctas_exec.status().message();
  EXPECT_EQ(ctas_exec.value().command_tag, "SELECT 1");
}

}  // namespace
}  // namespace rocksql
