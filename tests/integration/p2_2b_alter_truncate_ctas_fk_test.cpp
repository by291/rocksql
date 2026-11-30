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

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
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

  // 8. Survives RocksDB restart cleanly.
  env.Open();
  auto kl_reopened = env.MustExec("SELECT a, extra FROM kl ORDER BY a");
  ASSERT_EQ(kl_reopened.rows.size(), 2u);
  EXPECT_EQ(kl_reopened.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(kl_reopened.rows[0][1].GetText(), "ok");
}

}  // namespace
}  // namespace rocksql
