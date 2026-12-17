// =============================================================================
// tests/integration/alter_truncate_ctas_fk_test.cpp
// =============================================================================
//
// End-to-end embedded integration suite for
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
#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/value.hpp"
#include "ddl/ddl_context.hpp"
#include "ddl/ddl_executor.hpp"
#include "execution/exec_context.hpp"
#include "execution/fk_enforcer.hpp"
#include "parser/parser.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/change_stream.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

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

TEST(AlterTruncateCtasFkTest, CreateTableForeignKeysAndDropCascadeRestrict) {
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
  EXPECT_EQ(
      env.ExecStatus("CREATE TABLE bad1 (id INT PRIMARY KEY, n TEXT REFERENCES "
                     "parents(note))")
          .sql_state(),
      SqlState::INVALID_FOREIGN_KEY);
  EXPECT_EQ(
      env.ExecStatus("CREATE TABLE bad2 (id INT PRIMARY KEY, p TEXT REFERENCES "
                     "parents(id))")
          .sql_state(),
      SqlState::DATATYPE_MISMATCH);
  EXPECT_EQ(
      env.ExecStatus(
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
  EXPECT_EQ(env.db->catalog()
                ->GetTable("public", "children")
                .value()
                ->foreign_keys.size(),
            4u);

  env.MustExec("DROP INDEX idx_parents_alt CASCADE");
  EXPECT_EQ(env.db->catalog()
                ->GetTable("public", "children")
                .value()
                ->foreign_keys.size(),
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
  EXPECT_EQ(env.db->catalog()
                ->GetTable("public", "children")
                .value()
                ->foreign_keys.size(),
            3u);

  // Committed DROP TABLE parents CASCADE strips parent FKs from `children`
  // while keeping `children` and its self-FK intact!
  env.MustExec("DROP TABLE parents CASCADE");
  auto c_after = env.db->catalog()->GetTable("public", "children").value();
  ASSERT_EQ(c_after->foreign_keys.size(), 1u);
  EXPECT_EQ(c_after->foreign_keys[0].ref_table_id, c_after->table_id);

  // Multi-table DROP TABLE parent, child together succeeds even without CASCADE.
  env.MustExec("CREATE TABLE p2 (id INT PRIMARY KEY)");
  env.MustExec(
      "CREATE TABLE c2 (id INT PRIMARY KEY, pid INT REFERENCES p2(id))");
  env.MustExec("DROP TABLE p2, c2");
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "p2").ok());
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "c2").ok());

  // Persistence across reopen.
  env.Open();
  auto c_reopened = env.db->catalog()->GetTable("public", "children").value();
  ASSERT_EQ(c_reopened->foreign_keys.size(), 1u);
}

TEST(AlterTruncateCtasFkTest, TruncateIdentityCascadeRollbackAndMvcc) {
  P22bTestDb env("truncate_suite");

  env.MustExec("CREATE TABLE p (id SERIAL PRIMARY KEY, v INT)");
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
  EXPECT_EQ(
      env.MustExec("TRUNCATE TABLE p RESTART IDENTITY CASCADE").command_tag,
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
  EXPECT_EQ(P22bTestDb::MustExecOn(reader.get(), "SELECT COUNT(*) FROM p")
                .rows[0][0]
                .GetInt8(),
            3);
  P22bTestDb::MustExecOn(reader.get(), "COMMIT");

  // Sequence restarted -> new inserts start back at 1!
  env.MustExec("INSERT INTO p (v) VALUES (99)");
  EXPECT_EQ(
      env.MustExec("SELECT id, v FROM p WHERE v = 99").rows[0][0].GetInt4(), 1);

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

TEST(AlterTruncateCtasFkTest, CreateTableAsSelectInferenceAndRollback) {
  P22bTestDb env("ctas_suite");

  env.MustExec(
      "CREATE TABLE src (id INT PRIMARY KEY, name TEXT, score DOUBLE "
      "PRECISION)");
  env.MustExec(
      "INSERT INTO src VALUES (1, 'a', 10.5), (2, 'b', 20.0), (3, 'c', NULL)");

  // 1. Basic CTAS with inferred column names, NULL -> TEXT coercion, and
  //    `SELECT <n>` command tag.
  auto res1 = env.MustExec(
      "CREATE TABLE snap1 AS SELECT id, name, NULL AS tag FROM src WHERE id <= "
      "2 ORDER BY id");
  EXPECT_EQ(res1.command_tag, "SELECT 2");
  auto q1 = env.MustExec("SELECT id, name, tag FROM snap1 ORDER BY id");
  ASSERT_EQ(q1.rows.size(), 2u);
  EXPECT_EQ(q1.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(q1.rows[0][1].GetText(), "a");
  EXPECT_TRUE(q1.rows[0][2].IsNull());
  EXPECT_EQ(env.db->catalog()
                ->GetTable("public", "snap1")
                .value()
                ->columns[2]
                .type.id,
            TypeId::TEXT);

  // 2. Explicit column alias list (partial leading override allowed, excess rejected).
  auto res2 =
      env.MustExec("CREATE TABLE snap2 (k) AS SELECT id, name FROM src");
  EXPECT_EQ(res2.command_tag, "SELECT 3");
  EXPECT_EQ(env.MustExec("SELECT k, name FROM snap2 ORDER BY k").rows.size(),
            3u);
  EXPECT_EQ(env.ExecStatus("CREATE TABLE bad_alias (a, b, c) AS SELECT 1, 2")
                .sql_state(),
            SqlState::SYNTAX_ERROR);
  EXPECT_EQ(env.ExecStatus("CREATE TABLE dup_alias (a, a) AS SELECT 1, 2")
                .sql_state(),
            SqlState::DUPLICATE_COLUMN);

  // 3. WITH NO DATA creates empty table with inferred schema and tag `SELECT 0`.
  auto res3 = env.MustExec(
      "CREATE TABLE snap_empty AS SELECT id, score FROM src WITH NO DATA");
  EXPECT_EQ(res3.command_tag, "SELECT 0");
  EXPECT_EQ(
      env.MustExec("SELECT COUNT(*) FROM snap_empty").rows[0][0].GetInt8(), 0);

  // 4. IF NOT EXISTS skips BOTH table creation and query execution (no 1/0 error).
  auto res4 = env.MustExec("CREATE TABLE IF NOT EXISTS snap1 AS SELECT 1 / 0");
  EXPECT_EQ(res4.command_tag, "SELECT 0");

  // 5. Mid-query runtime error rolls back table creation cleanly (standalone &
  //    inside BEGIN ... SAVEPOINT).
  EXPECT_EQ(
      env.ExecStatus("CREATE TABLE failed_ctas AS SELECT 1 / 0").sql_state(),
      SqlState::DIVISION_BY_ZERO);
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "failed_ctas").ok());

  env.MustExec("BEGIN");
  env.MustExec("SAVEPOINT sp_ctas");
  EXPECT_EQ(
      env.ExecStatus("CREATE TABLE failed_ctas2 AS SELECT 1 / 0").sql_state(),
      SqlState::DIVISION_BY_ZERO);
  env.MustExec("ROLLBACK TO SAVEPOINT sp_ctas");
  EXPECT_FALSE(env.db->catalog()->GetTable("public", "failed_ctas2").ok());
  env.MustExec("CREATE TABLE ok_ctas AS SELECT id FROM src");
  env.MustExec("COMMIT");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM ok_ctas").rows[0][0].GetInt8(),
            3);
}

TEST(AlterTruncateCtasFkTest,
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
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO products VALUES (3, -5, 'bad')").sql_state(),
      SqlState::CHECK_VIOLATION);
  env.MustExec("INSERT INTO products VALUES (3, 40, 'c')");

  // SET NOT NULL rejects when NULL exists (`label` has NULL on row 2), then
  // succeeds after backfilling.
  EXPECT_EQ(
      env.ExecStatus("ALTER TABLE products ALTER COLUMN label SET NOT NULL")
          .sql_state(),
      SqlState::NOT_NULL_VIOLATION);
  env.MustExec("UPDATE products SET label = 'b' WHERE id = 2");
  env.MustExec("ALTER TABLE products ALTER COLUMN label SET NOT NULL");
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO products VALUES (4, 50, NULL)").sql_state(),
      SqlState::NOT_NULL_VIOLATION);

  // DROP NOT NULL fails on PK column (`42P16`) and succeeds on regular column.
  EXPECT_EQ(env.ExecStatus("ALTER TABLE products ALTER COLUMN id DROP NOT NULL")
                .sql_state(),
            SqlState::INVALID_TABLE_DEFINITION);
  env.MustExec("ALTER TABLE products ALTER COLUMN label DROP NOT NULL");

  // SET DEFAULT / DROP DEFAULT.
  env.MustExec("ALTER TABLE products ALTER COLUMN cost SET DEFAULT 99");
  env.MustExec("INSERT INTO products (id) VALUES (4)");
  EXPECT_EQ(env.MustExec("SELECT cost FROM products WHERE id = 4")
                .rows[0][0]
                .GetInt4(),
            99);
  env.MustExec("ALTER TABLE products ALTER COLUMN cost DROP DEFAULT");
  env.MustExec("INSERT INTO products (id) VALUES (5)");
  EXPECT_TRUE(env.MustExec("SELECT cost FROM products WHERE id = 5")
                  .rows[0][0]
                  .IsNull());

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
  EXPECT_EQ(
      env.ExecStatus("ALTER TABLE products DROP COLUMN seq_no").sql_state(),
      SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  env.MustExec("ALTER TABLE products DROP COLUMN seq_no CASCADE");
  EXPECT_FALSE(
      env.db->catalog()->GetSequence("public", "products_seq_no_seq").ok());

  // 3. ALTER COLUMN TYPE [USING <expr>] including CHECK re-validation, index
  //    rebuild & PK rebuild!
  env.MustExec("CREATE INDEX idx_prod_cost ON products (cost)");
  // Row 5 has `cost IS NULL`; `COALESCE(cost, 0) * 10` produces 0 which
  // violates the renamed `CHECK (cost > 0)` constraint (`23514`).
  EXPECT_EQ(env.ExecStatus("ALTER TABLE products ALTER COLUMN cost TYPE BIGINT "
                           "USING COALESCE(cost, 0) * 10")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  env.MustExec(
      "ALTER TABLE products ALTER COLUMN cost TYPE BIGINT USING COALESCE(cost, "
      "1) * 10");
  auto cost_res = env.MustExec("SELECT cost FROM products WHERE id = 1");
  EXPECT_EQ(cost_res.rows[0][0].GetInt8(), 200);
  // Index query works after rebuild with fresh index_id.
  EXPECT_EQ(env.MustExec("SELECT id FROM products WHERE cost = 300")
                .rows[0][0]
                .GetInt4(),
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
  EXPECT_TRUE(
      env.db->catalog()->GetTable("public", "kl").value()->has_hidden_rowid);

  // Reject dropping the last remaining user column (`42P16`).
  env.MustExec("ALTER TABLE kl DROP COLUMN c");
  EXPECT_EQ(env.ExecStatus("ALTER TABLE kl DROP COLUMN a").sql_state(),
            SqlState::INVALID_TABLE_DEFINITION);

  // ADD PRIMARY KEY migrates `_rowid` -> explicit PK (and rebuilds indexes),
  // DROP CONSTRAINT migrates explicit PK -> `_rowid` (keeping NOT NULL!),
  // and re-ADD PRIMARY KEY migrates back cleanly!
  env.MustExec("CREATE INDEX idx_kl_a ON kl (a)");
  env.MustExec("ALTER TABLE kl ADD CONSTRAINT kl_pk PRIMARY KEY (a)");
  EXPECT_FALSE(
      env.db->catalog()->GetTable("public", "kl").value()->has_hidden_rowid);
  EXPECT_EQ(env.MustExec("SELECT a FROM kl WHERE a = 20").rows[0][0].GetInt4(),
            20);

  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_pk");
  auto kl_after_drop = env.db->catalog()->GetTable("public", "kl").value();
  EXPECT_TRUE(kl_after_drop->has_hidden_rowid);
  EXPECT_FALSE(kl_after_drop->columns[0].nullable);  // PG keeps NOT NULL!

  env.MustExec("ALTER TABLE kl ADD PRIMARY KEY (a)");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM kl").rows[0][0].GetInt8(), 2);

  // 5. ADD CONSTRAINT CHECK / UNIQUE / FOREIGN KEY + DROP CONSTRAINT.
  env.MustExec("ALTER TABLE kl ADD CONSTRAINT kl_chk CHECK (a >= 10)");
  EXPECT_EQ(
      env.ExecStatus("ALTER TABLE kl ADD CONSTRAINT kl_bad CHECK (a > 15)")
          .sql_state(),
      SqlState::CHECK_VIOLATION);
  env.MustExec("ALTER TABLE kl ADD CONSTRAINT kl_uq UNIQUE (a)");
  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_uq");
  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_chk");

  env.MustExec("CREATE TABLE p_fk (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_fk VALUES (10), (20)");
  env.MustExec(
      "ALTER TABLE kl ADD CONSTRAINT kl_fk FOREIGN KEY (a) REFERENCES "
      "p_fk(id)");
  env.MustExec("ALTER TABLE kl DROP CONSTRAINT kl_fk");

  // 6. Multi-action ALTER TABLE mid-statement rollback inside BEGIN + SAVEPOINT.
  env.MustExec("BEGIN");
  env.MustExec("SAVEPOINT sp_alt");
  EXPECT_EQ(env.ExecStatus("ALTER TABLE kl ADD COLUMN bad_col INT DEFAULT 5, "
                           "ADD CONSTRAINT bad_chk CHECK (bad_col > 10)")
                .sql_state(),
            SqlState::CHECK_VIOLATION);
  env.MustExec("ROLLBACK TO SAVEPOINT sp_alt");
  EXPECT_FALSE(env.db->catalog()
                   ->GetTable("public", "kl")
                   .value()
                   ->FindColumnIndex("bad_col")
                   .has_value());
  env.MustExec("COMMIT");

  // 7. Concurrent older REPEATABLE READ snapshot pinned BEFORE row-rewriting
  //    `ALTER TABLE` reads the exact pre-DDL schema and rows cleanly via
  //    versioned MVCC catalog snapshots, while post-DDL DML raises `40001`.
  env.MustExec("CREATE TABLE anchor (id INT PRIMARY KEY)");
  auto old_rr = env.db->CreateSession();
  P22bTestDb::MustExecOn(old_rr.get(),
                         "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  P22bTestDb::MustExecOn(old_rr.get(), "SELECT COUNT(*) FROM anchor");

  env.MustExec("ALTER TABLE kl ADD COLUMN extra TEXT DEFAULT 'ok'");
  auto old_kl =
      P22bTestDb::MustExecOn(old_rr.get(), "SELECT * FROM kl ORDER BY a");
  ASSERT_EQ(old_kl.columns.size(), 1u);
  ASSERT_EQ(old_kl.rows.size(), 2u);
  EXPECT_EQ(old_kl.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(old_kl.rows[1][0].GetInt4(), 20);
  EXPECT_EQ(P22bTestDb::ExecStatusOn(old_rr.get(), "INSERT INTO kl VALUES (30)")
                .sql_state(),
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

TEST(AlterTruncateCtasFkTest, ForeignKeyChildValidationCrossTypeAndOnConflict) {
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
  env.MustExec(
      "CREATE TABLE c_big (id INT PRIMARY KEY, pid BIGINT REFERENCES "
      "p_int4(id))");
  env.MustExec("INSERT INTO c_big VALUES (1, 2)");
  EXPECT_EQ(
      env.ExecStatus("INSERT INTO c_big VALUES (2, 5000000000)").sql_state(),
      SqlState::FOREIGN_KEY_VIOLATION);

  env.MustExec(
      "CREATE TABLE c_flt (id INT PRIMARY KEY, pid DOUBLE PRECISION REFERENCES "
      "p_int4(id))");
  env.MustExec("INSERT INTO c_flt VALUES (1, 2.0)");
  EXPECT_EQ(env.ExecStatus("INSERT INTO c_flt VALUES (2, 1.5)").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  env.MustExec("CREATE TABLE p_dt (d DATE PRIMARY KEY)");
  env.MustExec("INSERT INTO p_dt VALUES ('2026-11-30')");
  env.MustExec(
      "CREATE TABLE c_ts (id INT PRIMARY KEY, ts TIMESTAMP REFERENCES "
      "p_dt(d))");
  env.MustExec("INSERT INTO c_ts VALUES (1, '2026-11-30 00:00:00')");
  EXPECT_EQ(env.ExecStatus("INSERT INTO c_ts VALUES (2, '2026-11-30 12:34:56')")
                .sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  // ON UPDATE CASCADE overflow (`INT8 -> INT4` out of range -> `22003`).
  env.MustExec("CREATE TABLE p_big (id BIGINT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_big VALUES (1)");
  env.MustExec(
      "CREATE TABLE c_i4 (id INT PRIMARY KEY, pid INT REFERENCES p_big(id) ON "
      "UPDATE CASCADE)");
  env.MustExec("INSERT INTO c_i4 VALUES (1, 1)");
  EXPECT_EQ(env.ExecStatus("UPDATE p_big SET id = 5000000000 WHERE id = 1")
                .sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);

  // 3. `INSERT ... ON CONFLICT DO UPDATE` enforces both child FK and parent cascade.
  env.MustExec("CREATE TABLE pu (id INT PRIMARY KEY, code INT UNIQUE)");
  env.MustExec("INSERT INTO pu VALUES (1, 10), (2, 20)");
  env.MustExec(
      "CREATE TABLE cu (id INT PRIMARY KEY, pcode INT REFERENCES pu(code) ON "
      "UPDATE CASCADE)");
  env.MustExec("INSERT INTO cu VALUES (1, 10)");

  // Child upsert setting invalid parent key fails `23503`.
  EXPECT_EQ(env.ExecStatus("INSERT INTO cu VALUES (1, 999) ON CONFLICT (id) DO "
                           "UPDATE SET pcode = EXCLUDED.pcode")
                .sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);
  // Parent upsert changing referenced `code` cascades to `cu`.
  env.MustExec(
      "INSERT INTO pu VALUES (1, 110) ON CONFLICT (id) DO UPDATE SET code = "
      "EXCLUDED.code");
  EXPECT_EQ(
      env.MustExec("SELECT pcode FROM cu WHERE id = 1").rows[0][0].GetInt4(),
      110);
}

// =============================================================================
// Task 5: All 5 Referential Actions, Multi-Hop, Self-FK, PK Shift & Cycles
// =============================================================================

TEST(AlterTruncateCtasFkTest, ForeignKeyAllFiveActionsMultiHopAndSelfCyclic) {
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

  auto upd_res =
      env.MustExec("UPDATE gp SET id = 22 WHERE id = 2 RETURNING id");
  EXPECT_EQ(upd_res.rows_affected, 1u);
  EXPECT_EQ(
      env.MustExec("SELECT pid FROM mid WHERE id = 20").rows[0][0].GetInt4(),
      22);

  // 2. `ON DELETE SET NULL` (including NOT NULL `23502` and CHECK `23514`).
  env.MustExec("CREATE TABLE p_sn (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_sn VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_sn (id INT PRIMARY KEY, pid INT REFERENCES p_sn(id) ON "
      "DELETE SET NULL)");
  env.MustExec("INSERT INTO c_sn VALUES (1, 1)");
  env.MustExec("DELETE FROM p_sn WHERE id = 1");
  EXPECT_TRUE(
      env.MustExec("SELECT pid FROM c_sn WHERE id = 1").rows[0][0].IsNull());

  env.MustExec(
      "CREATE TABLE c_sn_nn (id INT PRIMARY KEY, pid INT NOT NULL REFERENCES "
      "p_sn(id) ON DELETE SET NULL)");
  env.MustExec("INSERT INTO c_sn_nn VALUES (1, 2)");
  EXPECT_EQ(env.ExecStatus("DELETE FROM p_sn WHERE id = 2").sql_state(),
            SqlState::NOT_NULL_VIOLATION);

  // 3. `ON DELETE SET DEFAULT` (valid default passes; missing parent default fails `23503`).
  env.MustExec("CREATE TABLE p_sd (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_sd VALUES (0), (1), (2)");
  env.MustExec(
      "CREATE TABLE c_sd (id INT PRIMARY KEY, pid INT DEFAULT 0 REFERENCES "
      "p_sd(id) ON DELETE SET DEFAULT)");
  env.MustExec("INSERT INTO c_sd VALUES (1, 1)");
  env.MustExec("DELETE FROM p_sd WHERE id = 1");
  EXPECT_EQ(
      env.MustExec("SELECT pid FROM c_sd WHERE id = 1").rows[0][0].GetInt4(),
      0);
  // Deleting the default parent `0` itself would set `pid = 0` which no longer exists -> `23503`!
  EXPECT_EQ(env.ExecStatus("DELETE FROM p_sd WHERE id = 0").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  // 4. Self-referencing multi-row INSERT (`(2, 1), (1, NULL)`).
  env.MustExec(
      "CREATE TABLE emp (id INT PRIMARY KEY, mgr_id INT REFERENCES emp(id) ON "
      "DELETE CASCADE)");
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
      "CREATE TABLE c_na (id INT PRIMARY KEY, pid INT REFERENCES p_na(id) ON "
      "UPDATE NO ACTION)");
  env.MustExec("INSERT INTO c_na VALUES (10, 2)");
  env.MustExec(
      "UPDATE p_na SET id = id + 1");  // 1->2, 2->3: key 2 still exists!
  EXPECT_EQ(
      env.MustExec("SELECT pid FROM c_na WHERE id = 10").rows[0][0].GetInt4(),
      2);

  env.MustExec("CREATE TABLE p_re (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_re VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_re (id INT PRIMARY KEY, pid INT REFERENCES p_re(id) ON "
      "UPDATE RESTRICT)");
  env.MustExec("INSERT INTO c_re VALUES (10, 2)");
  EXPECT_EQ(env.ExecStatus("UPDATE p_re SET id = id + 1").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  env.MustExec("CREATE TABLE p_ca (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO p_ca VALUES (1), (2)");
  env.MustExec(
      "CREATE TABLE c_ca (id INT PRIMARY KEY, pid INT UNIQUE REFERENCES "
      "p_ca(id) ON UPDATE CASCADE)");
  env.MustExec("INSERT INTO c_ca VALUES (10, 1), (20, 2)");
  env.MustExec("UPDATE p_ca SET id = id + 1");
  auto ca_rows = env.MustExec("SELECT id, pid FROM c_ca ORDER BY id");
  ASSERT_EQ(ca_rows.rows.size(), 2u);
  EXPECT_EQ(ca_rows.rows[0][1].GetInt4(), 2);
  EXPECT_EQ(ca_rows.rows[1][1].GetInt4(), 3);

  // 6. Cyclic `A <-> B` `ON DELETE CASCADE` terminates cleanly.
  env.MustExec("CREATE TABLE cyc_a (id INT PRIMARY KEY, b_id INT)");
  env.MustExec(
      "CREATE TABLE cyc_b (id INT PRIMARY KEY, a_id INT REFERENCES cyc_a(id) "
      "ON DELETE CASCADE)");
  env.MustExec(
      "ALTER TABLE cyc_a ADD CONSTRAINT fk_ab FOREIGN KEY (b_id) REFERENCES "
      "cyc_b(id) ON DELETE CASCADE");
  env.MustExec("INSERT INTO cyc_a VALUES (1, NULL)");
  env.MustExec("INSERT INTO cyc_b VALUES (10, 1)");
  env.MustExec("UPDATE cyc_a SET b_id = 10 WHERE id = 1");
  env.MustExec("DELETE FROM cyc_a WHERE id = 1");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cyc_a").rows[0][0].GetInt8(), 0);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cyc_b").rows[0][0].GetInt8(), 0);

  // 7. Deep cascade > 64 hops raises `54001 PROGRAM_LIMIT_EXCEEDED`.
  env.MustExec(
      "CREATE TABLE chain_t (id INT PRIMARY KEY, parent_id INT REFERENCES "
      "chain_t(id) ON DELETE CASCADE)");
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

TEST(AlterTruncateCtasFkTest, ForeignKeyConcurrentWriteSkewZeroOrphans) {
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
  EXPECT_EQ(
      env.MustExec("SELECT COUNT(*) FROM p WHERE id = 1").rows[0][0].GetInt8(),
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

TEST(AlterTruncateCtasFkTest, EdgeCasesAndRegressions) {
  P22bTestDb env("p2_2b_review_findings");

  // Same-transaction swap-rename & rename-then-create name reuse.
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

  // Cross-namespace PK vs UNIQUE collision rejected immediately
  // (including across tables created inside the same explicit transaction).
  env.MustExec("BEGIN");
  env.MustExec("CREATE TABLE ns_t1 (id INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE ns_t2 (x INT)");
  EXPECT_EQ(
      env.ExecStatus("ALTER TABLE ns_t2 ADD CONSTRAINT ns_t1_pkey UNIQUE (x)")
          .sql_state(),
      SqlState::DUPLICATE_TABLE);
  env.MustExec("ROLLBACK");

  // Keyless `ADD COLUMN... PRIMARY KEY` gets `<tbl>_pkey` (not
  // `_pkey1`), and explicit `CONSTRAINT <tbl>_pkey PRIMARY KEY` succeeds.
  env.MustExec("CREATE TABLE kl_pk1 (a INT)");
  env.MustExec("INSERT INTO kl_pk1 VALUES (10)");
  env.MustExec("ALTER TABLE kl_pk1 ADD COLUMN id INT DEFAULT 1 PRIMARY KEY");
  EXPECT_EQ(env.db->catalog()
                ->GetTable("public", "kl_pk1")
                .value()
                ->EffectivePkName(),
            "kl_pk1_pkey");

  env.MustExec("CREATE TABLE kl_pk2 (a INT)");
  env.MustExec(
      "ALTER TABLE kl_pk2 ADD COLUMN id INT CONSTRAINT kl_pk2_pkey PRIMARY "
      "KEY");
  EXPECT_EQ(env.db->catalog()
                ->GetTable("public", "kl_pk2")
                .value()
                ->EffectivePkName(),
            "kl_pk2_pkey");

  // `RENAME TABLE` rewrites qualified `old_tbl.col` in CHECK.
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

  // Same-wave `RESTRICT` runs BEFORE sibling `CASCADE` even when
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
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM w_child").rows[0][0].GetInt8(),
            1);

  // Extended Query (`Parse` / `Bind` / `ExecutePortal`) works for
  // `ALTER TABLE` and `CREATE TABLE AS`.
  ASSERT_TRUE(
      env.session
          ->Parse("st_alt", "ALTER TABLE w_parent ADD COLUMN tag TEXT", {})
          .ok());
  ASSERT_TRUE(env.session->BindText("p_alt", "st_alt", {}).ok());
  auto alt_exec = env.session->ExecutePortal("p_alt", 0);
  ASSERT_TRUE(alt_exec.ok()) << alt_exec.status().message();
  EXPECT_EQ(alt_exec.value().command_tag, "ALTER TABLE");

  ASSERT_TRUE(env.session
                  ->Parse("st_ctas",
                          "CREATE TABLE ext_ctas AS SELECT id FROM w_parent",
                          {})
                  .ok());
  ASSERT_TRUE(env.session->BindText("p_ctas", "st_ctas", {}).ok());
  auto ctas_exec = env.session->ExecutePortal("p_ctas", 0);
  ASSERT_TRUE(ctas_exec.ok()) << ctas_exec.status().message();
  EXPECT_EQ(ctas_exec.value().command_tag, "SELECT 1");
}

// =============================================================================
// O(1) Metadata-Only `ADD/DROP COLUMN`, Multi-Version Evolution,
// Spilled PK-Changing Streaming Rewrites, `UINT16_MAX` Wrap, & Cancellation
// =============================================================================

TEST(AlterTruncateCtasFkTest,
     O1AddDropColumnZeroDataWritesAndSetDefaultImmunity) {
  P22bTestDb env("w2a_o1_add_drop");

  env.MustExec(
      "CREATE TABLE t ("
      "  id INT PRIMARY KEY, "
      "  keep_col INT NOT NULL, "
      "  drop_me INT NOT NULL"
      ")");
  env.MustExec("CREATE INDEX idx_keep ON t (keep_col)");
  env.MustExec("CREATE INDEX idx_drop ON t (drop_me)");

  for (int i = 1; i <= 20; ++i) {
    env.MustExec("INSERT INTO t VALUES (" + std::to_string(i) + ", " +
                 std::to_string(i * 10) + ", " + std::to_string(i * 100) + ")");
  }

  auto tbl_v1 = env.db->catalog()->GetTable("public", "t");
  ASSERT_TRUE(tbl_v1.ok());
  const uint32_t tid = tbl_v1.value()->table_id;
  ASSERT_EQ(tbl_v1.value()->schema_version, 1u);

  // Capture `idx_keep`'s `index_id` and every row's `cf_data` commit_ts & raw
  // bytes before O(1) evolution.
  uint32_t keep_index_id = 0;
  for (const IndexCatalogEntry& idx : tbl_v1.value()->indexes) {
    if (idx.index_name == "idx_keep") {
      keep_index_id = idx.index_id;
    }
  }
  ASSERT_NE(keep_index_id, 0u);

  const uint64_t ts_before = env.db->txn_manager()->CurrentTimestamp();
  std::vector<uint64_t> orig_commit_ts(20, 0);
  std::vector<std::string> orig_raw_vals(20);
  for (int i = 1; i <= 20; ++i) {
    const std::string pk_key =
        KeyCodec::EncodeTableLogicalKey(tid, std::array{Value::MakeInt4(i)});
    auto get_res = env.db->engine()->GetAtTimestamp(
        pk_key, ts_before, &orig_raw_vals[i - 1], &orig_commit_ts[i - 1]);
    ASSERT_TRUE(get_res.ok() && get_res.value());
  }

  // Run O(1) `ADD COLUMN` across NULL, constant, STABLE (`CURRENT_TIMESTAMP`),
  // and composite (`INT[]`) defaults.
  env.MustExec("ALTER TABLE t ADD COLUMN c_null INT");
  env.MustExec("ALTER TABLE t ADD COLUMN c_const INT NOT NULL DEFAULT 42");
  env.MustExec(
      "ALTER TABLE t ADD COLUMN c_ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP");
  env.MustExec("ALTER TABLE t ADD COLUMN c_arr INT[] DEFAULT ARRAY[7, 8]");

  // Also test O(1) `ADD COLUMN ... NOT NULL` rejection when default is NULL.
  EXPECT_EQ(env.ExecStatus("ALTER TABLE t ADD COLUMN bad_nn INT NOT NULL")
                .sql_state(),
            SqlState::NOT_NULL_VIOLATION);

  // Verify ZERO `cf_data` row writes occurred across all 4 O(1) ADD COLUMNs!
  const uint64_t ts_after_add = env.db->txn_manager()->CurrentTimestamp();
  for (int i = 1; i <= 20; ++i) {
    const std::string pk_key =
        KeyCodec::EncodeTableLogicalKey(tid, std::array{Value::MakeInt4(i)});
    std::string raw_now;
    uint64_t cts_now = 0;
    auto get_res = env.db->engine()->GetAtTimestamp(pk_key, ts_after_add,
                                                    &raw_now, &cts_now);
    ASSERT_TRUE(get_res.ok() && get_res.value());
    EXPECT_EQ(cts_now, orig_commit_ts[i - 1]);
    EXPECT_EQ(raw_now, orig_raw_vals[i - 1]);
  }

  // Verify `STABLE` default (`CURRENT_TIMESTAMP`) was evaluated ONCE and is
  // identical across all 20 historical rows.
  auto ts_rows =
      env.MustExec("SELECT c_ts, c_const, c_null FROM t ORDER BY id");
  ASSERT_EQ(ts_rows.rows.size(), 20u);
  const Value first_ts = ts_rows.rows[0][0];
  EXPECT_FALSE(first_ts.IsNull());
  for (size_t r = 0; r < 20; ++r) {
    EXPECT_EQ(ts_rows.rows[r][0], first_ts);
    EXPECT_EQ(ts_rows.rows[r][1].GetInt4(), 42);
    EXPECT_TRUE(ts_rows.rows[r][2].IsNull());
  }

  // Verify composite `INT[]` missing default decodes accurately.
  auto arr_res = env.MustExec("SELECT c_arr[1], c_arr[2] FROM t WHERE id = 1");
  ASSERT_EQ(arr_res.rows.size(), 1u);
  EXPECT_EQ(arr_res.rows[0][0].GetInt4(), 7);
  EXPECT_EQ(arr_res.rows[0][1].GetInt4(), 8);

  // Verify `STABLE` `CURRENT_TIMESTAMP` inside an explicit transaction matches
  // `txn->start_pg_usecs()` (even after wall-clock elapsed time) with zero
  // `cf_data` writes!
  env.MustExec("BEGIN");
  const Value tx_now = env.MustExec("SELECT CURRENT_TIMESTAMP").rows[0][0];
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  env.MustExec(
      "ALTER TABLE t ADD COLUMN c_tx_ts TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP");
  env.MustExec("COMMIT");
  auto tx_ts_rows = env.MustExec("SELECT c_tx_ts FROM t WHERE id = 1");
  ASSERT_EQ(tx_ts_rows.rows.size(), 1u);
  EXPECT_EQ(tx_ts_rows.rows[0][0], tx_now);

  // Verify `SET DEFAULT` / `DROP DEFAULT` MUST NOT alter historical rows'
  // `missing_default_value` (`42`), while applying to newly inserted rows!
  env.MustExec("ALTER TABLE t ALTER COLUMN c_const SET DEFAULT 999");
  env.MustExec("INSERT INTO t (id, keep_col, drop_me) VALUES (21, 210, 2100)");

  env.MustExec("ALTER TABLE t ALTER COLUMN c_const DROP NOT NULL");
  env.MustExec("ALTER TABLE t ALTER COLUMN c_const DROP DEFAULT");
  env.MustExec("INSERT INTO t (id, keep_col, drop_me) VALUES (22, 220, 2200)");

  auto check_imm = env.MustExec(
      "SELECT id, c_const FROM t WHERE id IN (1, 20, 21, 22) ORDER BY id");
  ASSERT_EQ(check_imm.rows.size(), 4u);
  EXPECT_EQ(check_imm.rows[0][1].GetInt4(), 42);
  EXPECT_EQ(check_imm.rows[1][1].GetInt4(), 42);
  EXPECT_EQ(check_imm.rows[2][1].GetInt4(), 999);
  EXPECT_TRUE(check_imm.rows[3][1].IsNull());

  // O(1) `DROP COLUMN drop_me CASCADE`:
  //   - ZERO `cf_data` row writes on the 20 original v1 rows.
  //   - `idx_drop` is dropped; `idx_keep` preserves its EXACT SAME `index_id`
  //     with shifted `col_idx` (zero rebuilds!).
  env.MustExec("ALTER TABLE t DROP COLUMN drop_me CASCADE");

  const uint64_t ts_after_drop = env.db->txn_manager()->CurrentTimestamp();
  for (int i = 1; i <= 20; ++i) {
    const std::string pk_key =
        KeyCodec::EncodeTableLogicalKey(tid, std::array{Value::MakeInt4(i)});
    std::string raw_now;
    uint64_t cts_now = 0;
    auto get_res = env.db->engine()->GetAtTimestamp(pk_key, ts_after_drop,
                                                    &raw_now, &cts_now);
    ASSERT_TRUE(get_res.ok() && get_res.value());
    EXPECT_EQ(cts_now, orig_commit_ts[i - 1]);
    EXPECT_EQ(raw_now, orig_raw_vals[i - 1]);
  }

  auto tbl_after = env.db->catalog()->GetTable("public", "t");
  ASSERT_TRUE(tbl_after.ok());
  ASSERT_EQ(tbl_after.value()->indexes.size(), 1u);
  EXPECT_EQ(tbl_after.value()->indexes[0].index_name, "idx_keep");
  EXPECT_EQ(tbl_after.value()->indexes[0].index_id, keep_index_id);

  // Surviving `idx_keep` continues serving IndexScan queries cleanly.
  env.MustExec("SET enable_seqscan = off");
  auto idx_q =
      env.MustExec("SELECT id, keep_col, c_const FROM t WHERE keep_col = 150");
  ASSERT_EQ(idx_q.rows.size(), 1u);
  EXPECT_EQ(idx_q.rows[0][0].GetInt4(), 15);
  EXPECT_EQ(idx_q.rows[0][2].GetInt4(), 42);
}

TEST(AlterTruncateCtasFkTest,
     ChainedMultiVersionEvolutionRestartAllDecodersAndMinCompatTs) {
  P22bTestDb env("w2a_chained_evolution");

  env.MustExec("CREATE TABLE parent_p (pid INT PRIMARY KEY)");
  env.MustExec("INSERT INTO parent_p VALUES (7), (8)");

  env.MustExec(
      "CREATE TABLE t ("
      "  id INT PRIMARY KEY, "
      "  a INT NOT NULL, "
      "  b TEXT NOT NULL"
      ")");
  env.MustExec("CREATE INDEX idx_a ON t (a)");
  env.MustExec("CREATE INDEX idx_b ON t (b)");
  env.MustExec(
      "INSERT INTO t VALUES (1, 10, 'one'), (2, 20, 'two'), (3, 30, 'three')");

  // Open an older `REPEATABLE READ` session BEFORE O(1) evolution and snapshot
  // via `parent_p` (NOT `t`, so `stale_sess` does not hold `ACCESS_SHARE` MDL
  // on `t` during `ALTER TABLE t`) to verify true MVCC catalog snapshots serve
  // pre-DDL reads cleanly while fencing post-DDL DML writes with `40001`.
  auto stale_sess = env.db->CreateSession();
  env.MustExecOn(stale_sess.get(), "BEGIN ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(env.MustExecOn(stale_sess.get(), "SELECT COUNT(*) FROM parent_p")
                .rows[0][0]
                .GetInt8(),
            2);

  // Chain multi-version O(1) evolution with interleaved writes so cf_data holds
  // live rows encoded at v1 (rows 2,3), v3 (row 4), and v4 (row 1).
  env.MustExec("ALTER TABLE t ADD COLUMN c INT DEFAULT 100");      // v2
  env.MustExec("ALTER TABLE t ADD COLUMN d TEXT DEFAULT 'init'");  // v3
  env.MustExec("INSERT INTO t VALUES (4, 40, 'four', 400, 'v3row')");
  env.MustExec("ALTER TABLE t DROP COLUMN b CASCADE");  // v4
  env.MustExec("UPDATE t SET c = 111 WHERE id = 1");    // row 1 -> v4
  env.MustExec("ALTER TABLE t DROP COLUMN c");          // v5
  // Re-add column `c` with DIFFERENT type (`TEXT`) -> must get fresh `col_id`
  // and NEVER alias the dropped `INT` column `c`!
  env.MustExec("ALTER TABLE t ADD COLUMN c TEXT DEFAULT 'reborn'");  // v6
  // O(1) inline `REFERENCES` FK validation against `parent_p(pid)`.
  env.MustExec(
      "ALTER TABLE t ADD COLUMN pid INT DEFAULT 7 REFERENCES "
      "parent_p(pid)");  // v7

  // Older `REPEATABLE READ` snapshot sees the exact pre-DDL 3-column schema
  // `(id, a, b)` and 3 pre-DDL rows; post-DDL DML raises `40001`.
  auto old_t = env.MustExecOn(stale_sess.get(), "SELECT * FROM t ORDER BY id");
  ASSERT_EQ(old_t.columns.size(), 3u);
  ASSERT_EQ(old_t.rows.size(), 3u);
  EXPECT_EQ(old_t.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(old_t.rows[0][1].GetInt4(), 10);
  EXPECT_EQ(old_t.rows[0][2].GetText(), "one");
  EXPECT_EQ(old_t.rows[2][2].GetText(), "three");
  EXPECT_EQ(
      env.ExecStatusOn(stale_sess.get(), "UPDATE t SET a = 99 WHERE id = 1")
          .sql_state(),
      SqlState::SERIALIZATION_FAILURE);
  env.MustExecOn(stale_sess.get(), "ROLLBACK");
  stale_sess.reset();

  // Exercise ALL 7 `cf_data` decoders across mixed v1/v3/v4 rows:
  // 1. `SeqScan`
  auto seq_res = env.MustExec("SELECT id, a, d, c, pid FROM t ORDER BY id");
  ASSERT_EQ(seq_res.rows.size(), 4u);
  EXPECT_EQ(seq_res.rows[0][2].GetText(), "init");
  EXPECT_EQ(seq_res.rows[0][3].GetText(), "reborn");
  EXPECT_EQ(seq_res.rows[0][4].GetInt4(), 7);
  EXPECT_EQ(seq_res.rows[3][2].GetText(), "v3row");
  EXPECT_EQ(seq_res.rows[3][3].GetText(), "reborn");

  // 2. `catalog_store.cpp` `CREATE INDEX` backfill on mixed evolved rows +
  // 3. `IndexScan` & `MultiIndexScan`
  env.MustExec("CREATE INDEX idx_d ON t (d)");
  env.MustExec("SET enable_seqscan = off");
  auto iscan_res = env.MustExec("SELECT id, c, pid FROM t WHERE a = 20");
  ASSERT_EQ(iscan_res.rows.size(), 1u);
  EXPECT_EQ(iscan_res.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(iscan_res.rows[0][1].GetText(), "reborn");
  EXPECT_EQ(iscan_res.rows[0][2].GetInt4(), 7);

  auto multi_res = env.MustExec(
      "SELECT id, d, c FROM t WHERE a = 20 OR d = 'v3row' ORDER BY id");
  ASSERT_EQ(multi_res.rows.size(), 2u);
  EXPECT_EQ(multi_res.rows[0][0].GetInt4(), 2);
  EXPECT_EQ(multi_res.rows[1][0].GetInt4(), 4);
  env.MustExec("SET enable_seqscan = on");

  // 4. `INSERT ... ON CONFLICT (id) DO UPDATE` decoding an old v1 row (`id=3`)
  env.MustExec(
      "INSERT INTO t (id, a, d, c, pid) VALUES (3, 30, 'upserted', 'newc', 8) "
      "ON CONFLICT (id) DO UPDATE SET d = EXCLUDED.d, pid = EXCLUDED.pid");
  auto ups_res = env.MustExec("SELECT d, c, pid FROM t WHERE id = 3");
  ASSERT_EQ(ups_res.rows.size(), 1u);
  EXPECT_EQ(ups_res.rows[0][0].GetText(), "upserted");
  EXPECT_EQ(ups_res.rows[0][1].GetText(), "reborn");
  EXPECT_EQ(ups_res.rows[0][2].GetInt4(), 8);

  // 5. `EPQ` (`READ COMMITTED` concurrent `UPDATE` + `SELECT FOR UPDATE`) on
  //    an old v1 row (`id = 2`)
  auto s1 = env.db->CreateSession();
  auto s2 = env.db->CreateSession();
  env.MustExecOn(s1.get(), "BEGIN ISOLATION LEVEL READ COMMITTED");
  env.MustExecOn(s1.get(), "UPDATE t SET d = 'locked_by_s1' WHERE id = 2");

  std::thread t2([&]() {
    env.MustExecOn(s2.get(), "BEGIN ISOLATION LEVEL READ COMMITTED");
    env.MustExecOn(s2.get(),
                   "UPDATE t SET c = 'epq_updated' WHERE id = 2 AND a = 20");
    env.MustExecOn(s2.get(), "COMMIT");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  env.MustExecOn(s1.get(), "COMMIT");
  t2.join();
  s1.reset();
  s2.reset();

  auto epq_res = env.MustExec("SELECT d, c FROM t WHERE id = 2");
  ASSERT_EQ(epq_res.rows.size(), 1u);
  EXPECT_EQ(epq_res.rows[0][0].GetText(), "locked_by_s1");
  EXPECT_EQ(epq_res.rows[0][1].GetText(), "epq_updated");

  // 6. `FkEnforcer` DELETE on parent (`pid=7` still referenced -> `23503`)
  EXPECT_EQ(env.ExecStatus("DELETE FROM parent_p WHERE pid = 7").sql_state(),
            SqlState::FOREIGN_KEY_VIOLATION);

  // 7. `stats_analyzer.cpp` `ANALYZE t` on evolved table
  env.MustExec("ANALYZE t");
  auto tbl_stats = env.db->catalog()->GetTable("public", "t");
  ASSERT_TRUE(tbl_stats.ok());
  auto stats_opt =
      env.db->catalog()->GetTableStats(tbl_stats.value()->table_id);
  ASSERT_NE(stats_opt, nullptr);
  EXPECT_EQ(stats_opt->row_count, 4u);

  // Full DB close + reopen: verify Protobuf `schema_history` and
  // `missing_default_value` persist cleanly across restart!
  env.Open();

  auto reopened = env.db->catalog()->GetTable("public", "t");
  ASSERT_TRUE(reopened.ok());
  EXPECT_GE(reopened.value()->schema_history.size(), 5u);

  auto after_restart =
      env.MustExec("SELECT id, a, d, c, pid FROM t ORDER BY id");
  ASSERT_EQ(after_restart.rows.size(), 4u);
  EXPECT_EQ(after_restart.rows[0][2].GetText(), "init");
  EXPECT_EQ(after_restart.rows[0][3].GetText(), "reborn");
  EXPECT_EQ(after_restart.rows[0][4].GetInt4(), 7);
  EXPECT_EQ(after_restart.rows[1][2].GetText(), "locked_by_s1");
  EXPECT_EQ(after_restart.rows[1][3].GetText(), "epq_updated");
  EXPECT_EQ(after_restart.rows[2][2].GetText(), "upserted");
  EXPECT_EQ(after_restart.rows[2][3].GetText(), "reborn");
  EXPECT_EQ(after_restart.rows[2][4].GetInt4(), 8);
  EXPECT_EQ(after_restart.rows[3][2].GetText(), "v3row");
  EXPECT_EQ(after_restart.rows[3][3].GetText(), "reborn");
}

TEST(AlterTruncateCtasFkTest,
     SpilledPkRewriteKeySwapUint16MaxWrapAndCancelRollback) {
  P22bTestDb env("w2a_spill_wrap_cancel");

  auto count_alter_spill_files = [&]() -> size_t {
    size_t count = 0;
    std::error_code ec;
    if (!std::filesystem::exists(env.db->spill_dir(), ec)) {
      return 0;
    }
    for (const auto& entry :
         std::filesystem::directory_iterator(env.db->spill_dir(), ec)) {
      const std::string name = entry.path().filename().string();
      if (name.rfind("alter_pk_rewrite_", 0) == 0) {
        ++count;
      }
    }
    return count;
  };

  // 1. Spilled PK-changing rewrites under `work_mem = '64KB'`:
  //    120 rows * ~650 bytes each (> 78 KiB > 64 KiB) forces `SpillableRowStream`
  //    to spill to disk during Stage 1 -> Stage 2.
  env.MustExec(
      "CREATE TABLE t (id INT PRIMARY KEY, payload TEXT NOT NULL, tag INT)");
  env.MustExec("CREATE INDEX idx_tag ON t (tag)");

  const std::string pad(600, 'x');
  env.MustExec("BEGIN");
  for (int i = 1; i <= 120; ++i) {
    env.MustExec("INSERT INTO t VALUES (" + std::to_string(i) + ", 'r" +
                 std::to_string(i) + "_" + pad + "', " +
                 std::to_string(i % 17) + ")");
  }
  env.MustExec("COMMIT");

  env.MustExec("SET work_mem = '64KB'");

  // 1a. Full PK key-swap (`id -> 121 - id`): every new PK collides with an old
  //     PK; 2-stage spill rewrite must handle it cleanly with zero ghosts.
  env.MustExec("ALTER TABLE t ALTER COLUMN id TYPE INT USING (121 - id)");
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(count_alter_spill_files(), 0u);

  auto swap_check = env.MustExec(
      "SELECT id, payload FROM t WHERE id IN (1, 120) ORDER BY id");
  ASSERT_EQ(swap_check.rows.size(), 2u);
  EXPECT_EQ(swap_check.rows[0][0].GetInt4(), 1);
  EXPECT_TRUE(swap_check.rows[0][1].GetText().rfind("r120_", 0) == 0);
  EXPECT_EQ(swap_check.rows[1][0].GetInt4(), 120);
  EXPECT_TRUE(swap_check.rows[1][1].GetText().rfind("r1_", 0) == 0);

  // 1b. Duplicate PK (`23505`) detected under spill + atomic rollback + 0 leaks.
  EXPECT_EQ(
      env.ExecStatus("ALTER TABLE t ALTER COLUMN id TYPE INT USING (id % 10)")
          .sql_state(),
      SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(count_alter_spill_files(), 0u);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM t").rows[0][0].GetInt8(), 120);

  // 1c. `DROP CONSTRAINT t_pkey` -> `ADD PRIMARY KEY (id)` -> `DROP COLUMN id
  //     CASCADE` (all 3 are PK-changing spill rewrites!).
  env.MustExec("ALTER TABLE t DROP CONSTRAINT t_pkey");
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(count_alter_spill_files(), 0u);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM t").rows[0][0].GetInt8(), 120);

  env.MustExec("ALTER TABLE t ADD PRIMARY KEY (id)");
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(count_alter_spill_files(), 0u);

  env.MustExec("ALTER TABLE t DROP COLUMN id CASCADE");
  EXPECT_EQ(env.db->memory_pool()->QueryCurrentBytes(), 0u);
  EXPECT_EQ(count_alter_spill_files(), 0u);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM t").rows[0][0].GetInt8(), 120);

  // 2. `schema_version == RowCodec::kMaxSchemaVersion (0x7FFF)` wrap-around
  //    fallback (bit 15 is reserved for `RowCodec::kRowFlagHasToastMeta`):
  //    Stage a table at `schema_version = 32767`, then verify `ADD COLUMN`
  //    falls back to `StreamRewriteNonPkTable`, wrapping `schema_version -> 1`
  //    and clearing `schema_history` + `missing_default`.
  env.MustExec("CREATE TABLE wrap_t (id INT PRIMARY KEY, v INT)");
  env.MustExec("INSERT INTO wrap_t VALUES (1, 10), (2, 20)");
  {
    auto tbl_r = env.db->catalog()->GetTable("public", "wrap_t");
    ASSERT_TRUE(tbl_r.ok());
    TableCatalogEntry bumped = *tbl_r.value();
    bumped.schema_version = RowCodec::kMaxSchemaVersion;
    bumped.schema_history.push_back(SchemaVersionEntry{1u, {1u, 2u}});
    bumped.RefreshEvolutionLayouts();

    auto txn = env.db->txn_manager()->Begin(IsolationLevel::READ_COMMITTED,
                                            AccessMode::READ_WRITE, false, 0);
    ASSERT_NE(txn, nullptr);
    ASSERT_TRUE(
        env.db->catalog()
            ->StageTableMutationInTxn(
                txn.get(),
                std::make_shared<const TableCatalogEntry>(std::move(bumped)),
                {})
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(
        env.db->txn_manager()->Commit(txn.get(), env.db->catalog()).ok());
  }

  env.MustExec("ALTER TABLE wrap_t ADD COLUMN extra INT DEFAULT 77");
  auto wrapped = env.db->catalog()->GetTable("public", "wrap_t");
  ASSERT_TRUE(wrapped.ok());
  EXPECT_EQ(wrapped.value()->schema_version, 1u);
  EXPECT_TRUE(wrapped.value()->schema_history.empty());
  for (const ColumnDef& col : wrapped.value()->columns) {
    EXPECT_FALSE(col.missing_default_value.has_value());
  }
  auto wrap_rows = env.MustExec("SELECT id, v, extra FROM wrap_t ORDER BY id");
  ASSERT_EQ(wrap_rows.rows.size(), 2u);
  EXPECT_EQ(wrap_rows.rows[0][2].GetInt4(), 77);
  EXPECT_EQ(wrap_rows.rows[1][2].GetInt4(), 77);

  // 3. Cooperative query cancellation (`57014`) mid-`ALTER TABLE` & `TRUNCATE`:
  env.MustExec("CREATE TABLE cancel_t (id INT PRIMARY KEY, v INT)");
  env.MustExec("BEGIN");
  for (int i = 1; i <= 600; ++i) {
    env.MustExec("INSERT INTO cancel_t VALUES (" + std::to_string(i) + ", " +
                 std::to_string(i) + ")");
  }
  env.MustExec("COMMIT");

  // Deterministically arm a live `SessionActivity` cancellation inside a real
  // `Transaction` and verify BOTH `ALTER TABLE` rewrite and `TRUNCATE` abort
  // immediately with `57014 QUERY_CANCELED` and leave all 600 rows intact.
  auto run_cancelled_ddl = [&](std::string_view sql) -> Status {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok());
    if (!parsed.ok() || parsed.value().empty()) {
      return Status::Error(SqlState::INTERNAL_ERROR, "parse failed");
    }

    SessionActivity act(999, 0, "rocksql", "rocksql", "cancel_test", "");
    act.BeginStatementExecution(/*statement_timeout_ms=*/0);
    act.RequestCancel();

    auto txn = env.db->txn_manager()->Begin(IsolationLevel::READ_COMMITTED,
                                            AccessMode::READ_WRITE, false, 999);
    ddl::DdlContext ctx;
    ctx.services.catalog = env.db->catalog();
    ctx.txn = txn.get();
    ctx.services.activity = &act;
    ctx.services.memory_pool = env.db->memory_pool();
    ctx.services.spill_engine = env.db->spill_engine();
    ctx.spill_dir = env.db->spill_dir();

    Result<ddl::DdlResult> res =
        ddl::ExecuteDdlStatement(*parsed.value()[0], ctx);
    env.db->txn_manager()->Abort(txn.get());
    act.EndStatementExecution();
    return res.ok() ? Status::Ok() : res.status();
  };

  EXPECT_EQ(run_cancelled_ddl("ALTER TABLE cancel_t ALTER COLUMN v TYPE BIGINT")
                .sql_state(),
            SqlState::QUERY_CANCELED);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cancel_t").rows[0][0].GetInt8(),
            600);

  EXPECT_EQ(run_cancelled_ddl("TRUNCATE TABLE cancel_t").sql_state(),
            SqlState::QUERY_CANCELED);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cancel_t").rows[0][0].GetInt8(),
            600);

  // Also test end-to-end `Session::Execute` `statement_timeout` cancellation
  // mid-`ALTER TABLE` rewrite via `USING` + `pg_sleep`.
  env.MustExec("SET statement_timeout = '15ms'");
  Status timeout_alter = env.ExecStatus(
      "ALTER TABLE cancel_t ALTER COLUMN v TYPE BIGINT "
      "USING (CASE WHEN id = 1 AND pg_sleep(0.1) IS NULL THEN v::BIGINT "
      "ELSE v::BIGINT END)");
  EXPECT_EQ(timeout_alter.sql_state(), SqlState::QUERY_CANCELED);
  env.MustExec("SET statement_timeout = 0");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM cancel_t").rows[0][0].GetInt8(),
            600);
}

TEST(AlterTruncateCtasFkTest,
     PreBoundFkCascadesOnConflictMultiHopAndPlanCacheInvalidation) {
  P22bTestDb env("fk_prebound_cascades");

  // Multi-hop graph:
  //   fk_a (id)
  //     <- fk_b (a_id ON DELETE CASCADE ON UPDATE CASCADE)
  //          <- fk_c (b_id DEFAULT 0 ON DELETE SET DEFAULT ON UPDATE SET DEFAULT,
  //                   CHECK (b_id >= 0))
  env.MustExec("CREATE TABLE fk_a (id INT PRIMARY KEY, tag TEXT)");
  env.MustExec(
      "CREATE TABLE fk_b ("
      "  id INT PRIMARY KEY, "
      "  a_id INT REFERENCES fk_a(id) ON DELETE CASCADE ON UPDATE CASCADE"
      ")");
  env.MustExec(
      "CREATE TABLE fk_c ("
      "  id INT PRIMARY KEY, "
      "  b_id INT DEFAULT 0 REFERENCES fk_b(id) "
      "    ON DELETE SET DEFAULT ON UPDATE SET DEFAULT, "
      "  CONSTRAINT chk_c_nonneg CHECK (b_id >= 0)"
      ")");

  env.MustExec(
      "INSERT INTO fk_a VALUES (0, 'fallback'), (1, 'one'), (2, 'two')");
  env.MustExec("INSERT INTO fk_b VALUES (0, 0), (10, 1), (20, 2)");
  env.MustExec("INSERT INTO fk_c VALUES (100, 10), (200, 20)");

  // 1. Multi-hop `DELETE` on `fk_a`: deletes `fk_b(10)` via CASCADE, which
  //    resets `fk_c(100).b_id` to DEFAULT `0` and validates `chk_c_nonneg`.
  env.MustExec("DELETE FROM fk_a WHERE id = 1");
  EXPECT_EQ(
      env.MustExec("SELECT b_id FROM fk_c WHERE id = 100").rows[0][0].GetInt4(),
      0);

  // 2. `INSERT ... ON CONFLICT DO UPDATE` updating parent key triggers
  //    `ON UPDATE CASCADE` on `fk_b` -> `ON UPDATE SET DEFAULT` + `CHECK` on
  //    `fk_c`.
  env.MustExec("CREATE TABLE fk_up_p (id INT PRIMARY KEY, k INT UNIQUE)");
  env.MustExec(
      "CREATE TABLE fk_up_c ("
      "  id INT PRIMARY KEY, "
      "  pk INT DEFAULT 1 REFERENCES fk_up_p(k) ON UPDATE SET DEFAULT, "
      "  CONSTRAINT chk_up_pos CHECK (pk > 0)"
      ")");
  env.MustExec("INSERT INTO fk_up_p VALUES (1, 1), (2, 2)");
  env.MustExec("INSERT INTO fk_up_c VALUES (10, 2)");
  env.MustExec(
      "INSERT INTO fk_up_p VALUES (2, 20) "
      "ON CONFLICT (id) DO UPDATE SET k = EXCLUDED.k");
  EXPECT_EQ(
      env.MustExec("SELECT pk FROM fk_up_c WHERE id = 10").rows[0][0].GetInt4(),
      1);

  // 3. Prepared `DELETE` plan cached before child `ALTER TABLE` must re-bind
  //    pre-bound `FkCascadeExprMap` after child `SET DEFAULT` / `ADD CHECK`
  //    bumps `ddl_epoch` (and enforce the newly added child `CHECK` -> `23514`).
  ASSERT_TRUE(
      env.session->Parse("del_a", "DELETE FROM fk_a WHERE id = $1", {}).ok());
  env.MustExec("INSERT INTO fk_a VALUES (3, 'three'), (4, 'four')");
  env.MustExec("INSERT INTO fk_b VALUES (30, 3), (40, 4)");
  env.MustExec("INSERT INTO fk_c VALUES (300, 30), (400, 40)");

  ASSERT_TRUE(env.session->BindText("", "del_a", {"3"}).ok());
  auto p1 = env.session->ExecutePortal("", 0);
  ASSERT_TRUE(p1.ok()) << p1.status().message();
  EXPECT_EQ(
      env.MustExec("SELECT b_id FROM fk_c WHERE id = 300").rows[0][0].GetInt4(),
      0);

  // Now alter `fk_c`'s DEFAULT to `-1` (violating `chk_c_nonneg`), then reuse
  // the prepared statement `"del_a"`: `PlanCacheManager` invalidates on
  // `ddl_epoch`, re-binds `FkCascadeExprMap`, and fails with `23514`!
  env.MustExec("ALTER TABLE fk_c ALTER COLUMN b_id SET DEFAULT -1");
  ASSERT_TRUE(env.session->BindText("", "del_a", {"4"}).ok());
  auto p2 = env.session->ExecutePortal("", 0);
  ASSERT_FALSE(p2.ok());
  EXPECT_EQ(p2.status().sql_state(), SqlState::CHECK_VIOLATION);

  // 4. Self-FK cycle terminates cleanly during bind and execution.
  env.MustExec(
      "CREATE TABLE fk_self ("
      "  id INT PRIMARY KEY, "
      "  parent_id INT DEFAULT 0 REFERENCES fk_self(id) ON DELETE SET DEFAULT, "
      "  CONSTRAINT chk_self CHECK (parent_id >= 0)"
      ")");
  env.MustExec("INSERT INTO fk_self VALUES (0, 0), (1, 0), (2, 1)");
  env.MustExec("DELETE FROM fk_self WHERE id = 1");
  EXPECT_EQ(env.MustExec("SELECT parent_id FROM fk_self WHERE id = 2")
                .rows[0][0]
                .GetInt4(),
            0);
}

TEST(AlterTruncateCtasFkTest,
     O1TruncateZeroDataTombstonesAndVacuumReclamation) {
  P22bTestDb env("o1_truncate_vacuum");

  env.MustExec(
      "CREATE TABLE big_trunc (id INT PRIMARY KEY, k INT UNIQUE, pad TEXT)");
  env.MustExec("CREATE INDEX idx_big_trunc_pad ON big_trunc (pad)");

  // Populate 2,500 rows with secondary + unique indexes.
  env.MustExec(
      "INSERT INTO big_trunc "
      "SELECT g, g * 10, 'pad_' || g::TEXT "
      "FROM generate_series(1, 2500) AS g");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM big_trunc").rows[0][0].GetInt8(),
            2500);

  auto pre_tbl = env.db->catalog()->GetTable("public", "big_trunc").value();
  const uint32_t tid = pre_tbl->table_id;
  const uint32_t old_sid = pre_tbl->effective_storage_id();
  EXPECT_EQ(old_sid, tid);

  // Execute TRUNCATE through `ddl::ExecuteDdlStatement` inside an explicit
  // transaction so we can inspect `TxnWriteBuffer` BEFORE commit and prove
  // zero row/index tombstones were buffered (only 1 `cf_meta` put!).
  {
    auto parsed = Parser::Parse("TRUNCATE TABLE big_trunc");
    ASSERT_TRUE(parsed.ok());

    auto txn = env.db->txn_manager()->Begin(IsolationLevel::READ_COMMITTED,
                                            AccessMode::READ_WRITE);
    ddl::DdlContext ctx;
    ctx.services.catalog = env.db->catalog();
    ctx.txn = txn.get();
    ctx.services.memory_pool = env.db->memory_pool();
    ctx.services.spill_engine = env.db->spill_engine();
    ctx.spill_dir = env.db->spill_dir();

    auto res = ddl::ExecuteDdlStatement(*parsed.value()[0], ctx);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value().command_tag, "TRUNCATE TABLE");

    // Strictly O(1) write buffer: 1 `cf_meta` put, zero data/index tombstones!
    EXPECT_EQ(txn->write_count(), 1u);
    EXPECT_FALSE(txn->has_uncommitted_statement_writes());
    ASSERT_EQ(txn->ddl_journal().deferred_drops().size(), 1u);
    EXPECT_EQ(txn->ddl_journal().truncated_table_ids(),
              (std::vector<uint32_t>{tid}));

    ASSERT_TRUE(
        env.db->txn_manager()->Commit(txn.get(), env.db->catalog()).ok());
  }

  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM big_trunc").rows[0][0].GetInt8(),
            0);

  auto post_tbl = env.db->catalog()->GetTable("public", "big_trunc").value();
  const uint32_t new_sid = post_tbl->effective_storage_id();
  EXPECT_NE(new_sid, old_sid);
  ASSERT_EQ(post_tbl->storage_history.size(), 1u);
  EXPECT_EQ(post_tbl->storage_history[0].storage_id, old_sid);
  EXPECT_GT(post_tbl->storage_history[0].replaced_commit_ts, 0u);
  EXPECT_FALSE(post_tbl->storage_history[0].pending_commit_ts_stamp);
  EXPECT_GE(env.db->catalog()->PendingDeferredDropCount(), 1u);

  // Run VACUUM to reclaim deferred drops and verify the old physical prefix
  // (`old_sid`) has 0 remaining keys in RocksDB!
  env.MustExec("VACUUM");
  EXPECT_EQ(env.db->catalog()->PendingDeferredDropCount(), 0u);

  const std::string old_pfx = KeyCodec::EncodeTablePrefix(old_sid);
  const std::string old_end = KeyCodec::PrefixUpperBound(old_pfx);
  auto check_txn = env.db->txn_manager()->Begin();
  auto raw_iter = check_txn->ScanRange(old_pfx, old_end);
  ASSERT_TRUE(raw_iter != nullptr);
  EXPECT_FALSE(raw_iter->Valid());
  raw_iter.reset();
  env.db->txn_manager()->Abort(check_txn.get());
}

TEST(AlterTruncateCtasFkTest, TruncateSavepointRollbackAndDoubleTruncateInTxn) {
  P22bTestDb env("truncate_savepoint");

  env.MustExec(
      "CREATE TABLE sp_t (id INT PRIMARY KEY, v INT UNIQUE, tag TEXT)");
  env.MustExec("INSERT INTO sp_t VALUES (1, 10, 'init1'), (2, 20, 'init2')");

  // 1. BEGIN; INSERT; SAVEPOINT sp1; TRUNCATE; INSERT; SELECT;
  //    ROLLBACK TO SAVEPOINT sp1; SELECT; COMMIT;
  env.MustExec("BEGIN");
  env.MustExec("INSERT INTO sp_t VALUES (3, 30, 'pre_sp')");
  env.MustExec("SAVEPOINT sp1");
  env.MustExec("TRUNCATE TABLE sp_t");
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM sp_t").rows[0][0].GetInt8(), 0);
  env.MustExec("INSERT INTO sp_t VALUES (100, 1000, 'post_trunc')");
  auto mid = env.MustExec("SELECT id, tag FROM sp_t ORDER BY id");
  ASSERT_EQ(mid.rows.size(), 1u);
  EXPECT_EQ(mid.rows[0][0].GetInt4(), 100);
  EXPECT_EQ(mid.rows[0][1].GetText(), "post_trunc");

  env.MustExec("ROLLBACK TO SAVEPOINT sp1");
  auto after_rb = env.MustExec("SELECT id, tag FROM sp_t ORDER BY id");
  ASSERT_EQ(after_rb.rows.size(), 3u);
  EXPECT_EQ(after_rb.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(after_rb.rows[1][0].GetInt4(), 2);
  EXPECT_EQ(after_rb.rows[2][0].GetInt4(), 3);
  env.MustExec("COMMIT");

  // Verify post-commit rows via PK and unique index lookups.
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM sp_t").rows[0][0].GetInt8(), 3);
  EXPECT_EQ(
      env.MustExec("SELECT tag FROM sp_t WHERE v = 30").rows[0][0].GetText(),
      "pre_sp");
  EXPECT_TRUE(env.MustExec("SELECT tag FROM sp_t WHERE id = 100").rows.empty());

  // 2. Double TRUNCATE inside one transaction discards intermediate generation
  //    writes cleanly and commits only the final generation's rows.
  env.MustExec("BEGIN");
  env.MustExec("TRUNCATE TABLE sp_t");
  env.MustExec("INSERT INTO sp_t VALUES (50, 500, 'mid_gen')");
  env.MustExec("TRUNCATE TABLE sp_t");
  env.MustExec("INSERT INTO sp_t VALUES (60, 600, 'final_gen')");
  env.MustExec("COMMIT");

  auto final_rows = env.MustExec("SELECT id, v, tag FROM sp_t ORDER BY id");
  ASSERT_EQ(final_rows.rows.size(), 1u);
  EXPECT_EQ(final_rows.rows[0][0].GetInt4(), 60);
  EXPECT_EQ(final_rows.rows[0][1].GetInt4(), 600);
  EXPECT_EQ(final_rows.rows[0][2].GetText(), "final_gen");
}

TEST(AlterTruncateCtasFkTest,
     SerializableWriteSkewAndRepeatableReadDmlAcrossTruncate) {
  P22bTestDb env("truncate_ssi_skew");

  env.MustExec("CREATE TABLE other_t (id INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE ssi_t (id INT PRIMARY KEY, v INT)");
  env.MustExec("CREATE TABLE ssi_u (id INT PRIMARY KEY, v INT)");
  env.MustExec("INSERT INTO ssi_t VALUES (1, 10), (2, 20)");
  env.MustExec("INSERT INTO ssi_u VALUES (1, 100)");

  // Case 1: T1 (`SERIALIZABLE`) begins without touching `ssi_t` (no MDL on
  // `ssi_t`). T2 (`SERIALIZABLE`) reads `ssi_u`, truncates `ssi_t`, and
  // commits. T1 then reads `ssi_t` (at `old_storage_id`), writes `ssi_u`, and
  // attempts COMMIT -> MUST fail with `40001`!
  {
    auto t1 = env.db->CreateSession();
    auto t2 = env.db->CreateSession();

    P22bTestDb::MustExecOn(t1.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
    P22bTestDb::MustExecOn(t1.get(), "SELECT COUNT(*) FROM other_t");

    P22bTestDb::MustExecOn(t2.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
    P22bTestDb::MustExecOn(t2.get(), "SELECT v FROM ssi_u WHERE id = 1");
    P22bTestDb::MustExecOn(t2.get(), "TRUNCATE TABLE ssi_t");
    P22bTestDb::MustExecOn(t2.get(), "COMMIT");

    // T1 reads pre-truncate rows from `old_storage_id`.
    EXPECT_EQ(P22bTestDb::MustExecOn(t1.get(), "SELECT COUNT(*) FROM ssi_t")
                  .rows[0][0]
                  .GetInt8(),
              2);
    P22bTestDb::MustExecOn(t1.get(), "UPDATE ssi_u SET v = 101 WHERE id = 1");
    Status commit_st = P22bTestDb::ExecStatusOn(t1.get(), "COMMIT");
    EXPECT_EQ(commit_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    (void)P22bTestDb::ExecStatusOn(t1.get(), "ROLLBACK");
  }

  // Case 2: Post-`TRUNCATE` writer `T3` vs pre-`TRUNCATE` reader `T1` write
  // skew across physical storage generations (point lookup on `old_storage_id`
  // vs insert on `new_storage_id`) -> MUST fail with `40001`!
  env.MustExec("INSERT INTO ssi_t VALUES (1, 10), (2, 20)");
  {
    auto t1 = env.db->CreateSession();
    auto t2 = env.db->CreateSession();
    auto t3 = env.db->CreateSession();

    P22bTestDb::MustExecOn(t1.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
    P22bTestDb::MustExecOn(t1.get(), "SELECT COUNT(*) FROM other_t");

    // T2 (READ COMMITTED) truncates `ssi_t` and commits.
    P22bTestDb::MustExecOn(t2.get(), "TRUNCATE TABLE ssi_t");

    // T3 (SERIALIZABLE) reads `ssi_u`, writes row id=1 into `ssi_t`'s NEW
    // `storage_id`, and commits.
    P22bTestDb::MustExecOn(t3.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE");
    P22bTestDb::MustExecOn(t3.get(), "SELECT v FROM ssi_u WHERE id = 1");
    P22bTestDb::MustExecOn(t3.get(), "INSERT INTO ssi_t VALUES (1, 999)");
    P22bTestDb::MustExecOn(t3.get(), "COMMIT");

    // T1 (older snapshot) point-reads id=1 from `ssi_t`'s OLD `storage_id`
    // and updates `ssi_u` -> logical `table_id` SSI normalization detects the
    // cross-generation rw-antidependency (`40001`)!
    EXPECT_EQ(
        P22bTestDb::MustExecOn(t1.get(), "SELECT v FROM ssi_t WHERE id = 1")
            .rows[0][0]
            .GetInt4(),
        10);
    P22bTestDb::MustExecOn(t1.get(), "UPDATE ssi_u SET v = 202 WHERE id = 1");
    Status commit_st = P22bTestDb::ExecStatusOn(t1.get(), "COMMIT");
    EXPECT_EQ(commit_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    (void)P22bTestDb::ExecStatusOn(t1.get(), "ROLLBACK");
  }

  // Case 3: REPEATABLE READ `UPDATE` / `DELETE` / `SELECT ... FOR UPDATE` on a
  // table truncated after snapshot pin must raise `40001` instead of silently
  // writing into an obsolete or new storage generation.
  env.MustExec("TRUNCATE TABLE ssi_t");
  env.MustExec("INSERT INTO ssi_t VALUES (1, 10), (2, 20)");
  {
    auto rr = env.db->CreateSession();
    P22bTestDb::MustExecOn(rr.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
    P22bTestDb::MustExecOn(rr.get(), "SELECT COUNT(*) FROM other_t");

    env.MustExec("TRUNCATE TABLE ssi_t");

    EXPECT_EQ(P22bTestDb::ExecStatusOn(rr.get(),
                                       "UPDATE ssi_t SET v = 50 WHERE id = 1")
                  .sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    P22bTestDb::MustExecOn(rr.get(), "ROLLBACK");
  }

  // Case 4: REPEATABLE READ and SERIALIZABLE `INSERT` (both plain and
  // `ON CONFLICT DO UPDATE`) on a table truncated after snapshot pin must fail
  // with `40001 SERIALIZATION_FAILURE`.
  for (const char* begin_sql :
       {"BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ",
        "BEGIN TRANSACTION ISOLATION LEVEL SERIALIZABLE"}) {
    env.MustExec("TRUNCATE TABLE ssi_t");
    env.MustExec("INSERT INTO ssi_t VALUES (1, 10)");

    auto s_plain = env.db->CreateSession();
    auto s_upsert = env.db->CreateSession();
    P22bTestDb::MustExecOn(s_plain.get(), begin_sql);
    P22bTestDb::MustExecOn(s_plain.get(), "SELECT COUNT(*) FROM other_t");
    P22bTestDb::MustExecOn(s_upsert.get(), begin_sql);
    P22bTestDb::MustExecOn(s_upsert.get(), "SELECT COUNT(*) FROM other_t");

    env.MustExec("TRUNCATE TABLE ssi_t");

    EXPECT_EQ(P22bTestDb::ExecStatusOn(s_plain.get(),
                                       "INSERT INTO ssi_t VALUES (9, 90)")
                  .sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    P22bTestDb::MustExecOn(s_plain.get(), "ROLLBACK");

    EXPECT_EQ(P22bTestDb::ExecStatusOn(
                  s_upsert.get(),
                  "INSERT INTO ssi_t VALUES (1, 99) "
                  "ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v")
                  .sql_state(),
              SqlState::SERIALIZATION_FAILURE);
    P22bTestDb::MustExecOn(s_upsert.get(), "ROLLBACK");
  }

  // Case 5: REPEATABLE READ `INSERT` into a child table referencing a parent
  // table truncated after snapshot pin must fail with `40001` (NOT `23503`):
  //   5a. `TRUNCATE TABLE parent_fk CASCADE` -> `INSERT INTO child_fk` fails
  //       with `40001`.
  //   5b. `TRUNCATE TABLE parent_solo` while `child_in_rr` is created inside
  //       the RR txn (so `PhysicalInsert` passes on `child_in_rr`) ->
  //       `FkEnforcer::VerifyChildRowOutgoingFks` rejects the truncated parent
  //       with `40001` (NOT `23503`)!
  env.MustExec("CREATE TABLE parent_fk (id INT PRIMARY KEY)");
  env.MustExec(
      "CREATE TABLE child_fk (id INT PRIMARY KEY, "
      "p_id INT REFERENCES parent_fk(id))");
  env.MustExec("INSERT INTO parent_fk VALUES (1)");
  env.MustExec("INSERT INTO child_fk VALUES (10, 1)");
  {
    auto rr = env.db->CreateSession();
    P22bTestDb::MustExecOn(rr.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
    P22bTestDb::MustExecOn(rr.get(), "SELECT COUNT(*) FROM other_t");

    env.MustExec("TRUNCATE TABLE parent_fk CASCADE");

    Status ins_st = P22bTestDb::ExecStatusOn(
        rr.get(), "INSERT INTO child_fk VALUES (99, 1)");
    EXPECT_EQ(ins_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    P22bTestDb::MustExecOn(rr.get(), "ROLLBACK");
  }

  env.MustExec("CREATE TABLE parent_solo (id INT PRIMARY KEY)");
  env.MustExec("INSERT INTO parent_solo VALUES (1)");
  {
    auto rr = env.db->CreateSession();
    P22bTestDb::MustExecOn(rr.get(),
                           "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
    P22bTestDb::MustExecOn(rr.get(), "SELECT COUNT(*) FROM other_t");

    env.MustExec("TRUNCATE TABLE parent_solo");

    P22bTestDb::MustExecOn(rr.get(),
                           "CREATE TABLE child_in_rr ("
                           "  id INT PRIMARY KEY, "
                           "  p_id INT REFERENCES parent_solo(id)"
                           ")");
    Status fk_st = P22bTestDb::ExecStatusOn(
        rr.get(), "INSERT INTO child_in_rr VALUES (1, 1)");
    EXPECT_EQ(fk_st.sql_state(), SqlState::SERIALIZATION_FAILURE);
    P22bTestDb::MustExecOn(rr.get(), "ROLLBACK");
  }
}

TEST(AlterTruncateCtasFkTest,
     PointPlanCacheInvalidationMvccAndChangeStreamTruncateEvent) {
  P22bTestDb env("truncate_point_plan_cdc");

  env.MustExec("CREATE TABLE other_t (id INT PRIMARY KEY)");
  env.MustExec("CREATE TABLE pt_t (id INT PRIMARY KEY, u INT UNIQUE, v TEXT)");
  env.MustExec(
      "INSERT INTO pt_t VALUES (1, 100, 'before1'), (2, 200, 'before2')");

  const uint32_t tid =
      env.db->catalog()->GetTable("public", "pt_t").value()->table_id;

  // Warm prepared `PointPlan` queries for both PK and unique secondary index.
  ASSERT_TRUE(
      env.session->Parse("pk_pt", "SELECT v FROM pt_t WHERE id = $1", {}).ok());
  ASSERT_TRUE(
      env.session->Parse("uq_pt", "SELECT v FROM pt_t WHERE u = $1", {}).ok());

  auto run_prepared = [](Session* s, const std::string& stmt,
                         const std::string& arg) -> PortalExecuteResult {
    EXPECT_TRUE(s->BindText("", stmt, {arg}).ok());
    auto res = s->ExecutePortal("", 0);
    EXPECT_TRUE(res.ok()) << res.status().message();
    return std::move(res).value();
  };

  EXPECT_EQ(run_prepared(env.session.get(), "pk_pt", "1").rows[0][0].GetText(),
            "before1");
  EXPECT_EQ(
      run_prepared(env.session.get(), "uq_pt", "200").rows[0][0].GetText(),
      "before2");

  // Pin an older REPEATABLE READ session BEFORE `TRUNCATE`.
  auto rr = env.db->CreateSession();
  P22bTestDb::MustExecOn(rr.get(),
                         "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ");
  P22bTestDb::MustExecOn(rr.get(), "SELECT COUNT(*) FROM other_t");

  // Subscribe to `ChangeStream` for logical `tid`.
  auto sub = env.db->change_stream()->Subscribe({tid});

  // Execute `TRUNCATE TABLE pt_t` + insert a new row into the swapped storage.
  env.MustExec("TRUNCATE TABLE pt_t");
  env.MustExec("INSERT INTO pt_t VALUES (1, 100, 'after1')");

  // Cached prepared `PointPlan`s invalidate via `schema_epoch` and observe the
  // new generation immediately.
  EXPECT_EQ(run_prepared(env.session.get(), "pk_pt", "1").rows[0][0].GetText(),
            "after1");
  EXPECT_TRUE(run_prepared(env.session.get(), "pk_pt", "2").rows.empty());
  EXPECT_EQ(
      run_prepared(env.session.get(), "uq_pt", "100").rows[0][0].GetText(),
      "after1");
  EXPECT_TRUE(run_prepared(env.session.get(), "uq_pt", "200").rows.empty());

  // Older REPEATABLE READ snapshot executing `PointPlan`s routes through
  // `effective_storage_id_for_read_ts(rr.read_ts)` and sees pre-truncate rows!
  EXPECT_EQ(P22bTestDb::MustExecOn(rr.get(), "SELECT v FROM pt_t WHERE id = 1")
                .rows[0][0]
                .GetText(),
            "before1");
  EXPECT_EQ(P22bTestDb::MustExecOn(rr.get(), "SELECT v FROM pt_t WHERE u = 200")
                .rows[0][0]
                .GetText(),
            "before2");
  P22bTestDb::MustExecOn(rr.get(), "COMMIT");

  // Poll `ChangeStream`: must deliver `ChangeOp::TRUNCATE` then `ChangeOp::PUT`,
  // BOTH keyed by logical `tid` (never physical `storage_id`!).
  std::vector<ChangeBatch> batches;
  EXPECT_EQ(env.db->change_stream()->Poll(&sub, /*timeout_ms=*/0, &batches),
            ChangePollStatus::OK);
  std::vector<ChangeEvent> events;
  for (const ChangeBatch& b : batches) {
    for (const ChangeEvent& ev : b.events) {
      events.push_back(ev);
    }
  }
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].table_id, tid);
  EXPECT_EQ(events[0].op, ChangeOp::TRUNCATE);
  EXPECT_EQ(events[1].table_id, tid);
  EXPECT_EQ(events[1].op, ChangeOp::PUT);

  // Same-transaction `TRUNCATE` + `INSERT` emits `TRUNCATE` strictly BEFORE
  // `PUT` in the same `ChangeBatch`.
  env.MustExec("BEGIN");
  env.MustExec("TRUNCATE TABLE pt_t");
  env.MustExec("INSERT INTO pt_t VALUES (9, 900, 'same_txn')");
  env.MustExec("COMMIT");

  batches.clear();
  EXPECT_EQ(env.db->change_stream()->Poll(&sub, /*timeout_ms=*/0, &batches),
            ChangePollStatus::OK);
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches[0].events.size(), 2u);
  EXPECT_EQ(batches[0].events[0].table_id, tid);
  EXPECT_EQ(batches[0].events[0].op, ChangeOp::TRUNCATE);
  EXPECT_EQ(batches[0].events[1].table_id, tid);
  EXPECT_EQ(batches[0].events[1].op, ChangeOp::PUT);

  // Never-committed `CREATE -> TRUNCATE -> DROP` co-committed with another
  // table's write must NOT emit a phantom `ChangeOp::TRUNCATE` event.
  auto all_sub = env.db->change_stream()->Subscribe({});
  env.MustExec("BEGIN");
  env.MustExec("CREATE TABLE ghost_t (id INT PRIMARY KEY)");
  env.MustExec("TRUNCATE TABLE ghost_t");
  env.MustExec("DROP TABLE ghost_t");
  env.MustExec("INSERT INTO pt_t VALUES (10, 1000, 'co_commit')");
  env.MustExec("COMMIT");

  batches.clear();
  EXPECT_EQ(env.db->change_stream()->Poll(&all_sub, /*timeout_ms=*/0, &batches),
            ChangePollStatus::OK);
  ASSERT_EQ(batches.size(), 1u);
  ASSERT_EQ(batches[0].events.size(), 1u);
  EXPECT_EQ(batches[0].events[0].table_id, tid);
  EXPECT_EQ(batches[0].events[0].op, ChangeOp::PUT);
}

TEST(AlterTruncateCtasFkTest,
     FullLifecycleOnPostTruncateSwappedStorageIdAcrossReopen) {
  P22bTestDb env("post_truncate_lifecycle");

  env.MustExec(
      "CREATE TABLE parent_t (id INT PRIMARY KEY, code INT UNIQUE, name TEXT)");
  env.MustExec(
      "CREATE TABLE child_t ("
      "  id INT PRIMARY KEY, "
      "  p_id INT REFERENCES parent_t(id) ON DELETE CASCADE ON UPDATE CASCADE, "
      "  val INT"
      ")");
  env.MustExec("INSERT INTO parent_t VALUES (1, 10, 'old')");
  env.MustExec("INSERT INTO child_t VALUES (1, 1, 100)");

  // Truncate both tables so both have `storage_id != table_id`.
  env.MustExec("TRUNCATE TABLE parent_t CASCADE");

  auto p_meta = env.db->catalog()->GetTable("public", "parent_t").value();
  auto c_meta = env.db->catalog()->GetTable("public", "child_t").value();
  EXPECT_NE(p_meta->effective_storage_id(), p_meta->table_id);
  EXPECT_NE(c_meta->effective_storage_id(), c_meta->table_id);

  // Exercise INSERT, ON CONFLICT DO UPDATE, UPDATE (PK + unique + FK cascade),
  // DELETE (FK cascade), CREATE INDEX, IndexScan, ANALYZE, and ALTER TABLE on
  // tables with `storage_id != table_id`.
  env.MustExec(
      "INSERT INTO parent_t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c')");
  env.MustExec("INSERT INTO child_t VALUES (10, 1, 5), (20, 2, 6), (30, 3, 7)");

  env.MustExec(
      "INSERT INTO parent_t VALUES (2, 20, 'b_upsert') "
      "ON CONFLICT (id) DO UPDATE SET name = EXCLUDED.name");
  env.MustExec("UPDATE parent_t SET id = 22, code = 220 WHERE id = 2");
  env.MustExec("DELETE FROM parent_t WHERE id = 3");

  env.MustExec("CREATE INDEX idx_parent_name ON parent_t (name)");
  env.MustExec("CREATE INDEX idx_child_val ON child_t (val)");
  env.MustExec("ANALYZE parent_t");
  env.MustExec("ANALYZE child_t");

  // O(1) ADD COLUMN + full-table rewrite ALTER COLUMN TYPE on swapped table.
  env.MustExec("ALTER TABLE parent_t ADD COLUMN extra INT DEFAULT 7");
  env.MustExec("ALTER TABLE child_t ALTER COLUMN val TYPE BIGINT");

  // Reopen database from disk and verify full durability and index parity.
  env.Open();

  auto p_reopen = env.db->catalog()->GetTable("public", "parent_t").value();
  EXPECT_NE(p_reopen->effective_storage_id(), p_reopen->table_id);

  auto p_rows =
      env.MustExec("SELECT id, code, name, extra FROM parent_t ORDER BY id");
  ASSERT_EQ(p_rows.rows.size(), 2u);
  EXPECT_EQ(p_rows.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(p_rows.rows[0][1].GetInt4(), 10);
  EXPECT_EQ(p_rows.rows[0][2].GetText(), "a");
  EXPECT_EQ(p_rows.rows[0][3].GetInt4(), 7);
  EXPECT_EQ(p_rows.rows[1][0].GetInt4(), 22);
  EXPECT_EQ(p_rows.rows[1][1].GetInt4(), 220);
  EXPECT_EQ(p_rows.rows[1][2].GetText(), "b_upsert");
  EXPECT_EQ(p_rows.rows[1][3].GetInt4(), 7);

  // Verify secondary index scan on post-truncate table.
  EXPECT_EQ(env.MustExec("SELECT id FROM parent_t WHERE name = 'b_upsert'")
                .rows[0][0]
                .GetInt4(),
            22);
  EXPECT_EQ(env.MustExec("SELECT p_id FROM child_t WHERE val = 6")
                .rows[0][0]
                .GetInt4(),
            22);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM child_t").rows[0][0].GetInt8(),
            2);

  // Verify DROP TABLE + VACUUM reclaims the swapped physical `storage_id`!
  const uint32_t dropped_sid = p_reopen->effective_storage_id();
  env.MustExec("DROP TABLE child_t");
  env.MustExec("DROP TABLE parent_t");
  env.MustExec("VACUUM");
  EXPECT_EQ(env.db->catalog()->PendingDeferredDropCount(), 0u);

  const std::string pfx = KeyCodec::EncodeTablePrefix(dropped_sid);
  const std::string end = KeyCodec::PrefixUpperBound(pfx);
  auto check_txn = env.db->txn_manager()->Begin();
  auto raw_iter = check_txn->ScanRange(pfx, end);
  ASSERT_TRUE(raw_iter != nullptr);
  EXPECT_FALSE(raw_iter->Valid());
  raw_iter.reset();
  env.db->txn_manager()->Abort(check_txn.get());
}

TEST(AlterTruncateCtasFkIntegrationTest,
     FkEnforcerScanAndCascadeLoopsHonorCancellation) {
  P22bTestDb env("fk_enforcer_cancel");

  env.MustExec("CREATE TABLE fk_p (id INT PRIMARY KEY, v INT)");
  env.MustExec(
      "CREATE TABLE fk_c ("
      "  id INT PRIMARY KEY, "
      "  p_id INT REFERENCES fk_p(id) ON DELETE CASCADE"
      ")");
  env.MustExec(
      "INSERT INTO fk_p SELECT g, g FROM generate_series(1, 400) AS g");
  env.MustExec(
      "INSERT INTO fk_c SELECT g, ((g - 1) % 400) + 1 "
      "FROM generate_series(1, 600) AS g");

  auto p_tbl = env.db->catalog()->GetTable("public", "fk_p").value();
  auto c_tbl = env.db->catalog()->GetTable("public", "fk_c").value();

  // 1. Cancelled `FkEnforcer` parent->child cascade / scan aborts promptly with
  //    `SqlState::QUERY_CANCELED`.
  {
    auto txn = env.db->txn_manager()->Begin();
    SessionActivity activity(/*pid=*/101);
    activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
    ExecContext ctx;
    ctx.services.activity = &activity;
    ctx.services.catalog = env.db->catalog();

    FkEnforcer enforcer(txn.get(), env.db->catalog(), &ctx);
    for (int32_t id = 1; id <= 300; ++id) {
      ASSERT_TRUE(enforcer
                      .RecordParentDelete(
                          p_tbl, {Value::MakeInt4(id), Value::MakeInt4(id)})
                      .ok());
    }

    activity.RequestCancel();
    Status st = enforcer.FinalizeAndVerify();
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);

    activity.EndStatementExecution();
    env.db->txn_manager()->Abort(txn.get());
  }

  // 2. Cancelled `FkEnforcer` child->parent verification loop (300+ recorded
  //    child rows) aborts at the 256-row checkpoint with `QUERY_CANCELED`.
  {
    auto txn = env.db->txn_manager()->Begin();
    SessionActivity activity(/*pid=*/102);
    activity.BeginStatementExecution(/*statement_timeout_ms=*/0);
    ExecContext ctx;
    ctx.services.activity = &activity;
    ctx.services.catalog = env.db->catalog();

    FkEnforcer enforcer(txn.get(), env.db->catalog(), &ctx);
    for (int32_t id = 1; id <= 300; ++id) {
      ASSERT_TRUE(
          enforcer
              .RecordChildRow(c_tbl, {Value::MakeInt4(id), Value::MakeInt4(1)})
              .ok());
    }

    activity.RequestCancel();
    Status st = enforcer.FinalizeAndVerify();
    EXPECT_EQ(st.sql_state(), SqlState::QUERY_CANCELED);

    activity.EndStatementExecution();
    env.db->txn_manager()->Abort(txn.get());
  }

  // Verify database state is 100% untouched.
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM fk_p").rows[0][0].GetInt8(),
            400);
  EXPECT_EQ(env.MustExec("SELECT COUNT(*) FROM fk_c").rows[0][0].GetInt8(),
            600);
}

}  // namespace
}  // namespace rocksql
