// =============================================================================
// tests/integration/expr_partial_index_dml_test.cpp — Expression & Partial
// B-Tree Index DDL, Backfill, and Unified Inline DML Maintenance Tests
// =============================================================================
//
// Verifies PostgreSQL-compatible expression and partial (`WHERE`) B-Tree
// indexes across DDL, backfill, and every inline DML/maintenance path:
//   - `CREATE [UNIQUE] INDEX` backfill, duplicate detection (`23505`),
//     transactional rollback (`BEGIN; CREATE INDEX ...; ROLLBACK`),
//     immutability rejection (`42P17`), Sidecar AM rejection (`0A000`), and
//     `pg_index` / `pg_get_indexdef` catalog introspection.
//   - Partial unique `UPDATE` boundary transitions (`FALSE->TRUE`, `TRUE->FALSE`,
//     `TRUE->TRUE` key swap via `UpdatePlanBuffer`, `FALSE->FALSE` no-op;
//     Review Focus #2).
//   - `DELETE` with `ColumnPruning` when the ONLY secondary index is an
//     expression/partial index (no `kPrunedSlot` crash and zero stale index
//     keys; Review Focus #3).
//   - `INSERT ... ON CONFLICT (expr) WHERE ...`, `COPY FROM`, `FK ON DELETE /
//     UPDATE CASCADE` (plus refusal to probe partial/expression unique indexes
//     as FK parent constraints), and `ALTER TABLE` (`RENAME COLUMN`, `DROP
//     COLUMN RESTRICT/CASCADE`, `ALTER COLUMN TYPE`).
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

class ExprPartialIndexDmlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_expr_partial_dml_" + std::string(info->name()) + "_" +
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

  void ExpectErrorState(Session& sess, std::string_view sql,
                        SqlState expected) {
    auto res = sess.Execute(sql);
    ASSERT_FALSE(res.ok()) << "Expected failure for SQL: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected)
        << "SQL: " << sql << "\n  actual: " << res.status().message();
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. CREATE INDEX Backfill, Unique Semantics, Rollback, Validation, pg_catalog
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexDmlTest, CreateIndexBackfillAndUniqueSemantics) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE users ("
         "  id INT PRIMARY KEY,"
         "  email TEXT NOT NULL,"
         "  tenant_id INT NOT NULL,"
         "  active BOOLEAN NOT NULL,"
         "  doc JSONB NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO users VALUES "
         "  (1, 'Alice@Example.com', 10, true,  "
         "'{\"email\":\"alice@x.com\",\"age\":30}'::jsonb),"
         "  (2, 'Bob@Example.com',   10, true,  "
         "'{\"email\":\"bob@x.com\",\"age\":25}'::jsonb),"
         "  (3, 'OLD@Example.com',   20, false, "
         "'{\"email\":\"dup@x.com\",\"age\":40}'::jsonb),"
         "  (4, 'OLD2@Example.com',  20, false, "
         "'{\"email\":\"dup@x.com\",\"age\":45}'::jsonb)");

  // Expression B-Tree, JSONB expression B-Tree, mixed key+expression DESC, and
  // partial unique expression B-Tree (inactive duplicates at id 3 & 4 allowed).
  ExecOk(*sess, "CREATE INDEX idx_lower_email ON users (lower(email))");
  ExecOk(*sess, "CREATE INDEX idx_doc_email ON users ((doc->>'email'))");
  ExecOk(*sess,
         "CREATE INDEX idx_tenant_age ON users "
         "(tenant_id, ((doc->>'age')::int) DESC)");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_active_doc_email ON users ((doc->>'email')) "
         "WHERE active = true");

  // Inserting another inactive row with a duplicate doc->>'email' succeeds.
  ExecOk(*sess,
         "INSERT INTO users VALUES "
         "  (5, 'old3@example.com', 20, false, "
         "'{\"email\":\"alice@x.com\",\"age\":50}'::jsonb)");

  // Inserting an ACTIVE row with duplicate doc->>'email' fails with 23505.
  ExpectErrorState(*sess,
                   "INSERT INTO users VALUES "
                   "  (6, 'dup_active@example.com', 10, true, "
                   "'{\"email\":\"alice@x.com\",\"age\":22}'::jsonb)",
                   SqlState::UNIQUE_VIOLATION);

  // Backfill detects pre-existing duplicates in partial unique index (23505).
  ExpectErrorState(
      *sess,
      "CREATE UNIQUE INDEX idx_fail_dup ON users ((doc->>'email')) "
      "WHERE active = false",
      SqlState::UNIQUE_VIOLATION);

  // Transactional CREATE INDEX + ROLLBACK leaves zero catalog/index residue.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_tx_rb ON users (lower(email)) "
         "WHERE tenant_id = 10");
  ExecOk(*sess, "ROLLBACK");
  // Re-creating with the same name after ROLLBACK must succeed cleanly.
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_tx_rb ON users (lower(email)) "
         "WHERE tenant_id = 10");

  // Reject non-immutable expression (42P17) and Sidecar AM expr/partial (0A000).
  ExpectErrorState(*sess, "CREATE INDEX idx_bad_vol ON users (random())",
                   SqlState::INVALID_OBJECT_DEFINITION);
  ExpectErrorState(*sess,
                   "CREATE INDEX idx_bad_pred_vol ON users (email) "
                   "WHERE random() > 0.5",
                   SqlState::INVALID_OBJECT_DEFINITION);
  ExpectErrorState(*sess,
                   "CREATE INDEX idx_bad_bm25 ON users USING bm25 "
                   "(lower(email))",
                   SqlState::FEATURE_NOT_SUPPORTED);
  ExpectErrorState(*sess,
                   "CREATE INDEX idx_bad_bm25_where ON users USING bm25 "
                   "(email) WHERE active = true",
                   SqlState::FEATURE_NOT_SUPPORTED);

  // pg_index & pg_get_indexdef introspection: indkey has 0 for expressions,
  // indexprs and indpred are populated, and pg_get_indexdef renders both.
  QueryResult pg_idx =
      ExecOk(*sess,
             "SELECT c.relname, i.indkey, i.indexprs IS NOT NULL, "
             "       i.indpred IS NOT NULL, pg_get_indexdef(i.indexrelid) "
             "FROM pg_index i "
             "JOIN pg_class c ON c.oid = i.indexrelid "
             "WHERE c.relname IN ('idx_tenant_age', 'idx_active_doc_email') "
             "ORDER BY c.relname");
  ASSERT_EQ(pg_idx.rows.size(), 2u);
  // idx_active_doc_email
  EXPECT_EQ(pg_idx.rows[0][0].GetText(), "idx_active_doc_email");
  EXPECT_EQ(pg_idx.rows[0][1].GetText(), "0");
  EXPECT_TRUE(pg_idx.rows[0][2].GetBool());
  EXPECT_TRUE(pg_idx.rows[0][3].GetBool());
  const std::string def0 = pg_idx.rows[0][4].GetText();
  EXPECT_NE(def0.find("UNIQUE INDEX"), std::string::npos);
  EXPECT_NE(def0.find("WHERE"), std::string::npos);

  // idx_tenant_age (plain col + expression DESC)
  EXPECT_EQ(pg_idx.rows[1][0].GetText(), "idx_tenant_age");
  EXPECT_NE(pg_idx.rows[1][1].GetText().find("0"), std::string::npos);
  EXPECT_TRUE(pg_idx.rows[1][2].GetBool());
  EXPECT_FALSE(pg_idx.rows[1][3].GetBool());
  const std::string def1 = pg_idx.rows[1][4].GetText();
  EXPECT_NE(def1.find("DESC"), std::string::npos);
}

// -----------------------------------------------------------------------------
// 2. Partial Unique UPDATE Boundary Transitions (Review Focus #2)
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexDmlTest, PartialUniqueUpdateBoundaryTransitions) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  active BOOLEAN NOT NULL,"
         "  doc JSONB NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_active_code ON items ((doc->>'code')) "
         "WHERE active = true");

  ExecOk(*sess,
         "INSERT INTO items VALUES "
         "  (1, true,  '{\"code\":\"A\"}'::jsonb),"
         "  (2, false, '{\"code\":\"A\"}'::jsonb),"
         "  (3, true,  '{\"code\":\"B\"}'::jsonb),"
         "  (4, false, '{\"code\":\"B\"}'::jsonb)");

  // FALSE -> TRUE collision with row 1 raises 23505.
  ExpectErrorState(*sess, "UPDATE items SET active = true WHERE id = 2",
                   SqlState::UNIQUE_VIOLATION);

  // FALSE -> FALSE no-op succeeds even with duplicate code.
  ExecOk(*sess,
         "UPDATE items SET doc = '{\"code\":\"A\"}'::jsonb WHERE id = 4");

  // Multi-row atomic TRUE -> FALSE (row 1) + FALSE -> TRUE (row 2) handoff of
  // code 'A' in a SINGLE UPDATE statement via UpdatePlanBuffer!
  ExecOk(*sess, "UPDATE items SET active = NOT active WHERE id IN (1, 2)");

  // Now row 2 holds active 'A' and row 1 is inactive; activating row 1 fails.
  ExpectErrorState(*sess, "UPDATE items SET active = true WHERE id = 1",
                   SqlState::UNIQUE_VIOLATION);

  // Multi-row TRUE -> TRUE unique expression key swap ('A' <-> 'B') between
  // active rows 2 and 3 in a single UPDATE statement.
  ExecOk(*sess,
         "UPDATE items SET doc = CASE "
         "  WHEN id = 2 THEN '{\"code\":\"B\"}'::jsonb "
         "  ELSE '{\"code\":\"A\"}'::jsonb "
         "END "
         "WHERE id IN (2, 3)");

  // Verify final table state and unique constraint reflects swapped keys.
  QueryResult qr =
      ExecOk(*sess, "SELECT id, active, doc->>'code' FROM items ORDER BY id");
  ASSERT_EQ(qr.rows.size(), 4u);
  EXPECT_FALSE(qr.rows[0][1].GetBool());
  EXPECT_EQ(qr.rows[0][2].GetText(), "A");
  EXPECT_TRUE(qr.rows[1][1].GetBool());
  EXPECT_EQ(qr.rows[1][2].GetText(), "B");
  EXPECT_TRUE(qr.rows[2][1].GetBool());
  EXPECT_EQ(qr.rows[2][2].GetText(), "A");
  EXPECT_FALSE(qr.rows[3][1].GetBool());
  EXPECT_EQ(qr.rows[3][2].GetText(), "A");

  // Inserting a new active 'B' collides with row 2; inserting active 'C' works.
  ExpectErrorState(*sess,
                   "INSERT INTO items VALUES "
                   "  (5, true, '{\"code\":\"B\"}'::jsonb)",
                   SqlState::UNIQUE_VIOLATION);
  ExecOk(*sess,
         "INSERT INTO items VALUES (5, true, '{\"code\":\"C\"}'::jsonb)");
}

// -----------------------------------------------------------------------------
// 3. DELETE With ColumnPruning on Expression/Partial Index (Review Focus #3)
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexDmlTest, DeleteWithColumnPruningOnExprPartialIndex) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE tickets ("
         "  id INT PRIMARY KEY,"
         "  status TEXT NOT NULL,"
         "  doc JSONB NOT NULL"
         ")");
  // ONLY secondary index is a unique expression + partial index referencing
  // non-PK columns `doc` and `status`.
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_open_ticket_k ON tickets ((doc->>'k')) "
         "WHERE status = 'open'");

  ExecOk(*sess,
         "INSERT INTO tickets VALUES "
         "  (1, 'open',   '{\"k\":\"K1\"}'::jsonb),"
         "  (2, 'closed', '{\"k\":\"K1\"}'::jsonb)");

  // DELETE filtering only on PK: ColumnPruning must retain `doc` and `status`
  // so PhysicalDelete evaluates the partial expression index without hitting
  // `kPrunedSlot` and deletes the old unique key cleanly.
  ExecOk(*sess, "DELETE FROM tickets WHERE id = 1");

  // Re-inserting an open ticket with k = 'K1' MUST succeed (proves zero stale
  // index key remained after DELETE).
  ExecOk(*sess,
         "INSERT INTO tickets VALUES (3, 'open', '{\"k\":\"K1\"}'::jsonb)");

  // Duplicate open 'K1' must still fail.
  ExpectErrorState(
      *sess, "INSERT INTO tickets VALUES (4, 'open', '{\"k\":\"K1\"}'::jsonb)",
      SqlState::UNIQUE_VIOLATION);
}

// -----------------------------------------------------------------------------
// 4. ON CONFLICT (expr) WHERE, COPY FROM, FK Cascade, and ALTER TABLE
// -----------------------------------------------------------------------------

TEST_F(ExprPartialIndexDmlTest, OnConflictArbiterCopyFkAndAlterTable) {
  auto sess = db_->CreateSession();

  // 4a. ON CONFLICT ((doc->>'email')) WHERE active = true DO UPDATE
  ExecOk(*sess,
         "CREATE TABLE contacts ("
         "  id INT PRIMARY KEY,"
         "  active BOOLEAN NOT NULL,"
         "  doc JSONB NOT NULL,"
         "  hits INT NOT NULL DEFAULT 1"
         ")");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_contacts_active_email "
         "ON contacts ((doc->>'email')) WHERE active = true");

  ExecOk(*sess,
         "INSERT INTO contacts VALUES "
         "  (1, true, '{\"email\":\"a@x.com\"}'::jsonb, 1)");

  // Matching arbiter expression + predicate triggers DO UPDATE.
  ExecOk(*sess,
         "INSERT INTO contacts VALUES "
         "  (99, true, '{\"email\":\"a@x.com\"}'::jsonb, 1) "
         "ON CONFLICT ((doc->>'email')) WHERE active = true "
         "DO UPDATE SET hits = contacts.hits + 1");

  QueryResult qr = ExecOk(*sess, "SELECT id, hits FROM contacts WHERE id = 1");
  ASSERT_EQ(qr.rows.size(), 1u);
  EXPECT_EQ(qr.rows[0][1].GetInt4(), 2);

  // Inserting an INACTIVE row with same email does NOT conflict.
  ExecOk(*sess,
         "INSERT INTO contacts VALUES "
         "  (2, false, '{\"email\":\"a@x.com\"}'::jsonb, 1) "
         "ON CONFLICT ((doc->>'email')) WHERE active = true "
         "DO UPDATE SET hits = contacts.hits + 100");
  QueryResult qr_cnt = ExecOk(*sess, "SELECT count(*) FROM contacts");
  EXPECT_EQ(qr_cnt.rows[0][0].GetInt8(), 2);

  // Omitting WHERE or using non-implying predicate fails arbiter match (42P10).
  ExpectErrorState(*sess,
                   "INSERT INTO contacts VALUES "
                   "  (3, true, '{\"email\":\"b@x.com\"}'::jsonb, 1) "
                   "ON CONFLICT ((doc->>'email')) DO NOTHING",
                   SqlState::INVALID_COLUMN_REFERENCE);
  ExpectErrorState(*sess,
                   "INSERT INTO contacts VALUES "
                   "  (3, true, '{\"email\":\"b@x.com\"}'::jsonb, 1) "
                   "ON CONFLICT ((doc->>'email')) WHERE active = false "
                   "DO NOTHING",
                   SqlState::INVALID_COLUMN_REFERENCE);

  // 4b. COPY FROM maintains expression & partial unique indexes.
  const std::filesystem::path csv_path = db_dir_ / "contacts_copy.csv";
  {
    std::ofstream ofs(csv_path);
    ofs << "10,true,\"{\"\"email\"\":\"\"c@x.com\"\"}\",1\n";
    ofs << "11,false,\"{\"\"email\"\":\"\"c@x.com\"\"}\",1\n";
  }
  ExecOk(*sess,
         "COPY contacts FROM '" + csv_path.string() + "' WITH (FORMAT csv)");
  // Inserting duplicate active 'c@x.com' proves COPY populated the partial index.
  ExpectErrorState(*sess,
                   "INSERT INTO contacts VALUES "
                   "  (12, true, '{\"email\":\"c@x.com\"}'::jsonb, 1)",
                   SqlState::UNIQUE_VIOLATION);

  // 4c. FK ON DELETE CASCADE & ON UPDATE CASCADE maintain child expression/
  // partial indexes; FK cannot reference a partial/expression unique index.
  ExecOk(*sess,
         "CREATE TABLE parent_p ("
         "  id INT PRIMARY KEY,"
         "  code TEXT NOT NULL,"
         "  active BOOLEAN NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_parent_partial_code ON parent_p (code) "
         "WHERE active = true");
  // Cannot create FK referencing partial unique index (42830).
  ExpectErrorState(*sess,
                   "CREATE TABLE bad_child ("
                   "  id INT PRIMARY KEY,"
                   "  pcode TEXT REFERENCES parent_p (code)"
                   ")",
                   SqlState::INVALID_FOREIGN_KEY);

  ExecOk(*sess,
         "CREATE TABLE child_c ("
         "  id INT PRIMARY KEY,"
         "  pid INT NOT NULL REFERENCES parent_p (id) "
         "    ON UPDATE CASCADE ON DELETE CASCADE,"
         "  active BOOLEAN NOT NULL,"
         "  tag TEXT NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_child_active_tag ON child_c "
         "(pid, lower(tag)) WHERE active = true");
  ExecOk(*sess, "INSERT INTO parent_p VALUES (1, 'P1', true), (2, 'P2', true)");
  ExecOk(*sess, "INSERT INTO child_c VALUES (10, 1, true, 'Alpha')");

  // ON UPDATE CASCADE shifts child pid 1 -> 5, updating partial expr index.
  ExecOk(*sess, "UPDATE parent_p SET id = 5 WHERE id = 1");
  // Old key (1, 'alpha') must be gone; new key (5, 'alpha') must conflict.
  ExpectErrorState(*sess, "INSERT INTO child_c VALUES (11, 5, true, 'ALPHA')",
                   SqlState::UNIQUE_VIOLATION);
  ExecOk(*sess, "INSERT INTO child_c VALUES (12, 2, true, 'ALPHA')");

  // ON DELETE CASCADE deletes child 10 and removes its partial expr index entry.
  ExecOk(*sess, "DELETE FROM parent_p WHERE id = 5");
  ExecOk(*sess, "INSERT INTO parent_p VALUES (5, 'P5', true)");
  ExecOk(*sess, "INSERT INTO child_c VALUES (13, 5, true, 'alpha')");

  // 4d. ALTER TABLE RENAME COLUMN, DROP COLUMN (RESTRICT/CASCADE), ALTER TYPE.
  ExecOk(*sess,
         "CREATE TABLE ev ("
         "  id INT PRIMARY KEY,"
         "  code TEXT NOT NULL,"
         "  flag BOOLEAN NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE UNIQUE INDEX idx_ev_code ON ev (lower(code)) "
         "WHERE flag = true");
  ExecOk(*sess, "INSERT INTO ev VALUES (1, 'AbC', true)");

  // RENAME COLUMN updates index expression & predicate SQL so future DML works.
  ExecOk(*sess, "ALTER TABLE ev RENAME COLUMN code TO label");
  ExecOk(*sess, "ALTER TABLE ev RENAME COLUMN flag TO is_live");
  ExpectErrorState(*sess, "INSERT INTO ev VALUES (2, 'abc', true)",
                   SqlState::UNIQUE_VIOLATION);
  ExecOk(*sess, "INSERT INTO ev VALUES (2, 'abc', false)");

  // ALTER COLUMN TYPE re-validates and rebuilds expression index cleanly.
  ExecOk(*sess, "ALTER TABLE ev ALTER COLUMN label TYPE VARCHAR(64)");
  ExpectErrorState(*sess, "INSERT INTO ev VALUES (3, 'ABC', true)",
                   SqlState::UNIQUE_VIOLATION);

  // DROP COLUMN RESTRICT rejects column referenced by expression/partial index.
  ExpectErrorState(*sess, "ALTER TABLE ev DROP COLUMN is_live",
                   SqlState::DEPENDENT_OBJECTS_STILL_EXIST);
  // DROP COLUMN CASCADE drops the dependent partial index cleanly.
  ExecOk(*sess, "ALTER TABLE ev DROP COLUMN is_live CASCADE");
  // Duplicate label now succeeds because idx_ev_code was dropped.
  ExecOk(*sess, "INSERT INTO ev VALUES (4, 'abc')");
  // 4e. Parent table with an earlier partial/expression unique index BEFORE a
  //     full plain unique index: `ALTER TABLE ADD FOREIGN KEY` and
  //     `pg_constraint.conindid` MUST resolve the full plain unique index,
  //     never the partial/expression unique index.
  {
    ExecOk(*sess,
           "CREATE TABLE fk_parent ("
           "  id INT PRIMARY KEY,"
           "  code TEXT NOT NULL,"
           "  active BOOLEAN NOT NULL"
           ")");
    // Deliberately create partial unique BEFORE full unique!
    ExecOk(*sess,
           "CREATE UNIQUE INDEX uq_fk_parent_part ON fk_parent (code) "
           "WHERE active = true");
    ExecOk(*sess, "CREATE UNIQUE INDEX uq_fk_parent_full ON fk_parent (code)");
    ExecOk(*sess,
           "INSERT INTO fk_parent VALUES (1, 'ACTIVE_1', true), "
           "                             (2, 'INACTIVE_2', false)");

    ExecOk(*sess,
           "CREATE TABLE fk_child (id INT PRIMARY KEY, pcode TEXT NOT NULL)");
    // References INACTIVE parent row (absent from `uq_fk_parent_part`!).
    ExecOk(*sess, "INSERT INTO fk_child VALUES (100, 'INACTIVE_2')");
    ExecOk(*sess,
           "ALTER TABLE fk_child ADD CONSTRAINT fk_child_code "
           "FOREIGN KEY (pcode) REFERENCES fk_parent (code)");

    // `pg_constraint.conindid` must point to `uq_fk_parent_full`, not partial.
    QueryResult qr = ExecOk(*sess,
                            "SELECT c.relname FROM pg_constraint con "
                            "JOIN pg_class c ON c.oid = con.conindid "
                            "WHERE con.conname = 'fk_child_code'");
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetText(), "uq_fk_parent_full");
  }

  // 4f. Spillable `UpdatePlanBuffer` path (low `work_mem`) over multi-row
  //     partial `UNIQUE` boundary transitions (`FALSE->TRUE` + `TRUE->FALSE`).
  {
    ExecOk(*sess,
           "CREATE TABLE spill_part ("
           "  id INT PRIMARY KEY,"
           "  active BOOLEAN NOT NULL,"
           "  code TEXT NOT NULL,"
           "  pad TEXT NOT NULL"
           ")");
    ExecOk(*sess,
           "CREATE UNIQUE INDEX uq_spill_part ON spill_part (code) "
           "WHERE active = true");

    // 100 rows: 1..50 active with codes C_1..C_50; 51..100 inactive with the
    // SAME codes C_1..C_50 and ~1 KiB padding so `UpdatePlanBuffer` spills at
    // `work_mem = '64kB'`.
    const std::string pad(1024, 'x');
    ExecOk(*sess, "BEGIN");
    for (int i = 1; i <= 50; ++i) {
      const std::string c = "C_" + std::to_string(i);
      ExecOk(*sess, "INSERT INTO spill_part VALUES (" + std::to_string(i) +
                        ", true, '" + c + "', '" + pad + "')");
      ExecOk(*sess, "INSERT INTO spill_part VALUES (" + std::to_string(i + 50) +
                        ", false, '" + c + "', '" + pad + "')");
    }
    ExecOk(*sess, "COMMIT");

    ExecOk(*sess, "SET work_mem = '64kB'");
    // Atomically flip ALL 100 rows (`TRUE->FALSE` releases C_1..C_50 while
    // `FALSE->TRUE` claims C_1..C_50 on rows 51..100).
    ExecOk(*sess, "UPDATE spill_part SET active = NOT active");
    ExecOk(*sess, "RESET work_mem");

    QueryResult active_cnt =
        ExecOk(*sess, "SELECT count(*) FROM spill_part WHERE active = true");
    ASSERT_EQ(active_cnt.rows.size(), 1u);
    EXPECT_EQ(active_cnt.rows[0][0].GetInt8(), 50);

    // Inserting duplicate active 'C_1' must fail with `23505`.
    ExpectErrorState(*sess,
                     "INSERT INTO spill_part VALUES (999, true, 'C_1', 'z')",
                     SqlState::UNIQUE_VIOLATION);
    // Inserting inactive 'C_1' succeeds.
    ExecOk(*sess, "INSERT INTO spill_part VALUES (1000, false, 'C_1', 'z')");
  }
}

}  // namespace
}  // namespace rocksql
