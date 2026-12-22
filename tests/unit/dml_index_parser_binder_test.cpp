// =============================================================================
// Unit tests for RockSQL SQL Parser & Binder Extensions
// =============================================================================
//
// Covers:
//   - Transactions: BEGIN [ISOLATION LEVEL ...] [READ ONLY | READ WRITE]
//     [[NOT] DEFERRABLE], START TRANSACTION, COMMIT [AND [NO] CHAIN],
//     ROLLBACK [AND [NO] CHAIN], SAVEPOINT, ROLLBACK TO [SAVEPOINT],
//     RELEASE [SAVEPOINT], SET TRANSACTION, SET SESSION CHARACTERISTICS AS
//     TRANSACTION, SHOW [default_]transaction_deferrable, and rejection of
//     2PC/READ UNCOMMITTED/SET LOCAL/generic SET (0A000)
//   - Indexes: CREATE [UNIQUE] INDEX [IF NOT EXISTS] (... [ASC|DESC]),
//     DROP INDEX [IF EXISTS], and rejection of unsupported PG index features
//   - DML: UPDATE (SET coercion, column refs, alias scoping, duplicate/hidden
//     _rowid errors) and DELETE (alias scoping, WHERE validation)
//   - Utility: EXPLAIN (over SELECT/INSERT/UPDATE/DELETE) and bare VACUUM
//   - Expressions: BETWEEN / NOT BETWEEN and IN / NOT IN AST desugaring &
//     PostgreSQL three-valued logic binding
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/index_am.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"

using namespace rocksql;

namespace {

struct TempCatalogEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<Catalog> catalog;

  explicit TempCatalogEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~TempCatalogEnv() {
    catalog.reset();
    engine.reset();
    std::filesystem::remove_all(dir);
  }
};

}  // namespace

TEST(DmlIndexParserBinderTest, ParsesAndBindsM2StatementsAndDesugarsBetweenIn) {
  TempCatalogEnv env("rocksql_m2_pb_test");

  CreateTableRequest treq;
  treq.table_name = "t";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "score", {TypeId::FLOAT8}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), treq)
          .ok());

  auto stmts = Parser::Parse(
      "BEGIN ISOLATION LEVEL READ COMMITTED;"
      "CREATE UNIQUE INDEX idx_s ON t (score DESC);"
      "DROP INDEX IF EXISTS idx_s;"
      "UPDATE t SET score = id + 1 WHERE id BETWEEN 1 AND 5;"
      "DELETE FROM t WHERE id IN (1, 2);"
      "EXPLAIN SELECT id FROM t WHERE id = 1;"
      "VACUUM;"
      "COMMIT;"
      "ROLLBACK;");
  ASSERT_TRUE(stmts.ok()) << stmts.status().message();
  ASSERT_EQ(stmts.value().size(), 9u);

  auto b_begin = Binder::Bind(*stmts.value()[0], env.catalog->View());
  ASSERT_TRUE(b_begin.ok()) << b_begin.status().message();
  ASSERT_EQ(b_begin.value()->kind, BoundStmtKind::BEGIN);
  EXPECT_EQ(static_cast<BoundBegin*>(b_begin.value().get())->isolation_level,
            IsolationLevel::READ_COMMITTED);

  auto b_idx = Binder::Bind(*stmts.value()[1], env.catalog->View());
  ASSERT_TRUE(b_idx.ok()) << b_idx.status().message();
  ASSERT_EQ(b_idx.value()->kind, BoundStmtKind::CREATE_INDEX);
  auto* ci = static_cast<BoundCreateIndex*>(b_idx.value().get());
  EXPECT_EQ(ci->request.schema_name, "public");
  EXPECT_EQ(ci->request.index_name, "idx_s");
  EXPECT_EQ(ci->request.table_name, "t");
  EXPECT_TRUE(ci->request.is_unique);
  EXPECT_FALSE(ci->request.if_not_exists);
  ASSERT_EQ(ci->request.key_columns.size(), 1u);
  EXPECT_EQ(ci->request.key_columns[0].col_idx, 1u);
  EXPECT_TRUE(ci->request.key_columns[0].is_desc);

  auto b_drop = Binder::Bind(*stmts.value()[2], env.catalog->View());
  ASSERT_TRUE(b_drop.ok()) << b_drop.status().message();
  ASSERT_EQ(b_drop.value()->kind, BoundStmtKind::DROP_INDEX);
  auto* di = static_cast<BoundDropIndex*>(b_drop.value().get());
  EXPECT_EQ(di->schema_name, "public");
  EXPECT_EQ(di->index_name, "idx_s");
  EXPECT_TRUE(di->if_exists);

  auto b_upd = Binder::Bind(*stmts.value()[3], env.catalog->View());
  ASSERT_TRUE(b_upd.ok()) << b_upd.status().message();
  ASSERT_EQ(b_upd.value()->kind, BoundStmtKind::UPDATE);
  auto* bu = static_cast<BoundUpdate*>(b_upd.value().get());
  ASSERT_EQ(bu->assignments.size(), 1u);
  EXPECT_EQ(bu->assignments[0].col_idx, 1u);
  EXPECT_EQ(bu->assignments[0].value->return_type, LogicalType{TypeId::FLOAT8});
  ASSERT_TRUE(bu->where_expr != nullptr);
  EXPECT_EQ(bu->where_expr->return_type, LogicalType{TypeId::BOOLEAN});

  auto b_del = Binder::Bind(*stmts.value()[4], env.catalog->View());
  ASSERT_TRUE(b_del.ok()) << b_del.status().message();
  ASSERT_EQ(b_del.value()->kind, BoundStmtKind::DELETE);
  auto* bd = static_cast<BoundDelete*>(b_del.value().get());
  ASSERT_TRUE(bd->where_expr != nullptr);
  EXPECT_EQ(bd->where_expr->return_type, LogicalType{TypeId::BOOLEAN});

  auto b_exp = Binder::Bind(*stmts.value()[5], env.catalog->View());
  ASSERT_TRUE(b_exp.ok()) << b_exp.status().message();
  ASSERT_EQ(b_exp.value()->kind, BoundStmtKind::EXPLAIN);
  auto* be = static_cast<BoundExplain*>(b_exp.value().get());
  ASSERT_TRUE(be->inner != nullptr);
  EXPECT_EQ(be->inner->kind, BoundStmtKind::SELECT);

  auto b_vac = Binder::Bind(*stmts.value()[6], env.catalog->View());
  ASSERT_TRUE(b_vac.ok()) << b_vac.status().message();
  EXPECT_EQ(b_vac.value()->kind, BoundStmtKind::VACUUM);

  auto b_com = Binder::Bind(*stmts.value()[7], env.catalog->View());
  ASSERT_TRUE(b_com.ok()) << b_com.status().message();
  EXPECT_EQ(b_com.value()->kind, BoundStmtKind::COMMIT);

  auto b_rb = Binder::Bind(*stmts.value()[8], env.catalog->View());
  ASSERT_TRUE(b_rb.ok()) << b_rb.status().message();
  EXPECT_EQ(b_rb.value()->kind, BoundStmtKind::ROLLBACK);

  // Duplicate target column in UPDATE SET rejected with 42601
  auto bad_upd = Parser::Parse("UPDATE t SET score = 1, score = 2").value();
  auto bad_upd_res = Binder::Bind(*bad_upd[0], env.catalog->View());
  EXPECT_FALSE(bad_upd_res.ok());
  EXPECT_EQ(bad_upd_res.status().sql_state(), SqlState::SYNTAX_ERROR);
}

TEST(DmlIndexParserBinderTest, TransactionAndUtilityVariantsAndRejections) {
  TempCatalogEnv env("rocksql_m2_txn_util_test");

  CreateTableRequest treq;
  treq.table_name = "t";
  treq.columns = {{0, "id", {TypeId::INT4}, false}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), treq)
          .ok());

  auto ok_stmts = Parser::Parse(
      "BEGIN;"
      "BEGIN WORK;"
      "START TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ WRITE;"
      "BEGIN NOT DEFERRABLE;"
      "COMMIT WORK;"
      "ROLLBACK WORK;"
      "EXPLAIN INSERT INTO t VALUES (1);"
      "EXPLAIN UPDATE t SET id = 2 WHERE id = 1;"
      "EXPLAIN DELETE FROM t WHERE id = 1;");
  ASSERT_TRUE(ok_stmts.ok()) << ok_stmts.status().message();
  ASSERT_EQ(ok_stmts.value().size(), 9u);

  {
    auto b0 = Binder::Bind(*ok_stmts.value()[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    ASSERT_EQ(b0.value()->kind, BoundStmtKind::BEGIN);
    auto* bb0 = static_cast<BoundBegin*>(b0.value().get());
    EXPECT_EQ(bb0->isolation_level, std::nullopt);
    EXPECT_EQ(bb0->access_mode, std::nullopt);

    auto b1 = Binder::Bind(*ok_stmts.value()[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    ASSERT_EQ(b1.value()->kind, BoundStmtKind::BEGIN);
    auto* bb1 = static_cast<BoundBegin*>(b1.value().get());
    EXPECT_EQ(bb1->isolation_level, std::nullopt);
    EXPECT_EQ(bb1->access_mode, std::nullopt);

    auto b2 = Binder::Bind(*ok_stmts.value()[2], env.catalog->View());
    ASSERT_TRUE(b2.ok()) << b2.status().message();
    ASSERT_EQ(b2.value()->kind, BoundStmtKind::BEGIN);
    auto* bb2 = static_cast<BoundBegin*>(b2.value().get());
    EXPECT_EQ(bb2->isolation_level, IsolationLevel::REPEATABLE_READ);
    EXPECT_EQ(bb2->access_mode, AccessMode::READ_WRITE);

    auto b3 = Binder::Bind(*ok_stmts.value()[3], env.catalog->View());
    ASSERT_TRUE(b3.ok()) << b3.status().message();
    ASSERT_EQ(b3.value()->kind, BoundStmtKind::BEGIN);
    auto* bb3 = static_cast<BoundBegin*>(b3.value().get());
    EXPECT_EQ(bb3->isolation_level, std::nullopt);
    EXPECT_EQ(bb3->access_mode, std::nullopt);
    EXPECT_EQ(bb3->deferrable, false);

    auto b4 = Binder::Bind(*ok_stmts.value()[4], env.catalog->View());
    ASSERT_TRUE(b4.ok()) << b4.status().message();
    ASSERT_EQ(b4.value()->kind, BoundStmtKind::COMMIT);
    EXPECT_FALSE(static_cast<BoundCommit*>(b4.value().get())->chain);

    auto b5 = Binder::Bind(*ok_stmts.value()[5], env.catalog->View());
    ASSERT_TRUE(b5.ok()) << b5.status().message();
    ASSERT_EQ(b5.value()->kind, BoundStmtKind::ROLLBACK);
    EXPECT_FALSE(static_cast<BoundRollback*>(b5.value().get())->chain);
  }
  for (size_t i = 6; i < 9; ++i) {
    auto b = Binder::Bind(*ok_stmts.value()[i], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    EXPECT_EQ(b.value()->kind, BoundStmtKind::EXPLAIN);
  }

  // Targeted `VACUUM [schema.]table;` parses cleanly into `ast::VacuumStmt`.
  {
    auto vac_res = Parser::Parse("VACUUM t; VACUUM public.t;");
    ASSERT_TRUE(vac_res.ok()) << vac_res.status().message();
    ASSERT_EQ(vac_res.value().size(), 2u);
    const auto& v0 = static_cast<const ast::VacuumStmt&>(*vac_res.value()[0]);
    EXPECT_TRUE(v0.target_schema.empty());
    EXPECT_EQ(v0.target_table, "t");
    const auto& v1 = static_cast<const ast::VacuumStmt&>(*vac_res.value()[1]);
    EXPECT_EQ(v1.target_schema, "public");
    EXPECT_EQ(v1.target_table, "t");
  }

  const char* unsupported_sqls[] = {
      "BEGIN ISOLATION LEVEL READ UNCOMMITTED",
      "PREPARE TRANSACTION 'tx1'",
      "EXPLAIN (VERBOSE) SELECT 1",
      "EXPLAIN (FORMAT JSON) SELECT 1",
      "EXPLAIN CREATE TABLE t2 AS SELECT 1",
      "VACUUM FULL",
      "VACUUM t1, t2",
      "ANALYZE t1, t2",
      "ANALYZE t(id)",
  };
  for (const char* sql : unsupported_sqls) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << res.status().message();
  }
}

TEST(DmlIndexParserBinderTest, TransactionControlParsingAndRejections) {
  TempCatalogEnv env("rocksql_phase1_txn_ctrl_test");

  // 1. BEGIN / START TRANSACTION access modes, options, and last-option-wins.
  {
    auto p = Parser::Parse(
        "BEGIN READ ONLY;"
        "BEGIN READ WRITE;"
        "START TRANSACTION ISOLATION LEVEL READ COMMITTED, READ ONLY, NOT "
        "DEFERRABLE;"
        "BEGIN READ ONLY, READ WRITE;");
    ASSERT_TRUE(p.ok()) << p.status().message();
    ASSERT_EQ(p.value().size(), 4u);

    auto b0 = Binder::Bind(*p.value()[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    ASSERT_EQ(b0.value()->kind, BoundStmtKind::BEGIN);
    auto* bb0 = static_cast<BoundBegin*>(b0.value().get());
    EXPECT_EQ(bb0->isolation_level, std::nullopt);
    EXPECT_EQ(bb0->access_mode, AccessMode::READ_ONLY);

    auto b1 = Binder::Bind(*p.value()[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    ASSERT_EQ(b1.value()->kind, BoundStmtKind::BEGIN);
    auto* bb1 = static_cast<BoundBegin*>(b1.value().get());
    EXPECT_EQ(bb1->isolation_level, std::nullopt);
    EXPECT_EQ(bb1->access_mode, AccessMode::READ_WRITE);

    auto b2 = Binder::Bind(*p.value()[2], env.catalog->View());
    ASSERT_TRUE(b2.ok()) << b2.status().message();
    ASSERT_EQ(b2.value()->kind, BoundStmtKind::BEGIN);
    auto* bb2 = static_cast<BoundBegin*>(b2.value().get());
    EXPECT_EQ(bb2->isolation_level, IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(bb2->access_mode, AccessMode::READ_ONLY);
    EXPECT_EQ(bb2->deferrable, false);

    auto b3 = Binder::Bind(*p.value()[3], env.catalog->View());
    ASSERT_TRUE(b3.ok()) << b3.status().message();
    ASSERT_EQ(b3.value()->kind, BoundStmtKind::BEGIN);
    auto* bb3 = static_cast<BoundBegin*>(b3.value().get());
    EXPECT_EQ(bb3->isolation_level, std::nullopt);
    EXPECT_EQ(bb3->access_mode, AccessMode::READ_WRITE);
  }

  // 2. COMMIT / ROLLBACK AND [NO] CHAIN variants.
  {
    auto p = Parser::Parse(
        "COMMIT AND CHAIN;"
        "COMMIT AND NO CHAIN;"
        "ROLLBACK AND CHAIN;"
        "ROLLBACK WORK AND CHAIN;");
    ASSERT_TRUE(p.ok()) << p.status().message();
    ASSERT_EQ(p.value().size(), 4u);

    auto b0 = Binder::Bind(*p.value()[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    ASSERT_EQ(b0.value()->kind, BoundStmtKind::COMMIT);
    EXPECT_TRUE(static_cast<BoundCommit*>(b0.value().get())->chain);

    auto b1 = Binder::Bind(*p.value()[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    ASSERT_EQ(b1.value()->kind, BoundStmtKind::COMMIT);
    EXPECT_FALSE(static_cast<BoundCommit*>(b1.value().get())->chain);

    auto b2 = Binder::Bind(*p.value()[2], env.catalog->View());
    ASSERT_TRUE(b2.ok()) << b2.status().message();
    ASSERT_EQ(b2.value()->kind, BoundStmtKind::ROLLBACK);
    EXPECT_TRUE(static_cast<BoundRollback*>(b2.value().get())->chain);

    auto b3 = Binder::Bind(*p.value()[3], env.catalog->View());
    ASSERT_TRUE(b3.ok()) << b3.status().message();
    ASSERT_EQ(b3.value()->kind, BoundStmtKind::ROLLBACK);
    EXPECT_TRUE(static_cast<BoundRollback*>(b3.value().get())->chain);
  }

  // 3. Savepoint statements: SAVEPOINT, ROLLBACK TO [SAVEPOINT], RELEASE [SAVEPOINT].
  {
    auto p = Parser::Parse(
        "SAVEPOINT sp1;"
        "SAVEPOINT \"MixedCase\";"
        "ROLLBACK TO sp1;"
        "ROLLBACK WORK TO SAVEPOINT sp1;"
        "ROLLBACK TRANSACTION TO SAVEPOINT sp1;"
        "RELEASE sp1;"
        "RELEASE SAVEPOINT sp1;");
    ASSERT_TRUE(p.ok()) << p.status().message();
    ASSERT_EQ(p.value().size(), 7u);

    auto b0 = Binder::Bind(*p.value()[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    ASSERT_EQ(b0.value()->kind, BoundStmtKind::SAVEPOINT);
    EXPECT_EQ(static_cast<BoundSavepoint*>(b0.value().get())->name, "sp1");

    auto b1 = Binder::Bind(*p.value()[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    ASSERT_EQ(b1.value()->kind, BoundStmtKind::SAVEPOINT);
    EXPECT_EQ(static_cast<BoundSavepoint*>(b1.value().get())->name,
              "MixedCase");

    for (size_t i = 2; i < 5; ++i) {
      auto b = Binder::Bind(*p.value()[i], env.catalog->View());
      ASSERT_TRUE(b.ok()) << b.status().message();
      ASSERT_EQ(b.value()->kind, BoundStmtKind::ROLLBACK_TO_SAVEPOINT);
      EXPECT_EQ(static_cast<BoundRollbackToSavepoint*>(b.value().get())->name,
                "sp1");
    }

    for (size_t i = 5; i < 7; ++i) {
      auto b = Binder::Bind(*p.value()[i], env.catalog->View());
      ASSERT_TRUE(b.ok()) << b.status().message();
      ASSERT_EQ(b.value()->kind, BoundStmtKind::RELEASE_SAVEPOINT);
      EXPECT_EQ(static_cast<BoundReleaseSavepoint*>(b.value().get())->name,
                "sp1");
    }
  }

  // 4. SET TRANSACTION & SET SESSION CHARACTERISTICS AS TRANSACTION.
  {
    auto p = Parser::Parse(
        "SET TRANSACTION READ ONLY;"
        "SET TRANSACTION ISOLATION LEVEL READ COMMITTED, READ WRITE;"
        "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY, "
        "ISOLATION LEVEL READ COMMITTED;");
    ASSERT_TRUE(p.ok()) << p.status().message();
    ASSERT_EQ(p.value().size(), 3u);

    auto b0 = Binder::Bind(*p.value()[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    ASSERT_EQ(b0.value()->kind, BoundStmtKind::SET_TRANSACTION);
    auto* bs0 = static_cast<BoundSetTransaction*>(b0.value().get());
    EXPECT_EQ(bs0->isolation_level, std::nullopt);
    EXPECT_EQ(bs0->access_mode, AccessMode::READ_ONLY);

    auto b1 = Binder::Bind(*p.value()[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    ASSERT_EQ(b1.value()->kind, BoundStmtKind::SET_TRANSACTION);
    auto* bs1 = static_cast<BoundSetTransaction*>(b1.value().get());
    EXPECT_EQ(bs1->isolation_level, IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(bs1->access_mode, AccessMode::READ_WRITE);

    auto b2 = Binder::Bind(*p.value()[2], env.catalog->View());
    ASSERT_TRUE(b2.ok()) << b2.status().message();
    ASSERT_EQ(b2.value()->kind, BoundStmtKind::SET_SESSION_CHARACTERISTICS);
    auto* bsc = static_cast<BoundSetSessionCharacteristics*>(b2.value().get());
    EXPECT_EQ(bsc->isolation_level, IsolationLevel::READ_COMMITTED);
    EXPECT_EQ(bsc->access_mode, AccessMode::READ_ONLY);
  }

  // 5. Unsupported PG transaction / 2PC variants -> 0A000.
  const char* unsupported_sqls[] = {
      "SET TRANSACTION ISOLATION LEVEL READ UNCOMMITTED",
      ("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ "
       "UNCOMMITTED"),
      "SET LOCAL TRANSACTION READ ONLY",
      "SET TRANSACTION SNAPSHOT '000003A1-1'",
      "PREPARE TRANSACTION 'tx1'",
      "COMMIT PREPARED 'tx1'",
      "ROLLBACK PREPARED 'tx1'",
  };
  for (const char* sql : unsupported_sqls) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << res.status().message();
  }
}

TEST(DmlIndexParserBinderTest, ParsesSetShowResetGucStatementsAndRejections) {
  auto ok_stmts = Parser::Parse(
      "SET statement_timeout = 100;"
      "SET statement_timeout = -1;"
      "SET LOCAL statement_timeout = '2s';"
      "SET SESSION idle_in_transaction_session_timeout = '500ms';"
      "SET statement_timeout TO DEFAULT;"
      "SET LOCAL statement_timeout TO DEFAULT;"
      "RESET statement_timeout;"
      "RESET ALL;"
      "SET application_name = 'app';"
      "SET application_name = true;"
      "SET statement_timeout = 1.5;"
      "SET search_path TO public;"
      "SHOW statement_timeout;"
      "SHOW TRANSACTION ISOLATION LEVEL;");
  ASSERT_TRUE(ok_stmts.ok()) << ok_stmts.status().message();
  ASSERT_EQ(ok_stmts.value().size(), 14u);

  auto expect_set = [&](size_t idx, std::string_view name, bool is_local,
                        bool is_default, bool is_reset, bool is_reset_all,
                        std::string_view value_text) {
    ASSERT_EQ(ok_stmts.value()[idx]->kind, ast::StmtKind::SET_GUC) << idx;
    const auto* g =
        static_cast<const ast::SetGucStmt*>(ok_stmts.value()[idx].get());
    EXPECT_EQ(g->name, name) << idx;
    EXPECT_EQ(g->is_local, is_local) << idx;
    EXPECT_EQ(g->is_default, is_default) << idx;
    EXPECT_EQ(g->is_reset, is_reset) << idx;
    EXPECT_EQ(g->is_reset_all, is_reset_all) << idx;
    EXPECT_EQ(g->value_text, value_text) << idx;
  };

  expect_set(0, "statement_timeout", false, false, false, false, "100");
  expect_set(1, "statement_timeout", false, false, false, false, "-1");
  expect_set(2, "statement_timeout", true, false, false, false, "2s");
  expect_set(3, "idle_in_transaction_session_timeout", false, false, false,
             false, "500ms");
  expect_set(4, "statement_timeout", false, true, false, false, "");
  expect_set(5, "statement_timeout", true, true, false, false, "");
  expect_set(6, "statement_timeout", false, false, true, false, "");
  expect_set(7, "", false, false, true, true, "");
  expect_set(8, "application_name", false, false, false, false, "app");
  expect_set(9, "application_name", false, false, false, false, "true");
  expect_set(10, "statement_timeout", false, false, false, false, "1.5");
  expect_set(11, "search_path", false, false, false, false, "public");

  ASSERT_EQ(ok_stmts.value()[12]->kind, ast::StmtKind::SHOW_GUC);
  EXPECT_EQ(
      static_cast<const ast::ShowGucStmt*>(ok_stmts.value()[12].get())->name,
      "statement_timeout");

  ASSERT_EQ(ok_stmts.value()[13]->kind, ast::StmtKind::SHOW_GUC);
  EXPECT_EQ(
      static_cast<const ast::ShowGucStmt*>(ok_stmts.value()[13].get())->name,
      "transaction_isolation");

  for (const char* unsup_sql : {
           "SHOW ALL",
           "SET work_mem TO 1, 2",
           "SET statement_timeout FROM CURRENT",
       }) {
    auto res = Parser::Parse(unsup_sql);
    EXPECT_FALSE(res.ok()) << unsup_sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << unsup_sql << " -> " << res.status().message();
  }
}

TEST(DmlIndexParserBinderTest,
     IndexUpdateDeleteValidationAndBetweenInDesugaring) {
  TempCatalogEnv env("rocksql_m2_idx_dml_test");

  // Table without explicit PK has hidden `_rowid` that cannot be referenced,
  // indexed, or updated.
  CreateTableRequest treq;
  treq.table_name = "items";
  treq.columns = {{0, "a", {TypeId::INT4}, true},
                  {1, "b", {TypeId::TEXT}, true},
                  {2, "flag", {TypeId::BOOLEAN}, true}};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), treq)
          .ok());

  // Multi-column index + IF NOT EXISTS + schema-qualified DROP INDEX
  auto ddl = Parser::Parse(
      "CREATE INDEX IF NOT EXISTS idx_ab ON public.items (a ASC, b DESC);"
      "DROP INDEX public.idx_ab;");
  ASSERT_TRUE(ddl.ok()) << ddl.status().message();
  auto b_ci = Binder::Bind(*ddl.value()[0], env.catalog->View());
  ASSERT_TRUE(b_ci.ok()) << b_ci.status().message();
  auto* ci = static_cast<BoundCreateIndex*>(b_ci.value().get());
  EXPECT_TRUE(ci->request.if_not_exists);
  EXPECT_FALSE(ci->request.is_unique);
  ASSERT_EQ(ci->request.key_columns.size(), 2u);
  EXPECT_EQ(ci->request.key_columns[0].col_idx, 0u);
  EXPECT_FALSE(ci->request.key_columns[0].is_desc);
  EXPECT_EQ(ci->request.key_columns[1].col_idx, 1u);
  EXPECT_TRUE(ci->request.key_columns[1].is_desc);

  auto b_di = Binder::Bind(*ddl.value()[1], env.catalog->View());
  ASSERT_TRUE(b_di.ok()) << b_di.status().message();
  auto* di = static_cast<BoundDropIndex*>(b_di.value().get());
  EXPECT_EQ(di->schema_name, "public");
  EXPECT_EQ(di->index_name, "idx_ab");
  EXPECT_FALSE(di->if_exists);

  // Unsupported CREATE/DROP INDEX & UPDATE/DELETE clauses -> 0A000
  const char* unsup_dml_ddl[] = {
      "CREATE INDEX ON items (a)",
      "CREATE INDEX CONCURRENTLY idx_c ON items (a)",
      "CREATE INDEX idx_h ON items USING hash (a)",
      "CREATE INDEX idx_nf ON items (a NULLS FIRST)",
      "CREATE INDEX idx_inc ON items (a) INCLUDE (b)",
      "CREATE UNIQUE INDEX idx_nnd ON items (a) NULLS NOT DISTINCT",
      "DROP INDEX idx_a, idx_b",
      "DROP INDEX CONCURRENTLY idx_a",
      "UPDATE items SET a[1:2] = 2",
      "UPDATE items SET a.b = 2",
      "SELECT 1 BETWEEN SYMMETRIC 0 AND 2",
      "SELECT 1 NOT BETWEEN SYMMETRIC 0 AND 2",
      "SELECT 'a' LIKE ANY (SELECT 'a')",
  };
  for (const char* sql : unsup_dml_ddl) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << res.status().message();
  }

  // Index semantic errors
  {
    auto p = Parser::Parse("CREATE INDEX idx_bad ON ghost (a)").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_TABLE);
  }
  {
    auto p = Parser::Parse("CREATE INDEX idx_bad ON items (missing)").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_COLUMN);
  }
  {
    auto p = Parser::Parse("CREATE INDEX idx_bad ON items (_rowid)").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_COLUMN);
  }
  {
    auto p = Parser::Parse("CREATE INDEX idx_bad ON items (a, a DESC)").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::SYNTAX_ERROR);
  }

  // UPDATE alias scoping, string literal coercion, NULL assignment, and errors
  {
    auto p = Parser::Parse(
                 "UPDATE items AS i SET a = '12', b = NULL, flag = 't' "
                 "WHERE i.a BETWEEN 1 AND 10")
                 .value();
    auto b = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* u = static_cast<BoundUpdate*>(b.value().get());
    ASSERT_EQ(u->assignments.size(), 3u);
    EXPECT_EQ(u->assignments[0].value->return_type, LogicalType{TypeId::INT4});
    EXPECT_EQ(u->assignments[1].value->return_type, LogicalType{TypeId::TEXT});
    EXPECT_EQ(u->assignments[2].value->return_type,
              LogicalType{TypeId::BOOLEAN});
  }
  {
    auto p = Parser::Parse("UPDATE items SET _rowid = 5").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_COLUMN);
  }
  {
    auto p = Parser::Parse("UPDATE items SET missing = 5").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_COLUMN);
  }
  {
    auto p =
        Parser::Parse("UPDATE items AS i SET a = 1 WHERE items.a = 1").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_TABLE);
  }
  {
    auto p = Parser::Parse("UPDATE items SET a = TRUE").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_FUNCTION);
  }
  {
    auto p = Parser::Parse("UPDATE items SET a = 1 WHERE a").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_FUNCTION);
  }
  {
    auto p = Parser::Parse("DELETE FROM items WHERE a").value();
    EXPECT_EQ(Binder::Bind(*p[0], env.catalog->View()).status().sql_state(),
              SqlState::UNDEFINED_FUNCTION);
  }

  // Verify BETWEEN / NOT BETWEEN / IN / NOT IN desugared AST shapes and binding
  {
    auto p = Parser::Parse(
                 "SELECT a BETWEEN 1 AND 5, a NOT BETWEEN 1 AND 5, "
                 "       a IN (7), a IN (1, 2, 3), a NOT IN (4, NULL) "
                 "FROM items WHERE a NOT IN (10, 20)")
                 .value();
    auto* sel = static_cast<ast::SelectStmt*>(p[0].get());
    ASSERT_EQ(sel->targets.size(), 5u);

    // a BETWEEN 1 AND 5 -> BoolOpExpr(AND, [a >= 1, a <= 5])
    ASSERT_EQ(sel->targets[0].expr->kind, ast::ExprKind::BOOL_OP);
    auto* btw = static_cast<ast::BoolOpExpr*>(sel->targets[0].expr.get());
    EXPECT_EQ(btw->op, ast::BoolOp::AND);
    ASSERT_EQ(btw->args.size(), 2u);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(btw->args[0].get())->op,
              ast::BinaryOp::GE);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(btw->args[1].get())->op,
              ast::BinaryOp::LE);

    // a NOT BETWEEN 1 AND 5 -> BoolOpExpr(OR, [a < 1, a > 5])
    ASSERT_EQ(sel->targets[1].expr->kind, ast::ExprKind::BOOL_OP);
    auto* nbtw = static_cast<ast::BoolOpExpr*>(sel->targets[1].expr.get());
    EXPECT_EQ(nbtw->op, ast::BoolOp::OR);
    ASSERT_EQ(nbtw->args.size(), 2u);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(nbtw->args[0].get())->op,
              ast::BinaryOp::LT);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(nbtw->args[1].get())->op,
              ast::BinaryOp::GT);

    // a IN (7) -> single BinaryOpExpr(EQ)
    ASSERT_EQ(sel->targets[2].expr->kind, ast::ExprKind::BINARY_OP);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(sel->targets[2].expr.get())->op,
              ast::BinaryOp::EQ);

    // a IN (1, 2, 3) -> BoolOpExpr(OR, 3 x EQ)
    ASSERT_EQ(sel->targets[3].expr->kind, ast::ExprKind::BOOL_OP);
    auto* in3 = static_cast<ast::BoolOpExpr*>(sel->targets[3].expr.get());
    EXPECT_EQ(in3->op, ast::BoolOp::OR);
    ASSERT_EQ(in3->args.size(), 3u);

    // a NOT IN (4, NULL) -> BoolOpExpr(AND, 2 x NEQ)
    ASSERT_EQ(sel->targets[4].expr->kind, ast::ExprKind::BOOL_OP);
    auto* nin = static_cast<ast::BoolOpExpr*>(sel->targets[4].expr.get());
    EXPECT_EQ(nin->op, ast::BoolOp::AND);
    ASSERT_EQ(nin->args.size(), 2u);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(nin->args[0].get())->op,
              ast::BinaryOp::NEQ);
    EXPECT_EQ(static_cast<ast::BinaryOpExpr*>(nin->args[1].get())->op,
              ast::BinaryOp::NEQ);

    auto bound = Binder::Bind(*p[0], env.catalog->View());
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    auto* bsel = static_cast<BoundSelect*>(bound.value().get());
    for (const auto& item : bsel->select_list) {
      EXPECT_EQ(item.expr->return_type, LogicalType{TypeId::BOOLEAN});
    }
  }
}

TEST(DmlIndexParserBinderTest,
     ParsesForUpdateShareClausesAndRejectsNestedContexts) {
  auto ok_stmts = Parser::Parse(
      "SELECT id FROM t FOR UPDATE;"
      "SELECT id FROM t FOR NO KEY UPDATE NOWAIT;"
      "SELECT id FROM t FOR SHARE SKIP LOCKED;"
      "SELECT id FROM t FOR KEY SHARE;"
      "SELECT * FROM t1, t2 FOR UPDATE OF T1, t2 NOWAIT;"
      "SELECT * FROM t1, \"MixedCase\" FOR SHARE OF \"MixedCase\" SKIP LOCKED;"
      "SELECT * FROM a, b FOR UPDATE OF a NOWAIT FOR SHARE OF b SKIP LOCKED;");
  ASSERT_TRUE(ok_stmts.ok()) << ok_stmts.status().message();
  ASSERT_EQ(ok_stmts.value().size(), 7u);

  auto get_sel = [&](size_t idx) -> const ast::SelectStmt* {
    EXPECT_EQ(ok_stmts.value()[idx]->kind, ast::StmtKind::SELECT);
    return static_cast<const ast::SelectStmt*>(ok_stmts.value()[idx].get());
  };

  {
    const auto* s = get_sel(0);
    ASSERT_EQ(s->locking_clauses.size(), 1u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::BLOCK);
    EXPECT_TRUE(s->locking_clauses[0].locked_rels.empty());
  }
  {
    const auto* s = get_sel(1);
    ASSERT_EQ(s->locking_clauses.size(), 1u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::NOWAIT);
  }
  {
    const auto* s = get_sel(2);
    ASSERT_EQ(s->locking_clauses.size(), 1u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::SHARE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::SKIP_LOCKED);
  }
  {
    const auto* s = get_sel(3);
    ASSERT_EQ(s->locking_clauses.size(), 1u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::SHARE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::BLOCK);
  }
  {
    const auto* s = get_sel(4);
    ASSERT_EQ(s->locking_clauses.size(), 1u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::NOWAIT);
    EXPECT_EQ(s->locking_clauses[0].locked_rels,
              (std::vector<std::string>{"t1", "t2"}));
  }
  {
    const auto* s = get_sel(5);
    ASSERT_EQ(s->locking_clauses.size(), 1u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::SHARE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::SKIP_LOCKED);
    EXPECT_EQ(s->locking_clauses[0].locked_rels,
              (std::vector<std::string>{"MixedCase"}));
  }
  {
    const auto* s = get_sel(6);
    ASSERT_EQ(s->locking_clauses.size(), 2u);
    EXPECT_EQ(s->locking_clauses[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(s->locking_clauses[0].wait_policy, LockWaitPolicy::NOWAIT);
    EXPECT_EQ(s->locking_clauses[0].locked_rels,
              (std::vector<std::string>{"a"}));
    EXPECT_EQ(s->locking_clauses[1].mode, RowLockMode::SHARE);
    EXPECT_EQ(s->locking_clauses[1].wait_policy, LockWaitPolicy::SKIP_LOCKED);
    EXPECT_EQ(s->locking_clauses[1].locked_rels,
              (std::vector<std::string>{"b"}));
  }

  // Nested SelectStmt contexts, UNIONs, VALUES, and INSERT ... SELECT must
  // reject FOR UPDATE / FOR SHARE with 0A000.
  const char* unsup_lock_sqls[] = {
      "WITH c AS (SELECT id FROM t FOR UPDATE) SELECT * FROM c",
      "SELECT * FROM (SELECT id FROM t FOR SHARE) sub",
      "SELECT * FROM t WHERE EXISTS (SELECT 1 FROM u FOR UPDATE)",
      "SELECT * FROM t WHERE id IN (SELECT id FROM u FOR SHARE)",
      "SELECT (SELECT id FROM u LIMIT 1 FOR UPDATE) FROM t",
      "INSERT INTO t SELECT id FROM u FOR UPDATE",
      "INSERT INTO t VALUES (1) FOR UPDATE",
      "SELECT id FROM t UNION SELECT id FROM u FOR UPDATE",
      "(SELECT id FROM t) UNION ALL (SELECT id FROM u) FOR UPDATE",
      "(SELECT id FROM t FOR UPDATE) UNION ALL (SELECT id FROM u)",
      "(SELECT id FROM t) UNION (SELECT id FROM u FOR SHARE)",
      "VALUES (1) FOR UPDATE",
  };
  for (const char* sql : unsup_lock_sqls) {
    auto res = Parser::Parse(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << res.status().message();
  }

  // Schema-qualified OF relation rejects with 42601.
  auto qual_of =
      Parser::Parse("SELECT id FROM public.t FOR UPDATE OF public.t");
  EXPECT_FALSE(qual_of.ok());
  EXPECT_EQ(qual_of.status().sql_state(), SqlState::SYNTAX_ERROR);
}

TEST(DmlIndexParserBinderTest,
     BindsForUpdateShareOuterJoinRulesAndReadOnlySession) {
  TempCatalogEnv env("rocksql_m2_bind_lock_rows_test");

  CreateTableRequest r1;
  r1.table_name = "t1";
  r1.columns = {{0, "id", {TypeId::INT4}, false},
                {1, "v", {TypeId::INT4}, true}};
  r1.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), r1)
          .ok());

  CreateTableRequest r2;
  r2.table_name = "t2";
  r2.columns = {{0, "id", {TypeId::INT4}, false},
                {1, "v", {TypeId::INT4}, true}};
  r2.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), r2)
          .ok());

  CreateTableRequest r3;
  r3.table_name = "t3";
  r3.columns = {{0, "id", {TypeId::INT4}, false}};
  r3.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), r3)
          .ok());

  auto bind_sql = [&](const char* sql) {
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    return Binder::Bind(*stmts.value()[0], env.catalog->View());
  };

  // 1. Base table & multi-table JOIN binding + duplicate clause merging.
  {
    auto b = bind_sql(
        "SELECT t1.v FROM t1 INNER JOIN t2 ON t1.id = t2.id "
        "FOR SHARE OF t1 FOR UPDATE OF t1 NOWAIT FOR SHARE OF t2 SKIP LOCKED");
    ASSERT_TRUE(b.ok()) << b.status().message();
    auto* sel = static_cast<const BoundSelect*>(b.value().get());
    const auto* jref = static_cast<const BoundJoinRef*>(sel->from_ref.get());
    const uint64_t t1_idx =
        static_cast<const BoundBaseTableRef*>(jref->left.get())->table_index;
    const uint64_t t2_idx =
        static_cast<const BoundBaseTableRef*>(jref->right.get())->table_index;
    ASSERT_EQ(sel->row_locks.size(), 2u);
    EXPECT_EQ(sel->row_locks[0].table->table_name, "t1");
    EXPECT_EQ(sel->row_locks[0].table_index, t1_idx);
    EXPECT_EQ(sel->row_locks[0].mode, RowLockMode::EXCLUSIVE);
    EXPECT_EQ(sel->row_locks[0].wait_policy, LockWaitPolicy::NOWAIT);
    EXPECT_EQ(sel->row_locks[1].table->table_name, "t2");
    EXPECT_EQ(sel->row_locks[1].table_index, t2_idx);
    EXPECT_EQ(sel->row_locks[1].mode, RowLockMode::SHARE);
    EXPECT_EQ(sel->row_locks[1].wait_policy, LockWaitPolicy::SKIP_LOCKED);
  }

  // 2. Non-nullable side of LEFT / RIGHT JOIN with OF <non_nullable> succeeds.
  {
    auto b_left = bind_sql(
        "SELECT t1.id FROM t1 LEFT JOIN t2 ON t1.id = t2.id FOR UPDATE OF t1");
    ASSERT_TRUE(b_left.ok()) << b_left.status().message();
    auto* sel_l = static_cast<const BoundSelect*>(b_left.value().get());
    ASSERT_EQ(sel_l->row_locks.size(), 1u);
    EXPECT_EQ(sel_l->row_locks[0].table->table_name, "t1");

    auto b_right = bind_sql(
        "SELECT t2.id FROM t1 RIGHT JOIN t2 ON t1.id = t2.id FOR SHARE OF t2");
    ASSERT_TRUE(b_right.ok()) << b_right.status().message();
    auto* sel_r = static_cast<const BoundSelect*>(b_right.value().get());
    ASSERT_EQ(sel_r->row_locks.size(), 1u);
    EXPECT_EQ(sel_r->row_locks[0].table->table_name, "t2");

    // Non-nullable side joined with a subquery OF <non_nullable> also succeeds.
    auto b_sub = bind_sql(
        "SELECT t1.id FROM t1 LEFT JOIN (SELECT id FROM t2) s ON t1.id = s.id "
        "FOR UPDATE OF t1");
    ASSERT_TRUE(b_sub.ok()) << b_sub.status().message();
    ASSERT_EQ(
        static_cast<const BoundSelect*>(b_sub.value().get())->row_locks.size(),
        1u);
  }

  // 3. Rejections with 0A000 (nullable outer-join side, GROUP BY, HAVING,
  //    DISTINCT, aggregates, no FROM, virtual tables, CTEs, table funcs).
  const char* unsup_bind_sqls[] = {
      "SELECT * FROM t1 LEFT JOIN t2 ON t1.id = t2.id FOR UPDATE",
      "SELECT * FROM t1 LEFT JOIN t2 ON t1.id = t2.id FOR UPDATE OF t2",
      "SELECT * FROM t1 RIGHT JOIN t2 ON t1.id = t2.id FOR UPDATE OF t1",
      "SELECT * FROM t1 FULL JOIN t2 ON t1.id = t2.id FOR UPDATE OF t1",
      "SELECT * FROM t1 FULL JOIN t2 ON t1.id = t2.id FOR SHARE OF t2",
      ("SELECT * FROM (t1 LEFT JOIN t2 ON t1.id = t2.id) JOIN t3 ON t1.id = "
       "t3.id FOR UPDATE OF t2"),
      "SELECT id FROM t1 GROUP BY id FOR UPDATE",
      "SELECT id FROM t1 GROUP BY id HAVING id > 0 FOR UPDATE",
      "SELECT COUNT(*) FROM t1 FOR UPDATE",
      "SELECT DISTINCT v FROM t1 FOR SHARE",
      "SELECT 1 FOR UPDATE",
      "SELECT * FROM pg_catalog.pg_class FOR UPDATE",
      "WITH c AS (SELECT id FROM t1) SELECT * FROM c FOR UPDATE",
      "WITH c AS (SELECT id FROM t1) SELECT * FROM c FOR UPDATE OF c",
      "SELECT * FROM (SELECT id FROM t1) s FOR UPDATE OF s",
      "SELECT * FROM generate_series(1, 3) g FOR UPDATE",
  };
  for (const char* sql : unsup_bind_sqls) {
    auto res = bind_sql(sql);
    EXPECT_FALSE(res.ok()) << sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << sql << " -> " << res.status().message();
  }

  // 4. Missing or alias-shadowed OF relation fails with 42P01.
  for (const char* bad_of_sql : {
           "SELECT id FROM t1 FOR UPDATE OF missing_tbl",
           "SELECT a.id FROM t1 AS a FOR UPDATE OF t1",
       }) {
    auto res = bind_sql(bad_of_sql);
    EXPECT_FALSE(res.ok()) << bad_of_sql;
    EXPECT_EQ(res.status().sql_state(), SqlState::UNDEFINED_TABLE)
        << bad_of_sql << " -> " << res.status().message();
  }

  // 5. READ ONLY transaction rejects SELECT ... FOR UPDATE/SHARE and EXPLAIN
  //    ANALYZE SELECT ... FOR UPDATE with 25006, while allowing plain EXPLAIN.
  {
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() / "rocksql_m2_ro_lock_test";
    std::filesystem::remove_all(db_dir);
    DbConfig cfg;
    cfg.data_dir = db_dir.string();
    cfg.sync_wal = false;
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE acct (id INT PRIMARY KEY, bal INT)").ok());

    ASSERT_TRUE(sess->Execute("BEGIN READ ONLY").ok());
    auto ro_sel = sess->Execute("SELECT id FROM acct FOR UPDATE");
    EXPECT_FALSE(ro_sel.ok());
    EXPECT_EQ(ro_sel.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

    ASSERT_TRUE(sess->Execute("BEGIN READ ONLY").ok());
    auto ro_share = sess->Execute("SELECT id FROM acct FOR SHARE");
    EXPECT_FALSE(ro_share.ok());
    EXPECT_EQ(ro_share.status().sql_state(),
              SqlState::READ_ONLY_SQL_TRANSACTION);
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

    ASSERT_TRUE(sess->Execute("BEGIN READ ONLY").ok());
    auto ro_exp = sess->Execute("EXPLAIN SELECT id FROM acct FOR UPDATE");
    EXPECT_TRUE(ro_exp.ok()) << ro_exp.status().message();
    auto ro_exp_an =
        sess->Execute("EXPLAIN ANALYZE SELECT id FROM acct FOR UPDATE");
    EXPECT_FALSE(ro_exp_an.ok());
    EXPECT_EQ(ro_exp_an.status().sql_state(),
              SqlState::READ_ONLY_SQL_TRANSACTION);
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

    sess.reset();
    db.reset();
    std::filesystem::remove_all(db_dir);
  }
}

TEST(DmlIndexParserBinderTest,
     SerializableDeferrableParsingBindingAndSessionGucs) {
  TempCatalogEnv env("rocksql_m2_ser_def_pb_test");

  // 1. Parse and bind SERIALIZABLE and [NOT] DEFERRABLE (including
  //    last-option-wins) across BEGIN, START TRANSACTION, SET TRANSACTION,
  //    and SET SESSION CHARACTERISTICS.
  {
    auto p = Parser::Parse(
        "BEGIN ISOLATION LEVEL SERIALIZABLE;"
        "BEGIN DEFERRABLE;"
        "BEGIN DEFERRABLE, NOT DEFERRABLE;"
        "START TRANSACTION ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE;"
        "SET TRANSACTION ISOLATION LEVEL SERIALIZABLE;"
        "SET TRANSACTION DEFERRABLE;"
        "SET TRANSACTION NOT DEFERRABLE;"
        "SET SESSION CHARACTERISTICS AS TRANSACTION "
        "ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE;");
    ASSERT_TRUE(p.ok()) << p.status().message();
    ASSERT_EQ(p.value().size(), 8u);

    auto b0 = Binder::Bind(*p.value()[0], env.catalog->View());
    ASSERT_TRUE(b0.ok()) << b0.status().message();
    auto* bb0 = static_cast<BoundBegin*>(b0.value().get());
    EXPECT_EQ(bb0->isolation_level, IsolationLevel::SERIALIZABLE);
    EXPECT_EQ(bb0->access_mode, std::nullopt);
    EXPECT_EQ(bb0->deferrable, std::nullopt);

    auto b1 = Binder::Bind(*p.value()[1], env.catalog->View());
    ASSERT_TRUE(b1.ok()) << b1.status().message();
    auto* bb1 = static_cast<BoundBegin*>(b1.value().get());
    EXPECT_EQ(bb1->isolation_level, std::nullopt);
    EXPECT_EQ(bb1->access_mode, std::nullopt);
    EXPECT_EQ(bb1->deferrable, true);

    auto b2 = Binder::Bind(*p.value()[2], env.catalog->View());
    ASSERT_TRUE(b2.ok()) << b2.status().message();
    auto* bb2 = static_cast<BoundBegin*>(b2.value().get());
    EXPECT_EQ(bb2->deferrable, false);

    auto b3 = Binder::Bind(*p.value()[3], env.catalog->View());
    ASSERT_TRUE(b3.ok()) << b3.status().message();
    auto* bb3 = static_cast<BoundBegin*>(b3.value().get());
    EXPECT_EQ(bb3->isolation_level, IsolationLevel::SERIALIZABLE);
    EXPECT_EQ(bb3->access_mode, AccessMode::READ_ONLY);
    EXPECT_EQ(bb3->deferrable, true);

    auto b4 = Binder::Bind(*p.value()[4], env.catalog->View());
    ASSERT_TRUE(b4.ok()) << b4.status().message();
    auto* bst4 = static_cast<BoundSetTransaction*>(b4.value().get());
    EXPECT_EQ(bst4->isolation_level, IsolationLevel::SERIALIZABLE);
    EXPECT_EQ(bst4->access_mode, std::nullopt);
    EXPECT_EQ(bst4->deferrable, std::nullopt);

    auto b5 = Binder::Bind(*p.value()[5], env.catalog->View());
    ASSERT_TRUE(b5.ok()) << b5.status().message();
    auto* bst5 = static_cast<BoundSetTransaction*>(b5.value().get());
    EXPECT_EQ(bst5->deferrable, true);

    auto b6 = Binder::Bind(*p.value()[6], env.catalog->View());
    ASSERT_TRUE(b6.ok()) << b6.status().message();
    auto* bst6 = static_cast<BoundSetTransaction*>(b6.value().get());
    EXPECT_EQ(bst6->deferrable, false);

    auto b7 = Binder::Bind(*p.value()[7], env.catalog->View());
    ASSERT_TRUE(b7.ok()) << b7.status().message();
    auto* bssc = static_cast<BoundSetSessionCharacteristics*>(b7.value().get());
    EXPECT_EQ(bssc->isolation_level, IsolationLevel::SERIALIZABLE);
    EXPECT_EQ(bssc->access_mode, AccessMode::READ_ONLY);
    EXPECT_EQ(bssc->deferrable, true);
  }

  // 2. Session GUCs, AND CHAIN, RESET ALL, plain EXPLAIN, and lock-free admin
  //    queries under session-default SERIALIZABLE READ ONLY DEFERRABLE.
  {
    const std::filesystem::path db_dir =
        std::filesystem::temp_directory_path() / "rocksql_m2_ser_def_sess_test";
    std::filesystem::remove_all(db_dir);
    DbConfig cfg;
    cfg.data_dir = db_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    auto db = Database::Open(cfg).value();
    auto sess_rw = db->CreateSession();
    auto sess = db->CreateSession();

    auto show_guc = [](Session* s, std::string_view name) -> std::string {
      auto res = s->Execute(std::string("SHOW ") + std::string(name));
      EXPECT_TRUE(res.ok()) << name << ": " << res.status().message();
      if (!res.ok() || res.value().empty() || res.value()[0].rows.empty()) {
        return {};
      }
      return res.value()[0].rows[0][0].GetText();
    };

    ASSERT_TRUE(
        sess_rw->Execute("CREATE TABLE items (id INT PRIMARY KEY, v INT)")
            .ok());
    ASSERT_TRUE(
        sess_rw->Execute("INSERT INTO items VALUES (1, 10), (2, 20)").ok());

    // Initial deferrable GUCs are "off" and read-only to SET/RESET.
    EXPECT_EQ(show_guc(sess.get(), "transaction_deferrable"), "off");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_deferrable"), "off");
    for (const char* ro_sql :
         {"SET transaction_deferrable = 'on'", "RESET transaction_deferrable",
          "SET default_transaction_deferrable = 'on'",
          "RESET default_transaction_deferrable"}) {
      auto ro_res = sess->Execute(ro_sql);
      EXPECT_FALSE(ro_res.ok()) << ro_sql;
      EXPECT_EQ(ro_res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
          << ro_sql;
    }

    // BEGIN + SHOW + COMMIT AND CHAIN + pre-query SET TRANSACTION.
    ASSERT_TRUE(sess->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE, "
                              "READ ONLY, DEFERRABLE")
                    .ok());
    EXPECT_EQ(show_guc(sess.get(), "transaction_isolation"), "serializable");
    EXPECT_EQ(show_guc(sess.get(), "transaction_read_only"), "on");
    EXPECT_EQ(show_guc(sess.get(), "transaction_deferrable"), "on");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_isolation"),
              "repeatable read");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_deferrable"), "off");

    ASSERT_TRUE(sess->Execute("COMMIT AND CHAIN").ok());
    EXPECT_EQ(show_guc(sess.get(), "transaction_isolation"), "serializable");
    EXPECT_EQ(show_guc(sess.get(), "transaction_read_only"), "on");
    EXPECT_EQ(show_guc(sess.get(), "transaction_deferrable"), "on");

    // Plain EXPLAIN does not consume a snapshot or block SET TRANSACTION.
    ASSERT_TRUE(sess->Execute("EXPLAIN SELECT * FROM items").ok());
    ASSERT_TRUE(sess->Execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE "
                              "READ, NOT DEFERRABLE")
                    .ok());
    EXPECT_EQ(show_guc(sess.get(), "transaction_isolation"), "repeatable read");
    EXPECT_EQ(show_guc(sess.get(), "transaction_deferrable"), "off");
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

    // Keep an active RW SERIALIZABLE transaction open while verifying that
    // lock-free admin queries, plain EXPLAIN, and BEGIN do NOT block under
    // session-default SERIALIZABLE READ ONLY DEFERRABLE.
    ASSERT_TRUE(sess_rw->Execute("BEGIN ISOLATION LEVEL SERIALIZABLE").ok());
    ASSERT_TRUE(sess_rw->Execute("SELECT * FROM items WHERE id = 1").ok());

    ASSERT_TRUE(
        sess->Execute("SET SESSION CHARACTERISTICS AS TRANSACTION "
                      "ISOLATION LEVEL SERIALIZABLE, READ ONLY, DEFERRABLE")
            .ok());
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_isolation"),
              "serializable");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_read_only"), "on");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_deferrable"), "on");
    EXPECT_EQ(show_guc(sess.get(), "transaction_deferrable"), "on");

    auto locks_res = sess->Execute("SELECT * FROM pg_catalog.pg_locks");
    ASSERT_TRUE(locks_res.ok()) << locks_res.status().message();
    EXPECT_FALSE(locks_res.value()[0].rows.empty());

    auto exp_res = sess->Execute("EXPLAIN SELECT * FROM items");
    ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();

    auto exp_locks_res =
        sess->Execute("EXPLAIN ANALYZE SELECT * FROM pg_catalog.pg_locks");
    ASSERT_TRUE(exp_locks_res.ok()) << exp_locks_res.status().message();

    // Deferred BEGIN waits only on first snapshot-consuming query, not BEGIN.
    ASSERT_TRUE(sess->Execute("BEGIN").ok());
    EXPECT_EQ(show_guc(sess.get(), "transaction_deferrable"), "on");
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
    ASSERT_TRUE(sess_rw->Execute("COMMIT").ok());

    // EXPLAIN ANALYZE marks query_executed_ so subsequent SET TRANSACTION -> 25001.
    ASSERT_TRUE(sess->Execute("BEGIN").ok());
    ASSERT_TRUE(sess->Execute("EXPLAIN ANALYZE SELECT * FROM items").ok());
    auto post_ea = sess->Execute("SET TRANSACTION NOT DEFERRABLE");
    EXPECT_FALSE(post_ea.ok());
    EXPECT_EQ(post_ea.status().sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
    ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

    // RESET ALL restores defaults to repeatable read / read write / off.
    ASSERT_TRUE(sess->Execute("RESET ALL").ok());
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_isolation"),
              "repeatable read");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_read_only"), "off");
    EXPECT_EQ(show_guc(sess.get(), "default_transaction_deferrable"), "off");

    sess.reset();
    sess_rw.reset();
    db.reset();
    std::filesystem::remove_all(db_dir);
  }
}

TEST(DmlIndexParserBinderTest, CreateGraphIndexBindingAndValidation) {
  TempCatalogEnv env("rocksql_graph_bind_test");

  CreateTableRequest treq;
  treq.table_name = "edges";
  treq.columns = {
      {0, "src_i4", {TypeId::INT4}, false},
      {1, "dst_i8", {TypeId::INT8}, false},
      {2, "src_u", {TypeId::UUID}, true},
      {3, "dst_u", {TypeId::UUID}, true},
      {4, "src_t", {TypeId::TEXT}, true},
      {5, "dst_t", {TypeId::TEXT}, true},
      {6, "w", LogicalType::Numeric(10, 2), true},
      {7, "lbl", {TypeId::TEXT}, true},
      {8, "flag", {TypeId::BOOLEAN}, true},
  };
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), treq)
          .ok());

  auto bind_sql = [&](const char* sql) {
    auto p = Parser::Parse(sql);
    EXPECT_TRUE(p.ok()) << sql << ": " << p.status().message();
    return Binder::Bind(*p.value()[0], env.catalog->View());
  };

  // 1. Valid INT4+INT8 widening -> GraphNodeKeyKind::INT64, default directed=true.
  {
    auto res = bind_sql(
        "CREATE INDEX idx_g_int ON edges USING graph (src_i4, dst_i8)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    auto* ci = static_cast<BoundCreateIndex*>(res.value().get());
    EXPECT_EQ(ci->request.access_method, IndexAccessMethod::GRAPH);
    ASSERT_EQ(ci->request.key_columns.size(), 2u);
    ASSERT_NE(ci->request.am_spec, nullptr);
    const auto* spec =
        static_cast<const GraphIndexSpec*>(ci->request.am_spec.get());
    EXPECT_EQ(spec->key_kind, GraphNodeKeyKind::INT64);
    EXPECT_TRUE(spec->directed);
    EXPECT_FALSE(spec->weight_col_id.has_value());
    EXPECT_FALSE(spec->label_col_id.has_value());
  }

  // 2. Valid UUID+UUID with directed=false, weight_col, label_col.
  {
    auto res = bind_sql(
        "CREATE INDEX idx_g_uuid ON edges USING graph (src_u, dst_u) "
        "WITH (directed = false, weight_col = 'w', label_col = 'lbl')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    auto* ci = static_cast<BoundCreateIndex*>(res.value().get());
    const auto* spec =
        static_cast<const GraphIndexSpec*>(ci->request.am_spec.get());
    EXPECT_EQ(spec->key_kind, GraphNodeKeyKind::UUID);
    EXPECT_FALSE(spec->directed);
    ASSERT_TRUE(spec->weight_col_id.has_value());
    EXPECT_EQ(*spec->weight_col_id, 6u);
    EXPECT_EQ(spec->weight_col_name, "w");
    ASSERT_TRUE(spec->label_col_id.has_value());
    EXPECT_EQ(*spec->label_col_id, 7u);
    EXPECT_EQ(spec->label_col_name, "lbl");
  }

  // 3. Valid TEXT+TEXT.
  {
    auto res =
        bind_sql("CREATE INDEX idx_g_text ON edges USING graph (src_t, dst_t)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    auto* ci = static_cast<BoundCreateIndex*>(res.value().get());
    const auto* spec =
        static_cast<const GraphIndexSpec*>(ci->request.am_spec.get());
    EXPECT_EQ(spec->key_kind, GraphNodeKeyKind::TEXT);
    EXPECT_TRUE(spec->directed);
  }

  // 4. Rejections: arity, UNIQUE, DESC, mismatched key types, bad WITH options.
  auto expect_err = [&](const char* sql, SqlState expected) {
    auto res = bind_sql(sql);
    EXPECT_FALSE(res.ok()) << sql;
    if (!res.ok()) {
      EXPECT_EQ(res.status().sql_state(), expected)
          << sql << " got: " << res.status().message();
    }
  };

  expect_err("CREATE INDEX idx_bad1 ON edges USING graph (src_i4)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad2 ON edges USING graph (src_i4, dst_i8, w)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err(
      "CREATE UNIQUE INDEX idx_bad3 ON edges USING graph (src_i4, dst_i8)",
      SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad4 ON edges USING graph (src_i4 DESC, dst_i8)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad5 ON edges USING graph (src_i4, dst_t)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err(
      "CREATE INDEX idx_bad6 ON edges USING graph (src_i4, dst_i8) "
      "WITH (unknown_opt = 1)",
      SqlState::INVALID_PARAMETER_VALUE);
  expect_err(
      "CREATE INDEX idx_bad7 ON edges USING graph (src_i4, dst_i8) "
      "WITH (directed = 'maybe')",
      SqlState::INVALID_PARAMETER_VALUE);
  expect_err(
      "CREATE INDEX idx_bad8 ON edges USING graph (src_i4, dst_i8) "
      "WITH (weight_col = 'no_such_col')",
      SqlState::UNDEFINED_COLUMN);
  expect_err(
      "CREATE INDEX idx_bad9 ON edges USING graph (src_i4, dst_i8) "
      "WITH (weight_col = 'lbl')",
      SqlState::DATATYPE_MISMATCH);
  expect_err(
      "CREATE INDEX idx_bad10 ON edges USING graph (src_i4, dst_i8) "
      "WITH (label_col = 'w')",
      SqlState::DATATYPE_MISMATCH);
  expect_err(
      "CREATE INDEX idx_bad11 ON edges USING graph (src_i4, dst_i8) "
      "WITH (weight_col = 'flag')",
      SqlState::DATATYPE_MISMATCH);
}

TEST(DmlIndexParserBinderTest,
     BindGraphTableAndScalarFunctionsPolymorphicAndErrors) {
  TempCatalogEnv env("rocksql_graph_func_bind_test");

  CreateTableRequest treq;
  treq.table_name = "edges";
  treq.columns = {
      {0, "src_i", {TypeId::INT8}, true}, {1, "dst_i", {TypeId::INT8}, true},
      {2, "src_u", {TypeId::UUID}, true}, {3, "dst_u", {TypeId::UUID}, true},
      {4, "src_t", {TypeId::TEXT}, true}, {5, "dst_t", {TypeId::TEXT}, true},
      {6, "w", {TypeId::FLOAT8}, true},   {7, "lbl", {TypeId::TEXT}, true},
  };
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), treq)
          .ok());
  auto tbl = env.catalog->GetTable("public", "edges").value();

  auto add_graph_idx = [&](std::string name, uint32_t c0, uint32_t c1,
                           GraphNodeKeyKind kind, bool with_label) {
    CreateIndexRequest ireq;
    ireq.schema_name = "public";
    ireq.index_name = std::move(name);
    ireq.table_name = "edges";
    ireq.key_columns = {{c0, false}, {c1, false}};
    ireq.access_method = IndexAccessMethod::GRAPH;
    ireq.sidecar_artifact_id = env.catalog->AllocateSidecarArtifactId().value();
    ireq.am_spec = std::make_shared<GraphIndexSpec>(
        kind, /*directed=*/true,
        /*weight_col_id=*/tbl->columns[6].col_id,
        with_label ? std::optional<uint32_t>{tbl->columns[7].col_id}
                   : std::nullopt,
        "w", with_label ? "lbl" : "");
    ASSERT_TRUE(
        test_helpers::TestCreateIndex(env.catalog.get(), env.engine.get(), ireq)
            .ok());
  };

  add_graph_idx("idx_g_int", 0, 1, GraphNodeKeyKind::INT64, true);
  add_graph_idx("idx_g_uuid", 2, 3, GraphNodeKeyKind::UUID, false);
  add_graph_idx("idx_g_text", 4, 5, GraphNodeKeyKind::TEXT, true);

  // Also add a normal B-Tree index to verify non-graph rejection (`22023`).
  CreateIndexRequest bt_req;
  bt_req.schema_name = "public";
  bt_req.index_name = "idx_bt";
  bt_req.table_name = "edges";
  bt_req.key_columns = {{0, false}};
  ASSERT_TRUE(
      test_helpers::TestCreateIndex(env.catalog.get(), env.engine.get(), bt_req)
          .ok());

  auto bind_select = [&](const char* sql,
                         std::vector<LogicalType>* param_types = nullptr) {
    auto p = Parser::Parse(sql);
    EXPECT_TRUE(p.ok()) << sql << ": " << p.status().message();
    if (param_types != nullptr) {
      return Binder::BindWithParams(*p.value()[0], env.catalog->View(), {},
                                    param_types);
    }
    return Binder::Bind(*p.value()[0], env.catalog->View());
  };

  // 1. Polymorphic `graph_bfs` output columns (`INT8`/`UUID`/`TEXT` + arrays)
  //    and `referenced_table_ids`.
  {
    std::vector<LogicalType> ptypes;
    auto res =
        bind_select("SELECT * FROM graph_bfs('idx_g_uuid', $1, 2)", &ptypes);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(ptypes.size(), 1u);
    EXPECT_EQ(ptypes[0].id, TypeId::UUID);
    auto* sel = static_cast<BoundSelect*>(res.value().get());
    ASSERT_EQ(sel->select_list.size(), 5u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::UUID);
    EXPECT_EQ(sel->select_list[1].expr->return_type.id, TypeId::INT4);
    EXPECT_EQ(sel->select_list[2].expr->return_type.id, TypeId::UUID);
    EXPECT_EQ(sel->select_list[3].expr->return_type,
              LogicalType::Array(LogicalType{TypeId::UUID}));
    EXPECT_EQ(sel->select_list[4].expr->return_type.id, TypeId::FLOAT8);
    ASSERT_EQ(sel->from_ref->kind, BoundTableRefKind::TABLE_FUNC);
    auto* tf = static_cast<BoundTableFuncRef*>(sel->from_ref.get());
    EXPECT_EQ(tf->referenced_table_ids, std::vector<uint32_t>{tbl->table_id});
  }

  {
    auto res = bind_select(
        "SELECT * FROM graph_dijkstra('idx_g_text', 'a', 'b', 10.5, 'both', "
        "'x')");
    ASSERT_TRUE(res.ok()) << res.status().message();
    auto* sel = static_cast<BoundSelect*>(res.value().get());
    ASSERT_EQ(sel->select_list.size(), 5u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::INT4);
    EXPECT_EQ(sel->select_list[1].expr->return_type.id, TypeId::TEXT);
    EXPECT_EQ(sel->select_list[2].expr->return_type.id, TypeId::TEXT);
    EXPECT_EQ(sel->select_list[3].expr->return_type.id, TypeId::FLOAT8);
    EXPECT_EQ(sel->select_list[4].expr->return_type.id, TypeId::FLOAT8);
  }

  // 2. Scalar `graph_degree` `$1` propagation + `referenced_table_ids`.
  {
    std::vector<LogicalType> ptypes;
    auto res = bind_select("SELECT graph_degree('idx_g_int', $1)", &ptypes);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(ptypes.size(), 1u);
    EXPECT_EQ(ptypes[0].id, TypeId::INT8);
    auto* sel = static_cast<BoundSelect*>(res.value().get());
    ASSERT_EQ(sel->select_list.size(), 1u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::INT8);
    auto* sf =
        static_cast<BoundScalarFuncExpr*>(sel->select_list[0].expr.get());
    EXPECT_EQ(sf->referenced_table_ids, std::vector<uint32_t>{tbl->table_id});
  }

  // 3. Error SQLSTATEs: non-constant idx -> 0A000, missing -> 42704,
  //    non-graph -> 22023, label on unlabeled -> 22023, wrong key -> 42883.
  auto expect_err = [&](const char* sql, SqlState expected) {
    auto res = bind_select(sql);
    EXPECT_FALSE(res.ok()) << sql;
    if (!res.ok()) {
      EXPECT_EQ(res.status().sql_state(), expected)
          << sql << " got: " << res.status().message();
    }
  };

  expect_err("SELECT graph_degree(src_t, 1) FROM edges",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("SELECT * FROM graph_neighbors(NULL, 1)",
             SqlState::INVALID_PARAMETER_VALUE);
  expect_err("SELECT graph_degree(NULL, 1)", SqlState::INVALID_PARAMETER_VALUE);
  expect_err("SELECT * FROM graph_neighbors('no_such_idx', 1)",
             SqlState::UNDEFINED_OBJECT);
  expect_err("SELECT * FROM graph_neighbors('idx_bt', 1)",
             SqlState::INVALID_PARAMETER_VALUE);
  expect_err(
      "SELECT * FROM graph_neighbors('idx_g_uuid', "
      "'550e8400-e29b-41d4-a716-446655440000', 'out', 'lbl')",
      SqlState::INVALID_PARAMETER_VALUE);
  expect_err("SELECT * FROM graph_neighbors('idx_g_int', 'not_an_int')",
             SqlState::UNDEFINED_FUNCTION);

  // 4. Analytics TVFs (`graph_pagerank`, `graph_wcc`, `graph_common_neighbors`)
  //    and scalar `graph_jaccard`: polymorphic output types, `$n` param
  //    inference, numeric/boolean coercion, and `referenced_table_ids`.
  {
    std::vector<LogicalType> ptypes;
    auto pr_res = bind_select(
        "SELECT * FROM graph_pagerank('idx_g_uuid', $1, $2, $3, $4)", &ptypes);
    ASSERT_TRUE(pr_res.ok()) << pr_res.status().message();
    ASSERT_EQ(ptypes.size(), 4u);
    EXPECT_EQ(ptypes[0].id, TypeId::FLOAT8);
    EXPECT_EQ(ptypes[1].id, TypeId::INT4);
    EXPECT_EQ(ptypes[2].id, TypeId::FLOAT8);
    EXPECT_EQ(ptypes[3].id, TypeId::BOOLEAN);
    auto* sel = static_cast<BoundSelect*>(pr_res.value().get());
    ASSERT_EQ(sel->select_list.size(), 2u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::UUID);
    EXPECT_EQ(sel->select_list[1].expr->return_type.id, TypeId::FLOAT8);
    auto* tf = static_cast<BoundTableFuncRef*>(sel->from_ref.get());
    EXPECT_EQ(tf->referenced_table_ids, std::vector<uint32_t>{tbl->table_id});

    // `NUMERIC` damping + `INT4` tolerance literal coercion.
    auto pr_num = bind_select(
        "SELECT * FROM graph_pagerank('idx_g_int', 0.85, 25, 0, true)");
    ASSERT_TRUE(pr_num.ok()) << pr_num.status().message();
  }

  {
    auto wcc_res = bind_select("SELECT * FROM graph_wcc('idx_g_text')");
    ASSERT_TRUE(wcc_res.ok()) << wcc_res.status().message();
    auto* sel = static_cast<BoundSelect*>(wcc_res.value().get());
    ASSERT_EQ(sel->select_list.size(), 2u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::TEXT);
    EXPECT_EQ(sel->select_list[1].expr->return_type.id, TypeId::TEXT);
  }

  {
    std::vector<LogicalType> ptypes;
    auto cn_res = bind_select(
        "SELECT * FROM graph_common_neighbors('idx_g_uuid', $1, $2, 'both')",
        &ptypes);
    ASSERT_TRUE(cn_res.ok()) << cn_res.status().message();
    ASSERT_EQ(ptypes.size(), 2u);
    EXPECT_EQ(ptypes[0].id, TypeId::UUID);
    EXPECT_EQ(ptypes[1].id, TypeId::UUID);
    auto* sel = static_cast<BoundSelect*>(cn_res.value().get());
    ASSERT_EQ(sel->select_list.size(), 1u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::UUID);
  }

  {
    std::vector<LogicalType> ptypes;
    auto jac_res =
        bind_select("SELECT graph_jaccard('idx_g_int', $1, $2)", &ptypes);
    ASSERT_TRUE(jac_res.ok()) << jac_res.status().message();
    ASSERT_EQ(ptypes.size(), 2u);
    EXPECT_EQ(ptypes[0].id, TypeId::INT8);
    EXPECT_EQ(ptypes[1].id, TypeId::INT8);
    auto* sel = static_cast<BoundSelect*>(jac_res.value().get());
    ASSERT_EQ(sel->select_list.size(), 1u);
    EXPECT_EQ(sel->select_list[0].expr->return_type.id, TypeId::FLOAT8);
    auto* sf =
        static_cast<BoundScalarFuncExpr*>(sel->select_list[0].expr.get());
    EXPECT_EQ(sf->referenced_table_ids, std::vector<uint32_t>{tbl->table_id});
  }

  expect_err("SELECT * FROM graph_pagerank('idx_g_int', 'bad_float')",
             SqlState::UNDEFINED_FUNCTION);
  expect_err("SELECT * FROM graph_pagerank('idx_g_int', 0.85, 20, 1e-6, 'yes')",
             SqlState::UNDEFINED_FUNCTION);
  expect_err("SELECT * FROM graph_common_neighbors(NULL, 1, 2)",
             SqlState::INVALID_PARAMETER_VALUE);
  expect_err("SELECT graph_jaccard(NULL, 1, 2)",
             SqlState::INVALID_PARAMETER_VALUE);
}

TEST(DmlIndexParserBinderTest,
     BindCreateSpatialGistAndRtreeIndexesAndValidationErrors) {
  TempCatalogEnv env("rocksql_spatial_idx_bind_test");

  CreateTableRequest treq;
  treq.table_name = "places";
  treq.columns = {
      {0, "id", {TypeId::INT4}, false},
      {1, "geom", LogicalType::Geometry(), true},
      {2, "pt", LogicalType::Geometry(GeometrySubtype::POINT, 4326), true},
      {3, "name", {TypeId::TEXT}, true},
      {4, "vec", LogicalType::Vector(4), true},
  };
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(
      test_helpers::TestCreateTable(env.catalog.get(), env.engine.get(), treq)
          .ok());

  auto bind_sql =
      [&](const char* sql) -> Result<std::unique_ptr<BoundStatement>> {
    auto p = Parser::Parse(sql);
    if (!p.ok()) {
      return p.status();
    }
    return Binder::Bind(*p.value()[0], env.catalog->View());
  };

  // 1. Valid USING gist (default opclass & default node_capacity = 16).
  {
    auto res = bind_sql("CREATE INDEX idx_s1 ON places USING gist (geom)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    auto* ci = static_cast<BoundCreateIndex*>(res.value().get());
    EXPECT_EQ(ci->request.access_method, IndexAccessMethod::GIST);
    ASSERT_EQ(ci->request.key_columns.size(), 1u);
    EXPECT_EQ(ci->request.key_columns[0].col_idx, 1u);
    const auto* spec = ci->request.SpecAs<SpatialIndexSpec>();
    ASSERT_NE(spec, nullptr);
    EXPECT_EQ(spec->opclass, SpatialOpClassKind::GIST_GEOMETRY_OPS_2D);
    EXPECT_EQ(spec->node_capacity, 16u);
  }

  // 2. Valid USING gist with explicit opclass & node_capacity = 32.
  {
    auto res = bind_sql(
        "CREATE INDEX idx_s2 ON places USING gist (pt gist_geometry_ops_2d) "
        "WITH (node_capacity = 32)");
    ASSERT_TRUE(res.ok()) << res.status().message();
    auto* ci = static_cast<BoundCreateIndex*>(res.value().get());
    EXPECT_EQ(ci->request.access_method, IndexAccessMethod::GIST);
    ASSERT_EQ(ci->request.key_columns.size(), 1u);
    EXPECT_EQ(ci->request.key_columns[0].col_idx, 2u);
    const auto* spec = ci->request.SpecAs<SpatialIndexSpec>();
    ASSERT_NE(spec, nullptr);
    EXPECT_EQ(spec->opclass, SpatialOpClassKind::GIST_GEOMETRY_OPS_2D);
    EXPECT_EQ(spec->node_capacity, 32u);
  }

  // 3. Valid pg_catalog-qualified opclass & node_capacity boundary values 4 / 64.
  {
    auto r4 = bind_sql(
        "CREATE INDEX idx_s4 ON places USING gist (geom "
        "pg_catalog.gist_geometry_ops_2d) "
        "WITH (node_capacity = 4)");
    ASSERT_TRUE(r4.ok()) << r4.status().message();
    EXPECT_EQ(static_cast<BoundCreateIndex*>(r4.value().get())
                  ->request.SpecAs<SpatialIndexSpec>()
                  ->node_capacity,
              4u);

    auto r64 = bind_sql(
        "CREATE INDEX idx_s64 ON places USING GiST (geom) "
        "WITH (node_capacity = 64)");
    ASSERT_TRUE(r64.ok()) << r64.status().message();
    EXPECT_EQ(static_cast<BoundCreateIndex*>(r64.value().get())
                  ->request.SpecAs<SpatialIndexSpec>()
                  ->node_capacity,
              64u);
  }

  // 4. Rejections: non-GEOMETRY (42804), UNIQUE/DESC/expr/WHERE/arity (0A000),
  //    bad opclass (42704), bad node_capacity / unknown option (22023).
  auto expect_err = [&](const char* sql, SqlState expected) {
    auto res = bind_sql(sql);
    EXPECT_FALSE(res.ok()) << sql;
    if (!res.ok()) {
      EXPECT_EQ(res.status().sql_state(), expected)
          << sql << " got: " << res.status().message();
    }
  };

  expect_err("CREATE INDEX idx_bad_txt ON places USING gist (name)",
             SqlState::DATATYPE_MISMATCH);
  expect_err("CREATE INDEX idx_bad_int ON places USING gist (id)",
             SqlState::DATATYPE_MISMATCH);
  expect_err("CREATE INDEX idx_bad_rtree ON places USING rtree (geom)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad_rtree_upper ON places USING RTREE (geom)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad_vec ON places USING gist (vec)",
             SqlState::DATATYPE_MISMATCH);
  expect_err("CREATE UNIQUE INDEX idx_bad_uniq ON places USING gist (geom)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad_desc ON places USING gist (geom DESC)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err(
      "CREATE INDEX idx_bad_expr ON places USING gist ((ST_Centroid(geom)))",
      SqlState::FEATURE_NOT_SUPPORTED);
  expect_err(
      "CREATE INDEX idx_bad_where ON places USING gist (geom) WHERE id > 0",
      SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad_2col ON places USING gist (geom, pt)",
             SqlState::FEATURE_NOT_SUPPORTED);
  expect_err("CREATE INDEX idx_bad_opc ON places USING gist (geom bad_opclass)",
             SqlState::UNDEFINED_OBJECT);
  expect_err(
      "CREATE INDEX idx_bad_cap_lo ON places USING gist (geom) "
      "WITH (node_capacity = 3)",
      SqlState::INVALID_PARAMETER_VALUE);
  expect_err(
      "CREATE INDEX idx_bad_cap_hi ON places USING gist (geom) "
      "WITH (node_capacity = 65)",
      SqlState::INVALID_PARAMETER_VALUE);
  expect_err(
      "CREATE INDEX idx_bad_cap_str ON places USING gist (geom) "
      "WITH (node_capacity = 'abc')",
      SqlState::INVALID_PARAMETER_VALUE);
  expect_err(
      "CREATE INDEX idx_bad_opt ON places USING gist (geom) "
      "WITH (unknown_opt = 1)",
      SqlState::INVALID_PARAMETER_VALUE);
}
