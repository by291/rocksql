// =============================================================================
// tests/integration/dml_index_test.cpp — IndexScan & DML Integration Tests
// =============================================================================
//
// Exercises end-to-end execution of:
//   - PhysicalIndexScan (PK point/range, unique point/range, ASC & DESC bounds,
//     inclusive/exclusive endpoints, NULL exclusion on range scans, composite
//     unique partial-prefix scans with trailing NULLs, covering index scans,
//     and zero-column pruned index scans)
//   - Index-aware PhysicalInsert (PK + secondary/unique maintenance & 23505)
//   - Halloween-safe two-phase PhysicalUpdate (PK shifts, unique index shifts,
//     stale index cleanup, embedded-PK refresh in unique index values, hidden
//     _rowid tables, 23502/23505 enforcement)
//   - PhysicalDelete (base row + all secondary/unique index key removal)
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

struct ScopedDir {
  std::filesystem::path path;

  explicit ScopedDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

// Runs SQL directly through Parser -> Binder -> Planner -> Pipeline under TxnManager
TEST(DmlIndexTest, IndexMaintenanceDescScanCoveringScanAndHalloweenUpdate) {
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_m2_dml_idx_test";
  std::filesystem::remove_all(tmp);
  auto eng = RocksEngine::Open(tmp.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  // Create table with PK + DESC secondary index + UNIQUE nullable index
  CreateTableRequest treq;
  treq.table_name = "items";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "score", {TypeId::INT4}, true},
                  {2, "code", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, treq).ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_score_desc",
                                     .table_name = "items",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{1, true}}})
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_code_uniq",
                                     .table_name = "items",
                                     .is_unique = true,
                                     .if_not_exists = false,
                                     .key_columns = {{2, false}}})
                  .ok());

  auto run_dml = [&](const char* sql) -> Status {
    auto stmts = Parser::Parse(sql);
    if (!stmts.ok())
      return stmts.status();
    auto bound = Binder::Bind(*stmts.value()[0], cat->View());
    if (!bound.ok())
      return bound.status();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound.value()).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{});
    if (!phys.ok())
      return phys.status();
    auto txn = mgr.Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys.value(), txn.get(), cat.get());
    if (!exec.ok()) {
      mgr.Abort(txn.get());
      return exec.status();
    }
    auto st = exec.value()->Execute();
    if (!st.ok()) {
      txn->RollbackStatement();
      mgr.Abort(txn.get());
      return st;
    }
    Status cst = txn->CommitStatement();
    if (!cst.ok()) {
      txn->RollbackStatement();
      mgr.Abort(txn.get());
      return cst;
    }
    return mgr.Commit(txn.get());
  };

  auto run_select = [&](const char* sql) -> std::vector<std::vector<Value>> {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], cat->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{}).value();
    auto txn = mgr.Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys, txn.get(), cat.get()).value();
    EXPECT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    mgr.Abort(txn.get());
    return rows;
  };

  // multiple NULLs in UNIQUE index succeed; duplicate non-NULL fails with 23505
  ASSERT_TRUE(run_dml("INSERT INTO items VALUES (1, 10, NULL), (2, 30, NULL), "
                      "(3, 20, 'c1')")
                  .ok());
  auto dup_code = run_dml("INSERT INTO items VALUES (4, 40, 'c1')");
  EXPECT_EQ(dup_code.sql_state(), SqlState::UNIQUE_VIOLATION);

  // DESC index range scan returns rows in descending order
  auto r_desc = run_select(
      "SELECT id, score FROM items WHERE score >= 15 AND score <= 30");
  ASSERT_EQ(r_desc.size(), 2u);
  EXPECT_EQ(r_desc[0][1].GetInt4(), 30);
  EXPECT_EQ(r_desc[1][1].GetInt4(), 20);

  // Halloween-safe PK shift `UPDATE items SET id = id + 1`
  ASSERT_TRUE(run_dml("UPDATE items SET id = id + 1").ok());
  auto after_shift = run_select("SELECT id FROM items");
  ASSERT_EQ(after_shift.size(), 3u);
  EXPECT_EQ(after_shift[0][0].GetInt4(), 2);
  EXPECT_EQ(after_shift[1][0].GetInt4(), 3);
  EXPECT_EQ(after_shift[2][0].GetInt4(), 4);

  // Updating indexed column removes stale index key
  ASSERT_TRUE(run_dml("UPDATE items SET code = 'c2' WHERE id = 4").ok());
  EXPECT_TRUE(run_select("SELECT id FROM items WHERE code = 'c1'").empty());
  auto found_c2 = run_select("SELECT id FROM items WHERE code = 'c2'");
  ASSERT_EQ(found_c2.size(), 1u);
  EXPECT_EQ(found_c2[0][0].GetInt4(), 4);

  // DELETE removes row and index entries
  ASSERT_TRUE(run_dml("DELETE FROM items WHERE code = 'c2'").ok());
  EXPECT_TRUE(run_select("SELECT id FROM items WHERE code = 'c2'").empty());
  EXPECT_EQ(run_select("SELECT id FROM items").size(), 2u);

  std::filesystem::remove_all(tmp);
}

TEST(DmlIndexTest, RangeBoundEdgeCasesNullExclusionCompositeUniqueAndCovering) {
  ScopedDir tmp("rocksql_m2_dml_range_edge_test");
  auto eng = RocksEngine::Open(tmp.path.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  // Composite PK (tenant, seq) + composite non-unique (grp ASC, score DESC) +
  // composite unique (u1, u2) + payload column `note`.
  CreateTableRequest treq;
  treq.table_name = "events";
  treq.columns = {
      {0, "tenant", {TypeId::INT4}, false}, {1, "seq", {TypeId::INT4}, false},
      {2, "grp", {TypeId::INT4}, true},     {3, "score", {TypeId::INT4}, true},
      {4, "u1", {TypeId::INT4}, true},      {5, "u2", {TypeId::TEXT}, true},
      {6, "note", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"tenant", "seq"};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, treq).ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_grp_score_desc",
                                     .table_name = "events",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{2, false}, {3, true}}})
                  .ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_u1_u2",
                                     .table_name = "events",
                                     .is_unique = true,
                                     .if_not_exists = false,
                                     .key_columns = {{4, false}, {5, false}}})
                  .ok());

  auto run_dml = [&](const char* sql) -> Status {
    auto stmts = Parser::Parse(sql);
    if (!stmts.ok())
      return stmts.status();
    auto bound = Binder::Bind(*stmts.value()[0], cat->View());
    if (!bound.ok())
      return bound.status();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound.value()).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{});
    if (!phys.ok())
      return phys.status();
    auto txn = mgr.Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys.value(), txn.get(), cat.get());
    if (!exec.ok()) {
      mgr.Abort(txn.get());
      return exec.status();
    }
    auto st = exec.value()->Execute();
    if (!st.ok()) {
      txn->RollbackStatement();
      mgr.Abort(txn.get());
      return st;
    }
    Status cst = txn->CommitStatement();
    if (!cst.ok()) {
      txn->RollbackStatement();
      mgr.Abort(txn.get());
      return cst;
    }
    return mgr.Commit(txn.get());
  };

  auto run_select = [&](const char* sql) -> std::vector<std::vector<Value>> {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], cat->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{}).value();
    auto txn = mgr.Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys, txn.get(), cat.get()).value();
    EXPECT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    mgr.Abort(txn.get());
    return rows;
  };

  // Intra-statement duplicate unique key in single INSERT must fail 23505 atomically.
  auto intra_dup_uniq = run_dml(
      "INSERT INTO events VALUES "
      "(1, 1, 10, 100, 7, 'k', 'ok'), "
      "(1, 2, 10, 200, 7, 'k', 'dup')");
  EXPECT_EQ(intra_dup_uniq.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_TRUE(run_select("SELECT tenant FROM events").empty());

  // Composite unique with partial NULLs allows duplicates; non-NULL pair collides.
  ASSERT_TRUE(run_dml("INSERT INTO events VALUES "
                      "(1, 1, 10, NULL, 7, NULL, 'n1'), "
                      "(1, 2, 10, 10, 7, 'b', 'n2'), "
                      "(1, 3, 10, 20, 8, NULL, 'n3'), "
                      "(1, 4, 10, 30, 8, 'a', 'n4'), "
                      "(1, 5, 20, 50, NULL, 'z', 'n5'), "
                      "(2, 1, NULL, 99, 9, 'q', 'n6')")
                  .ok());

  // 1. DESC one-sided upper bound (`score <= 25`): must exclude NULL in DESC (0xFE)!
  auto r_desc_upper = run_select(
      "SELECT seq, score FROM events WHERE grp = 10 AND score <= 25");
  ASSERT_EQ(r_desc_upper.size(), 2u);
  EXPECT_EQ(r_desc_upper[0][0].GetInt4(), 3);
  EXPECT_EQ(r_desc_upper[0][1].GetInt4(), 20);
  EXPECT_EQ(r_desc_upper[1][0].GetInt4(), 2);
  EXPECT_EQ(r_desc_upper[1][1].GetInt4(), 10);

  // 2. DESC one-sided lower bound (`score > 10`): must exclude NULL and 10.
  auto r_desc_lower =
      run_select("SELECT seq, score FROM events WHERE grp = 10 AND score > 10");
  ASSERT_EQ(r_desc_lower.size(), 2u);
  EXPECT_EQ(r_desc_lower[0][0].GetInt4(), 4);
  EXPECT_EQ(r_desc_lower[0][1].GetInt4(), 30);
  EXPECT_EQ(r_desc_lower[1][0].GetInt4(), 3);
  EXPECT_EQ(r_desc_lower[1][1].GetInt4(), 20);

  // 3. Exclusive & inverted bounds on DESC and PK yield exact subsets or 0 rows.
  auto r_desc_strict = run_select(
      "SELECT seq FROM events WHERE grp = 10 AND score > 10 AND score < 30");
  ASSERT_EQ(r_desc_strict.size(), 1u);
  EXPECT_EQ(r_desc_strict[0][0].GetInt4(), 3);

  EXPECT_TRUE(
      run_select(
          "SELECT seq FROM events WHERE grp = 10 AND score > 20 AND score < 20")
          .empty());
  EXPECT_TRUE(run_select("SELECT seq FROM events WHERE grp = 10 AND score >= "
                         "30 AND score <= 10")
                  .empty());

  // 4. ASC one-sided lower bound on leading column (`grp >= 15`) must exclude NULL `grp`.
  auto r_asc_lower =
      run_select("SELECT tenant, seq FROM events WHERE grp >= 15");
  ASSERT_EQ(r_asc_lower.size(), 1u);
  EXPECT_EQ(r_asc_lower[0][0].GetInt4(), 1);
  EXPECT_EQ(r_asc_lower[0][1].GetInt4(), 5);

  // 5. Composite PK point lookup and range scan.
  auto r_pk_pt =
      run_select("SELECT note FROM events WHERE tenant = 1 AND seq = 3");
  ASSERT_EQ(r_pk_pt.size(), 1u);
  EXPECT_EQ(r_pk_pt[0][0].GetText(), "n3");

  auto r_pk_rng = run_select(
      "SELECT seq FROM events WHERE tenant = 1 AND seq > 1 AND seq < 4");
  ASSERT_EQ(r_pk_rng.size(), 2u);
  EXPECT_EQ(r_pk_rng[0][0].GetInt4(), 2);
  EXPECT_EQ(r_pk_rng[1][0].GetInt4(), 3);

  // 6. Composite UNIQUE index partial prefix (`u1 = 7`) MUST return BOTH
  //    `(1, 1, u1=7, u2=NULL)` from 0x00 partition and `(1, 2, u1=7, u2='b')` from 0x01!
  auto r_uniq_partial = run_select("SELECT seq, u2 FROM events WHERE u1 = 7");
  ASSERT_EQ(r_uniq_partial.size(), 2u);
  EXPECT_EQ(r_uniq_partial[0][0].GetInt4(), 1);
  EXPECT_TRUE(r_uniq_partial[0][1].IsNull());
  EXPECT_EQ(r_uniq_partial[1][0].GetInt4(), 2);
  EXPECT_EQ(r_uniq_partial[1][1].GetText(), "b");

  // 7. Zero-column pruned covering index scan (`SELECT 42 WHERE ...`).
  auto r_zero_col = run_select("SELECT 42 FROM events WHERE grp = 10");
  ASSERT_EQ(r_zero_col.size(), 4u);
  for (const auto& row : r_zero_col) {
    EXPECT_EQ(row[0].GetInt4(), 42);
  }
}

TEST(DmlIndexTest, UpdateUniqueShiftEmbeddedPkRefreshNotNullAndHiddenRowId) {
  ScopedDir tmp("rocksql_m2_dml_update_edge_test");
  auto eng = RocksEngine::Open(tmp.path.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  // Explicit-PK table with unique INT4 column for swap/shift + non-null col.
  CreateTableRequest treq;
  treq.table_name = "users";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "rank", {TypeId::INT4}, true},
                  {2, "name", {TypeId::TEXT}, false}};
  treq.pk_column_names = {"id"};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, treq).ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_rank_uniq",
                                     .table_name = "users",
                                     .is_unique = true,
                                     .if_not_exists = false,
                                     .key_columns = {{1, false}}})
                  .ok());

  // Hidden-_rowid table with secondary index.
  CreateTableRequest lreq;
  lreq.table_name = "logs";
  lreq.columns = {{0, "tag", {TypeId::TEXT}, true},
                  {1, "msg", {TypeId::TEXT}, true}};
  ASSERT_TRUE(test_helpers::TestCreateTable(cat.get(), &mgr, lreq).ok());
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_tag",
                                     .table_name = "logs",
                                     .is_unique = false,
                                     .if_not_exists = false,
                                     .key_columns = {{0, false}}})
                  .ok());

  auto run_dml = [&](const char* sql) -> Status {
    auto stmts = Parser::Parse(sql);
    if (!stmts.ok())
      return stmts.status();
    auto bound = Binder::Bind(*stmts.value()[0], cat->View());
    if (!bound.ok())
      return bound.status();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound.value()).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{});
    if (!phys.ok())
      return phys.status();
    auto txn = mgr.Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys.value(), txn.get(), cat.get());
    if (!exec.ok()) {
      mgr.Abort(txn.get());
      return exec.status();
    }
    auto st = exec.value()->Execute();
    if (!st.ok()) {
      txn->RollbackStatement();
      mgr.Abort(txn.get());
      return st;
    }
    Status cst = txn->CommitStatement();
    if (!cst.ok()) {
      txn->RollbackStatement();
      mgr.Abort(txn.get());
      return cst;
    }
    return mgr.Commit(txn.get());
  };

  auto run_select = [&](const char* sql) -> std::vector<std::vector<Value>> {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], cat->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{}).value();
    auto txn = mgr.Begin();
    auto exec =
        PipelineBuilder::BuildExecutor(*phys, txn.get(), cat.get()).value();
    EXPECT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    mgr.Abort(txn.get());
    return rows;
  };

  ASSERT_TRUE(
      run_dml("INSERT INTO users VALUES (1, 10, 'alice'), (2, 11, 'bob')")
          .ok());

  // 1. NOT NULL violation in UPDATE -> 23502, table unchanged.
  EXPECT_EQ(run_dml("UPDATE users SET name = NULL WHERE id = 1").sql_state(),
            SqlState::NOT_NULL_VIOLATION);

  // 2. PK collision with un-updated row -> 23505.
  EXPECT_EQ(run_dml("UPDATE users SET id = 2 WHERE id = 1").sql_state(),
            SqlState::UNIQUE_VIOLATION);

  // 3. Intra-statement PK collision across multiple rows -> 23505.
  EXPECT_EQ(run_dml("UPDATE users SET id = 99").sql_state(),
            SqlState::UNIQUE_VIOLATION);

  // 4. Intra-statement unique index collision across multiple rows -> 23505.
  EXPECT_EQ(run_dml("UPDATE users SET rank = 10").sql_state(),
            SqlState::UNIQUE_VIOLATION);

  // 5. Halloween-safe unique index shift (`rank = rank + 1`) succeeds!
  ASSERT_TRUE(run_dml("UPDATE users SET rank = rank + 1").ok());
  EXPECT_TRUE(run_select("SELECT id FROM users WHERE rank = 10").empty());
  auto r11 = run_select("SELECT id, name FROM users WHERE rank = 11");
  ASSERT_EQ(r11.size(), 1u);
  EXPECT_EQ(r11[0][0].GetInt4(), 1);
  EXPECT_EQ(r11[0][1].GetText(), "alice");
  auto r12 = run_select("SELECT id, name FROM users WHERE rank = 12");
  ASSERT_EQ(r12.size(), 1u);
  EXPECT_EQ(r12[0][0].GetInt4(), 2);
  EXPECT_EQ(r12[0][1].GetText(), "bob");

  // 6. Changing PK while unique column stays unchanged MUST refresh embedded PK
  //    in `idx_rank_uniq`'s value so non-covering lookup via `rank = 11` finds id=101!
  ASSERT_TRUE(run_dml("UPDATE users SET id = id + 100").ok());
  auto after_pk_shift =
      run_select("SELECT id, name FROM users WHERE rank = 11");
  ASSERT_EQ(after_pk_shift.size(), 1u);
  EXPECT_EQ(after_pk_shift[0][0].GetInt4(), 101);
  EXPECT_EQ(after_pk_shift[0][1].GetText(), "alice");

  // 7. Hidden-_rowid table UPDATE and DELETE maintain secondary index cleanly.
  ASSERT_TRUE(
      run_dml("INSERT INTO logs VALUES ('err', 'disk full'), ('info', 'boot')")
          .ok());
  ASSERT_TRUE(run_dml("UPDATE logs SET tag = 'warn' WHERE tag = 'err'").ok());
  EXPECT_TRUE(run_select("SELECT msg FROM logs WHERE tag = 'err'").empty());
  auto warn_rows = run_select("SELECT msg FROM logs WHERE tag = 'warn'");
  ASSERT_EQ(warn_rows.size(), 1u);
  EXPECT_EQ(warn_rows[0][0].GetText(), "disk full");

  ASSERT_TRUE(run_dml("DELETE FROM logs WHERE tag = 'warn'").ok());
  EXPECT_TRUE(run_select("SELECT msg FROM logs WHERE tag = 'warn'").empty());
  auto left_logs = run_select("SELECT tag, msg FROM logs");
  ASSERT_EQ(left_logs.size(), 1u);
  EXPECT_EQ(left_logs[0][0].GetText(), "info");
}

TEST(DmlIndexTest, MultiBatchIndexScanAndSessionEndToEnd) {
  ScopedDir tmp("rocksql_m2_dml_multibatch_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE nums (k INT PRIMARY KEY, grp INT NOT "
                            "NULL, val TEXT)")
                  .ok());

  // Insert 2,500 rows (> 2 * kStandardVectorSize = 2048).
  for (int base = 0; base < 2500; base += 100) {
    std::string sql = "INSERT INTO nums VALUES ";
    for (int i = 0; i < 100; ++i) {
      int k = base + i;
      if (i > 0)
        sql += ",";
      sql += "(" + std::to_string(k) + "," + std::to_string(k % 10) + ",'v" +
             std::to_string(k) + "')";
    }
    ASSERT_TRUE(sess->Execute(sql).ok());
  }

  // Multi-batch PK IndexScan spanning > 1024 rows.
  auto rng =
      sess->Execute("SELECT k, val FROM nums WHERE k >= 500 AND k < 2000");
  ASSERT_TRUE(rng.ok()) << rng.status().message();
  ASSERT_EQ(rng.value()[0].rows.size(), 1500u);
  EXPECT_EQ(rng.value()[0].rows.front()[0].GetInt4(), 500);
  EXPECT_EQ(rng.value()[0].rows.front()[1].GetText(), "v500");
  EXPECT_EQ(rng.value()[0].rows.back()[0].GetInt4(), 1999);
  EXPECT_EQ(rng.value()[0].rows.back()[1].GetText(), "v1999");

  // Multi-batch UPDATE & DELETE through Session.
  auto upd = sess->Execute(
      "UPDATE nums SET grp = grp + 100 WHERE k >= 100 AND k < 1300");
  ASSERT_TRUE(upd.ok()) << upd.status().message();
  EXPECT_EQ(upd.value()[0].command_tag, "UPDATE 1200");
  EXPECT_EQ(upd.value()[0].rows_affected, 1200u);

  auto del = sess->Execute("DELETE FROM nums WHERE k >= 1000 AND k < 2200");
  ASSERT_TRUE(del.ok()) << del.status().message();
  EXPECT_EQ(del.value()[0].command_tag, "DELETE 1200");
  EXPECT_EQ(del.value()[0].rows_affected, 1200u);

  auto remaining = sess->Execute("SELECT k FROM nums");
  ASSERT_TRUE(remaining.ok());
  EXPECT_EQ(remaining.value()[0].rows.size(), 1300u);

  // Zero-column PK point lookup (`SELECT 99 FROM nums WHERE k = 500`).
  auto zero_pt = sess->Execute("SELECT 99 FROM nums WHERE k = 500");
  ASSERT_TRUE(zero_pt.ok());
  ASSERT_EQ(zero_pt.value()[0].rows.size(), 1u);
  EXPECT_EQ(zero_pt.value()[0].rows[0][0].GetInt4(), 99);
}

TEST(DmlIndexTest, CoveringScanSkipsBaseLookupAndConcurrentWriteConflicts) {
  ScopedDir tmp("rocksql_m2_dml_cov_conflict_test");
  auto eng = RocksEngine::Open(tmp.path.string()).value();
  TxnManager mgr(eng.get(), false);
  auto cat = Catalog::Load(eng.get(), false).value();

  CreateTableRequest treq;
  treq.table_name = "cov_items";
  treq.columns = {{0, "id", {TypeId::INT4}, false},
                  {1, "tag", {TypeId::TEXT}, true},
                  {2, "payload", {TypeId::TEXT}, true}};
  treq.pk_column_names = {"id"};
  auto tbl = test_helpers::TestCreateTable(cat.get(), &mgr, treq).value();
  ASSERT_TRUE(test_helpers::TestCreateIndex(
                  cat.get(), &mgr,
                  CreateIndexRequest{.schema_name = "public",
                                     .index_name = "idx_tag_desc_uniq",
                                     .table_name = "cov_items",
                                     .is_unique = true,
                                     .if_not_exists = false,
                                     .key_columns = {{1, true}}})
                  .ok());

  auto exec_in_txn =
      [&](Transaction* txn,
          const char* sql) -> Result<std::vector<std::vector<Value>>> {
    auto stmts = Parser::Parse(sql);
    if (!stmts.ok())
      return stmts.status();
    auto bound = Binder::Bind(*stmts.value()[0], cat->View());
    if (!bound.ok())
      return bound.status();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound.value()).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{});
    if (!phys.ok())
      return phys.status();
    auto exec = PipelineBuilder::BuildExecutor(*phys.value(), txn, cat.get());
    if (!exec.ok())
      return exec.status();
    if (Status st = exec.value()->Execute(); !st.ok()) {
      return st;
    }
    if (phys.value()->kind == PhysicalPlanKind::INSERT ||
        phys.value()->kind == PhysicalPlanKind::UPDATE ||
        phys.value()->kind == PhysicalPlanKind::DELETE) {
      return std::vector<std::vector<Value>>{};
    }
    return exec.value()->TakeResultRows();
  };

  {
    auto t0 = mgr.Begin();
    ASSERT_TRUE(
        exec_in_txn(t0.get(),
                    "INSERT INTO cov_items VALUES "
                    "(1, 'alpha', 'p1'), (2, 'beta', 'p2'), (3, 'gamma', 'p3')")
            .ok());
    ASSERT_TRUE(t0->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t0.get()).ok());
  }

  // 1. Prove covering point lookup & covering DESC range scan do NOT read base
  //    PK rows: delete ONLY the PK keys in `t_cov`'s write set while leaving
  //    index keys intact. Covering queries succeed; non-covering fails!
  {
    auto t_cov = mgr.Begin();
    for (int32_t pk : {1, 2, 3}) {
      ASSERT_TRUE(
          t_cov
              ->BufferDelete(KeyCodec::EncodeTableLogicalKey(
                  tbl->table_id, std::vector<Value>{Value::MakeInt4(pk)}))
              .ok());
    }
    ASSERT_TRUE(t_cov->CommitStatement().ok());

    auto cov_pt = exec_in_txn(
        t_cov.get(), "SELECT id, tag FROM cov_items WHERE tag = 'beta'");
    ASSERT_TRUE(cov_pt.ok()) << cov_pt.status().message();
    ASSERT_EQ(cov_pt.value().size(), 1u);
    EXPECT_EQ(cov_pt.value()[0][0].GetInt4(), 2);
    EXPECT_EQ(cov_pt.value()[0][1].GetText(), "beta");

    auto cov_rng = exec_in_txn(
        t_cov.get(),
        "SELECT id, tag FROM cov_items WHERE tag > 'alpha' AND tag <= 'gamma'");
    ASSERT_TRUE(cov_rng.ok()) << cov_rng.status().message();
    ASSERT_EQ(cov_rng.value().size(), 2u);
    EXPECT_EQ(cov_rng.value()[0][0].GetInt4(), 3);
    EXPECT_EQ(cov_rng.value()[1][0].GetInt4(), 2);

    auto non_cov = exec_in_txn(
        t_cov.get(), "SELECT payload FROM cov_items WHERE tag = 'beta'");
    EXPECT_FALSE(non_cov.ok());
    mgr.Abort(t_cov.get());
  }

  // 2. Concurrent unique index INSERT conflict -> 23505 at Commit().
  {
    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();
    ASSERT_TRUE(
        exec_in_txn(t1.get(), "INSERT INTO cov_items VALUES (10, 'dup', 'a')")
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    ASSERT_TRUE(
        exec_in_txn(t2.get(), "INSERT INTO cov_items VALUES (11, 'dup', 'b')")
            .ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    Status st = mgr.Commit(t2.get());
    EXPECT_EQ(st.sql_state(), SqlState::UNIQUE_VIOLATION);
    mgr.Abort(t2.get());
  }

  // 3. Concurrent UPDATE to new PK vs concurrent INSERT into same PK -> 23505,
  //    and concurrent UPDATE to same row -> 40001.
  {
    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();
    ASSERT_TRUE(
        exec_in_txn(t1.get(), "INSERT INTO cov_items VALUES (20, 'k20', 'x')")
            .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    ASSERT_TRUE(
        exec_in_txn(t2.get(), "UPDATE cov_items SET id = 20 WHERE id = 1")
            .ok());
    ASSERT_TRUE(t2->CommitStatement().ok());
    Status st = mgr.Commit(t2.get());
    EXPECT_EQ(st.sql_state(), SqlState::UNIQUE_VIOLATION);
    mgr.Abort(t2.get());
  }

  {
    auto t1 = mgr.Begin();
    auto t2 = mgr.Begin();
    ASSERT_TRUE(exec_in_txn(t1.get(),
                            "UPDATE cov_items SET payload = 't1' WHERE id = 1")
                    .ok());
    ASSERT_TRUE(t1->CommitStatement().ok());
    ASSERT_TRUE(mgr.Commit(t1.get()).ok());

    auto upd2 = exec_in_txn(t2.get(),
                            "UPDATE cov_items SET payload = 't2' WHERE id = 1");
    EXPECT_FALSE(upd2.ok());
    EXPECT_EQ(upd2.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
    mgr.Abort(t2.get());
  }
}
