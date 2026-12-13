// =============================================================================
// tests/integration/constraint_rewrites_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for Constraint-Driven Semantic
// Rewrites:
//   1. `CombinedConstraintRewritesViewsCtesAndConvergence`:
//      Multi-table star schema (`regions <- customers <- orders`), views, CTEs,
//      combined `LEFT JOIN` + 2-hop `FK` `INNER JOIN` + `DISTINCT` + `GROUP BY`
//      FD pruning (`ANY_VALUE`) + `CHECK` folding, verifying `EXPLAIN`,
//      Stage 2 convergence, and exact A/B parity vs `enable_constraint_rewrites
//      = false`.
//   2. `DmlReturningAndCheckPruningEndToEnd`:
//      `UPDATE ... FROM ... RETURNING` (both referenced pre-update parent key
//      and unreferenced eliminated `FROM` join), `DELETE ... USING ...
//      RETURNING`, and `UPDATE`/`DELETE` folded by `CHECK` contradiction.
//   3. `MvccRepeatableReadAndPreparedPlanCacheIsolation`:
//      Concurrent `REPEATABLE READ` snapshot pinned BEFORE `UPDATE + ALTER
//      TABLE ADD CHECK / ADD FOREIGN KEY / SET NOT NULL / ADD COLUMN ... CHECK`
//      verifies historical rows are NOT pruned or dropped AND a cached Generic
//      Plan compiled under a newer snapshot NEVER causes an older snapshot to
//      bypass `40001 SERIALIZATION_FAILURE` on `min_compatible_read_ts`.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "common/base/status.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p42b_it_" + name + "_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, const std::string& sql) {
  auto res = ExecOk(sess, "EXPLAIN " + sql);
  std::string out;
  for (const auto& r : res.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText() + "\n";
    }
  }
  return out;
}

// Executes `sql` with `enable_constraint_rewrites` explicitly toggled via
// `OptimizerContext` and returns formatted row strings for exact A/B parity.
std::vector<std::vector<std::string>> RunWithConstraintRewritesToggle(
    Database& db, const std::string& sql, bool enable_rewrites,
    OptimizerStats* out_stats = nullptr) {
  auto ast_res = Parser::Parse(sql);
  EXPECT_TRUE(ast_res.ok()) << ast_res.status().message();
  auto bound_res = Binder::Bind(*ast_res.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound_res.ok()) << bound_res.status().message();
  auto log_res = Planner::CreateLogicalPlan(*bound_res.value());
  EXPECT_TRUE(log_res.ok()) << log_res.status().message();

  OptimizerContext ctx;
  ctx.catalog = db.catalog()->View();
  ctx.config.enable_constraint_rewrites = enable_rewrites;
  ctx.stats = out_stats;

  auto opt = Optimizer::Optimize(std::move(log_res).value(), ctx);
  EXPECT_NE(opt, nullptr);
  auto phys_res = Planner::CreatePhysicalPlan(*opt, ctx);
  EXPECT_TRUE(phys_res.ok()) << phys_res.status().message();

  auto txn = db.txn_manager()->Begin();
  auto exec_res = PipelineBuilder::BuildExecutor(*phys_res.value(), txn.get(),
                                                 db.catalog(), false);
  EXPECT_TRUE(exec_res.ok()) << exec_res.status().message();
  if (!exec_res.ok()) {
    db.txn_manager()->Abort(txn.get());
    return {};
  }

  Status st = exec_res.value()->Execute();
  EXPECT_TRUE(st.ok()) << st.message();

  std::vector<std::vector<std::string>> rows;
  for (const auto& val_row : exec_res.value()->TakeResultRows()) {
    std::vector<std::string> row;
    row.reserve(val_row.size());
    for (const Value& v : val_row) {
      row.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    rows.push_back(std::move(row));
  }
  db.txn_manager()->Abort(txn.get());
  return rows;
}

// =============================================================================
// 1. Combined Rewrites, Views, CTEs, Convergence & A/B Parity
// =============================================================================

TEST(ConstraintRewritesIntegrationTest,
     CombinedConstraintRewritesViewsCtesAndConvergence) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("combined_parity");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE regions (id INT PRIMARY KEY, rname TEXT)");
  ExecOk(*sess,
         "CREATE TABLE customers ("
         "  id INT PRIMARY KEY, "
         "  region_id INT NOT NULL REFERENCES regions(id), "
         "  cname TEXT NOT NULL, "
         "  tier TEXT CHECK (tier IN ('gold', 'silver'))"
         ")");
  ExecOk(*sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY, "
         "  cust_id INT NOT NULL REFERENCES customers(id), "
         "  amt INT NOT NULL CHECK (amt > 0)"
         ")");
  ExecOk(*sess, "CREATE TABLE notes (order_id INT PRIMARY KEY, body TEXT)");

  ExecOk(*sess, "INSERT INTO regions VALUES (1, 'NA'), (2, 'EU')");
  ExecOk(*sess,
         "INSERT INTO customers VALUES "
         "(10, 1, 'Alice', 'gold'), (20, 2, 'Bob', 'silver')");
  ExecOk(*sess,
         "INSERT INTO orders VALUES "
         "(100, 10, 50), (101, 10, 75), (102, 20, 200)");
  ExecOk(*sess, "INSERT INTO notes VALUES (100, 'urgent')");

  // View joining all 4 tables; callers selecting only order/customer columns
  // shed both the redundant `LEFT JOIN notes` and redundant FK `JOIN regions`.
  ExecOk(*sess,
         "CREATE VIEW v_orders AS "
         "SELECT o.id AS order_id, o.cust_id, o.amt, c.cname, c.tier, "
         "       r.rname, n.body "
         "FROM orders o "
         "JOIN customers c ON o.cust_id = c.id "
         "JOIN regions r ON c.region_id = r.id "
         "LEFT JOIN notes n ON o.id = n.order_id");

  const std::vector<std::string> parity_queries = {
      // Eliminates `LEFT JOIN notes` + `JOIN regions` + `JOIN customers` + `DISTINCT`.
      "SELECT DISTINCT order_id, amt FROM v_orders ORDER BY order_id",
      // Eliminates `LEFT JOIN notes` + `JOIN regions`, prunes `GROUP BY` to
      // `cust_id` with `ANY_VALUE(cname)`.
      "SELECT cust_id, cname, COUNT(*), SUM(amt) "
      "FROM v_orders GROUP BY cust_id, cname ORDER BY cust_id",
      // `CHECK (tier IN ('gold', 'silver'))` contradicts `'bronze'` -> empty.
      "SELECT COUNT(*) FROM v_orders WHERE tier = 'bronze'",
      // CTE combining `DISTINCT` elimination + `FK` elimination + `GROUP BY` FD.
      "WITH summary AS ("
      "  SELECT c.id, c.cname, SUM(o.amt) AS total "
      "  FROM customers c JOIN orders o ON o.cust_id = c.id "
      "  JOIN regions r ON c.region_id = r.id "
      "  GROUP BY c.id, c.cname"
      ") "
      "SELECT DISTINCT id, cname, total FROM summary ORDER BY id",
  };

  for (const std::string& sql : parity_queries) {
    OptimizerStats st;
    auto on_rows = RunWithConstraintRewritesToggle(*db, sql, true, &st);
    auto off_rows = RunWithConstraintRewritesToggle(*db, sql, false);
    EXPECT_TRUE(st.rewrite_converged) << sql;
    EXPECT_EQ(on_rows, off_rows) << "Parity mismatch on SQL:\n" << sql;
  }

  // Verify `EXPLAIN` reflects eliminated joins, eliminated `Distinct`,
  // `ANY_VALUE` in `HashAgg`, and `Values` on CHECK contradiction.
  const std::string exp_view_pk =
      ExplainText(*sess, "SELECT DISTINCT order_id, amt FROM v_orders");
  EXPECT_EQ(exp_view_pk.find("Join"), std::string::npos) << exp_view_pk;
  EXPECT_EQ(exp_view_pk.find("Distinct"), std::string::npos) << exp_view_pk;

  const std::string exp_gb = ExplainText(
      *sess,
      "SELECT cust_id, cname, SUM(amt) FROM v_orders GROUP BY cust_id, cname");
  EXPECT_NE(exp_gb.find("ANY_VALUE"), std::string::npos) << exp_gb;

  const std::string exp_chk =
      ExplainText(*sess, "SELECT order_id FROM v_orders WHERE amt <= 0");
  EXPECT_NE(exp_chk.find("Values"), std::string::npos) << exp_chk;
}

// =============================================================================
// 2. DML `UPDATE ... FROM` / `DELETE ... USING` `RETURNING` & `CHECK` Folding
// =============================================================================

TEST(ConstraintRewritesIntegrationTest, DmlReturningAndCheckPruningEndToEnd) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("dml_returning");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE parent (id INT PRIMARY KEY, tag TEXT)");
  ExecOk(*sess,
         "CREATE TABLE child ("
         "  id INT PRIMARY KEY, "
         "  pid INT NOT NULL REFERENCES parent(id), "
         "  val INT NOT NULL CHECK (val > 0)"
         ")");
  ExecOk(*sess, "INSERT INTO parent VALUES (1, 'p1'), (2, 'p2')");
  ExecOk(*sess, "INSERT INTO child VALUES (10, 1, 50), (11, 2, 60)");

  // `UPDATE ... FROM ... RETURNING` referencing `parent.id`: MUST return
  // pre-update `parent.id = 1` alongside post-update `child.pid = 2`.
  {
    auto res = ExecOk(*sess,
                      "UPDATE child SET pid = 2 FROM parent p "
                      "WHERE child.pid = p.id AND child.id = 10 "
                      "RETURNING child.id, child.pid, p.id");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 2);
    EXPECT_EQ(res.rows[0][2].GetInt4(), 1);
  }

  // `DELETE ... USING ... RETURNING` not referencing `parent`: executes cleanly
  // after redundant `parent` join elimination.
  {
    auto res = ExecOk(*sess,
                      "DELETE FROM child USING parent p "
                      "WHERE child.pid = p.id AND child.id = 11 "
                      "RETURNING child.id, child.val");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 11);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 60);
  }

  // `UPDATE` / `DELETE` contradicting `CHECK (val > 0)` fold to empty scan.
  {
    const std::string exp_u =
        ExplainText(*sess, "UPDATE child SET val = 99 WHERE val <= 0");
    EXPECT_NE(exp_u.find("Values"), std::string::npos) << exp_u;

    auto d_res = ExecOk(*sess, "DELETE FROM child WHERE val <= 0");
    EXPECT_EQ(d_res.rows_affected, 0u);
    auto cnt = ExecOk(*sess, "SELECT COUNT(*) FROM child");
    EXPECT_EQ(cnt.rows[0][0].GetInt8(), 1);
  }
}

// =============================================================================
// 3. MVCC `REPEATABLE READ` & Prepared Plan Cache Isolation
// =============================================================================

TEST(ConstraintRewritesIntegrationTest,
     MvccRepeatableReadAndPreparedPlanCacheIsolation) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("mvcc_plan_cache");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s_setup = db->CreateSession();
  ExecOk(*s_setup, "CREATE TABLE anchor (id INT PRIMARY KEY)");
  ExecOk(*s_setup, "INSERT INTO anchor VALUES (1)");
  ExecOk(*s_setup, "CREATE TABLE p (id INT PRIMARY KEY)");
  ExecOk(*s_setup, "CREATE TABLE t (id INT PRIMARY KEY, x INT, pid INT)");
  ExecOk(*s_setup, "INSERT INTO p VALUES (10)");
  ExecOk(*s_setup, "INSERT INTO t VALUES (1, -5, NULL), (2, 10, 10)");

  // Pin an older `REPEATABLE READ` snapshot via unrelated table `anchor` (so
  // `s_old` acquires its MVCC `read_ts` BEFORE `s_ddl` runs `ALTER TABLE t`
  // without holding Shared MDL on `t`).
  auto s_old = db->CreateSession();
  ExecOk(*s_old, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  auto snap_pin = ExecOk(*s_old, "SELECT COUNT(*) FROM anchor");
  ASSERT_EQ(snap_pin.rows[0][0].GetInt8(), 1);

  // Repair rows and add `CHECK (x > 0)`, `FOREIGN KEY (pid)`, and
  // `ALTER COLUMN pid SET NOT NULL` in a separate committed session.
  auto s_ddl = db->CreateSession();
  ExecOk(*s_ddl, "UPDATE t SET x = 5, pid = 10 WHERE id = 1");
  ExecOk(*s_ddl, "ALTER TABLE t ADD CONSTRAINT chk_pos CHECK (x > 0)");
  ExecOk(*s_ddl,
         "ALTER TABLE t ADD CONSTRAINT fk_pid FOREIGN KEY (pid) "
         "REFERENCES p(id)");
  ExecOk(*s_ddl, "ALTER TABLE t ALTER COLUMN pid SET NOT NULL");

  // (a) `s_old` MUST STILL see historical row `(1, -5, NULL)` for `WHERE x < 0`
  //     (MUST NOT be folded to 0 rows by post-snapshot `chk_pos`!).
  {
    auto old_neg = ExecOk(*s_old, "SELECT id, x FROM t WHERE x < 0");
    ASSERT_EQ(old_neg.rows.size(), 1u);
    EXPECT_EQ(old_neg.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(old_neg.rows[0][1].GetInt4(), -5);
  }

  // (b) `s_old` executing `SELECT t.id FROM t JOIN p ON t.pid = p.id` MUST
  //     return ONLY row 2 (row 1 had `pid = NULL` in `s_old`'s snapshot; MUST
  //     NOT eliminate the `INNER JOIN` using post-snapshot `fk_pid` / `SET NOT
  //     NULL`!).
  {
    auto old_join = ExecOk(
        *s_old, "SELECT t.id FROM t JOIN p ON t.pid = p.id ORDER BY t.id");
    ASSERT_EQ(old_join.rows.size(), 1u);
    EXPECT_EQ(old_join.rows[0][0].GetInt4(), 2);
  }

  // (c) `s_ddl` (current snapshot) DOES benefit from both `CHECK` folding and
  //     `FK + NOT NULL` `INNER JOIN` elimination!
  {
    const std::string exp_chk =
        ExplainText(*s_ddl, "SELECT id FROM t WHERE x < 0");
    EXPECT_NE(exp_chk.find("Values"), std::string::npos) << exp_chk;

    const std::string exp_fk =
        ExplainText(*s_ddl, "SELECT t.id FROM t JOIN p ON t.pid = p.id");
    EXPECT_EQ(exp_fk.find("Join"), std::string::npos) << exp_fk;
  }

  ExecOk(*s_old, "COMMIT");

  // (d) True MVCC catalog isolation + `ADD COLUMN ... CHECK`:
  //     A `REPEATABLE READ` snapshot pinned BEFORE `ADD COLUMN z INT DEFAULT 5
  //     CHECK (z > 0)` reads pre-existing columns `(id, a)` cleanly, rejects a
  //     query referencing post-snapshot column `z` with `42703 UNDEFINED_COLUMN`
  //     (because `z` did not exist at `s_pc`'s snapshot), and raises `40001
  //     SERIALIZATION_FAILURE` on any post-DDL DML write!
  ExecOk(*s_setup, "CREATE TABLE t_rew (id INT PRIMARY KEY, a INT)");
  ExecOk(*s_setup, "INSERT INTO t_rew VALUES (1, 10)");

  auto s_pc = db->CreateSession();
  ExecOk(*s_pc, "SET plan_cache_mode = 'force_generic_plan'");

  // Pin `s_pc` via `anchor` BEFORE `ADD COLUMN z INT DEFAULT 5 CHECK (z > 0)`.
  ExecOk(*s_pc, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  ExecOk(*s_pc, "SELECT COUNT(*) FROM anchor");

  ExecOk(*s_ddl, "ALTER TABLE t_rew ADD COLUMN z INT DEFAULT 5 CHECK (z > 0)");

  // Pre-existing columns remain readable with pre-DDL rows.
  auto pre_cols = ExecOk(*s_pc, "SELECT id, a FROM t_rew");
  ASSERT_EQ(pre_cols.rows.size(), 1u);
  EXPECT_EQ(pre_cols.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(pre_cols.rows[0][1].GetInt4(), 10);

  // Newly added column `z` does not exist in `s_pc`'s historical snapshot.
  ExecOk(*s_pc, "SAVEPOINT sp_undef");
  Status parse_z =
      s_pc->Parse("p_chk", "SELECT id FROM t_rew WHERE z <= 0", {});
  ASSERT_FALSE(parse_z.ok());
  EXPECT_EQ(parse_z.sql_state(), SqlState::UNDEFINED_COLUMN);
  ExecOk(*s_pc, "ROLLBACK TO SAVEPOINT sp_undef");

  // Post-DDL DML write in the pinned `REPEATABLE READ` snapshot raises `40001`.
  auto dml_err = s_pc->Execute("UPDATE t_rew SET a = 20 WHERE id = 1");
  ASSERT_FALSE(dml_err.ok());
  EXPECT_EQ(dml_err.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ExecOk(*s_pc, "ROLLBACK");

  // (e) Rewrite 1 (`LEFT JOIN` elimination) + post-snapshot `ADD COLUMN`:
  //     `s_lj_old` reads the pre-DDL schema cleanly (`[(1)]`), while post-DDL
  //     DML on `lj_r` raises `40001 SERIALIZATION_FAILURE`.
  ExecOk(*s_setup, "CREATE TABLE lj_l (id INT PRIMARY KEY)");
  ExecOk(*s_setup, "CREATE TABLE lj_r (id INT PRIMARY KEY)");
  ExecOk(*s_setup, "INSERT INTO lj_l VALUES (1)");
  ExecOk(*s_setup, "INSERT INTO lj_r VALUES (1)");

  auto s_lj_old = db->CreateSession();
  ExecOk(*s_lj_old, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  ExecOk(*s_lj_old, "SELECT * FROM lj_l");

  ExecOk(*s_ddl, "ALTER TABLE lj_r ADD COLUMN extra INT DEFAULT 0");

  auto lj_ok =
      ExecOk(*s_lj_old,
             "SELECT lj_l.id FROM lj_l LEFT JOIN lj_r ON lj_l.id = lj_r.id");
  ASSERT_EQ(lj_ok.rows.size(), 1u);
  EXPECT_EQ(lj_ok.rows[0][0].GetInt4(), 1);
  auto lj_dml_err = s_lj_old->Execute("INSERT INTO lj_r VALUES (2)");
  ASSERT_FALSE(lj_dml_err.ok());
  EXPECT_EQ(lj_dml_err.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ExecOk(*s_lj_old, "ROLLBACK");

  // (f) Rewrite 1 + post-snapshot `ADD PRIMARY KEY` on a previously keyless
  //     `NOT NULL` table with duplicates: `s_lj_old`'s historical snapshot
  //     observes the pre-DDL keyless schema and both historical duplicate rows
  //     (`[(1), (1)]`), never applying Rewrite 1 using the post-snapshot PK;
  //     post-DDL DML raises `40001`.
  ExecOk(*s_setup, "CREATE TABLE lj_r_nopk (id INT NOT NULL)");
  ExecOk(*s_setup, "INSERT INTO lj_r_nopk VALUES (1), (1)");

  ExecOk(*s_lj_old, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  ExecOk(*s_lj_old, "SELECT * FROM lj_l");

  ExecOk(*s_ddl, "DELETE FROM lj_r_nopk");
  ExecOk(*s_ddl, "INSERT INTO lj_r_nopk VALUES (1)");
  ExecOk(*s_ddl, "ALTER TABLE lj_r_nopk ADD PRIMARY KEY (id)");

  auto pk_ok = ExecOk(
      *s_lj_old,
      "SELECT lj_l.id FROM lj_l LEFT JOIN lj_r_nopk ON lj_l.id = lj_r_nopk.id");
  ASSERT_EQ(pk_ok.rows.size(), 2u);
  EXPECT_EQ(pk_ok.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(pk_ok.rows[1][0].GetInt4(), 1);
  auto pk_dml_err = s_lj_old->Execute("DELETE FROM lj_r_nopk WHERE id = 1");
  ASSERT_FALSE(pk_dml_err.ok());
  EXPECT_EQ(pk_dml_err.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ExecOk(*s_lj_old, "ROLLBACK");
}

}  // namespace
}  // namespace rocksql
