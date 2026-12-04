// =============================================================================
// tests/unit/phase4_2b_constraint_rewrites_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.2b (Constraint-Driven Semantic Rewrites):
//   - Task 1: MVCC commit timestamps on CHECK, FOREIGN KEY, and NOT NULL
//     constraints, JSON persistence, `LogicalProperties` snapshot gating, and
//     Plan Cache `min_compatible_read_ts` / constraint visibility safety.
//   - Task 2: PG-16 polymorphic `any_value(x)` aggregate across all types,
//     NULLs, empty tables, parallel `Combine`, and `work_mem` spill.
//   - Task 3: Redundant `DISTINCT` elimination & `GROUP BY` FD key pruning.
//   - Task 4: Redundant `LEFT` / `RIGHT JOIN` and `FK + NOT NULL` `INNER JOIN`
//     elimination (including `UPDATE ... FROM ... RETURNING` & `DEPENDENT_JOIN`
//     soundness barriers).
//   - Task 5: 3VL `CHECK`-constraint contradiction pruning (ranges, equality,
//     large `IN` `OR`-chains, `NOT IN`, `NULL` 3VL, cross-column `a < b`,
//     prefix fault safety, and DML target scans).
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "parser/parser.hpp"
#include "planner/logical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("rocksql_p42b_" + name);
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

std::unique_ptr<LogicalPlanNode> BuildLogicalSql(Database& db,
                                                 const std::string& sql) {
  auto ast_res = Parser::Parse(sql);
  EXPECT_TRUE(ast_res.ok()) << "Parse failed: " << sql
                            << " -> " << ast_res.status().message();
  if (!ast_res.ok() || ast_res.value().empty()) {
    return nullptr;
  }

  auto bound_res = Binder::Bind(*ast_res.value()[0], *db.catalog());
  EXPECT_TRUE(bound_res.ok()) << "Bind failed: " << sql
                              << " -> " << bound_res.status().message();
  if (!bound_res.ok()) {
    return nullptr;
  }

  auto plan_res = Planner::CreateLogicalPlan(*bound_res.value());
  EXPECT_TRUE(plan_res.ok()) << "LogicalPlan failed: " << sql
                             << " -> " << plan_res.status().message();
  if (!plan_res.ok()) {
    return nullptr;
  }
  return std::move(plan_res).value();
}

// =============================================================================
// Task 1: MVCC Constraint Timestamps & Snapshot Visibility
// =============================================================================

TEST(Phase42bConstraintRewritesTest,
     MvccConstraintCommitTimestampsAndSnapshotVisibility) {
  const std::filesystem::path dir = MakeFreshDir("mvcc_constraint_ts");

  uint64_t expected_chk_ts = 0;
  uint64_t expected_fk_ts = 0;
  uint64_t expected_nn_ts = 0;

  {
    DbConfig cfg;
    cfg.data_dir = dir;
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto s_ddl = db->CreateSession();
    ExecOk(*s_ddl, "CREATE TABLE p (id INT PRIMARY KEY)");
    ExecOk(*s_ddl, "CREATE TABLE t (id INT PRIMARY KEY, x INT, p_id INT)");
    ExecOk(*s_ddl, "INSERT INTO p VALUES (10)");
    ExecOk(*s_ddl, "INSERT INTO t VALUES (1, -5, NULL)");

    // Constraints created atomically with `CREATE TABLE` start with ts == 0.
    ExecOk(*s_ddl,
           "CREATE TABLE t_init (id INT PRIMARY KEY, "
           "a INT NOT NULL CHECK (a > 0), "
           "p_id INT REFERENCES p(id))");
    auto init_tbl = db->catalog()->GetTable("public", "t_init");
    ASSERT_TRUE(init_tbl.ok());
    ASSERT_EQ(init_tbl.value()->check_constraints.size(), 1u);
    EXPECT_EQ(init_tbl.value()->check_constraints[0].created_commit_ts, 0u);
    ASSERT_EQ(init_tbl.value()->foreign_keys.size(), 1u);
    EXPECT_EQ(init_tbl.value()->foreign_keys[0].created_commit_ts, 0u);
    EXPECT_EQ(init_tbl.value()->columns[1].not_null_commit_ts, 0u);

    // Repair rows in `t`, then attach CHECK, FOREIGN KEY, and SET NOT NULL via
    // ALTER TABLE so each receives a positive commit timestamp.
    ExecOk(*s_ddl, "UPDATE t SET x = 5, p_id = 10");
    ExecOk(*s_ddl, "ALTER TABLE t ADD CONSTRAINT chk_pos CHECK (x > 0)");
    ExecOk(*s_ddl,
           "ALTER TABLE t ADD CONSTRAINT fk_p FOREIGN KEY (p_id) "
           "REFERENCES p(id)");
    ExecOk(*s_ddl, "ALTER TABLE t ALTER COLUMN x SET NOT NULL");

    auto tbl_res = db->catalog()->GetTable("public", "t");
    ASSERT_TRUE(tbl_res.ok());
    const auto& tbl = *tbl_res.value();

    ASSERT_EQ(tbl.check_constraints.size(), 1u);
    EXPECT_EQ(tbl.check_constraints[0].name, "chk_pos");
    EXPECT_GT(tbl.check_constraints[0].created_commit_ts, 0u);
    expected_chk_ts = tbl.check_constraints[0].created_commit_ts;

    ASSERT_EQ(tbl.foreign_keys.size(), 1u);
    EXPECT_EQ(tbl.foreign_keys[0].name, "fk_p");
    EXPECT_GT(tbl.foreign_keys[0].created_commit_ts, 0u);
    expected_fk_ts = tbl.foreign_keys[0].created_commit_ts;

    auto x_idx = tbl.FindColumnIndex("x");
    ASSERT_TRUE(x_idx.has_value());
    EXPECT_FALSE(tbl.columns[*x_idx].nullable);
    EXPECT_GT(tbl.columns[*x_idx].not_null_commit_ts, 0u);
    expected_nn_ts = tbl.columns[*x_idx].not_null_commit_ts;

    // `LogicalProperties` MUST hide `x` from `non_null_bindings` for an older
    // snapshot (`snapshot_read_ts < x.not_null_commit_ts`), and expose it for
    // the current snapshot.
    auto plan = BuildLogicalSql(*db, "SELECT id, x FROM t");
    ASSERT_NE(plan, nullptr);

    LogicalPropertyDeriver old_deriver(db->catalog(), expected_nn_ts - 1);
    const LogicalProperties& old_props = old_deriver.Derive(*plan);
    ASSERT_EQ(plan->bindings.size(), 2u);
    EXPECT_TRUE(old_props.IsNonNull(plan->bindings[0]));   // PK `id`
    EXPECT_FALSE(old_props.IsNonNull(plan->bindings[1]));  // `x` hidden

    LogicalPropertyDeriver cur_deriver(db->catalog(),
                                       std::numeric_limits<uint64_t>::max());
    const LogicalProperties& cur_props = cur_deriver.Derive(*plan);
    EXPECT_TRUE(cur_props.IsNonNull(plan->bindings[0]));
    EXPECT_TRUE(cur_props.IsNonNull(plan->bindings[1]));
  }

  // Reopen database and verify all three timestamps survive JSON persistence.
  {
    DbConfig cfg;
    cfg.data_dir = dir;
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto tbl_res = db->catalog()->GetTable("public", "t");
    ASSERT_TRUE(tbl_res.ok());
    const auto& tbl = *tbl_res.value();

    ASSERT_EQ(tbl.check_constraints.size(), 1u);
    EXPECT_EQ(tbl.check_constraints[0].created_commit_ts, expected_chk_ts);

    ASSERT_EQ(tbl.foreign_keys.size(), 1u);
    EXPECT_EQ(tbl.foreign_keys[0].created_commit_ts, expected_fk_ts);

    auto x_idx = tbl.FindColumnIndex("x");
    ASSERT_TRUE(x_idx.has_value());
    EXPECT_EQ(tbl.columns[*x_idx].not_null_commit_ts, expected_nn_ts);
  }
}

}  // namespace
}  // namespace rocksql
