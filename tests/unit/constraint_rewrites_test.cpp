// =============================================================================
// tests/unit/constraint_rewrites_test.cpp
// =============================================================================
//
// Unit tests for Constraint-Driven Semantic Rewrites:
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
#include "common/base/status.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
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
  EXPECT_TRUE(ast_res.ok())
      << "Parse failed: " << sql << " -> " << ast_res.status().message();
  if (!ast_res.ok() || ast_res.value().empty()) {
    return nullptr;
  }

  auto bound_res = Binder::Bind(*ast_res.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound_res.ok())
      << "Bind failed: " << sql << " -> " << bound_res.status().message();
  if (!bound_res.ok()) {
    return nullptr;
  }

  auto plan_res = Planner::CreateLogicalPlan(*bound_res.value());
  EXPECT_TRUE(plan_res.ok())
      << "LogicalPlan failed: " << sql << " -> " << plan_res.status().message();
  if (!plan_res.ok()) {
    return nullptr;
  }
  return std::move(plan_res).value();
}

// =============================================================================
// Task 1: MVCC Constraint Timestamps & Snapshot Visibility
// =============================================================================

TEST(ConstraintRewritesTest,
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

    LogicalPropertyDeriver old_deriver(db->catalog()->View(),
                                       expected_nn_ts - 1);
    const LogicalProperties& old_props = old_deriver.Derive(*plan);
    ASSERT_EQ(plan->bindings.size(), 2u);
    EXPECT_TRUE(old_props.IsNonNull(plan->bindings[0]));   // PK `id`
    EXPECT_FALSE(old_props.IsNonNull(plan->bindings[1]));  // `x` hidden

    LogicalPropertyDeriver cur_deriver(db->catalog()->View(),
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

// =============================================================================
// Task 2: PG-16 Polymorphic `any_value(x)` Aggregate
// =============================================================================

TEST(ConstraintRewritesTest, AnyValueAggregateAllTypesNullsParallelAndSpill) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("any_value_agg");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TYPE av_pair AS (k INT, tag TEXT)");
  ExecOk(*sess,
         "CREATE TABLE av_t ("
         "  id INT PRIMARY KEY, "
         "  g INT, "
         "  i4 INT, "
         "  i8 BIGINT, "
         "  f8 DOUBLE PRECISION, "
         "  num NUMERIC(10, 2), "
         "  txt TEXT, "
         "  b BOOLEAN, "
         "  d DATE, "
         "  ts TIMESTAMP, "
         "  iv INTERVAL, "
         "  js JSONB, "
         "  arr INT[], "
         "  st av_pair"
         ")");

  // 1. Empty table -> 1 row of NULLs (matches PG 16 global aggregate).
  {
    auto empty_res = ExecOk(
        *sess,
        "SELECT any_value(i4), any_value(txt), any_value(arr), any_value(st) "
        "FROM av_t");
    ASSERT_EQ(empty_res.rows.size(), 1u);
    for (size_t c = 0; c < 4; ++c) {
      EXPECT_TRUE(empty_res.rows[0][c].IsNull());
    }
  }

  // 2. Leading NULLs skipped, all-NULL group yields NULL, and all 12 RockSQL
  //    types preserve exact values.
  ExecOk(*sess,
         "INSERT INTO av_t VALUES "
         "(1, 1, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, "
         " NULL, NULL), "
         "(2, 1, 42, 9000000000, 3.25, 12.34, 'hello', TRUE, "
         " DATE '2026-12-04', TIMESTAMP '2026-12-04 10:20:30', "
         " INTERVAL '2 days', '{\"a\":1}'::jsonb, ARRAY[7, 8], "
         " ROW(5, 'ok')::av_pair), "
         "(3, 2, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, "
         " NULL, NULL)");

  {
    auto res = ExecOk(
        *sess,
        "SELECT g, any_value(i4), any_value(i8), any_value(f8), "
        "       any_value(num), any_value(txt), any_value(b), any_value(d), "
        "       any_value(ts), any_value(iv), any_value(js), any_value(arr), "
        "       any_value(st) "
        "FROM av_t GROUP BY g ORDER BY g");
    ASSERT_EQ(res.rows.size(), 2u);

    // Group 1: captured exact non-NULL values from row 2.
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 42);
    EXPECT_EQ(res.rows[0][2].GetInt8(), 9000000000LL);
    EXPECT_DOUBLE_EQ(res.rows[0][3].GetFloat8(), 3.25);
    EXPECT_EQ(res.rows[0][4].ToPgText(), "12.34");
    EXPECT_EQ(res.rows[0][5].GetText(), "hello");
    EXPECT_TRUE(res.rows[0][6].GetBool());
    EXPECT_EQ(res.rows[0][7].ToPgText(), "2026-12-04");
    EXPECT_EQ(res.rows[0][8].ToPgText(), "2026-12-04 10:20:30");
    EXPECT_FALSE(res.rows[0][9].IsNull());
    EXPECT_EQ(res.rows[0][10].ToPgText(), "{\"a\": 1}");
    EXPECT_EQ(res.rows[0][11].ToPgText(), "{7,8}");
    EXPECT_EQ(res.rows[0][12].ToPgText(), "(5,ok)");

    // Group 2: all NULL inputs -> NULL outputs.
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    for (size_t c = 1; c < 13; ++c) {
      EXPECT_TRUE(res.rows[1][c].IsNull()) << "col " << c;
    }
  }

  // 3. Parallel `Combine` + low-`work_mem` HashAgg spill round-trip across
  //    hundreds of groups with variable-length TEXT / ARRAY / JSONB / STRUCT.
  ExecOk(*sess,
         "CREATE TABLE av_big (id INT PRIMARY KEY, g INT, txt TEXT, "
         "arr INT[], js JSONB, st av_pair)");
  for (int i = 0; i < 400; ++i) {
    const int g = i % 120;
    const std::string pad(128, static_cast<char>('a' + (g % 26)));
    ExecOk(*sess, "INSERT INTO av_big VALUES (" + std::to_string(i) + ", " +
                      std::to_string(g) + ", '" + pad + "', ARRAY[" +
                      std::to_string(g) + ", " + std::to_string(g + 1) +
                      "], '{\"g\":" + std::to_string(g) + "}'::jsonb, ROW(" +
                      std::to_string(g) + ", 'tag')::av_pair)");
  }

  ExecOk(*sess, "SET work_mem = '64kB'");
  ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
  auto spill_res = ExecOk(
      *sess,
      "SELECT g, any_value(txt), any_value(arr), any_value(js), any_value(st) "
      "FROM av_big GROUP BY g ORDER BY g");
  ASSERT_EQ(spill_res.rows.size(), 120u);
  for (int g = 0; g < 120; ++g) {
    const std::string expected_pad(128, static_cast<char>('a' + (g % 26)));
    EXPECT_EQ(spill_res.rows[g][0].GetInt4(), g);
    EXPECT_EQ(spill_res.rows[g][1].GetText(), expected_pad);
    EXPECT_EQ(spill_res.rows[g][2].ToPgText(),
              "{" + std::to_string(g) + "," + std::to_string(g + 1) + "}");
    EXPECT_EQ(spill_res.rows[g][3].ToPgText(),
              "{\"g\": " + std::to_string(g) + "}");
    EXPECT_EQ(spill_res.rows[g][4].ToPgText(),
              "(" + std::to_string(g) + ",tag)");
  }
}

// =============================================================================
// Task 3: Redundant `DISTINCT` Elimination & `GROUP BY` FD Pruning
// =============================================================================

const LogicalPlanNode* FindFirstNode(const LogicalPlanNode* root,
                                     LogicalPlanKind kind) {
  if (root == nullptr) {
    return nullptr;
  }
  if (root->kind == kind) {
    return root;
  }
  for (const auto& ch : root->children) {
    if (const LogicalPlanNode* hit = FindFirstNode(ch.get(), kind);
        hit != nullptr) {
      return hit;
    }
  }
  return nullptr;
}

std::unique_ptr<LogicalPlanNode> OptimizeSql(Database& db,
                                             const std::string& sql,
                                             const OptimizerContext& ctx) {
  auto logical = BuildLogicalSql(db, sql);
  if (logical == nullptr) {
    return nullptr;
  }
  return Optimizer::Optimize(std::move(logical), ctx);
}

TEST(ConstraintRewritesTest, RedundantDistinctEliminationAndGroupByFdPruning) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("distinct_groupby_fd");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE dept (id INT PRIMARY KEY, name TEXT, region TEXT)");
  ExecOk(*sess,
         "CREATE TABLE emp (id INT PRIMARY KEY, dept_id INT NOT NULL, "
         "sal INT)");
  ExecOk(*sess, "CREATE TABLE users (id INT PRIMARY KEY, email TEXT UNIQUE)");
  ExecOk(*sess, "CREATE TABLE empty_t (id INT PRIMARY KEY, c INT)");

  ExecOk(*sess,
         "INSERT INTO dept VALUES (1, 'eng', 'west'), (2, 'sales', 'east')");
  ExecOk(*sess,
         "INSERT INTO emp VALUES (10, 1, 100), (11, 1, 200), (12, 2, 150)");
  ExecOk(*sess, "INSERT INTO users VALUES (1, 'a@x'), (2, NULL), (3, NULL)");

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();
  ctx.config.enable_constraint_rewrites = true;

  // 1. `SELECT DISTINCT` over PK -> `LogicalDistinct` eliminated.
  {
    auto opt = OptimizeSql(*db, "SELECT DISTINCT id, name FROM dept", ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(FindFirstNode(opt.get(), LogicalPlanKind::DISTINCT), nullptr);

    auto res = ExecOk(*sess, "SELECT DISTINCT id, name FROM dept ORDER BY id");
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
  }

  // 2. `SELECT DISTINCT` over nullable `UNIQUE` (`NULLS DISTINCT`) MUST NOT be
  //    eliminated (multiple NULLs must collapse to 1 NULL).
  {
    auto opt = OptimizeSql(*db, "SELECT DISTINCT email FROM users", ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_NE(FindFirstNode(opt.get(), LogicalPlanKind::DISTINCT), nullptr);

    auto res = ExecOk(*sess, "SELECT DISTINCT email FROM users ORDER BY email");
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetText(), "a@x");
    EXPECT_TRUE(res.rows[1][0].IsNull());
  }

  // 3. Same nullable `UNIQUE` with `WHERE email IS NOT NULL` promotes to
  //    strict unique -> `LogicalDistinct` IS eliminated.
  {
    auto opt = OptimizeSql(
        *db, "SELECT DISTINCT email FROM users WHERE email IS NOT NULL", ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_EQ(FindFirstNode(opt.get(), LogicalPlanKind::DISTINCT), nullptr);

    auto res = ExecOk(
        *sess, "SELECT DISTINCT email FROM users WHERE email IS NOT NULL");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetText(), "a@x");
  }

  // 4. `DISTINCT` over `GROUP BY` and `LIMIT 1` (`max_one_row`) eliminated.
  {
    auto opt_gb = OptimizeSql(*db,
                              "SELECT DISTINCT dept_id FROM (SELECT dept_id "
                              "FROM emp GROUP BY dept_id) s",
                              ctx);
    ASSERT_NE(opt_gb, nullptr);
    EXPECT_EQ(FindFirstNode(opt_gb.get(), LogicalPlanKind::DISTINCT), nullptr);

    auto opt_lim = OptimizeSql(
        *db, "SELECT DISTINCT sal FROM (SELECT sal FROM emp LIMIT 1) s", ctx);
    ASSERT_NE(opt_lim, nullptr);
    EXPECT_EQ(FindFirstNode(opt_lim.get(), LogicalPlanKind::DISTINCT), nullptr);
  }

  // 5. `GROUP BY` FD key pruning: referenced dependent columns (`d.name`,
  //    `d.region`) move from `group_by` into `ANY_VALUE(...)` aggregates.
  {
    const std::string sql =
        "SELECT d.id, d.name, d.region, COUNT(*), SUM(e.sal) "
        "FROM dept d JOIN emp e ON d.id = e.dept_id "
        "GROUP BY d.id, d.name, d.region ORDER BY d.id";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    const auto* agg_node = FindFirstNode(opt.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_node, nullptr);
    const auto& agg = static_cast<const LogicalAggregate&>(*agg_node);
    EXPECT_EQ(agg.group_by.size(), 1u);
    EXPECT_EQ(agg.aggregates.size(),
              4u);  // COUNT, SUM, ANY_VALUE(name), ANY_VALUE(region)

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetText(), "eng");
    EXPECT_EQ(res.rows[0][2].GetText(), "west");
    EXPECT_EQ(res.rows[0][3].GetInt8(), 2);
    EXPECT_EQ(res.rows[0][4].GetInt8(), 300);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[1][1].GetText(), "sales");
    EXPECT_EQ(res.rows[1][2].GetText(), "east");
    EXPECT_EQ(res.rows[1][3].GetInt8(), 1);
    EXPECT_EQ(res.rows[1][4].GetInt8(), 150);
  }

  // 6. Unreferenced dependent grouping key dropped outright (no extra
  //    `ANY_VALUE` aggregate).
  {
    const std::string sql =
        "SELECT d.id, COUNT(*) FROM dept d GROUP BY d.id, d.name ORDER BY d.id";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    const auto* agg_node = FindFirstNode(opt.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_node, nullptr);
    const auto& agg = static_cast<const LogicalAggregate&>(*agg_node);
    EXPECT_EQ(agg.group_by.size(), 1u);
    EXPECT_EQ(agg.aggregates.size(), 1u);

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 2u);
  }

  // 7. Positional-order boundary preservation (Review Focus #5): derived table
  //    `SELECT * FROM (SELECT d.id, d.name, COUNT(*) ...)` preserves exact
  //    column order `(id, name, cnt)`.
  {
    auto res = ExecOk(*sess,
                      "SELECT * FROM ("
                      "  SELECT d.id, d.name, COUNT(*) AS cnt "
                      "  FROM dept d GROUP BY d.id, d.name"
                      ") sub ORDER BY sub.id");
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetText(), "eng");
    EXPECT_EQ(res.rows[0][2].GetInt8(), 1);
  }

  // 8. Negative guards:
  //    - `GROUP BY ROLLUP(...)` MUST NOT be pruned.
  //    - Single-key `GROUP BY c` with `WHERE c = 1` on empty table MUST NOT be
  //      pruned to 0 keys (must return 0 rows, NOT 1 synthesized row!).
  {
    auto opt_rollup = OptimizeSql(
        *db, "SELECT id, name, COUNT(*) FROM dept GROUP BY ROLLUP(id, name)",
        ctx);
    ASSERT_NE(opt_rollup, nullptr);
    const auto* agg_node =
        FindFirstNode(opt_rollup.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_node, nullptr);
    EXPECT_EQ(static_cast<const LogicalAggregate&>(*agg_node).group_by.size(),
              2u);

    auto empty_gb =
        ExecOk(*sess, "SELECT c, COUNT(*) FROM empty_t WHERE c = 1 GROUP BY c");
    EXPECT_TRUE(empty_gb.rows.empty());
  }
}

// =============================================================================
// Task 4: Redundant `LEFT` / `RIGHT JOIN` & `FK + NOT NULL` `INNER JOIN`
// =============================================================================

TEST(ConstraintRewritesTest, RedundantLeftRightAndFkInnerJoinElimination) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("join_elim");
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
         "  code TEXT UNIQUE, "
         "  cname TEXT, "
         "  active BOOLEAN, "
         "  z INT"
         ")");
  ExecOk(*sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY, "
         "  cust_id INT NOT NULL REFERENCES customers(id), "
         "  opt_cust_id INT REFERENCES customers(id), "
         "  cust_code TEXT, "
         "  amt INT, "
         "  y INT"
         ")");
  ExecOk(*sess, "CREATE TABLE big_t (id INT PRIMARY KEY, g INT, big_v BIGINT)");
  ExecOk(*sess, "CREATE SEQUENCE join_vol_seq START 1");

  // Composite FK & self-FK & identical-scale NUMERIC FK & mismatched NUMERIC FK.
  ExecOk(
      *sess,
      "CREATE TABLE comp_p (k1 INT, k2 INT, label TEXT, PRIMARY KEY (k1, k2))");
  ExecOk(*sess,
         "CREATE TABLE comp_c ("
         "  id INT PRIMARY KEY, "
         "  p1 INT NOT NULL, "
         "  p2 INT NOT NULL, "
         "  FOREIGN KEY (p1, p2) REFERENCES comp_p(k1, k2)"
         ")");
  ExecOk(*sess,
         "CREATE TABLE emp_tree ("
         "  id INT PRIMARY KEY, "
         "  mgr_id INT REFERENCES emp_tree(id)"
         ")");
  ExecOk(*sess, "CREATE TABLE num_p (k NUMERIC(10, 2) PRIMARY KEY, tag TEXT)");
  ExecOk(*sess,
         "CREATE TABLE num_c (id INT PRIMARY KEY, "
         "pk NUMERIC(10, 2) NOT NULL REFERENCES num_p(k))");
  ExecOk(*sess, "CREATE TABLE fp_p (k DOUBLE PRECISION PRIMARY KEY)");
  ExecOk(*sess,
         "CREATE TABLE fp_c (id INT PRIMARY KEY, "
         "fk DOUBLE PRECISION NOT NULL REFERENCES fp_p(k))");

  ExecOk(*sess, "INSERT INTO regions VALUES (1, 'west'), (2, 'east')");
  ExecOk(*sess,
         "INSERT INTO customers VALUES "
         "(1, 1, 'C1', 'Alice', TRUE, 0), "
         "(2, 2, 'C2', 'Bob', FALSE, 1)");
  ExecOk(*sess,
         "INSERT INTO orders VALUES "
         "(10, 1, 1, 'C1', 50, 0), "
         "(11, 2, NULL, 'C2', 75, 1)");
  ExecOk(*sess,
         "INSERT INTO big_t VALUES "
         "(1, 1, 9223372036854775800), (2, 1, 100)");
  ExecOk(*sess, "INSERT INTO comp_p VALUES (1, 10, 'p1'), (2, 20, 'p2')");
  ExecOk(*sess, "INSERT INTO comp_c VALUES (100, 1, 10), (101, 2, 20)");
  ExecOk(*sess, "INSERT INTO emp_tree VALUES (1, 1), (2, 1)");
  ExecOk(*sess, "INSERT INTO num_p VALUES (1.50, 'ok')");
  ExecOk(*sess, "INSERT INTO num_c VALUES (1, 1.50)");
  ExecOk(*sess, "INSERT INTO fp_p VALUES (0.0)");
  ExecOk(*sess, "INSERT INTO fp_c VALUES (1, -0.0)");

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();
  ctx.config.enable_constraint_rewrites = true;

  // --- Rewrite 1: Redundant `LEFT` & `RIGHT JOIN` positive cases -------------
  {
    auto opt_left_pk =
        OptimizeSql(*db,
                    "SELECT o.id, o.amt FROM orders o LEFT JOIN customers c "
                    "ON o.cust_id = c.id",
                    ctx);
    ASSERT_NE(opt_left_pk, nullptr);
    EXPECT_EQ(FindFirstNode(opt_left_pk.get(), LogicalPlanKind::JOIN), nullptr);

    auto opt_right_pk = OptimizeSql(
        *db,
        "SELECT o.id FROM customers c RIGHT JOIN orders o ON c.id = o.cust_id",
        ctx);
    ASSERT_NE(opt_right_pk, nullptr);
    EXPECT_EQ(FindFirstNode(opt_right_pk.get(), LogicalPlanKind::JOIN),
              nullptr);

    // Nullable `UNIQUE` (`NULLS DISTINCT`) still qualifies under SQL `=`.
    auto opt_left_uq =
        OptimizeSql(*db,
                    "SELECT o.id FROM orders o LEFT JOIN customers c "
                    "ON o.cust_code = c.code",
                    ctx);
    ASSERT_NE(opt_left_uq, nullptr);
    EXPECT_EQ(FindFirstNode(opt_left_uq.get(), LogicalPlanKind::JOIN), nullptr);

    // `max_one_row` RHS (`LIMIT 1`).
    auto opt_left_lim =
        OptimizeSql(*db,
                    "SELECT o.id FROM orders o "
                    "LEFT JOIN (SELECT id FROM customers LIMIT 1) sub ON TRUE",
                    ctx);
    ASSERT_NE(opt_left_lim, nullptr);
    EXPECT_EQ(FindFirstNode(opt_left_lim.get(), LogicalPlanKind::JOIN),
              nullptr);
  }

  // --- Rewrite 1: Negative guards (referenced col, non-unique, fault/vol) ----
  {
    // Referenced right column -> join KEPT.
    auto opt_ref =
        OptimizeSql(*db,
                    "SELECT o.id, c.cname FROM orders o LEFT JOIN customers c "
                    "ON o.cust_id = c.id",
                    ctx);
    EXPECT_NE(FindFirstNode(opt_ref.get(), LogicalPlanKind::JOIN), nullptr);

    // Non-unique right column -> join KEPT.
    auto opt_nonuq =
        OptimizeSql(*db,
                    "SELECT o.id FROM orders o LEFT JOIN customers c "
                    "ON o.cust_id = c.region_id",
                    ctx);
    EXPECT_NE(FindFirstNode(opt_nonuq.get(), LogicalPlanKind::JOIN), nullptr);

    // Faulting `ON` -> join KEPT, raises `22012`.
    auto err_on = sess->Execute(
        "SELECT o.id FROM orders o LEFT JOIN customers c "
        "ON o.cust_id = c.id AND 10 / o.y > 1");
    ASSERT_FALSE(err_on.ok());
    EXPECT_EQ(err_on.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // Overflowing aggregate in RHS -> join KEPT, raises `22003` (Review Focus #3).
    auto err_agg = sess->Execute(
        "SELECT o.id FROM orders o "
        "LEFT JOIN (SELECT g, SUM(big_v) AS s FROM big_t GROUP BY g) sub "
        "ON o.cust_id = sub.g");
    ASSERT_FALSE(err_agg.ok());
    EXPECT_EQ(err_agg.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // `VOLATILE` RHS -> join KEPT, sequence advances.
    auto r_vol = ExecOk(*sess,
                        "SELECT o.id FROM orders o "
                        "LEFT JOIN (SELECT id FROM customers WHERE "
                        "nextval('join_vol_seq') > 0) s "
                        "ON o.cust_id = s.id");
    EXPECT_EQ(r_vol.rows.size(), 2u);
    auto seq_after = ExecOk(*sess, "SELECT nextval('join_vol_seq')");
    EXPECT_GE(seq_after.rows[0][0].GetInt8(), 3);

    // `FOR UPDATE OF c` on FK `INNER JOIN` -> join KEPT (`LOCK_ROWS` protects
    // locked parent rows from join elimination).
    auto opt_lock = OptimizeSql(*db,
                                "SELECT o.id FROM orders o JOIN customers c "
                                "ON o.cust_id = c.id FOR UPDATE OF c",
                                ctx);
    ASSERT_NE(opt_lock, nullptr);
    EXPECT_NE(FindFirstNode(opt_lock.get(), LogicalPlanKind::JOIN), nullptr);
  }

  // --- Rewrite 2: Redundant `INNER JOIN` (`FK + NOT NULL`) positive cases ----
  {
    // Single-column FK + schema `NOT NULL` -> join eliminated.
    auto opt_fk = OptimizeSql(
        *db, "SELECT o.id FROM orders o JOIN customers c ON o.cust_id = c.id",
        ctx);
    ASSERT_NE(opt_fk, nullptr);
    EXPECT_EQ(FindFirstNode(opt_fk.get(), LogicalPlanKind::JOIN), nullptr);

    // Parent key column substituted into `SELECT` and `ORDER BY`, preserving
    // column alias `cid`.
    const std::string sub_sql =
        "SELECT o.id, c.id AS cid FROM orders o JOIN customers c "
        "ON o.cust_id = c.id ORDER BY c.id";
    auto opt_sub = OptimizeSql(*db, sub_sql, ctx);
    ASSERT_NE(opt_sub, nullptr);
    EXPECT_EQ(FindFirstNode(opt_sub.get(), LogicalPlanKind::JOIN), nullptr);
    auto res_sub = ExecOk(*sess, sub_sql);
    ASSERT_EQ(res_sub.rows.size(), 2u);
    ASSERT_EQ(res_sub.columns.size(), 2u);
    EXPECT_EQ(res_sub.columns[1].name, "cid");
    EXPECT_EQ(res_sub.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(res_sub.rows[1][1].GetInt4(), 2);

    // Nullable FK made non-null by `WHERE o.opt_cust_id IS NOT NULL`.
    auto opt_nn_pred = OptimizeSql(
        *db,
        "SELECT o.id FROM orders o JOIN customers c ON o.opt_cust_id = c.id "
        "WHERE o.opt_cust_id IS NOT NULL",
        ctx);
    ASSERT_NE(opt_nn_pred, nullptr);
    EXPECT_EQ(FindFirstNode(opt_nn_pred.get(), LogicalPlanKind::JOIN), nullptr);
    auto res_nn = ExecOk(
        *sess,
        "SELECT o.id FROM orders o JOIN customers c ON o.opt_cust_id = c.id "
        "WHERE o.opt_cust_id IS NOT NULL");
    ASSERT_EQ(res_nn.rows.size(), 1u);
    EXPECT_EQ(res_nn.rows[0][0].GetInt4(), 10);

    // Composite 2-column FK.
    auto opt_comp = OptimizeSql(*db,
                                "SELECT c.id, p.k2 FROM comp_c c JOIN comp_p p "
                                "ON c.p1 = p.k1 AND c.p2 = p.k2",
                                ctx);
    ASSERT_NE(opt_comp, nullptr);
    EXPECT_EQ(FindFirstNode(opt_comp.get(), LogicalPlanKind::JOIN), nullptr);

    // Self-referential FK with `WHERE e.mgr_id IS NOT NULL`.
    auto opt_self = OptimizeSql(
        *db,
        "SELECT e.id FROM emp_tree e JOIN emp_tree m ON e.mgr_id = m.id "
        "WHERE e.mgr_id IS NOT NULL",
        ctx);
    ASSERT_NE(opt_self, nullptr);
    EXPECT_EQ(FindFirstNode(opt_self.get(), LogicalPlanKind::JOIN), nullptr);

    // Identical-scale `NUMERIC(10, 2)` FK substitution allowed.
    auto opt_num = OptimizeSql(
        *db, "SELECT c.id, p.k FROM num_c c JOIN num_p p ON c.pk = p.k", ctx);
    ASSERT_NE(opt_num, nullptr);
    EXPECT_EQ(FindFirstNode(opt_num.get(), LogicalPlanKind::JOIN), nullptr);

    // 2-hop FK chain (`orders -> customers -> regions`) eliminates BOTH joins
    // across Stage 2 fixed-point iterations!
    OptimizerStats st_2hop;
    OptimizerContext ctx_2hop = ctx;
    ctx_2hop.stats = &st_2hop;
    auto opt_2hop = OptimizeSql(*db,
                                "SELECT o.id FROM orders o "
                                "JOIN customers c ON o.cust_id = c.id "
                                "JOIN regions r ON c.region_id = r.id",
                                ctx_2hop);
    ASSERT_NE(opt_2hop, nullptr);
    EXPECT_TRUE(st_2hop.rewrite_converged);
    EXPECT_EQ(FindFirstNode(opt_2hop.get(), LogicalPlanKind::JOIN), nullptr);
  }

  // --- Rewrite 2: Negative guards (nullable FK, filtered parent, faults, DML) -
  {
    // Nullable FK without `IS NOT NULL` -> join KEPT, filters out NULL row.
    auto opt_null_fk = OptimizeSql(
        *db,
        "SELECT o.id FROM orders o JOIN customers c ON o.opt_cust_id = c.id",
        ctx);
    EXPECT_NE(FindFirstNode(opt_null_fk.get(), LogicalPlanKind::JOIN), nullptr);
    auto res_null_fk = ExecOk(
        *sess,
        "SELECT o.id FROM orders o JOIN customers c ON o.opt_cust_id = c.id");
    ASSERT_EQ(res_null_fk.rows.size(), 1u);
    EXPECT_EQ(res_null_fk.rows[0][0].GetInt4(), 10);

    // Filtered parent (`c.active = TRUE`) -> join KEPT.
    auto opt_filt_p = OptimizeSql(
        *db,
        "SELECT o.id FROM orders o JOIN customers c ON o.cust_id = c.id "
        "WHERE c.active = TRUE",
        ctx);
    EXPECT_NE(FindFirstNode(opt_filt_p.get(), LogicalPlanKind::JOIN), nullptr);

    // Referenced parent non-key column -> join KEPT.
    auto opt_nonkey =
        OptimizeSql(*db,
                    "SELECT o.id, c.cname FROM orders o JOIN customers c "
                    "ON o.cust_id = c.id",
                    ctx);
    EXPECT_NE(FindFirstNode(opt_nonkey.get(), LogicalPlanKind::JOIN), nullptr);

    // Faulting wrapper projection on parent -> join KEPT (not eliminated by
    // Rewrite 2; tested directly at the logical optimizer level before Stage 4
    // column pruning drops unused projection expressions, AND via `WHERE`
    // filter at runtime).
    auto opt_pproj =
        OptimizeSql(*db,
                    "SELECT o.id FROM orders o "
                    "JOIN (SELECT id, 10 / z AS bad FROM customers) c "
                    "ON o.cust_id = c.id",
                    ctx);
    ASSERT_NE(opt_pproj, nullptr);
    EXPECT_NE(FindFirstNode(opt_pproj.get(), LogicalPlanKind::JOIN), nullptr);

    auto err_pproj = sess->Execute(
        "SELECT o.id FROM orders o "
        "JOIN (SELECT id FROM customers WHERE 10 / z > 0) c "
        "ON o.cust_id = c.id");
    ASSERT_FALSE(err_pproj.ok());
    EXPECT_EQ(err_pproj.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // `FLOAT8` parent key referenced (`-0.0` vs `0.0` observable via `::TEXT`):
    // join KEPT so `p.k::TEXT` returns `'0'` rather than `'-0'`.
    auto res_fp =
        ExecOk(*sess, "SELECT p.k::TEXT FROM fp_c c JOIN fp_p p ON c.fk = p.k");
    ASSERT_EQ(res_fp.rows.size(), 1u);
    EXPECT_EQ(res_fp.rows[0][0].GetText(), "0");

    // `UPDATE ... FROM ... RETURNING` pre- vs post-update barrier (Review Focus #2):
    // `p.id` MUST return pre-update `1`, NOT post-update `2`!
    auto upd_ret = ExecOk(*sess,
                          "UPDATE orders SET cust_id = 2 FROM customers c "
                          "WHERE orders.cust_id = c.id AND orders.id = 10 "
                          "RETURNING orders.cust_id, c.id");
    ASSERT_EQ(upd_ret.rows.size(), 1u);
    EXPECT_EQ(upd_ret.rows[0][0].GetInt4(), 2);
    EXPECT_EQ(upd_ret.rows[0][1].GetInt4(), 1);

    // `UPDATE ... FROM ... RETURNING` NOT referencing `c`: clean execution
    // without missing `extra_returning_bindings` crash.
    auto upd_unref = ExecOk(*sess,
                            "UPDATE orders SET amt = 99 FROM customers c "
                            "WHERE orders.cust_id = c.id AND orders.id = 11 "
                            "RETURNING orders.id, orders.amt");
    ASSERT_EQ(upd_unref.rows.size(), 1u);
    EXPECT_EQ(upd_unref.rows[0][0].GetInt4(), 11);
    EXPECT_EQ(upd_unref.rows[0][1].GetInt4(), 99);

    // `LATERAL` / `LogicalDependentJoin` referencing parent key via
    // `correlated_bindings` -> join KEPT and executes cleanly.
    auto res_lat = ExecOk(
        *sess,
        "SELECT o.id, lat.v FROM orders o JOIN customers c ON o.cust_id = c.id "
        "CROSS JOIN LATERAL (SELECT c.id + 100 AS v LIMIT 1) lat "
        "ORDER BY o.id");
    ASSERT_EQ(res_lat.rows.size(), 2u);
    EXPECT_EQ(res_lat.rows[0][1].GetInt4(), 102);
    EXPECT_EQ(res_lat.rows[1][1].GetInt4(), 102);
  }
}

// =============================================================================
// Task 5: 3VL `CHECK`-Constraint Contradiction Pruning
// =============================================================================

TEST(ConstraintRewritesTest, CheckConstraintThreeValuedContradictionPruning) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("check_pruning");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t_chk ("
         "  id INT PRIMARY KEY, "
         "  x INT CHECK (x > 0 AND x <= 100), "
         "  y INT, "
         "  status TEXT CHECK (status IN ('open', 'closed'))"
         ")");
  ExecOk(*sess,
         "CREATE TABLE t_nn_chk ("
         "  id INT PRIMARY KEY, "
         "  x INT CHECK (x IS NOT NULL AND x > 0)"
         ")");
  ExecOk(*sess,
         "CREATE TABLE t_null_in ("
         "  id INT PRIMARY KEY, "
         "  x INT CHECK (x IN (1, NULL))"
         ")");
  ExecOk(*sess,
         "CREATE TABLE t_or_chk ("
         "  id INT PRIMARY KEY, "
         "  x INT, "
         "  y INT, "
         "  CHECK (x > 0 OR y > 0)"
         ")");
  ExecOk(*sess,
         "CREATE TABLE t_not_chk ("
         "  id INT PRIMARY KEY, "
         "  x INT CHECK (NOT (x = 5))"
         ")");
  ExecOk(*sess,
         "CREATE TABLE t_big_chk ("
         "  id INT PRIMARY KEY, "
         "  x INT CHECK (x > 1000)"
         ")");
  ExecOk(*sess,
         "CREATE TABLE t_pair_chk ("
         "  id INT PRIMARY KEY, "
         "  a INT, "
         "  b INT, "
         "  CHECK (a < b)"
         ")");

  ExecOk(*sess,
         "INSERT INTO t_chk VALUES "
         "(1, 10, 0, 'open'), (2, NULL, 1, 'closed')");
  ExecOk(*sess, "INSERT INTO t_nn_chk VALUES (1, 5)");
  ExecOk(*sess, "INSERT INTO t_null_in VALUES (1, 5)");
  ExecOk(*sess, "INSERT INTO t_or_chk VALUES (1, -5, 10)");
  ExecOk(*sess, "INSERT INTO t_not_chk VALUES (1, 10)");
  ExecOk(*sess, "INSERT INTO t_big_chk VALUES (1, 2000)");
  ExecOk(*sess, "INSERT INTO t_pair_chk VALUES (1, 1, 10)");

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();
  ctx.config.enable_constraint_rewrites = true;

  auto expect_folded_empty = [&](const std::string& sql) {
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr) << sql;
    EXPECT_EQ(FindFirstNode(opt.get(), LogicalPlanKind::GET), nullptr) << sql;
    EXPECT_NE(FindFirstNode(opt.get(), LogicalPlanKind::VALUES), nullptr)
        << sql;
  };

  // 1. Single-column range & equality contradictions fold to empty Values.
  expect_folded_empty("SELECT * FROM t_chk WHERE x <= 0");
  expect_folded_empty("SELECT * FROM t_chk WHERE x = 101");
  expect_folded_empty("SELECT * FROM t_chk WHERE x > 200");
  expect_folded_empty("SELECT * FROM t_chk WHERE status = 'archived'");

  // 2. Ungrouped `COUNT(*)` over contradicted scan synthesizes 1 row with 0.
  {
    auto cnt = ExecOk(*sess, "SELECT COUNT(*) FROM t_chk WHERE x <= 0");
    ASSERT_EQ(cnt.rows.size(), 1u);
    EXPECT_EQ(cnt.rows[0][0].GetInt8(), 0);
  }

  // 3. 3VL `NULL` safety (Review Focus #4):
  //    - Nullable `x` with `CHECK (x > 0 AND x <= 100)` + `WHERE x IS NULL`
  //      MUST NOT fold (returns the NULL row!).
  {
    auto opt_null =
        OptimizeSql(*db, "SELECT id FROM t_chk WHERE x IS NULL", ctx);
    ASSERT_NE(opt_null, nullptr);
    EXPECT_NE(FindFirstNode(opt_null.get(), LogicalPlanKind::GET), nullptr);
    auto r = ExecOk(*sess, "SELECT id FROM t_chk WHERE x IS NULL");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 2);
  }

  //    - `CHECK (x IS NOT NULL AND x > 0)` + `WHERE x IS NULL` -> folds!
  expect_folded_empty("SELECT id FROM t_nn_chk WHERE x IS NULL");

  //    - Schema `NOT NULL` PK column `id` + `WHERE id IS NULL` -> folds!
  expect_folded_empty("SELECT id FROM t_chk WHERE id IS NULL");

  //    - `CHECK (x IN (1, NULL))` + `WHERE x = 5` MUST NOT fold (`5 IN (1, NULL)`
  //      evaluates to `UNKNOWN`, which passes `CHECK`!).
  {
    auto opt_ni = OptimizeSql(*db, "SELECT id FROM t_null_in WHERE x = 5", ctx);
    ASSERT_NE(opt_ni, nullptr);
    EXPECT_EQ(FindFirstNode(opt_ni.get(), LogicalPlanKind::VALUES), nullptr);
    auto r = ExecOk(*sess, "SELECT id FROM t_null_in WHERE x = 5");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
  }

  // 4. `OR` in `CHECK`, `NOT` in `CHECK`, general `WHERE` `OR` disjunctions,
  //    and large `WHERE x IN (1..80)` (>32 items) O(N) `in_set` extraction.
  {
    // `CHECK (x > 0 OR y > 0)` + `WHERE x <= 0` MUST NOT fold (row `(1,-5,10)`!).
    auto r_or = ExecOk(*sess, "SELECT id FROM t_or_chk WHERE x <= 0");
    ASSERT_EQ(r_or.rows.size(), 1u);
    EXPECT_EQ(r_or.rows[0][0].GetInt4(), 1);

    // Both disjuncts refuted -> folds!
    expect_folded_empty("SELECT id FROM t_or_chk WHERE x <= 0 AND y <= 0");

    // `CHECK (NOT (x = 5))` + `WHERE x = 5` -> folds!
    expect_folded_empty("SELECT id FROM t_not_chk WHERE x = 5");

    // General `WHERE` `OR` disjunction -> every branch refuted -> folds!
    expect_folded_empty(
        "SELECT id FROM t_chk WHERE (x < 0 AND y = 1) OR (x = 0 AND y = 2)");

    // Large `WHERE x IN (1, 2, ..., 80)` (>32 items) against `CHECK (x > 1000)`.
    std::string in80;
    for (int i = 1; i <= 80; ++i) {
      if (i > 1)
        in80 += ", ";
      in80 += std::to_string(i);
    }
    expect_folded_empty("SELECT id FROM t_big_chk WHERE x IN (" + in80 + ")");
  }

  // 5. Cross-column `CHECK (a < b)`.
  expect_folded_empty("SELECT id FROM t_pair_chk WHERE a >= 10 AND b <= 5");
  expect_folded_empty("SELECT id FROM t_pair_chk WHERE a = b");

  // 6. Fault/volatile prefix safety (Review Focus #3):
  //    - `WHERE 10 / y > 1 AND x = -5` (unsafe BEFORE contradiction) MUST NOT
  //      fold -> raises `22012` on row `(1, 10, 0, 'open')`!
  //    - `WHERE x = -5 AND 10 / y > 1` (safe prefix contradicts CHECK) folds
  //      cleanly to 0 rows!
  {
    auto err_pre =
        sess->Execute("SELECT id FROM t_chk WHERE 10 / y > 1 AND x = -5");
    ASSERT_FALSE(err_pre.ok());
    EXPECT_EQ(err_pre.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    expect_folded_empty("SELECT id FROM t_chk WHERE x = -5 AND 10 / y > 1");
    auto ok_post =
        ExecOk(*sess, "SELECT id FROM t_chk WHERE x = -5 AND 10 / y > 1");
    EXPECT_TRUE(ok_post.rows.empty());
  }

  // 7. DML `UPDATE` / `DELETE` target scans fold cleanly to 0 affected rows.
  {
    expect_folded_empty("UPDATE t_chk SET y = 99 WHERE x <= 0");
    expect_folded_empty("DELETE FROM t_chk WHERE x <= 0");
    auto u_res = ExecOk(*sess, "UPDATE t_chk SET y = 99 WHERE x <= 0");
    EXPECT_EQ(u_res.rows_affected, 0u);
    auto d_res = ExecOk(*sess, "DELETE FROM t_chk WHERE x <= 0");
    EXPECT_EQ(d_res.rows_affected, 0u);
    auto still_two = ExecOk(*sess, "SELECT COUNT(*) FROM t_chk");
    EXPECT_EQ(still_two.rows[0][0].GetInt8(), 2);
  }
}

TEST(ConstraintRewritesTest,
     OuterJoinAndPkPropertiesRespectMinCompatibleReadTs) {
  DbConfig cfg;
  cfg.data_dir = MakeFreshDir("outer_join_pk_min_compat");
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE l_mvcc (id INT PRIMARY KEY)");
  ExecOk(*sess, "CREATE TABLE r_mvcc (id INT PRIMARY KEY)");
  ExecOk(*sess, "CREATE TABLE r_nopk (id INT NOT NULL)");
  ExecOk(*sess, "INSERT INTO l_mvcc VALUES (1)");
  ExecOk(*sess, "INSERT INTO r_mvcc VALUES (1)");
  ExecOk(*sess, "INSERT INTO r_nopk VALUES (1)");

  // Run DDL that stamps `min_compatible_read_ts`:
  //   - `r_mvcc`: `ADD COLUMN` on an existing PK table.
  //   - `r_nopk`: `ADD PRIMARY KEY` on a formerly keyless `NOT NULL` table.
  ExecOk(*sess, "ALTER TABLE r_mvcc ADD COLUMN extra INT DEFAULT 0");
  ExecOk(*sess, "ALTER TABLE r_nopk ADD PRIMARY KEY (id)");

  auto r_mvcc_res = db->catalog()->GetTable("public", "r_mvcc");
  auto r_nopk_res = db->catalog()->GetTable("public", "r_nopk");
  ASSERT_TRUE(r_mvcc_res.ok());
  ASSERT_TRUE(r_nopk_res.ok());
  auto r_mvcc = r_mvcc_res.value();
  auto r_nopk = r_nopk_res.value();
  ASSERT_GT(r_mvcc->min_compatible_read_ts, 0u);
  ASSERT_GT(r_nopk->min_compatible_read_ts, 0u);

  const uint64_t ts_before_ddl =
      std::min(r_mvcc->min_compatible_read_ts, r_nopk->min_compatible_read_ts) -
      1;
  const uint64_t ts_after_ddl = std::numeric_limits<uint64_t>::max();

  // 1. `LogicalPropertyDeriver`: explicit PK added via `ADD PRIMARY KEY`
  //    (where `id` already had `not_null_commit_ts == 0`) MUST NOT be emitted
  //    as a `UniqueKey` for snapshots older than `min_compatible_read_ts`.
  {
    auto get_old = std::make_unique<LogicalGet>(
        r_nopk, std::vector<uint32_t>{0},
        std::vector<ColumnSchema>{{"id", LogicalType(TypeId::INT4)}}, 1u);

    LogicalPropertyDeriver old_deriver(db->catalog()->View(), ts_before_ddl);
    const LogicalProperties& old_props = old_deriver.Derive(*get_old);
    EXPECT_TRUE(old_props.unique_keys.empty());

    LogicalPropertyDeriver new_deriver(db->catalog()->View(), ts_after_ddl);
    const LogicalProperties& new_props = new_deriver.Derive(*get_old);
    ASSERT_EQ(new_props.unique_keys.size(), 1u);
    EXPECT_FALSE(new_props.unique_keys[0].nulls_distinct);
  }

  // 2. Rewrite 1 (`TryEliminateOuterJoin`): MUST NOT drop `r_mvcc` or
  //    `r_nopk` under `ts_before_ddl` (dropping the scan would bypass
  //    `Catalog::CheckTableSnapshotCompatible` `40001` at execution time),
  //    while it DOES eliminate both under `ts_after_ddl`.
  OptimizerContext old_ctx;
  old_ctx.catalog = db->catalog()->View();
  old_ctx.snapshot_read_ts = ts_before_ddl;

  OptimizerContext new_ctx;
  new_ctx.catalog = db->catalog()->View();
  new_ctx.snapshot_read_ts = ts_after_ddl;

  {
    auto old_plan = OptimizeSql(*db,
                                "SELECT l_mvcc.id FROM l_mvcc LEFT JOIN r_mvcc "
                                "ON l_mvcc.id = r_mvcc.id",
                                old_ctx);
    ASSERT_NE(old_plan, nullptr);
    EXPECT_NE(FindFirstNode(old_plan.get(), LogicalPlanKind::JOIN), nullptr);

    auto new_plan = OptimizeSql(*db,
                                "SELECT l_mvcc.id FROM l_mvcc LEFT JOIN r_mvcc "
                                "ON l_mvcc.id = r_mvcc.id",
                                new_ctx);
    ASSERT_NE(new_plan, nullptr);
    EXPECT_EQ(FindFirstNode(new_plan.get(), LogicalPlanKind::JOIN), nullptr);
  }

  {
    auto old_plan = OptimizeSql(*db,
                                "SELECT l_mvcc.id FROM l_mvcc LEFT JOIN r_nopk "
                                "ON l_mvcc.id = r_nopk.id",
                                old_ctx);
    ASSERT_NE(old_plan, nullptr);
    EXPECT_NE(FindFirstNode(old_plan.get(), LogicalPlanKind::JOIN), nullptr);

    auto new_plan = OptimizeSql(*db,
                                "SELECT l_mvcc.id FROM l_mvcc LEFT JOIN r_nopk "
                                "ON l_mvcc.id = r_nopk.id",
                                new_ctx);
    ASSERT_NE(new_plan, nullptr);
    EXPECT_EQ(FindFirstNode(new_plan.get(), LogicalPlanKind::JOIN), nullptr);
  }
}

}  // namespace
}  // namespace rocksql
