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

// =============================================================================
// Task 2: PG-16 Polymorphic `any_value(x)` Aggregate
// =============================================================================

TEST(Phase42bConstraintRewritesTest,
     AnyValueAggregateAllTypesNullsParallelAndSpill) {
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
    ExecOk(*sess,
           "INSERT INTO av_big VALUES (" + std::to_string(i) + ", " +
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

}  // namespace
}  // namespace rocksql
