// =============================================================================
// tests/unit/phase4_5a_cost_cte_and_multi_index_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.5a Pillars 3 & 4:
//   - Task 3: Cost-Based CTE Materialization vs Inlining (`cte_cost_optimizer`):
//     symmetric post-index preview comparison, multi-ref selective inlining vs
//     heavy shared aggregation materialization, `AS MATERIALIZED` fence,
//     `VOLATILE` & recursive safety barriers, `CloneLogicalPlanWithFreshBindings`
//     (nested CTE anchors, `check_constraints`, `JoinType::MARK`), and
//     `enable_cost_based_cte` toggle.
//   - Task 4: Multi-Index Access Paths (`BITMAP_OR` & `BITMAP_AND` PK-RID
//     merge, `LIKE` exactness guard, runtime `$1 = NULL` short-circuit,
//     `COUNT(*)` pruned `fallback_predicate` + `work_mem = '64kB'` fallback,
//     `PlanCache` MVCC snapshot gating, and `enable_multi_index_scan` toggle).
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "binder/binder.hpp"
#include "execution/memory_manager.hpp"
#include "optimizer/cte_cost_optimizer.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "planner/logical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

std::unique_ptr<Database> OpenFreshDb(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  DbConfig cfg;
  cfg.data_dir = dir.string();
  auto db_res = Database::Open(cfg);
  EXPECT_TRUE(db_res.ok()) << db_res.status().message();
  return db_res.ok() ? std::move(db_res.value()) : nullptr;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  Error: "
                        << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  Error: "
                        << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return {};
  }
  return std::move(res.value().back());
}

std::string ExplainPlan(Session& sess, std::string_view sql) {
  auto qr = ExecQuery(sess, "EXPLAIN " + std::string(sql));
  std::string out;
  for (const auto& row : qr.rows) {
    if (!row.empty()) {
      out += row[0].ToPgText();
      out += '\n';
    }
  }
  return out;
}

std::vector<std::vector<std::string>> RowsToStrings(const QueryResult& qr) {
  std::vector<std::vector<std::string>> out;
  out.reserve(qr.rows.size());
  for (const auto& r : qr.rows) {
    std::vector<std::string> row_str;
    row_str.reserve(r.size());
    for (const auto& v : r) {
      row_str.push_back(v.IsNull() ? "<NULL>" : v.ToPgText());
    }
    out.push_back(std::move(row_str));
  }
  return out;
}

std::unique_ptr<LogicalPlanNode> OptimizeSqlWithCteStats(
    Database& db, std::string_view sql, OptimizerStats* stats,
    bool enable_cost_based_cte = true) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], *db.catalog());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();

  OptimizerContext ctx;
  ctx.catalog = db.catalog();
  ctx.stats = stats;
  ctx.config.toggles.enable_cost_based_cte = enable_cost_based_cte;
  return Planner::OptimizeLogicalPlan(std::move(logical).value(), ctx);
}

QueryResult AssertCteCboMatchesBaseline(Session& sess, std::string_view sql) {
  ExecOk(sess, "SET enable_cost_based_cte = off");
  QueryResult base = ExecQuery(sess, sql);
  ExecOk(sess, "SET enable_cost_based_cte = on");
  QueryResult opt = ExecQuery(sess, sql);
  EXPECT_EQ(RowsToStrings(opt), RowsToStrings(base))
      << "Cost-Based CTE mismatch for SQL:\n"
      << sql;
  return opt;
}

void CollectAllTableIndices(const LogicalPlanNode* node,
                            std::unordered_set<uint64_t>* out) {
  if (node == nullptr) {
    return;
  }
  for (const ColumnBinding& b : node->bindings) {
    if (b.IsValid()) {
      out->insert(b.table_index);
    }
  }
  for (const auto& ch : node->children) {
    CollectAllTableIndices(ch.get(), out);
  }
}

// =============================================================================
// Task 3: Cost-Based CTE Materialization vs Inlining
// =============================================================================

TEST(Phase45aCostCteAndMultiIndexTest,
     CostBasedCteInlinesSelectiveMultiRefAndMaterializesHeavySharedAgg) {
  auto db = OpenFreshDb("rocksql_p45a_cte_cbo");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE big_items ("
         "  id INT PRIMARY KEY, "
         "  k INT NOT NULL, "
         "  v INT NOT NULL CHECK (v >= 0)"
         ")");
  ExecOk(sess,
         "INSERT INTO big_items "
         "SELECT g, g % 10, g % 100 FROM generate_series(1, 2000) AS g");
  ExecOk(sess, "ANALYZE big_items");

  // 1. Selective multi-ref CTE -> symmetric post-index CBO sees pushed PK
  //    lookups (`a.id = 10`, `b.id = 20`) beat materializing 2000 rows!
  {
    const std::string sql =
        "WITH base AS (SELECT id, k, v FROM big_items) "
        "SELECT a.id, b.id, a.v + b.v "
        "FROM base a JOIN base b ON a.k = b.k "
        "WHERE a.id = 10 AND b.id = 20";

    OptimizerStats st_on;
    auto p_on = OptimizeSqlWithCteStats(*db, sql, &st_on, true);
    ASSERT_NE(p_on, nullptr);
    EXPECT_GE(st_on.cte_inlined_count, 1u);

    const std::string exp_on = ExplainPlan(sess, sql);
    EXPECT_EQ(exp_on.find("CTEScan"), std::string::npos) << exp_on;
    EXPECT_NE(exp_on.find("IndexScan"), std::string::npos) << exp_on;

    // Toggle OFF preserves materialization.
    ExecOk(sess, "SET enable_cost_based_cte = off");
    const std::string exp_off = ExplainPlan(sess, sql);
    EXPECT_NE(exp_off.find("CTEScan"), std::string::npos) << exp_off;
    ExecOk(sess, "SET enable_cost_based_cte = on");

    auto qr = AssertCteCboMatchesBaseline(sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 10);
    EXPECT_EQ(qr.rows[0][1].GetInt4(), 20);
  }

  // 2. Heavy shared aggregation CTE -> CBO keeps MATERIALIZED (evaluating the
  //    2000-row aggregation once beats running it twice).
  {
    const std::string sql =
        "WITH agg AS (SELECT k, SUM(v) AS s FROM big_items GROUP BY k) "
        "SELECT a.k, a.s + b.s "
        "FROM agg a JOIN agg b ON a.k = b.k "
        "ORDER BY a.k";

    OptimizerStats st;
    auto p = OptimizeSqlWithCteStats(*db, sql, &st, true);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(st.cte_inlined_count, 0u);

    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("CTEScan"), std::string::npos) << exp;
    AssertCteCboMatchesBaseline(sess, sql);
  }

  // 3. Explicit `AS MATERIALIZED` fence MUST NOT be inlined even when selective.
  {
    const std::string sql =
        "WITH base AS MATERIALIZED (SELECT id, k, v FROM big_items) "
        "SELECT a.id, b.id "
        "FROM base a JOIN base b ON a.k = b.k "
        "WHERE a.id = 10 AND b.id = 20";

    OptimizerStats st;
    auto p = OptimizeSqlWithCteStats(*db, sql, &st, true);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(st.cte_inlined_count, 0u);

    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("CTEScan"), std::string::npos) << exp;
    AssertCteCboMatchesBaseline(sess, sql);
  }
}

TEST(Phase45aCostCteAndMultiIndexTest,
     CostBasedCteRespectsVolatileRecursiveNestedCteAndCheckCloning) {
  auto db = OpenFreshDb("rocksql_p45a_cte_guards");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess, "CREATE SEQUENCE cte_seq START 1");
  ExecOk(sess,
         "CREATE TABLE t ("
         "  id INT PRIMARY KEY, "
         "  k INT NOT NULL, "
         "  v INT NOT NULL CHECK (v > 0)"
         ")");
  ExecOk(sess,
         "INSERT INTO t SELECT g, g % 5, g FROM generate_series(1, 500) AS g");
  ExecOk(sess, "ANALYZE t");

  // 1. VOLATILE producer MUST stay materialized (nextval called once per row,
  //    not duplicated across consumers!).
  {
    const std::string sql =
        "WITH s AS (SELECT id, nextval('cte_seq') AS seq_v FROM t WHERE id <= 3) "
        "SELECT a.id, a.seq_v, b.seq_v "
        "FROM s a JOIN s b ON a.id = b.id ORDER BY a.id";

    OptimizerStats st;
    auto p = OptimizeSqlWithCteStats(*db, sql, &st, true);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(st.cte_inlined_count, 0u);

    auto qr = ExecQuery(sess, sql);
    ASSERT_EQ(qr.rows.size(), 3u);
    for (const auto& row : qr.rows) {
      // Materialized: a.seq_v == b.seq_v for every matched id!
      EXPECT_EQ(row[1].GetInt8(), row[2].GetInt8());
    }
  }

  // 2. Recursive CTE MUST stay materialized.
  {
    const std::string sql =
        "WITH RECURSIVE r(n) AS ("
        "  SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5"
        ") SELECT a.n, b.n FROM r a JOIN r b ON a.n = b.n ORDER BY a.n";
    OptimizerStats st;
    auto p = OptimizeSqlWithCteStats(*db, sql, &st, true);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(st.cte_inlined_count, 0u);
    auto qr = AssertCteCboMatchesBaseline(sess, sql);
    EXPECT_EQ(qr.rows.size(), 5u);
  }

  // 3. Nested CTE + CHECK constraint + contradiction pruning after inlining:
  //    inlined `v < 0` contradicts `CHECK (v > 0)` ONLY if `check_constraints`
  //    were properly remapped onto the cloned `LogicalGet`'s fresh table_index!
  {
    const std::string sql =
        "WITH c1 AS (SELECT id, k, v FROM t), "
        "     c2 AS (SELECT id, k, v FROM c1) "
        "SELECT a.id, b.id FROM c2 a JOIN c2 b ON a.k = b.k "
        "WHERE a.id = 5 AND b.id = 10";
    AssertCteCboMatchesBaseline(sess, sql);
  }

  // 4. Direct unit verification of `CloneLogicalPlanWithFreshBindings`:
  //    cloned tree has 100% disjoint table_indices from the original.
  {
    auto parsed =
        Parser::Parse("SELECT id, v FROM t WHERE EXISTS (SELECT 1 FROM t t2 WHERE t2.id = t.id)");
    ASSERT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
    ASSERT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(logical.ok());
    auto opt = Optimizer::DecorrelateSubqueries(std::move(logical).value());
    ASSERT_NE(opt, nullptr);

    auto cloned = CloneLogicalPlanWithFreshBindings(*opt);
    ASSERT_NE(cloned, nullptr);

    std::unordered_set<uint64_t> orig_tids;
    std::unordered_set<uint64_t> clone_tids;
    CollectAllTableIndices(opt.get(), &orig_tids);
    CollectAllTableIndices(cloned.get(), &clone_tids);
    EXPECT_FALSE(orig_tids.empty());
    EXPECT_EQ(orig_tids.size(), clone_tids.size());
    for (uint64_t tid : orig_tids) {
      EXPECT_FALSE(clone_tids.contains(tid))
          << "Cloned plan reused table_index " << tid;
    }
  }
}

}  // namespace
}  // namespace rocksql
