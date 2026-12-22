// =============================================================================
// tests/unit/optimizer_context_rewrite_loop_test.cpp — OptimizerContext,
// CostParameters, Toggles & Bounded Fixed-Point Rewrite Loop Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_utils.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

void ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
}

std::unique_ptr<LogicalPlanNode> OptimizeSql(Database& db, std::string_view sql,
                                             const OptimizerContext& ctx) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();
  return Planner::OptimizeLogicalPlan(std::move(logical).value(), ctx);
}

std::string ExplainSqlWithCtx(Database& db, std::string_view sql,
                              const OptimizerContext& ctx) {
  auto opt = OptimizeSql(db, sql, ctx);
  EXPECT_NE(opt, nullptr);
  auto phys = Planner::CreatePhysicalPlan(*opt, ctx);
  EXPECT_TRUE(phys.ok()) << phys.status().message();
  return Planner::FormatExplain(*phys.value());
}

bool LogicalPlanHasJoinType(const LogicalPlanNode* node, JoinType jt) {
  if (node == nullptr) {
    return false;
  }
  if (node->kind == LogicalPlanKind::JOIN &&
      static_cast<const LogicalJoin&>(*node).join_type == jt) {
    return true;
  }
  for (const auto& ch : node->children) {
    if (LogicalPlanHasJoinType(ch.get(), jt)) {
      return true;
    }
  }
  return false;
}

size_t CountTotalFilterConjuncts(const LogicalPlanNode* node) {
  if (node == nullptr) {
    return 0;
  }
  size_t count = 0;
  if (node->kind == LogicalPlanKind::FILTER) {
    const auto& f = static_cast<const LogicalFilter&>(*node);
    std::vector<const BoundExpr*> views;
    CollectAndConjuncts(f.predicate.get(), &views);
    count += views.size();
  }
  for (const auto& ch : node->children) {
    count += CountTotalFilterConjuncts(ch.get());
  }
  return count;
}

TEST(OptimizerContextRewriteLoopTest,
     DefaultCostParametersMatchBaselineFormulasBitIdentically) {
  const CostParameters def;
  EXPECT_DOUBLE_EQ(CostModel::EstimateSeqScanCost(500.0, def), 500.0);
  EXPECT_DOUBLE_EQ(CostModel::EstimateIndexScanCost(25.0, true, 1, def),
                   25.0 * 1.2 + 2.0);
  EXPECT_DOUBLE_EQ(CostModel::EstimateIndexScanCost(25.0, false, 3, def),
                   25.0 * (1.2 + 4.0) + 6.0);

  const CostEstimate outer{10.0, 20.0, 2.0};
  EXPECT_DOUBLE_EQ(
      CostModel::EstimateInljCost(outer, 2.0, false, 1, 20.0, true, def),
      20.0 + 10.0 * (2.0 * (4.0 + 0.5) + 10.0) + 20.0 * 0.2);

  const CostEstimate l{100.0, 100.0, 0.0};
  const CostEstimate r{200.0, 200.0, 0.0};
  const CostEstimate mj = CostModel::EstimateMergeJoinCost(l, r, 50.0, def);
  EXPECT_DOUBLE_EQ(mj.cost, 300.0 + 300.0 * 0.6 + 50.0 * 0.25);

  const CostEstimate s = CostModel::EstimateSortCost(l, def);
  EXPECT_DOUBLE_EQ(s.cost, 100.0 + 100.0 * std::log2(100.0) * 0.5);

  const CostEstimate topn = CostModel::EstimateTopNHeapCost(l, 10.0, def);
  EXPECT_DOUBLE_EQ(topn.cost, 100.0 + 100.0 * std::log2(10.0) * 0.35);

  // Non-default cost parameters scale costs directly.
  CostParameters custom = def;
  custom.seq_page_cost = 5.0;
  custom.random_page_cost = 20.0;
  custom.index_seek_cost = 7.0;
  EXPECT_DOUBLE_EQ(CostModel::EstimateSeqScanCost(100.0, custom), 500.0);
  EXPECT_DOUBLE_EQ(CostModel::EstimateIndexScanCost(10.0, false, 2, custom),
                   10.0 * (1.2 + 20.0) + 14.0);
}

TEST(OptimizerContextRewriteLoopTest,
     CostParametersAndScanTogglesControlAccessPaths) {
  auto dir = FreshTestDir("rocksql_opt_ctx_scan_toggles");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok());
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE items (id INT PRIMARY KEY, grp INT, payload TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_items_grp ON items(grp)");
  // 200 rows: grp in 1..20 (~10 rows per grp -> 5% selectivity).
  // Non-covering secondary index scan costs ~10 * 4.0 + 2.0 = 42 vs SeqScan 200.
  ExecOk(*sess,
         "INSERT INTO items SELECT g, (g % 20) + 1, 'payload_' || g::TEXT "
         "FROM generate_series(1, 200) AS g");
  ExecOk(*sess, "ANALYZE items");

  const std::string q_sec = "SELECT id, payload FROM items WHERE grp = 5";

  // 1. Default stats: secondary IndexScan beats SeqScan (42 < 200).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    const std::string plan = ExplainSqlWithCtx(*db, q_sec, ctx);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
  }

  // 2. Raising `random_page_cost` flips non-covering secondary IndexScan ->
  //    SeqScan (10 * 50.0 + 2.0 = 502 > 200).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.cost.random_page_cost = 50.0;
    const std::string plan = ExplainSqlWithCtx(*db, q_sec, ctx);
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexScan"), std::string::npos) << plan;
  }

  // 3. Broad range predicate (`grp >= 1` -> ~100% rows): default picks SeqScan;
  //    raising `seq_page_cost` OR `enable_seqscan = false` forces IndexScan.
  const std::string q_wide = "SELECT id, payload FROM items WHERE grp >= 1";
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    const std::string plan = ExplainSqlWithCtx(*db, q_wide, ctx);
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
  }
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.cost.seq_page_cost = 20.0;
    const std::string plan = ExplainSqlWithCtx(*db, q_wide, ctx);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
  }
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_seqscan = false;
    const std::string plan = ExplainSqlWithCtx(*db, q_wide, ctx);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
  }

  // 4. `enable_seqscan = false` on `ORDER BY id` (PK) must not short-circuit
  //    to `SeqScan` (I5 regression).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_seqscan = false;
    const std::string plan = ExplainSqlWithCtx(
        *db, "SELECT id, payload FROM items ORDER BY id", ctx);
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("SeqScan"), std::string::npos) << plan;
  }

  // 5. `enable_indexscan = false` forces `SeqScan` even for PK point lookup
  //    (`WHERE id = 1`), both with stats and on an un-analyzed table (RBO).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_indexscan = false;
    const std::string plan = ExplainSqlWithCtx(
        *db, "SELECT id, payload FROM items WHERE id = 1", ctx);
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexScan"), std::string::npos) << plan;
  }

  ExecOk(*sess, "CREATE TABLE unanalyzed (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "INSERT INTO unanalyzed VALUES (1, 10), (2, 20)");
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_indexscan = false;
    const std::string plan =
        ExplainSqlWithCtx(*db, "SELECT * FROM unanalyzed WHERE id = 1", ctx);
    EXPECT_NE(plan.find("SeqScan"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("IndexScan"), std::string::npos) << plan;
  }
}

TEST(OptimizerContextRewriteLoopTest,
     JoinTogglesEnforceThreeWayDisableCostAndInljBaseline) {
  auto dir = FreshTestDir("rocksql_opt_ctx_join_toggles");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok());
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE a (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE TABLE b (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_b_k ON b(k)");
  ExecOk(*sess,
         "INSERT INTO a SELECT g, g, 'a_' || g::TEXT "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess,
         "INSERT INTO b SELECT g, g, 'b_' || g::TEXT "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess, "ANALYZE a");
  ExecOk(*sess, "ANALYZE b");

  const std::string q_join =
      "SELECT a.id, b.pad FROM a INNER JOIN b ON a.k = b.k";

  // 1. Default: HashJoin (400 x 400 non-covering idx_b_k favors HashJoin).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    const std::string plan = ExplainSqlWithCtx(*db, q_join, ctx);
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
  }

  // 2. `enable_hashjoin = false, enable_inlj = false` -> MergeJoin wins.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_hashjoin = false;
    ctx.config.toggles.enable_inlj = false;
    const std::string plan = ExplainSqlWithCtx(*db, q_join, ctx);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("HashJoin"), std::string::npos) << plan;
  }

  // 3. C2 regression: `enable_hashjoin = false, enable_mergejoin = false,
  //    enable_inlj = false` -> NestedLoopJoin wins (never disabled MergeJoin!).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_hashjoin = false;
    ctx.config.toggles.enable_mergejoin = false;
    ctx.config.toggles.enable_inlj = false;
    const std::string plan = ExplainSqlWithCtx(*db, q_join, ctx);
    EXPECT_NE(plan.find("NestedLoopJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("HashJoin"), std::string::npos) << plan;
  }

  // 4. I1 regression: `enable_hashjoin = false, enable_mergejoin = false`
  //    (with `enable_inlj = true`) -> INLJ beats NLJ on 400 x 400!
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_hashjoin = false;
    ctx.config.toggles.enable_mergejoin = false;
    const std::string plan = ExplainSqlWithCtx(*db, q_join, ctx);
    EXPECT_NE(plan.find("IndexNestedLoopJoin"), std::string::npos) << plan;
  }

  // 5. All join toggles disabled simultaneously -> query still plans cleanly.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_hashjoin = false;
    ctx.config.toggles.enable_mergejoin = false;
    ctx.config.toggles.enable_nestloop = false;
    ctx.config.toggles.enable_inlj = false;
    const std::string plan = ExplainSqlWithCtx(*db, q_join, ctx);
    EXPECT_FALSE(plan.empty());
  }

  // 6. `enable_mergejoin = false` suppresses MergeJoin even on pre-sorted PK
  //    equi-join (`a.id = b.id ORDER BY a.id`).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_mergejoin = false;
    ctx.config.toggles.enable_inlj = false;
    const std::string plan = ExplainSqlWithCtx(
        *db, "SELECT a.id, b.id FROM a JOIN b ON a.id = b.id ORDER BY a.id",
        ctx);
    EXPECT_EQ(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("HashJoin"), std::string::npos) << plan;
  }

  // 7. `enable_hashjoin = false` on `NOT IN` (3VL `MARK` join, where
  //    `merge_eligible == false`) cleanly falls back to `NestedLoopJoin`.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_hashjoin = false;
    const std::string plan = ExplainSqlWithCtx(
        *db, "SELECT id FROM a WHERE k NOT IN (SELECT k FROM b)", ctx);
    EXPECT_NE(plan.find("NestedLoopJoin"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("HashJoin"), std::string::npos) << plan;
  }
}

TEST(OptimizerContextRewriteLoopTest,
     BoundedRewriteLoopUnlocksMultiPassOuterJoinSimplificationAndConverges) {
  auto dir = FreshTestDir("rocksql_opt_ctx_rewrite_loop");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok());
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t1 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t3 (id INT PRIMARY KEY, k INT, v INT)");

  // 1. Cross-subquery EC -> Outer Join Simplification -> Pushdown cascade:
  //    Iteration 1's `outer_join_simplification` cannot map the cross-table
  //    join predicate `t1.k = sub.v3` into `sub`, so `t2 LEFT JOIN t3` stays
  //    `LEFT`. Iteration 1's `equivalence_classes` derives `sub.v3 = 5` above
  //    `sub`. Iteration 2's `outer_join_simplification` then maps `sub.v3 = 5`
  //    -> `t3.v = 5` inside `sub`, downgrading `LEFT` -> `INNER`!
  {
    const std::string sql =
        "SELECT t1.id, sub.id2, sub.v3 "
        "FROM t1 "
        "INNER JOIN ("
        "  SELECT t2.id AS id2, t3.v AS v3 "
        "  FROM t2 LEFT JOIN t3 ON t2.id = t3.id"
        ") sub ON t1.k = sub.v3 "
        "WHERE t1.k = 5";

    // With single-pass cap (`max_rewrite_iterations = 1`), LEFT JOIN remains
    // because EC derived `sub.v3 = 5` after `outer_join_simplification` ran.
    OptimizerStats stats_1{};
    OptimizerContext ctx_1;
    ctx_1.catalog = db->catalog()->View();
    ctx_1.config.max_rewrite_iterations = 1;
    ctx_1.stats = &stats_1;
    auto opt_1 = OptimizeSql(*db, sql, ctx_1);
    EXPECT_TRUE(LogicalPlanHasJoinType(opt_1.get(), JoinType::LEFT));
    EXPECT_EQ(stats_1.rewrite_iterations, 1u);
    EXPECT_FALSE(stats_1.rewrite_converged);

    // With default fixed-point loop (`max_rewrite_iterations = 4`), Iteration 2
    // downgrades LEFT -> INNER and converges cleanly!
    OptimizerStats stats_n{};
    OptimizerContext ctx_n;
    ctx_n.catalog = db->catalog()->View();
    ctx_n.stats = &stats_n;
    auto opt_n = OptimizeSql(*db, sql, ctx_n);
    EXPECT_FALSE(LogicalPlanHasJoinType(opt_n.get(), JoinType::LEFT));
    EXPECT_TRUE(LogicalPlanHasJoinType(opt_n.get(), JoinType::INNER));
    EXPECT_GE(stats_n.rewrite_iterations, 2u);
    EXPECT_TRUE(stats_n.rewrite_converged);
  }

  // 2. EC-derived null rejection: `t1 LEFT JOIN t2 ON t1.id = t2.id
  //    INNER JOIN t3 ON t2.k = t3.k WHERE t3.k = 5`:
  //    Iteration 1 derives `t2.k = 5`; Iteration 2 simplifies LEFT -> INNER.
  {
    const std::string sql =
        "SELECT t1.id, t2.k, t3.k "
        "FROM (t1 LEFT JOIN t2 ON t1.id = t2.id) "
        "INNER JOIN t3 ON t2.k = t3.k "
        "WHERE t3.k = 5";
    OptimizerStats stats{};
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.stats = &stats;
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_FALSE(LogicalPlanHasJoinType(opt.get(), JoinType::LEFT));
    EXPECT_TRUE(LogicalPlanHasJoinType(opt.get(), JoinType::INNER));
    EXPECT_TRUE(stats.rewrite_converged);
  }
}

TEST(OptimizerContextRewriteLoopTest,
     RewriteLoopIdempotencyAcrossExpressionCastConstantProjectionsAndWindows) {
  auto dir = FreshTestDir("rocksql_opt_ctx_idempotency");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok());
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE a (id INT PRIMARY KEY, k INT, k8 BIGINT)");
  ExecOk(*sess, "CREATE TABLE b (id INT PRIMARY KEY, k INT)");
  ExecOk(*sess, "CREATE TABLE c (id INT PRIMARY KEY, k INT)");

  // C1 regression suite: none of these queries may duplicate conjuncts or fail
  // to converge across Stage 2 rewrite iterations.
  const std::vector<std::string> queries = {
      // Expression projection `k + 1 AS k1` inside derived table under EC:
      "SELECT a.id, s.id FROM a INNER JOIN "
      "  (SELECT id, k + 1 AS k1 FROM b) s ON a.k = s.k1 "
      "WHERE a.k = 10",

      // Constant projection `5 AS c` inside derived table under EC:
      "SELECT a.id, s.id FROM a INNER JOIN "
      "  (SELECT id, 5 AS c FROM b) s ON a.k = s.c "
      "WHERE a.k = 5",

      // Cast projection `CAST(k AS BIGINT) AS k8` inside derived table under EC:
      "SELECT a.id, s.id FROM a INNER JOIN "
      "  (SELECT id, CAST(k AS BIGINT) AS k8 FROM b) s ON a.k8 = s.k8 "
      "WHERE a.k8 = 42",

      // Non-partition-key predicate over LogicalWindow inside LEFT JOIN inner:
      "SELECT a.id, s.rn FROM a LEFT JOIN "
      "  (SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM b) s "
      "  ON a.id = s.id "
      "WHERE a.id = 7",

      // Outer join over multi-table inner join (`ProcessOuterOrSemiJoin`):
      "SELECT a.id, b.id, c.id FROM a LEFT JOIN "
      "  (b INNER JOIN c ON b.k = c.k) ON a.k = b.k "
      "WHERE a.k = 10",
  };

  for (const std::string& sql : queries) {
    OptimizerStats stats_2{};
    OptimizerContext ctx_2;
    ctx_2.catalog = db->catalog()->View();
    ctx_2.config.max_rewrite_iterations = 4;
    ctx_2.stats = &stats_2;
    auto opt_default = OptimizeSql(*db, sql, ctx_2);
    ASSERT_NE(opt_default, nullptr) << "SQL: " << sql;
    EXPECT_TRUE(stats_2.rewrite_converged) << "Failed to converge: " << sql;
    EXPECT_LE(stats_2.rewrite_iterations, 3u) << "SQL: " << sql;

    // Running with higher iteration budget must produce identical conjunct
    // count (zero predicate accumulation across rounds).
    OptimizerStats stats_8{};
    OptimizerContext ctx_8;
    ctx_8.catalog = db->catalog()->View();
    ctx_8.config.max_rewrite_iterations = 8;
    ctx_8.stats = &stats_8;
    auto opt_8 = OptimizeSql(*db, sql, ctx_8);
    EXPECT_TRUE(stats_8.rewrite_converged) << "SQL: " << sql;
    EXPECT_EQ(CountTotalFilterConjuncts(opt_default.get()),
              CountTotalFilterConjuncts(opt_8.get()))
        << "Conjunct duplication detected on SQL: " << sql;
  }
}

TEST(ReviewFindingsRegressionSuite,
     DisableSeqScanEnforcedInLogicalCostModelAndMergeJoinProbing) {
  auto dir = FreshTestDir("rocksql_opt_review_seqscan_join");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok());
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE a (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE TABLE b (id INT PRIMARY KEY, k INT, pad TEXT)");
  ExecOk(*sess, "CREATE INDEX idx_a_k ON a(k)");
  ExecOk(*sess, "CREATE INDEX idx_b_k ON b(k)");
  ExecOk(*sess,
         "INSERT INTO a SELECT g, g % 50, 'a_' || g::TEXT "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess,
         "INSERT INTO b SELECT g, g % 50, 'b_' || g::TEXT "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess, "ANALYZE a");
  ExecOk(*sess, "ANALYZE b");

  // 1. `CostModel::EstimateLogicalPlan(LogicalGet, ctx)` adds `disable_cost`
  //    when `enable_seqscan == false`, while `PhysicalPlanNode::estimated_cost`
  //    remains unpenalized for clean `EXPLAIN` output.
  {
    auto tbl_a_res = db->catalog()->GetTable("public", "a");
    ASSERT_TRUE(tbl_a_res.ok());
    LogicalGet get_a(tbl_a_res.value(), {0, 1, 2},
                     {{"id", LogicalType{TypeId::INT4}},
                      {"k", LogicalType{TypeId::INT4}},
                      {"pad", LogicalType{TypeId::TEXT}}});

    OptimizerContext ctx_on;
    ctx_on.catalog = db->catalog()->View();
    OptimizerContext ctx_off = ctx_on;
    ctx_off.config.toggles.enable_seqscan = false;

    const CostEstimate est_on = CostModel::EstimateLogicalPlan(get_a, ctx_on);
    const CostEstimate est_off = CostModel::EstimateLogicalPlan(get_a, ctx_off);
    EXPECT_DOUBLE_EQ(est_off.cost,
                     est_on.cost + ctx_off.config.cost.disable_cost);

    auto phys_off = Planner::CreatePhysicalPlan(get_a, ctx_off);
    ASSERT_TRUE(phys_off.ok());
    EXPECT_LT(phys_off.value()->estimated_cost,
              ctx_off.config.cost.disable_cost * 0.5);
  }

  // 2. Secondary-index equi-join with `enable_seqscan = off, enable_inlj = off`
  //    must choose `MergeJoin(IndexScan(idx_a_k), IndexScan(idx_b_k))` rather
  //    than `HashJoin(SeqScan, SeqScan)`.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_seqscan = false;
    ctx.config.toggles.enable_inlj = false;
    const std::string plan = ExplainSqlWithCtx(
        *db, "SELECT a.pad, b.pad FROM a INNER JOIN b ON a.k = b.k", ctx);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_a_k"), std::string::npos) << plan;
    EXPECT_NE(plan.find("idx_b_k"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("SeqScan"), std::string::npos) << plan;
  }

  // 3. PK equi-join with `enable_seqscan = off, enable_inlj = off` must probe
  //    PK `IndexScan`s for `MergeJoin` rather than reusing PK-ordered `SeqScan`.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_seqscan = false;
    ctx.config.toggles.enable_inlj = false;
    const std::string plan = ExplainSqlWithCtx(
        *db, "SELECT a.pad, b.pad FROM a INNER JOIN b ON a.id = b.id", ctx);
    EXPECT_NE(plan.find("MergeJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("IndexScan"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("SeqScan"), std::string::npos) << plan;
  }

  // 4. Null-safe (`IS NOT DISTINCT FROM`) equi-join baseline with
  //    `enable_hashjoin = off` must NOT use `MergeJoin` fallback pricing.
  {
    OptimizerConfig opt_cfg;
    opt_cfg.toggles.enable_hashjoin = false;
    const CostEstimate l_est{500.0, 500.0};
    const CostEstimate r_est{500.0, 500.0};
    const LogicalColumnStatMap empty_stats;

    const CostEstimate eq_base = CostModel::EstimateLogicalJoinBaseline(
        JoinType::INNER, l_est, r_est, nullptr, empty_stats, /*has_equi=*/true,
        opt_cfg, /*has_null_safe_equi=*/false);
    const CostEstimate ns_base = CostModel::EstimateLogicalJoinBaseline(
        JoinType::INNER, l_est, r_est, nullptr, empty_stats, /*has_equi=*/true,
        opt_cfg, /*has_null_safe_equi=*/true);
    const CostEstimate nlj_direct = CostModel::EstimateLogicalJoinStep(
        JoinType::INNER, l_est, r_est, nullptr, empty_stats,
        /*is_hash_join=*/false, opt_cfg.cost);

    // Regular `=` picks cheaper `MergeJoin`, whereas `IS NOT DISTINCT FROM`
    // disqualifies `MergeJoin` and matches `NLJ` pricing.
    EXPECT_LT(eq_base.cost, nlj_direct.cost);
    EXPECT_DOUBLE_EQ(ns_base.cost, nlj_direct.cost);
  }
}

TEST(OptimizerContextRewriteLoopTest, LogicalPlanVisitorAndSharedHelpers) {
  std::vector<ColumnSchema> schema{
      ColumnSchema{"a", LogicalType{TypeId::INT4}},
      ColumnSchema{"b", LogicalType{TypeId::TEXT}},
  };
  const auto types = ExtractSchemaTypes(schema);
  ASSERT_EQ(types.size(), 2u);
  EXPECT_EQ(types[0].id, TypeId::INT4);
  EXPECT_EQ(types[1].id, TypeId::TEXT);

  auto vals = std::make_unique<LogicalValues>(
      schema, std::vector<std::vector<std::unique_ptr<BoundExpr>>>{});
  auto filt = std::make_unique<LogicalFilter>(
      std::make_unique<BoundConstantExpr>(Value::MakeBool(true)),
      std::move(vals));
  auto lim = std::make_unique<LogicalLimit>(
      std::make_unique<BoundConstantExpr>(Value::MakeInt8(5)), nullptr,
      std::move(filt));

  std::vector<LogicalPlanKind> preorder;
  VisitLogicalPlan(
      *lim, [&](const LogicalPlanNode& n) { preorder.push_back(n.kind); });
  ASSERT_EQ(preorder.size(), 3u);
  EXPECT_EQ(preorder[0], LogicalPlanKind::LIMIT);
  EXPECT_EQ(preorder[1], LogicalPlanKind::FILTER);
  EXPECT_EQ(preorder[2], LogicalPlanKind::VALUES);

  EXPECT_TRUE(AnyLogicalPlanNode(*lim, [](const LogicalPlanNode& n) {
    return n.kind == LogicalPlanKind::VALUES;
  }));
  EXPECT_FALSE(AnyLogicalPlanNode(*lim, [](const LogicalPlanNode& n) {
    return n.kind == LogicalPlanKind::JOIN;
  }));

  std::vector<LogicalPlanKind> postorder;
  auto transformed = TransformLogicalPlanBottomUp(
      std::move(lim), [&](std::unique_ptr<LogicalPlanNode> n) {
        postorder.push_back(n->kind);
        return n;
      });
  ASSERT_NE(transformed, nullptr);
  ASSERT_EQ(postorder.size(), 3u);
  EXPECT_EQ(postorder[0], LogicalPlanKind::VALUES);
  EXPECT_EQ(postorder[1], LogicalPlanKind::FILTER);
  EXPECT_EQ(postorder[2], LogicalPlanKind::LIMIT);
}

TEST(OptimizerContextRewriteLoopTest,
     PreJoinOrderLargeInPreservesSiblingPkIndexAndReordersGlobally) {
  auto dir = FreshTestDir("rocksql_pre_join_large_in");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok());
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t_in (id INT PRIMARY KEY, u INT, pad TEXT)");
  ExecOk(*sess, "CREATE TABLE t_dim (k INT PRIMARY KEY, label TEXT)");
  ExecOk(*sess,
         "INSERT INTO t_in SELECT g, g % 500, 'pad_' || g::TEXT "
         "FROM generate_series(1, 500) AS g");
  ExecOk(*sess,
         "INSERT INTO t_dim SELECT g, 'dim_' || g::TEXT "
         "FROM generate_series(1, 500) AS g");
  ExecOk(*sess, "ANALYZE t_in");
  ExecOk(*sess, "ANALYZE t_dim");

  std::string in_list;
  for (int i = 1; i <= 80; ++i) {
    if (i > 1)
      in_list += ", ";
    in_list += std::to_string(i);
  }

  OptimizerContext ctx;
  ctx.catalog = db->catalog()->View();

  // 1. Sibling PK predicate written AFTER an unindexed large `IN` MUST flush
  //    below the inserted `SEMI` join onto `LogicalGet` so `PhysicalOptimizer`
  //    still picks a PK `IndexScan` alongside the hash `SEMI` join.
  {
    const std::string sql =
        "SELECT id, pad FROM t_in WHERE u IN (" + in_list + ") AND id = 5";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_TRUE(LogicalPlanHasJoinType(opt.get(), JoinType::SEMI));

    const std::string exp = ExplainSqlWithCtx(*db, sql, ctx);
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;

    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value()[0].rows.size(), 1u);
    EXPECT_EQ(res.value()[0].rows[0][0].GetInt4(), 5);
  }

  // 2. Indexed column `IN` list (`<= 1024` branches) MUST NOT be prematurely
  //    rewritten to a `SEMI` join; `PhysicalOptimizer` absorbs it into a
  //    multi-range PK `IndexScan`.
  {
    const std::string sql =
        "SELECT id, pad FROM t_in WHERE id IN (" + in_list + ")";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_FALSE(LogicalPlanHasJoinType(opt.get(), JoinType::SEMI));
    const std::string exp = ExplainSqlWithCtx(*db, sql, ctx);
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
  }

  // 3. Multi-table join + unindexed large `IN` rewrites to a `SEMI` join
  //    before `ReorderJoinsInPlan` and executes with exact results.
  {
    const std::string sql =
        "SELECT t_in.id, t_dim.label "
        "FROM t_in JOIN t_dim ON t_in.id = t_dim.k "
        "WHERE t_in.u IN (" +
        in_list + ")";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_TRUE(LogicalPlanHasJoinType(opt.get(), JoinType::SEMI));

    auto res = sess->Execute(sql);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value()[0].rows.size(), 80u);
  }

  // 4. Composite index `(a, b)`: natural-order `WHERE a = 1 AND b IN (1..80)`
  //    MUST preserve the composite multi-range `IndexScan` (NOT move `a = 1`
  //    away before checking `CanIndexAbsorbInList` and wrongly emit a `SEMI`
  //    join!).
  ExecOk(*sess,
         "CREATE TABLE t_comp (a INT, b INT, pad TEXT, PRIMARY KEY (a, b))");
  ExecOk(*sess,
         "INSERT INTO t_comp SELECT (g % 5) + 1, g, 'c_' || g::TEXT "
         "FROM generate_series(1, 500) AS g");
  ExecOk(*sess, "ANALYZE t_comp");
  {
    const std::string sql =
        "SELECT a, b, pad FROM t_comp WHERE a = 1 AND b IN (" + in_list + ")";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_FALSE(LogicalPlanHasJoinType(opt.get(), JoinType::SEMI));
    const std::string exp = ExplainSqlWithCtx(*db, sql, ctx);
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
  }

  // 5. Oversized indexed `IN` list (`1100 > kMaxIndexOrBranches = 1024`) MUST
  //    rewrite to a hash `SEMI` join because index selection rejects
  //    multi-range `OR` chains exceeding 1024 raw disjuncts.
  {
    std::string huge_in;
    for (int i = 1; i <= 1100; ++i) {
      if (i > 1)
        huge_in += ", ";
      huge_in += std::to_string(i);
    }
    const std::string sql = "SELECT id FROM t_in WHERE id IN (" + huge_in + ")";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_TRUE(LogicalPlanHasJoinType(opt.get(), JoinType::SEMI));
  }

  // 6. Sort-elimination guard: `WHERE u IN (1..80) ORDER BY id LIMIT 10` on
  //    PK-ordered `t_in` MUST NOT wrap `LogicalGet` in a `SEMI` join (which
  //    would destroy PK order and force an explicit `Sort`).
  {
    const std::string sql = "SELECT id, pad FROM t_in WHERE u IN (" + in_list +
                            ") ORDER BY id LIMIT 10";
    auto opt = OptimizeSql(*db, sql, ctx);
    ASSERT_NE(opt, nullptr);
    EXPECT_FALSE(LogicalPlanHasJoinType(opt.get(), JoinType::SEMI));

    const std::string exp = ExplainSqlWithCtx(*db, sql, ctx);
    EXPECT_EQ(exp.find("Sort"), std::string::npos) << exp;
  }

  // 7. Dirty-flag soundness in `PushDownPredicatesInPlan`: swapping equal
  //    counts of `WHERE` (`t_in.id = t_dim.k`) and `ON` (`1 = 1`) conjuncts on
  //    an `INNER JOIN` MUST report `changed == true`.
  {
    const std::string sql =
        "SELECT t_in.id FROM t_in INNER JOIN t_dim ON (1 = 1) "
        "WHERE t_in.id = t_dim.k";
    auto parsed = Parser::Parse(sql);
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(logical.ok()) << logical.status().message();

    bool changed = false;
    auto pushed =
        PushDownPredicatesInPlan(std::move(logical).value(), &changed);
    ASSERT_NE(pushed, nullptr);
    EXPECT_TRUE(changed);
  }
}

TEST(OptimizerContextRewriteLoopTest,
     InljCostDistinguishesBkaPointLookupFromRangeSeek) {
  const CostParameters def;
  EXPECT_DOUBLE_EQ(def.inlj_probe_setup_cost, 10.0);
  EXPECT_DOUBLE_EQ(def.inlj_range_probe_setup_cost, 30.0);

  const CostEstimate outer{10.0, 20.0, 2.0};
  const double per_probe = 4.0;
  const double out_rows = 40.0;
  const double width_180 = 180.0;
  const double wf_180 = CostModel::WidthFactor(width_180, def);

  // Regime 2: Full-key BKA point lookup (`is_bka_point_lookup = true`,
  // `inner_no_extra_lookup = true`) preserves exact baseline cost.
  const double bka_cost = CostModel::EstimateInljCost(
      outer, per_probe, /*inner_no_extra_lookup=*/true,
      /*inner_range_count=*/1, out_rows, /*has_residual_filter=*/false, def,
      width_180, width_180, /*is_bka_point_lookup=*/true);
  EXPECT_DOUBLE_EQ(bka_cost,
                   outer.cost + outer.rows * (10.0 + per_probe * 1.2 * wf_180) +
                       out_rows * 0.2);

  // Default 9-arg call stays bit-identical to `is_bka_point_lookup = true`.
  EXPECT_DOUBLE_EQ(
      CostModel::EstimateInljCost(
          outer, per_probe, /*inner_no_extra_lookup=*/true,
          /*inner_range_count=*/1, out_rows, /*has_residual_filter=*/false, def,
          width_180, width_180),
      bka_cost);

  // Regime 3: Non-BKA clustered-PK prefix or covering secondary-index range
  // seek (`is_bka_point_lookup = false`, `inner_no_extra_lookup = true`)
  // charges `inlj_range_probe_setup_cost` (30.0) + 1st-row random SST block
  // cost (`random_page_cost * WF`) + contiguous rows (`index_covering_row_cost
  // * WF`), yielding ~44.52 per probe on ~180 B rows with per_probe = 4.0.
  const double range_cost = CostModel::EstimateInljCost(
      outer, per_probe, /*inner_no_extra_lookup=*/true,
      /*inner_range_count=*/1, out_rows, /*has_residual_filter=*/false, def,
      width_180, width_180, /*is_bka_point_lookup=*/false);
  const double expected_range_per_probe =
      def.inlj_range_probe_setup_cost + 1.0 * def.random_page_cost * wf_180 +
      (per_probe - 1.0) * def.index_covering_row_cost * wf_180;
  EXPECT_DOUBLE_EQ(
      range_cost,
      outer.cost + outer.rows * expected_range_per_probe + out_rows * 0.2);
  EXPECT_NEAR(expected_range_per_probe, 44.52, 0.05);

  // Regime 1: Non-covering secondary index lookup (`inner_no_extra_lookup =
  // false`) charges random PK lookup per matched row plus range setup when
  // `!is_bka_point_lookup`.
  const double non_covering_cost = CostModel::EstimateInljCost(
      outer, per_probe, /*inner_no_extra_lookup=*/false,
      /*inner_range_count=*/1, out_rows, /*has_residual_filter=*/false, def,
      width_180, 64.0, /*is_bka_point_lookup=*/false);
  EXPECT_DOUBLE_EQ(
      non_covering_cost,
      outer.cost +
          outer.rows * (def.inlj_range_probe_setup_cost +
                        per_probe * def.random_page_cost * wf_180) +
          out_rows * 0.2);

  // Verify `CostModel::IsInljBkaPointLookup` on composite PK and unique
  // secondary index specs (full-key point vs prefix/range).
  TableCatalogEntry tbl;
  tbl.table_id = 1;
  tbl.table_name = "lineitem";
  tbl.has_hidden_rowid = false;
  tbl.columns = {
      ColumnDef(0, "l_orderkey", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "l_linenumber", LogicalType{TypeId::INT4}, false),
      ColumnDef(2, "l_sku", LogicalType{TypeId::INT4}, false),
  };
  tbl.pk_col_indices = {0, 1};

  IndexCatalogEntry uniq_idx;
  uniq_idx.index_id = 10;
  uniq_idx.index_name = "idx_uniq_sku";
  uniq_idx.is_unique = true;
  uniq_idx.key_columns = {IndexColumnDef{0, false}, IndexColumnDef{2, false}};
  tbl.indexes.push_back(uniq_idx);

  auto make_col = [](uint32_t col_idx) {
    return std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, col_idx},
                                                LogicalType{TypeId::INT4}, "k");
  };

  // Full composite PK (2 eq keys, is_point_lookup = true) -> BKA point lookup.
  {
    IndexScanSpec spec;
    IndexScanRange rng;
    rng.is_point_lookup = true;
    rng.eq_prefix_exprs.push_back(make_col(0));
    rng.eq_prefix_exprs.push_back(make_col(1));
    spec.ranges.push_back(std::move(rng));
    EXPECT_TRUE(CostModel::IsInljBkaPointLookup(tbl, spec));
  }
  // Composite PK prefix (1 eq key < 2) -> NOT BKA point lookup.
  {
    IndexScanSpec spec;
    IndexScanRange rng;
    rng.is_point_lookup = false;
    rng.eq_prefix_exprs.push_back(make_col(0));
    spec.ranges.push_back(std::move(rng));
    EXPECT_FALSE(CostModel::IsInljBkaPointLookup(tbl, spec));
  }
  // Full unique secondary index -> BKA point lookup.
  {
    IndexScanSpec spec;
    spec.index = uniq_idx;
    IndexScanRange rng;
    rng.is_point_lookup = true;
    rng.eq_prefix_exprs.push_back(make_col(0));
    rng.eq_prefix_exprs.push_back(make_col(2));
    spec.ranges.push_back(std::move(rng));
    EXPECT_TRUE(CostModel::IsInljBkaPointLookup(tbl, spec));
  }
  // Unique secondary index prefix -> NOT BKA point lookup.
  {
    IndexScanSpec spec;
    spec.index = uniq_idx;
    IndexScanRange rng;
    rng.is_point_lookup = false;
    rng.eq_prefix_exprs.push_back(make_col(0));
    spec.ranges.push_back(std::move(rng));
    EXPECT_FALSE(CostModel::IsInljBkaPointLookup(tbl, spec));
  }
}

}  // namespace
