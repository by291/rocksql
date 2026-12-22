// =============================================================================
// Unit tests for RockSQL logical & physical optimizer:
//   - Outer join predicate pushdown soundness (INNER/CROSS/LEFT/RIGHT/FULL)
//   - Constant folding & boolean simplification (short-circuiting, identity laws)
//   - Stats-aware CBO access-path costing (SeqScan vs IndexScan, covering vs
//     non-covering, PK point lookup, range interpolation, fallback)
//   - Subset DP join ordering (2..8 relations, greedy > 8, outer barriers)
//   - Multi-table column pruning & col_idx remapping
//   - SELECT lowering (Join -> Filter -> HashAgg -> Having -> Projection ->
//     Distinct -> Sort -> Limit), PhysicalHashJoin build/probe flipping, and
//     EXPLAIN cost + OperatorTelemetry formatting
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "optimizer/physical/physical_lowering_helpers.hpp"
#include "optimizer/physical/physical_optimizer_internal.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

const PhysicalPlanNode* FindNodeKind(const PhysicalPlanNode* node,
                                     PhysicalPlanKind kind) {
  if (node == nullptr) {
    return nullptr;
  }
  if (node->kind == kind) {
    return node;
  }
  for (const auto& child : node->children) {
    if (const auto* found = FindNodeKind(child.get(), kind)) {
      return found;
    }
  }
  return nullptr;
}

void CollectNodesKind(const PhysicalPlanNode* node, PhysicalPlanKind kind,
                      std::vector<const PhysicalPlanNode*>* out) {
  if (node == nullptr) {
    return;
  }
  if (node->kind == kind) {
    out->push_back(node);
  }
  for (const auto& child : node->children) {
    CollectNodesKind(child.get(), kind, out);
  }
}

}  // namespace

TEST(OptimizerTest, OuterJoinPushdownSoundnessAndCboAccessPathAndJoinOrdering) {
  auto tmp = FreshTestDir("rocksql_m3_opt_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE big (id INT PRIMARY KEY, grp INT, flag INT)")
          .ok());
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_flag ON big (flag)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE small (id INT PRIMARY KEY, big_id INT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE tiny (id INT PRIMARY KEY, small_id INT)").ok());

  // Populate synthetic TableStats directly: big=10000 (flag has ndv=2 -> 50%
  // selectivity, id has ndv=10000 -> 0.01% selectivity), small=100, tiny=5.
  auto big_t = db->catalog()->GetTable("public", "big").value();
  auto small_t = db->catalog()->GetTable("public", "small").value();
  auto tiny_t = db->catalog()->GetTable("public", "tiny").value();
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = big_t->table_id,
              .row_count = 10000,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 10000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10000)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 100,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(100)},
                               ColumnStats{.col_id = 2,
                                           .null_frac = 0.0,
                                           .ndv = 2,
                                           .min_val = Value::MakeInt4(0),
                                           .max_val = Value::MakeInt4(1)}}})
          .ok());
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = small_t->table_id,
              .row_count = 100,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 100,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(100)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 100,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(100)}}})
          .ok());
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = tiny_t->table_id,
              .row_count = 5,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 5,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(5)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 5,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(5)}}})
          .ok());

  auto plan_str = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();
    return Planner::FormatExplain(*phys);
  };

  // non-covering 50% filter picks SeqScan; selective PK filter
  // picks IndexScan.
  EXPECT_NE(plan_str("SELECT grp FROM big WHERE flag = 1").find("SeqScan"),
            std::string::npos);
  EXPECT_NE(plan_str("SELECT grp FROM big WHERE id = 42").find("IndexScan"),
            std::string::npos);

  // 3-table selective PK chain chooses IndexNestedLoopJoin
  // driving from `tiny` -> `small` -> `big`.
  std::string j_exp = plan_str(
      "SELECT big.id FROM big, small, tiny "
      "WHERE big.id = small.big_id AND small.id = tiny.small_id");
  EXPECT_NE(j_exp.find("IndexNestedLoopJoin"), std::string::npos) << j_exp;

  // `WHERE small.id IS NULL` above LEFT JOIN MUST stay above
  // Join (NOT pushed into small).
  std::string lj_exp = plan_str(
      "SELECT big.id FROM big LEFT JOIN small ON big.id = small.big_id "
      "WHERE small.id IS NULL");
  EXPECT_LT(lj_exp.find("Filter"), lj_exp.find("HashJoin"));

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, JoinPushdownAcrossAllJoinTypesAndCrossUpgrade) {
  auto tmp = FreshTestDir("rocksql_m3_join_pushdown_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE a (id INT PRIMARY KEY, av INT, note TEXT)")
          .ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE b (id INT PRIMARY KEY, aid INT, bv INT)").ok());

  auto plan_phys = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    return Planner::CreatePhysicalPlan(*log, opt_ctx).value();
  };

  // 1. Comma / CROSS JOIN + equi predicate upgrades to HashJoin [INNER] with
  //    single-side filters pushed into each table scan.
  {
    auto p = plan_phys(
        "SELECT a.id, b.bv FROM a, b "
        "WHERE a.id = b.aid AND a.av > 10 AND b.bv < 5");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::HASH_JOIN);
    const auto* hj =
        static_cast<const PhysicalHashJoinNode*>(p->children[0].get());
    EXPECT_EQ(hj->join_type, JoinType::INNER);
    EXPECT_EQ(hj->build_keys.size(), 1u);
    EXPECT_EQ(hj->probe_keys.size(), 1u);
    EXPECT_EQ(hj->residual_condition, nullptr);
    // Both single-side filters pushed below the join.
    EXPECT_EQ(hj->children[0]->kind, PhysicalPlanKind::FILTER);
    EXPECT_EQ(hj->children[1]->kind, PhysicalPlanKind::FILTER);
  }

  // 2. LEFT JOIN: left-only WHERE pushes into left; right-only & cross-side
  //    WHERE stay ABOVE join; right-only ON pushes into right.
  {
    auto p = plan_phys(
        "SELECT a.id FROM a LEFT JOIN b "
        "ON a.id = b.aid AND b.bv = 7 "
        "WHERE a.av = 1 AND (b.id IS NULL OR a.av = b.bv)");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    const auto* hj = static_cast<const PhysicalHashJoinNode*>(
        p->children[0]->children[0].get());
    ASSERT_EQ(hj->kind, PhysicalPlanKind::HASH_JOIN);
    EXPECT_EQ(hj->join_type, JoinType::LEFT);
    // Both left (`a.av = 1` from WHERE) and right (`b.bv = 7` from ON) have
    // pushed Filters beneath the join.
    EXPECT_EQ(hj->children[0]->kind, PhysicalPlanKind::FILTER);
    EXPECT_EQ(hj->children[1]->kind, PhysicalPlanKind::FILTER);
  }

  // 3. RIGHT JOIN: right-only WHERE pushes into right; left-only WHERE stays
  //    ABOVE join; left-only ON (`a.av = 3`) attaches to inner `a` (via INLJ
  //    `inner_residual_filter` after flipping `RIGHT` -> `LEFT` INLJ on `a`'s
  //    PK `id = b.aid`).
  {
    auto p = plan_phys(
        "SELECT b.id FROM a RIGHT JOIN b "
        "ON a.id = b.aid AND a.av = 3 "
        "WHERE b.bv = 9 AND a.id IS NULL");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    const auto* inlj = static_cast<const PhysicalIndexNestedLoopJoinNode*>(
        p->children[0]->children[0].get());
    ASSERT_EQ(inlj->kind, PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN);
    EXPECT_EQ(inlj->join_type, JoinType::LEFT);
    EXPECT_FALSE(inlj->output_outer_first);
    EXPECT_EQ(inlj->children[0]->kind, PhysicalPlanKind::FILTER);
    EXPECT_EQ(inlj->children[1]->kind, PhysicalPlanKind::INDEX_SCAN);
    EXPECT_NE(inlj->inner_residual_filter, nullptr);
  }

  // 4. Non-simplifiable FULL JOIN (non-null-rejecting WHERE predicates):
  //    ALL WHERE predicates stay ABOVE join; ALL ON predicates stay in join
  //    condition (neither child gets a pushed Filter).
  {
    auto p = plan_phys(
        "SELECT a.id, b.id FROM a FULL OUTER JOIN b "
        "ON a.id = b.aid AND a.av = 1 AND b.bv = 2 "
        "WHERE COALESCE(a.av, 3) = 3 AND COALESCE(b.bv, 4) = 4");
    ASSERT_EQ(p->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(p->children[0]->kind, PhysicalPlanKind::FILTER);
    const auto* hj = static_cast<const PhysicalHashJoinNode*>(
        p->children[0]->children[0].get());
    ASSERT_EQ(hj->kind, PhysicalPlanKind::HASH_JOIN);
    EXPECT_EQ(hj->join_type, JoinType::FULL);
    EXPECT_NE(hj->residual_condition, nullptr);
    EXPECT_EQ(hj->children[0]->kind, PhysicalPlanKind::SEQ_SCAN);
    EXPECT_EQ(hj->children[1]->kind, PhysicalPlanKind::SEQ_SCAN);
  }

  // 5. Pure CROSS and non-range non-equi joins lower to
  //    PhysicalNestedLoopJoinNode; ordered inequality joins (`<`) lower to
  //    PhysicalRangeJoinNode.
  {
    auto p_cross = plan_phys("SELECT a.id, b.id FROM a CROSS JOIN b");
    EXPECT_EQ(p_cross->children[0]->kind, PhysicalPlanKind::NESTED_LOOP_JOIN);

    auto p_neq = plan_phys("SELECT a.id, b.id FROM a JOIN b ON a.av <> b.bv");
    ASSERT_EQ(p_neq->children[0]->kind, PhysicalPlanKind::NESTED_LOOP_JOIN);
    const auto* nlj = static_cast<const PhysicalNestedLoopJoinNode*>(
        p_neq->children[0].get());
    EXPECT_EQ(nlj->join_type, JoinType::INNER);
    EXPECT_NE(nlj->condition, nullptr);

    auto p_lt = plan_phys("SELECT a.id, b.id FROM a JOIN b ON a.av < b.bv");
    ASSERT_EQ(p_lt->children[0]->kind, PhysicalPlanKind::RANGE_JOIN);
    const auto* rj =
        static_cast<const PhysicalRangeJoinNode*>(p_lt->children[0].get());
    EXPECT_EQ(rj->join_type, JoinType::INNER);
    EXPECT_EQ(rj->mode, RangeJoinMode::SINGLE_INEQ);
  }

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest,
     DpJoinOrderingPicksOptimalBuildSideAndGreedyHandlesTenTables) {
  auto tmp = FreshTestDir("rocksql_m3_dp_join_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE big (id INT PRIMARY KEY, k INT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE med (id INT PRIMARY KEY, bk INT, k INT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE small (id INT PRIMARY KEY, mk INT)").ok());

  auto big_t = db->catalog()->GetTable("public", "big").value();
  auto med_t = db->catalog()->GetTable("public", "med").value();
  auto small_t = db->catalog()->GetTable("public", "small").value();
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = big_t->table_id,
              .row_count = 50000,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 50000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(50000)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 50000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(50000)}}})
          .ok());
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = med_t->table_id,
              .row_count = 500,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)},
                               ColumnStats{.col_id = 2,
                                           .null_frac = 0.0,
                                           .ndv = 500,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(500)}}})
          .ok());
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = small_t->table_id,
              .row_count = 10,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 10,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10)}}})
          .ok());

  // 1. Optimal join order for `big JOIN med JOIN small` must join `small` and
  //    `med` BEFORE `big`, and swap `build` to the smaller input at both joins!
  {
    auto stmts = Parser::Parse(
                     "SELECT big.id, small.id FROM big, med, small "
                     "WHERE big.k = med.bk AND med.k = small.mk")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();

    ASSERT_EQ(phys->kind, PhysicalPlanKind::PROJECTION);
    const auto* proj = static_cast<const PhysicalProjectionNode*>(phys.get());
    ASSERT_EQ(proj->schema.size(), 2u);
    EXPECT_EQ(proj->schema[0].name, "id");
    EXPECT_EQ(proj->schema[1].name, "id");

    ASSERT_EQ(proj->children[0]->kind, PhysicalPlanKind::HASH_JOIN);
    const auto* top_hj =
        static_cast<const PhysicalHashJoinNode*>(proj->children[0].get());
    // Build side (children[0]) is the smaller (med JOIN small) ~ 10 rows;
    // Probe side (children[1]) is big (50000 rows).
    EXPECT_LT(top_hj->children[0]->estimated_rows,
              top_hj->children[1]->estimated_rows);
    ASSERT_EQ(top_hj->children[0]->kind, PhysicalPlanKind::HASH_JOIN);
    ASSERT_EQ(top_hj->children[1]->kind, PhysicalPlanKind::SEQ_SCAN);
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(top_hj->children[1].get())
                  ->table->table_name,
              "big");

    // Inside inner join (med JOIN small), `small` (10) builds on `med` (500).
    const auto* low_hj =
        static_cast<const PhysicalHashJoinNode*>(top_hj->children[0].get());
    EXPECT_LE(low_hj->children[0]->estimated_rows,
              low_hj->children[1]->estimated_rows);
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(low_hj->children[0].get())
                  ->table->table_name,
              "small");
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(low_hj->children[1].get())
                  ->table->table_name,
              "med");

    // Verify column pruning shrunk each scan to only the referenced columns.
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(top_hj->children[1].get())
                  ->projected_col_indices,
              (std::vector<uint32_t>{0, 1}));  // big.id, big.k
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(low_hj->children[0].get())
                  ->projected_col_indices,
              (std::vector<uint32_t>{0, 1}));  // small.id, small.mk
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(low_hj->children[1].get())
                  ->projected_col_indices,
              (std::vector<uint32_t>{1, 2}));  // med.bk, med.k (med.id pruned!)

    // Verify top projection references valid remapped indices matching schema.
    for (const auto& e : proj->expressions) {
      ASSERT_EQ(e->kind, PhysicalExprKind::COLUMN_REF);
      const auto& ref = static_cast<const PhysicalColumnRefExpr&>(*e);
      ASSERT_LT(ref.col_idx, top_hj->schema.size());
    }
  }

  // 2. Build-side flip on LEFT JOIN: big (50000) LEFT JOIN small (10) flips to
  //    RIGHT JOIN with `small` on build (`children[0]`), `output_build_first == false`.
  {
    auto stmts = Parser::Parse(
                     "SELECT big.id, small.id FROM big LEFT JOIN small ON "
                     "big.k = small.mk")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();

    const auto* hj = static_cast<const PhysicalHashJoinNode*>(
        FindNodeKind(phys.get(), PhysicalPlanKind::HASH_JOIN));
    ASSERT_NE(hj, nullptr);
    EXPECT_EQ(hj->join_type, JoinType::RIGHT);
    EXPECT_FALSE(hj->output_build_first);
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(hj->children[0].get())
                  ->table->table_name,
              "small");
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(hj->children[1].get())
                  ->table->table_name,
              "big");
    // Output schema MUST remain big || small (`left || right`):
    // big(id, k) || small(id, mk) = 4 columns, and top Projection picks [0, 2].
    ASSERT_EQ(hj->schema.size(), 4u);
    EXPECT_EQ(hj->schema[0].name, "id");
    EXPECT_EQ(hj->schema[1].name, "k");
    EXPECT_EQ(hj->schema[2].name, "id");
    EXPECT_EQ(hj->schema[3].name, "mk");
    ASSERT_EQ(phys->kind, PhysicalPlanKind::PROJECTION);
    const auto* proj = static_cast<const PhysicalProjectionNode*>(phys.get());
    ASSERT_EQ(proj->expressions.size(), 2u);
    EXPECT_EQ(
        static_cast<const PhysicalColumnRefExpr*>(proj->expressions[0].get())
            ->col_idx,
        0u);
    EXPECT_EQ(
        static_cast<const PhysicalColumnRefExpr*>(proj->expressions[1].get())
            ->col_idx,
        2u);
    ASSERT_EQ(hj->build_keys.size(), 1u);
    ASSERT_EQ(hj->probe_keys.size(), 1u);
    EXPECT_EQ(static_cast<const PhysicalColumnRefExpr*>(hj->build_keys[0].get())
                  ->col_idx,
              1u);  // small.mk
    EXPECT_EQ(static_cast<const PhysicalColumnRefExpr*>(hj->probe_keys[0].get())
                  ->col_idx,
              1u);  // big.k
  }

  // 2b. Outer join barrier: big LEFT JOIN (med JOIN small) must optimize
  //     `med JOIN small` independently without pulling across LEFT JOIN!
  {
    auto stmts =
        Parser::Parse(
            "SELECT big.id, small.id FROM big "
            "LEFT JOIN (med JOIN small ON med.k = small.mk) ON big.k = med.bk")
            .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();

    ASSERT_EQ(phys->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(phys->children[0]->kind, PhysicalPlanKind::HASH_JOIN);
    const auto* top_hj =
        static_cast<const PhysicalHashJoinNode*>(phys->children[0].get());
    // Right side (med JOIN small ~ 10 rows) is smaller than big (50000), so
    // top LEFT JOIN flips to RIGHT with (med JOIN small) on build (children[0]).
    EXPECT_EQ(top_hj->join_type, JoinType::RIGHT);
    EXPECT_FALSE(top_hj->output_build_first);
    ASSERT_EQ(top_hj->children[0]->kind, PhysicalPlanKind::HASH_JOIN);
    const auto* inner_hj =
        static_cast<const PhysicalHashJoinNode*>(top_hj->children[0].get());
    EXPECT_EQ(inner_hj->join_type, JoinType::INNER);
    EXPECT_EQ(
        static_cast<const PhysicalSeqScanNode*>(inner_hj->children[0].get())
            ->table->table_name,
        "small");
    EXPECT_EQ(
        static_cast<const PhysicalSeqScanNode*>(inner_hj->children[1].get())
            ->table->table_name,
        "med");
  }

  // 2c. Mixing inner join and cross-joined table (`big, med, small WHERE
  //     big.k = med.bk`): DP must track `is_connected` and form `(big JOIN
  //     med) CROSS small` (`NestedLoopJoin` on top, `HashJoin` below) rather
  //     than a premature `big JOIN (med CROSS small)`.
  for (const char* mix_sql : {
           "SELECT big.id, small.id FROM big, med, small WHERE big.k = med.bk",
           "SELECT big.id, small.id FROM small, big, med WHERE big.k = med.bk",
       }) {
    auto stmts = Parser::Parse(mix_sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();

    ASSERT_EQ(phys->kind, PhysicalPlanKind::PROJECTION) << mix_sql;
    ASSERT_EQ(phys->children[0]->kind, PhysicalPlanKind::NESTED_LOOP_JOIN)
        << mix_sql;
    const auto* nlj =
        static_cast<const PhysicalNestedLoopJoinNode*>(phys->children[0].get());
    EXPECT_EQ(nlj->join_type, JoinType::CROSS) << mix_sql;

    const PhysicalHashJoinNode* hj = nullptr;
    const PhysicalSeqScanNode* cross_scan = nullptr;
    for (const auto& ch : nlj->children) {
      if (ch->kind == PhysicalPlanKind::HASH_JOIN) {
        hj = static_cast<const PhysicalHashJoinNode*>(ch.get());
      } else if (ch->kind == PhysicalPlanKind::SEQ_SCAN) {
        cross_scan = static_cast<const PhysicalSeqScanNode*>(ch.get());
      }
    }
    ASSERT_NE(hj, nullptr) << mix_sql;
    ASSERT_NE(cross_scan, nullptr) << mix_sql;
    EXPECT_EQ(cross_scan->table->table_name, "small") << mix_sql;
    EXPECT_EQ(hj->join_type, JoinType::INNER) << mix_sql;
  }

  // 3. > 8 tables triggers greedy join ordering cleanly without exponential blowup.
  {
    for (int i = 0; i < 10; ++i) {
      std::string ddl = "CREATE TABLE t" + std::to_string(i) +
                        " (id INT PRIMARY KEY, nxt INT)";
      ASSERT_TRUE(s->Execute(ddl).ok());
      auto tbl =
          db->catalog()->GetTable("public", "t" + std::to_string(i)).value();
      uint64_t rc = static_cast<uint64_t>((10 - i) * 100);
      ASSERT_TRUE(
          db->catalog()
              ->UpdateTableStats(TableStats{
                  .table_id = tbl->table_id,
                  .row_count = rc,
                  .column_stats = {ColumnStats{.col_id = 0,
                                               .null_frac = 0.0,
                                               .ndv = rc,
                                               .min_val = Value::MakeInt4(1),
                                               .max_val = Value::MakeInt4(
                                                   static_cast<int32_t>(rc))},
                                   ColumnStats{.col_id = 1,
                                               .null_frac = 0.0,
                                               .ndv = rc,
                                               .min_val = Value::MakeInt4(1),
                                               .max_val = Value::MakeInt4(
                                                   static_cast<int32_t>(rc))}}})
              .ok());
    }

    auto stmts =
        Parser::Parse(
            "SELECT t0.id, t9.id "
            "FROM t0, t1, t2, t3, t4, t5, t6, t7, t8, t9 "
            "WHERE t0.nxt = t1.id AND t1.nxt = t2.id AND t2.nxt = t3.id "
            "  AND t3.nxt = t4.id AND t4.nxt = t5.id AND t5.nxt = t6.id "
            "  AND t6.nxt = t7.id AND t7.nxt = t8.id AND t8.nxt = t9.id")
            .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();

    std::vector<const PhysicalPlanNode*> joins;
    CollectNodesKind(phys.get(), PhysicalPlanKind::HASH_JOIN, &joins);
    EXPECT_EQ(joins.size(), 9u);
  }

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, StatsAccessPathRangeCostingAndBoolSimplification) {
  auto tmp = FreshTestDir("rocksql_m3_cost_bool_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE events (id INT PRIMARY KEY, score INT, tag TEXT)")
          .ok());
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_score ON events (score)").ok());

  auto ev_t = db->catalog()->GetTable("public", "events").value();
  ASSERT_TRUE(
      db->catalog()
          ->UpdateTableStats(TableStats{
              .table_id = ev_t->table_id,
              .row_count = 10000,
              .column_stats = {ColumnStats{.col_id = 0,
                                           .null_frac = 0.0,
                                           .ndv = 10000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(10000)},
                               ColumnStats{.col_id = 1,
                                           .null_frac = 0.0,
                                           .ndv = 1000,
                                           .min_val = Value::MakeInt4(1),
                                           .max_val = Value::MakeInt4(1000)},
                               ColumnStats{.col_id = 2,
                                           .null_frac = 0.1,
                                           .ndv = 50,
                                           .min_val = Value::MakeText("a"),
                                           .max_val = Value::MakeText("z")}}})
          .ok());

  auto plan_phys = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
    return Planner::CreatePhysicalPlan(*log, opt_ctx).value();
  };

  // 1. Wide 80% non-covering range (`score >= 1 AND score <= 800`, projecting
  //    `tag`) costs 8000*4 + 2 = 32002 > SeqScan 10000 -> picks SeqScan!
  {
    auto p =
        plan_phys("SELECT tag FROM events WHERE score >= 1 AND score <= 800");
    EXPECT_NE(FindNodeKind(p.get(), PhysicalPlanKind::SEQ_SCAN), nullptr);
    EXPECT_EQ(FindNodeKind(p.get(), PhysicalPlanKind::INDEX_SCAN), nullptr);
  }

  // 2. Narrow 1% range (`score >= 1 AND score <= 10`) costs 100*4 + 2 = 402
  //    < SeqScan 10000 -> picks IndexScan!
  {
    auto p =
        plan_phys("SELECT tag FROM events WHERE score >= 1 AND score <= 10");
    EXPECT_NE(FindNodeKind(p.get(), PhysicalPlanKind::INDEX_SCAN), nullptr);
  }

  // 2b. Covering range scan vs SeqScan:
  //     - With default 2-worker parallel SeqScan (`cost ≈ 6714`), a 40%
  //       covering range (`4000*1.2 + 2 = 4802`) picks covering IndexScan while
  //       an 80% covering range (`9602 > 6714`) picks parallel SeqScan.
  //     - With sequential SeqScan (`max_parallel_workers = 1`, `cost = 10000`),
  //       even the 80% covering range (`9602 < 10000`) picks covering IndexScan!
  {
    auto p40 =
        plan_phys("SELECT id FROM events WHERE score >= 1 AND score <= 400");
    const auto* idx40 = static_cast<const PhysicalIndexScanNode*>(
        FindNodeKind(p40.get(), PhysicalPlanKind::INDEX_SCAN));
    ASSERT_NE(idx40, nullptr);
    EXPECT_TRUE(idx40->spec.is_covering);

    auto stmts =
        Parser::Parse("SELECT id FROM events WHERE score >= 1 AND score <= 800")
            .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    OptimizerContext seq_ctx;
    seq_ctx.catalog = db->catalog()->View();
    seq_ctx.config.max_parallel_workers = 1;
    auto log80 = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), seq_ctx);
    auto p80 = Planner::CreatePhysicalPlan(*log80, seq_ctx).value();
    const auto* idx80 = static_cast<const PhysicalIndexScanNode*>(
        FindNodeKind(p80.get(), PhysicalPlanKind::INDEX_SCAN));
    ASSERT_NE(idx80, nullptr);
    EXPECT_TRUE(idx80->spec.is_covering);
  }

  // 2c. Without stats (`catalog == nullptr`), falls back cleanly to RBO.
  {
    auto stmts =
        Parser::Parse("SELECT tag FROM events WHERE score = 5").value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), OptimizerContext{});
    auto phys = Planner::CreatePhysicalPlan(*log, OptimizerContext{}).value();
    EXPECT_NE(FindNodeKind(phys.get(), PhysicalPlanKind::INDEX_SCAN), nullptr);
  }

  // 3. Boolean simplification (`x AND TRUE -> x`, `x OR FALSE -> x`) enables
  //    PK IndexScan; `WHERE FALSE` short-circuits to empty Values.
  {
    auto p_simp =
        plan_phys("SELECT tag FROM events WHERE (id = 42 AND TRUE) OR FALSE");
    ASSERT_EQ(p_simp->children[0]->kind, PhysicalPlanKind::INDEX_SCAN);
    const auto* scan =
        static_cast<const PhysicalIndexScanNode*>(p_simp->children[0].get());
    EXPECT_TRUE(scan->spec.AllPointLookups());

    auto p_false = plan_phys("SELECT tag FROM events WHERE id = 42 AND FALSE");
    const auto* vals = static_cast<const PhysicalValuesNode*>(
        FindNodeKind(p_false.get(), PhysicalPlanKind::VALUES));
    ASSERT_NE(vals, nullptr);
    EXPECT_TRUE(vals->rows.empty());
  }

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, AggHavingDistinctOrderByLimitLoweringAndExplainTelemetry) {
  auto tmp = FreshTestDir("rocksql_m3_agg_explain_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(
      s->Execute("CREATE TABLE dept (id INT PRIMARY KEY, name TEXT)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE emp (id INT PRIMARY KEY, dept_id INT, "
                         "sal INT, age INT)")
                  .ok());

  auto stmts =
      Parser::Parse(
          "SELECT DISTINCT d.name AS dept_name, COUNT(*), SUM(e.sal) AS total "
          "FROM dept d LEFT JOIN emp e ON d.id = e.dept_id "
          "WHERE d.id > 0 "
          "GROUP BY d.name "
          "HAVING COUNT(*) >= 1 "
          "ORDER BY total DESC NULLS LAST, 1 ASC "
          "LIMIT 10 OFFSET 2")
          .value();
  auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
  OptimizerContext opt_ctx;
  opt_ctx.catalog = db->catalog()->View();
  auto log = Planner::OptimizeLogicalPlan(
      Planner::CreateLogicalPlan(*bound).value(), opt_ctx);
  auto phys = Planner::CreatePhysicalPlan(*log, opt_ctx).value();

  // Exact pipeline topology (fuses `Limit + Sort` into `TopN`):
  //   TopN -> Distinct -> Projection -> Filter (HAVING) -> HashAgg ->
  //   HashJoin [LEFT] -> (Filter(d.id > 0) -> SeqScan/IndexScan(dept), SeqScan(emp))
  ASSERT_EQ(phys->kind, PhysicalPlanKind::TOP_N);
  const auto* topn = static_cast<const PhysicalTopNNode*>(phys.get());
  ASSERT_NE(topn->limit, nullptr);
  ASSERT_EQ(topn->limit->kind, PhysicalExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const PhysicalConstantExpr&>(*topn->limit).value.GetInt8(),
      10);
  ASSERT_NE(topn->offset, nullptr);
  ASSERT_EQ(topn->offset->kind, PhysicalExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const PhysicalConstantExpr&>(*topn->offset).value.GetInt8(),
      2);

  ASSERT_EQ(topn->order_by.size(), 2u);
  EXPECT_TRUE(topn->order_by[0].is_desc);
  EXPECT_FALSE(topn->order_by[0].nulls_first);
  ASSERT_NE(topn->order_by[0].expr, nullptr);
  EXPECT_EQ(topn->order_by[0].expr->kind, PhysicalExprKind::COLUMN_REF);

  // eliminates the redundant `DISTINCT` above `GROUP BY d.name`
  // because `d.name` is already a strict unique key of the aggregate output.
  ASSERT_EQ(topn->children[0]->kind, PhysicalPlanKind::PROJECTION);
  const auto* proj =
      static_cast<const PhysicalProjectionNode*>(topn->children[0].get());
  for (const auto& e : proj->expressions) {
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->kind, PhysicalExprKind::COLUMN_REF);
  }

  ASSERT_EQ(proj->children[0]->kind, PhysicalPlanKind::FILTER);
  const auto* having =
      static_cast<const PhysicalFilterNode*>(proj->children[0].get());
  ASSERT_NE(having->predicate, nullptr);
  EXPECT_EQ(having->predicate->kind, PhysicalExprKind::BINARY);

  ASSERT_EQ(having->children[0]->kind, PhysicalPlanKind::HASH_AGG);
  const auto* agg =
      static_cast<const PhysicalHashAggNode*>(having->children[0].get());
  EXPECT_EQ(agg->group_by.size(), 1u);
  EXPECT_EQ(agg->aggregates.size(), 2u);

  // Verify column pruning inside emp (only dept_id and sal needed; id & age pruned!).
  // EC range propagation pushes `d.id > 0` one-way into `emp` as a
  // `PhysicalFilterNode(e.dept_id > 0)` above `PhysicalSeqScanNode(emp)`.
  const auto* hj =
      static_cast<const PhysicalHashJoinNode*>(agg->children[0].get());
  ASSERT_EQ(hj->kind, PhysicalPlanKind::HASH_JOIN);
  const PhysicalPlanNode* emp_scan = nullptr;
  for (const auto& c : hj->children) {
    const PhysicalPlanNode* cur = c.get();
    while (cur != nullptr && cur->kind == PhysicalPlanKind::FILTER &&
           !cur->children.empty()) {
      cur = cur->children[0].get();
    }
    if (cur != nullptr && cur->kind == PhysicalPlanKind::SEQ_SCAN &&
        static_cast<const PhysicalSeqScanNode*>(cur)->table->table_name ==
            "emp") {
      emp_scan = cur;
    }
  }
  ASSERT_NE(emp_scan, nullptr);
  EXPECT_EQ(
      static_cast<const PhysicalSeqScanNode*>(emp_scan)->projected_col_indices,
      (std::vector<uint32_t>{1, 2}));  // dept_id, sal

  // Verify EXPLAIN cost + OperatorTelemetry rendering.
  std::vector<OperatorTelemetry> stats{
      OperatorTelemetry{
          .plan_node = phys.get(), .actual_rows = 4, .elapsed_ms = 0.25},
      OperatorTelemetry{
          .plan_node = agg, .actual_rows = 12, .elapsed_ms = 2.00},
      OperatorTelemetry{.plan_node = hj, .actual_rows = 50, .elapsed_ms = 3.75},
  };
  std::string exp_an = Planner::FormatExplain(*phys, &stats);
  EXPECT_NE(exp_an.find("TopN"), std::string::npos) << exp_an;
  // Redundant `DISTINCT` over `GROUP BY d.name` is eliminated by constraint rewrites.
  EXPECT_EQ(exp_an.find("Distinct"), std::string::npos) << exp_an;
  EXPECT_NE(exp_an.find("HashAgg"), std::string::npos) << exp_an;
  EXPECT_NE(exp_an.find("HashJoin"), std::string::npos) << exp_an;
  EXPECT_NE(exp_an.find("cost="), std::string::npos) << exp_an;
  EXPECT_NE(exp_an.find("rows="), std::string::npos) << exp_an;
  EXPECT_NE(exp_an.find("actual rows=4 time=0.25ms"), std::string::npos)
      << exp_an;
  EXPECT_NE(exp_an.find("actual rows=50 time=3.75ms"), std::string::npos)
      << exp_an;

  // Verify non-DISTINCT ORDER BY on column outside select_list (`SELECT sal
  // FROM emp ORDER BY age`) appends hidden sort column and strips via top Projection.
  {
    auto ob_stmts =
        Parser::Parse("SELECT sal FROM emp ORDER BY age DESC").value();
    auto ob_bound = Binder::Bind(*ob_stmts[0], db->catalog()->View()).value();
    OptimizerContext opt_ctx;
    opt_ctx.catalog = db->catalog()->View();
    auto ob_log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*ob_bound).value(), opt_ctx);
    auto ob_phys = Planner::CreatePhysicalPlan(*ob_log, opt_ctx).value();
    ASSERT_EQ(ob_phys->kind, PhysicalPlanKind::PROJECTION);
    ASSERT_EQ(ob_phys->schema.size(), 1u);
    EXPECT_EQ(ob_phys->schema[0].name, "sal");
    ASSERT_EQ(ob_phys->children[0]->kind, PhysicalPlanKind::SORT);
    ASSERT_EQ(ob_phys->children[0]->children[0]->kind,
              PhysicalPlanKind::PROJECTION);
    EXPECT_EQ(ob_phys->children[0]->children[0]->schema.size(), 2u);
  }

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, PhysicalSeqScanPreserveOrderAndSecondaryIndexWidthCost) {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 42;
  tbl->schema_name = "public";
  tbl->table_name = "cost_tbl";
  tbl->schema_version = 1;
  tbl->columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false, {}, {}},
      ColumnDef{2, "narrow_k", LogicalType{TypeId::INT4}, false, {}, {}},
      ColumnDef{3, "wide_k", LogicalType{TypeId::TEXT}, false, {}, {}},
      ColumnDef{4, "payload", LogicalType{TypeId::TEXT}, false, {}, {}},
  };
  tbl->pk_col_indices = {0};

  IndexCatalogEntry narrow_idx;
  narrow_idx.index_id = 101;
  narrow_idx.index_name = "idx_narrow";
  narrow_idx.key_columns = {IndexColumnDef{1, false}};

  IndexCatalogEntry wide_idx;
  wide_idx.index_id = 102;
  wide_idx.index_name = "idx_wide";
  wide_idx.key_columns = {IndexColumnDef{2, false}};

  tbl->indexes = {narrow_idx, wide_idx};

  // Build synthetic TableStats where `wide_k` averages 512 bytes and `payload`
  // averages 128 bytes across 50,000 rows.
  auto make_cs = [](uint32_t cid, uint64_t ndv, uint32_t width) {
    ColumnStats cs;
    cs.col_id = cid;
    cs.null_frac = 0.0;
    cs.ndv = ndv;
    cs.avg_width = width;
    return cs;
  };
  auto stats = std::make_shared<TableStats>();
  stats->table_id = tbl->table_id;
  stats->row_count = 50000;
  stats->column_stats = {
      make_cs(1, 50000, 4),
      make_cs(2, 5000, 4),
      make_cs(3, 5000, 512),
      make_cs(4, 50000, 128),
  };
  stats->BuildEncodedCaches();

  // 1. `PhysicalSeqScan` with `preserve_order = true` MUST NOT apply parallel
  //    worker speedup (matching `PhysicalSeqScan::SupportsParallel()`).
  {
    std::vector<ColumnSchema> schema{{"id", LogicalType{TypeId::INT4}},
                                     {"payload", LogicalType{TypeId::TEXT}}};
    PhysicalSeqScanNode scan_par(tbl, {0, 3}, schema);
    scan_par.preserve_order = false;

    PhysicalSeqScanNode scan_ord(tbl, {0, 3}, schema);
    scan_ord.preserve_order = true;

    LogicalProperties lp;
    lp.estimated_rows = 50000.0;

    OptimizerContext ctx_4w;
    ctx_4w.config.max_parallel_workers = 4;
    OptimizerContext ctx_1w;
    ctx_1w.config.max_parallel_workers = 1;

    const CostEstimate est_par_4w =
        CostModel::EstimatePhysicalNode(scan_par, ctx_4w, &lp);
    const CostEstimate est_ord_4w =
        CostModel::EstimatePhysicalNode(scan_ord, ctx_4w, &lp);
    const CostEstimate est_ord_1w =
        CostModel::EstimatePhysicalNode(scan_ord, ctx_1w, &lp);

    EXPECT_DOUBLE_EQ(est_ord_4w.cost, est_ord_1w.cost);
    EXPECT_GT(est_ord_4w.cost, est_par_4w.cost);
  }

  // 2. Non-covering secondary index scan must include `cf_index` entry width
  //    (`access_width_bytes`) alongside `cf_data` point-lookup cost so a wide
  //    secondary index is strictly more expensive than a narrow one and crosses
  //    over to `SeqScan` at a lower selectivity.
  {
    const CostParameters params = kDefaultCostParameters;

    IndexScanSpec narrow_spec;
    narrow_spec.index = narrow_idx;
    narrow_spec.is_covering = false;
    narrow_spec.ranges.emplace_back();

    IndexScanSpec wide_spec;
    wide_spec.index = wide_idx;
    wide_spec.is_covering = false;
    wide_spec.ranges.emplace_back();

    const double scan_rows = 5000.0;
    const StorageAccessPath narrow_path = CostModel::BuildIndexScanAccessPath(
        *tbl, narrow_spec, scan_rows, stats, /*preserve_order=*/false);
    const StorageAccessPath wide_path = CostModel::BuildIndexScanAccessPath(
        *tbl, wide_spec, scan_rows, stats, /*preserve_order=*/false);

    EXPECT_GT(wide_path.access_width_bytes, narrow_path.access_width_bytes);
    const CostEstimate narrow_est =
        CostModel::EstimateAccessPathCost(narrow_path, params, /*workers=*/1);
    const CostEstimate wide_est =
        CostModel::EstimateAccessPathCost(wide_path, params, /*workers=*/1);
    EXPECT_GT(wide_est.cost, narrow_est.cost);

    // At 22% selectivity (11,000 / 50,000 rows), narrow non-covering index
    // still beats SeqScan while the 512B wide secondary index crosses over to
    // SeqScan because of its `cf_index` scan width.
    const StorageAccessPath seq_path = CostModel::BuildSeqScanAccessPath(
        *tbl, {0, 1, 2, 3}, 50000.0, stats, /*supports_parallel=*/false);
    const double seq_cost =
        CostModel::EstimateAccessPathCost(seq_path, params, /*workers=*/1).cost;

    const StorageAccessPath narrow_22 = CostModel::BuildIndexScanAccessPath(
        *tbl, narrow_spec, 11000.0, stats, /*preserve_order=*/false);
    const StorageAccessPath wide_22 = CostModel::BuildIndexScanAccessPath(
        *tbl, wide_spec, 11000.0, stats, /*preserve_order=*/false);

    EXPECT_LT(
        CostModel::EstimateAccessPathCost(narrow_22, params, /*workers=*/1)
            .cost,
        seq_cost);
    EXPECT_GT(
        CostModel::EstimateAccessPathCost(wide_22, params, /*workers=*/1).cost,
        seq_cost);
  }
}

TEST(OptimizerTest, DphypIndexScanParallelEligibilityAndPartitionedTopNCost) {
  // 1. Verify `EstimatePartitionedTopNCost` distinguishes hash-partitioned
  //    map + K-heap overhead from O(1)-RAM streaming pre-sorted mode.
  {
    const CostParameters params = kDefaultCostParameters;
    const CostEstimate child_est{20000.0, 20000.0, 0.0};
    const CostEstimate hash_est = CostModel::EstimatePartitionedTopNCost(
        child_est, /*out_rows=*/200.0, /*limit_per_partition=*/4,
        /*row_width_bytes=*/64.0, /*work_mem_bytes=*/64ULL * 1024ULL * 1024ULL,
        params, /*input_presorted=*/false, /*has_partition_keys=*/true);
    const CostEstimate stream_est = CostModel::EstimatePartitionedTopNCost(
        child_est, /*out_rows=*/200.0, /*limit_per_partition=*/4,
        /*row_width_bytes=*/64.0, /*work_mem_bytes=*/64ULL * 1024ULL * 1024ULL,
        params, /*input_presorted=*/true, /*has_partition_keys=*/true);

    EXPECT_LT(stream_est.cost, hash_est.cost);
    EXPECT_DOUBLE_EQ(stream_est.startup_cost, child_est.startup_cost);
    EXPECT_DOUBLE_EQ(hash_est.startup_cost, hash_est.cost);
  }

  // 2. Verify DPhyp treats an unordered parallel-eligible PK range `IndexScan`
  //    leaf consistently with `PhysicalIndexScan::SupportsParallel()` inside a
  //    multi-table join under `max_parallel_workers = 4`.
  auto tmp = std::filesystem::temp_directory_path() / "rocksql_dphyp_idx_par";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.max_parallel_workers_per_gather = 4;
  auto db = Database::Open(cfg).value();
  auto sess = std::make_unique<Session>(db.get());

  ASSERT_TRUE(
      sess->Execute(
              "CREATE TABLE dp_fact (id INT PRIMARY KEY, dim_id INT NOT NULL, "
              "v INT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      sess->Execute(
              "CREATE TABLE dp_dim (id INT PRIMARY KEY, label TEXT NOT NULL)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO dp_fact "
                    "SELECT g, (g % 200) + 1, g FROM generate_series(1, 20000) "
                    "AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO dp_dim "
                    "SELECT g, 'lbl_' || g::TEXT FROM generate_series(1, 200) "
                    "AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE dp_fact").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE dp_dim").ok());

  const std::string sql =
      "SELECT COUNT(*) FROM dp_fact f JOIN dp_dim d ON f.dim_id = d.id "
      "WHERE f.id >= 1 AND f.id <= 10000";
  auto stmts = Parser::Parse(sql).value();
  auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
  auto logical = Planner::CreateLogicalPlan(*bound).value();

  OptimizerContext ctx_4w;
  ctx_4w.catalog = db->catalog()->View();
  ctx_4w.config.max_parallel_workers = 4;
  auto opt_4w = Planner::OptimizeLogicalPlan(std::move(logical), ctx_4w);
  auto phys_4w = Planner::CreatePhysicalPlan(*opt_4w, ctx_4w).value();
  const std::string exp = Planner::FormatExplain(*phys_4w);
  EXPECT_NE(exp.find("IndexScan on dp_fact"), std::string::npos) << exp;
  EXPECT_NE(exp.find("HashJoin"), std::string::npos) << exp;

  // Verify actual query execution parity at DOP=4 vs DOP=1.
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
  auto qr4 = sess->Execute(sql).value()[0];
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  auto qr1 = sess->Execute(sql).value()[0];
  ASSERT_EQ(qr4.rows.size(), 1u);
  ASSERT_EQ(qr1.rows.size(), 1u);
  EXPECT_EQ(qr4.rows[0][0].GetInt8(), 10000);
  EXPECT_EQ(qr4.rows[0][0].GetInt8(), qr1.rows[0][0].GetInt8());

  sess.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, BoundSubqueryExprCompilationMemoizationHitsAndMisses) {
  auto tmp =
      std::filesystem::temp_directory_path() / "rocksql_subquery_memo_test";
  std::filesystem::remove_all(tmp);
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  auto db = Database::Open(cfg).value();
  auto sess = std::make_unique<Session>(db.get());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE mq_outer (id INT PRIMARY KEY, k INT, v INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE mq_inner (id INT PRIMARY KEY, k INT, w INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO mq_outer VALUES (1, 10, 5), (2, 20, 15), "
                    "(3, 30, 25)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO mq_inner VALUES (1, 10, 100), (2, 20, 200)")
          .ok());

  auto find_subquery_expr =
      [](const BoundExpr* root) -> const BoundSubqueryExpr* {
    const BoundSubqueryExpr* found = nullptr;
    if (root == nullptr) {
      return nullptr;
    }
    VisitBoundExpr(*root, [&](const BoundExpr& e) -> bool {
      if (e.kind == BoundExprKind::SUBQUERY) {
        found = static_cast<const BoundSubqueryExpr*>(&e);
        return false;
      }
      return true;
    });
    return found;
  };

  // 1. Uncorrelated subquery: lowering the same `BoundSubqueryExpr` across
  //    competing slot layouts hits memo on 2nd call and returns the exact same
  //    `std::shared_ptr<const PhysicalPlanNode>` without re-compiling.
  {
    auto stmts =
        Parser::Parse(
            "SELECT id FROM mq_outer WHERE v > (SELECT MAX(w) FROM mq_inner)")
            .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    const auto& sel = static_cast<const BoundSelect&>(*bound);
    const BoundSubqueryExpr* sub = find_subquery_expr(sel.where_expr.get());
    ASSERT_NE(sub, nullptr);
    ASSERT_FALSE(sub->is_correlated);

    planner_detail::SubqueryCompileMemo memo;
    OptimizerStats stats;
    planner_detail::LowerContext lctx;
    lctx.opt_ctx.catalog = db->catalog()->View();
    lctx.opt_ctx.subquery_memo = &memo;
    lctx.opt_ctx.stats = &stats;

    const ColumnBinding outer_v{
        sel.from_ref != nullptr
            ? static_cast<const BoundBaseTableRef&>(*sel.from_ref).table_index
            : 1,
        2};
    planner_detail::SlotMap slots_a{{outer_v, 0u}};
    planner_detail::SlotMap slots_b{{outer_v, 7u}};

    auto p1_res = LowerBoundExprToPhysical(sub, slots_a, lctx);
    ASSERT_TRUE(p1_res.ok()) << p1_res.status().message();
    auto p2_res = LowerBoundExprToPhysical(sub, slots_b, lctx);
    ASSERT_TRUE(p2_res.ok()) << p2_res.status().message();

    const auto& ps1 = static_cast<const PhysicalSubqueryExpr&>(*p1_res.value());
    const auto& ps2 = static_cast<const PhysicalSubqueryExpr&>(*p2_res.value());
    EXPECT_EQ(ps1.compiled_plan.get(), ps2.compiled_plan.get());
    EXPECT_NE(ps1.subquery_id, ps2.subquery_id);
    EXPECT_EQ(memo.misses, 1u);
    EXPECT_EQ(memo.hits, 1u);
    EXPECT_EQ(stats.subquery_memo_misses, 1u);
    EXPECT_EQ(stats.subquery_memo_hits, 1u);
  }

  // 2. Correlated subquery:
  //    - Identical resolved outer-slot bindings -> O(1) memo HIT (same plan ptr)
  //    - Differing resolved outer-slot bindings -> clean MISS (distinct plan ptr
  //      compiled with the new stamped `outer_col_idx`!).
  {
    auto stmts = Parser::Parse(
                     "SELECT o.id FROM mq_outer o "
                     "WHERE EXISTS (SELECT 1 FROM mq_inner i WHERE i.k = o.k)")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    const auto& sel = static_cast<const BoundSelect&>(*bound);
    const BoundSubqueryExpr* sub = find_subquery_expr(sel.where_expr.get());
    ASSERT_NE(sub, nullptr);
    ASSERT_TRUE(sub->is_correlated);

    const uint64_t o_tid =
        static_cast<const BoundBaseTableRef&>(*sel.from_ref).table_index;
    const ColumnBinding o_k{o_tid, 1};
    const ColumnBinding o_v{o_tid, 2};

    planner_detail::SubqueryCompileMemo memo;
    planner_detail::LowerContext lctx;
    lctx.opt_ctx.catalog = db->catalog()->View();
    lctx.opt_ctx.subquery_memo = &memo;

    // Layout A and Layout A2 both map `o.k -> slot 1` (even though unreferenced
    // `o.v` moves from slot 2 to slot 9): MUST HIT memo!
    planner_detail::SlotMap slots_a{{o_k, 1u}, {o_v, 2u}};
    planner_detail::SlotMap slots_a2{{o_k, 1u}, {o_v, 9u}};
    // Layout B shifts referenced `o.k -> slot 4`: MUST MISS cleanly!
    planner_detail::SlotMap slots_b{{o_k, 4u}, {o_v, 2u}};

    auto p1_res = LowerBoundExprToPhysical(sub, slots_a, lctx);
    ASSERT_TRUE(p1_res.ok()) << p1_res.status().message();
    auto p2_res = LowerBoundExprToPhysical(sub, slots_a2, lctx);
    ASSERT_TRUE(p2_res.ok()) << p2_res.status().message();
    auto p3_res = LowerBoundExprToPhysical(sub, slots_b, lctx);
    ASSERT_TRUE(p3_res.ok()) << p3_res.status().message();

    const auto& ps1 = static_cast<const PhysicalSubqueryExpr&>(*p1_res.value());
    const auto& ps2 = static_cast<const PhysicalSubqueryExpr&>(*p2_res.value());
    const auto& ps3 = static_cast<const PhysicalSubqueryExpr&>(*p3_res.value());

    EXPECT_EQ(ps1.compiled_plan.get(), ps2.compiled_plan.get());
    EXPECT_NE(ps1.compiled_plan.get(), ps3.compiled_plan.get());
    EXPECT_EQ(memo.misses, 2u);
    EXPECT_EQ(memo.hits, 1u);

    // Verify end-to-end SQL execution returns exact rows (`id = 1, 2`).
    auto qr = sess->Execute(
                      "SELECT o.id FROM mq_outer o "
                      "WHERE EXISTS (SELECT 1 FROM mq_inner i WHERE i.k = o.k) "
                      "ORDER BY o.id")
                  .value()[0];
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(qr.rows[1][0].GetInt4(), 2);
  }

  // 3. Nested correlated subquery inside a correlated outer subquery:
  //    compiling the outer correlated subquery clones it into a transient
  //    `cloned_sub`. The nested subquery inside `cloned_sub` MUST use its own
  //    scoped memo and NEVER insert transient `cloned_sub` pointers into the
  //    enclosing query's `memo.cache`!
  {
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE mq_deep (id INT PRIMARY KEY, k INT, z INT)")
            .ok());
    ASSERT_TRUE(
        sess->Execute("INSERT INTO mq_deep VALUES (1, 10, 10), (2, 20, 10)")
            .ok());

    const std::string nested_sql =
        "SELECT o.id FROM mq_outer o "
        "WHERE EXISTS ("
        "  SELECT 1 FROM mq_inner i WHERE i.k = o.k AND EXISTS ("
        "    SELECT 1 FROM mq_deep d WHERE d.k = i.k AND d.z > o.v"
        "  )"
        ")";
    auto stmts = Parser::Parse(nested_sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    const auto& sel = static_cast<const BoundSelect&>(*bound);
    const BoundSubqueryExpr* outer_sub =
        find_subquery_expr(sel.where_expr.get());
    ASSERT_NE(outer_sub, nullptr);
    ASSERT_TRUE(outer_sub->is_correlated);

    const uint64_t o_tid =
        static_cast<const BoundBaseTableRef&>(*sel.from_ref).table_index;
    const ColumnBinding o_k{o_tid, 1};
    const ColumnBinding o_v{o_tid, 2};

    planner_detail::SubqueryCompileMemo memo;
    planner_detail::LowerContext lctx;
    lctx.opt_ctx.catalog = db->catalog()->View();
    lctx.opt_ctx.subquery_memo = &memo;

    planner_detail::SlotMap slots_a{{o_k, 1u}, {o_v, 2u}};
    planner_detail::SlotMap slots_b{{o_k, 4u}, {o_v, 5u}};

    auto p1_res = LowerBoundExprToPhysical(outer_sub, slots_a, lctx);
    ASSERT_TRUE(p1_res.ok()) << p1_res.status().message();
    auto p2_res = LowerBoundExprToPhysical(outer_sub, slots_b, lctx);
    ASSERT_TRUE(p2_res.ok()) << p2_res.status().message();
    auto p1_hit_res = LowerBoundExprToPhysical(outer_sub, slots_a, lctx);
    ASSERT_TRUE(p1_hit_res.ok()) << p1_hit_res.status().message();

    // Only the outer immutable `orig_subquery` entries exist in `memo.cache`;
    // zero transient nested `cloned_sub` pointers leaked!
    EXPECT_EQ(memo.cache.size(), 2u);
    EXPECT_EQ(memo.misses, 2u);
    EXPECT_EQ(memo.hits, 1u);
    for (const auto& [k, _] : memo.cache) {
      EXPECT_EQ(k.orig_subquery, outer_sub->subquery.get());
    }

    // End-to-end SQL execution matches exact semantics (`o.id = 1` where
    // `o.k = 10, o.v = 5 < d.z = 10`; `o.id = 2` has `o.v = 15 >= d.z = 10`).
    auto qr = sess->Execute(nested_sql + " ORDER BY o.id").value()[0];
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
  }

  sess.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, RuntimeFilterPushdownThroughIndexNestedLoopJoin) {
  auto outer_tbl = std::make_shared<TableCatalogEntry>();
  outer_tbl->table_id = 301;
  outer_tbl->schema_name = "public";
  outer_tbl->table_name = "rf_inlj_outer";
  outer_tbl->columns = {
      ColumnDef(0, "ok", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "og", LogicalType{TypeId::INT4}, false),
  };
  outer_tbl->pk_col_indices = {0};

  auto inner_tbl = std::make_shared<TableCatalogEntry>();
  inner_tbl->table_id = 302;
  inner_tbl->schema_name = "public";
  inner_tbl->table_name = "rf_inlj_inner";
  inner_tbl->columns = {
      ColumnDef(0, "ik", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "itag", LogicalType{TypeId::INT4}, false),
  };
  inner_tbl->pk_col_indices = {0};

  auto dim_tbl = std::make_shared<TableCatalogEntry>();
  dim_tbl->table_id = 303;
  dim_tbl->schema_name = "public";
  dim_tbl->table_name = "rf_inlj_dim";
  dim_tbl->columns = {
      ColumnDef(0, "dk", LogicalType{TypeId::INT4}, false),
  };
  dim_tbl->pk_col_indices = {0};

  auto build_plan = [&](JoinType inlj_jt, uint32_t probe_col_idx,
                        PhysicalSeqScanNode** out_outer_scan,
                        PhysicalIndexScanNode** out_inner_scan) {
    auto outer_scan = std::make_unique<PhysicalSeqScanNode>(
        outer_tbl, std::vector<uint32_t>{0u, 1u},
        std::vector<ColumnSchema>{
            ColumnSchema{"ok", LogicalType{TypeId::INT4}},
            ColumnSchema{"og", LogicalType{TypeId::INT4}},
        });
    outer_scan->estimated_rows = 1000.0;
    *out_outer_scan = outer_scan.get();

    PhysicalIndexScanSpec inner_spec;
    PhysicalIndexScanRange rng;
    rng.is_point_lookup = true;
    rng.eq_prefix_exprs.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    inner_spec.ranges.push_back(std::move(rng));

    auto inner_scan = std::make_unique<PhysicalIndexScanNode>(
        inner_tbl, std::move(inner_spec), std::vector<uint32_t>{0u, 1u},
        std::vector<ColumnSchema>{
            ColumnSchema{"ik", LogicalType{TypeId::INT4}},
            ColumnSchema{"itag", LogicalType{TypeId::INT4}},
        });
    inner_scan->estimated_rows = 1.0;  // per-probe estimate
    *out_inner_scan = inner_scan.get();

    std::vector<ColumnSchema> inlj_schema;
    if (inlj_jt == JoinType::SEMI || inlj_jt == JoinType::ANTI) {
      inlj_schema = outer_scan->schema;
    } else {
      inlj_schema = outer_scan->schema;
      inlj_schema.insert(inlj_schema.end(), inner_scan->schema.begin(),
                         inner_scan->schema.end());
    }
    auto inlj = std::make_unique<PhysicalIndexNestedLoopJoinNode>(
        inlj_jt, /*output_outer_first=*/true, nullptr, nullptr, inlj_schema,
        std::move(outer_scan), std::move(inner_scan));
    inlj->estimated_rows = 1000.0;

    auto dim_scan = std::make_unique<PhysicalSeqScanNode>(
        dim_tbl, std::vector<uint32_t>{0u},
        std::vector<ColumnSchema>{
            ColumnSchema{"dk", LogicalType{TypeId::INT4}},
        });
    dim_scan->estimated_rows = 10.0;

    std::vector<std::unique_ptr<PhysicalExpr>> bkeys;
    bkeys.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0u, LogicalType{TypeId::INT4}));
    std::vector<std::unique_ptr<PhysicalExpr>> pkeys;
    pkeys.push_back(std::make_unique<PhysicalColumnRefExpr>(
        probe_col_idx, LogicalType{TypeId::INT4}));

    std::vector<ColumnSchema> hj_schema = dim_scan->schema;
    hj_schema.insert(hj_schema.end(), inlj_schema.begin(), inlj_schema.end());

    return std::make_unique<PhysicalHashJoinNode>(
        JoinType::INNER, std::move(bkeys), std::move(pkeys), nullptr,
        /*build_first=*/true, hj_schema, std::move(dim_scan), std::move(inlj),
        std::vector<bool>{false});
  };

  // 1. INNER INLJ: probe on inner column `itag` (slot 3) pushes directly into
  //    inner `PhysicalIndexScanNode` (despite single-point spec & per-probe
  //    estimated_rows == 1.0!).
  {
    PhysicalSeqScanNode* outer = nullptr;
    PhysicalIndexScanNode* inner = nullptr;
    auto root =
        build_plan(JoinType::INNER, /*probe_col_idx=*/3u, &outer, &inner);
    physical_opt_detail::AttachRuntimeFilters(root.get());
    EXPECT_TRUE(outer->rf_probes.empty());
    ASSERT_EQ(inner->rf_probes.size(), 1u);
    EXPECT_EQ(inner->rf_probes[0].probe_col_idx, 1u);
    EXPECT_EQ(inner->rf_probes[0].table_col_idx, 1u);
  }

  // 2. INNER INLJ: probe on outer join key `ok` (slot 0) pushes into outer AND
  //    cross-propagates onto inner `ik` (slot 0)!
  {
    PhysicalSeqScanNode* outer = nullptr;
    PhysicalIndexScanNode* inner = nullptr;
    auto root =
        build_plan(JoinType::INNER, /*probe_col_idx=*/0u, &outer, &inner);
    physical_opt_detail::AttachRuntimeFilters(root.get());
    ASSERT_EQ(outer->rf_probes.size(), 1u);
    ASSERT_EQ(inner->rf_probes.size(), 1u);
    EXPECT_EQ(inner->rf_probes[0].probe_col_idx, 0u);
  }

  // 3. LEFT INLJ: probe on nullable inner column `itag` (slot 3) MUST NOT push
  //    into inner; probe on outer `ok` (slot 0) pushes ONLY into outer!
  {
    PhysicalSeqScanNode* outer = nullptr;
    PhysicalIndexScanNode* inner = nullptr;
    auto root =
        build_plan(JoinType::LEFT, /*probe_col_idx=*/3u, &outer, &inner);
    physical_opt_detail::AttachRuntimeFilters(root.get());
    EXPECT_TRUE(outer->rf_probes.empty());
    EXPECT_TRUE(inner->rf_probes.empty());
  }
  {
    PhysicalSeqScanNode* outer = nullptr;
    PhysicalIndexScanNode* inner = nullptr;
    auto root =
        build_plan(JoinType::LEFT, /*probe_col_idx=*/0u, &outer, &inner);
    physical_opt_detail::AttachRuntimeFilters(root.get());
    ASSERT_EQ(outer->rf_probes.size(), 1u);
    EXPECT_TRUE(inner->rf_probes.empty());
  }

  // 4. SEMI INLJ: probe on outer join key `ok` (slot 0) pushes into outer AND
  //    cross-propagates onto inner `ik`.
  {
    PhysicalSeqScanNode* outer = nullptr;
    PhysicalIndexScanNode* inner = nullptr;
    auto root =
        build_plan(JoinType::SEMI, /*probe_col_idx=*/0u, &outer, &inner);
    physical_opt_detail::AttachRuntimeFilters(root.get());
    ASSERT_EQ(outer->rf_probes.size(), 1u);
    ASSERT_EQ(inner->rf_probes.size(), 1u);
  }

  // 5. ANTI INLJ: probe on outer join key `ok` (slot 0) pushes ONLY into outer
  //    and NEVER into inner (filtering inner would corrupt NOT EXISTS!).
  {
    PhysicalSeqScanNode* outer = nullptr;
    PhysicalIndexScanNode* inner = nullptr;
    auto root =
        build_plan(JoinType::ANTI, /*probe_col_idx=*/0u, &outer, &inner);
    physical_opt_detail::AttachRuntimeFilters(root.get());
    ASSERT_EQ(outer->rf_probes.size(), 1u);
    EXPECT_TRUE(inner->rf_probes.empty());
  }
}

TEST(OptimizerTest, DualPathColumnarRoutingPropertiesAndPreDphypColumnPruning) {
  auto tmp = FreshTestDir("rocksql_dual_path_columnar_opt");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  // Wide 12-column fact table with a READY columnar replica + secondary index,
  // plus a small dimension table for join-ordering & zero-col pruning checks.
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE wide_fact ("
           "  id INT PRIMARY KEY,"
           "  grp INT NOT NULL,"
           "  val INT NOT NULL,"
           "  idx_k INT NOT NULL,"
           "  p1 TEXT, p2 TEXT, p3 TEXT, p4 TEXT,"
           "  p5 TEXT, p6 TEXT, p7 TEXT, p8 TEXT"
           ") WITH (columnar_mode = 'replica', columnar_row_group_rows = 1024)")
          .ok());
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_wf_k ON wide_fact (idx_k)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE small_dim (grp INT PRIMARY KEY, lbl TEXT)")
          .ok());

  ASSERT_TRUE(s->Execute("INSERT INTO wide_fact "
                         "SELECT g, g % 10, g * 2, g, "
                         "  repeat('a', 80), repeat('b', 80), repeat('c', 80), "
                         "repeat('d', 80),"
                         "  repeat('e', 80), repeat('f', 80), repeat('g', 80), "
                         "repeat('h', 80) "
                         "FROM generate_series(1, 2500) g")
                  .ok());
  ASSERT_TRUE(s->Execute("INSERT INTO small_dim SELECT g, 'd' || g::TEXT "
                         "FROM generate_series(0, 9) g")
                  .ok());
  ASSERT_TRUE(s->Execute("ANALYZE wide_fact").ok());
  ASSERT_TRUE(s->Execute("ANALYZE small_dim").ok());

  // 1. `DeriveSeqScanProperties`: emits PK ascending order STRICTLY for
  //    `ROW_ROCKSDB`, and `non_null_bindings` ONLY (never PK order!) for
  //    `COLUMNAR_PAX`.
  {
    auto tbl_res = db->catalog()->GetTable("public", "wide_fact");
    ASSERT_TRUE(tbl_res.ok());
    const auto& tbl = tbl_res.value();

    std::vector<uint32_t> cols = {0u, 1u, 2u};
    std::vector<ColumnSchema> sch = {
        {"id", LogicalType{TypeId::INT4}},
        {"grp", LogicalType{TypeId::INT4}},
        {"val", LogicalType{TypeId::INT4}},
    };
    LogicalGet get(tbl, cols, sch, /*table_index=*/1);

    const PhysicalProperties row_props =
        DeriveSeqScanProperties(get, StorageFormat::ROW_ROCKSDB);
    ASSERT_EQ(row_props.order.Size(), 1u);
    EXPECT_EQ(row_props.order.keys[0].binding, (ColumnBinding{1u, 0u}));
    EXPECT_FALSE(row_props.order.keys[0].is_desc);
    EXPECT_TRUE(row_props.non_null_bindings.contains(ColumnBinding{1u, 0u}));
    EXPECT_TRUE(row_props.non_null_bindings.contains(ColumnBinding{1u, 1u}));

    const PhysicalProperties col_props =
        DeriveSeqScanProperties(get, StorageFormat::COLUMNAR_PAX);
    EXPECT_TRUE(col_props.order.Empty());
    EXPECT_TRUE(col_props.non_null_bindings.contains(ColumnBinding{1u, 0u}));
    EXPECT_TRUE(col_props.non_null_bindings.contains(ColumnBinding{1u, 1u}));
  }

  auto plan_sql =
      [&](const std::string& sql,
          OptimizerConfig opt_cfg = {}) -> std::unique_ptr<PhysicalPlanNode> {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << sql;
    CatalogView cat_view(db->catalog(), nullptr);
    auto bound = Binder::Bind(*parsed.value()[0], cat_view);
    EXPECT_TRUE(bound.ok()) << sql << " -> " << bound.status().message();
    OptimizerContext ctx;
    ctx.catalog = cat_view;
    ctx.config = opt_cfg;
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql;
    auto opt = Optimizer::Optimize(std::move(logical).value(), ctx);
    EXPECT_NE(opt, nullptr) << sql;
    auto phys = Planner::CreatePhysicalPlan(*opt, ctx);
    EXPECT_TRUE(phys.ok()) << sql << " -> " << phys.status().message();
    return std::move(phys).value();
  };

  // 2. Wide-table analytical scan selects `COLUMNAR_PAX` `ColumnarScan` (and
  //    populates conservative `estimated_zonemap_skip_ratio > 0` for filtered
  //    multi-RowGroup scans).
  {
    auto phys = plan_sql("SELECT grp, SUM(val) FROM wide_fact GROUP BY grp");
    const auto* scan = static_cast<const PhysicalSeqScanNode*>(
        FindNodeKind(phys.get(), PhysicalPlanKind::SEQ_SCAN));
    ASSERT_NE(scan, nullptr);
    EXPECT_EQ(scan->scan_format, StorageFormat::COLUMNAR_PAX);
    EXPECT_EQ(scan->projected_col_indices.size(), 2u);
    EXPECT_DOUBLE_EQ(scan->estimated_zonemap_skip_ratio, 0.0);

    auto flt_phys = plan_sql("SELECT SUM(val) FROM wide_fact WHERE grp = 3");
    const auto* flt_scan = static_cast<const PhysicalSeqScanNode*>(
        FindNodeKind(flt_phys.get(), PhysicalPlanKind::SEQ_SCAN));
    ASSERT_NE(flt_scan, nullptr);
    EXPECT_EQ(flt_scan->scan_format, StorageFormat::COLUMNAR_PAX);
    EXPECT_GT(flt_scan->estimated_zonemap_skip_ratio, 0.0);
    EXPECT_LE(flt_scan->estimated_zonemap_skip_ratio, 0.85);
  }

  // 3. Pre-DPhyp column pruning + zero-column pruned cross-join / EXISTS leaf:
  //    join over wide table projects ONLY needed columns before DPhyp and
  //    selects `COLUMNAR_PAX` on `wide_fact`; 0-column EXISTS/cross-join leaf
  //    optimizes safely without crashing.
  {
    auto join_phys = plan_sql(
        "SELECT d.lbl, SUM(w.val) FROM wide_fact w "
        "JOIN small_dim d ON w.grp = d.grp GROUP BY d.lbl");
    std::vector<const PhysicalPlanNode*> scans;
    CollectNodesKind(join_phys.get(), PhysicalPlanKind::SEQ_SCAN, &scans);
    bool found_col_wide = false;
    for (const PhysicalPlanNode* n : scans) {
      const auto* sc = static_cast<const PhysicalSeqScanNode*>(n);
      if (sc->table != nullptr && sc->table->table_name == "wide_fact") {
        found_col_wide = (sc->scan_format == StorageFormat::COLUMNAR_PAX &&
                          sc->projected_col_indices.size() == 2u);
      }
    }
    EXPECT_TRUE(found_col_wide) << FormatExplainTree(*join_phys);

    auto exists_phys = plan_sql(
        "SELECT d.lbl FROM small_dim d WHERE EXISTS (SELECT 1 FROM wide_fact)");
    ASSERT_NE(exists_phys, nullptr);
    auto cross_phys =
        plan_sql("SELECT d.lbl FROM small_dim d CROSS JOIN wide_fact");
    ASSERT_NE(cross_phys, nullptr);
  }

  // 4. OLTP point lookup, selective secondary index, `ORDER BY pk LIMIT 10`,
  //    `UPDATE`, `DELETE`, and `SELECT ... FOR UPDATE` stay strictly off
  //    `COLUMNAR_PAX`.
  auto assert_no_columnar_scan = [&](const std::string& sql,
                                     OptimizerConfig opt_cfg = {}) {
    auto phys = plan_sql(sql, opt_cfg);
    std::vector<const PhysicalPlanNode*> scans;
    CollectNodesKind(phys.get(), PhysicalPlanKind::SEQ_SCAN, &scans);
    for (const PhysicalPlanNode* n : scans) {
      const auto* sc = static_cast<const PhysicalSeqScanNode*>(n);
      EXPECT_EQ(sc->scan_format, StorageFormat::ROW_ROCKSDB)
          << "Unexpected ColumnarScan for: " << sql << "\n"
          << FormatExplainTree(*phys);
    }
    return phys;
  };

  {
    auto pk_phys =
        assert_no_columnar_scan("SELECT val FROM wide_fact WHERE id = 42");
    EXPECT_NE(FindNodeKind(pk_phys.get(), PhysicalPlanKind::INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*pk_phys);
  }
  {
    auto idx_phys =
        assert_no_columnar_scan("SELECT val FROM wide_fact WHERE idx_k = 42");
    EXPECT_NE(FindNodeKind(idx_phys.get(), PhysicalPlanKind::INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*idx_phys);
  }
  {
    auto ord_phys = assert_no_columnar_scan(
        "SELECT id, val FROM wide_fact ORDER BY id LIMIT 10");
    EXPECT_EQ(FindNodeKind(ord_phys.get(), PhysicalPlanKind::SORT), nullptr)
        << FormatExplainTree(*ord_phys);
    EXPECT_EQ(FindNodeKind(ord_phys.get(), PhysicalPlanKind::TOP_N), nullptr)
        << FormatExplainTree(*ord_phys);
  }

  (void)assert_no_columnar_scan(
      "UPDATE wide_fact SET val = val + 1 WHERE grp = 3");
  (void)assert_no_columnar_scan("DELETE FROM wide_fact WHERE grp = 3");
  (void)assert_no_columnar_scan(
      "SELECT id, val FROM wide_fact WHERE grp = 3 FOR UPDATE");

  // 5. `enable_columnar_scan = false` routes to RowStore `SeqScan`.
  {
    OptimizerConfig no_col;
    no_col.toggles.enable_columnar_scan = false;
    auto phys = assert_no_columnar_scan(
        "SELECT grp, SUM(val) FROM wide_fact GROUP BY grp", no_col);
    EXPECT_NE(FindNodeKind(phys.get(), PhysicalPlanKind::SEQ_SCAN), nullptr);
  }

  // 6. `enable_seqscan = false` penalizes BOTH `ROW_ROCKSDB` and `COLUMNAR_PAX`
  //    so `IndexScan` wins cleanly.
  {
    OptimizerConfig no_seq;
    no_seq.toggles.enable_seqscan = false;
    auto phys = plan_sql("SELECT val FROM wide_fact WHERE idx_k > 0", no_seq);
    EXPECT_NE(FindNodeKind(phys.get(), PhysicalPlanKind::INDEX_SCAN), nullptr)
        << FormatExplainTree(*phys);
    EXPECT_EQ(FindNodeKind(phys.get(), PhysicalPlanKind::SEQ_SCAN), nullptr)
        << FormatExplainTree(*phys);
  }
}
