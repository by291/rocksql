// =============================================================================
// Unit tests for RockSQL Milestone 3 Task 5:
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
#include "catalog/catalog.hpp"
#include "parser/parser.hpp"
#include "planner/explain.hpp"
#include "optimizer/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

using namespace rocksql;

namespace {

std::filesystem::path FreshTestDir(const char* name) {
  auto dir = std::filesystem::temp_directory_path() / name;
  std::filesystem::remove_all(dir);
  return dir;
}

bool ContainsAggregateExpr(const BoundExpr* expr) {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::GROUPING_FUNC:
    case BoundExprKind::WINDOW:
      return false;
    case BoundExprKind::AGGREGATE:
      return true;
    case BoundExprKind::SUBQUERY:
      return ContainsAggregateExpr(
          static_cast<const BoundSubqueryExpr&>(*expr).test_expr.get());
    case BoundExprKind::UNARY:
      return ContainsAggregateExpr(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get());
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return ContainsAggregateExpr(b.left.get()) ||
             ContainsAggregateExpr(b.right.get());
    }
    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (ContainsAggregateExpr(a.get())) return true;
      }
      return false;
    case BoundExprKind::NULL_TEST:
      return ContainsAggregateExpr(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get());
    case BoundExprKind::CAST:
      return ContainsAggregateExpr(
          static_cast<const BoundCastExpr&>(*expr).arg.get());
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (ContainsAggregateExpr(w.cond.get()) ||
            ContainsAggregateExpr(w.result.get())) {
          return true;
        }
      }
      return ContainsAggregateExpr(cs.else_expr.get());
    }
    case BoundExprKind::COALESCE:
      for (const auto& a : static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (ContainsAggregateExpr(a.get())) return true;
      }
      return false;
    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        if (ContainsAggregateExpr(a.get())) return true;
      }
      return false;
  }
  return false;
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
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {big_t->table_id,
                       10000,
                       {{0, 0.0, 10000, Value::MakeInt4(1), Value::MakeInt4(10000)},
                        {1, 0.0, 100, Value::MakeInt4(1), Value::MakeInt4(100)},
                        {2, 0.0, 2, Value::MakeInt4(0), Value::MakeInt4(1)}}})
                  .ok());
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {small_t->table_id,
                       100,
                       {{0, 0.0, 100, Value::MakeInt4(1), Value::MakeInt4(100)},
                        {1, 0.0, 100, Value::MakeInt4(1), Value::MakeInt4(100)}}})
                  .ok());
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {tiny_t->table_id,
                       5,
                       {{0, 0.0, 5, Value::MakeInt4(1), Value::MakeInt4(5)},
                        {1, 0.0, 5, Value::MakeInt4(1), Value::MakeInt4(5)}}})
                  .ok());

  auto plan_str = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();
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
      s->Execute("CREATE TABLE a (id INT PRIMARY KEY, av INT, note TEXT)").ok());
  ASSERT_TRUE(
      s->Execute("CREATE TABLE b (id INT PRIMARY KEY, aid INT, bv INT)").ok());

  auto plan_phys = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    return Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();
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
  //    PhysicalRangeJoinNode (Phase 5.5b).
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
    const auto* rj = static_cast<const PhysicalRangeJoinNode*>(
        p_lt->children[0].get());
    EXPECT_EQ(rj->join_type, JoinType::INNER);
    EXPECT_EQ(rj->mode, RangeJoinMode::SINGLE_INEQ);
  }

  s.reset();
  db.reset();
  std::filesystem::remove_all(tmp);
}

TEST(OptimizerTest, DpJoinOrderingPicksOptimalBuildSideAndGreedyHandlesTenTables) {
  auto tmp = FreshTestDir("rocksql_m3_dp_join_test");
  DbConfig cfg;
  cfg.data_dir = tmp.string();
  cfg.gc_interval_ms = 0;
  auto db = Database::Open(cfg).value();
  auto s = db->CreateSession();

  ASSERT_TRUE(s->Execute("CREATE TABLE big (id INT PRIMARY KEY, k INT)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE med (id INT PRIMARY KEY, bk INT, k INT)").ok());
  ASSERT_TRUE(s->Execute("CREATE TABLE small (id INT PRIMARY KEY, mk INT)").ok());

  auto big_t = db->catalog()->GetTable("public", "big").value();
  auto med_t = db->catalog()->GetTable("public", "med").value();
  auto small_t = db->catalog()->GetTable("public", "small").value();
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {big_t->table_id,
                       50000,
                       {{0, 0.0, 50000, Value::MakeInt4(1), Value::MakeInt4(50000)},
                        {1, 0.0, 50000, Value::MakeInt4(1), Value::MakeInt4(50000)}}})
                  .ok());
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {med_t->table_id,
                       500,
                       {{0, 0.0, 500, Value::MakeInt4(1), Value::MakeInt4(500)},
                        {1, 0.0, 500, Value::MakeInt4(1), Value::MakeInt4(500)},
                        {2, 0.0, 500, Value::MakeInt4(1), Value::MakeInt4(500)}}})
                  .ok());
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {small_t->table_id,
                       10,
                       {{0, 0.0, 10, Value::MakeInt4(1), Value::MakeInt4(10)},
                        {1, 0.0, 10, Value::MakeInt4(1), Value::MakeInt4(10)}}})
                  .ok());

  // 1. Optimal join order for `big JOIN med JOIN small` must join `small` and
  //    `med` BEFORE `big`, and swap `build` to the smaller input at both joins!
  {
    auto stmts = Parser::Parse(
        "SELECT big.id, small.id FROM big, med, small "
        "WHERE big.k = med.bk AND med.k = small.mk")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();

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
      ASSERT_EQ(e->kind, BoundExprKind::COLUMN_REF);
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*e);
      ASSERT_LT(ref.col_idx, top_hj->schema.size());
    }
  }

  // 2. Build-side flip on LEFT JOIN: big (50000) LEFT JOIN small (10) flips to
  //    RIGHT JOIN with `small` on build (`children[0]`), `output_build_first == false`.
  {
    auto stmts = Parser::Parse(
        "SELECT big.id, small.id FROM big LEFT JOIN small ON big.k = small.mk")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();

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
        static_cast<const BoundColumnRefExpr*>(proj->expressions[0].get())->col_idx,
        0u);
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(proj->expressions[1].get())->col_idx,
        2u);
    ASSERT_EQ(hj->build_keys.size(), 1u);
    ASSERT_EQ(hj->probe_keys.size(), 1u);
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(hj->build_keys[0].get())->col_idx,
        1u);  // small.mk
    EXPECT_EQ(
        static_cast<const BoundColumnRefExpr*>(hj->probe_keys[0].get())->col_idx,
        1u);  // big.k
  }

  // 2b. Outer join barrier: big LEFT JOIN (med JOIN small) must optimize
  //     `med JOIN small` independently without pulling across LEFT JOIN!
  {
    auto stmts = Parser::Parse(
        "SELECT big.id, small.id FROM big "
        "LEFT JOIN (med JOIN small ON med.k = small.mk) ON big.k = med.bk")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();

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
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(inner_hj->children[0].get())
                  ->table->table_name,
              "small");
    EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(inner_hj->children[1].get())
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
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();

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
              ->UpdateTableStats(
                  {tbl->table_id,
                   rc,
                   {{0, 0.0, rc, Value::MakeInt4(1),
                     Value::MakeInt4(static_cast<int32_t>(rc))},
                    {1, 0.0, rc, Value::MakeInt4(1),
                     Value::MakeInt4(static_cast<int32_t>(rc))}}})
              .ok());
    }

    auto stmts = Parser::Parse(
        "SELECT t0.id, t9.id "
        "FROM t0, t1, t2, t3, t4, t5, t6, t7, t8, t9 "
        "WHERE t0.nxt = t1.id AND t1.nxt = t2.id AND t2.nxt = t3.id "
        "  AND t3.nxt = t4.id AND t4.nxt = t5.id AND t5.nxt = t6.id "
        "  AND t6.nxt = t7.id AND t7.nxt = t8.id AND t8.nxt = t9.id")
                     .value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();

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
      s->Execute("CREATE TABLE events (id INT PRIMARY KEY, score INT, tag TEXT)")
          .ok());
  ASSERT_TRUE(s->Execute("CREATE INDEX idx_score ON events (score)").ok());

  auto ev_t = db->catalog()->GetTable("public", "events").value();
  ASSERT_TRUE(db->catalog()
                  ->UpdateTableStats(
                      {ev_t->table_id,
                       10000,
                       {{0, 0.0, 10000, Value::MakeInt4(1), Value::MakeInt4(10000)},
                        {1, 0.0, 1000, Value::MakeInt4(1), Value::MakeInt4(1000)},
                        {2, 0.1, 50, Value::MakeText("a"), Value::MakeText("z")}}})
                  .ok());

  auto plan_phys = [&](const char* sql) {
    auto stmts = Parser::Parse(sql).value();
    auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
    auto log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
    return Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();
  };

  // 1. Wide 80% non-covering range (`score >= 1 AND score <= 800`, projecting
  //    `tag`) costs 8000*4 + 2 = 32002 > SeqScan 10000 -> picks SeqScan!
  {
    auto p = plan_phys(
        "SELECT tag FROM events WHERE score >= 1 AND score <= 800");
    EXPECT_NE(FindNodeKind(p.get(), PhysicalPlanKind::SEQ_SCAN), nullptr);
    EXPECT_EQ(FindNodeKind(p.get(), PhysicalPlanKind::INDEX_SCAN), nullptr);
  }

  // 2. Narrow 1% range (`score >= 1 AND score <= 10`) costs 100*4 + 2 = 402
  //    < SeqScan 10000 -> picks IndexScan!
  {
    auto p = plan_phys(
        "SELECT tag FROM events WHERE score >= 1 AND score <= 10");
    EXPECT_NE(FindNodeKind(p.get(), PhysicalPlanKind::INDEX_SCAN), nullptr);
  }

  // 2b. Covering range scan vs SeqScan:
  //     - With default 2-worker parallel SeqScan (`cost ≈ 6714`), a 40%
  //       covering range (`4000*1.2 + 2 = 4802`) picks covering IndexScan while
  //       an 80% covering range (`9602 > 6714`) picks parallel SeqScan.
  //     - With sequential SeqScan (`max_parallel_workers = 1`, `cost = 10000`),
  //       even the 80% covering range (`9602 < 10000`) picks covering IndexScan!
  {
    auto p40 = plan_phys(
        "SELECT id FROM events WHERE score >= 1 AND score <= 400");
    const auto* idx40 = static_cast<const PhysicalIndexScanNode*>(
        FindNodeKind(p40.get(), PhysicalPlanKind::INDEX_SCAN));
    ASSERT_NE(idx40, nullptr);
    EXPECT_TRUE(idx40->spec.is_covering);

    auto stmts = Parser::Parse(
                     "SELECT id FROM events WHERE score >= 1 AND score <= 800")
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
        Planner::CreateLogicalPlan(*bound).value(), CatalogView{});
    auto phys = Planner::CreatePhysicalPlan(*log, CatalogView{}).value();
    EXPECT_NE(FindNodeKind(phys.get(), PhysicalPlanKind::INDEX_SCAN), nullptr);
  }

  // 3. Boolean simplification (`x AND TRUE -> x`, `x OR FALSE -> x`) enables
  //    PK IndexScan; `WHERE FALSE` short-circuits to empty Values.
  {
    auto p_simp = plan_phys(
        "SELECT tag FROM events WHERE (id = 42 AND TRUE) OR FALSE");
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
  ASSERT_TRUE(
      s->Execute(
           "CREATE TABLE emp (id INT PRIMARY KEY, dept_id INT, sal INT, age INT)")
          .ok());

  auto stmts = Parser::Parse(
      "SELECT DISTINCT d.name AS dept_name, COUNT(*), SUM(e.sal) AS total "
      "FROM dept d LEFT JOIN emp e ON d.id = e.dept_id "
      "WHERE d.id > 0 "
      "GROUP BY d.name "
      "HAVING COUNT(*) >= 1 "
      "ORDER BY total DESC NULLS LAST, 1 ASC "
      "LIMIT 10 OFFSET 2")
                   .value();
  auto bound = Binder::Bind(*stmts[0], db->catalog()->View()).value();
  auto log = Planner::OptimizeLogicalPlan(
      Planner::CreateLogicalPlan(*bound).value(), db->catalog()->View());
  auto phys = Planner::CreatePhysicalPlan(*log, db->catalog()->View()).value();

  // Exact pipeline topology (fuses `Limit + Sort` into `TopN`):
  //   TopN -> Distinct -> Projection -> Filter (HAVING) -> HashAgg ->
  //   HashJoin [LEFT] -> (Filter(d.id > 0) -> SeqScan/IndexScan(dept), SeqScan(emp))
  ASSERT_EQ(phys->kind, PhysicalPlanKind::TOP_N);
  const auto* topn = static_cast<const PhysicalTopNNode*>(phys.get());
  ASSERT_NE(topn->limit, nullptr);
  ASSERT_EQ(topn->limit->kind, BoundExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const BoundConstantExpr&>(*topn->limit).value.GetInt8(), 10);
  ASSERT_NE(topn->offset, nullptr);
  ASSERT_EQ(topn->offset->kind, BoundExprKind::CONSTANT);
  EXPECT_EQ(
      static_cast<const BoundConstantExpr&>(*topn->offset).value.GetInt8(), 2);

  ASSERT_EQ(topn->order_by.size(), 2u);
  EXPECT_TRUE(topn->order_by[0].is_desc);
  EXPECT_FALSE(topn->order_by[0].nulls_first);
  EXPECT_FALSE(ContainsAggregateExpr(topn->order_by[0].expr.get()));

  // Phase 4.2b eliminates the redundant `DISTINCT` above `GROUP BY d.name`
  // because `d.name` is already a strict unique key of the aggregate output.
  ASSERT_EQ(topn->children[0]->kind, PhysicalPlanKind::PROJECTION);
  const auto* proj =
      static_cast<const PhysicalProjectionNode*>(topn->children[0].get());
  for (const auto& e : proj->expressions) {
    EXPECT_FALSE(ContainsAggregateExpr(e.get()));
  }

  ASSERT_EQ(proj->children[0]->kind, PhysicalPlanKind::FILTER);
  const auto* having =
      static_cast<const PhysicalFilterNode*>(proj->children[0].get());
  EXPECT_FALSE(ContainsAggregateExpr(having->predicate.get()));

  ASSERT_EQ(having->children[0]->kind, PhysicalPlanKind::HASH_AGG);
  const auto* agg =
      static_cast<const PhysicalHashAggNode*>(having->children[0].get());
  EXPECT_EQ(agg->group_by.size(), 1u);
  EXPECT_EQ(agg->aggregates.size(), 2u);

  // Verify column pruning inside emp (only dept_id and sal needed; id & age pruned!).
  // Phase 4.2a EC range propagation pushes `d.id > 0` one-way into `emp` as a
  // `PhysicalFilterNode(e.dept_id > 0)` above `PhysicalSeqScanNode(emp)`.
  const auto* hj = static_cast<const PhysicalHashJoinNode*>(agg->children[0].get());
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
  EXPECT_EQ(static_cast<const PhysicalSeqScanNode*>(emp_scan)
                ->projected_col_indices,
            (std::vector<uint32_t>{1, 2}));  // dept_id, sal

  // Verify EXPLAIN cost + OperatorTelemetry rendering.
  std::vector<OperatorTelemetry> stats{
      {phys.get(), 4, 0.25},
      {agg, 12, 2.00},
      {hj, 50, 3.75},
  };
  std::string exp_an = Planner::FormatExplain(*phys, &stats);
  EXPECT_NE(exp_an.find("TopN"), std::string::npos) << exp_an;
  // Redundant `DISTINCT` over `GROUP BY d.name` is eliminated in Phase 4.2b.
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
    auto ob_log = Planner::OptimizeLogicalPlan(
        Planner::CreateLogicalPlan(*ob_bound).value(), db->catalog()->View());
    auto ob_phys = Planner::CreatePhysicalPlan(*ob_log, db->catalog()->View()).value();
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
