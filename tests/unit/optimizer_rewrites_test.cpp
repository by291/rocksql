// =============================================================================
// tests/unit/optimizer_rewrites_test.cpp — Optimizer Rewrites Unit
// Tests
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr_utils.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/analysis/equivalence_class.hpp"
#include "optimizer/analysis/expr_properties.hpp"
#include "optimizer/analysis/value_domain.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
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

QueryResult ExecOk(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::unique_ptr<LogicalPlanNode> BuildLogicalSql(Database& db,
                                                 std::string_view sql) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();
  return std::move(logical).value();
}

std::unique_ptr<LogicalPlanNode> OptimizeSql(Database& db, std::string_view sql,
                                             const OptimizerContext& ctx) {
  auto logical = BuildLogicalSql(db, sql);
  return Planner::OptimizeLogicalPlan(std::move(logical), ctx);
}

const LogicalPlanNode* FindFirstNode(const LogicalPlanNode* node,
                                     LogicalPlanKind kind) {
  if (node == nullptr) {
    return nullptr;
  }
  if (node->kind == kind) {
    return node;
  }
  for (const auto& ch : node->children) {
    if (const LogicalPlanNode* found = FindFirstNode(ch.get(), kind)) {
      return found;
    }
  }
  return nullptr;
}

TEST(OptimizerRewritesTest, OrCnfCommonFactorAndAbsorptionSafety) {
  auto dir = FreshTestDir("rocksql_p42a_cnf");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t (id INT PRIMARY KEY, a INT, b INT, c INT, d INT)");
  ExecOk(*sess,
         "INSERT INTO t VALUES "
         "(1, 1, 2, 0, 0), "
         "(2, 1, 0, 3, 0), "
         "(3, 1, 0, 0, 4), "
         "(4, 2, 2, 3, 4), "
         "(5, NULL, 2, 3, 4), "
         "(6, 1, NULL, NULL, NULL)");

  // 1. Two-way `(a = 1 AND b = 2) OR (a = 1 AND c = 3)` factors out `a = 1`
  //    as a top-level AND conjunct (`AND(a = 1, OR(b = 2, c = 3))`).
  {
    auto folded = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db, "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3)"));
    const auto* filt = static_cast<const LogicalFilter*>(
        FindFirstNode(folded.get(), LogicalPlanKind::FILTER));
    ASSERT_NE(filt, nullptr);
    ASSERT_NE(filt->predicate, nullptr);

    std::vector<const BoundExpr*> conjs;
    CollectAndConjuncts(filt->predicate.get(), &conjs);
    ASSERT_EQ(conjs.size(), 2u);
    EXPECT_EQ(conjs[0]->kind, BoundExprKind::BINARY);
    EXPECT_EQ(conjs[1]->kind, BoundExprKind::BOOL);
    EXPECT_EQ(static_cast<const BoundBoolExpr&>(*conjs[1]).op, BoolOp::OR);

    auto res =
        ExecOk(*sess,
               "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3) "
               "ORDER BY id");
    ASSERT_EQ(res.rows.size(), 2u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
  }

  // 2. Three-way `(a = 1 AND b = 2) OR (a = 1 AND c = 3) OR (a = 1 AND d = 4)`
  //    hoists `a = 1` out of all 3 branches.
  {
    auto folded = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db,
        "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3) "
        "OR (a = 1 AND d = 4)"));
    const auto* filt = static_cast<const LogicalFilter*>(
        FindFirstNode(folded.get(), LogicalPlanKind::FILTER));
    ASSERT_NE(filt, nullptr);

    std::vector<const BoundExpr*> conjs;
    CollectAndConjuncts(filt->predicate.get(), &conjs);
    ASSERT_EQ(conjs.size(), 2u);
    EXPECT_EQ(conjs[0]->kind, BoundExprKind::BINARY);
    EXPECT_EQ(conjs[1]->kind, BoundExprKind::BOOL);

    auto res =
        ExecOk(*sess,
               "SELECT id FROM t WHERE (a = 1 AND b = 2) OR (a = 1 AND c = 3) "
               "OR (a = 1 AND d = 4) ORDER BY id");
    ASSERT_EQ(res.rows.size(), 3u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 3);
  }

  // 3. Safe absorption: `(a = 1 AND b = 2) OR a = 1` simplifies cleanly to
  //    `a = 1` (exact 3VL equivalence even on NULL rows).
  {
    auto folded = FoldConstantsAndSimplifyPlan(BuildLogicalSql(
        *db, "SELECT id FROM t WHERE (a = 1 AND b = 2) OR a = 1"));
    const auto* filt = static_cast<const LogicalFilter*>(
        FindFirstNode(folded.get(), LogicalPlanKind::FILTER));
    ASSERT_NE(filt, nullptr);
    ASSERT_NE(filt->predicate, nullptr);
    EXPECT_EQ(filt->predicate->kind, BoundExprKind::BINARY);

    auto res = ExecOk(
        *sess, "SELECT id FROM t WHERE (a = 1 AND b = 2) OR a = 1 ORDER BY id");
    ASSERT_EQ(res.rows.size(), 4u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[1][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 3);
    EXPECT_EQ(res.rows[3][0].GetInt4(), 6);
  }

  // 4. Unsafe absorption guard (Review Focus #1):
  //    `x <> 0 OR (x <> 0 AND 10 / y > 1)` on `(x = 1, y = 0)` MUST keep
  //    short-circuiting on `x <> 0` without raising `22012` division by zero!
  {
    ExecOk(*sess, "CREATE TABLE guard_t (id INT PRIMARY KEY, x INT, y INT)");
    ExecOk(*sess, "INSERT INTO guard_t VALUES (1, 1, 0)");

    auto res = ExecOk(
        *sess,
        "SELECT id FROM guard_t WHERE x <> 0 OR (x <> 0 AND 10 / y > 1)");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
  }

  // 5. Preceding unsafe conjunct barrier (Review Focus #1):
  //    `(10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)` on `(x = 0, a = 0, b = 2)`
  //    MUST NOT hoist `a = 1` ahead of `10 / x > 1` (still raises `22012`).
  {
    ExecOk(*sess,
           "CREATE TABLE fault_t (id INT PRIMARY KEY, x INT, a INT, b INT)");
    ExecOk(*sess, "INSERT INTO fault_t VALUES (1, 0, 0, 2)");

    auto err = sess->Execute(
        "SELECT id FROM fault_t "
        "WHERE (10 / x > 1 AND a = 1) OR (a = 1 AND b = 2)");
    ASSERT_FALSE(err.ok());
    EXPECT_EQ(err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 6. Complete 27-entry SQL 3VL truth-table parity for
  //    `(a = 1 AND b = 1) OR (a = 1 AND c = 1)` including `IS NULL` / `NOT`.
  {
    ExecOk(*sess, "CREATE TABLE tv3 (v INT)");
    ExecOk(*sess, "INSERT INTO tv3 VALUES (NULL), (0), (1)");

    auto factored =
        ExecOk(*sess,
               "SELECT a.v, b.v, c.v, "
               "  ((a.v = 1 AND b.v = 1) OR (a.v = 1 AND c.v = 1)) AS r "
               "FROM tv3 a, tv3 b, tv3 c "
               "ORDER BY a.v NULLS FIRST, b.v NULLS FIRST, c.v NULLS FIRST");
    ASSERT_EQ(factored.rows.size(), 27u);

    auto manual =
        ExecOk(*sess,
               "SELECT a.v, b.v, c.v, "
               "  (a.v = 1 AND (b.v = 1 OR c.v = 1)) AS r "
               "FROM tv3 a, tv3 b, tv3 c "
               "ORDER BY a.v NULLS FIRST, b.v NULLS FIRST, c.v NULLS FIRST");
    ASSERT_EQ(manual.rows.size(), 27u);

    for (size_t i = 0; i < 27; ++i) {
      EXPECT_EQ(factored.rows[i][3].IsNull(), manual.rows[i][3].IsNull())
          << "3VL mismatch at row " << i;
      if (!factored.rows[i][3].IsNull()) {
        EXPECT_EQ(factored.rows[i][3].GetBool(), manual.rows[i][3].GetBool())
            << "3VL value mismatch at row " << i;
      }
    }
  }
}

TEST(OptimizerRewritesTest, CrossAggregateSubqueryDistinctPushdown) {
  auto dir = FreshTestDir("rocksql_p42a_agg_subq");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t (id INT PRIMARY KEY, a INT, b INT, c INT, v INT)");
  ExecOk(*sess,
         "INSERT INTO t VALUES "
         "(1, 1, 10, 100, 5), (2, 1, 10, 200, 7), "
         "(3, 2, 20, 100, 9), (4, 0, 30, 300, 1)");
  ExecOk(*sess,
         "CREATE TABLE fp (id INT PRIMARY KEY, f DOUBLE PRECISION, v INT)");
  ExecOk(*sess, "INSERT INTO fp VALUES (1, -0.0, 1), (2, 0.0, 2), (3, 1.5, 4)");

  // 1. Plain `GROUP BY a HAVING a = 1` pushes `a = 1` below `LogicalAggregate`.
  {
    auto pushed = PushDownPredicatesInPlan(
        BuildLogicalSql(*db, "SELECT a, SUM(v) FROM t GROUP BY a HAVING a = 1"),
        nullptr);
    const auto* agg = FindFirstNode(pushed.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg, nullptr);
    ASSERT_FALSE(agg->children.empty());
    EXPECT_NE(FindFirstNode(agg->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto res = ExecOk(*sess, "SELECT a, SUM(v) FROM t GROUP BY a HAVING a = 1");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 12);
  }

  // 2. Derived table with `GROUP BY`: outer `sub.a = 1` pushes below
  //    `LogicalAggregate`, while aggregate predicate `sub.s > 10` stays above.
  {
    auto pushed = PushDownPredicatesInPlan(
        BuildLogicalSql(
            *db,
            "SELECT * FROM (SELECT a, SUM(v) AS s FROM t GROUP BY a) sub "
            "WHERE sub.a = 1 AND sub.s > 10"),
        nullptr);
    const auto* agg = FindFirstNode(pushed.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg, nullptr);
    EXPECT_NE(FindFirstNode(agg->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto res =
        ExecOk(*sess,
               "SELECT a, s FROM (SELECT a, SUM(v) AS s FROM t GROUP BY a) sub "
               "WHERE sub.a = 1 AND sub.s > 10");
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][1].GetInt8(), 12);
  }

  // 3. `GROUPING SETS ((a, b), (a, c))`: `a` is in every grouping set (pushes),
  //    while `b` and `c` are NOT in every set (must stay above `Aggregate`).
  {
    auto pushed_a = PushDownPredicatesInPlan(
        BuildLogicalSql(*db,
                        "SELECT a, b, c, SUM(v) FROM t "
                        "GROUP BY GROUPING SETS ((a, b), (a, c)) HAVING a = 1"),
        nullptr);
    const auto* agg_a =
        FindFirstNode(pushed_a.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_a, nullptr);
    EXPECT_NE(FindFirstNode(agg_a->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto pushed_b = PushDownPredicatesInPlan(
        BuildLogicalSql(
            *db,
            "SELECT a, b, c, SUM(v) FROM t "
            "GROUP BY GROUPING SETS ((a, b), (a, c)) HAVING b = 10"),
        nullptr);
    const auto* agg_b =
        FindFirstNode(pushed_b.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_b, nullptr);
    EXPECT_EQ(FindFirstNode(agg_b->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
  }

  // 4. `ROLLUP(a, b)`: empty grand-total set `()` omits `a` -> `a = 1` MUST NOT
  //    push below `LogicalAggregate`!
  {
    auto pushed = PushDownPredicatesInPlan(
        BuildLogicalSql(
            *db,
            "SELECT a, b, SUM(v) FROM t GROUP BY ROLLUP(a, b) HAVING a = 1"),
        nullptr);
    const auto* agg = FindFirstNode(pushed.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg, nullptr);
    EXPECT_EQ(FindFirstNode(agg->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
  }

  // 5. Global scalar `SELECT COUNT(*) FROM t HAVING FALSE` MUST return 0 rows
  //    (never push 0-ref `FALSE` below `LogicalAggregate`!).
  {
    auto res = ExecOk(*sess, "SELECT COUNT(*) FROM t HAVING FALSE");
    EXPECT_TRUE(res.rows.empty());
  }

  // 6. Faulting `HAVING COUNT(*) > 5 AND 10 / a > 1`: `a = 0` has count 1 so
  //    `10 / a > 1` MUST stay above `Aggregate` and never raise `22012`.
  {
    auto res = ExecOk(*sess,
                      "SELECT a, COUNT(*) FROM t GROUP BY a HAVING COUNT(*) > "
                      "5 AND 10 / a > 1");
    EXPECT_TRUE(res.rows.empty());
  }

  // 7. Non-exact `FLOAT8` grouping key:
  //    - `HAVING f::TEXT = '-0'` is representation-sensitive -> stays above.
  //    - `HAVING f > 0.0` is SQL-equality congruent -> pushes below!
  {
    auto pushed_txt = PushDownPredicatesInPlan(
        BuildLogicalSql(
            *db, "SELECT f, SUM(v) FROM fp GROUP BY f HAVING f::TEXT = '-0'"),
        nullptr);
    const auto* agg_txt =
        FindFirstNode(pushed_txt.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_txt, nullptr);
    EXPECT_EQ(
        FindFirstNode(agg_txt->children[0].get(), LogicalPlanKind::FILTER),
        nullptr);

    auto pushed_gt = PushDownPredicatesInPlan(
        BuildLogicalSql(*db,
                        "SELECT f, SUM(v) FROM fp GROUP BY f HAVING f > 0.0"),
        nullptr);
    const auto* agg_gt =
        FindFirstNode(pushed_gt.get(), LogicalPlanKind::AGGREGATE);
    ASSERT_NE(agg_gt, nullptr);
    EXPECT_NE(FindFirstNode(agg_gt->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
  }

  // 8. `LogicalDistinct` keeps `VOLATILE` (`random()`) and representation-
  //    sensitive `f::TEXT = '-0'` above `LogicalDistinct`.
  {
    auto pushed_vol = PushDownPredicatesInPlan(
        BuildLogicalSql(
            *db,
            "SELECT * FROM (SELECT DISTINCT a FROM t) d WHERE random() < 2.0"),
        nullptr);
    const auto* dist_v =
        FindFirstNode(pushed_vol.get(), LogicalPlanKind::DISTINCT);
    ASSERT_NE(dist_v, nullptr);
    EXPECT_EQ(FindFirstNode(dist_v->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto pushed_fp = PushDownPredicatesInPlan(
        BuildLogicalSql(*db,
                        "SELECT * FROM (SELECT DISTINCT f FROM fp) d WHERE "
                        "d.f::TEXT = '-0'"),
        nullptr);
    const auto* dist_f =
        FindFirstNode(pushed_fp.get(), LogicalPlanKind::DISTINCT);
    ASSERT_NE(dist_f, nullptr);
    EXPECT_EQ(FindFirstNode(dist_f->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
  }
}

TEST(OptimizerRewritesTest, CrossUnionSetOpAndAutoMaterializedCtePushdown) {
  auto dir = FreshTestDir("rocksql_p42a_union_cte");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t1 (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "INSERT INTO t1 VALUES (0, 0), (1, 10), (2, 20), (3, 30)");
  ExecOk(*sess, "INSERT INTO t2 VALUES (0, 0), (2, 20), (4, 40)");
  ExecOk(*sess, "CREATE SEQUENCE cte_push_seq START 1");

  // 1. `UNION ALL` derived table pushes `id = 2` into BOTH branches.
  {
    auto pushed = PushDownPredicatesInPlan(
        BuildLogicalSql(*db,
                        "SELECT * FROM (SELECT id, v FROM t1 UNION ALL SELECT "
                        "id, v FROM t2) u "
                        "WHERE u.id = 2"),
        nullptr);
    const auto* un = FindFirstNode(pushed.get(), LogicalPlanKind::UNION);
    ASSERT_NE(un, nullptr);
    ASSERT_EQ(un->children.size(), 2u);
    EXPECT_NE(FindFirstNode(un->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
    EXPECT_NE(FindFirstNode(un->children[1].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto res = ExecOk(*sess,
                      "SELECT id, v FROM ("
                      "  SELECT id, v FROM t1 UNION ALL SELECT id, v FROM t2"
                      ") u WHERE u.id = 2");
    ASSERT_EQ(res.rows.size(), 2u);
  }

  // 2. Outer guard over `Subquery(Union)` (Review Focus #2):
  //    `EXISTS (... FALSE)` stays above `Subquery`; `has_above_guard` MUST
  //    block pushing `10 / u.id > 1` into `t1`/`t2` so `id = 0` never faults!
  {
    auto res = ExecOk(
        *sess,
        "SELECT id FROM (SELECT id FROM t1 UNION ALL SELECT id FROM t2) u "
        "WHERE EXISTS (SELECT 1 FROM t1 WHERE FALSE) AND 10 / u.id > 1");
    EXPECT_TRUE(res.rows.empty());
  }

  // 3. `INTERSECT` and `EXCEPT`:
  //    - Safe exact predicate `id = 2` pushes into both children.
  //    - Faulting `10 / id > 1` stays above `EXCEPT` (unmatched `0` on RHS does
  //      not throw `22012`).
  //    - Representation-sensitive `f::TEXT = '-0'` stays above `EXCEPT`.
  {
    auto pushed_inter = PushDownPredicatesInPlan(
        BuildLogicalSql(
            *db,
            "SELECT * FROM (SELECT id FROM t1 INTERSECT SELECT id FROM t2) s "
            "WHERE s.id = 2"),
        nullptr);
    const auto* so = FindFirstNode(pushed_inter.get(), LogicalPlanKind::SET_OP);
    ASSERT_NE(so, nullptr);
    ASSERT_EQ(so->children.size(), 2u);
    EXPECT_NE(FindFirstNode(so->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
    EXPECT_NE(FindFirstNode(so->children[1].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto res_exc = ExecOk(
        *sess,
        "SELECT x FROM (VALUES (2) EXCEPT VALUES (0)) s(x) WHERE 10 / x > 1");
    ASSERT_EQ(res_exc.rows.size(), 1u);
    EXPECT_EQ(res_exc.rows[0][0].GetInt4(), 2);

    auto res_fp_exc = ExecOk(*sess,
                             "SELECT f FROM ("
                             "  VALUES (-0.0::DOUBLE PRECISION) EXCEPT VALUES "
                             "(0.0::DOUBLE PRECISION)"
                             ") s(f) WHERE f::TEXT = '-0'");
    EXPECT_TRUE(res_fp_exc.rows.empty());
  }

  // 4. Explicit `AS MATERIALIZED` strictly preserves its optimization fence
  //    (`explicit_materialized == true`, zero pushdown into producer).
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db,
                           "WITH c AS MATERIALIZED (SELECT id, v FROM t1) "
                           "SELECT v FROM c WHERE id = 2",
                           ctx);
    const auto* anc = static_cast<const LogicalCteAnchor*>(
        FindFirstNode(opt.get(), LogicalPlanKind::CTE_ANCHOR));
    ASSERT_NE(anc, nullptr);
    EXPECT_TRUE(anc->explicit_materialized);
    EXPECT_EQ(FindFirstNode(anc->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
  }

  // 5. Auto-materialized CTE (`explicit_materialized == false`):
  //    (a) Single-consumer after branch pruning pushes `id = 2` into producer
  //        and removes the consumer filter.
  //    (b) Multi-consumer common filter (`c1.v > 10 AND c2.v > 10`) hoists
  //        `v > 10` into producer while keeping non-common filters on consumers.
  //    (c) Volatile producer (`nextval`) is NEVER penetrated.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    // Keep auto-materialized CTE anchors intact to verify Stage 2 predicate
    // pushdown into `LogicalCteAnchor` (prior to CBO inlining).
    ctx.config.toggles.enable_cost_based_cte = false;

    // (a) Two-ref DEFAULT CTE where second branch folds to empty via FALSE ->
    //     only one live `LogicalCteScan(c)` survives, so `id = 2` hoists!
    auto single_opt = OptimizeSql(*db,
                                  "WITH c AS (SELECT id, v FROM t1) "
                                  "SELECT id, v FROM c WHERE id = 2 "
                                  "UNION ALL "
                                  "SELECT id, v FROM c WHERE FALSE",
                                  ctx);
    const auto* anc1 = static_cast<const LogicalCteAnchor*>(
        FindFirstNode(single_opt.get(), LogicalPlanKind::CTE_ANCHOR));
    ASSERT_NE(anc1, nullptr);
    EXPECT_FALSE(anc1->explicit_materialized);
    // `id = 2` hoisted into producer!
    EXPECT_NE(FindFirstNode(anc1->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    // (b) Multi-consumer common filter hoists `v > 10` into producer.
    auto multi_opt =
        OptimizeSql(*db,
                    "WITH c AS (SELECT id, v FROM t1) "
                    "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id "
                    "WHERE c1.v > 10 AND c2.v > 10",
                    ctx);
    const auto* anc2 = static_cast<const LogicalCteAnchor*>(
        FindFirstNode(multi_opt.get(), LogicalPlanKind::CTE_ANCHOR));
    ASSERT_NE(anc2, nullptr);
    EXPECT_NE(FindFirstNode(anc2->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    auto multi_res =
        ExecOk(*sess,
               "WITH c AS (SELECT id, v FROM t1) "
               "SELECT c1.id, c2.id FROM c c1 JOIN c c2 ON c1.id = c2.id "
               "WHERE c1.v > 10 AND c2.v > 10 ORDER BY c1.id");
    ASSERT_EQ(multi_res.rows.size(), 2u);
    EXPECT_EQ(multi_res.rows[0][0].GetInt4(), 2);
    EXPECT_EQ(multi_res.rows[1][0].GetInt4(), 3);

    // (c) Volatile producer (`nextval`) is NEVER penetrated.
    auto vol_opt = OptimizeSql(
        *db,
        "WITH c AS (SELECT id, nextval('cte_push_seq') AS seq FROM t1) "
        "SELECT c1.id, c2.seq FROM c c1 JOIN c c2 ON c1.id = c2.id "
        "WHERE c1.id = 2 AND c2.id = 2",
        ctx);
    const auto* anc3 = static_cast<const LogicalCteAnchor*>(
        FindFirstNode(vol_opt.get(), LogicalPlanKind::CTE_ANCHOR));
    ASSERT_NE(anc3, nullptr);
    EXPECT_EQ(FindFirstNode(anc3->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);
  }

  // 6. Auto-materialized CTE also referenced inside an un-decorrelated
  //    `BoundSubqueryExpr` (Review Focus #3) MUST NOT treat the single
  //    top-level `LogicalCteScan` as the sole consumer!
  {
    auto res = ExecOk(
        *sess,
        "WITH c AS (SELECT id, v FROM t1) "
        "SELECT c.id FROM c "
        "WHERE c.id = 2 AND EXISTS (SELECT 1 FROM c c_in WHERE c_in.id = 3)");
    // If `c.id = 2` were wrongly hoisted into producer `c`, `c_in.id = 3` would
    // see 0 rows and return empty instead of row `2`!
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 2);
  }
}

TEST(OptimizerRewritesTest,
     EquivalenceClassRangePropagationContradictionsAndCteIdempotency) {
  auto dir = FreshTestDir("rocksql_p42a_ec_range");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t1 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, k INT, v INT)");
  ExecOk(*sess, "CREATE INDEX idx_t1_k ON t1(k)");
  ExecOk(*sess, "CREATE INDEX idx_t2_k ON t2(k)");
  ExecOk(*sess,
         "INSERT INTO t1 SELECT g, g, g FROM generate_series(1, 300) AS g");
  ExecOk(*sess,
         "INSERT INTO t2 SELECT g, g, g FROM generate_series(1, 300) AS g");
  ExecOk(*sess, "ANALYZE t1");
  ExecOk(*sess, "ANALYZE t2");

  // 1. Direct `EquivalenceClassSet` range tightening, contradiction, and
  //    tight-point (`>= 5 AND <= 5 -> = 5`) tests.
  {
    const ColumnBinding a{1, 0};
    const ColumnBinding b{2, 0};
    const LogicalType i4{TypeId::INT4};

    EquivalenceClassSet ec;
    EXPECT_TRUE(ec.AddColumnEquality(a, i4, "a", b, i4, "b"));
    EXPECT_TRUE(
        ec.AddRangeBound(a, i4, "a", BinaryOp::GTE, Value::MakeInt4(10)));
    const EquivalenceClass* cls = ec.GetClass(*ec.FindClassId(b));
    ASSERT_NE(cls, nullptr);
    ASSERT_TRUE(cls->lower_bound.has_value());
    EXPECT_EQ(cls->lower_bound->value.GetInt4(), 10);
    EXPECT_TRUE(cls->lower_bound->inclusive);
    EXPECT_FALSE(ec.HasAnyContradiction());

    // Tighten `>= 10` -> `> 10` -> `>= 20`.
    EXPECT_TRUE(
        ec.AddRangeBound(b, i4, "b", BinaryOp::GT, Value::MakeInt4(10)));
    EXPECT_FALSE(cls->lower_bound->inclusive);
    EXPECT_TRUE(
        ec.AddRangeBound(a, i4, "a", BinaryOp::GTE, Value::MakeInt4(20)));
    EXPECT_EQ(cls->lower_bound->value.GetInt4(), 20);
    EXPECT_TRUE(cls->lower_bound->inclusive);

    // Contradiction: `>= 20` and `<= 19`.
    EXPECT_TRUE(
        ec.AddRangeBound(b, i4, "b", BinaryOp::LTE, Value::MakeInt4(19)));
    EXPECT_TRUE(ec.HasAnyContradiction());

    // Strict-boundary contradiction: `a > 5 AND b <= 5`.
    EquivalenceClassSet ec_strict;
    EXPECT_TRUE(ec_strict.AddColumnEquality(a, i4, "a", b, i4, "b"));
    EXPECT_TRUE(
        ec_strict.AddRangeBound(a, i4, "a", BinaryOp::GT, Value::MakeInt4(5)));
    EXPECT_TRUE(
        ec_strict.AddRangeBound(b, i4, "b", BinaryOp::LTE, Value::MakeInt4(5)));
    EXPECT_TRUE(ec_strict.HasAnyContradiction());

    // Constant vs bound contradiction: `a = 5 AND b > 5`.
    EquivalenceClassSet ec_const_bad;
    EXPECT_TRUE(ec_const_bad.AddColumnEquality(a, i4, "a", b, i4, "b"));
    EXPECT_TRUE(
        ec_const_bad.AddConstantEquality(a, i4, "a", Value::MakeInt4(5)));
    EXPECT_TRUE(ec_const_bad.AddRangeBound(b, i4, "b", BinaryOp::GT,
                                           Value::MakeInt4(5)));
    EXPECT_TRUE(ec_const_bad.HasAnyContradiction());

    // Tight point: `a >= 5 AND b <= 5` pins constant `5` without contradiction.
    EquivalenceClassSet ec_pin;
    EXPECT_TRUE(ec_pin.AddColumnEquality(a, i4, "a", b, i4, "b"));
    EXPECT_TRUE(
        ec_pin.AddRangeBound(a, i4, "a", BinaryOp::GTE, Value::MakeInt4(5)));
    EXPECT_TRUE(
        ec_pin.AddRangeBound(b, i4, "b", BinaryOp::LTE, Value::MakeInt4(5)));
    EXPECT_FALSE(ec_pin.HasAnyContradiction());
    const EquivalenceClass* pin_cls = ec_pin.GetClass(*ec_pin.FindClassId(a));
    ASSERT_NE(pin_cls, nullptr);
    ASSERT_EQ(pin_cls->constants.size(), 1u);
    EXPECT_EQ(pin_cls->constants[0].GetInt4(), 5);

    // Non-orderable types (`BOOLEAN`, `JSONB`) are rejected cleanly.
    EquivalenceClassSet ec_nonord;
    EXPECT_FALSE(ec_nonord.AddRangeBound(a, LogicalType{TypeId::BOOLEAN},
                                         "flag", BinaryOp::GT,
                                         Value::MakeBool(false)));
  }

  // 2. Plan-level `INNER JOIN` range propagation: `a.k >= 290 AND a.k <= 295`
  //    propagates to `b.k` so BOTH `t1` and `t2` select `idx_t*_k` `IndexScan`!
  {
    OptimizerStats stats;
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.stats = &stats;

    auto opt = OptimizeSql(*db,
                           "SELECT a.id, b.id FROM t1 a JOIN t2 b ON a.k = b.k "
                           "WHERE a.k >= 290 AND a.k <= 295",
                           ctx);
    EXPECT_TRUE(stats.rewrite_converged);

    auto phys = Planner::CreatePhysicalPlan(*opt, ctx).value();
    size_t idx_scans = 0;
    std::function<void(const PhysicalPlanNode*)> count_idx =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr)
            return;
          if (n->kind == PhysicalPlanKind::INDEX_SCAN)
            ++idx_scans;
          for (const auto& ch : n->children)
            count_idx(ch.get());
        };
    count_idx(phys.get());
    EXPECT_EQ(idx_scans, 2u);

    auto res = ExecOk(*sess,
                      "SELECT a.id, b.id FROM t1 a JOIN t2 b ON a.k = b.k "
                      "WHERE a.k >= 290 AND a.k <= 295 ORDER BY a.id");
    ASSERT_EQ(res.rows.size(), 6u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 290);
    EXPECT_EQ(res.rows[5][0].GetInt4(), 295);
  }

  // 3. Cross-table range contradiction in `INNER JOIN` folds to empty `Values`.
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db,
                           "SELECT a.id, b.id FROM t1 a JOIN t2 b ON a.k = b.k "
                           "WHERE a.k > 50 AND b.k <= 50",
                           ctx);
    const auto* vals = static_cast<const LogicalValues*>(
        FindFirstNode(opt.get(), LogicalPlanKind::VALUES));
    ASSERT_NE(vals, nullptr);
    EXPECT_TRUE(vals->rows.empty());
  }

  // 4. One-way `LEFT JOIN` isolation:
  //    - `WHERE a.k >= 295` propagates `b.k >= 295` into nullable `t2`.
  //    - `ON a.k = b.k AND b.k >= 295` NEVER propagates into preserved `t1`.
  //    - Contradicting `ON a.k = b.k AND a.k > 10 AND b.k < 5` sets `ON FALSE`
  //      and preserves all rows of `t1`!
  {
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();

    auto opt_left =
        OptimizeSql(*db,
                    "SELECT a.id, b.id FROM t1 a LEFT JOIN t2 b ON a.k = b.k "
                    "WHERE a.k >= 295",
                    ctx);
    const auto* lj = FindFirstNode(opt_left.get(), LogicalPlanKind::JOIN);
    ASSERT_NE(lj, nullptr);
    EXPECT_NE(FindFirstNode(lj->children[1].get(), LogicalPlanKind::FILTER),
              nullptr);
    auto phys_left = Planner::CreatePhysicalPlan(*opt_left, ctx).value();
    size_t left_idx_scans = 0;
    std::function<void(const PhysicalPlanNode*)> count_left_idx =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr)
            return;
          if (n->kind == PhysicalPlanKind::INDEX_SCAN)
            ++left_idx_scans;
          for (const auto& ch : n->children)
            count_left_idx(ch.get());
        };
    count_left_idx(phys_left.get());
    EXPECT_EQ(left_idx_scans, 2u);

    auto res_on_only = ExecOk(*sess,
                              "SELECT COUNT(*) FROM t1 a LEFT JOIN t2 b "
                              "ON a.k = b.k AND b.k >= 295");
    ASSERT_EQ(res_on_only.rows.size(), 1u);
    EXPECT_EQ(res_on_only.rows[0][0].GetInt8(), 300);

    auto res_contra =
        ExecOk(*sess,
               "SELECT COUNT(*), COUNT(b.id) FROM t1 a LEFT JOIN t2 b "
               "ON a.k = b.k AND a.k > 10 AND b.k < 5");
    ASSERT_EQ(res_contra.rows.size(), 1u);
    EXPECT_EQ(res_contra.rows[0][0].GetInt8(), 300);
    EXPECT_EQ(res_contra.rows[0][1].GetInt8(), 0);
  }

  // 5. Stage 2 CTE producer anti-duplication (Review Focus #4):
  //    Auto-materialized CTE joined on `a.k = c.k AND a.k >= 290`:
  //    `c.k >= 290` is hoisted into the CTE producer, ZERO duplicate
  //    `LogicalFilter` stays atop `LogicalCteScan`, and `rewrite_converged` is
  //    true!
  {
    OptimizerStats stats;
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.stats = &stats;
    // Keep auto-materialized CTE anchor intact to verify Stage 2 pushdown
    // idempotency (prior to CBO inlining of 1-ref anchors).
    ctx.config.toggles.enable_cost_based_cte = false;

    auto opt =
        OptimizeSql(*db,
                    "WITH c AS (SELECT id, k FROM t2) "
                    "SELECT a.id, c1.id FROM t1 a JOIN c c1 ON a.k = c1.k "
                    "WHERE a.k >= 290 "
                    "UNION ALL "
                    "SELECT a.id, c2.id FROM t1 a JOIN c c2 ON a.k = c2.k "
                    "WHERE FALSE",
                    ctx);
    EXPECT_TRUE(stats.rewrite_converged);

    const auto* anc = static_cast<const LogicalCteAnchor*>(
        FindFirstNode(opt.get(), LogicalPlanKind::CTE_ANCHOR));
    ASSERT_NE(anc, nullptr);
    // Producer received `k >= 290` as a pushed `LogicalFilter`.
    EXPECT_NE(FindFirstNode(anc->children[0].get(), LogicalPlanKind::FILTER),
              nullptr);

    // No redundant `LogicalFilter` sits directly atop `LogicalCteScan(c)`.
    bool filter_directly_on_cte_scan = false;
    std::function<void(const LogicalPlanNode*)> check_dup =
        [&](const LogicalPlanNode* n) {
          if (n == nullptr)
            return;
          if (n->kind == LogicalPlanKind::FILTER && !n->children.empty() &&
              n->children[0] != nullptr &&
              n->children[0]->kind == LogicalPlanKind::CTE_SCAN) {
            filter_directly_on_cte_scan = true;
          }
          for (const auto& ch : n->children)
            check_dup(ch.get());
        };
    check_dup(anc->children[1].get());
    EXPECT_FALSE(filter_directly_on_cte_scan);
  }
}

TEST(OptimizerRewritesTest, LargeInAndNotInHashJoinRewriteAndGuards) {
  auto dir = FreshTestDir("rocksql_p42a_large_in");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess, "CREATE TABLE t (id INT PRIMARY KEY, u INT, v INT)");
  ExecOk(*sess,
         "INSERT INTO t SELECT g, "
         "CASE WHEN g % 50 = 0 THEN NULL ELSE g END, g "
         "FROM generate_series(1, 1500) AS g");
  ExecOk(*sess, "ANALYZE t");

  auto make_int_list = [](int start, int end, bool add_null = false) {
    std::string s;
    for (int i = start; i <= end; ++i) {
      if (!s.empty())
        s += ", ";
      s += std::to_string(i);
    }
    if (add_null) {
      s += ", NULL";
    }
    return s;
  };

  auto has_join_type = [](const LogicalPlanNode* root, JoinType target) {
    bool found = false;
    std::function<void(const LogicalPlanNode*)> walk =
        [&](const LogicalPlanNode* n) {
          if (n == nullptr || found)
            return;
          if (n->kind == LogicalPlanKind::JOIN &&
              static_cast<const LogicalJoin&>(*n).join_type == target) {
            found = true;
            return;
          }
          for (const auto& ch : n->children)
            walk(ch.get());
        };
    walk(root);
    return found;
  };

  // 1. Unindexed `u IN (1..100)` (`>= 64`) rewrites to `LogicalJoin(SEMI)`
  //    over `LogicalValues`, and matches exact rows (excluding `u IS NULL`).
  {
    const std::string sql =
        "SELECT id FROM t WHERE u IN (" + make_int_list(1, 100) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_TRUE(has_join_type(opt.get(), JoinType::SEMI));
    EXPECT_NE(FindFirstNode(opt.get(), LogicalPlanKind::VALUES), nullptr);

    auto res = ExecOk(*sess, sql);
    // 1..100 has 50 and 100 set to NULL -> 98 matching rows.
    EXPECT_EQ(res.rows.size(), 98u);
  }

  // 2. Indexed PK `id IN (1..100)` (`<= 1024`) stays multi-range `IndexScan`
  //    (NOT rewritten to `SEMI` join!).
  {
    const std::string sql =
        "SELECT id FROM t WHERE id IN (" + make_int_list(1, 100) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_FALSE(has_join_type(opt.get(), JoinType::SEMI));
    auto phys = Planner::CreatePhysicalPlan(*opt, ctx).value();
    const std::string explain = Planner::FormatExplain(*phys);
    EXPECT_NE(explain.find("IndexScan"), std::string::npos) << explain;
  }

  // 3. Oversized PK `id IN (1..1200)` (`> 1024`) rewrites to `SEMI` join over
  //    `LogicalValues(1200)` and returns exact 1200 rows.
  {
    const std::string sql =
        "SELECT COUNT(*) FROM t WHERE id IN (" + make_int_list(1, 1200) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_TRUE(has_join_type(opt.get(), JoinType::SEMI));

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 1200);
  }

  // 4. Duplicate constants (`u IN (1, 1, ..., 1)` x 100) deduplicate to 1 (<64)
  //    and do NOT rewrite to `SEMI` join.
  {
    std::string dups;
    for (int i = 0; i < 100; ++i) {
      if (i > 0)
        dups += ", ";
      dups += "1";
    }
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt =
        OptimizeSql(*db, "SELECT id FROM t WHERE u IN (" + dups + ")", ctx);
    EXPECT_FALSE(has_join_type(opt.get(), JoinType::SEMI));
  }

  // 5. `enable_hashjoin = false` disables `SEMI`/`ANTI` rewrite completely.
  {
    const std::string sql =
        "SELECT id FROM t WHERE u IN (" + make_int_list(1, 100) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.config.toggles.enable_hashjoin = false;
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_FALSE(has_join_type(opt.get(), JoinType::SEMI));
  }

  // 6. `IN` with `NULL`: `u IN (1..80, NULL)` rewrites to `SEMI` over 80
  //    non-NULL values; `u IS NULL` rows are rejected (50 is NULL -> 79 rows).
  {
    const std::string sql = "SELECT COUNT(*) FROM t WHERE u IN (" +
                            make_int_list(1, 80, /*add_null=*/true) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_TRUE(has_join_type(opt.get(), JoinType::SEMI));

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt8(), 79);
  }

  // 7. `NOT IN` without `NULL`: `u NOT IN (1..80)` rewrites to `ANTI` join
  //    with `u IS NOT NULL` guard and strictly excludes all 30 `u IS NULL` rows!
  {
    const std::string sql =
        "SELECT COUNT(*) FROM t WHERE u NOT IN (" + make_int_list(1, 80) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, sql, ctx);
    EXPECT_TRUE(has_join_type(opt.get(), JoinType::ANTI));

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 1u);
    // 1500 total - 30 NULLs (multiples of 50) - 79 matched non-NULLs = 1391.
    EXPECT_EQ(res.rows[0][0].GetInt8(), 1391);
  }

  // 8. `NOT IN` with `NULL`:
  //    (a) Pure `u NOT IN (1..80, NULL)` folds to empty `LogicalValues` (0 rows).
  //    (b) With unsafe sibling `u NOT IN (1, NULL) AND 10 / v > 1` on `(u=2,v=0)`
  //        MUST NOT fold to `FALSE` (still raises `22012`!).
  {
    const std::string sql = "SELECT id FROM t WHERE u NOT IN (" +
                            make_int_list(1, 80, /*add_null=*/true) + ")";
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    auto opt = OptimizeSql(*db, sql, ctx);
    const auto* vals = static_cast<const LogicalValues*>(
        FindFirstNode(opt.get(), LogicalPlanKind::VALUES));
    ASSERT_NE(vals, nullptr);
    EXPECT_TRUE(vals->rows.empty());

    auto res = ExecOk(*sess, sql);
    EXPECT_TRUE(res.rows.empty());

    ExecOk(*sess, "CREATE TABLE ni_fault (id INT PRIMARY KEY, u INT, v INT)");
    ExecOk(*sess, "INSERT INTO ni_fault VALUES (1, 2, 0)");
    auto err = sess->Execute(
        "SELECT id FROM ni_fault WHERE u NOT IN (1, NULL) AND 10 / v > 1");
    ASSERT_FALSE(err.ok());
    EXPECT_EQ(err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 9. Faulting LHS + guard ordering (Review Focus #5):
  //    - `x <> 0 AND (10 / x) IN (1..80)` MUST NOT rewrite faulting LHS and
  //      must NOT throw `22012` on `x = 0`.
  //    - `10 / x > 1 AND u IN (1..80)` MUST keep `10 / x > 1` below `SEMI`
  //      so `(x = 0, u = 999)` still raises `22012`!
  {
    ExecOk(*sess, "CREATE TABLE lhs_guard (id INT PRIMARY KEY, x INT, u INT)");
    ExecOk(*sess, "INSERT INTO lhs_guard VALUES (1, 0, 999), (2, 2, 5)");

    const std::string list80 = make_int_list(1, 80);
    auto ok_res = ExecOk(
        *sess, "SELECT id FROM lhs_guard WHERE x <> 0 AND (10 / x) IN (" +
                   list80 + ")");
    ASSERT_EQ(ok_res.rows.size(), 1u);
    EXPECT_EQ(ok_res.rows[0][0].GetInt4(), 2);

    auto err_res = sess->Execute(
        "SELECT id FROM lhs_guard WHERE 10 / x > 1 AND u IN (" + list80 + ")");
    ASSERT_FALSE(err_res.ok());
    EXPECT_EQ(err_res.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 10. Sort-elimination preservation (Review Focus #5):
  //     `SELECT id, u FROM t WHERE u IN (1..80) ORDER BY id LIMIT 5` keeps
  //     PK-ordered streaming `Limit` (NO `TopN` or `Sort` in `EXPLAIN`!).
  {
    const std::string sql = "SELECT id, u FROM t WHERE u IN (" +
                            make_int_list(1, 80) + ") ORDER BY id LIMIT 5";
    auto exp_res = ExecOk(*sess, "EXPLAIN " + sql);
    std::string explain;
    for (const auto& r : exp_res.rows) {
      explain += r[0].GetText() + "\n";
    }
    EXPECT_EQ(explain.find("TopN"), std::string::npos) << explain;
    EXPECT_EQ(explain.find("Sort"), std::string::npos) << explain;

    auto res = ExecOk(*sess, sql);
    ASSERT_EQ(res.rows.size(), 5u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[4][0].GetInt4(), 5);
  }
}

TEST(OptimizerRewritesTest,
     CteDependentJoinFaultOrderEcContradictionAndRuntimeFilterSafety) {
  auto dir = FreshTestDir("rocksql_p42a_rev_findings");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE t1 (id INT PRIMARY KEY, k INT, f DOUBLE PRECISION)");
  ExecOk(*sess, "CREATE TABLE t2 (id INT PRIMARY KEY, k INT)");
  ExecOk(*sess,
         "INSERT INTO t1 VALUES (0, 0, 0.0), (1, 10, -0.0), (2, 20, 1.5)");
  ExecOk(*sess, "INSERT INTO t2 VALUES (1, 10), (2, 20), (3, 30)");
  ExecOk(*sess, "CREATE SEQUENCE rev_seq START 1");

  // 1. Critical #1: Auto-materialized CTE above un-decorrelated `LATERAL`
  //    (`OFFSET 0` -> `LogicalDependentJoin`) MUST NOT hoist `OUTER_COLUMN_REF`
  //    predicates (`x.id = t2.id`) out of `DependentJoin` into `CTE_ANCHOR`!
  {
    auto res = ExecOk(*sess,
                      "WITH c AS (SELECT id, k FROM t1) "
                      "SELECT t2.id, lat.id FROM t2 "
                      "CROSS JOIN LATERAL ("
                      "  SELECT x.id FROM c x WHERE x.id = t2.id "
                      "  UNION ALL "
                      "  SELECT y.id FROM c y WHERE y.id = t2.id "
                      "  OFFSET 0"
                      ") lat ORDER BY t2.id");
    ASSERT_EQ(res.rows.size(), 4u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(res.rows[0][1].GetInt4(), 1);
    EXPECT_EQ(res.rows[2][0].GetInt4(), 2);
    EXPECT_EQ(res.rows[2][1].GetInt4(), 2);
  }

  // 2. Critical #2: Left-to-right fault & volatile guard order preserved across
  //    `DISTINCT`, `UNION`, `EXCEPT`, and `AGGREGATE` (no two-pass reversal and
  //    no skipping later selective predicates past earlier unsafe guards!).
  {
    // (a) `DISTINCT`: `10 / d.id > 1 AND d.f::TEXT = '-0'` raises `22012` on
    //     `(id = 0, f = 0.0)`.
    auto e1 = sess->Execute(
        "SELECT * FROM (SELECT DISTINCT id, f FROM t1) d "
        "WHERE 10 / d.id > 1 AND d.f::TEXT = '-0'");
    ASSERT_FALSE(e1.ok());
    EXPECT_EQ(e1.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // (b) `UNION ALL`: `10 / u.id > 1 AND nextval('rev_seq') > 999` raises
    //     `22012` BEFORE calling `nextval`.
    auto e2 = sess->Execute(
        "SELECT * FROM (SELECT id FROM t1 UNION ALL SELECT id FROM t2) u "
        "WHERE 10 / u.id > 1 AND nextval('rev_seq') > 999");
    ASSERT_FALSE(e2.ok());
    EXPECT_EQ(e2.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // (c) `EXCEPT`: `10 / e.id > 1 AND e.id = 999` raises `22012` on `id = 0`.
    auto e3 = sess->Execute(
        "SELECT * FROM (SELECT id FROM t1 EXCEPT SELECT id FROM t2) e "
        "WHERE 10 / e.id > 1 AND e.id = 999");
    ASSERT_FALSE(e3.ok());
    EXPECT_EQ(e3.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // (d) `AGGREGATE`: `HAVING 10 / id > 1 AND id = 999` raises `22012`.
    auto e4 = sess->Execute(
        "SELECT id, COUNT(*) FROM t1 GROUP BY id "
        "HAVING 10 / id > 1 AND id = 999");
    ASSERT_FALSE(e4.ok());
    EXPECT_EQ(e4.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    // (e) `UNION ALL`: `WHERE nextval('rev_seq') > 0 AND u.id = 999` invokes
    //     `nextval` for ALL 6 rows of `t1 UNION ALL t2` (not skipped by
    //     pushing `u.id = 999` ahead of `nextval`).
    ExecOk(*sess, "CREATE SEQUENCE union_vol_seq START 1");
    auto r5 = ExecOk(
        *sess,
        "SELECT * FROM (SELECT id FROM t1 UNION ALL SELECT id FROM t2) u "
        "WHERE nextval('union_vol_seq') > 0 AND u.id = 999");
    EXPECT_TRUE(r5.rows.empty());
    auto seq_after = ExecOk(*sess, "SELECT nextval('union_vol_seq')");
    EXPECT_EQ(seq_after.rows[0][0].GetInt8(), 7);
  }

  // 3. Important #3: EC contradiction folding MUST NOT drop unsafe sibling
  //    `10 / y > 1` in `WHERE` or `LEFT JOIN ON`.
  {
    ExecOk(*sess, "CREATE TABLE ec_f (id INT PRIMARY KEY, x INT, y INT)");
    ExecOk(*sess, "INSERT INTO ec_f VALUES (1, 10, 0)");

    auto e_where = sess->Execute(
        "SELECT id FROM ec_f WHERE 10 / y > 1 AND x > 10 AND x < 5");
    ASSERT_FALSE(e_where.ok());
    EXPECT_EQ(e_where.status().sql_state(), SqlState::DIVISION_BY_ZERO);

    auto e_on = sess->Execute(
        "SELECT a.id FROM ec_f a LEFT JOIN ec_f b "
        "ON 10 / a.y > 1 AND a.x > 10 AND a.x < 5");
    ASSERT_FALSE(e_on.ok());
    EXPECT_EQ(e_on.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 4. Important #4: EC + `UNION ALL` auto-materialized CTE converges with ZERO
  //    redundant `LogicalFilter` left directly atop `LogicalCteScan`, and no
  //    stacked `Filter(Filter(Get))` on `INNER` join leaves.
  {
    OptimizerStats stats;
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.stats = &stats;

    auto opt = OptimizeSql(
        *db,
        "WITH u AS (SELECT id, k FROM t1 UNION ALL SELECT id, k FROM t2) "
        "SELECT a.id, u1.id FROM t1 a "
        "JOIN u u1 ON a.k = u1.k "
        "JOIN u u2 ON a.k = u2.k "
        "WHERE a.k >= 10",
        ctx);
    EXPECT_TRUE(stats.rewrite_converged);

    bool stacked_filter = false;
    bool filter_on_cte_scan = false;
    std::function<void(const LogicalPlanNode*)> check_plan =
        [&](const LogicalPlanNode* n) {
          if (n == nullptr)
            return;
          if (n->kind == LogicalPlanKind::FILTER && !n->children.empty() &&
              n->children[0] != nullptr) {
            if (n->children[0]->kind == LogicalPlanKind::FILTER) {
              stacked_filter = true;
            }
            if (n->children[0]->kind == LogicalPlanKind::CTE_SCAN) {
              filter_on_cte_scan = true;
            }
          }
          for (const auto& ch : n->children)
            check_plan(ch.get());
        };
    check_plan(opt.get());
    EXPECT_FALSE(stacked_filter);
    EXPECT_FALSE(filter_on_cte_scan);
  }

  // 5. Important #5: `IN -> SEMI` above a `VOLATILE` projection MUST NOT allow
  //    `AttachRuntimeFilters` to push a Bloom filter below `nextval('rf_seq')`!
  {
    ExecOk(*sess, "CREATE TABLE rf_t (id INT PRIMARY KEY, u INT)");
    ExecOk(*sess,
           "INSERT INTO rf_t SELECT g, g FROM generate_series(1, 100) AS g");
    ExecOk(*sess, "CREATE SEQUENCE rf_vol_seq START 1");

    std::string list64;
    for (int i = 1; i <= 64; ++i) {
      if (i > 1)
        list64 += ", ";
      list64 += std::to_string(i);
    }

    auto res = ExecOk(*sess,
                      "SELECT id, nv FROM ("
                      "  SELECT id, u, nextval('rf_vol_seq') AS nv FROM rf_t"
                      ") sub WHERE sub.u IN (" +
                          list64 + ")");
    EXPECT_EQ(res.rows.size(), 64u);
    // `nextval` MUST have fired for ALL 100 rows of `rf_t`, not only 64!
    auto seq_next = ExecOk(*sess, "SELECT nextval('rf_vol_seq')");
    EXPECT_EQ(seq_next.rows[0][0].GetInt8(), 101);
  }

  // 6. Minor #6: Filter above passthrough `Projection` over ordered PK `Get`
  //    preserves sort-eliminated `Limit` (no `TopN` / `Sort`).
  {
    ExecOk(*sess, "CREATE SEQUENCE ord_vol_seq START 1");
    std::string list64;
    for (int i = 1; i <= 64; ++i) {
      if (i > 1)
        list64 += ", ";
      list64 += std::to_string(i);
    }
    const std::string sql =
        "SELECT id, nv FROM ("
        "  SELECT id, u, nextval('ord_vol_seq') AS nv FROM rf_t"
        ") sub WHERE sub.u IN (" +
        list64 + ") ORDER BY id LIMIT 5";
    auto exp = ExecOk(*sess, "EXPLAIN " + sql);
    std::string plan;
    for (const auto& r : exp.rows) {
      plan += r[0].GetText() + "\n";
    }
    EXPECT_EQ(plan.find("TopN"), std::string::npos) << plan;
    EXPECT_EQ(plan.find("Sort"), std::string::npos) << plan;
  }

  // 7. Minor #7: Auto-materialized CTE whose `VOLATILE` call lives inside an
  //    un-decorrelated correlated `BoundSubqueryExpr` MUST NOT hoist consumer
  //    filters into producer.
  {
    ExecOk(*sess, "CREATE SEQUENCE subq_cte_seq START 1");
    auto res = ExecOk(
        *sess,
        "WITH c AS ("
        "  SELECT id, (SELECT nextval('subq_cte_seq') + t1.id * 0 OFFSET 0) "
        "    AS nv FROM t1"
        ") "
        "SELECT c1.id, c2.nv FROM c c1 JOIN c c2 ON c1.id = c2.id "
        "WHERE c1.id = 1 AND c2.id = 1");
    ASSERT_EQ(res.rows.size(), 1u);
    // All 3 rows of `t1` evaluated the correlated volatile scalar subquery in
    // the producer (if `id = 1` had been pushed into `c`, only 1 row would
    // invoke `nextval`, leaving `seq_next == 2`).
    auto seq_next = ExecOk(*sess, "SELECT nextval('subq_cte_seq')");
    EXPECT_EQ(seq_next.rows[0][0].GetInt8(), 4);
  }

  // 8. Minor #8: Large `IN` / `NOT IN` with representation-sensitive types
  //    (`FLOAT8` `-0.0`/`NaN`, `INTERVAL` `'1 day'`/`'24 hours'`, `NUMERIC`).
  {
    ExecOk(*sess,
           "CREATE TABLE rep_t (id INT PRIMARY KEY, f DOUBLE PRECISION, "
           "iv INTERVAL, num NUMERIC(10, 2))");
    ExecOk(*sess,
           "INSERT INTO rep_t VALUES "
           "(1, -0.0, INTERVAL '24 hours', 1.00), "
           "(2, 'NaN'::DOUBLE PRECISION, INTERVAL '2 days', 2.00), "
           "(3, 999.0, INTERVAL '99 days', 999.00)");

    std::string flist = "0.0::DOUBLE PRECISION, 'NaN'::DOUBLE PRECISION";
    std::string ivlist = "INTERVAL '1 day'";
    std::string numlist = "1.00::NUMERIC(10, 2)";
    for (int i = 10; i < 80; ++i) {
      flist += ", " + std::to_string(i) + ".0::DOUBLE PRECISION";
      ivlist += ", INTERVAL '" + std::to_string(i) + " days'";
      numlist += ", " + std::to_string(i) + ".00::NUMERIC(10, 2)";
    }

    auto rf = ExecOk(
        *sess, "SELECT id FROM rep_t WHERE f IN (" + flist + ") ORDER BY id");
    ASSERT_EQ(rf.rows.size(), 2u);
    EXPECT_EQ(rf.rows[0][0].GetInt4(), 1);
    EXPECT_EQ(rf.rows[1][0].GetInt4(), 2);

    auto riv = ExecOk(
        *sess, "SELECT id FROM rep_t WHERE iv IN (" + ivlist + ") ORDER BY id");
    ASSERT_EQ(riv.rows.size(), 1u);
    EXPECT_EQ(riv.rows[0][0].GetInt4(), 1);

    auto rnum = ExecOk(*sess, "SELECT id FROM rep_t WHERE num IN (" + numlist +
                                  ") ORDER BY id");
    ASSERT_EQ(rnum.rows.size(), 1u);
    EXPECT_EQ(rnum.rows[0][0].GetInt4(), 1);
  }
}

TEST(OptimizerRewritesTest, UnifiedExprPropertiesBitmaskAndDisjunctViews) {
  using namespace optimizer_detail;

  // 1. Nullptr safety: returns kExprPropNone across all wrappers.
  EXPECT_EQ(ComputeExprProperties(static_cast<const BoundExpr*>(nullptr)),
            kExprPropNone);
  EXPECT_EQ(ComputeExprProperties(static_cast<const PhysicalExpr*>(nullptr)),
            kExprPropNone);
  EXPECT_FALSE(ExprMayRaiseError(static_cast<const BoundExpr*>(nullptr)));
  EXPECT_FALSE(
      ExprHasVolatileOrSubquery(static_cast<const PhysicalExpr*>(nullptr)));

  // 2. BoundExpr: VOLATILE vs IMMUTABLE vs unresolved func == nullptr.
  ScalarFunction volatile_fn;
  volatile_fn.name = "test_vol";
  volatile_fn.volatility = FunctionVolatility::VOLATILE;

  ScalarFunction immutable_fn;
  immutable_fn.name = "test_imm";
  immutable_fn.volatility = FunctionVolatility::IMMUTABLE;

  auto b_vol = std::make_unique<BoundScalarFuncExpr>(
      &volatile_fn, LogicalType{TypeId::INT4},
      std::vector<std::unique_ptr<BoundExpr>>{});
  auto b_imm = std::make_unique<BoundScalarFuncExpr>(
      &immutable_fn, LogicalType{TypeId::INT4},
      std::vector<std::unique_ptr<BoundExpr>>{});
  auto b_null_fn = std::make_unique<BoundScalarFuncExpr>(
      nullptr, LogicalType{TypeId::INT4},
      std::vector<std::unique_ptr<BoundExpr>>{});

  EXPECT_TRUE(ExprHasVolatile(b_vol.get()));
  EXPECT_TRUE(ExprHasVolatileOrSubquery(b_vol.get()));
  EXPECT_TRUE(ExprMayRaiseError(b_vol.get(), /*allow_param=*/true));

  EXPECT_FALSE(ExprHasVolatile(b_imm.get()));
  EXPECT_TRUE(ExprMayRaiseError(b_imm.get(), /*allow_param=*/true));

  // Unresolved scalar function (`func == nullptr`) is conservatively volatile.
  EXPECT_TRUE(ExprHasVolatile(b_null_fn.get()));

  // 3. Parameter vs non-parameter fault semantics (`allow_param`).
  auto b_param = std::make_unique<BoundParamExpr>(1, LogicalType{TypeId::INT4});
  EXPECT_TRUE(ExprHasParam(b_param.get()));
  EXPECT_TRUE(ExprMayRaiseError(b_param.get(), /*allow_param=*/false));
  EXPECT_FALSE(ExprMayRaiseError(b_param.get(), /*allow_param=*/true));

  // Safe equality comparison over param still respects `allow_param`.
  auto b_eq_param = std::make_unique<BoundBinaryExpr>(
      BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, 0},
                                           LogicalType{TypeId::INT4}, "a"),
      b_param->Clone());
  EXPECT_TRUE(ExprMayRaiseError(b_eq_param.get(), /*allow_param=*/false));
  EXPECT_FALSE(ExprMayRaiseError(b_eq_param.get(), /*allow_param=*/true));

  // Arithmetic / unary minus fault regardless of `allow_param`.
  auto b_div = std::make_unique<BoundBinaryExpr>(
      BinaryOp::DIV, LogicalType{TypeId::INT4},
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(10)),
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, 0},
                                           LogicalType{TypeId::INT4}, "x"));
  EXPECT_TRUE(ExprMayRaiseError(b_div.get(), /*allow_param=*/true));

  auto b_outer = std::make_unique<BoundOuterColRefExpr>(
      1u, ColumnBinding{2, 0}, LogicalType{TypeId::INT4}, "o");
  EXPECT_TRUE(ExprHasOuterRef(b_outer.get()));

  // 4. PhysicalExpr parity: `PhysicalSubqueryExpr`, `PhysicalOuterColRefExpr`,
  //    `PhysicalScalarFuncExpr`, and `PhysicalParamExpr`.
  auto p_subq = std::make_unique<PhysicalSubqueryExpr>(
      SubqueryKind::EXISTS, LogicalType{TypeId::BOOLEAN}, nullptr);
  const uint32_t p_subq_props = ComputeExprProperties(p_subq.get());
  EXPECT_TRUE(HasAnyExprProp(p_subq_props, kExprPropSubquery));
  EXPECT_TRUE(HasAnyExprProp(p_subq_props, kExprPropMayFaultCore));
  EXPECT_TRUE(ExprHasVolatileOrSubquery(p_subq.get()));

  auto p_outer = std::make_unique<PhysicalOuterColRefExpr>(
      0, 1, LogicalType{TypeId::INT4});
  EXPECT_TRUE(
      HasAnyExprProp(ComputeExprProperties(p_outer.get()), kExprPropOuterRef));

  auto p_param =
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::INT4});
  EXPECT_TRUE(ExprMayRaiseError(p_param.get(), /*allow_param=*/false));
  EXPECT_FALSE(ExprMayRaiseError(p_param.get(), /*allow_param=*/true));

  auto p_null_fn = std::make_unique<PhysicalScalarFuncExpr>(
      nullptr, LogicalType{TypeId::INT4},
      std::vector<std::unique_ptr<PhysicalExpr>>{});
  EXPECT_TRUE(ExprHasVolatile(p_null_fn.get()));
  EXPECT_TRUE(ExprHasVolatileOrSubquery(p_null_fn.get()));

  // 5. `CollectOrDisjuncts` flattens nested ORs left-to-right.
  auto c1 = std::make_unique<BoundConstantExpr>(Value::MakeBool(true));
  auto c2 = std::make_unique<BoundConstantExpr>(Value::MakeBool(false));
  auto c3 = std::make_unique<BoundConstantExpr>(
      Value::Null(LogicalType{TypeId::BOOLEAN}));
  const BoundExpr* raw1 = c1.get();
  const BoundExpr* raw2 = c2.get();
  const BoundExpr* raw3 = c3.get();

  std::vector<std::unique_ptr<BoundExpr>> inner_args;
  inner_args.push_back(std::move(c1));
  inner_args.push_back(std::move(c2));
  auto inner_or =
      std::make_unique<BoundBoolExpr>(BoolOp::OR, std::move(inner_args));

  std::vector<std::unique_ptr<BoundExpr>> outer_args;
  outer_args.push_back(std::move(inner_or));
  outer_args.push_back(std::move(c3));
  auto outer_or =
      std::make_unique<BoundBoolExpr>(BoolOp::OR, std::move(outer_args));

  std::vector<const BoundExpr*> views;
  CollectOrDisjuncts(outer_or.get(), &views);
  ASSERT_EQ(views.size(), 3u);
  EXPECT_EQ(views[0], raw1);
  EXPECT_EQ(views[1], raw2);
  EXPECT_EQ(views[2], raw3);
}

TEST(OptimizerRewritesTest, UnifiedValueDomainBoundsPinningAndContradictions) {
  using namespace optimizer_detail;

  // 1. Orderable domain types include BYTEA and scalar types, exclude JSONB/ARRAY.
  EXPECT_TRUE(IsOrderableDomainType(LogicalType{TypeId::INT4}));
  EXPECT_TRUE(IsOrderableDomainType(LogicalType{TypeId::BYTEA}));
  EXPECT_TRUE(IsOrderableDomainType(LogicalType{TypeId::FLOAT8}));
  EXPECT_FALSE(IsOrderableDomainType(LogicalType{TypeId::JSONB}));
  EXPECT_FALSE(IsOrderableDomainType(LogicalType{TypeId::INVALID}));

  // 2. Tightening & strict vs inclusive tie-breaking + singleton pinning.
  {
    ValueDomain dom;
    EXPECT_TRUE(dom.TightenLower(Value::MakeInt4(5), /*inclusive=*/true,
                                 /*pin_singleton=*/true));
    // Looser bound does not tighten.
    EXPECT_FALSE(dom.TightenLower(Value::MakeInt4(3), /*inclusive=*/true,
                                  /*pin_singleton=*/true));
    // Same value inclusive -> exclusive DOES tighten.
    EXPECT_TRUE(dom.TightenLower(Value::MakeInt4(5), /*inclusive=*/false,
                                 /*pin_singleton=*/true));
    EXPECT_TRUE(dom.TightenUpper(Value::MakeInt4(10), /*inclusive=*/true,
                                 /*pin_singleton=*/true));
    EXPECT_FALSE(dom.IsContradicted());
    EXPECT_TRUE(dom.ImpliesComparison(BinaryOp::GT, Value::MakeInt4(5)));
    EXPECT_TRUE(dom.ImpliesComparison(BinaryOp::GTE, Value::MakeInt4(5)));
    EXPECT_FALSE(dom.ImpliesComparison(BinaryOp::GT, Value::MakeInt4(6)));
    EXPECT_TRUE(dom.RefutesComparison(BinaryOp::LTE, Value::MakeInt4(5)));
    EXPECT_TRUE(dom.RefutesComparison(BinaryOp::GT, Value::MakeInt4(10)));
    EXPECT_FALSE(dom.RefutesComparison(BinaryOp::EQ, Value::MakeInt4(7)));

    // Tightening upper to 5 against `> 5` causes contradiction!
    EXPECT_TRUE(dom.TightenUpper(Value::MakeInt4(5), /*inclusive=*/true,
                                 /*pin_singleton=*/true));
    EXPECT_TRUE(dom.IsContradicted());
    // Contradicted domain contract: refutes everything, implies nothing.
    EXPECT_TRUE(dom.RefutesComparison(BinaryOp::EQ, Value::MakeInt4(5)));
    EXPECT_FALSE(dom.ImpliesComparison(BinaryOp::EQ, Value::MakeInt4(5)));
  }

  // 3. Singleton `[7, 7]` pins `eq_const_` when `pin_singleton=true`.
  {
    ValueDomain dom;
    dom.TightenLower(Value::MakeInt4(7), /*inclusive=*/true,
                     /*pin_singleton=*/true);
    dom.TightenUpper(Value::MakeInt4(7), /*inclusive=*/true,
                     /*pin_singleton=*/true);
    EXPECT_FALSE(dom.IsContradicted());
    ASSERT_TRUE(dom.eq_const().has_value());
    EXPECT_EQ(dom.eq_const()->GetInt4(), 7);
    EXPECT_TRUE(dom.ImpliesComparison(BinaryOp::EQ, Value::MakeInt4(7)));
    EXPECT_TRUE(dom.RefutesComparison(BinaryOp::NEQ, Value::MakeInt4(7)));
  }

  // 4. `AddNotEqual` + `IntersectInSet` + 3VL nullability contradiction.
  {
    ValueDomain dom;
    dom.MarkKnownNotNull();
    dom.IntersectInSet(
        {Value::MakeInt4(1), Value::MakeInt4(2), Value::MakeInt4(3)});
    dom.AddNotEqual(Value::MakeInt4(1));
    dom.TightenLower(Value::MakeInt4(2), /*inclusive=*/true);
    EXPECT_FALSE(dom.IsContradicted());
    EXPECT_TRUE(dom.ValueSatisfies(Value::MakeInt4(2)));
    EXPECT_FALSE(dom.ValueSatisfies(Value::MakeInt4(1)));
    EXPECT_TRUE(dom.ImpliesComparison(BinaryOp::GTE, Value::MakeInt4(2)));
    EXPECT_TRUE(dom.RefutesComparison(BinaryOp::LT, Value::MakeInt4(2)));

    // Excluding remaining candidates via second `IN` triggers contradiction.
    dom.IntersectInSet({Value::MakeInt4(1), Value::MakeInt4(9)});
    EXPECT_TRUE(dom.IsContradicted());
  }
  {
    ValueDomain dom;
    dom.MarkKnownNull();
    EXPECT_FALSE(dom.IsContradicted());
    dom.MarkKnownNotNull();
    EXPECT_TRUE(dom.IsContradicted());
  }

  // 5. FLOAT8 `-0.0 == +0.0`, `IsFloatNanValue`, BYTEA ordering, and MergeFrom.
  {
    EXPECT_TRUE(IsFloatNanValue(
        Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())));
    EXPECT_FALSE(IsFloatNanValue(Value::MakeFloat8(0.0)));

    ValueDomain fdom;
    fdom.AddEqual(Value::MakeFloat8(-0.0), /*tighten_bounds=*/true);
    fdom.AddEqual(Value::MakeFloat8(+0.0), /*tighten_bounds=*/true);
    EXPECT_FALSE(fdom.IsContradicted());

    ValueDomain b1;
    b1.TightenLower(Value::MakeBytea(std::string("\x01\x02", 2)),
                    /*inclusive=*/true);
    ValueDomain b2;
    b2.TightenUpper(Value::MakeBytea(std::string("\x01\x05", 2)),
                    /*inclusive=*/false);
    b1.MergeFrom(b2, /*pin_singleton=*/false);
    EXPECT_FALSE(b1.IsContradicted());
    EXPECT_TRUE(
        b1.ValueSatisfies(Value::MakeBytea(std::string("\x01\x03", 2))));
    EXPECT_FALSE(
        b1.ValueSatisfies(Value::MakeBytea(std::string("\x01\x05", 2))));
  }

  // 6. Non-pinned singleton `[5, 5]` combined with `<> 5` MUST be detected as
  //    contradicted even when `pin_singleton == false`, and `ImpliesComparison`
  //    MUST return `false` on contradicted domains.
  {
    ValueDomain dom;
    dom.TightenLower(Value::MakeInt4(5), /*inclusive=*/true,
                     /*pin_singleton=*/false);
    dom.TightenUpper(Value::MakeInt4(5), /*inclusive=*/true,
                     /*pin_singleton=*/false);
    dom.AddNotEqual(Value::MakeInt4(5));
    EXPECT_TRUE(dom.IsContradicted());
    EXPECT_FALSE(dom.ImpliesComparison(BinaryOp::EQ, Value::MakeInt4(5)));
    EXPECT_FALSE(dom.ImpliesComparison(BinaryOp::NEQ, Value::MakeInt4(5)));
  }
}

}  // namespace
