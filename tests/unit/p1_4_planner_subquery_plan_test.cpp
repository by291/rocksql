// =============================================================================
// tests/unit/p1_4_planner_subquery_plan_test.cpp — P1.4 Subquery Pre-Planning
// =============================================================================
//
// Verifies Phase 1.4 (`R6-b`):
//   - Eager subquery pre-planning inside `Planner::CreatePhysicalPlan` across
//     all subquery kinds (`EXISTS`, `IN`, `NOT IN`, `SCALAR`, `ARRAY`),
//     `LIMIT (SELECT ...)`, `WHERE id = (SELECT ...)`, and nested `test_expr`
//     subqueries (`(SELECT a) IN (SELECT b)`)
//   - O(1) shared `compiled_plan` pointer preservation across `Clone()`
//   - Multi-level & grandparent-skipping correlated outer-slot lowering order
//   - Fail-fast `INTERNAL_ERROR` in `SubqueryExecutor` when evaluating an
//     uncompiled `BoundSubqueryExpr`
//   - PostgreSQL-style `InitPlan` / `SubPlan` nested `EXPLAIN` & `EXPLAIN
//     ANALYZE` telemetry (`loops`, `(never executed)`, EPQ deduplication)
// =============================================================================

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"
#include "parser/parser.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

struct P14TestDb {
  std::filesystem::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit P14TestDb(std::string_view suffix) {
    dir = std::filesystem::temp_directory_path() /
          ("rocksql_p1_4_test_" + std::string(suffix));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.gc_interval_ms = 0;
    db = Database::Open(cfg).value();
    session = db->CreateSession();
  }

  ~P14TestDb() {
    session.reset();
    db.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

// Compiles SQL through Parse -> Bind -> CreateLogicalPlan -> Optimize ->
// CreatePhysicalPlan against `db`.
std::unique_ptr<PhysicalPlanNode> BuildPhysPlan(Database& db,
                                                std::string_view sql) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], *db.catalog());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();
  auto opt = Planner::OptimizeLogicalPlan(std::move(logical).value(),
                                          db.catalog());
  auto phys = Planner::CreatePhysicalPlan(*opt, db.catalog());
  EXPECT_TRUE(phys.ok()) << phys.status().message();
  return std::move(phys).value();
}

// Recursively collects every `BoundSubqueryExpr*` attached to `expr` (including
// nested subqueries inside `test_expr`).
void CollectSubqueryExprs(const BoundExpr* expr,
                          std::vector<const BoundSubqueryExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  VisitBoundExpr(*expr, [out](const BoundExpr& node) {
    if (node.kind == BoundExprKind::SUBQUERY) {
      out->push_back(&static_cast<const BoundSubqueryExpr&>(node));
    }
  });
}

// Walks `plan` and collects every `BoundSubqueryExpr*` attached to visible
// operator expressions.
void CollectPlanSubqueries(const PhysicalPlanNode& node,
                           std::vector<const BoundSubqueryExpr*>* out) {
  switch (node.kind) {
    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      for (const auto& e : scan.spec.eq_prefix_exprs) {
        CollectSubqueryExprs(e.get(), out);
      }
      if (scan.spec.range_low.has_value()) {
        CollectSubqueryExprs(scan.spec.range_low->expr.get(), out);
      }
      if (scan.spec.range_high.has_value()) {
        CollectSubqueryExprs(scan.spec.range_high->expr.get(), out);
      }
      break;
    }
    case PhysicalPlanKind::FILTER:
      CollectSubqueryExprs(
          static_cast<const PhysicalFilterNode&>(node).predicate.get(), out);
      break;
    case PhysicalPlanKind::PROJECTION:
      for (const auto& e :
           static_cast<const PhysicalProjectionNode&>(node).expressions) {
        CollectSubqueryExprs(e.get(), out);
      }
      break;
    case PhysicalPlanKind::LIMIT: {
      const auto& lim = static_cast<const PhysicalLimitNode&>(node);
      CollectSubqueryExprs(lim.limit.get(), out);
      CollectSubqueryExprs(lim.offset.get(), out);
      break;
    }
    default:
      break;
  }
  for (const auto& child : node.children) {
    if (child != nullptr) {
      CollectPlanSubqueries(*child, out);
    }
  }
}

TEST(P14PlannerSubqueryPlanTest,
     CreatePhysicalPlanPrecompilesAllSubqueryKindsAndClonesSharePlan) {
  P14TestDb env("precompile_all_kinds");
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE t (id INT PRIMARY KEY, ref_id INT, v INT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE u (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO t VALUES (1, 10, 100), (2, 20, 200), (3, 99, 300)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO u VALUES (10, 1000), (20, 2000)").ok());

  // 1. Mixed SCALAR, ARRAY, EXISTS (inside OR so not decorrelated), NOT IN,
  //    nested `test_expr` subquery `(SELECT ...) IN (SELECT ...)`, and
  //    `LIMIT (SELECT ...)`: every surviving `BoundSubqueryExpr` must carry a
  //    non-null `compiled_plan` immediately after `CreatePhysicalPlan`.
  const std::string_view kComplexSql =
      "SELECT t.id, "
      "       (SELECT u.v FROM u WHERE u.id = t.ref_id) AS sv, "
      "       ARRAY(SELECT u.v FROM u WHERE u.id <= t.ref_id ORDER BY u.id) AS av "
      "FROM t "
      "WHERE (EXISTS (SELECT 1 FROM u WHERE u.id = t.ref_id) "
      "       OR t.ref_id NOT IN (SELECT u.id FROM u)) "
      "  AND (SELECT MIN(u.id) FROM u) IN (SELECT u.id FROM u) "
      "ORDER BY t.id "
      "LIMIT (SELECT COUNT(*) FROM t)";

  auto phys = BuildPhysPlan(*env.db, kComplexSql);
  ASSERT_NE(phys, nullptr);

  std::vector<const BoundSubqueryExpr*> subs;
  CollectPlanSubqueries(*phys, &subs);
  ASSERT_GE(subs.size(), 6u);

  for (const BoundSubqueryExpr* sub : subs) {
    ASSERT_NE(sub, nullptr);
    ASSERT_NE(sub->compiled_plan, nullptr)
        << "BoundSubqueryExpr must be eagerly compiled by CreatePhysicalPlan";

    // `Clone()` must share the exact same immutable `PhysicalPlanNode*` pointer
    // in O(1) so telemetry node pointers match across `PipelineBuilder`.
    auto cloned_expr = sub->Clone();
    ASSERT_EQ(cloned_expr->kind, BoundExprKind::SUBQUERY);
    const auto& cloned_sub =
        static_cast<const BoundSubqueryExpr&>(*cloned_expr);
    EXPECT_EQ(cloned_sub.compiled_plan.get(), sub->compiled_plan.get());
  }

  // 2. Uncorrelated scalar subquery inside PK `IndexScanSpec` bound also gets
  //    precompiled during `CreatePhysicalPlan`.
  auto idx_phys = BuildPhysPlan(
      *env.db, "SELECT v FROM u WHERE id = (SELECT MIN(u.id) FROM u)");
  std::vector<const BoundSubqueryExpr*> idx_subs;
  CollectPlanSubqueries(*idx_phys, &idx_subs);
  ASSERT_EQ(idx_subs.size(), 1u);
  ASSERT_NE(idx_subs[0]->compiled_plan, nullptr);

  // 3. End-to-end execution of the complex query produces exact rows.
  auto exec_res = env.session->Execute(kComplexSql);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  ASSERT_EQ(exec_res.value()[0].rows.size(), 3u);
  EXPECT_EQ(exec_res.value()[0].rows[0][0].GetInt4(), 1);
  EXPECT_EQ(exec_res.value()[0].rows[0][1].GetInt4(), 1000);
  EXPECT_EQ(exec_res.value()[0].rows[0][2].GetText(), "{1000}");
  EXPECT_EQ(exec_res.value()[0].rows[1][0].GetInt4(), 2);
  EXPECT_EQ(exec_res.value()[0].rows[1][1].GetInt4(), 2000);
  EXPECT_EQ(exec_res.value()[0].rows[1][2].GetText(), "{1000,2000}");
  EXPECT_EQ(exec_res.value()[0].rows[2][0].GetInt4(), 3);
  EXPECT_TRUE(exec_res.value()[0].rows[2][1].IsNull());
  EXPECT_EQ(exec_res.value()[0].rows[2][2].GetText(), "{1000,2000}");
}

TEST(P14PlannerSubqueryPlanTest,
     MultiLevelAndGrandparentCorrelatedSubqueriesPreplanAndExecute) {
  P14TestDb env("multilevel_correlated");
  ASSERT_TRUE(env.session->Execute("CREATE TABLE a (id INT PRIMARY KEY, x INT)").ok());
  ASSERT_TRUE(env.session->Execute("CREATE TABLE b (id INT PRIMARY KEY, a_id INT, y INT)").ok());
  ASSERT_TRUE(env.session->Execute("CREATE TABLE c (id INT PRIMARY KEY, b_id INT, z INT)").ok());

  ASSERT_TRUE(env.session->Execute("INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)").ok());
  ASSERT_TRUE(env.session->Execute("INSERT INTO b VALUES (100, 1, 5), (101, 2, 15)").ok());
  ASSERT_TRUE(env.session->Execute("INSERT INTO c VALUES (1000, 100, 10), (1001, 101, 99)").ok());

  // 2-level correlated subquery where innermost `c` references BOTH parent
  // `b.id` (depth 1) AND grandparent `a.x` (depth 2).
  constexpr std::string_view kTwoLevelSql =
      "SELECT a.id, "
      "       (SELECT COUNT(*) FROM b "
      "        WHERE b.a_id = a.id "
      "          AND EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id AND c.z = a.x)) "
      "FROM a ORDER BY a.id";

  auto phys = BuildPhysPlan(*env.db, kTwoLevelSql);
  std::vector<const BoundSubqueryExpr*> outer_subs;
  CollectPlanSubqueries(*phys, &outer_subs);
  ASSERT_EQ(outer_subs.size(), 1u);
  ASSERT_NE(outer_subs[0]->compiled_plan, nullptr);

  auto res = env.session->Execute(kTwoLevelSql);
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value()[0].rows.size(), 3u);
  EXPECT_EQ(res.value()[0].rows[0][0].GetInt4(), 1);
  EXPECT_EQ(res.value()[0].rows[0][1].GetInt8(), 1);
  EXPECT_EQ(res.value()[0].rows[1][0].GetInt4(), 2);
  EXPECT_EQ(res.value()[0].rows[1][1].GetInt8(), 0);
  EXPECT_EQ(res.value()[0].rows[2][0].GetInt4(), 3);
  EXPECT_EQ(res.value()[0].rows[2][1].GetInt8(), 0);

  // Grandparent-skipping correlated subquery: middle `b` does NOT reference `a`
  // directly, while innermost `c` references `a.x` at depth 2.
  constexpr std::string_view kGrandparentSql =
      "SELECT a.id FROM a "
      "WHERE EXISTS ("
      "  SELECT 1 FROM b "
      "  WHERE EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id AND c.z = a.x)"
      ") ORDER BY a.id";

  auto gp_res = env.session->Execute(kGrandparentSql);
  ASSERT_TRUE(gp_res.ok()) << gp_res.status().message();
  ASSERT_EQ(gp_res.value()[0].rows.size(), 1u);
  EXPECT_EQ(gp_res.value()[0].rows[0][0].GetInt4(), 1);
}

TEST(P14PlannerSubqueryPlanTest,
     SubqueryExecutorRejectsUncompiledBoundSubqueryExpr) {
  P14TestDb env("uncompiled_subquery_error");
  ASSERT_TRUE(env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY)").ok());

  auto parsed = Parser::Parse("SELECT (SELECT COUNT(*) FROM t)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], *env.db->catalog());
  ASSERT_TRUE(bound.ok()) << bound.status().message();

  const auto& sel = static_cast<const BoundSelect&>(*bound.value());
  ASSERT_EQ(sel.select_list.size(), 1u);
  ASSERT_EQ(sel.select_list[0].expr->kind, BoundExprKind::SUBQUERY);

  const auto& uncompiled =
      static_cast<const BoundSubqueryExpr&>(*sel.select_list[0].expr);
  EXPECT_EQ(uncompiled.compiled_plan, nullptr);

  // Executing an uncompiled `BoundSubqueryExpr` directly must fail fast with
  // `INTERNAL_ERROR` rather than compiling lazily inside `ExpressionExecutor`.
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{}, 1);
  chunk.SetCardinality(1);
  Vector out(uncompiled.return_type, 1);

  ExecContext ctx;
  ctx.catalog = env.db->catalog();
  Status st = ExpressionExecutor::Evaluate(uncompiled, chunk, &out, &ctx);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(P14PlannerSubqueryPlanTest,
     ExplainDisplaysInitPlanSubPlanInnerIndexScanAndDeduplicatesEpq) {
  P14TestDb env("explain_nested_subplans");
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE t (id INT PRIMARY KEY, ref_id INT, v INT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE u (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO t VALUES (1, 10, 1), (2, 20, 2), (3, NULL, 3), "
                    "(4, 99, 4)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO u VALUES (10, 'ten'), (20, 'twenty')")
          .ok());

  auto run_explain = [&](std::string_view sql) -> std::string {
    auto res = env.session->Execute(sql);
    EXPECT_TRUE(res.ok()) << res.status().message();
    std::string out;
    if (res.ok() && !res.value().empty()) {
      for (const auto& row : res.value()[0].rows) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  };

  // 1. Correlated scalar subquery directly exposes `SCALAR(SubPlan 1)` and its
  //    inner PK `IndexScan on u using PRIMARY (cols=[v], cond=[id = outer#ref_id])`
  //    in `EXPLAIN` (no manual inner-plan inspection required).
  const std::string corr_plan = run_explain(
      "EXPLAIN SELECT t.id, (SELECT u.v FROM u WHERE u.id = t.ref_id) "
      "FROM t ORDER BY t.id");
  EXPECT_NE(corr_plan.find("SCALAR(SubPlan 1)"), std::string::npos)
      << corr_plan;
  EXPECT_NE(corr_plan.find("SubPlan 1"), std::string::npos) << corr_plan;
  EXPECT_NE(corr_plan.find("IndexScan on u using PRIMARY"), std::string::npos)
      << corr_plan;
  EXPECT_NE(corr_plan.find("cond=[id = outer#ref_id]"), std::string::npos)
      << corr_plan;

  // 2. Uncorrelated `InitPlan` inside `LIMIT (SELECT ...)` and `WHERE id =
  //    (SELECT ...)` shows `InitPlan 1` with its inner `HashAggregate` / scan.
  const std::string lim_plan = run_explain(
      "EXPLAIN SELECT id FROM t ORDER BY id LIMIT (SELECT COUNT(*) FROM u)");
  EXPECT_NE(lim_plan.find("SCALAR(InitPlan 1)"), std::string::npos) << lim_plan;
  EXPECT_NE(lim_plan.find("InitPlan 1"), std::string::npos) << lim_plan;
  EXPECT_NE(lim_plan.find("HashAgg"), std::string::npos) << lim_plan;

  const std::string idx_bound_plan = run_explain(
      "EXPLAIN SELECT v FROM u WHERE id = (SELECT MIN(id) FROM u)");
  EXPECT_NE(idx_bound_plan.find("cond=[id = SCALAR(InitPlan 1)]"),
            std::string::npos)
      << idx_bound_plan;
  EXPECT_NE(idx_bound_plan.find("InitPlan 1"), std::string::npos)
      << idx_bound_plan;

  // 3. `EXPLAIN UPDATE ... WHERE` and `EXPLAIN SELECT ... FOR UPDATE` with a
  //    non-decorrelated subquery must NOT emit duplicate subplan blocks for
  //    hidden EPQ re-check predicates.
  auto count_occurrences = [](const std::string& haystack,
                              std::string_view needle) -> size_t {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };

  const std::string upd_plan = run_explain(
      "EXPLAIN UPDATE t SET v = v + 1 "
      "WHERE t.ref_id NOT IN (SELECT u.id FROM u)");
  EXPECT_NE(upd_plan.find("IN(InitPlan 1)"), std::string::npos) << upd_plan;
  EXPECT_EQ(count_occurrences(upd_plan, "InitPlan 1\n"), 1u) << upd_plan;
  EXPECT_EQ(upd_plan.find("InitPlan 2"), std::string::npos) << upd_plan;

  const std::string lock_plan = run_explain(
      "EXPLAIN SELECT id FROM t "
      "WHERE t.ref_id NOT IN (SELECT u.id FROM u) FOR UPDATE");
  EXPECT_NE(lock_plan.find("IN(InitPlan 1)"), std::string::npos) << lock_plan;
  EXPECT_EQ(count_occurrences(lock_plan, "InitPlan 1\n"), 1u) << lock_plan;
  EXPECT_EQ(lock_plan.find("InitPlan 2"), std::string::npos) << lock_plan;

  // 4. 2-level nested correlated subquery shows `SubPlan 1` containing
  //    `SubPlan 2` with both inner physical trees expanded.
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE w (id INT PRIMARY KEY, u_id INT)")
          .ok());
  const std::string nested_plan = run_explain(
      "EXPLAIN SELECT t.id, "
      "  (SELECT COUNT(*) FROM u "
      "   WHERE u.id = t.ref_id "
      "     AND (EXISTS (SELECT 1 FROM w WHERE w.u_id = u.id) OR t.v > 0)) "
      "FROM t");
  EXPECT_NE(nested_plan.find("SCALAR(SubPlan 1)"), std::string::npos)
      << nested_plan;
  EXPECT_NE(nested_plan.find("EXISTS(SubPlan 2)"), std::string::npos)
      << nested_plan;
  EXPECT_NE(nested_plan.find("SubPlan 1\n"), std::string::npos) << nested_plan;
  EXPECT_NE(nested_plan.find("SubPlan 2\n"), std::string::npos) << nested_plan;
}

TEST(P14PlannerSubqueryPlanTest,
     ExplainAnalyzeAccumulatesSubplanLoopsAndReportsNeverExecuted) {
  P14TestDb env("explain_analyze_subplans");
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE t (id INT PRIMARY KEY, ref_id INT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE u (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY, ref_id INT)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO t VALUES (1, 10), (2, 20), (3, NULL), (4, 99)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO u VALUES (10, 'ten'), (20, 'twenty')")
          .ok());

  auto run_explain = [&](std::string_view sql) -> std::string {
    auto res = env.session->Execute(sql);
    EXPECT_TRUE(res.ok()) << res.status().message();
    std::string out;
    if (res.ok() && !res.value().empty()) {
      for (const auto& row : res.value()[0].rows) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  };

  // 1. Correlated `SubPlan 1` over 4 outer rows reports `loops=4` and
  //    accumulated `actual rows=2` on inner `IndexScan on u using PRIMARY`.
  const std::string corr_an = run_explain(
      "EXPLAIN ANALYZE SELECT t.id, (SELECT u.v FROM u WHERE u.id = t.ref_id) "
      "FROM t ORDER BY t.id");
  EXPECT_NE(corr_an.find("SubPlan 1\n"), std::string::npos) << corr_an;
  EXPECT_NE(corr_an.find("loops=4)"), std::string::npos) << corr_an;
  EXPECT_NE(corr_an.find("actual rows=2 "), std::string::npos) << corr_an;

  // 2. Uncorrelated `InitPlan 1` over 4 outer rows caches its result after 1
  //    execution and reports `loops=1`.
  const std::string uncorr_an = run_explain(
      "EXPLAIN ANALYZE SELECT id FROM t WHERE ref_id NOT IN (SELECT id FROM u)");
  EXPECT_NE(uncorr_an.find("InitPlan 1\n"), std::string::npos) << uncorr_an;
  EXPECT_NE(uncorr_an.find("loops=1)"), std::string::npos) << uncorr_an;

  // 3. Correlated `SubPlan 1` on an empty outer table is never invoked and
  //    reports `(never executed)`.
  const std::string empty_an = run_explain(
      "EXPLAIN ANALYZE SELECT e.id, (SELECT u.v FROM u WHERE u.id = e.ref_id) "
      "FROM empty_t e");
  EXPECT_NE(empty_an.find("SubPlan 1\n"), std::string::npos) << empty_an;
  EXPECT_NE(empty_an.find("(never executed)"), std::string::npos) << empty_an;

  // 4. Short-circuited `FALSE AND ...` inside a non-folded CASE expression
  //    never invokes its `InitPlan` and reports `(never executed)`.
  const std::string sc_an = run_explain(
      "EXPLAIN ANALYZE SELECT CASE WHEN id < 0 "
      "  THEN (SELECT COUNT(*) FROM u) ELSE 0 END FROM t");
  EXPECT_NE(sc_an.find("InitPlan 1\n"), std::string::npos) << sc_an;
  EXPECT_NE(sc_an.find("(never executed)"), std::string::npos) << sc_an;

  // 5. 2-level nested correlated subquery accumulates independent loop counts:
  //    outer `SubPlan 1` runs 4 times (once per row in `t`), inner `SubPlan 2`
  //    runs 2 times (only for `t` rows whose `ref_id` matches a row in `u`).
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE w (id INT PRIMARY KEY, u_id INT)")
          .ok());
  ASSERT_TRUE(env.session->Execute("INSERT INTO w VALUES (1, 10)").ok());

  const std::string two_lvl_an = run_explain(
      "EXPLAIN ANALYZE SELECT t.id, "
      "  (SELECT COUNT(*) FROM u "
      "   WHERE u.id = t.ref_id "
      "     AND (EXISTS (SELECT 1 FROM w WHERE w.u_id = u.id) OR t.id < 0)) "
      "FROM t ORDER BY t.id");
  EXPECT_NE(two_lvl_an.find("SubPlan 1\n"), std::string::npos) << two_lvl_an;
  EXPECT_NE(two_lvl_an.find("SubPlan 2\n"), std::string::npos) << two_lvl_an;
  EXPECT_NE(two_lvl_an.find("loops=4)"), std::string::npos) << two_lvl_an;
  EXPECT_NE(two_lvl_an.find("loops=2)"), std::string::npos) << two_lvl_an;
}

}  // namespace
}  // namespace rocksql
