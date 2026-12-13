// =============================================================================
// tests/unit/planner_subquery_plan_test.cpp — Subquery Pre-Planning
// =============================================================================
//
// Verifies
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
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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
  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();
  auto opt = Planner::OptimizeLogicalPlan(std::move(logical).value(),
                                          db.catalog()->View());
  auto phys = Planner::CreatePhysicalPlan(*opt, db.catalog()->View());
  EXPECT_TRUE(phys.ok()) << phys.status().message();
  return std::move(phys).value();
}

// Recursively collects every `PhysicalSubqueryExpr*` attached to `expr`
// (including nested subqueries inside `test_expr`).
void CollectSubqueryExprs(const PhysicalExpr* expr,
                          std::vector<const PhysicalSubqueryExpr*>* out) {
  if (expr == nullptr) {
    return;
  }
  VisitPhysicalExpr(*expr, [out](const PhysicalExpr& node) {
    if (node.kind == PhysicalExprKind::SUBQUERY) {
      out->push_back(&static_cast<const PhysicalSubqueryExpr&>(node));
    }
  });
}

// Walks `plan` and collects every `PhysicalSubqueryExpr*` attached to visible
// operator expressions.
void CollectPlanSubqueries(const PhysicalPlanNode& node,
                           std::vector<const PhysicalSubqueryExpr*>* out) {
  switch (node.kind) {
    case PhysicalPlanKind::INDEX_SCAN: {
      const auto& scan = static_cast<const PhysicalIndexScanNode&>(node);
      for (const PhysicalIndexScanRange& rng : scan.spec.ranges) {
        for (const auto& e : rng.eq_prefix_exprs) {
          CollectSubqueryExprs(e.get(), out);
        }
        if (rng.range_low.has_value()) {
          CollectSubqueryExprs(rng.range_low->expr.get(), out);
        }
        if (rng.range_high.has_value()) {
          CollectSubqueryExprs(rng.range_high->expr.get(), out);
        }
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
    case PhysicalPlanKind::TOP_N: {
      const auto& topn = static_cast<const PhysicalTopNNode&>(node);
      for (const auto& ob : topn.order_by) {
        CollectSubqueryExprs(ob.expr.get(), out);
      }
      CollectSubqueryExprs(topn.limit.get(), out);
      CollectSubqueryExprs(topn.offset.get(), out);
      break;
    }
    case PhysicalPlanKind::MERGE_JOIN: {
      const auto& mj = static_cast<const PhysicalMergeJoinNode&>(node);
      for (const auto& k : mj.left_keys) {
        CollectSubqueryExprs(k.get(), out);
      }
      for (const auto& k : mj.right_keys) {
        CollectSubqueryExprs(k.get(), out);
      }
      CollectSubqueryExprs(mj.residual_condition.get(), out);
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

TEST(PlannerSubqueryPlanTest,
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
          ->Execute(
              "INSERT INTO t VALUES (1, 10, 100), (2, 20, 200), (3, 99, 300)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO u VALUES (10, 1000), (20, 2000)").ok());

  // 1. Mixed SCALAR, ARRAY, EXISTS, NOT IN, nested `test_expr` subquery
  //    `(SELECT ...) IN (SELECT ...)`, and `LIMIT (SELECT ...)`: every
  //    surviving `BoundSubqueryExpr` must carry a non-null `compiled_plan`
  //    immediately after `CreatePhysicalPlan` (decorrelated ones are lowered
  //    to joins).
  const std::string_view kComplexSql =
      "SELECT t.id, "
      "       (SELECT u.v FROM u WHERE u.id = t.ref_id) AS sv, "
      "       ARRAY(SELECT u.v FROM u WHERE u.id <= t.ref_id ORDER BY u.id) AS "
      "av "
      "FROM t "
      "WHERE (EXISTS (SELECT 1 FROM u WHERE u.id = t.ref_id) "
      "       OR t.ref_id NOT IN (SELECT u.id FROM u)) "
      "  AND (SELECT MIN(u.id) FROM u) IN (SELECT u.id FROM u) "
      "ORDER BY t.id "
      "LIMIT (SELECT COUNT(*) FROM t)";

  auto phys = BuildPhysPlan(*env.db, kComplexSql);
  ASSERT_NE(phys, nullptr);

  std::vector<const PhysicalSubqueryExpr*> subs;
  CollectPlanSubqueries(*phys, &subs);
  // Surviving `PhysicalSubqueryExpr`s: `ARRAY`, `(SELECT MIN(u.id))`,
  // `(SELECT MIN) IN (SELECT u.id)`, and `LIMIT (SELECT COUNT(*))`.
  ASSERT_GE(subs.size(), 4u);

  for (const PhysicalSubqueryExpr* sub : subs) {
    ASSERT_NE(sub, nullptr);
    ASSERT_NE(sub->compiled_plan, nullptr)
        << "PhysicalSubqueryExpr must be eagerly compiled by "
           "CreatePhysicalPlan";

    // `Clone()` must share the exact same immutable `PhysicalPlanNode*` pointer
    // in O(1) so telemetry node pointers match across `PipelineBuilder`.
    auto cloned_expr = sub->Clone();
    ASSERT_EQ(cloned_expr->kind, PhysicalExprKind::SUBQUERY);
    const auto& cloned_sub =
        static_cast<const PhysicalSubqueryExpr&>(*cloned_expr);
    EXPECT_EQ(cloned_sub.compiled_plan.get(), sub->compiled_plan.get());
  }

  // 2. Uncorrelated scalar subquery inside PK `PhysicalIndexScanSpec` bound
  //    also gets precompiled during `CreatePhysicalPlan`.
  auto idx_phys = BuildPhysPlan(
      *env.db, "SELECT v FROM u WHERE id = (SELECT MIN(u.id) FROM u)");
  std::vector<const PhysicalSubqueryExpr*> idx_subs;
  CollectPlanSubqueries(*idx_phys, &idx_subs);
  ASSERT_EQ(idx_subs.size(), 1u);
  ASSERT_NE(idx_subs[0]->compiled_plan, nullptr);

  // 3. End-to-end execution of the complex query produces exact rows.
  auto exec_res = env.session->Execute(kComplexSql);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  ASSERT_EQ(exec_res.value()[0].rows.size(), 3u);
  EXPECT_EQ(exec_res.value()[0].rows[0][0].GetInt4(), 1);
  EXPECT_EQ(exec_res.value()[0].rows[0][1].GetInt4(), 1000);
  EXPECT_EQ(exec_res.value()[0].rows[0][2].Type(),
            LogicalType::Array(LogicalType{TypeId::INT4}));
  EXPECT_EQ(exec_res.value()[0].rows[0][2].ToPgText(), "{1000}");
  EXPECT_EQ(exec_res.value()[0].rows[1][0].GetInt4(), 2);
  EXPECT_EQ(exec_res.value()[0].rows[1][1].GetInt4(), 2000);
  EXPECT_EQ(exec_res.value()[0].rows[1][2].ToPgText(), "{1000,2000}");
  EXPECT_EQ(exec_res.value()[0].rows[2][0].GetInt4(), 3);
  EXPECT_TRUE(exec_res.value()[0].rows[2][1].IsNull());
  EXPECT_EQ(exec_res.value()[0].rows[2][2].ToPgText(), "{1000,2000}");
}

TEST(PlannerSubqueryPlanTest,
     MultiLevelAndGrandparentCorrelatedSubqueriesPreplanAndExecute) {
  P14TestDb env("multilevel_correlated");
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE a (id INT PRIMARY KEY, x INT)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE b (id INT PRIMARY KEY, a_id INT, y INT)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE c (id INT PRIMARY KEY, b_id INT, z INT)")
          .ok());

  ASSERT_TRUE(
      env.session->Execute("INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO b VALUES (100, 1, 5), (101, 2, 15)")
          .ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO c VALUES (1000, 100, 10), (1001, 101, 99)")
          .ok());

  // 2-level correlated subquery where innermost `c` references BOTH parent
  // `b.id` (depth 1) AND grandparent `a.x` (depth 2). Verify both decorrelated
  // execution AND surviving `SubPlan` precompilation (via `OFFSET 0`).
  constexpr std::string_view kTwoLevelSql =
      "SELECT a.id, "
      "       (SELECT COUNT(*) FROM b "
      "        WHERE b.a_id = a.id "
      "          AND EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id AND c.z = "
      "a.x)) "
      "FROM a ORDER BY a.id";

  constexpr std::string_view kTwoLevelSubplanSql =
      "SELECT a.id, "
      "       (SELECT COUNT(*) FROM b "
      "        WHERE b.a_id = a.id "
      "          AND EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id AND c.z = "
      "a.x) "
      "        OFFSET 0) "
      "FROM a ORDER BY a.id";

  auto phys = BuildPhysPlan(*env.db, kTwoLevelSubplanSql);
  std::vector<const PhysicalSubqueryExpr*> outer_subs;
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

TEST(PlannerSubqueryPlanTest,
     SubqueryExecutorRejectsUncompiledBoundSubqueryExpr) {
  P14TestDb env("uncompiled_subquery_error");
  ASSERT_TRUE(env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY)").ok());

  auto parsed = Parser::Parse("SELECT (SELECT COUNT(*) FROM t)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], env.db->catalog()->View());
  ASSERT_TRUE(bound.ok()) << bound.status().message();

  const auto& sel = static_cast<const BoundSelect&>(*bound.value());
  ASSERT_EQ(sel.select_list.size(), 1u);
  ASSERT_EQ(sel.select_list[0].expr->kind, BoundExprKind::SUBQUERY);

  // Construct an uncompiled `PhysicalSubqueryExpr` directly (`compiled_plan ==
  // nullptr`): executing it must fail fast with `INTERNAL_ERROR` rather than
  // compiling lazily inside `ExpressionExecutor`.
  PhysicalSubqueryExpr uncompiled(SubqueryKind::SCALAR,
                                  LogicalType{TypeId::INT8}, nullptr,
                                  /*is_correlated=*/false, /*subquery_id=*/0);
  EXPECT_EQ(uncompiled.compiled_plan, nullptr);

  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{}, 1);
  chunk.SetCardinality(1);
  Vector out(uncompiled.return_type, 1);

  ExecContext ctx;
  ctx.services.catalog = env.db->catalog();
  Status st = ExpressionExecutor::Evaluate(uncompiled, chunk, &out, &ctx);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);

  // Even on a 0-row `DataChunk`, an uncompiled `PhysicalSubqueryExpr` must fail
  // fast with `INTERNAL_ERROR` rather than silently succeeding.
  DataChunk empty_chunk;
  empty_chunk.Initialize(std::vector<LogicalType>{}, 0);
  empty_chunk.SetCardinality(0);
  Vector empty_out(uncompiled.return_type, 0);
  Status empty_st =
      ExpressionExecutor::Evaluate(uncompiled, empty_chunk, &empty_out, &ctx);
  EXPECT_FALSE(empty_st.ok());
  EXPECT_EQ(empty_st.sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(PlannerSubqueryPlanTest,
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
          ->Execute(
              "INSERT INTO t VALUES (1, 10, 1), (2, 20, 2), (3, NULL, 3), "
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

  // 1. Correlated scalar subquery (pinned to `SubPlan` via `OFFSET 0`) exposes
  //    `SCALAR(SubPlan 1)` and its inner PK
  //    `IndexScan on u using PRIMARY (cols=[v], cond=[id = outer#ref_id])`
  //    in `EXPLAIN`.
  const std::string corr_plan = run_explain(
      "EXPLAIN SELECT t.id, "
      "  (SELECT u.v FROM u WHERE u.id = t.ref_id OFFSET 0) "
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

  const std::string idx_bound_plan =
      run_explain("EXPLAIN SELECT v FROM u WHERE id = (SELECT MIN(id) FROM u)");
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
      "WHERE 1 NOT IN (SELECT u.id FROM u)");
  EXPECT_NE(upd_plan.find("IN(InitPlan 1)"), std::string::npos) << upd_plan;
  EXPECT_EQ(count_occurrences(upd_plan, "InitPlan 1\n"), 1u) << upd_plan;
  EXPECT_EQ(upd_plan.find("InitPlan 2"), std::string::npos) << upd_plan;

  const std::string lock_plan = run_explain(
      "EXPLAIN SELECT id FROM t "
      "WHERE 1 NOT IN (SELECT u.id FROM u) FOR UPDATE");
  EXPECT_NE(lock_plan.find("IN(InitPlan 1)"), std::string::npos) << lock_plan;
  EXPECT_EQ(count_occurrences(lock_plan, "InitPlan 1\n"), 1u) << lock_plan;
  EXPECT_EQ(lock_plan.find("InitPlan 2"), std::string::npos) << lock_plan;

  const std::string del_plan = run_explain(
      "EXPLAIN DELETE FROM t "
      "WHERE 1 NOT IN (SELECT u.id FROM u)");
  EXPECT_NE(del_plan.find("IN(InitPlan 1)"), std::string::npos) << del_plan;
  EXPECT_EQ(count_occurrences(del_plan, "InitPlan 1\n"), 1u) << del_plan;
  EXPECT_EQ(del_plan.find("InitPlan 2"), std::string::npos) << del_plan;

  // 4. `VALUES` and `FunctionScan` (`generate_series`) reference their attached
  //    `InitPlan` inline so no orphan subplan blocks are emitted.
  const std::string vals_plan =
      run_explain("EXPLAIN VALUES ((SELECT COUNT(*) FROM u))");
  EXPECT_NE(vals_plan.find("Values (rows=1, exprs=[(SCALAR(InitPlan 1))])"),
            std::string::npos)
      << vals_plan;
  EXPECT_NE(vals_plan.find("InitPlan 1\n"), std::string::npos) << vals_plan;

  const std::string tvf_plan = run_explain(
      "EXPLAIN SELECT * FROM generate_series(1, (SELECT COUNT(*) FROM u))");
  EXPECT_NE(
      tvf_plan.find(
          "FunctionScan on generate_series (args=[1, SCALAR(InitPlan 1)])"),
      std::string::npos)
      << tvf_plan;
  EXPECT_NE(tvf_plan.find("InitPlan 1\n"), std::string::npos) << tvf_plan;

  // 5. 2-level nested correlated subquery (pinned to `SubPlan` via `OFFSET 0`)
  //    shows `SubPlan 1` containing `SubPlan 2` with both inner physical trees
  //    expanded.
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE w (id INT PRIMARY KEY, u_id INT)")
          .ok());
  const std::string nested_plan = run_explain(
      "EXPLAIN SELECT t.id, "
      "  (SELECT COUNT(*) FROM u "
      "   WHERE u.id = t.ref_id "
      "     AND (EXISTS (SELECT 1 FROM w WHERE w.u_id = u.id OFFSET 0) "
      "          OR t.v > 0) "
      "   OFFSET 0) "
      "FROM t");
  EXPECT_NE(nested_plan.find("SCALAR(SubPlan 1)"), std::string::npos)
      << nested_plan;
  EXPECT_NE(nested_plan.find("EXISTS(SubPlan 2)"), std::string::npos)
      << nested_plan;
  EXPECT_NE(nested_plan.find("SubPlan 1\n"), std::string::npos) << nested_plan;
  EXPECT_NE(nested_plan.find("SubPlan 2\n"), std::string::npos) << nested_plan;
}

TEST(PlannerSubqueryPlanTest,
     ExplainAnalyzeAccumulatesSubplanLoopsAndReportsNeverExecuted) {
  P14TestDb env("explain_analyze_subplans");
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE t (id INT PRIMARY KEY, ref_id INT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE u (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE empty_t (id INT PRIMARY KEY, ref_id INT)")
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
      "EXPLAIN ANALYZE SELECT t.id, "
      "  (SELECT u.v FROM u WHERE u.id = t.ref_id OFFSET 0) "
      "FROM t ORDER BY t.id");
  EXPECT_NE(corr_an.find("SubPlan 1\n"), std::string::npos) << corr_an;
  EXPECT_NE(corr_an.find("loops=4)"), std::string::npos) << corr_an;
  EXPECT_NE(corr_an.find("actual rows=2 "), std::string::npos) << corr_an;

  // 2. Uncorrelated `InitPlan 1` over 4 outer rows caches its result after 1
  //    execution and reports `loops=1`.
  const std::string uncorr_an = run_explain(
      "EXPLAIN ANALYZE SELECT id FROM t WHERE 1 NOT IN (SELECT id FROM u)");
  EXPECT_NE(uncorr_an.find("InitPlan 1\n"), std::string::npos) << uncorr_an;
  EXPECT_NE(uncorr_an.find("loops=1)"), std::string::npos) << uncorr_an;

  // 3. Correlated `SubPlan 1` on an empty outer table is never invoked and
  //    reports `(never executed)`.
  const std::string empty_an = run_explain(
      "EXPLAIN ANALYZE SELECT e.id, "
      "  (SELECT u.v FROM u WHERE u.id = e.ref_id OFFSET 0) "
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
      "     AND (EXISTS (SELECT 1 FROM w WHERE w.u_id = u.id OFFSET 0) "
      "          OR t.id < 0) "
      "   OFFSET 0) "
      "FROM t ORDER BY t.id");
  EXPECT_NE(two_lvl_an.find("SubPlan 1\n"), std::string::npos) << two_lvl_an;
  EXPECT_NE(two_lvl_an.find("SubPlan 2\n"), std::string::npos) << two_lvl_an;
  EXPECT_NE(two_lvl_an.find("loops=4)"), std::string::npos) << two_lvl_an;
  EXPECT_NE(two_lvl_an.find("loops=2)"), std::string::npos) << two_lvl_an;
}

TEST(PlannerSubqueryPlanTest,
     ClonedInitPlansTelemetryOptOutOperatorsAndSnapshotReadTs) {
  P14TestDb env("review_fixes_coverage");
  ASSERT_TRUE(
      env.session
          ->Execute("CREATE TABLE t (id INT PRIMARY KEY, ref_id INT, v INT)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("CREATE TABLE u (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      env.session
          ->Execute("INSERT INTO t VALUES (1, 10, 5), (2, 20, 10), (3, 30, 15)")
          .ok());
  ASSERT_TRUE(
      env.session->Execute("INSERT INTO u VALUES (10, 1), (20, 2)").ok());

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

  // 1. Cloned uncorrelated subqueries (via derived-table `PredicatePushdown`
  //    and `ORDER BY` alias expansion) receive distinct `subquery_id`s per
  //    `compiled_plan` so `EXPLAIN ANALYZE` never reports bogus
  //    `(never executed)` on an executed `InitPlan`.
  const std::string pushed_an = run_explain(
      "EXPLAIN ANALYZE "
      "SELECT d.id, d.m "
      "FROM (SELECT t.id, (SELECT MAX(u.id) FROM u) AS m FROM t) d "
      "WHERE d.m > 0 AND d.m < 100");
  EXPECT_NE(pushed_an.find("InitPlan 1\n"), std::string::npos) << pushed_an;
  EXPECT_EQ(pushed_an.find("(never executed)"), std::string::npos) << pushed_an;

  const std::string ord_an = run_explain(
      "EXPLAIN ANALYZE "
      "SELECT (SELECT COUNT(*) FROM u) AS cnt, id FROM t ORDER BY cnt, id");
  EXPECT_NE(ord_an.find("InitPlan 1\n"), std::string::npos) << ord_an;
  EXPECT_EQ(ord_an.find("(never executed)"), std::string::npos) << ord_an;

  // 2. `EXPLAIN ANALYZE` on `HashAgg` and `NestedLoopJoin` containing scalar
  //    subqueries renders and executes `InitPlan` cleanly with `loops=1`.
  const std::string agg_an = run_explain(
      "EXPLAIN ANALYZE "
      "SELECT id, SUM(v + (SELECT MIN(u.id) FROM u)) FROM t GROUP BY id");
  EXPECT_NE(agg_an.find("InitPlan 1\n"), std::string::npos) << agg_an;
  EXPECT_NE(agg_an.find("loops=1)"), std::string::npos) << agg_an;

  const std::string nlj_an = run_explain(
      "EXPLAIN ANALYZE "
      "SELECT t.id, u.id FROM t INNER JOIN u "
      "ON t.id < u.id AND u.id = (SELECT MAX(id) FROM u)");
  EXPECT_NE(nlj_an.find("NestedLoopJoin"), std::string::npos) << nlj_an;
  EXPECT_NE(nlj_an.find("InitPlan 1\n"), std::string::npos) << nlj_an;
  EXPECT_NE(nlj_an.find("loops=1)"), std::string::npos) << nlj_an;

  // 3. `PipelineBuilder::BuildExecutor(..., /*collect_telemetry=*/false, &ctx)`
  //    honors opt-out even when `ctx.state.telemetry != nullptr`.
  auto sub_phys = BuildPhysPlan(
      *env.db, "SELECT id FROM t WHERE 1 NOT IN (SELECT id FROM u)");
  detail::PipelineTelemetryTable foreign_table;
  ExecContext opt_out_ctx;
  opt_out_ctx.state.telemetry = &foreign_table;

  auto txn = env.db->txn_manager()->Begin();
  auto exec_res =
      PipelineBuilder::BuildExecutor(*sub_phys, txn.get(), env.db->catalog(),
                                     /*collect_telemetry=*/false, &opt_out_ctx);
  ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
  ASSERT_TRUE(exec_res.value()->Execute().ok());
  EXPECT_TRUE(foreign_table.records.empty());
  EXPECT_TRUE(env.db->txn_manager()->Commit(txn.get()).ok());

  // 4. `snapshot_read_ts` forwarded into `Planner::CreatePhysicalPlan` gives
  //    inner subqueries consistent MVCC statistics visibility (after ANALYZE,
  //    `u` row estimate drops from the 1000-row default to 2 rows).
  ASSERT_TRUE(env.session->Execute("ANALYZE u").ok());
  auto parsed =
      Parser::Parse("SELECT id FROM t WHERE 1 NOT IN (SELECT id FROM u)");
  ASSERT_TRUE(parsed.ok());
  auto bound = Binder::Bind(*parsed.value()[0], env.db->catalog()->View());
  ASSERT_TRUE(bound.ok());
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  ASSERT_TRUE(logical.ok());
  auto opt = Planner::OptimizeLogicalPlan(std::move(logical).value(),
                                          env.db->catalog()->View());
  auto phys_live = Planner::CreatePhysicalPlan(*opt, env.db->catalog()->View());
  ASSERT_TRUE(phys_live.ok());
  std::vector<const PhysicalSubqueryExpr*> live_subs;
  CollectPlanSubqueries(*phys_live.value(), &live_subs);
  ASSERT_EQ(live_subs.size(), 1u);
  ASSERT_NE(live_subs[0]->compiled_plan, nullptr);
  EXPECT_DOUBLE_EQ(live_subs[0]->compiled_plan->estimated_rows, 2.0);
}

}  // namespace
}  // namespace rocksql
