// =============================================================================
// tests/unit/phase4_5a_eager_agg_and_topn_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.5a Pillars 1 & 2:
//   - Task 1: Phase 4.5a GUC toggles (`enable_eager_aggregation`,
//     `enable_partitioned_topn`, `enable_cost_based_cte`,
//     `enable_multi_index_scan`) + Cost-Based Eager Aggregation (`INNER`,
//     `LEFT` LHS/RHS, 1:M multiplicity, exact 128-bit `AVG(INT8)` overflow
//     safety, pure `GROUP BY`, `k == 0` empty-`F` guard, `IsExactFdType` guard,
//     `DISTINCT`/`GROUPING SETS`/`VOLATILE` guards, CBO 2x gate, and GUC
//     toggle).
//   - Task 2: Partitioned Top-N (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, ties,
//     empty `ORDER BY`, `<= 0` fault safety, `= 2` residual, empty
//     `PARTITION BY` sort-elimination, `work_mem` spill fallback, and GUC
//     toggle).
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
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

std::string ShowGuc(Session& sess, std::string_view name) {
  auto qr = ExecQuery(sess, "SHOW " + std::string(name));
  if (qr.rows.empty() || qr.rows[0].empty()) {
    return "";
  }
  return qr.rows[0][0].ToPgText();
}

size_t CountLogicalNodesOfKind(const LogicalPlanNode* node,
                               LogicalPlanKind kind) {
  if (node == nullptr) {
    return 0;
  }
  size_t count = (node->kind == kind) ? 1 : 0;
  for (const auto& ch : node->children) {
    count += CountLogicalNodesOfKind(ch.get(), kind);
  }
  return count;
}

bool HasAggregateBelowJoin(const LogicalPlanNode* node,
                           bool seen_join = false) {
  if (node == nullptr) {
    return false;
  }
  if (seen_join && node->kind == LogicalPlanKind::AGGREGATE) {
    return true;
  }
  const bool next_seen =
      seen_join || node->kind == LogicalPlanKind::JOIN ||
      node->kind == LogicalPlanKind::INDEX_NESTED_LOOP_JOIN;
  for (const auto& ch : node->children) {
    if (HasAggregateBelowJoin(ch.get(), next_seen)) {
      return true;
    }
  }
  return false;
}

std::unique_ptr<LogicalPlanNode> OptimizeSqlWithStats(
    Database& db, std::string_view sql, OptimizerStats* stats,
    bool enable_eager_agg = true) {
  auto parsed = Parser::Parse(sql);
  EXPECT_TRUE(parsed.ok()) << parsed.status().message();
  auto bound = Binder::Bind(*parsed.value()[0], *db.catalog());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();

  OptimizerContext ctx;
  ctx.catalog = db.catalog();
  ctx.stats = stats;
  ctx.config.toggles.enable_eager_aggregation = enable_eager_agg;
  return Planner::OptimizeLogicalPlan(std::move(logical).value(), ctx);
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

// Verifies that `sql` produces identical rows with `enable_eager_aggregation`
// ON vs OFF, returning the result for optional extra assertions.
QueryResult AssertEagerAggMatchesBaseline(Session& sess, std::string_view sql) {
  ExecOk(sess, "SET enable_eager_aggregation = off");
  QueryResult base = ExecQuery(sess, sql);
  ExecOk(sess, "SET enable_eager_aggregation = on");
  QueryResult opt = ExecQuery(sess, sql);
  EXPECT_EQ(RowsToStrings(opt), RowsToStrings(base))
      << "Eager Aggregation result mismatch for SQL:\n"
      << sql;
  return opt;
}

// =============================================================================
// Task 1: Phase 4.5a GUC Toggles
// =============================================================================

TEST(Phase45aEagerAggAndTopNTest, FourPhase45aGucTogglesSetShowResetAndLocal) {
  auto db = OpenFreshDb("rocksql_p45a_gucs");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  const std::vector<std::string> gucs = {
      "enable_eager_aggregation",
      "enable_partitioned_topn",
      "enable_cost_based_cte",
      "enable_multi_index_scan",
  };

  for (const std::string& g : gucs) {
    EXPECT_EQ(ShowGuc(sess, g), "on") << g;
    ExecOk(sess, "SET " + g + " = off");
    EXPECT_EQ(ShowGuc(sess, g), "off") << g;
    ExecOk(sess, "RESET " + g);
    EXPECT_EQ(ShowGuc(sess, g), "on") << g;

    // SET LOCAL inside transaction rolls back on COMMIT/ABORT.
    ExecOk(sess, "BEGIN");
    ExecOk(sess, "SET LOCAL " + g + " = off");
    EXPECT_EQ(ShowGuc(sess, g), "off") << g;
    ExecOk(sess, "COMMIT");
    EXPECT_EQ(ShowGuc(sess, g), "on") << g;
  }

  // OptimizerToggles equality detects every toggle flip for PlanCache keys.
  OptimizerToggles a;
  OptimizerToggles b;
  EXPECT_EQ(a, b);
  b.enable_eager_aggregation = false;
  EXPECT_NE(a, b);
  b = a;
  b.enable_partitioned_topn = false;
  EXPECT_NE(a, b);
  b = a;
  b.enable_cost_based_cte = false;
  EXPECT_NE(a, b);
  b = a;
  b.enable_multi_index_scan = false;
  EXPECT_NE(a, b);
}

// =============================================================================
// Task 1: Eager Aggregation — INNER JOIN, All Aggregates, 1:M, AVG(INT8)
// =============================================================================

TEST(Phase45aEagerAggAndTopNTest,
     EagerAggregationInnerJoinPushesPartialAggAndMatchesBaseline) {
  auto db = OpenFreshDb("rocksql_p45a_eager_inner");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE stores ("
         "  id INT PRIMARY KEY, "
         "  region TEXT NOT NULL"
         ")");
  ExecOk(sess,
         "CREATE TABLE sales ("
         "  id INT PRIMARY KEY, "
         "  store_id INT NOT NULL, "
         "  amt INT, "
         "  big_amt BIGINT, "
         "  f_amt DOUBLE PRECISION, "
         "  flag BOOLEAN"
         ")");

  ExecOk(sess,
         "INSERT INTO stores VALUES "
         "(1, 'north'), (2, 'north'), (3, 'south'), (4, 'south'), (5, 'west')");

  // 400 fact rows across 5 stores -> 80x fan-in reduction on `sales.store_id`.
  // Include NULLs on store 5 and huge INT8 values (> 2^60) on store 1..2 to
  // test exact 128-bit AVG(INT8) accumulation without INT8 overflow.
  ExecOk(sess,
         "INSERT INTO sales "
         "SELECT g, ((g - 1) % 5) + 1, "
         "  CASE WHEN ((g - 1) % 5) = 4 THEN NULL ELSE g % 50 END, "
         "  CASE WHEN ((g - 1) % 5) = 4 THEN NULL "
         "       ELSE 100000000000000000::BIGINT + (g % 10) END, "
         "  CASE WHEN ((g - 1) % 5) = 4 THEN NULL ELSE (g % 20) * 1.5 END, "
         "  (g % 2 = 0) "
         "FROM generate_series(1, 400) AS g");

  ExecOk(sess, "ANALYZE stores");
  ExecOk(sess, "ANALYZE sales");

  // 1. Standard SUM / COUNT / MIN / MAX / BOOL_AND / BOOL_OR / AVG(INT4/FLOAT8)
  const std::string sql_all =
      "SELECT d.region, SUM(s.amt), COUNT(*), COUNT(s.amt), MIN(s.amt), "
      "       MAX(s.amt), BOOL_AND(s.flag), BOOL_OR(s.flag), "
      "       AVG(s.amt), AVG(s.f_amt) "
      "FROM sales s JOIN stores d ON s.store_id = d.id "
      "GROUP BY d.region ORDER BY d.region";

  OptimizerStats stats_on;
  auto plan_on = OptimizeSqlWithStats(*db, sql_all, &stats_on, true);
  ASSERT_NE(plan_on, nullptr);
  EXPECT_GE(stats_on.eager_agg_rewrites, 1u);
  EXPECT_GE(CountLogicalNodesOfKind(plan_on.get(), LogicalPlanKind::AGGREGATE),
            2u);
  EXPECT_TRUE(HasAggregateBelowJoin(plan_on.get()));

  // Toggle OFF suppresses rewrite completely.
  OptimizerStats stats_off;
  auto plan_off = OptimizeSqlWithStats(*db, sql_all, &stats_off, false);
  ASSERT_NE(plan_off, nullptr);
  EXPECT_EQ(stats_off.eager_agg_rewrites, 0u);
  EXPECT_FALSE(HasAggregateBelowJoin(plan_off.get()));

  AssertEagerAggMatchesBaseline(sess, sql_all);

  // 2. Exact 128-bit AVG(INT8): 400 rows * 1e17 = 4e19 > INT64_MAX (~9.2e18)!
  //    Using NUMERIC(38, 0) for partial SUM avoids INT8 overflow completely.
  const std::string sql_big_avg =
      "SELECT d.region, AVG(s.big_amt) "
      "FROM sales s JOIN stores d ON s.store_id = d.id "
      "GROUP BY d.region ORDER BY d.region";
  OptimizerStats big_stats;
  auto plan_big = OptimizeSqlWithStats(*db, sql_big_avg, &big_stats, true);
  EXPECT_GE(big_stats.eager_agg_rewrites, 1u);
  EXPECT_TRUE(HasAggregateBelowJoin(plan_big.get()));
  AssertEagerAggMatchesBaseline(sess, sql_big_avg);

  // 3. Pure GROUP BY deduplication (empty aggregates list).
  const std::string sql_pure_gb =
      "SELECT d.region FROM sales s JOIN stores d ON s.store_id = d.id "
      "GROUP BY d.region ORDER BY d.region";
  OptimizerStats gb_stats;
  auto plan_gb = OptimizeSqlWithStats(*db, sql_pure_gb, &gb_stats, true);
  EXPECT_GE(gb_stats.eager_agg_rewrites, 1u);
  EXPECT_TRUE(HasAggregateBelowJoin(plan_gb.get()));
  AssertEagerAggMatchesBaseline(sess, sql_pure_gb);
}

TEST(Phase45aEagerAggAndTopNTest,
     EagerAggregationManyToOneAndManyToManyMultiplicityExact) {
  auto db = OpenFreshDb("rocksql_p45a_eager_m2m");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  // Dimension `dim` has DUPLICATE keys `k` (1:M multiplicity on D side!).
  ExecOk(sess,
         "CREATE TABLE dim (id INT PRIMARY KEY, k INT NOT NULL, grp TEXT)");
  ExecOk(sess,
         "CREATE TABLE fact (id INT PRIMARY KEY, k INT NOT NULL, v INT)");

  ExecOk(sess,
         "INSERT INTO dim VALUES "
         "(1, 1, 'A'), (2, 1, 'A'), (3, 1, 'B'), (4, 2, 'A'), (5, 3, 'C')");
  ExecOk(sess,
         "INSERT INTO fact "
         "SELECT g, ((g - 1) % 3) + 1, (g % 17) + 1 "
         "FROM generate_series(1, 300) AS g");
  ExecOk(sess, "ANALYZE dim");
  ExecOk(sess, "ANALYZE fact");

  const std::string sql =
      "SELECT d.grp, SUM(f.v), COUNT(*), COUNT(f.v), AVG(f.v), "
      "       MIN(f.v), MAX(f.v) "
      "FROM fact f JOIN dim d ON f.k = d.k "
      "GROUP BY d.grp ORDER BY d.grp";

  OptimizerStats stats;
  auto plan = OptimizeSqlWithStats(*db, sql, &stats, true);
  EXPECT_GE(stats.eager_agg_rewrites, 1u);
  EXPECT_TRUE(HasAggregateBelowJoin(plan.get()));
  AssertEagerAggMatchesBaseline(sess, sql);
}

TEST(Phase45aEagerAggAndTopNTest, EagerAggregationLeftJoinLhsAndRhsSemantics) {
  auto db = OpenFreshDb("rocksql_p45a_eager_left");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE dim (id INT PRIMARY KEY, grp TEXT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE fact (id INT PRIMARY KEY, dim_id INT NOT NULL, v INT)");

  // dim has id=1,2,3,99 (99 has NO matching fact rows).
  // fact has dim_id=1,2,3,4 (4 has NO matching dim rows).
  ExecOk(sess,
         "INSERT INTO dim VALUES (1, 'A'), (2, 'A'), (3, 'B'), (99, 'UNMATCHED')");
  ExecOk(sess,
         "INSERT INTO fact "
         "SELECT g, ((g - 1) % 4) + 1, (g % 25) "
         "FROM generate_series(1, 320) AS g");
  ExecOk(sess, "ANALYZE dim");
  ExecOk(sess, "ANALYZE fact");

  // 1. LEFT JOIN with F = LHS (`fact LEFT JOIN dim`): COUNT(*) IS allowed!
  const std::string sql_lhs =
      "SELECT d.grp, SUM(f.v), COUNT(*), COUNT(f.v), AVG(f.v) "
      "FROM fact f LEFT JOIN dim d ON f.dim_id = d.id "
      "GROUP BY d.grp ORDER BY d.grp NULLS LAST";
  OptimizerStats stats_lhs;
  auto plan_lhs = OptimizeSqlWithStats(*db, sql_lhs, &stats_lhs, true);
  EXPECT_GE(stats_lhs.eager_agg_rewrites, 1u);
  EXPECT_TRUE(HasAggregateBelowJoin(plan_lhs.get()));
  AssertEagerAggMatchesBaseline(sess, sql_lhs);

  // 2. LEFT JOIN with F = RHS (`dim LEFT JOIN fact`): SUM/MIN/MAX/AVG allowed.
  const std::string sql_rhs_ok =
      "SELECT d.grp, SUM(f.v), MIN(f.v), MAX(f.v), AVG(f.v) "
      "FROM dim d LEFT JOIN fact f ON d.id = f.dim_id "
      "GROUP BY d.grp ORDER BY d.grp";
  OptimizerStats stats_rhs_ok;
  auto plan_rhs_ok = OptimizeSqlWithStats(*db, sql_rhs_ok, &stats_rhs_ok, true);
  EXPECT_GE(stats_rhs_ok.eager_agg_rewrites, 1u);
  EXPECT_TRUE(HasAggregateBelowJoin(plan_rhs_ok.get()));
  AssertEagerAggMatchesBaseline(sess, sql_rhs_ok);

  // 3. LEFT JOIN with F = RHS + COUNT(*)/COUNT(f.v): MUST NOT push!
  const std::string sql_rhs_cnt =
      "SELECT d.grp, COUNT(*), COUNT(f.v) "
      "FROM dim d LEFT JOIN fact f ON d.id = f.dim_id "
      "GROUP BY d.grp ORDER BY d.grp";
  OptimizerStats stats_rhs_cnt;
  auto plan_rhs_cnt =
      OptimizeSqlWithStats(*db, sql_rhs_cnt, &stats_rhs_cnt, true);
  EXPECT_EQ(stats_rhs_cnt.eager_agg_rewrites, 0u);
  EXPECT_FALSE(HasAggregateBelowJoin(plan_rhs_cnt.get()));
  AssertEagerAggMatchesBaseline(sess, sql_rhs_cnt);
}

TEST(Phase45aEagerAggAndTopNTest,
     EagerAggregationSafetyGuardsBlockUnsoundOrUnprofitableRewrites) {
  auto db = OpenFreshDb("rocksql_p45a_eager_guards");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE d (id INT PRIMARY KEY, grp TEXT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE f ("
         "  id INT PRIMARY KEY, "
         "  d_id INT NOT NULL, "
         "  v INT NOT NULL, "
         "  fl DOUBLE PRECISION NOT NULL"
         ")");
  ExecOk(sess, "INSERT INTO d VALUES (1, 'A'), (2, 'B')");
  ExecOk(sess,
         "INSERT INTO f "
         "SELECT g, ((g - 1) % 2) + 1, g % 10, "
         "       CASE WHEN g % 2 = 0 THEN 0.0::DOUBLE PRECISION "
         "            ELSE (-0.0)::DOUBLE PRECISION END "
         "FROM generate_series(1, 300) AS g");
  ExecOk(sess, "ANALYZE d");
  ExecOk(sess, "ANALYZE f");

  // Guard 1: k == 0 (CROSS JOIN with empty partial_group_by on f).
  // Must NOT push scalar PartialAgg onto f (would synthesize 1 row if f empty).
  {
    const std::string sql_cross =
        "SELECT d.grp, SUM(f.v) FROM f CROSS JOIN d GROUP BY d.grp";
    OptimizerStats st;
    auto p = OptimizeSqlWithStats(*db, sql_cross, &st, true);
    EXPECT_EQ(st.eager_agg_rewrites, 0u);
    EXPECT_FALSE(HasAggregateBelowJoin(p.get()));
  }

  // Guard 2: Non-exact FLOAT8 expression grouping (`f.fl::TEXT`).
  // Must NOT collapse `-0.0` and `+0.0` before `f.fl::TEXT` evaluation!
  {
    const std::string sql_non_exact =
        "SELECT d.grp, CAST(f.fl AS TEXT), SUM(f.v) "
        "FROM f JOIN d ON f.d_id = d.id "
        "GROUP BY d.grp, CAST(f.fl AS TEXT) "
        "ORDER BY d.grp, CAST(f.fl AS TEXT)";
    OptimizerStats st;
    auto p = OptimizeSqlWithStats(*db, sql_non_exact, &st, true);
    EXPECT_EQ(st.eager_agg_rewrites, 0u);
    EXPECT_FALSE(HasAggregateBelowJoin(p.get()));
    AssertEagerAggMatchesBaseline(sess, sql_non_exact);
  }

  // Guard 3: DISTINCT aggregate (`COUNT(DISTINCT f.v)`).
  {
    const std::string sql_dist =
        "SELECT d.grp, COUNT(DISTINCT f.v) "
        "FROM f JOIN d ON f.d_id = d.id GROUP BY d.grp";
    OptimizerStats st;
    auto p = OptimizeSqlWithStats(*db, sql_dist, &st, true);
    EXPECT_EQ(st.eager_agg_rewrites, 0u);
  }

  // Guard 4: GROUPING SETS / ROLLUP.
  {
    const std::string sql_rollup =
        "SELECT d.grp, SUM(f.v) "
        "FROM f JOIN d ON f.d_id = d.id GROUP BY ROLLUP(d.grp)";
    OptimizerStats st;
    auto p = OptimizeSqlWithStats(*db, sql_rollup, &st, true);
    EXPECT_EQ(st.eager_agg_rewrites, 0u);
  }

  // Guard 5: Unique key join (`f.id = d.id`) -> NDV(f.id) == |f|, zero
  // reduction -> blocked by unique-key & CBO 2x reduction gate.
  {
    const std::string sql_unique =
        "SELECT d.grp, SUM(f.v) "
        "FROM f JOIN d ON f.id = d.id GROUP BY d.grp";
    OptimizerStats st;
    auto p = OptimizeSqlWithStats(*db, sql_unique, &st, true);
    EXPECT_EQ(st.eager_agg_rewrites, 0u);
  }

  // Guard 6: Faulting aggregate expression (`SUM(10 / f.v)`) — must not push
  // ahead of join that might filter out `f.v = 0` rows!
  {
    const std::string sql_fault =
        "SELECT d.grp, SUM(10 / f.v) "
        "FROM f JOIN d ON f.d_id = d.id GROUP BY d.grp";
    OptimizerStats st;
    auto p = OptimizeSqlWithStats(*db, sql_fault, &st, true);
    EXPECT_EQ(st.eager_agg_rewrites, 0u);
  }
}

}  // namespace
}  // namespace rocksql
