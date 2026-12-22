// =============================================================================
// tests/unit/eager_agg_partitioned_topn_test.cpp
// =============================================================================
//
// Unit tests for Eager Aggregation & Partitioned TopN:
//   - Task 1: GUC toggles (`enable_eager_aggregation`,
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
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "tests/common/test_db_fixture.hpp"

namespace rocksql {
namespace {

struct TestDbHandle {
  std::unique_ptr<test::ScopedTempDir> dir;
  std::unique_ptr<Database> db;

  Database& operator*() const noexcept { return *db; }
  Database* operator->() const noexcept { return db.get(); }
  Database* get() const noexcept { return db.get(); }
  explicit operator bool() const noexcept { return db != nullptr; }
};

TestDbHandle OpenFreshDb(const char* name) {
  TestDbHandle h;
  h.dir = std::make_unique<test::ScopedTempDir>(name);
  DbConfig cfg;
  h.db = test::OpenTestDb(*h.dir, cfg);
  return h;
}

using test::ExecOk;

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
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
  const bool next_seen = seen_join || node->kind == LogicalPlanKind::JOIN;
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
  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();

  OptimizerContext ctx;
  ctx.catalog = db.catalog()->View();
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
// Task 1: GUC Toggles
// =============================================================================

TEST(EagerAggPartitionedTopNTest, OlapRewriteGucTogglesSetShowResetAndLocal) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_gucs");
  ASSERT_TRUE(db);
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

TEST(EagerAggPartitionedTopNTest, SpatialEnableJoinGucRoundTrip) {
  auto db = OpenFreshDb("rocksql_spatial_enable_join_guc");
  ASSERT_TRUE(db);
  Session sess(db.get());

  EXPECT_EQ(ShowGuc(sess, "spatial.enable_join"), "on");
  EXPECT_TRUE(sess.effective_optimizer_config().toggles.enable_spatial_join);

  ExecOk(sess, "SET spatial.enable_join = off");
  EXPECT_EQ(ShowGuc(sess, "spatial.enable_join"), "off");
  EXPECT_FALSE(sess.effective_optimizer_config().toggles.enable_spatial_join);

  ExecOk(sess, "SET spatial.enable_join = on");
  EXPECT_EQ(ShowGuc(sess, "spatial.enable_join"), "on");
  EXPECT_TRUE(sess.effective_optimizer_config().toggles.enable_spatial_join);

  ExecOk(sess, "BEGIN");
  ExecOk(sess, "SET LOCAL spatial.enable_join = off");
  EXPECT_EQ(ShowGuc(sess, "spatial.enable_join"), "off");
  EXPECT_FALSE(sess.effective_optimizer_config().toggles.enable_spatial_join);
  ExecOk(sess, "ROLLBACK");
  EXPECT_EQ(ShowGuc(sess, "spatial.enable_join"), "on");
  EXPECT_TRUE(sess.effective_optimizer_config().toggles.enable_spatial_join);

  ExecOk(sess, "SET spatial.enable_join = off");
  ExecOk(sess, "RESET spatial.enable_join");
  EXPECT_EQ(ShowGuc(sess, "spatial.enable_join"), "on");
  EXPECT_TRUE(sess.effective_optimizer_config().toggles.enable_spatial_join);

  OptimizerToggles a;
  OptimizerToggles b;
  EXPECT_EQ(a, b);
  b.enable_spatial_join = false;
  EXPECT_NE(a, b);
}

// =============================================================================
// Task 1: Eager Aggregation — INNER JOIN, All Aggregates, 1:M, AVG(INT8)
// =============================================================================

TEST(EagerAggPartitionedTopNTest,
     EagerAggregationInnerJoinPushesPartialAggAndMatchesBaseline) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_eager_inner");
  ASSERT_TRUE(db);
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

  // 1. Standard SUM / COUNT / MIN / MAX / BOOL_AND / BOOL_OR / AVG(INT4)
  const std::string sql_all =
      "SELECT d.region, SUM(s.amt), COUNT(*), COUNT(s.amt), MIN(s.amt), "
      "       MAX(s.amt), BOOL_AND(s.flag), BOOL_OR(s.flag), AVG(s.amt) "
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

TEST(EagerAggPartitionedTopNTest,
     EagerAggregationManyToOneAndManyToManyMultiplicityExact) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_eager_m2m");
  ASSERT_TRUE(db);
  Session sess(db.get());

  // Dimension `dim` has DUPLICATE keys `k` (1:M multiplicity on D side!).
  ExecOk(sess,
         "CREATE TABLE dim (id INT PRIMARY KEY, k INT NOT NULL, grp TEXT)");
  ExecOk(sess, "CREATE TABLE fact (id INT PRIMARY KEY, k INT NOT NULL, v INT)");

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

TEST(EagerAggPartitionedTopNTest, EagerAggregationLeftJoinLhsAndRhsSemantics) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_eager_left");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE dim (id INT PRIMARY KEY, grp TEXT NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE fact (id INT PRIMARY KEY, dim_id INT NOT NULL, v INT)");

  // dim has id=1,2,3,99 (99 has NO matching fact rows).
  // fact has dim_id=1,2,3,4 (4 has NO matching dim rows).
  ExecOk(
      sess,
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

TEST(EagerAggPartitionedTopNTest,
     EagerAggregationSafetyGuardsBlockUnsoundOrUnprofitableRewrites) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_eager_guards");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE d (id INT PRIMARY KEY, grp TEXT NOT NULL)");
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

// =============================================================================
// Task 2: Partitioned Top-N (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, Spill)
// =============================================================================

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

QueryResult AssertPartitionedTopNMatchesBaseline(Session& sess,
                                                 std::string_view sql) {
  ExecOk(sess, "SET enable_partitioned_topn = off");
  QueryResult base = ExecQuery(sess, sql);
  ExecOk(sess, "SET enable_partitioned_topn = on");
  QueryResult opt = ExecQuery(sess, sql);
  EXPECT_EQ(RowsToStrings(opt), RowsToStrings(base))
      << "Partitioned Top-N mismatch for SQL:\n"
      << sql;
  return opt;
}

TEST(EagerAggPartitionedTopNTest,
     PartitionedTopNRowNumberRankDenseRankAndTieEviction) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_ptopn_core");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE scores ("
         "  id INT PRIMARY KEY, "
         "  dept TEXT, "
         "  val INT NOT NULL"
         ")");
  // Carefully craft tie sequences including:
  //   - dept 'A': val = 10, 20, 10, 30 (arriving 10 then 20 then 10 MUST evict
  //     20 for RANK <= 2!)
  //   - dept 'B': val = 10, 20, 20, 20, 30 (keeps all three 20s at rank 2!)
  //   - dept 'C': val = 5, 5, 5, 10 (keeps all three 5s at rank 1 for RANK <= 2
  //     and keeps 5,5,5,10 for DENSE_RANK <= 2!)
  //   - dept NULL: val = 100, 50, 50, 10 (NULL partition grouping!)
  ExecOk(
      sess,
      "INSERT INTO scores VALUES "
      "(1, 'A', 10), (2, 'A', 20), (3, 'A', 10), (4, 'A', 30), "
      "(5, 'B', 10), (6, 'B', 20), (7, 'B', 20), (8, 'B', 20), (9, 'B', 30), "
      "(10, 'C', 5), (11, 'C', 5), (12, 'C', 5), (13, 'C', 10), "
      "(14, NULL, 100), (15, NULL, 50), (16, NULL, 50), (17, NULL, 10)");

  // 1. ROW_NUMBER() <= 2
  {
    const std::string sql =
        "SELECT dept, id, val, rn FROM ("
        "  SELECT dept, id, val, "
        "         ROW_NUMBER() OVER (PARTITION BY dept ORDER BY val ASC, id "
        "ASC) AS rn "
        "  FROM scores"
        ") s WHERE rn <= 2 ORDER BY dept NULLS LAST, rn, id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=2"), std::string::npos)
        << exp;
    EXPECT_EQ(exp.find("Window ["), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql);

    // Toggle OFF falls back to Window.
    ExecOk(sess, "SET enable_partitioned_topn = off");
    const std::string exp_off = ExplainPlan(sess, sql);
    EXPECT_EQ(exp_off.find("PartitionedTopN"), std::string::npos) << exp_off;
    EXPECT_NE(exp_off.find("Window ["), std::string::npos) << exp_off;
    ExecOk(sess, "SET enable_partitioned_topn = on");
  }

  // 2. RANK() <= 2 (tie eviction + boundary peer retention)
  {
    const std::string sql =
        "SELECT dept, id, val, rk FROM ("
        "  SELECT dept, id, val, "
        "         RANK() OVER (PARTITION BY dept ORDER BY val ASC) AS rk "
        "  FROM scores"
        ") s WHERE rk <= 2 ORDER BY dept NULLS LAST, rk, id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [RANK, k=2"), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql);
  }

  // 3. DENSE_RANK() <= 2
  {
    const std::string sql =
        "SELECT dept, id, val, drk FROM ("
        "  SELECT dept, id, val, "
        "         DENSE_RANK() OVER (PARTITION BY dept ORDER BY val ASC) AS "
        "drk "
        "  FROM scores"
        ") s WHERE drk <= 2 ORDER BY dept NULLS LAST, drk, id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [DENSE_RANK, k=2"), std::string::npos)
        << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql);
  }

  // 4. Residual `= 2` filter (uses k=2 and retains `= 2`)
  {
    const std::string sql =
        "SELECT dept, id, val, rn FROM ("
        "  SELECT dept, id, val, "
        "         ROW_NUMBER() OVER (PARTITION BY dept ORDER BY val ASC, id "
        "ASC) AS rn "
        "  FROM scores"
        ") s WHERE rn = 2 ORDER BY dept NULLS LAST, id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=2"), std::string::npos)
        << exp;
    EXPECT_NE(exp.find("Filter"), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql);
  }

  // 5. Strict `< 3` equivalent to `<= 2` and `= 1` unwraps Filter completely
  {
    const std::string sql_eq1 =
        "SELECT dept, val, rn FROM ("
        "  SELECT dept, val, "
        "         ROW_NUMBER() OVER (PARTITION BY dept ORDER BY val ASC, id "
        "ASC) AS rn "
        "  FROM scores"
        ") s WHERE rn = 1 ORDER BY dept NULLS LAST";
    const std::string exp = ExplainPlan(sess, sql_eq1);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=1"), std::string::npos)
        << exp;
    EXPECT_EQ(exp.find("Filter"), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql_eq1);
  }
}

TEST(EagerAggPartitionedTopNTest,
     PartitionedTopNEmptyOrderByEmptyPartSortElimAndZeroKGuard) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_ptopn_edge");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE items (id INT PRIMARY KEY, grp INT NOT NULL, v INT NOT "
         "NULL)");
  ExecOk(sess,
         "INSERT INTO items VALUES "
         "(1, 1, 50), (2, 1, 20), (3, 1, 40), "
         "(4, 2, 10), (5, 2, 30), (6, 2, 0)");

  // 1. Empty ORDER BY: ROW_NUMBER keeps K rows per partition; RANK keeps all
  //    rows as rank 1.
  {
    const std::string sql_rn =
        "SELECT grp, COUNT(*) FROM ("
        "  SELECT grp, ROW_NUMBER() OVER (PARTITION BY grp) AS rn FROM items"
        ") s WHERE rn <= 2 GROUP BY grp ORDER BY grp";
    const std::string exp = ExplainPlan(sess, sql_rn);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=2"), std::string::npos)
        << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql_rn);

    const std::string sql_rk =
        "SELECT grp, COUNT(*) FROM ("
        "  SELECT grp, RANK() OVER (PARTITION BY grp) AS rk FROM items"
        ") s WHERE rk <= 1 GROUP BY grp ORDER BY grp";
    const std::string exp_rk = ExplainPlan(sess, sql_rk);
    EXPECT_NE(exp_rk.find("PartitionedTopN [RANK, k=1"), std::string::npos)
        << exp_rk;
    auto qr = AssertPartitionedTopNMatchesBaseline(sess, sql_rk);
    ASSERT_EQ(qr.rows.size(), 2u);
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 3);
    EXPECT_EQ(qr.rows[1][1].GetInt8(), 3);
  }

  // 2. Empty PARTITION BY exposes ORDER BY to eliminate enclosing Sort!
  {
    const std::string sql_global =
        "SELECT id, v, rn FROM ("
        "  SELECT id, v, ROW_NUMBER() OVER (ORDER BY v DESC, id ASC) AS rn "
        "  FROM items"
        ") s WHERE rn <= 3 ORDER BY v DESC, id ASC";
    const std::string exp = ExplainPlan(sess, sql_global);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=3"), std::string::npos)
        << exp;
    EXPECT_EQ(exp.find("Sort ("), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql_global);
  }

  // 3. `effective_k <= 0` returns 0 rows cleanly.
  {
    const std::string sql_zero =
        "SELECT id FROM ("
        "  SELECT id, ROW_NUMBER() OVER (PARTITION BY grp ORDER BY v) AS rn "
        "  FROM items"
        ") s WHERE rn <= 0";
    auto qr = AssertPartitionedTopNMatchesBaseline(sess, sql_zero);
    EXPECT_TRUE(qr.rows.empty());
  }
}

TEST(EagerAggPartitionedTopNTest,
     PartitionedTopNWorkMemSpillFallbackAndZeroMemoryLeak) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_ptopn_spill");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE wide_scores ("
         "  id INT PRIMARY KEY, "
         "  dept INT NOT NULL, "
         "  score INT NOT NULL, "
         "  payload TEXT NOT NULL"
         ")");
  // 1200 rows across 300 partitions with ~200B text payload (~280 KB total),
  // exceeding `work_mem = '64kB'` cleanly and exercising `SortRun 0` spill!
  ExecOk(
      sess,
      "INSERT INTO wide_scores "
      "SELECT g, g % 300, (g * 37) % 13, repeat('x', 200) || CAST(g AS TEXT) "
      "FROM generate_series(1, 1200) AS g");

  ExecOk(sess, "SET work_mem = '64kB'");

  const std::vector<std::string> queries = {
      "SELECT dept, id, score, rn FROM ("
      "  SELECT dept, id, score, payload, "
      "         ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC, id "
      "ASC) AS rn "
      "  FROM wide_scores"
      ") s WHERE rn <= 2 ORDER BY dept, rn, id",
      "SELECT dept, id, score, rk FROM ("
      "  SELECT dept, id, score, payload, "
      "         RANK() OVER (PARTITION BY dept ORDER BY score DESC) AS rk "
      "  FROM wide_scores"
      ") s WHERE rk <= 2 ORDER BY dept, rk, id",
      "SELECT dept, id, score, drk FROM ("
      "  SELECT dept, id, score, payload, "
      "         DENSE_RANK() OVER (PARTITION BY dept ORDER BY score DESC) AS "
      "drk "
      "  FROM wide_scores"
      ") s WHERE drk <= 2 ORDER BY dept, drk, id",
  };

  for (const std::string& sql : queries) {
    AssertPartitionedTopNMatchesBaseline(sess, sql);

    // Verify EXPLAIN ANALYZE executes cleanly and records spill under 64kB.
    auto qr = ExecQuery(sess, "EXPLAIN ANALYZE " + sql);
    std::string plan_text;
    for (const auto& row : qr.rows) {
      if (!row.empty()) {
        plan_text += row[0].ToPgText();
        plan_text += '\n';
      }
    }
    EXPECT_NE(plan_text.find("PartitionedTopN"), std::string::npos)
        << plan_text;
    EXPECT_NE(plan_text.find("spill="), std::string::npos) << plan_text;
  }

  // Zero memory leaked in RootMemoryPool after all spilled queries complete.
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// Hardening Regressions (Findings 1, 4, 6)
// =============================================================================

TEST(EagerAggPartitionedTopNTest,
     EagerAggLeftJoinNullableRhsGuardsNonNullStrictArgsAndOverflow) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_harden_eager");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE l_tbl (id INT PRIMARY KEY)");
  ExecOk(sess,
         "CREATE TABLE r_tbl ("
         "  id INT NOT NULL, "
         "  v INT, "
         "  big_v BIGINT, "
         "  fv DOUBLE PRECISION"
         ")");
  ExecOk(sess, "INSERT INTO l_tbl VALUES (1), (2)");
  ExecOk(sess,
         "INSERT INTO r_tbl "
         "SELECT 1, g, 1, 1.5 FROM generate_series(1, 100) AS g");
  // Join-discarded group `id = 999` with huge BIGINT & FLOAT8 values that
  // would overflow INT8 / FLOAT8 if summed before the join!
  ExecOk(sess,
         "INSERT INTO r_tbl VALUES "
         "(999, 1, 5000000000000000000, 1e308), "
         "(999, 2, 5000000000000000000, 1e308)");
  ExecOk(sess, "ANALYZE l_tbl");
  ExecOk(sess, "ANALYZE r_tbl");

  // Finding 1: LEFT JOIN nullable RHS with non-NULL-strict args/filters MUST
  // NOT push PartialAgg onto R and must preserve unmatched LHS row `(2, 1)`.
  const std::vector<std::string> unsafe_left_sqls = {
      "SELECT l.id, SUM(COALESCE(r.v, 1)) FROM l_tbl l LEFT JOIN r_tbl r "
      "ON l.id = r.id GROUP BY l.id ORDER BY l.id",
      "SELECT l.id, SUM(1) FROM l_tbl l LEFT JOIN r_tbl r "
      "ON l.id = r.id GROUP BY l.id ORDER BY l.id",
      "SELECT l.id, MIN(r.v IS NULL) FROM l_tbl l LEFT JOIN r_tbl r "
      "ON l.id = r.id GROUP BY l.id ORDER BY l.id",
      "SELECT l.id, SUM(1) FILTER (WHERE r.v IS NULL) "
      "FROM l_tbl l LEFT JOIN r_tbl r ON l.id = r.id GROUP BY l.id ORDER BY "
      "l.id",
  };
  for (const std::string& sql : unsafe_left_sqls) {
    OptimizerStats st;
    auto plan = OptimizeSqlWithStats(*db, sql, &st, true);
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(st.eager_agg_rewrites, 0u) << sql;
    AssertEagerAggMatchesBaseline(sess, sql);
  }

  // Strictly NULL-propagating arg & FILTER on nullable RHS remain eligible.
  {
    const std::string safe_left =
        "SELECT l.id, SUM(r.v), SUM(1) FILTER (WHERE r.v > 0) "
        "FROM l_tbl l LEFT JOIN r_tbl r ON l.id = r.id "
        "GROUP BY l.id ORDER BY l.id";
    OptimizerStats st;
    auto plan = OptimizeSqlWithStats(*db, safe_left, &st, true);
    ASSERT_NE(plan, nullptr);
    EXPECT_GE(st.eager_agg_rewrites, 1u);
    AssertEagerAggMatchesBaseline(sess, safe_left);
  }

  // Finding 6a: INNER JOIN `SUM(r.big_v)` pushes PartialAgg using 128-bit
  // `NUMERIC(38, 0)` so discarded group `999` (1e19 > INT64_MAX) never raises
  // spurious `22003 bigint out of range`.
  {
    const std::string sum_int8_sql =
        "SELECT l.id, SUM(r.big_v) "
        "FROM r_tbl r JOIN l_tbl l ON r.id = l.id "
        "GROUP BY l.id ORDER BY l.id";
    OptimizerStats st;
    auto plan = OptimizeSqlWithStats(*db, sum_int8_sql, &st, true);
    ASSERT_NE(plan, nullptr);
    EXPECT_GE(st.eager_agg_rewrites, 1u);
    EXPECT_TRUE(HasAggregateBelowJoin(plan.get()));
    auto qr = AssertEagerAggMatchesBaseline(sess, sum_int8_sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][1].GetInt8(), 100);
  }

  // Finding 6b: INNER JOIN `SUM(FLOAT8)` / `AVG(FLOAT8)` must not overflow on
  // discarded group `999` (`1e308 + 1e308`).
  {
    const std::string sum_f8_sql =
        "SELECT l.id, SUM(r.fv), AVG(r.fv) "
        "FROM r_tbl r JOIN l_tbl l ON r.id = l.id "
        "GROUP BY l.id ORDER BY l.id";
    AssertEagerAggMatchesBaseline(sess, sum_f8_sql);
  }

  // Finding 6c: Genuine INT8 overflow on a SURVIVING group still raises 22003.
  {
    ExecOk(sess, "INSERT INTO l_tbl VALUES (999)");
    ExecOk(sess, "ANALYZE l_tbl");
    auto res = sess.Execute(
        "SELECT l.id, SUM(r.big_v) FROM r_tbl r JOIN l_tbl l ON r.id = l.id "
        "GROUP BY l.id");
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  }
}

TEST(EagerAggPartitionedTopNTest,
     PartitionedTopNDoesNotBypassPrecedingFaultingSiblingConjunct) {
  auto db = OpenFreshDb("rocksql_eager_ptopn_harden_topn_fault");
  ASSERT_TRUE(db);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE t_fault (id INT PRIMARY KEY)");
  ExecOk(sess, "INSERT INTO t_fault VALUES (1), (2), (3)");

  // Finding 4: Preceding faulting sibling conjunct MUST NOT be bypassed by
  // pushing `rn <= 2` below it.
  const std::string fault_sql =
      "SELECT * FROM ("
      "  SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t_fault"
      ") s "
      "WHERE (CASE WHEN id = 3 THEN 1 / 0 = 1 ELSE TRUE END) AND rn <= 2";

  OptimizerStats st;
  auto plan = OptimizeSqlWithStats(*db, fault_sql, &st, true);
  ASSERT_NE(plan, nullptr);
  EXPECT_EQ(st.partitioned_topn_rewrites, 0u);

  auto res = sess.Execute(fault_sql);
  ASSERT_FALSE(res.ok());
  EXPECT_EQ(res.status().sql_state(), SqlState::DIVISION_BY_ZERO);
}

TEST(EagerAggPartitionedTopNTest,
     PartitionedTopNStreamingPresortedModesNullsMultiChunkAndSortElimination) {
  auto db = OpenFreshDb("rocksql_ptn_streaming_presorted");
  ASSERT_TRUE(db);
  Session sess(db.get());

  // 1. Covering composite index on `(dept ASC, score DESC)` enables streaming
  //    pre-sorted `PartitionedTopN` (`presorted=true`) directly over an ordered
  //    `IndexScan`, eliminating BOTH the hash-partition heap AND enclosing
  //    `ORDER BY dept, score DESC` `PhysicalSort`!
  ExecOk(sess,
         "CREATE TABLE ptn_idx ("
         "  id INT PRIMARY KEY,"
         "  dept INT,"
         "  score INT"
         ")");
  ExecOk(sess,
         "CREATE INDEX idx_ptn_dept_score ON ptn_idx (dept ASC, score DESC)");

  // Insert 3,200 rows spanning:
  //   - A multi-chunk partition (`dept = 1`, 2,500 rows > 2048 chunk size) with
  //     duplicate scores to exercise tie groups for `RANK`/`DENSE_RANK`
  //   - NULL partition keys (`dept IS NULL`, 150 rows) AND NULL order keys
  //     (`score IS NULL`, both in `dept = 2` and `dept IS NULL`) to verify
  //     exact SQL `NULL == NULL` grouping and peer equality
  //   - Multiple normal partitions (`dept = 2..10`)
  ExecOk(sess,
         "INSERT INTO ptn_idx "
         "SELECT g, 1, (g % 50) * 10 FROM generate_series(1, 2500) AS g");
  ExecOk(sess,
         "INSERT INTO ptn_idx "
         "SELECT 2500 + g, "
         "  CASE WHEN g <= 150 THEN NULL::INT ELSE 2 + (g % 9) END, "
         "  CASE WHEN g % 7 = 0 THEN NULL::INT ELSE (g % 25) * 10 END "
         "FROM generate_series(1, 700) AS g");
  ExecOk(sess, "ANALYZE ptn_idx");

  // 1a. `ROW_NUMBER` with `ORDER BY dept, score DESC` eliminates `Sort` and
  //     selects streaming `presorted=true` directly over `IndexScan`.
  {
    const std::string sql =
        "SELECT dept, score, rn FROM ("
        "  SELECT dept, score, "
        "         ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC) "
        "           AS rn "
        "  FROM ptn_idx"
        ") s WHERE rn <= 3 ORDER BY dept, score DESC";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=3"), std::string::npos)
        << exp;
    EXPECT_NE(exp.find("presorted=true"), std::string::npos) << exp;
    EXPECT_NE(exp.find("IndexScan on ptn_idx"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("Sort ("), std::string::npos)
        << "Expected enclosing Sort elimination with ordered IndexScan:\n"
        << exp;

    auto qr = AssertPartitionedTopNMatchesBaseline(sess, sql);
    // 10 non-null partitions (1..10) + 1 NULL partition = 11 partitions * 3 rows.
    EXPECT_EQ(qr.rows.size(), 33u);
  }

  // 1b. `RANK` with ties, NULL partitions, NULL order keys, and multi-chunk
  //     partitions must match exact `Window + Filter` baseline.
  {
    const std::string sql =
        "SELECT dept, score, rk FROM ("
        "  SELECT dept, score, "
        "         RANK() OVER (PARTITION BY dept ORDER BY score DESC) AS rk "
        "  FROM ptn_idx"
        ") s WHERE rk <= 3 ORDER BY dept, score DESC";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [RANK, k=3"), std::string::npos) << exp;
    EXPECT_NE(exp.find("presorted=true"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("Sort ("), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql);
  }

  // 1c. `DENSE_RANK` with ties, NULL partitions, NULL order keys, and
  //     multi-chunk partitions must match exact `Window + Filter` baseline.
  {
    const std::string sql =
        "SELECT dept, score, drk FROM ("
        "  SELECT dept, score, "
        "         DENSE_RANK() OVER (PARTITION BY dept ORDER BY score DESC) "
        "           AS drk "
        "  FROM ptn_idx"
        ") s WHERE drk <= 2 ORDER BY dept, score DESC";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [DENSE_RANK, k=2"), std::string::npos)
        << exp;
    EXPECT_NE(exp.find("presorted=true"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("Sort ("), std::string::npos) << exp;
    AssertPartitionedTopNMatchesBaseline(sess, sql);
  }

  // 1d. Empty input table under streaming pre-sorted mode emits 0 rows cleanly.
  {
    ExecOk(sess,
           "CREATE TABLE ptn_empty (id INT PRIMARY KEY, dept INT, score INT)");
    ExecOk(sess,
           "CREATE INDEX idx_ptn_empty ON ptn_empty (dept ASC, score DESC)");
    ExecOk(sess, "ANALYZE ptn_empty");

    const std::string sql =
        "SELECT dept, score, rn FROM ("
        "  SELECT dept, score, "
        "         ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC) "
        "           AS rn "
        "  FROM ptn_empty"
        ") s WHERE rn <= 2 ORDER BY dept, score DESC";
    auto qr = AssertPartitionedTopNMatchesBaseline(sess, sql);
    EXPECT_TRUE(qr.rows.empty());
  }

  // 2. Unindexed table without matching order must stay in hash-partitioned
  //    mode (no `presorted=true`, no full-input `Sort`).
  {
    ExecOk(sess,
           "CREATE TABLE ptn_unidx (id INT PRIMARY KEY, grp INT, val INT)");
    ExecOk(sess,
           "INSERT INTO ptn_unidx "
           "SELECT g, g % 20, g * 7 % 1000 FROM generate_series(1, 2000) AS g");
    ExecOk(sess, "ANALYZE ptn_unidx");

    const std::string sql =
        "SELECT grp, val, rn FROM ("
        "  SELECT grp, val, "
        "         ROW_NUMBER() OVER (PARTITION BY grp ORDER BY val DESC) AS rn "
        "  FROM ptn_unidx"
        ") s WHERE rn <= 2";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("PartitionedTopN [ROW_NUMBER, k=2"), std::string::npos)
        << exp;
    EXPECT_EQ(exp.find("presorted=true"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("Sort ("), std::string::npos) << exp;

    // Verify exact multiset parity against `enable_partitioned_topn = off`.
    const std::string ordered_sql = sql + " ORDER BY grp, rn";
    AssertPartitionedTopNMatchesBaseline(sess, ordered_sql);
  }

  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
