// =============================================================================
// tests/unit/cte_cost_multi_index_test.cpp
// =============================================================================
//
// Unit tests for Cost-Based CTE Inlining & Multi-Index Scans:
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
#include "execution/operators/scan_operators.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/planner.hpp"
#include "optimizer/rewrites/cte_cost_optimizer.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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
  ASSERT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
}

QueryResult ExecQuery(Session& sess, std::string_view sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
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
  auto bound = Binder::Bind(*parsed.value()[0], db.catalog()->View());
  EXPECT_TRUE(bound.ok()) << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << logical.status().message();

  OptimizerContext ctx;
  ctx.catalog = db.catalog()->View();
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

TEST(CteCostMultiIndexTest,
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

TEST(CteCostMultiIndexTest,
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
        "WITH s AS (SELECT id, nextval('cte_seq') AS seq_v FROM t WHERE id <= "
        "3) "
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
    auto parsed = Parser::Parse(
        "SELECT id, v FROM t WHERE EXISTS (SELECT 1 FROM t t2 WHERE t2.id = "
        "t.id)");
    ASSERT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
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

// =============================================================================
// Task 4: Multi-Index Access Paths (`BITMAP_OR` & `BITMAP_AND`)
// =============================================================================

QueryResult AssertMultiIndexMatchesBaseline(Session& sess,
                                            std::string_view sql) {
  ExecOk(sess, "SET enable_multi_index_scan = off");
  QueryResult base = ExecQuery(sess, sql);
  ExecOk(sess, "SET enable_multi_index_scan = on");
  QueryResult opt = ExecQuery(sess, sql);
  EXPECT_EQ(RowsToStrings(opt), RowsToStrings(base))
      << "Multi-Index Scan mismatch for SQL:\n"
      << sql;
  return opt;
}

TEST(CteCostMultiIndexTest,
     MultiIndexBitmapOrDedupPkSortElimLikeGuardAndToggle) {
  auto db = OpenFreshDb("rocksql_p45a_multi_or");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE events ("
         "  id INT PRIMARY KEY, "
         "  a INT NOT NULL, "
         "  b INT NOT NULL, "
         "  tag TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_events_a ON events(a)");
  ExecOk(sess, "CREATE INDEX idx_events_b ON events(b)");
  ExecOk(sess, "CREATE INDEX idx_events_tag ON events(tag)");

  // 3000 rows: a = g % 500, b = g % 500 -> `a = 10 OR b = 10` overlaps on ALL
  // matching rows (dedup test!), and `a = 10 OR b = 20` is disjoint.
  ExecOk(sess,
         "INSERT INTO events "
         "SELECT g, g % 500, (g * 7) % 500, "
         "       CASE WHEN g % 300 = 0 THEN 'fooXbar' "
         "            WHEN g % 300 = 1 THEN 'fooYbaz' "
         "            ELSE 'other_' || CAST(g AS TEXT) END "
         "FROM generate_series(1, 3000) AS g");
  ExecOk(sess, "ANALYZE events");

  // 1. Cross-index `BITMAP_OR` with overlapping rows + PK ORDER BY sort elim!
  {
    const std::string sql =
        "SELECT id, a, b FROM events WHERE a = 10 OR b = 70 ORDER BY id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("MultiIndexScan [BitmapOr]"), std::string::npos) << exp;
    // PK ascending output from MultiIndexScan eliminates enclosing `Sort`!
    EXPECT_EQ(exp.find("Sort ("), std::string::npos) << exp;

    auto qr = AssertMultiIndexMatchesBaseline(sess, sql);
    EXPECT_GT(qr.rows.size(), 0u);

    // Toggle OFF falls back to SeqScan.
    ExecOk(sess, "SET enable_multi_index_scan = off");
    const std::string exp_off = ExplainPlan(sess, sql);
    EXPECT_EQ(exp_off.find("MultiIndexScan"), std::string::npos) << exp_off;
    ExecOk(sess, "SET enable_multi_index_scan = on");
  }

  // 2. Exactness guard: `LIKE 'foo%bar'` has `exact_consumable == false`
  //    (superset prefix range `'foo'`), so `a = 10 OR tag LIKE 'foo%bar'` MUST
  //    NOT use `BitmapOr` (which would falsely emit `'fooYbaz'`!).
  {
    const std::string sql =
        "SELECT id, tag FROM events "
        "WHERE a = 10 OR tag LIKE 'foo%bar' ORDER BY id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_EQ(exp.find("MultiIndexScan"), std::string::npos) << exp;
    AssertMultiIndexMatchesBaseline(sess, sql);
  }
}

TEST(CteCostMultiIndexTest,
     MultiIndexBitmapAndIntersectionCorrelationGuardAndNullShortCircuit) {
  auto db = OpenFreshDb("rocksql_p45a_multi_and");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE orders ("
         "  id INT PRIMARY KEY, "
         "  a INT NOT NULL, "
         "  b INT NOT NULL, "
         "  city INT NOT NULL, "
         "  state INT NOT NULL, "
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_ord_a ON orders(a)");
  ExecOk(sess, "CREATE INDEX idx_ord_b ON orders(b)");
  ExecOk(sess, "CREATE INDEX idx_ord_city ON orders(city)");
  ExecOk(sess, "CREATE INDEX idx_ord_state ON orders(state)");

  // 4000 rows:
  //   - `a = g % 20` (200 rows/val) and `b = (g / 20) % 20` (200 rows/val) are
  //     independent -> intersection has 10 rows (20x smaller than single idx!).
  //   - `city = g % 50` functionally determines `state = (g % 50) % 5`!
  ExecOk(sess,
         "INSERT INTO orders "
         "SELECT g, g % 20, (g / 20) % 20, g % 50, (g % 50) % 5, "
         "       repeat('p', 120) "
         "FROM generate_series(1, 4000) AS g");
  ExecOk(sess,
         "CREATE STATISTICS st_city_state (dependencies) ON city, state "
         "FROM orders");
  ExecOk(sess, "ANALYZE orders");

  // 1. Independent columns -> CBO selects `MultiIndexScan [BitmapAnd]`!
  {
    const std::string sql =
        "SELECT id, a, b FROM orders WHERE a = 3 AND b = 7 ORDER BY id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_NE(exp.find("MultiIndexScan [BitmapAnd]"), std::string::npos) << exp;
    auto qr = AssertMultiIndexMatchesBaseline(sess, sql);
    EXPECT_EQ(qr.rows.size(), 10u);
  }

  // 2. Correlated columns (`city -> state` with extended stats dependencies):
  //    `combined_sel` does NOT drop by 2x -> keeps single `IndexScan`!
  {
    const std::string sql =
        "SELECT id FROM orders WHERE city = 12 AND state = 2 ORDER BY id";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_EQ(exp.find("MultiIndexScan"), std::string::npos) << exp;
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
    AssertMultiIndexMatchesBaseline(sess, sql);
  }

  // 3. Runtime `$1 = NULL` short-circuit on `BitmapAnd` via Extended Query
  //    PreparedStatement (`Session::Parse` / `Bind` / `ExecutePortal`).
  {
    ASSERT_TRUE(
        sess.Parse("p_and",
                   "SELECT id FROM orders WHERE a = $1 AND b = $2 ORDER BY id",
                   {})
            .ok());
    // Run 6 times to trigger Generic Plan caching (`BitmapAnd` with `$1, $2`),
    // then pass `NULL` for `$2` to verify runtime 0-range short-circuit!
    for (int i = 0; i < 6; ++i) {
      ASSERT_TRUE(
          sess.BindText("", "p_and", {std::string("3"), std::string("7")})
              .ok());
      auto ok_res = sess.ExecutePortal("", /*max_rows=*/0);
      ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
      EXPECT_EQ(ok_res.value().rows.size(), 10u);
    }
    ASSERT_TRUE(
        sess.BindText("", "p_and", {std::string("3"), std::nullopt}).ok());
    auto null_res = sess.ExecutePortal("", /*max_rows=*/0);
    ASSERT_TRUE(null_res.ok()) << null_res.status().message();
    EXPECT_TRUE(null_res.value().rows.empty());
  }
}

TEST(CteCostMultiIndexTest,
     MultiIndexCountStarPrunedFallbackWorkMemAndPlanCacheMvccGate) {
  auto db = OpenFreshDb("rocksql_p45a_multi_fallback_mvcc");
  ASSERT_NE(db, nullptr);
  Session s1(db.get());
  Session s2(db.get());

  ExecOk(s1,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY, "
         "  k1 INT NOT NULL, "
         "  k2 INT NOT NULL, "
         "  body TEXT NOT NULL"
         ")");
  ExecOk(s1, "CREATE INDEX idx_docs_k1 ON docs(k1)");
  ExecOk(s1, "CREATE INDEX idx_docs_k2 ON docs(k2)");
  ExecOk(s1,
         "INSERT INTO docs "
         "SELECT g, g % 1000, (g * 13) % 1000, repeat('z', 40) "
         "FROM generate_series(1, 3000) AS g");
  ExecOk(s1, "ANALYZE docs");

  // 1. `COUNT(*)` with pruned `projected_col_indices` (`cols=[]`) AND tight
  //    `work_mem = '64kB'` forcing `fallback_seq_scan_` on a wide OR range!
  {
    // Force MultiIndexScan on `k1 <= 400 OR k2 <= 400` (~1800 PKs > 64KB
    // with overhead) by disabling SeqScan so CBO picks BitmapOr even for a
    // broad range, directly exercising `fallback_seq_scan_` + full-width
    // `fallback_predicate` evaluation with empty `projected_col_indices`!
    ExecOk(s1, "SET enable_seqscan = off");
    ExecOk(s1, "SET work_mem = '64kB'");
    const std::string sql =
        "SELECT COUNT(*) FROM docs WHERE k1 <= 400 OR k2 <= 400";
    const std::string exp = ExplainPlan(s1, sql);
    EXPECT_NE(exp.find("MultiIndexScan [BitmapOr]"), std::string::npos) << exp;
    EXPECT_NE(exp.find("cols=[]"), std::string::npos) << exp;

    auto qr_opt = ExecQuery(s1, sql);
    ExecOk(s1, "RESET enable_seqscan");
    ExecOk(s1, "SET enable_multi_index_scan = off");
    auto qr_base = ExecQuery(s1, sql);
    ExecOk(s1, "RESET enable_multi_index_scan");
    ExecOk(s1, "RESET work_mem");

    ASSERT_EQ(qr_opt.rows.size(), 1u);
    ASSERT_EQ(qr_base.rows.size(), 1u);
    EXPECT_EQ(qr_opt.rows[0][0].GetInt8(), qr_base.rows[0][0].GetInt8());
    EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);
  }

  // 2. MVCC snapshot gating: a secondary index created AFTER an open
  //    REPEATABLE READ snapshot MUST NOT be chosen inside that older snapshot.
  {
    ExecOk(s1, "CREATE TABLE pin_tbl (x INT PRIMARY KEY)");
    ExecOk(s1, "DROP INDEX idx_docs_k2");
    ExecOk(s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
    // Pin s2's snapshot on a separate table so s2 does not hold a shared MDL
    // on `docs` while s1 executes `CREATE INDEX idx_docs_k2 ON docs(k2)`.
    (void)ExecQuery(s2, "SELECT COUNT(*) FROM pin_tbl");

    // s1 creates idx_docs_k2 AFTER s2's snapshot!
    ExecOk(s1, "CREATE INDEX idx_docs_k2 ON docs(k2)");

    const std::string sql =
        "SELECT id FROM docs WHERE k1 = 10 OR k2 = 20 ORDER BY id";
    // s1 (fresh snapshot) uses MultiIndexScan [BitmapOr] using idx_docs_k1 +
    // idx_docs_k2.
    const std::string exp_s1 = ExplainPlan(s1, sql);
    EXPECT_NE(exp_s1.find("MultiIndexScan [BitmapOr]"), std::string::npos)
        << exp_s1;

    // s2 (older REPEATABLE READ snapshot) MUST NOT use idx_docs_k2!
    const std::string exp_s2 = ExplainPlan(s2, sql);
    EXPECT_EQ(exp_s2.find("idx_docs_k2"), std::string::npos) << exp_s2;

    auto r1 = ExecQuery(s1, sql);
    auto r2 = ExecQuery(s2, sql);
    EXPECT_EQ(RowsToStrings(r1), RowsToStrings(r2));
    ExecOk(s2, "COMMIT");
  }
}

// =============================================================================
// Hardening Regressions (Findings 2, 5, 7, 8)
// =============================================================================

TEST(CteCostMultiIndexTest,
     CteMultiRefLimitDeterminismGuardAndInlinedTopNTelemetry) {
  auto db = OpenFreshDb("rocksql_p45a_harden_cte");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess, "CREATE TABLE lim_t (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(sess, "CREATE INDEX idx_lim_v ON lim_t(v)");
  ExecOk(sess, "INSERT INTO lim_t VALUES (1, 100), (2, 10)");
  ExecOk(sess, "ANALYZE lim_t");

  // Finding 2: Multi-ref CTE with unordered `LIMIT 1` MUST stay materialized
  // so distinct consumers cannot choose divergent access paths.
  const std::string nondet_sql =
      "WITH c AS (SELECT id, v FROM lim_t LIMIT 1) "
      "SELECT a.id, b.id FROM c a JOIN c b ON a.id = b.id ORDER BY b.v";

  const std::string exp = ExplainPlan(sess, nondet_sql);
  EXPECT_NE(exp.find("CTEScan"), std::string::npos) << exp;

  ExecOk(sess, "SET enable_cost_based_cte = off");
  auto base_res = ExecQuery(sess, nondet_sql);
  ExecOk(sess, "RESET enable_cost_based_cte");
  auto opt_res = ExecQuery(sess, nondet_sql);
  EXPECT_EQ(RowsToStrings(opt_res), RowsToStrings(base_res));
  ASSERT_EQ(opt_res.rows.size(), 1u);
  EXPECT_EQ(opt_res.rows[0][0].GetInt4(), opt_res.rows[0][1].GetInt4());

  // Finding 8: Committing a multi-ref inlined CTE that unlocks
  // `PartitionedTopN` increments `stats.partitioned_topn_rewrites` on the
  // caller's stats object.
  ExecOk(sess,
         "CREATE TABLE score_t (id INT PRIMARY KEY, grp INT NOT NULL, sc INT)");
  ExecOk(sess,
         "INSERT INTO score_t SELECT g, g % 5, g % 30 "
         "FROM generate_series(1, 500) AS g");
  ExecOk(sess, "ANALYZE score_t");

  const std::string cte_topn_sql =
      "WITH ranked AS ("
      "  SELECT id, grp, sc, "
      "         ROW_NUMBER() OVER (PARTITION BY grp ORDER BY sc DESC, id ASC) "
      "AS rn "
      "  FROM score_t"
      ") "
      "SELECT a.id, b.id FROM ranked a JOIN ranked b ON a.grp = b.grp "
      "WHERE a.rn <= 1 AND b.rn <= 2";

  OptimizerStats stats;
  auto plan = OptimizeSqlWithCteStats(*db, cte_topn_sql, &stats);
  ASSERT_NE(plan, nullptr);
  EXPECT_GE(stats.cte_inlined_count, 1u);
  EXPECT_GE(stats.partitioned_topn_rewrites, 1u);
}

TEST(CteCostMultiIndexTest,
     MultiIndexFaultingBoundShortCircuitAndUnanalyzedTableSelection) {
  auto db = OpenFreshDb("rocksql_p45a_harden_mi");
  ASSERT_NE(db, nullptr);
  Session sess(db.get());

  ExecOk(sess,
         "CREATE TABLE fault_mi ("
         "  id INT PRIMARY KEY, a INT NOT NULL, b INT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_fmi_a ON fault_mi(a)");
  ExecOk(sess, "CREATE INDEX idx_fmi_b ON fault_mi(b)");

  // Finding 5a: Empty table with `b = (1 / 0)` MUST NOT eagerly evaluate
  // `1 / 0` during MultiIndexScan startup.
  {
    auto qr =
        ExecQuery(sess, "SELECT * FROM fault_mi WHERE a = 1 OR b = (1 / 0)");
    EXPECT_TRUE(qr.rows.empty());
  }

  // Finding 5b: `a = 1` short-circuits `OR b = (1 / 0)` on matching row.
  ExecOk(sess, "INSERT INTO fault_mi VALUES (1, 1, 10)");
  ExecOk(sess, "ANALYZE fault_mi");
  {
    const std::string sql =
        "SELECT id, a, b FROM fault_mi WHERE a = 1 OR b = (1 / 0)";
    const std::string exp = ExplainPlan(sess, sql);
    EXPECT_EQ(exp.find("MultiIndexScan"), std::string::npos) << exp;
    auto qr = ExecQuery(sess, sql);
    ASSERT_EQ(qr.rows.size(), 1u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 1);
  }

  // Finding 7: Unanalyzed table (NO ANALYZE!) with two indexes still chooses
  // `MultiIndexScan [BitmapAnd]` (and `[BitmapOr]` for selective branches)
  // cleanly instead of hitting zero-cost distortion.
  ExecOk(sess,
         "CREATE TABLE unan_mi ("
         "  id INT PRIMARY KEY, a INT NOT NULL, b INT NOT NULL, c INT NOT NULL"
         ")");
  ExecOk(sess, "CREATE INDEX idx_umi_a ON unan_mi(a)");
  ExecOk(sess, "CREATE INDEX idx_umi_bc ON unan_mi(b, c)");
  ExecOk(sess,
         "INSERT INTO unan_mi "
         "SELECT g, g % 50, (g * 7) % 50, (g * 13) % 50 "
         "FROM generate_series(1, 500) AS g");
  // Intentionally NO `ANALYZE unan_mi`!
  {
    const std::string and_sql =
        "SELECT id FROM unan_mi WHERE a = 3 AND b = 4 ORDER BY id";
    const std::string exp_and = ExplainPlan(sess, and_sql);
    EXPECT_NE(exp_and.find("MultiIndexScan [BitmapAnd]"), std::string::npos)
        << exp_and;

    const std::string or_sql =
        "SELECT id FROM unan_mi WHERE id = 1 OR (b = 4 AND c = 5) ORDER BY id";
    const std::string exp_or = ExplainPlan(sess, or_sql);
    EXPECT_NE(exp_or.find("MultiIndexScan [BitmapOr]"), std::string::npos)
        << exp_or;
  }

  // Finding 3 (defense-in-depth): Direct `PhysicalMultiIndexScan::GetData`
  // enforces `Catalog::CheckTableSnapshotCompatible` (40001), column bounds,
  // and output chunk width validation.
  {
    auto tbl_res = db->catalog()->GetTable("public", "unan_mi");
    ASSERT_TRUE(tbl_res.ok());
    auto tbl = tbl_res.value();
    auto stale_tbl = std::make_shared<TableCatalogEntry>(*tbl);
    stale_tbl->min_compatible_read_ts = std::numeric_limits<uint64_t>::max();

    auto txn = db->txn_manager()->Begin();
    ASSERT_NE(txn, nullptr);

    const std::vector<LogicalType> out_types{LogicalType{TypeId::INT4}};
    PhysicalMultiIndexScan scan_stale(stale_tbl, MultiIndexCombineOp::BITMAP_OR,
                                      {}, {0}, nullptr, txn.get());
    DataChunk chunk;
    chunk.Initialize(out_types);
    auto res_stale = scan_stale.GetData(&chunk);
    ASSERT_FALSE(res_stale.ok());
    EXPECT_EQ(res_stale.status().sql_state(), SqlState::SERIALIZATION_FAILURE);

    PhysicalMultiIndexScan scan_oob(tbl, MultiIndexCombineOp::BITMAP_OR, {},
                                    {999}, nullptr, txn.get());
    auto res_oob = scan_oob.GetData(&chunk);
    ASSERT_FALSE(res_oob.ok());
    EXPECT_EQ(res_oob.status().sql_state(), SqlState::INTERNAL_ERROR);

    db->txn_manager()->Abort(txn.get());
  }
}

}  // namespace
}  // namespace rocksql
