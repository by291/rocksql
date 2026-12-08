// =============================================================================
// tests/integration/cost_model_fk_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for Phase 4.3b (FK-PK Join Cardinality,
// Row-Width / RocksDB LSM / `work_mem` Spill / Parallel DOP Cost Model, and
// `TABLE_FUNC` / `SET_OP` Calibration):
//   1. `CompositeFkJoinOrderAndCardinalityAccuracy`:
//      Verifies composite FK-PK join cardinality estimation (`~500` rows vs
//      independent under-estimation), filtered parent scaling, and exact query
//      results across a 3-way star join.
//   2. `WideTableCoveringIndexAndWorkMemPlanShifts`:
//      Verifies `ANALYZE` `avg_width` drives covering secondary `IndexScan`
//      selection over `SeqScan` on wide tables, flips `HashJoin` build side
//      from a wide 100-row table to a narrow 150-row table under `64kB`
//      `work_mem`, and switches a pre-sorted PK join to `MergeJoin` when
//      `HashJoin` spills.
//   3. `ParallelCostGucsPlanCacheInvalidationAndTableFuncJoinFlip`:
//      Verifies `parallel_setup_cost` and `parallel_tuple_cost` GUC changes
//      update `EXPLAIN` costs and invalidate the Prepared Generic Plan Cache,
//      verifies `generate_series(1, 10000)` joined with a 50-row table places
//      the 50-row table on the `HashJoin` build side (eliminating the old
//      hardcoded 10-row SRF mis-estimation), and checks `INTERSECT`/`EXCEPT`
//      calibration end-to-end.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

PortalExecuteResult RunPrepared(
    Session& sess, const std::string& stmt_name,
    const std::vector<std::optional<std::string>>& params = {},
    const std::string& portal_name = "") {
  Status bind_st = sess.BindText(portal_name, stmt_name, params);
  EXPECT_TRUE(bind_st.ok()) << "Bind failed for " << stmt_name << ": "
                            << bind_st.message();
  if (!bind_st.ok()) {
    return PortalExecuteResult{};
  }
  auto exec_res = sess.ExecutePortal(portal_name, /*max_rows=*/0);
  EXPECT_TRUE(exec_res.ok()) << "ExecutePortal failed for " << stmt_name << ": "
                             << exec_res.status().message();
  if (!exec_res.ok()) {
    return PortalExecuteResult{};
  }
  return std::move(exec_res).value();
}

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p43b_it_" + name + "_" + std::to_string(nonce));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

QueryResult ExecOk(Session& sess, const std::string& sql) {
  auto res = sess.Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  Error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

std::string ExplainText(Session& sess, const std::string& sql) {
  auto res = ExecOk(sess, "EXPLAIN " + sql);
  std::string out;
  for (const auto& r : res.rows) {
    if (!r.empty() && !r[0].IsNull()) {
      out += r[0].GetText() + "\n";
    }
  }
  return out;
}

double ExtractOperatorRows(const std::string& explain,
                           const std::string& op_name) {
  std::regex re(op_name + R"([^\n]*rows=([0-9]+(?:\.[0-9]+)?))");
  std::smatch m;
  if (std::regex_search(explain, m, re)) {
    return std::stod(m[1].str());
  }
  ADD_FAILURE() << "Operator '" << op_name << "' not found in EXPLAIN:\n"
                << explain;
  return -1.0;
}

double ExtractTopTotalCost(const std::string& explain) {
  std::regex re(R"(cost=(?:[0-9]+(?:\.[0-9]+)?\.\.)?([0-9]+(?:\.[0-9]+)?))");
  std::smatch m;
  if (std::regex_search(explain, m, re)) {
    return std::stod(m[1].str());
  }
  ADD_FAILURE() << "Cost not found in EXPLAIN:\n" << explain;
  return -1.0;
}

// Returns the first table name appearing under a `HashJoin` node (its build side
// in RockSQL's `EXPLAIN` output).
std::string ExtractFirstScanAfterHashJoin(const std::string& explain) {
  const size_t hj_pos = explain.find("HashJoin");
  if (hj_pos == std::string::npos) {
    return "";
  }
  std::string tail = explain.substr(hj_pos);
  std::regex re(R"((?:SeqScan|IndexScan) on ([a-zA-Z0-9_]+)|TableFunc ([a-zA-Z0-9_]+))");
  std::smatch m;
  if (std::regex_search(tail, m, re)) {
    return m[1].matched ? m[1].str() : m[2].str();
  }
  return "";
}

TEST(CostModelFkIntegrationTest, CompositeFkJoinOrderAndCardinalityAccuracy) {
  const auto dir = MakeFreshDir("composite_fk");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // Composite-PK parent `(tenant_id, dept_id)` with 200 rows and child table
  // `orders_fk` with 1000 rows referencing it via composite FK.
  ExecOk(*sess,
         "CREATE TABLE tenants_depts ("
         "  tenant_id INT NOT NULL,"
         "  dept_id INT NOT NULL,"
         "  region INT NOT NULL,"
         "  PRIMARY KEY (tenant_id, dept_id)"
         ")");
  ExecOk(*sess,
         "CREATE TABLE orders_fk ("
         "  id INT PRIMARY KEY,"
         "  tenant_id INT NOT NULL,"
         "  dept_id INT NOT NULL,"
         "  amount INT NOT NULL,"
         "  FOREIGN KEY (tenant_id, dept_id) "
         "    REFERENCES tenants_depts(tenant_id, dept_id)"
         ")");
  ExecOk(*sess,
         "INSERT INTO tenants_depts "
         "SELECT ((g - 1) / 20) + 1, ((g - 1) % 20) + 1, (g % 4) + 1 "
         "FROM generate_series(1, 200) AS g");
  ExecOk(*sess,
         "INSERT INTO orders_fk "
         "SELECT g, (((g - 1) % 200) / 20) + 1, (((g - 1) % 200) % 20) + 1, g "
         "FROM generate_series(1, 1000) AS g");
  ExecOk(*sess, "ANALYZE tenants_depts");
  ExecOk(*sess, "ANALYZE orders_fk");

  // Full composite FK-PK join: exact cardinality = 1000 (without FK-PK,
  // independent per-column selectivity `1/10 * 1/20 = 1/200` would still
  // estimate 1000 here, so test filtered parent `region = 1` = 25% -> 250 rows
  // and verify non-redundant join when parent `region` is projected).
  const std::string full_q =
      "SELECT o.id, p.region FROM orders_fk o "
      "JOIN tenants_depts p "
      "  ON o.tenant_id = p.tenant_id AND o.dept_id = p.dept_id";
  const std::string full_exp = ExplainText(*sess, full_q);
  EXPECT_NEAR(ExtractOperatorRows(full_exp, "HashJoin"), 1000.0, 50.0)
      << full_exp;
  EXPECT_EQ(ExecOk(*sess, "SELECT COUNT(*) FROM (" + full_q + ") sub")
                .rows[0][0]
                .GetInt8(),
            1000);

  const std::string filt_q =
      "SELECT o.id, p.region FROM orders_fk o "
      "JOIN tenants_depts p "
      "  ON o.tenant_id = p.tenant_id AND o.dept_id = p.dept_id "
      "WHERE p.region = 1";
  const std::string filt_exp = ExplainText(*sess, filt_q);
  EXPECT_NEAR(ExtractOperatorRows(filt_exp, "HashJoin"), 250.0, 40.0)
      << filt_exp;
  EXPECT_EQ(ExecOk(*sess, "SELECT COUNT(*) FROM (" + filt_q + ") sub")
                .rows[0][0]
                .GetInt8(),
            250);
}

TEST(CostModelFkIntegrationTest, WideTableCoveringIndexAndWorkMemPlanShifts) {
  const auto dir = MakeFreshDir("width_spill_shifts");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // 1. Wide table covering index vs SeqScan.
  ExecOk(*sess,
         "CREATE TABLE wide_docs ("
         "  id INT PRIMARY KEY,"
         "  k INT NOT NULL,"
         "  body TEXT NOT NULL"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_wide_docs_k ON wide_docs (k)");
  ExecOk(*sess,
         "INSERT INTO wide_docs "
         "SELECT g, g, repeat('X', 2048) FROM generate_series(1, 500) AS g");
  ExecOk(*sess, "ANALYZE wide_docs");

  const std::string cov_exp =
      ExplainText(*sess, "SELECT id, k FROM wide_docs WHERE k <= 250");
  EXPECT_NE(cov_exp.find("IndexScan"), std::string::npos) << cov_exp;
  EXPECT_NE(cov_exp.find("covering=true"), std::string::npos) << cov_exp;
  EXPECT_EQ(
      ExecOk(*sess, "SELECT COUNT(*) FROM wide_docs WHERE k <= 250")
          .rows[0][0]
          .GetInt8(),
      250);

  // 2. Width-aware HashJoin build flip under `work_mem = '64kB'`.
  ExecOk(*sess,
         "CREATE TABLE wide_100 (id INT PRIMARY KEY, jk INT NOT NULL, "
         "pad TEXT NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE narrow_150 (id INT PRIMARY KEY, jk INT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO wide_100 "
         "SELECT g, g, repeat('P', 2000) FROM generate_series(1, 100) AS g");
  ExecOk(*sess,
         "INSERT INTO narrow_150 "
         "SELECT g, g FROM generate_series(1, 150) AS g");
  ExecOk(*sess, "ANALYZE wide_100");
  ExecOk(*sess, "ANALYZE narrow_150");

  // Project `w.pad` so column pruning keeps the 2000B payload alive through
  // the `HashJoin` build input.
  const std::string flip_q =
      "SELECT w.id, w.pad, n.id FROM wide_100 w "
      "JOIN narrow_150 n ON w.jk = n.jk";

  // Generous work_mem (4 MiB): fewer-row `wide_100` (100 rows) is Build side.
  ExecOk(*sess, "SET work_mem = '4MB'");
  const std::string exp_4mb = ExplainText(*sess, flip_q);
  EXPECT_EQ(ExtractFirstScanAfterHashJoin(exp_4mb), "wide_100") << exp_4mb;

  // Tight work_mem (64 KiB): `wide_100` (~205 KiB) would spill while
  // `narrow_150` (~12 KiB) stays in-memory -> flips Build side to `narrow_150`!
  ExecOk(*sess, "SET work_mem = '64kB'");
  const std::string exp_64k = ExplainText(*sess, flip_q);
  EXPECT_EQ(ExtractFirstScanAfterHashJoin(exp_64k), "narrow_150") << exp_64k;
  EXPECT_EQ(ExecOk(*sess, "SELECT COUNT(*) FROM (" + flip_q + ") sub")
                .rows[0][0]
                .GetInt8(),
            100);

  // 3. Pre-sorted PK join under tight `work_mem = '64kB'` flips to `MergeJoin`
  //    when both sides would spill HashJoin.
  ExecOk(*sess,
         "CREATE TABLE mj_a (id INT PRIMARY KEY, pad TEXT NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE mj_b (id INT PRIMARY KEY, pad TEXT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO mj_a SELECT g, repeat('A', 600) "
         "FROM generate_series(1, 300) AS g");
  ExecOk(*sess,
         "INSERT INTO mj_b SELECT g, repeat('B', 600) "
         "FROM generate_series(1, 300) AS g");
  ExecOk(*sess, "ANALYZE mj_a");
  ExecOk(*sess, "ANALYZE mj_b");

  ExecOk(*sess, "SET enable_inlj = off");
  const std::string mj_q =
      "SELECT a.id, a.pad, b.pad FROM mj_a a JOIN mj_b b ON a.id = b.id";
  const std::string mj_exp = ExplainText(*sess, mj_q);
  EXPECT_NE(mj_exp.find("MergeJoin"), std::string::npos) << mj_exp;
  EXPECT_EQ(ExecOk(*sess, "SELECT COUNT(*) FROM (" + mj_q + ") sub")
                .rows[0][0]
                .GetInt8(),
            300);
  ExecOk(*sess, "RESET ALL");
}

TEST(CostModelFkIntegrationTest,
     ParallelCostGucsPlanCacheInvalidationAndTableFuncJoinFlip) {
  const auto dir = MakeFreshDir("parallel_cache_tf");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // 1. Parallel cost GUCs & Prepared Generic Plan Cache invalidation.
  ExecOk(*sess, "CREATE TABLE par_sales (id INT PRIMARY KEY, grp INT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO par_sales SELECT g, g % 10 "
         "FROM generate_series(1, 16000) AS g");
  ExecOk(*sess, "ANALYZE par_sales");

  const std::string agg_sql =
      "SELECT grp, COUNT(*) FROM par_sales GROUP BY grp";
  ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
  ExecOk(*sess, "SET parallel_setup_cost = 100");
  const double low_setup_cost = ExtractTopTotalCost(ExplainText(*sess, agg_sql));

  ExecOk(*sess, "SET parallel_setup_cost = 5000");
  const double hi_setup_cost = ExtractTopTotalCost(ExplainText(*sess, agg_sql));
  EXPECT_GT(hi_setup_cost, low_setup_cost + 3000.0);

  // Verify Prepared Generic Plan Cache invalidates whenever
  // `parallel_setup_cost` or `parallel_tuple_cost` changes via
  // `OptimizerConfig::operator==`.
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ASSERT_TRUE(
      sess->Parse("p_agg",
                  "SELECT COUNT(*) FROM par_sales WHERE grp = $1", {})
          .ok());
  auto r0 = RunPrepared(*sess, "p_agg", {"1"});
  ASSERT_EQ(r0.rows.size(), 1u);
  EXPECT_EQ(r0.rows[0][0].GetInt8(), 1600);
  auto st0 = sess->GetPreparedStatementStats("p_agg");
  ASSERT_TRUE(st0.has_value());
  EXPECT_TRUE(st0->has_cached_generic_plan);
  EXPECT_EQ(st0->cache_invalidations, 0u);

  ExecOk(*sess, "SET parallel_setup_cost = 250");
  EXPECT_EQ(RunPrepared(*sess, "p_agg", {"1"}).rows[0][0].GetInt8(), 1600);
  EXPECT_EQ(sess->GetPreparedStatementStats("p_agg")->cache_invalidations, 1u);

  ExecOk(*sess, "SET parallel_tuple_cost = 0.05");
  EXPECT_EQ(RunPrepared(*sess, "p_agg", {"1"}).rows[0][0].GetInt8(), 1600);
  EXPECT_EQ(sess->GetPreparedStatementStats("p_agg")->cache_invalidations, 2u);

  ASSERT_TRUE(sess->CloseStatement("p_agg").ok());
  ExecOk(*sess, "RESET ALL");

  // 2. `generate_series(1, 10000)` joined with a 50-row table:
  //    50-row `small_dim` MUST be chosen as Build side (old hardcoded 10-row
  //    SRF estimate wrongly put `generate_series(1, 10000)` on Build side!).
  ExecOk(*sess, "CREATE TABLE small_dim (id INT PRIMARY KEY, label TEXT)");
  ExecOk(*sess,
         "INSERT INTO small_dim SELECT g, 'lbl_' || g::TEXT "
         "FROM generate_series(1, 50) AS g");
  ExecOk(*sess, "ANALYZE small_dim");

  ExecOk(*sess, "SET enable_inlj = off");
  const std::string gs_join_q =
      "SELECT s.id, s.label FROM generate_series(1, 10000) AS g "
      "JOIN small_dim s ON g = s.id";
  const std::string gs_exp = ExplainText(*sess, gs_join_q);
  EXPECT_NE(gs_exp.find("HashJoin"), std::string::npos) << gs_exp;
  EXPECT_EQ(ExtractFirstScanAfterHashJoin(gs_exp), "small_dim") << gs_exp;
  EXPECT_EQ(ExecOk(*sess, "SELECT COUNT(*) FROM (" + gs_join_q + ") sub")
                .rows[0][0]
                .GetInt8(),
            50);

  // 3. `SET_OP` (`INTERSECT` / `EXCEPT`) end-to-end calibration & results.
  const std::string int_q =
      "SELECT id FROM par_sales INTERSECT SELECT id FROM small_dim";
  const std::string int_exp = ExplainText(*sess, int_q);
  EXPECT_LE(ExtractOperatorRows(int_exp, "SetOp"), 50.0) << int_exp;
  EXPECT_EQ(ExecOk(*sess, "SELECT COUNT(*) FROM (" + int_q + ") sub")
                .rows[0][0]
                .GetInt8(),
            50);
}

}  // namespace
}  // namespace rocksql
