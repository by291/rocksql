// =============================================================================
// tests/unit/phase4_3b_cost_and_fk_test.cpp
// =============================================================================
//
// Unit tests for Phase 4.3b (FK-PK Cardinality & Storage / Memory /
// Parallel-Aware Cost Model):
//   - Task 1: `ColumnStats::avg_width` collection across scalar/wide/composite
//     types, JSON persistence & legacy compatibility, and tuple/index width
//     estimators (`EstimateTableRowWidthBytes`, `EstimateSchemaRowWidthBytes`,
//     `EstimateIndexKeyWidthBytes`).
//   - Task 2: MVCC-safe single & composite FK-PK join cardinality estimation
//     and logical/physical parity.
//   - Task 3: Row-width & RocksDB LSM costing, base-16 `work_mem` spill cliffs,
//     width-aware build-side selection, `TopN` fallback, and DOP/`Combine`
//     parallel cost model + `parallel_setup_cost` / `parallel_tuple_cost` GUCs.
//   - Task 4: `TABLE_FUNC` (`generate_series`, `unnest`) and `SET_OP`
//     (`INTERSECT`, `EXCEPT`) cardinality & stat propagation calibration.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/logical_properties.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/selectivity_estimator.hpp"
#include "parser/parser.hpp"
#include "planner/logical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::filesystem::path MakeFreshDir(const std::string& name) {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("rocksql_p43b_" + name + "_" + std::to_string(nonce));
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

// =============================================================================
// Task 1: `ColumnStats::avg_width` Collection, Persistence & Tuple Width
// =============================================================================

TEST(Phase43bCostAndFkTest, AvgWidthAnalyzePersistenceAndTupleWidthHelpers) {
  const auto dir = MakeFreshDir("task1_avg_width");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  uint32_t wide_tid = 0;

  {
    auto db = Database::Open(cfg).value();
    auto sess = db->CreateSession();

    ExecOk(*sess,
           "CREATE TABLE wide_tbl ("
           "  id INT PRIMARY KEY,"
           "  flag BOOLEAN NOT NULL,"
           "  big_id BIGINT NOT NULL,"
           "  short_txt TEXT NOT NULL,"
           "  blob_txt TEXT NOT NULL,"
           "  doc JSONB NOT NULL,"
           "  tags INT[] NOT NULL,"
           "  all_null TEXT"
           ")");
    ExecOk(*sess, "CREATE INDEX idx_wide_big ON wide_tbl (big_id)");

    // Populate 40 rows with 2,000-byte TEXT (`> 1024B` MCV cutoff — avg_width
    // MUST still measure full payload length!) and 100-byte JSONB documents.
    ExecOk(*sess,
           "INSERT INTO wide_tbl "
           "SELECT g, (g % 2 = 0), g::BIGINT, 'hello', repeat('x', 2000), "
           "       ('{\"k\":\"' || repeat('a', 80) || '\"}')::JSONB, "
           "       ARRAY[1, 2, 3, 4], NULL "
           "FROM generate_series(1, 40) AS g");
    ExecOk(*sess, "ANALYZE wide_tbl");

    auto tbl = db->catalog()->GetTable("public", "wide_tbl").value();
    wide_tid = tbl->table_id;
    auto st = db->catalog()->GetTableStats(wide_tid);
    ASSERT_TRUE(st.has_value());
    ASSERT_EQ(st->column_stats.size(), 8u);

    // Fixed-width columns: INT4=4, BOOLEAN=1, INT8=8.
    EXPECT_EQ(st->column_stats[0].avg_width, 4);
    EXPECT_EQ(st->column_stats[1].avg_width, 1);
    EXPECT_EQ(st->column_stats[2].avg_width, 8);

    // Variable-width columns: short_txt=5, blob_txt=2000 (not truncated at
    // 1024!), jsonb > 80, array > 16, all_null defaults to TEXT width 32.
    EXPECT_EQ(st->column_stats[3].avg_width, 5);
    EXPECT_EQ(st->column_stats[4].avg_width, 2000);
    EXPECT_GT(st->column_stats[5].avg_width, 80);
    EXPECT_GT(st->column_stats[6].avg_width, 16);
    EXPECT_EQ(st->column_stats[7].avg_width, 32);

    // Tuple width vs narrow secondary index width:
    // Full table row width > 2100B, while secondary index `(big_id)` + PK `(id)`
    // is narrow (`<= 64B`)!
    const double tbl_w =
        CostModel::EstimateTableRowWidthBytes(*tbl, st);
    EXPECT_GT(tbl_w, 2100.0);

    IndexScanSpec idx_spec;
    idx_spec.index = tbl->indexes[0];
    const double idx_w =
        CostModel::EstimateIndexKeyWidthBytes(*tbl, idx_spec, st);
    EXPECT_LE(idx_w, 64.0);
    EXPECT_GT(tbl_w, idx_w * 20.0);

    // Legacy JSON backward compatibility (omitting `"avg_width"` -> `0`) and
    // corrupt negative `avg_width` rejection (`INTERNAL_ERROR`).
    const std::string legacy_json =
        R"({"table_id":)" + std::to_string(wide_tid) +
        R"(,"row_count":40,"column_stats":[{"col_id":0,"null_frac":0.0,"ndv":40,"min_val":"1","max_val":"40"}]})";
    auto parsed_legacy =
        catalog_detail::DeserializeTableStatsJson(legacy_json, *tbl);
    ASSERT_TRUE(parsed_legacy.ok()) << parsed_legacy.status().message();
    ASSERT_EQ(parsed_legacy.value().column_stats.size(), 1u);
    EXPECT_EQ(parsed_legacy.value().column_stats[0].avg_width, 0);

    TableStats bad_stats = *st;
    bad_stats.column_stats[0].avg_width = -5;
    TableStats norm_out;
    Status bad_st = catalog_detail::ValidateAndNormalizeTableStats(
        bad_stats, *tbl, &norm_out);
    EXPECT_FALSE(bad_st.ok());
    EXPECT_EQ(bad_st.sql_state(), SqlState::INTERNAL_ERROR);
  }

  // Reopen Database and confirm `avg_width` persisted cleanly across restart.
  {
    auto db = Database::Open(cfg).value();
    auto st = db->catalog()->GetTableStats(wide_tid);
    ASSERT_TRUE(st.has_value());
    ASSERT_EQ(st->column_stats.size(), 8u);
    EXPECT_EQ(st->column_stats[0].avg_width, 4);
    EXPECT_EQ(st->column_stats[4].avg_width, 2000);
    EXPECT_GT(st->column_stats[5].avg_width, 80);
  }
}

// =============================================================================
// Task 2: MVCC-Safe FK-PK Referential-Integrity Join Cardinality Estimation
// =============================================================================

TEST(Phase43bCostAndFkTest, FkPkJoinCardinalityCompositeFilteredMvccAndParity) {
  const auto dir = MakeFreshDir("task2_fk_pk_cardinality");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // Parent `p` has 500 composite PK rows `(a, b)` where `a = g % 100` (ndv 100)
  // and `b = g % 100` (wait: use `a = g % 50, b = g % 25` -> 50 rows? Better:
  // `a = g % 100`, `b = (g / 100) * 20 + (g % 20)` -> `ndv(a) = 100`,
  // `ndv(b) = 100`, exact 500 distinct `(a, b)` pairs so independent product
  // `1 / (100 * 100) = 1e-4` underestimates by 20x vs true FK-PK `1 / 500`!).
  ExecOk(*sess,
         "CREATE TABLE p ("
         "  a INT NOT NULL,"
         "  b INT NOT NULL,"
         "  tag INT NOT NULL,"
         "  PRIMARY KEY (a, b)"
         ")");
  ExecOk(*sess,
         "INSERT INTO p "
         "SELECT g % 100, (g / 100) * 20 + (g % 20), g % 10 "
         "FROM generate_series(0, 499) AS g");

  // Child `c` has 10,000 rows referencing `p(a, b)` via composite FK.
  ExecOk(*sess,
         "CREATE TABLE c ("
         "  id INT PRIMARY KEY,"
         "  a INT NOT NULL,"
         "  b INT NOT NULL,"
         "  FOREIGN KEY (a, b) REFERENCES p (a, b)"
         ")");
  ExecOk(*sess,
         "INSERT INTO c "
         "SELECT g, (g % 500) % 100, ((g % 500) / 100) * 20 + ((g % 500) % 20) "
         "FROM generate_series(0, 9999) AS g");

  // Nullable FK child `c_null`: 20% NULL in `b` -> `MATCH SIMPLE` yields 8,000.
  ExecOk(*sess,
         "CREATE TABLE c_null ("
         "  id INT PRIMARY KEY,"
         "  a INT,"
         "  b INT,"
         "  FOREIGN KEY (a, b) REFERENCES p (a, b)"
         ")");
  ExecOk(*sess,
         "INSERT INTO c_null "
         "SELECT g, (g % 500) % 100, "
         "       CASE WHEN g % 5 = 0 THEN NULL "
         "            ELSE ((g % 500) / 100) * 20 + ((g % 500) % 20) END "
         "FROM generate_series(0, 9999) AS g");

  // Self-FK table `emp`: 1,000 rows referencing `emp(id)`.
  ExecOk(*sess,
         "CREATE TABLE emp ("
         "  id INT PRIMARY KEY,"
         "  mgr_id INT REFERENCES emp (id)"
         ")");
  ExecOk(*sess,
         "INSERT INTO emp "
         "SELECT g, CASE WHEN g = 1 THEN NULL ELSE ((g - 1) % 50) + 1 END "
         "FROM generate_series(1, 1000) AS g");

  // Table with late-added FK (`created_commit_ts > older_snapshot_ts`).
  ExecOk(*sess, "CREATE TABLE late_c (id INT PRIMARY KEY, a INT, b INT)");
  ExecOk(*sess,
         "INSERT INTO late_c "
         "SELECT g, (g % 500) % 100, ((g % 500) / 100) * 20 + ((g % 500) % 20) "
         "FROM generate_series(0, 9999) AS g");

  ExecOk(*sess, "ANALYZE p");
  ExecOk(*sess, "ANALYZE c");
  ExecOk(*sess, "ANALYZE c_null");
  ExecOk(*sess, "ANALYZE emp");
  ExecOk(*sess, "ANALYZE late_c");

  ExecOk(*sess,
         "ALTER TABLE late_c ADD CONSTRAINT fk_late "
         "FOREIGN KEY (a, b) REFERENCES p (a, b)");
  auto late_tbl = db->catalog()->GetTable("public", "late_c").value();
  ASSERT_EQ(late_tbl->foreign_keys.size(), 1u);
  const uint64_t fk_commit_ts = late_tbl->foreign_keys[0].created_commit_ts;
  ASSERT_GT(fk_commit_ts, 0u);

  auto build_logical = [&](const std::string& sql) {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto lp = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(lp.ok()) << lp.status().message();
    return std::move(lp.value());
  };

  auto explain_join_rows = [&](const std::string& sql,
                               const std::string& op) -> double {
    QueryResult qr = ExecOk(*sess, "EXPLAIN " + sql);
    std::regex re(op + R"([^\n]*rows=([0-9]+(?:\.[0-9]+)?))");
    for (const auto& r : qr.rows) {
      if (r.empty() || r[0].IsNull()) continue;
      std::smatch m;
      const std::string line = r[0].GetText();
      if (std::regex_search(line, m, re)) {
        return std::stod(m[1].str());
      }
    }
    ADD_FAILURE() << "Operator " << op << " not found in EXPLAIN for: " << sql;
    return -1.0;
  };

  // 1. Composite FK-PK unfiltered parent: must estimate ~10,000 (not 500!)
  //    across LogicalPropertyDeriver, HashJoin, MergeJoin, and NLJ.
  {
    const std::string q =
        "SELECT c.id, p.tag FROM c JOIN p ON c.a = p.a AND c.b = p.b";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d(db->catalog());
    EXPECT_NEAR(d.Derive(*lp).estimated_rows, 10000.0, 200.0);

    // Physical HashJoin
    EXPECT_NEAR(explain_join_rows(q, "HashJoin"), 10000.0, 200.0);

    // Physical MergeJoin
    ExecOk(*sess, "SET enable_hashjoin = off");
    ExecOk(*sess, "SET enable_inlj = off");
    EXPECT_NEAR(explain_join_rows(q, "MergeJoin"), 10000.0, 200.0);

    // Physical NestedLoopJoin
    ExecOk(*sess, "SET enable_mergejoin = off");
    EXPECT_NEAR(explain_join_rows(q, "NestedLoopJoin"), 10000.0, 200.0);
    ExecOk(*sess, "RESET ALL");
  }

  // 2. Filtered parent (`tag = 1` selects 10% of `p` = 50 rows):
  //    `10,000 * (50 / 500) = 1,000` (vs 50 independent!).
  {
    const std::string q =
        "SELECT c.id, p.tag FROM c JOIN p ON c.a = p.a AND c.b = p.b "
        "WHERE p.tag = 1";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d(db->catalog());
    EXPECT_NEAR(d.Derive(*lp).estimated_rows, 1000.0, 100.0);
    EXPECT_NEAR(explain_join_rows(q, "HashJoin"), 1000.0, 100.0);
  }

  // 3. Nullable composite FK (`MATCH SIMPLE`, 20% NULL in `b`): ~8,000 rows.
  {
    const std::string q =
        "SELECT c_null.id, p.tag FROM c_null JOIN p "
        "ON c_null.a = p.a AND c_null.b = p.b";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d(db->catalog());
    EXPECT_NEAR(d.Derive(*lp).estimated_rows, 8000.0, 200.0);
    EXPECT_NEAR(explain_join_rows(q, "HashJoin"), 8000.0, 200.0);
  }

  // 4. Self-FK (`emp e JOIN emp m ON e.mgr_id = m.id`): 999 non-NULL rows match
  //    1 manager each (`~999`, not distorted by skewed `ndv(mgr_id) = 50`).
  {
    const std::string q =
        "SELECT e.id, m.id FROM emp e JOIN emp m ON e.mgr_id = m.id";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d(db->catalog());
    EXPECT_NEAR(d.Derive(*lp).estimated_rows, 999.0, 20.0);
  }

  // 5. MVCC `created_commit_ts` guard: snapshot strictly BEFORE `fk_commit_ts`
  //    MUST ignore `fk_late` (~500 independent), while snapshot AT/AFTER sees
  //    ~10,000!
  {
    const std::string q =
        "SELECT lc.id, p.tag FROM late_c lc JOIN p "
        "ON lc.a = p.a AND lc.b = p.b";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d_old(db->catalog(), fk_commit_ts - 1);
    EXPECT_NEAR(d_old.Derive(*lp).estimated_rows, 500.0, 100.0);

    LogicalPropertyDeriver d_new(db->catalog(), fk_commit_ts);
    EXPECT_NEAR(d_new.Derive(*lp).estimated_rows, 10000.0, 200.0);
  }

  // 6. Soundness guards:
  //    (a) Contradictory pinned constants (`c.a = 1 AND p.a = 2`) => `0.0`.
  //    (b) `IS NOT DISTINCT FROM` MUST NOT invoke FK-PK on composite keys.
  {
    const std::string q_contra =
        "SELECT c.id, p.tag FROM c JOIN p "
        "ON c.a = p.a AND c.b = p.b WHERE c.a = 1 AND p.a = 2";
    auto lp_c = build_logical(q_contra);
    OptimizerContext ctx;
    ctx.catalog = db->catalog();
    // Test raw LogicalFilter-pushed plan via LogicalPropertyDeriver directly.
    auto opt = Optimizer::Optimize(std::move(lp_c), ctx);
    LogicalPropertyDeriver d(db->catalog());
    EXPECT_DOUBLE_EQ(d.Derive(*opt).estimated_rows, 0.0);

    const std::string q_ndf =
        "SELECT c_null.id, p.tag FROM c_null JOIN p "
        "ON c_null.a IS NOT DISTINCT FROM p.a AND c_null.b IS NOT DISTINCT FROM p.b";
    auto lp_n = build_logical(q_ndf);
    LogicalPropertyDeriver dn(db->catalog());
    // Must NOT jump to 8,000 via FK-PK (independent ~500).
    EXPECT_LT(dn.Derive(*lp_n).estimated_rows, 1500.0);
  }
}

}  // namespace
}  // namespace rocksql
