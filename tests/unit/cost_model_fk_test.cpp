// =============================================================================
// tests/unit/cost_model_fk_test.cpp
// =============================================================================
//
// Unit tests for FK-PK Cardinality & Storage / Memory /
// Parallel-Aware Cost Model:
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
#include "common/base/status.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/logical_plan.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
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

TEST(CostModelFkTest, AvgWidthAnalyzePersistenceAndTupleWidthHelpers) {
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
    ASSERT_NE(st, nullptr);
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
    const double tbl_w = CostModel::EstimateTableRowWidthBytes(*tbl, st);
    EXPECT_GT(tbl_w, 2100.0);

    IndexScanSpec idx_spec;
    idx_spec.index = tbl->indexes[0];
    const double idx_w =
        CostModel::EstimateIndexKeyWidthBytes(*tbl, idx_spec, st);
    EXPECT_LE(idx_w, 64.0);
    EXPECT_GT(tbl_w, idx_w * 20.0);

    // Protobuf round-trip with `avg_width == 0` default and strict rejection
    // of corrupt negative `avg_width` (`INTERNAL_ERROR`).
    TableStats zero_width_stats;
    zero_width_stats.table_id = wide_tid;
    zero_width_stats.row_count = 40;
    ColumnStats cs;
    cs.col_id = 0;
    cs.null_frac = 0.0;
    cs.ndv = 40;
    cs.min_val = Value::MakeInt4(1);
    cs.max_val = Value::MakeInt4(40);
    cs.avg_width = 0;
    zero_width_stats.column_stats.push_back(std::move(cs));

    auto encoded_zero =
        catalog_detail::SerializeTableStatsProto(zero_width_stats);
    ASSERT_TRUE(encoded_zero.ok()) << encoded_zero.status().message();
    auto parsed_zero =
        catalog_detail::DeserializeTableStatsProto(encoded_zero.value(), *tbl);
    ASSERT_TRUE(parsed_zero.ok()) << parsed_zero.status().message();
    ASSERT_EQ(parsed_zero.value().column_stats.size(), 1u);
    EXPECT_EQ(parsed_zero.value().column_stats[0].avg_width, 0);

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
    ASSERT_NE(st, nullptr);
    ASSERT_EQ(st->column_stats.size(), 8u);
    EXPECT_EQ(st->column_stats[0].avg_width, 4);
    EXPECT_EQ(st->column_stats[4].avg_width, 2000);
    EXPECT_GT(st->column_stats[5].avg_width, 80);
  }
}

// =============================================================================
// Task 2: MVCC-Safe FK-PK Referential-Integrity Join Cardinality Estimation
// =============================================================================

TEST(CostModelFkTest, FkPkJoinCardinalityCompositeFilteredMvccAndParity) {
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
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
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
      if (r.empty() || r[0].IsNull())
        continue;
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
    LogicalPropertyDeriver d(db->catalog()->View());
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
    LogicalPropertyDeriver d(db->catalog()->View());
    EXPECT_NEAR(d.Derive(*lp).estimated_rows, 1000.0, 100.0);
    EXPECT_NEAR(explain_join_rows(q, "HashJoin"), 1000.0, 100.0);
  }

  // 3. Nullable composite FK (`MATCH SIMPLE`, 20% NULL in `b`): ~8,000 rows.
  {
    const std::string q =
        "SELECT c_null.id, p.tag FROM c_null JOIN p "
        "ON c_null.a = p.a AND c_null.b = p.b";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d(db->catalog()->View());
    EXPECT_NEAR(d.Derive(*lp).estimated_rows, 8000.0, 200.0);
    EXPECT_NEAR(explain_join_rows(q, "HashJoin"), 8000.0, 200.0);
  }

  // 4. Self-FK (`emp e JOIN emp m ON e.mgr_id = m.id`): 999 non-NULL rows match
  //    1 manager each (`~999`, not distorted by skewed `ndv(mgr_id) = 50`).
  {
    const std::string q =
        "SELECT e.id, m.id FROM emp e JOIN emp m ON e.mgr_id = m.id";
    auto lp = build_logical(q);
    LogicalPropertyDeriver d(db->catalog()->View());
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
    LogicalPropertyDeriver d_old(db->catalog()->View(), fk_commit_ts - 1);
    EXPECT_NEAR(d_old.Derive(*lp).estimated_rows, 500.0, 100.0);

    LogicalPropertyDeriver d_new(db->catalog()->View(), fk_commit_ts);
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
    ctx.catalog = db->catalog()->View();
    // Test raw LogicalFilter-pushed plan via LogicalPropertyDeriver directly.
    auto opt = Optimizer::Optimize(std::move(lp_c), ctx);
    LogicalPropertyDeriver d(db->catalog()->View());
    EXPECT_DOUBLE_EQ(d.Derive(*opt).estimated_rows, 0.0);

    const std::string q_ndf =
        "SELECT c_null.id, p.tag FROM c_null JOIN p "
        "ON c_null.a IS NOT DISTINCT FROM p.a AND c_null.b IS NOT DISTINCT "
        "FROM p.b";
    auto lp_n = build_logical(q_ndf);
    LogicalPropertyDeriver dn(db->catalog()->View());
    // Must NOT jump to 8,000 via FK-PK (independent ~500).
    EXPECT_LT(dn.Derive(*lp_n).estimated_rows, 1500.0);
  }
}

// =============================================================================
// Task 3: Row-Width LSM, `work_mem` Spill Cliffs, Build Orientation & DOP
// =============================================================================

TEST(CostModelFkTest, RowWidthLsmPointGetAndCoveringIndexSelection) {
  const auto dir = MakeFreshDir("task3_width_lsm");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // Wide table: 500 rows with 2,000-byte payload (`~2040B` total row width).
  // `k` has 3 values (selectivity 33.3%, ~167 rows):
  //   - Without row-width awareness: covering IndexScan = 167 * 1.2 + 2 = 202.4
  //     vs SeqScan = 500 -> already wins at 33%, so test selectivity 90%
  //     (`k < 9` out of 0..9 -> 450 rows!):
  //       * Without width: covering IndexScan = 450 * 1.2 + 2 = 542 > SeqScan 500!
  //       * With width: SeqScan = 500 * WidthFactor(2040) ~= 8,218 >> covering
  //         IndexScan = 450 * 1.2 + 2 = 542 -> covering IndexScan WINS!
  ExecOk(*sess,
         "CREATE TABLE wide_docs ("
         "  id INT PRIMARY KEY,"
         "  k INT NOT NULL,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_wide_k ON wide_docs (k)");
  ExecOk(*sess,
         "INSERT INTO wide_docs "
         "SELECT g, g % 10, repeat('p', 2000) "
         "FROM generate_series(1, 500) AS g");
  ExecOk(*sess, "ANALYZE wide_docs");

  auto explain_text = [&](const std::string& sql) {
    QueryResult qr = ExecOk(*sess, "EXPLAIN " + sql);
    std::string out;
    for (const auto& r : qr.rows) {
      if (!r.empty() && !r[0].IsNull()) {
        out += r[0].GetText() + "\n";
      }
    }
    return out;
  };

  // Covering query projecting only `(id, k)` with 90% selectivity (`k < 9`):
  // must choose covering `IndexScan` over wide-row `SeqScan`!
  const std::string cov_plan =
      explain_text("SELECT id, k FROM wide_docs WHERE k < 9");
  EXPECT_NE(cov_plan.find("IndexScan"), std::string::npos) << cov_plan;
  EXPECT_NE(cov_plan.find("idx_wide_k"), std::string::npos) << cov_plan;

  // Non-covering query projecting `payload` with 90% selectivity: must stay
  // `SeqScan` (random lookup on wide rows is strictly more expensive).
  const std::string noncov_plan =
      explain_text("SELECT id, payload FROM wide_docs WHERE k < 9");
  EXPECT_NE(noncov_plan.find("SeqScan"), std::string::npos) << noncov_plan;
  EXPECT_EQ(noncov_plan.find("IndexScan"), std::string::npos) << noncov_plan;

  // PK Point-Get (`is_pk_point_get = true`) is strictly cheaper than iterator
  // range seek (`point_get_cost = 1.5 < index_seek_cost = 2.0`).
  const CostParameters def;
  const double pk_get = CostModel::EstimateIndexScanCost(
      1.0, /*no_extra_lookup=*/true, /*range_count=*/1, def,
      /*is_pk_point_get=*/true, 64.0, 64.0);
  const double idx_seek = CostModel::EstimateIndexScanCost(
      1.0, /*no_extra_lookup=*/true, /*range_count=*/1, def,
      /*is_pk_point_get=*/false, 64.0, 64.0);
  EXPECT_LT(pk_get, idx_seek);
}

TEST(CostModelFkTest, WorkMemSpillCliffsBuildOrientationAndTopNFallback) {
  const auto dir = MakeFreshDir("task3_spill_cliffs");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // 1. Width-aware HashJoin build-side orientation under `work_mem = '64kB'`:
  //    - `wide_small`: 100 rows x ~1,500B (~155 KiB > 64 KiB -> SPILLS as Build)
  //    - `narrow_more`: 150 rows x ~32B (~12 KiB <= 64 KiB -> FITS in memory!)
  //    Row-count-only orientation picks `wide_small` as Build (and spills);
  //    flips Build side to `narrow_more`!
  ExecOk(*sess,
         "CREATE TABLE wide_small ("
         "  id INT PRIMARY KEY,"
         "  k INT NOT NULL,"
         "  blob TEXT NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO wide_small "
         "SELECT g, g % 50, repeat('w', 1500) "
         "FROM generate_series(1, 100) AS g");

  ExecOk(*sess,
         "CREATE TABLE narrow_more ("
         "  id INT PRIMARY KEY,"
         "  k INT NOT NULL"
         ")");
  ExecOk(*sess,
         "INSERT INTO narrow_more "
         "SELECT g, g % 50 FROM generate_series(1, 150) AS g");

  // 2. Pre-sorted indexed join tables where `work_mem = '64kB'` causes
  //    HashJoin build spill so indexed MergeJoin wins over spilled HashJoin.
  ExecOk(*sess,
         "CREATE TABLE sj_a (id INT PRIMARY KEY, payload TEXT NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE sj_b (id INT PRIMARY KEY, payload TEXT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO sj_a SELECT g, repeat('a', 600) "
         "FROM generate_series(1, 300) AS g");
  ExecOk(*sess,
         "INSERT INTO sj_b SELECT g, repeat('b', 600) "
         "FROM generate_series(1, 300) AS g");

  ExecOk(*sess, "ANALYZE wide_small");
  ExecOk(*sess, "ANALYZE narrow_more");
  ExecOk(*sess, "ANALYZE sj_a");
  ExecOk(*sess, "ANALYZE sj_b");

  auto explain_text = [&](const std::string& sql) {
    QueryResult qr = ExecOk(*sess, "EXPLAIN " + sql);
    std::string out;
    for (const auto& r : qr.rows) {
      if (!r.empty() && !r[0].IsNull()) {
        out += r[0].GetText() + "\n";
      }
    }
    return out;
  };

  auto first_scan_table = [](const std::string& explain) {
    std::regex re(R"((?:SeqScan|IndexScan)\s+on\s+([a-zA-Z0-9_]+))");
    std::smatch m;
    return std::regex_search(explain, m, re) ? m[1].str() : std::string{};
  };

  const std::string orient_q =
      "SELECT ws.id, ws.blob, nm.id "
      "FROM wide_small ws JOIN narrow_more nm ON ws.k = nm.k";

  // With default 4 MiB work_mem: both fit in memory -> smaller row count
  // (`wide_small`, 100 rows) is Build side.
  const std::string plan_4m = explain_text(orient_q);
  EXPECT_NE(plan_4m.find("HashJoin"), std::string::npos) << plan_4m;
  EXPECT_EQ(first_scan_table(plan_4m), "wide_small") << plan_4m;

  // Under `work_mem = '64kB'`: `wide_small` spills (~155 KiB > 64 KiB) while
  // `narrow_more` fits (~12 KiB <= 64 KiB) -> flips Build side to `narrow_more`!
  ExecOk(*sess, "SET work_mem = '64kB'");
  const std::string plan_64k = explain_text(orient_q);
  EXPECT_NE(plan_64k.find("HashJoin"), std::string::npos) << plan_64k;
  EXPECT_EQ(first_scan_table(plan_64k), "narrow_more") << plan_64k;

  // Pre-sorted PK join `sj_a JOIN sj_b ON sj_a.id = sj_b.id` under `64kB`:
  // both sides are PK-ordered and > 180 KiB (HashJoin spills), so MergeJoin
  // wins cleanly!
  ExecOk(*sess, "SET enable_inlj = off");
  const std::string mj_plan = explain_text(
      "SELECT a.id, a.payload, b.payload FROM sj_a a JOIN sj_b b ON a.id = "
      "b.id");
  EXPECT_NE(mj_plan.find("MergeJoin"), std::string::npos) << mj_plan;
  ExecOk(*sess, "RESET ALL");

  // 3. Direct formula checks: `HashAgg` `out_rows` spill trigger + `TopN`
  //    heap spill fallback.
  const CostParameters def;
  const CostEstimate big_child{50000.0, 50000.0, 0.0};
  // Low-cardinality `GROUP BY` (`out_rows = 10` on 50k rows): 10 * 128B << 64KiB
  // -> zero spill penalty (same cost at 64 KiB as at 64 MiB)!
  const CostEstimate low_agg_64k = CostModel::EstimateHashAggCost(
      big_child, 10.0, 1, /*has_distinct_agg=*/false, 64.0, 64.0,
      64ULL * 1024ULL, /*max_parallel_workers=*/1, false, def);
  const CostEstimate low_agg_64m = CostModel::EstimateHashAggCost(
      big_child, 10.0, 1, /*has_distinct_agg=*/false, 64.0, 64.0,
      64ULL * 1024ULL * 1024ULL, /*max_parallel_workers=*/1, false, def);
  EXPECT_DOUBLE_EQ(low_agg_64k.cost, low_agg_64m.cost);

  // High-cardinality `GROUP BY` (`out_rows = 5000`): 5000 * 128B = 640 KiB >
  // 64 KiB -> spill cliff makes 64 KiB strictly more expensive than 64 MiB!
  const CostEstimate hi_agg_64k = CostModel::EstimateHashAggCost(
      big_child, 5000.0, 1, /*has_distinct_agg=*/false, 64.0, 64.0,
      64ULL * 1024ULL, /*max_parallel_workers=*/1, false, def);
  const CostEstimate hi_agg_64m = CostModel::EstimateHashAggCost(
      big_child, 5000.0, 1, /*has_distinct_agg=*/false, 64.0, 64.0,
      64ULL * 1024ULL * 1024ULL, /*max_parallel_workers=*/1, false, def);
  EXPECT_GT(hi_agg_64k.cost, hi_agg_64m.cost * 1.5);

  // `TopN` with `fetch_k = 2000` x `200B` (`~448 KiB > 64 KiB`) falls back to
  // external Sort cost (`> in-memory TopN`).
  const CostEstimate topn_64k = CostModel::EstimateTopNHeapCost(
      big_child, 2000.0, def, 200.0, 64ULL * 1024ULL, 1, false);
  const CostEstimate topn_64m = CostModel::EstimateTopNHeapCost(
      big_child, 2000.0, def, 200.0, 64ULL * 1024ULL * 1024ULL, 1, false);
  EXPECT_GT(topn_64k.cost, topn_64m.cost * 2.0);
}

TEST(CostModelFkTest, ParallelDopCombineSpeedupAndParallelCostGucs) {
  const auto dir = MakeFreshDir("task3_parallel_gucs");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  // 1. GUC lifecycle (`SET`, `SET LOCAL`, `SHOW`, `RESET`, `RESET ALL`,
  //    savepoint rollback, and `22023` rejection) for `parallel_setup_cost`
  //    and `parallel_tuple_cost`.
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_setup_cost").rows[0][0].GetText(),
            "1000");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_tuple_cost").rows[0][0].GetText(),
            "0.1");

  ExecOk(*sess, "SET parallel_setup_cost = 250");
  ExecOk(*sess, "SET parallel_tuple_cost = 0.05");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_setup_cost").rows[0][0].GetText(),
            "250");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_tuple_cost").rows[0][0].GetText(),
            "0.05");

  EXPECT_EQ(sess->Execute("SET parallel_setup_cost = -1").status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      sess->Execute("SET parallel_tuple_cost = 'NaN'").status().sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SAVEPOINT sp1");
  ExecOk(*sess, "SET LOCAL parallel_setup_cost = 50");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_setup_cost").rows[0][0].GetText(),
            "50");
  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_setup_cost").rows[0][0].GetText(),
            "250");
  ExecOk(*sess, "COMMIT");

  ExecOk(*sess, "RESET ALL");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_setup_cost").rows[0][0].GetText(),
            "1000");
  EXPECT_EQ(ExecOk(*sess, "SHOW parallel_tuple_cost").rows[0][0].GetText(),
            "0.1");

  // 2. Parallel DOP speedup on large (`>= 4096` rows) `SeqScan` and `HashAgg`,
  //    vs sequential `COUNT(DISTINCT ...)` and `LIMIT 10` startup safety.
  ExecOk(*sess, "CREATE TABLE par_t (id INT PRIMARY KEY, grp INT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO par_t SELECT g, g % 20 "
         "FROM generate_series(1, 20000) AS g");
  ExecOk(*sess, "ANALYZE par_t");

  auto extract_total_cost = [&](const std::string& sql) -> double {
    QueryResult qr = ExecOk(*sess, "EXPLAIN " + sql);
    std::regex re(R"(cost=[0-9]+(?:\.[0-9]+)?\.\.([0-9]+(?:\.[0-9]+)?))");
    for (const auto& r : qr.rows) {
      if (r.empty() || r[0].IsNull())
        continue;
      std::smatch m;
      const std::string line = r[0].GetText();
      if (std::regex_search(line, m, re)) {
        return std::stod(m[1].str());
      }
    }
    return -1.0;
  };

  const std::string agg_q = "SELECT grp, COUNT(*) FROM par_t GROUP BY grp";
  ExecOk(*sess, "SET max_parallel_workers_per_gather = 0");
  const double seq_agg_cost = extract_total_cost(agg_q);
  ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
  const double par_agg_cost = extract_total_cost(agg_q);
  EXPECT_LT(par_agg_cost, seq_agg_cost * 0.65);

  // `COUNT(DISTINCT grp)` cannot parallelize `HashAggSink` (still gets scan
  // speedup, NOT HashAgg CPU speedup!). Verify direct helper respects
  // `has_distinct_agg = true`.
  const CostParameters def;
  const CostEstimate ch_par{20000.0, 10000.0, 0.0};
  const CostEstimate agg_nodist = CostModel::EstimateHashAggCost(
      ch_par, 20.0, 1, /*has_distinct_agg=*/false, 64.0, 64.0,
      4ULL * 1024ULL * 1024ULL, /*max_parallel_workers=*/4, true, def);
  const CostEstimate agg_dist = CostModel::EstimateHashAggCost(
      ch_par, 20.0, 1, /*has_distinct_agg=*/true, 64.0, 64.0,
      4ULL * 1024ULL * 1024ULL, /*max_parallel_workers=*/4, true, def);
  EXPECT_LT(agg_nodist.cost, agg_dist.cost);

  // `LIMIT 10` over large `SeqScan` must have `startup_cost == 0.0` (never
  // polluted by `parallel_setup_cost = 1000.0`).
  auto parsed = Parser::Parse("SELECT id FROM par_t LIMIT 10");
  ASSERT_TRUE(parsed.ok());
  auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
  ASSERT_TRUE(bound.ok());
  auto lp = Planner::CreateLogicalPlan(*bound.value());
  ASSERT_TRUE(lp.ok());
  OptimizerContext octx;
  octx.catalog = db->catalog()->View();
  octx.config.max_parallel_workers = 4;
  auto phys = Planner::CreatePhysicalPlan(*lp.value(), octx);
  ASSERT_TRUE(phys.ok());
  EXPECT_DOUBLE_EQ(phys.value()->estimated_startup_cost, 0.0);
}

TEST(CostModelFkTest, TableFuncAndSetOpCalibrationLogicalAndPhysical) {
  const auto dir = MakeFreshDir("task4_table_func_set_op");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  auto derive_and_plan = [&](const std::string& sql, LogicalProperties* out_lp,
                             std::unique_ptr<PhysicalPlanNode>* out_phys) {
    auto parsed = Parser::Parse(sql);
    ASSERT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    ASSERT_TRUE(bound.ok()) << bound.status().message();
    auto lp = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(lp.ok()) << lp.status().message();
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto opt = Planner::OptimizeLogicalPlan(std::move(lp).value(), octx);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    if (out_lp != nullptr) {
      *out_lp = deriver.Derive(*opt);
    }
    auto phys = Planner::CreatePhysicalPlan(*opt, octx);
    ASSERT_TRUE(phys.ok()) << phys.status().message();
    if (out_phys != nullptr) {
      *out_phys = std::move(phys).value();
    }
  };

  // 1. `generate_series(1, 10000)`: exact row count, UniqueKey, non-NULL,
  //    ColumnStats, and downstream `WHERE g > 9000` parity in logical & physical.
  {
    LogicalProperties props;
    std::unique_ptr<PhysicalPlanNode> phys;
    derive_and_plan("SELECT g FROM generate_series(1, 10000) AS g", &props,
                    &phys);
    EXPECT_NEAR(props.estimated_rows, 10000.0, 1e-6);
    EXPECT_FALSE(props.known_empty);
    EXPECT_FALSE(props.max_one_row);
    EXPECT_FALSE(props.unique_keys.empty());
    EXPECT_FALSE(props.non_null_bindings.empty());
    EXPECT_NEAR(phys->estimated_rows, 10000.0, 1e-6);

    LogicalProperties filt_props;
    std::unique_ptr<PhysicalPlanNode> filt_phys;
    derive_and_plan(
        "SELECT g FROM generate_series(1, 10000) AS g WHERE g > 9000",
        &filt_props, &filt_phys);
    EXPECT_NEAR(filt_props.estimated_rows, 1000.0, 50.0);
    EXPECT_NEAR(filt_phys->estimated_rows, filt_props.estimated_rows, 1e-3);
  }

  // 2. Stepped & reversed & empty & NULL & step=0 `generate_series` cases.
  {
    LogicalProperties p_step;
    std::unique_ptr<PhysicalPlanNode> phys_step;
    derive_and_plan("SELECT g FROM generate_series(1, 5, 2) AS g", &p_step,
                    &phys_step);
    EXPECT_NEAR(p_step.estimated_rows, 3.0, 1e-6);
    EXPECT_NEAR(phys_step->estimated_rows, 3.0, 1e-6);

    LogicalProperties p_neg;
    derive_and_plan("SELECT g FROM generate_series(10, 1, -3) AS g", &p_neg,
                    nullptr);
    EXPECT_NEAR(p_neg.estimated_rows, 4.0, 1e-6);

    LogicalProperties p_empty;
    derive_and_plan("SELECT g FROM generate_series(10, 1) AS g", &p_empty,
                    nullptr);
    EXPECT_DOUBLE_EQ(p_empty.estimated_rows, 0.0);
    EXPECT_TRUE(p_empty.known_empty);
    EXPECT_TRUE(p_empty.max_one_row);

    LogicalProperties p_null;
    derive_and_plan("SELECT g FROM generate_series(1, NULL) AS g", &p_null,
                    nullptr);
    EXPECT_DOUBLE_EQ(p_null.estimated_rows, 0.0);
    EXPECT_TRUE(p_null.known_empty);

    // `step = 0` must NOT be marked `known_empty` (must preserve runtime error).
    LogicalProperties p_zero;
    derive_and_plan("SELECT g FROM generate_series(1, 5, 0) AS g", &p_zero,
                    nullptr);
    EXPECT_FALSE(p_zero.known_empty);
    EXPECT_FALSE(
        sess->Execute("SELECT g FROM generate_series(1, 5, 0) AS g").ok());
  }

  // 3. `unnest` constant array, NULL array, and fault-bearing `__make_array`.
  {
    LogicalProperties p_arr;
    std::unique_ptr<PhysicalPlanNode> phys_arr;
    derive_and_plan("SELECT x FROM unnest(ARRAY[10, 20, 30, 40]) AS x", &p_arr,
                    &phys_arr);
    EXPECT_NEAR(p_arr.estimated_rows, 4.0, 1e-6);
    EXPECT_NEAR(phys_arr->estimated_rows, 4.0, 1e-6);
    EXPECT_FALSE(p_arr.non_null_bindings.empty());

    LogicalProperties p_null_arr;
    derive_and_plan("SELECT x FROM unnest(NULL::INT[]) AS x", &p_null_arr,
                    nullptr);
    EXPECT_DOUBLE_EQ(p_null_arr.estimated_rows, 0.0);
    EXPECT_TRUE(p_null_arr.known_empty);

    // Non-folded `__make_array` with a division-by-zero element must still
    // execute and raise `22012`.
    EXPECT_EQ(sess->Execute("SELECT x FROM unnest(ARRAY[1, 1 / 0]) AS x")
                  .status()
                  .sql_state(),
              SqlState::DIVISION_BY_ZERO);
  }

  // 4. `SET_OP` (`INTERSECT` / `INTERSECT ALL` / `EXCEPT` / `EXCEPT ALL`)
  //    stats-driven calibration + logical/physical parity + sub-1.0 clamp safety.
  ExecOk(*sess, "CREATE TABLE set_big (k INT NOT NULL)");
  ExecOk(*sess, "CREATE TABLE set_small (k INT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO set_big SELECT g % 1000 FROM generate_series(1, 4000) g");
  ExecOk(*sess,
         "INSERT INTO set_small SELECT g % 20 FROM generate_series(1, 400) g");
  ExecOk(*sess, "ANALYZE set_big");
  ExecOk(*sess, "ANALYZE set_small");

  {
    // `INTERSECT` on `ndv_L = 1000`, `ndv_R = 20`: capped strictly at `<= 20`
    // (old naive `min(4000, 400) * 0.5 = 200` overestimated by 10x!).
    LogicalProperties lp_int;
    std::unique_ptr<PhysicalPlanNode> phys_int;
    derive_and_plan("SELECT k FROM set_big INTERSECT SELECT k FROM set_small",
                    &lp_int, &phys_int);
    EXPECT_LE(lp_int.estimated_rows, 20.0);
    EXPECT_GE(lp_int.estimated_rows, 1.0);
    EXPECT_NEAR(phys_int->estimated_rows, lp_int.estimated_rows, 1e-3);

    // `EXCEPT` (`ndv_L = 1000`, `ndv_R = 20`): `elim_frac = 20 / 1000 = 0.02`,
    // so ~980 distinct keys survive (old naive `4000 * 0.5 = 2000` exceeded NDV!).
    LogicalProperties lp_exc;
    std::unique_ptr<PhysicalPlanNode> phys_exc;
    derive_and_plan("SELECT k FROM set_big EXCEPT SELECT k FROM set_small",
                    &lp_exc, &phys_exc);
    EXPECT_GT(lp_exc.estimated_rows, 900.0);
    EXPECT_LE(lp_exc.estimated_rows, 1000.0);
    EXPECT_NEAR(phys_exc->estimated_rows, lp_exc.estimated_rows, 1e-3);

    // Sub-1.0 filtered branch: `SafeClampRows` must NEVER invoke UB (`lo > hi`)
    // and must keep output bounded in `[0, cap]`.
    LogicalProperties lp_tiny;
    std::unique_ptr<PhysicalPlanNode> phys_tiny;
    derive_and_plan(
        "SELECT k FROM set_small WHERE k = 1 AND k = 2 "
        "INTERSECT SELECT k FROM set_big",
        &lp_tiny, &phys_tiny);
    EXPECT_DOUBLE_EQ(lp_tiny.estimated_rows, 0.0);
    EXPECT_DOUBLE_EQ(phys_tiny->estimated_rows, 0.0);
  }
}

TEST(CostModelFkTest, ReviewHardeningRegressions) {
  const auto dir = MakeFreshDir("review_hardening");
  DbConfig cfg;
  cfg.data_dir = dir.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE rh_a (id INT PRIMARY KEY, k INT NOT NULL, "
         "payload TEXT NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE rh_b (id INT PRIMARY KEY, k INT NOT NULL, "
         "FOREIGN KEY (k) REFERENCES rh_a(id))");
  ExecOk(*sess,
         "INSERT INTO rh_a SELECT g, g, 'p_' || g::TEXT "
         "FROM generate_series(1, 10000) AS g");
  ExecOk(*sess,
         "INSERT INTO rh_b SELECT g, ((g - 1) % 10000) + 1 "
         "FROM generate_series(1, 10000) AS g");
  ExecOk(*sess, "ANALYZE rh_a");
  ExecOk(*sess, "ANALYZE rh_b");

  auto plan_logical = [&](const std::string& sql, OptimizerContext& octx,
                          bool optimize = true) {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    EXPECT_TRUE(bound.ok());
    auto lp = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(lp.ok());
    if (!optimize) {
      return std::move(lp).value();
    }
    return Planner::OptimizeLogicalPlan(std::move(lp).value(), octx);
  };

  // 1. Important 1: Non-equi `LogicalJoin` lowers to sequential NLJ and MUST
  //    report `LogicalSubtreeHasParallelSource == false`.
  {
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    octx.config.max_parallel_workers = 4;
    auto lp = plan_logical(
        "SELECT a.id, b.id FROM rh_a a JOIN rh_b b ON a.k < b.k", octx);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    (void)deriver.Derive(*lp);
    octx.logical_props = &deriver;
    EXPECT_FALSE(CostModel::LogicalSubtreeHasParallelSource(*lp, &octx));
  }

  // 2. Important 2: Volatile expressions on `HashAgg` / `Sort` / `HashJoin`
  //    disable parallel worker speedup (matching `Pipeline::CanParallelizePipeline`).
  {
    const std::string vol_agg =
        "SELECT COUNT(*) FILTER (WHERE random() < 0.5) FROM rh_a";
    OptimizerContext ctx_seq;
    ctx_seq.catalog = db->catalog()->View();
    ctx_seq.config.max_parallel_workers = 1;
    OptimizerContext ctx_par = ctx_seq;
    ctx_par.config.max_parallel_workers = 4;

    auto lp_vol = plan_logical(vol_agg, ctx_par);
    auto phys_seq = Planner::CreatePhysicalPlan(*lp_vol, ctx_seq).value();
    auto phys_par = Planner::CreatePhysicalPlan(*lp_vol, ctx_par).value();
    // Only the underlying `SeqScan` (if separate) differs; the `HashAgg`
    // operator's own step cost (`agg.cost - child.cost`) must NOT receive
    // parallel speedup when `random()` is present in `aggregates`.
    const PhysicalPlanNode* agg_seq = phys_seq.get();
    const PhysicalPlanNode* agg_par = phys_par.get();
    while (agg_seq->kind != PhysicalPlanKind::HASH_AGG &&
           !agg_seq->children.empty()) {
      agg_seq = agg_seq->children[0].get();
    }
    while (agg_par->kind != PhysicalPlanKind::HASH_AGG &&
           !agg_par->children.empty()) {
      agg_par = agg_par->children[0].get();
    }
    ASSERT_EQ(agg_seq->kind, PhysicalPlanKind::HASH_AGG);
    ASSERT_EQ(agg_par->kind, PhysicalPlanKind::HASH_AGG);
    const double step_seq =
        agg_seq->estimated_cost - agg_seq->children[0]->estimated_cost;
    const double step_par =
        agg_par->estimated_cost - agg_par->children[0]->estimated_cost;
    EXPECT_NEAR(step_par, step_seq, 1e-6);
  }

  // 3. Important 3: `LogicalLimit(StripProjection(LogicalSort(X)))` prices via
  //    `TopN` (not full `Sort`), and `fetch_rows > 100000` (`kMaxTopNHeapRows`)
  //    falls back to `EstimateSortCost`.
  {
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto lp_lim =
        plan_logical("SELECT payload FROM rh_a ORDER BY k LIMIT 10", octx);
    auto lp_sort = plan_logical("SELECT payload FROM rh_a ORDER BY k", octx);
    const CostEstimate est_lim = CostModel::EstimateLogicalPlan(*lp_lim, octx);
    const CostEstimate est_sort =
        CostModel::EstimateLogicalPlan(*lp_sort, octx);
    EXPECT_LT(est_lim.cost, est_sort.cost * 0.6);

    const CostParameters def;
    const CostEstimate big_ch{500000.0, 500000.0, 0.0};
    const CostEstimate topn_over_cap = CostModel::EstimateTopNHeapCost(
        big_ch, 150000.0, def, 64.0, 1024ULL * 1024ULL * 1024ULL, 1, false);
    const CostEstimate full_sort = CostModel::EstimateSortCost(
        big_ch, def, 64.0, 1024ULL * 1024ULL * 1024ULL, 1, false);
    EXPECT_DOUBLE_EQ(topn_over_cap.cost, full_sort.cost);
  }

  // 4. Important 4: `CTE_ANCHOR` delegates parallel source eligibility to its
  //    consumer (`children[1]`), matching `PipelineBuilder`.
  {
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    octx.config.max_parallel_workers = 4;
    auto lp_cte = plan_logical(
        "WITH c AS MATERIALIZED (SELECT id, k FROM rh_a) "
        "SELECT id, k FROM c",
        octx);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    (void)deriver.Derive(*lp_cte);
    octx.logical_props = &deriver;
    EXPECT_TRUE(CostModel::LogicalSubtreeHasParallelSource(*lp_cte, &octx));
    auto phys_cte = Planner::CreatePhysicalPlan(*lp_cte, octx).value();
    EXPECT_TRUE(CostModel::PhysicalSubtreeHasParallelSource(*phys_cte, &octx));
  }

  // 5. Minor 1: `unnest(ARRAY['NaN'::float8, 'NaN'::float8])` treats `NaN == NaN`
  //    canonically (`ndv == 1`, NOT unique).
  {
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto lp = plan_logical(
        "SELECT x FROM unnest(ARRAY['NaN'::float8, 'NaN'::float8]) AS x", octx);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties props = deriver.Derive(*lp);
    EXPECT_NEAR(props.estimated_rows, 2.0, 1e-6);
    EXPECT_TRUE(props.unique_keys.empty());
    ASSERT_FALSE(props.column_stats.empty());
    EXPECT_EQ(props.column_stats.begin()->second.col_stats->ndv, 1u);
  }

  // 6. Minor 2: Exact base-16 boundary (`ratio == 16.0` -> 1 pass,
  //    `ratio == 16.5` -> 2 passes).
  {
    const CostParameters def;
    const CostEstimate child{10000.0, 10000.0, 0.0};
    // `out_rows = 16000`, `width = 64B`, `overhead = 64B` => `mem = 2048000B`.
    // At `work_mem = 128000B`, `ratio == 16.0` (exact 1 pass);
    // at `work_mem = 120000B`, `ratio == 17.07` (2 passes).
    const CostEstimate at_16 = CostModel::EstimateHashAggCost(
        child, 16000.0, 1, false, 64.0, 64.0, 128000ULL, 1, false, def);
    const CostEstimate above_16 = CostModel::EstimateHashAggCost(
        child, 16000.0, 1, false, 64.0, 64.0, 120000ULL, 1, false, def);
    const CostEstimate in_mem = CostModel::EstimateHashAggCost(
        child, 16000.0, 1, false, 64.0, 64.0, 10000000ULL, 1, false, def);
    // 1-pass spill delta is `10000 * 1.0 * 3.0 * 1 = 30000`;
    // 2-pass spill delta is `10000 * 1.0 * 3.0 * 2 = 60000`.
    EXPECT_NEAR(at_16.cost - in_mem.cost, 30000.0, 1e-6);
    EXPECT_NEAR(above_16.cost - in_mem.cost, 60000.0, 1e-6);
  }

  // 7. Minor 3: Unfolded `generate_series(1, NULL)` (with lossless `CAST`
  //    wrappers before constant folding) marks `known_empty = true`.
  {
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto raw_lp = plan_logical("SELECT g FROM generate_series(1, NULL) AS g",
                               octx, /*optimize=*/false);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties props = deriver.Derive(*raw_lp);
    EXPECT_TRUE(props.known_empty);
    EXPECT_DOUBLE_EQ(props.estimated_rows, 0.0);
  }

  // 8. Minor 4: Duplicate FK equi-join pair (`b.k = a.id AND b.k = a.id`)
  //    does NOT square FK-PK selectivity.
  {
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto raw_lp = plan_logical(
        "SELECT b.id, a.payload FROM rh_b b JOIN rh_a a "
        "ON b.k = a.id AND b.k = a.id",
        octx, /*optimize=*/false);
    LogicalPropertyDeriver deriver(db->catalog()->View());
    const LogicalProperties props = deriver.Derive(*raw_lp);
    EXPECT_NEAR(props.estimated_rows, 10000.0, 1.0);
  }
}

TEST(CostModelFkTest, UnifiedRangeJoinAndPartitionedTopNCostParity) {
  const CostParameters params = kDefaultCostParameters;

  // 1. `EstimateRangeJoinCost` matches `EstimatePhysicalNode(RANGE_JOIN)`
  //    identically across both `LEFT` (`build_is_outer = true`) and `RIGHT`
  //    (`build_is_outer = false`) orientations, parallel probe speedup, and
  //    spill threshold reporting via `out_spilled`.
  {
    auto build = std::make_unique<PhysicalSeqScanNode>(
        nullptr, std::vector<uint32_t>{},
        std::vector<ColumnSchema>{{"lo", LogicalType{TypeId::INT4}},
                                  {"hi", LogicalType{TypeId::INT4}}});
    build->estimated_rows = 2000.0;
    build->estimated_cost = 2000.0;
    build->estimated_startup_cost = 0.0;
    build->estimated_row_width_bytes = 128.0;

    auto probe = std::make_unique<PhysicalSeqScanNode>(
        nullptr, std::vector<uint32_t>{},
        std::vector<ColumnSchema>{{"ts", LogicalType{TypeId::INT4}}});
    probe->estimated_rows = 20000.0;
    probe->estimated_cost = 20000.0;
    probe->estimated_startup_cost = 0.0;
    probe->estimated_row_width_bytes = 64.0;

    const CostEstimate b_est{build->estimated_rows, build->estimated_cost,
                             build->estimated_startup_cost};
    const CostEstimate p_est{probe->estimated_rows, probe->estimated_cost,
                             probe->estimated_startup_cost};

    OptimizerContext octx;
    octx.config.max_parallel_workers = 4;
    octx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;

    for (JoinType jt : {JoinType::LEFT, JoinType::RIGHT}) {
      auto rj = std::make_unique<PhysicalRangeJoinNode>(
          jt, RangeJoinMode::INTERVAL,
          std::vector<std::unique_ptr<PhysicalExpr>>{},
          std::vector<std::unique_ptr<PhysicalExpr>>{},
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                                  "ts"),
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                                  "lo"),
          std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::INT4},
                                                  "hi"),
          BinaryOp::GTE, BinaryOp::LTE, nullptr, true,
          std::vector<ColumnSchema>{{"lo", LogicalType{TypeId::INT4}},
                                    {"hi", LogicalType{TypeId::INT4}},
                                    {"ts", LogicalType{TypeId::INT4}}},
          std::move(build), std::move(probe));

      const CostEstimate phys_est = CostModel::EstimatePhysicalNode(*rj, octx);
      bool spilled = true;
      const bool build_is_outer = (jt == JoinType::LEFT);
      const CostEstimate direct_est = CostModel::EstimateRangeJoinCost(
          build_is_outer, RangeJoinMode::INTERVAL, b_est, p_est, phys_est.rows,
          /*equi_sel=*/1.0, params, 128.0, 64.0, octx.config.work_mem_bytes,
          octx.config.max_parallel_workers, /*probe_parallel_eligible=*/true,
          &spilled);

      EXPECT_FALSE(spilled);
      EXPECT_DOUBLE_EQ(phys_est.cost, direct_est.cost);
      EXPECT_DOUBLE_EQ(phys_est.startup_cost, direct_est.startup_cost);

      // Tight `work_mem` triggers block spill and reports `*out_spilled = true`.
      bool tight_spilled = false;
      const CostEstimate spill_est = CostModel::EstimateRangeJoinCost(
          build_is_outer, RangeJoinMode::INTERVAL, b_est, p_est, phys_est.rows,
          /*equi_sel=*/1.0, params, 128.0, 64.0, /*work_mem_bytes=*/16384ULL,
          octx.config.max_parallel_workers, /*probe_parallel_eligible=*/true,
          &tight_spilled);
      EXPECT_TRUE(tight_spilled);
      EXPECT_GT(spill_est.cost, direct_est.cost);

      // Reclaim children for next iteration.
      build = std::unique_ptr<PhysicalSeqScanNode>(
          static_cast<PhysicalSeqScanNode*>(rj->children[0].release()));
      probe = std::unique_ptr<PhysicalSeqScanNode>(
          static_cast<PhysicalSeqScanNode*>(rj->children[1].release()));
    }
  }

  // 2. `EstimatePartitionedTopNCost` matches both in-memory heap and
  //    spill-to-sort fallback identically.
  {
    const CostEstimate child_est{50000.0, 50000.0, 0.0};
    const CostEstimate in_mem = CostModel::EstimatePartitionedTopNCost(
        child_est, /*out_rows=*/500.0, /*limit_per_partition=*/5,
        /*row_width_bytes=*/64.0, /*work_mem_bytes=*/64ULL * 1024ULL * 1024ULL,
        params);
    const CostEstimate spilled = CostModel::EstimatePartitionedTopNCost(
        child_est, /*out_rows=*/500.0, /*limit_per_partition=*/5,
        /*row_width_bytes=*/64.0, /*work_mem_bytes=*/1024ULL, params);
    const CostEstimate sort_est = CostModel::EstimateSortCost(
        child_est, params, 64.0, 1024ULL, /*max_parallel_workers=*/1,
        /*child_parallel_eligible=*/false);

    EXPECT_DOUBLE_EQ(in_mem.rows, 500.0);
    EXPECT_DOUBLE_EQ(spilled.rows, 500.0);
    EXPECT_DOUBLE_EQ(spilled.cost, sort_est.cost);
    EXPECT_LT(in_mem.cost, spilled.cost);
  }
}

}  // namespace
}  // namespace rocksql
