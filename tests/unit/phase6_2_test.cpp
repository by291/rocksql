// =============================================================================
// tests/unit/phase6_2_test.cpp — Phase 6.2 OLTP Fast-Path & Cost/Cache Tests
// =============================================================================
//
// Unit tests covering Phase 6.2 (H5 & H6) HTAP hot-path optimizations:
//   - H5.1: Static `PhysicalIndexScan::SupportsParallel()` point-lookup gate,
//           range fallback bound caching, direct `Transaction::Get()` on 1-key
//           PK & unique secondary lookups, and `chunk->capacity()` clamping.
//   - H5.2: Clustered PK range scan cost calibration (`seq_page_cost = 1.0` +
//           parallel speedup) and logical/physical/AQE parallel source parity.
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "execution/data_chunk.hpp"
#include "common/value.hpp"
#include "execution/aqe_safety_gates.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/physical_optimizer.hpp"
#include "parser/parser.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql {
namespace {

class TempDirGuard {
 public:
  explicit TempDirGuard(std::string_view tag) {
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("rocksql_p6_2_" + std::string(tag) + "_" + std::to_string(nonce));
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string Path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

std::string ExplainText(Session* sess, std::string_view sql,
                        bool analyze = false, bool buffers = false) {
  std::string prefix = "EXPLAIN ";
  if (analyze && buffers) {
    prefix = "EXPLAIN (ANALYZE, BUFFERS) ";
  } else if (analyze) {
    prefix = "EXPLAIN ANALYZE ";
  }

  auto res = sess->Execute(prefix + std::string(sql));
  EXPECT_TRUE(res.ok()) << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return {};
  }

  std::string out;
  for (const auto& row : res.value()[0].rows) {
    if (!row.empty() && !row[0].IsNull()) {
      out += row[0].GetText();
      out.push_back('\n');
    }
  }
  return out;
}

// =============================================================================
// H5.1: PhysicalIndexScan Static Parallel Gate, Direct Get() & Capacity Clamp
// =============================================================================

TEST(Phase6_2Test, H5IndexScanStaticParallelGateAndDirectGet) {
  TempDirGuard dir("h5_idx_scan");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t_pt ("
                    "  id INT PRIMARY KEY,"
                    "  u INT UNIQUE,"
                    "  payload TEXT NOT NULL"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO t_pt "
                    "SELECT g, g * 10, 'row_' || g::text "
                    "FROM generate_series(1, 300) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE t_pt").ok());

  auto tbl_res = db->catalog()->GetTable("public", "t_pt");
  ASSERT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto table = tbl_res.value();

  auto txn = db->txn_manager()->Begin();
  ASSERT_NE(txn, nullptr);

  auto make_point_spec = [&](size_t count,
                             std::optional<IndexCatalogEntry> idx =
                                 std::nullopt,
                             bool covering = false) {
    IndexScanSpec spec;
    spec.index = std::move(idx);
    spec.is_covering = covering;
    spec.ranges.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      IndexScanRange r;
      r.is_point_lookup = true;
      r.eq_prefix_exprs.push_back(std::make_unique<BoundConstantExpr>(
          Value::MakeInt4(static_cast<int32_t>(i + 1))));
      spec.ranges.push_back(std::move(r));
    }
    return spec;
  };

  // 1. 1-key and 255-key point lookups MUST statically return
  //    `SupportsParallel() == false`; 256-key point lookups and range scans
  //    MUST return `true`.
  {
    PhysicalIndexScan scan_1(table, make_point_spec(1), {0, 2}, txn.get());
    EXPECT_FALSE(scan_1.SupportsParallel());

    PhysicalIndexScan scan_255(table, make_point_spec(255), {0, 2}, txn.get());
    EXPECT_FALSE(scan_255.SupportsParallel());

    PhysicalIndexScan scan_256(table, make_point_spec(256), {0, 2}, txn.get());
    EXPECT_TRUE(scan_256.SupportsParallel());

    IndexScanSpec range_spec;
    IndexScanRange rng;
    rng.is_point_lookup = false;
    rng.range_low = IndexKeyBound{
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)), true};
    rng.range_high = IndexKeyBound{
        std::make_unique<BoundConstantExpr>(Value::MakeInt4(200)), true};
    range_spec.ranges.push_back(std::move(rng));

    PhysicalIndexScan scan_rng(table, std::move(range_spec), {0, 2}, txn.get());
    EXPECT_TRUE(scan_rng.SupportsParallel());
  }

  // 2. Direct 1-key `Transaction::Get()` works for PK, covering unique
  //    secondary index, and non-covering unique secondary index, and strictly
  //    respects small `chunk->capacity()`.
  {
    PhysicalIndexScan pk_scan(table, make_point_spec(1), {0, 2}, txn.get());
    DataChunk small_chunk;
    small_chunk.Initialize(pk_scan.OutputTypes(), /*capacity=*/1);
    auto st = pk_scan.GetData(&small_chunk);
    ASSERT_TRUE(st.ok()) << st.status().message();
    EXPECT_EQ(st.value(), SourceResult::HAVE_MORE_OUTPUT);
    ASSERT_EQ(small_chunk.size(), 1u);
    EXPECT_EQ(small_chunk.data(0).GetValue(0).GetInt4(), 1);
    EXPECT_EQ(small_chunk.data(1).GetValue(0).GetText(), "row_1");

    // Multi-key scan clamped to `capacity = 2` yields 2 rows per batch cleanly.
    PhysicalIndexScan clamp_scan(table, make_point_spec(5), {0}, txn.get());
    DataChunk cap2;
    cap2.Initialize(clamp_scan.OutputTypes(), /*capacity=*/2);
    size_t total_rows = 0;
    while (true) {
      cap2.Reset();
      auto res = clamp_scan.GetData(&cap2);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      EXPECT_LE(cap2.size(), 2u);
      total_rows += cap2.size();
    }
    EXPECT_EQ(total_rows, 5u);
  }

  ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());

  // 3. End-to-end SQL parity for PK, covering unique secondary, and
  //    non-covering unique secondary 1-key lookups + `EXPLAIN (ANALYZE, BUFFERS)`.
  {
    auto r_pk = sess->Execute("SELECT id, payload FROM t_pt WHERE id = 42");
    ASSERT_TRUE(r_pk.ok()) << r_pk.status().message();
    ASSERT_EQ(r_pk.value()[0].rows.size(), 1u);
    EXPECT_EQ(r_pk.value()[0].rows[0][1].GetText(), "row_42");

    auto r_cov = sess->Execute("SELECT u FROM t_pt WHERE u = 420");
    ASSERT_TRUE(r_cov.ok()) << r_cov.status().message();
    ASSERT_EQ(r_cov.value()[0].rows.size(), 1u);
    EXPECT_EQ(r_cov.value()[0].rows[0][0].GetInt4(), 420);

    auto r_noncov = sess->Execute("SELECT payload FROM t_pt WHERE u = 420");
    ASSERT_TRUE(r_noncov.ok()) << r_noncov.status().message();
    ASSERT_EQ(r_noncov.value()[0].rows.size(), 1u);
    EXPECT_EQ(r_noncov.value()[0].rows[0][0].GetText(), "row_42");

    const std::string exp = ExplainText(
        sess.get(), "SELECT payload FROM t_pt WHERE id = 42",
        /*analyze=*/true, /*buffers=*/true);
    EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
  }
}

// =============================================================================
// H5.2: Clustered PK Range Cost Calibration & Logical/Physical/AQE Parity
// =============================================================================

TEST(Phase6_2Test, H5PkRangeCostAndParallelParity) {
  const CostParameters params = kDefaultCostParameters;

  // 1. Clustered PK range scan (`seq_page_cost = 1.0` + parallel speedup)
  //    MUST cost strictly less than full-table `SeqScan`:
  //    - 90% sequential (`9000` of `10000` — previously `9000 * 1.2 = 10800 > 10000`)
  //    - 50% parallel (`5000` of `10000` — previously `5000 * 1.2 = 6000 > 5000`)
  //    - 80% saturated parallel (`80000` of `100000`, both at `dop = 4`).
  const double seq_1 = CostModel::EstimateSeqScanCost(10000.0, params, 64.0, 1);
  const double pk_rng_90_1 = CostModel::EstimateIndexScanCost(
      9000.0, /*no_extra_lookup=*/true, /*range_count=*/1, params,
      /*is_pk_point_get=*/false, 64.0, 64.0, /*is_pk_range=*/true,
      /*max_parallel_workers=*/1);
  EXPECT_LT(pk_rng_90_1, seq_1);

  const double seq_4 = CostModel::EstimateSeqScanCost(10000.0, params, 64.0, 4);
  const double pk_rng_50_4 = CostModel::EstimateIndexScanCost(
      5000.0, /*no_extra_lookup=*/true, /*range_count=*/1, params,
      /*is_pk_point_get=*/false, 64.0, 64.0, /*is_pk_range=*/true,
      /*max_parallel_workers=*/4);
  EXPECT_LT(pk_rng_50_4, seq_4);

  const double seq_100k_4 =
      CostModel::EstimateSeqScanCost(100000.0, params, 64.0, 4);
  const double pk_rng_80k_1 = CostModel::EstimateIndexScanCost(
      80000.0, /*no_extra_lookup=*/true, /*range_count=*/1, params,
      /*is_pk_point_get=*/false, 64.0, 64.0, /*is_pk_range=*/true,
      /*max_parallel_workers=*/1);
  const double pk_rng_80k_4 = CostModel::EstimateIndexScanCost(
      80000.0, /*no_extra_lookup=*/true, /*range_count=*/1, params,
      /*is_pk_point_get=*/false, 64.0, 64.0, /*is_pk_range=*/true,
      /*max_parallel_workers=*/4);
  EXPECT_LT(pk_rng_80k_4, seq_100k_4);
  EXPECT_LT(pk_rng_80k_4, pk_rng_80k_1);

  // 2. Logical, Physical, and AQE parallel-source checks agree on `INDEX_SCAN`:
  //    false for `< 256` point lookups, true for range scans (without
  //    `preserve_order`).
  auto dummy_tbl = std::make_shared<TableCatalogEntry>();
  dummy_tbl->table_id = 1;
  dummy_tbl->table_name = "t";
  ColumnDef id_col;
  id_col.col_id = 0;
  id_col.name = "id";
  id_col.type = LogicalType{TypeId::INT4};
  id_col.nullable = false;
  dummy_tbl->columns.push_back(std::move(id_col));
  dummy_tbl->pk_col_indices = {0};

  IndexScanSpec pt_spec;
  IndexScanRange pt_rng;
  pt_rng.is_point_lookup = true;
  pt_rng.eq_prefix_exprs.push_back(
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)));
  pt_spec.ranges.push_back(std::move(pt_rng));

  IndexScanSpec rng_spec;
  IndexScanRange range_r;
  range_r.is_point_lookup = false;
  range_r.range_low = IndexKeyBound{
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(1)), true};
  rng_spec.ranges.push_back(std::move(range_r));

  LogicalIndexScan log_pt(dummy_tbl, pt_spec.Clone(), {0}, {}, 1);
  LogicalIndexScan log_rng(dummy_tbl, rng_spec.Clone(), {0}, {}, 1);
  EXPECT_FALSE(CostModel::LogicalSubtreeHasParallelSource(log_pt, nullptr));
  EXPECT_TRUE(CostModel::LogicalSubtreeHasParallelSource(log_rng, nullptr));

  PhysicalIndexScanNode phys_pt(dummy_tbl, pt_spec.Clone(), {0}, {});
  PhysicalIndexScanNode phys_rng(dummy_tbl, rng_spec.Clone(), {0}, {});
  PhysicalIndexScanNode phys_ord(dummy_tbl, rng_spec.Clone(), {0}, {});
  phys_ord.preserve_order = true;

  EXPECT_FALSE(CostModel::PhysicalSubtreeHasParallelSource(phys_pt, nullptr));
  EXPECT_TRUE(CostModel::PhysicalSubtreeHasParallelSource(phys_rng, nullptr));
  EXPECT_FALSE(CostModel::PhysicalSubtreeHasParallelSource(phys_ord, nullptr));

  EXPECT_FALSE(aqe_detail::IsParallelSeqScanSubtree(phys_pt));
  EXPECT_TRUE(aqe_detail::IsParallelSeqScanSubtree(phys_rng));
  EXPECT_FALSE(aqe_detail::IsParallelSeqScanSubtree(phys_ord));

  // 3. End-to-end SQL CBO check: a 70% PK range scan on an analyzed 10,000-row
  //    table selects `IndexScan` rather than falling back to a full `SeqScan`.
  TempDirGuard dir("h5_pk_range_cbo");
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rng_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rng_t "
                    "SELECT g, g FROM generate_series(1, 10000) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rng_t").ok());

  const std::string exp = ExplainText(
      sess.get(), "SELECT COUNT(*) FROM rng_t WHERE id >= 1 AND id <= 7000");
  EXPECT_NE(exp.find("IndexScan"), std::string::npos) << exp;
}

// =============================================================================
// H5.3: Runtime Filter Minimum Probe-Row Gate
// =============================================================================

TEST(Phase6_2Test, H5RuntimeFilterProbeRowGate) {
  TempDirGuard dir("h5_rf_gate");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rf_small_probe (id INT PRIMARY KEY, k INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rf_big_probe (id INT PRIMARY KEY, k INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rf_dim (k INT PRIMARY KEY, v INT)").ok());

  ASSERT_TRUE(
      sess->Execute("INSERT INTO rf_small_probe "
                    "SELECT g, g % 20 FROM generate_series(1, 50) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rf_big_probe "
                    "SELECT g, g % 20 FROM generate_series(1, 1000) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rf_dim "
                    "SELECT g, g * 10 FROM generate_series(1, 20) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_small_probe").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_big_probe").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE rf_dim").ok());

  // 1. Small analyzed probe (`50 < 256` rows) with non-empty build (`20` rows)
  //    MUST skip Runtime Filter attachment (`enable_inlj = off` forces HashJoin).
  ASSERT_TRUE(sess->Execute("SET enable_inlj = off").ok());
  {
    const std::string exp = ExplainText(
        sess.get(),
        "SELECT COUNT(*) FROM rf_small_probe p JOIN rf_dim d ON p.k = d.k");
    EXPECT_NE(exp.find("HashJoin"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("rf#"), std::string::npos) << exp;
  }

  // 2. Large probe (`1000 >= 256` rows) MUST still attach a Runtime Filter.
  {
    const std::string exp = ExplainText(
        sess.get(),
        "SELECT COUNT(*) FROM rf_big_probe p JOIN rf_dim d ON p.k = d.k");
    EXPECT_NE(exp.find("HashJoin"), std::string::npos) << exp;
    EXPECT_NE(exp.find("rf#"), std::string::npos) << exp;
  }

  // 3. Single-row PK `IndexScan` probe joined against a non-empty build MUST
  //    skip RF attachment.
  {
    const std::string exp = ExplainText(
        sess.get(),
        "SELECT p.id, d.v FROM rf_big_probe p JOIN rf_dim d ON p.k = d.k "
        "WHERE p.id = 7");
    EXPECT_EQ(exp.find("rf#"), std::string::npos) << exp;
  }
}

// =============================================================================
// H5.4: Unique-PK Instant PlanCache & Smart AUTO-ANALYZE Version Bumping
// =============================================================================

TEST(Phase6_2Test, H5UniquePkInstantPlanCacheAndSmartAutoAnalyze) {
  TempDirGuard dir("h5_pk_plancache");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 5;
  cfg.auto_analyze_scale_factor = 0.0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE pk_cache_t ("
                    "  id INT PRIMARY KEY,"
                    "  val INT NOT NULL"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO pk_cache_t "
                    "SELECT g, g * 10 FROM generate_series(1, 500) AS g")
          .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE pk_cache_t").ok());

  const uint32_t tid =
      db->catalog()->GetTable("public", "pk_cache_t").value()->table_id;
  const uint64_t ver_after_initial = db->catalog()->GetTableStatsVersion(tid);

  // 1. Unique-PK parameterized SELECT & UPDATE adopt Generic Plan on run #1
  //    (`0` custom warmup executions).
  ASSERT_TRUE(
      sess->Parse("pk_sel", "SELECT val FROM pk_cache_t WHERE id = $1", {})
          .ok());
  ASSERT_TRUE(
      sess->Parse("pk_upd", "UPDATE pk_cache_t SET val = $2 WHERE id = $1", {})
          .ok());

  for (int i = 1; i <= 3; ++i) {
    ASSERT_TRUE(sess->Bind("", "pk_sel", {}, {std::to_string(i)}, {}).ok());
    auto r = sess->ExecutePortal("", 0);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().rows.size(), 1u);
    EXPECT_EQ(r.value().rows[0][0].GetInt4(), i * 10);
  }
  auto sel_st = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(sel_st.has_value());
  EXPECT_EQ(sel_st->custom_plan_executions, 0u);
  EXPECT_EQ(sel_st->generic_plan_executions, 3u);
  EXPECT_TRUE(sel_st->has_cached_generic_plan);

  for (int i = 1; i <= 10; ++i) {
    ASSERT_TRUE(sess->Bind("", "pk_upd", {},
                           {std::to_string(i), std::to_string(i * 10 + 1)}, {})
                    .ok());
    ASSERT_TRUE(sess->ExecutePortal("", 0).ok());
  }
  auto upd_st = sess->GetPreparedStatementStats("pk_upd");
  ASSERT_TRUE(upd_st.has_value());
  EXPECT_EQ(upd_st->custom_plan_executions, 0u);
  EXPECT_EQ(upd_st->generic_plan_executions, 10u);

  // 2. Steady-state `AUTO-ANALYZE` (10 in-place updates on a 500-row table ->
  //    0% row_count delta, unchanged NDV/MCV) updates stats WITHOUT bumping
  //    `stats_versions_[tid]` or invalidating `pk_sel` / `pk_upd`!
  auto aa_summary = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa_summary.ok()) << aa_summary.status().message();
  EXPECT_EQ(aa_summary.value().tables_analyzed, 1u);
  EXPECT_EQ(db->catalog()->GetTableStatsVersion(tid), ver_after_initial);

  ASSERT_TRUE(sess->Bind("", "pk_sel", {}, {"1"}, {}).ok());
  auto r_post_aa = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r_post_aa.ok()) << r_post_aa.status().message();
  EXPECT_EQ(r_post_aa.value().rows[0][0].GetInt4(), 11);
  EXPECT_EQ(sess->GetPreparedStatementStats("pk_sel")->cache_invalidations, 0u);

  // 3. Large row-count shift (`>= 20%`: inserting 200 rows onto 500 = +40%)
  //    causes `AUTO-ANALYZE` to bump `stats_versions_[tid]`.
  ASSERT_TRUE(
      sess->Execute("INSERT INTO pk_cache_t "
                    "SELECT g, g * 10 FROM generate_series(501, 700) AS g")
          .ok());
  auto aa_big = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa_big.ok()) << aa_big.status().message();
  EXPECT_EQ(aa_big.value().tables_analyzed, 1u);
  EXPECT_GT(db->catalog()->GetTableStatsVersion(tid), ver_after_initial);

  // 4. Explicit manual `ANALYZE` ALWAYS bumps `stats_versions_[tid]`.
  const uint64_t ver_before_manual = db->catalog()->GetTableStatsVersion(tid);
  ASSERT_TRUE(sess->Execute("ANALYZE pk_cache_t").ok());
  EXPECT_GT(db->catalog()->GetTableStatsVersion(tid), ver_before_manual);
}

// =============================================================================
// H6.1: Single-Table OLTP Optimizer Fast-Path Bypass & Safety Guards
// =============================================================================

TEST(Phase6_2Test, H6OptimizerOltpFastPathAndSafetyGuards) {
  TempDirGuard dir("h6_opt_fastpath");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE fast_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE chk_t (id INT PRIMARY KEY, v INT CHECK (v > 0))")
          .ok());

  auto run_opt = [&](std::string_view sql) -> OptimizerStats {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << logical.status().message();

    OptimizerStats stats;
    OptimizerContext ctx;
    ctx.catalog = db->catalog();
    ctx.stats = &stats;
    auto opt = Optimizer::Optimize(std::move(logical).value(), ctx);
    EXPECT_NE(opt, nullptr);
    return stats;
  };

  // 1. Simple single-table PK SELECT, UPDATE, DELETE, and INSERT VALUES MUST
  //    take the OLTP fast path (`rewrite_iterations == 0`).
  {
    auto st_sel = run_opt("SELECT v FROM fast_t WHERE id = 1 + 2");
    EXPECT_EQ(st_sel.rewrite_iterations, 0u);
    EXPECT_TRUE(st_sel.rewrite_converged);

    auto st_upd = run_opt("UPDATE fast_t SET v = 99 WHERE id = 5");
    EXPECT_EQ(st_upd.rewrite_iterations, 0u);

    auto st_del = run_opt("DELETE FROM fast_t WHERE id = 5");
    EXPECT_EQ(st_del.rewrite_iterations, 0u);

    auto st_ins = run_opt("INSERT INTO fast_t VALUES (1, 10)");
    EXPECT_EQ(st_ins.rewrite_iterations, 0u);
  }

  // 2. Safety guards: CHECK constraints, same-column contradictions, `IS NULL`,
  //    `NOT IN`, and joins MUST fall through to the full Stage 2 optimizer
  //    (`rewrite_iterations >= 1`).
  {
    EXPECT_GE(run_opt("SELECT v FROM chk_t WHERE v < 0").rewrite_iterations,
              1u);
    EXPECT_GE(run_opt("SELECT v FROM fast_t WHERE id = 1 AND id = 2")
                  .rewrite_iterations,
              1u);
    EXPECT_GE(run_opt("SELECT v FROM fast_t WHERE id IS NULL").rewrite_iterations,
              1u);
    EXPECT_GE(
        run_opt("SELECT v FROM fast_t WHERE id NOT IN (1, 2)").rewrite_iterations,
        1u);
    EXPECT_GE(
        run_opt("SELECT a.id FROM fast_t a JOIN fast_t b ON a.id = b.id")
            .rewrite_iterations,
        1u);
  }
}

// =============================================================================
// H6.3: Lazy TxnWriteBuffer Spill Stores & Lazy ExecContext Registries
// =============================================================================

TEST(Phase6_2Test, H6LazyTxnWriteBufferAndExecContextRegistries) {
  TempDirGuard dir("h6_lazy_allocs");

  // 1. `TxnWriteBuffer` leaves `spill_stores_configured() == false` on
  //    read-only and small-write transactions, configuring lazily ONLY on first
  //    spill.
  {
    TxnBufferConfig buf_cfg;
    buf_cfg.spill_dir = dir.Path();
    buf_cfg.spill_bytes = 256;

    TxnWriteBuffer buf(/*txn_id=*/42, buf_cfg);
    EXPECT_FALSE(buf.spill_stores_configured());

    // Small write below spill threshold still avoids configuring spill stores.
    ASSERT_TRUE(buf.BufferPut("k1", "v1", WriteIntent::INSERT).ok());
    EXPECT_FALSE(buf.spill_stores_configured());

    // Large write exceeding `spill_bytes` triggers lazy spill config.
    ASSERT_TRUE(
        buf.BufferPut("k2", std::string(512, 'x'), WriteIntent::INSERT).ok());
    EXPECT_TRUE(buf.spill_stores_configured());
    EXPECT_TRUE(buf.HasSpilledData());
  }

  // 2. Simple OLTP physical plan leaves all 4 optional `ExecContext`
  //    registries `nullptr`, while a CTE + subquery plan allocates only what
  //    it needs.
  {
    DbConfig cfg;
    cfg.data_dir = dir.Path();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;

    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession();

    ASSERT_TRUE(
        sess->Execute("CREATE TABLE lazy_t (id INT PRIMARY KEY, v INT)").ok());

    auto build_exec = [&](std::string_view sql) {
      auto parsed = Parser::Parse(sql);
      EXPECT_TRUE(parsed.ok());
      auto bound = Binder::Bind(*parsed.value()[0], *db->catalog());
      EXPECT_TRUE(bound.ok());
      auto logical = Planner::CreateLogicalPlan(*bound.value());
      EXPECT_TRUE(logical.ok());
      OptimizerContext octx;
      octx.catalog = db->catalog();
      auto opt = Optimizer::Optimize(std::move(logical).value(), octx);
      auto phys = PhysicalOptimizer::Optimize(*opt, octx);
      EXPECT_TRUE(phys.ok());
      auto txn = db->txn_manager()->Begin();
      auto exec_res = PipelineBuilder::BuildExecutor(
          *phys.value(), txn.get(), db->catalog(), /*collect_telemetry=*/false);
      EXPECT_TRUE(exec_res.ok());
      (void)db->txn_manager()->Commit(txn.get());
      return std::move(exec_res).value();
    };

    auto olap_free_exec = build_exec("SELECT v FROM lazy_t WHERE id = 1");
    const ExecContext* ctx_simple = olap_free_exec->mutable_exec_ctx();
    ASSERT_NE(ctx_simple, nullptr);
    EXPECT_EQ(ctx_simple->subquery_cache, nullptr);
    EXPECT_EQ(ctx_simple->cte_registry, nullptr);
    EXPECT_EQ(ctx_simple->work_table_registry, nullptr);
    EXPECT_EQ(ctx_simple->runtime_filters, nullptr);

    auto cte_exec = build_exec(
        "WITH c AS MATERIALIZED (SELECT id, v FROM lazy_t) "
        "SELECT id FROM c WHERE v = (SELECT MAX(v) FROM lazy_t)");
    const ExecContext* ctx_cte = cte_exec->mutable_exec_ctx();
    ASSERT_NE(ctx_cte, nullptr);
    EXPECT_NE(ctx_cte->cte_registry, nullptr);
    EXPECT_NE(ctx_cte->subquery_cache, nullptr);
    EXPECT_EQ(ctx_cte->work_table_registry, nullptr);
  }
}

// =============================================================================
// H6.2: Single-Hop Simple Query Fusion & Extended Query Parse Bind Reuse
// =============================================================================

TEST(Phase6_2Test, H6SingleHopSimpleQueryAndExtendedParseBindReuse) {
  TempDirGuard dir("h6_wire_bind");

  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE wire_t (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO wire_t VALUES (1, 10), (2, 20), (3, 30)").ok());

  // 1. Single-statement Simple Query `SELECT` completes in 1 fused step
  //    (`is_streaming == true`, `first_batch.finished == true`,
  //    `has_more_statements == false`).
  {
    auto step = sess->ExecuteSimpleQueryFirstStep(
        "SELECT id, v FROM wire_t WHERE id = 2");
    ASSERT_TRUE(step.ok()) << step.status().message();
    EXPECT_TRUE(step.value().is_streaming);
    EXPECT_TRUE(step.value().first_batch.finished);
    EXPECT_FALSE(step.value().has_more_statements);
    EXPECT_FALSE(step.value().first_batch.wire_bytes.empty());
  }

  // 2. Single-statement Simple Query DML completes in 1 fused step
  //    (`is_streaming == false`, `has_more_statements == false`).
  {
    auto step = sess->ExecuteSimpleQueryFirstStep(
        "UPDATE wire_t SET v = 25 WHERE id = 2");
    ASSERT_TRUE(step.ok()) << step.status().message();
    EXPECT_FALSE(step.value().is_streaming);
    EXPECT_FALSE(step.value().has_more_statements);
    EXPECT_EQ(step.value().non_streaming_result.rows_affected, 1u);
  }

  // 3. Multi-statement script reports `has_more_statements == true` on stmt #1
  //    and `has_more_statements == false` on the final statement (0 EOF hop).
  {
    auto first = sess->ExecuteSimpleQueryFirstStep(
        "SELECT v FROM wire_t WHERE id = 1; SELECT v FROM wire_t WHERE id = 2");
    ASSERT_TRUE(first.ok()) << first.status().message();
    EXPECT_TRUE(first.value().is_streaming);
    EXPECT_TRUE(first.value().first_batch.finished);
    EXPECT_TRUE(first.value().has_more_statements);

    auto second = sess->StartNextSimpleStatement();
    ASSERT_TRUE(second.ok()) << second.status().message();
    EXPECT_TRUE(second.value().is_streaming);
    EXPECT_FALSE(second.value().has_more_statements);

    auto second_batch = sess->FetchNextSimpleWireBatch();
    ASSERT_TRUE(second_batch.ok()) << second_batch.status().message();
    EXPECT_TRUE(second_batch.value().finished);
  }

  // 4. Immediate error in streaming statement #1 returns error status cleanly
  //    before any `RowDescription` is emitted.
  {
    auto err_step = sess->ExecuteSimpleQueryFirstStep("SELECT 1 / 0");
    ASSERT_FALSE(err_step.ok());
    EXPECT_EQ(err_step.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 5. Extended Query `Parse` bind reuse: run #1 reuses `CachedParseBind`
  //    (`parse_bind_reuses == 1`) with zero double bind; DDL / `search_path`
  //    change between `Parse` and `Execute` discards stale `CachedParseBind`
  //    cleanly (`parse_bind_reuses == 0`).
  {
    ASSERT_TRUE(
        sess->Parse("reuse_pk", "SELECT v FROM wire_t WHERE id = $1", {}).ok());
    ASSERT_TRUE(sess->Bind("", "reuse_pk", {}, {"2"}, {}).ok());
    auto r = sess->ExecutePortal("", 0);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(r.value().rows.size(), 1u);
    EXPECT_EQ(r.value().rows[0][0].GetInt4(), 25);

    auto st = sess->GetPreparedStatementStats("reuse_pk");
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->parse_bind_reuses, 1u);
    EXPECT_EQ(st->generic_plan_executions, 1u);
    EXPECT_EQ(st->custom_plan_executions, 0u);

    // DDL between `Parse` and `Execute` invalidates stale `CachedParseBind`.
    ASSERT_TRUE(
        sess->Parse("stale_bind", "SELECT v FROM wire_t WHERE id = $1", {})
            .ok());
    ASSERT_TRUE(sess->Execute("CREATE INDEX idx_wire_v ON wire_t (v)").ok());
    ASSERT_TRUE(sess->Bind("", "stale_bind", {}, {"3"}, {}).ok());
    auto r2 = sess->ExecutePortal("", 0);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    EXPECT_EQ(r2.value().rows[0][0].GetInt4(), 30);

    auto st2 = sess->GetPreparedStatementStats("stale_bind");
    ASSERT_TRUE(st2.has_value());
    EXPECT_EQ(st2->parse_bind_reuses, 0u);
  }
}

}  // namespace
}  // namespace rocksql
