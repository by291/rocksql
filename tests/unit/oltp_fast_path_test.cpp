// =============================================================================
// tests/unit/oltp_fast_path_test.cpp — Phase 6.2 OLTP Fast-Path & Cost/Cache Tests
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
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "runtime/data_chunk.hpp"
#include "execution/expression_executor.hpp"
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
#include "optimizer/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"
#include "storage/row_codec.hpp"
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

TEST(OltpFastPathTest, H5IndexScanStaticParallelGateAndDirectGet) {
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
    PhysicalIndexScanSpec spec;
    spec.index = std::move(idx);
    spec.is_covering = covering;
    spec.ranges.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      PhysicalIndexScanRange r;
      r.is_point_lookup = true;
      r.eq_prefix_exprs.push_back(std::make_unique<PhysicalConstantExpr>(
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

    PhysicalIndexScanSpec range_spec;
    PhysicalIndexScanRange rng;
    rng.is_point_lookup = false;
    rng.range_low = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)), true};
    rng.range_high = PhysicalIndexKeyBound{
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(200)), true};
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

TEST(OltpFastPathTest, H5PkRangeCostAndParallelParity) {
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

  PhysicalIndexScanSpec phys_pt_spec;
  PhysicalIndexScanRange phys_pt_rng;
  phys_pt_rng.is_point_lookup = true;
  phys_pt_rng.eq_prefix_exprs.push_back(
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));
  phys_pt_spec.ranges.push_back(std::move(phys_pt_rng));

  PhysicalIndexScanSpec phys_rng_spec;
  PhysicalIndexScanRange phys_range_r;
  phys_range_r.is_point_lookup = false;
  phys_range_r.range_low = PhysicalIndexKeyBound{
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)), true};
  phys_rng_spec.ranges.push_back(std::move(phys_range_r));

  PhysicalIndexScanNode phys_pt(dummy_tbl, phys_pt_spec.Clone(), {0}, {});
  PhysicalIndexScanNode phys_rng(dummy_tbl, phys_rng_spec.Clone(), {0}, {});
  PhysicalIndexScanNode phys_ord(dummy_tbl, phys_rng_spec.Clone(), {0}, {});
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

TEST(OltpFastPathTest, H5RuntimeFilterProbeRowGate) {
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

TEST(OltpFastPathTest, H5UniquePkInstantPlanCacheAndSmartAutoAnalyze) {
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
    ASSERT_TRUE(sess->BindText("", "pk_sel", {std::to_string(i)}).ok());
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
    ASSERT_TRUE(sess->BindText("", "pk_upd", {std::to_string(i), std::to_string(i * 10 + 1)})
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

  ASSERT_TRUE(sess->BindText("", "pk_sel", {"1"}).ok());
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
  const uint64_t ver_after_manual = db->catalog()->GetTableStatsVersion(tid);
  EXPECT_GT(ver_after_manual, ver_before_manual);

  // 5. Cumulative drift regression (`versioned_stats_by_table_id_` baseline):
  //    Two consecutive +12% increments (`700 -> 785 -> 870`, +24.3% cumulative
  //    from the versioned baseline 700) keep `stats_version` stable on run #1
  //    (`+12.1% < 20%`) and bump `stats_version` on run #2 (`+24.3% >= 20%`).
  ASSERT_TRUE(
      sess->Execute("INSERT INTO pk_cache_t "
                    "SELECT g, g * 10 FROM generate_series(701, 785) AS g")
          .ok());
  auto aa_inc1 = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa_inc1.ok()) << aa_inc1.status().message();
  EXPECT_EQ(aa_inc1.value().tables_analyzed, 1u);
  EXPECT_EQ(db->catalog()->GetTableStatsVersion(tid), ver_after_manual);

  ASSERT_TRUE(
      sess->Execute("INSERT INTO pk_cache_t "
                    "SELECT g, g * 10 FROM generate_series(786, 870) AS g")
          .ok());
  auto aa_inc2 = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa_inc2.ok()) << aa_inc2.status().message();
  EXPECT_EQ(aa_inc2.value().tables_analyzed, 1u);
  EXPECT_GT(db->catalog()->GetTableStatsVersion(tid), ver_after_manual);
}

// =============================================================================
// H6.1: Single-Table OLTP Optimizer Fast-Path Bypass & Safety Guards
// =============================================================================

TEST(OltpFastPathTest, H6OptimizerOltpFastPathAndSafetyGuards) {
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

  auto run_opt = [&](std::string_view sql)
      -> std::pair<OptimizerStats, std::unique_ptr<LogicalPlanNode>> {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok()) << parsed.status().message();
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    EXPECT_TRUE(bound.ok()) << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << logical.status().message();

    OptimizerStats stats;
    OptimizerContext ctx;
    ctx.catalog = db->catalog()->View();
    ctx.stats = &stats;
    auto opt = Optimizer::Optimize(std::move(logical).value(), ctx);
    EXPECT_NE(opt, nullptr);
    return {stats, std::move(opt)};
  };

  auto has_empty_values = [](const LogicalPlanNode* node) -> bool {
    return node != nullptr &&
           AnyLogicalPlanNode(*node, [](const LogicalPlanNode& n) {
             return n.kind == LogicalPlanKind::VALUES &&
                    static_cast<const LogicalValues&>(n).rows.empty();
           });
  };

  // 1. Simple single-table PK SELECT, UPDATE, DELETE, and INSERT VALUES MUST
  //    converge in a single feature-gated dirty-flag iteration (`== 1`) with
  //    zero false-positive mutations.
  {
    auto [st_sel, p_sel] = run_opt("SELECT v FROM fast_t WHERE id = 1 + 2");
    EXPECT_EQ(st_sel.rewrite_iterations, 1u);
    EXPECT_TRUE(st_sel.rewrite_converged);

    auto [st_upd, p_upd] = run_opt("UPDATE fast_t SET v = 99 WHERE id = 5");
    EXPECT_EQ(st_upd.rewrite_iterations, 1u);
    EXPECT_TRUE(st_upd.rewrite_converged);

    auto [st_del, p_del] = run_opt("DELETE FROM fast_t WHERE id = 5");
    EXPECT_EQ(st_del.rewrite_iterations, 1u);
    EXPECT_TRUE(st_del.rewrite_converged);

    auto [st_ins, p_ins] = run_opt("INSERT INTO fast_t VALUES (1, 10)");
    EXPECT_EQ(st_ins.rewrite_iterations, 1u);
    EXPECT_TRUE(st_ins.rewrite_converged);
  }

  // 2. Safety invariants: CHECK contradictions, same-column contradictions,
  //    PK `IS NULL`, `NOT IN`, and joins all run cleanly through the unified
  //    feature-gated Stage 2 loop and produce the expected optimized plans.
  {
    auto [st_chk, p_chk] = run_opt("SELECT v FROM chk_t WHERE v < 0");
    EXPECT_GE(st_chk.rewrite_iterations, 1u);
    EXPECT_TRUE(st_chk.rewrite_converged);
    EXPECT_TRUE(has_empty_values(p_chk.get()));

    auto [st_contra, p_contra] =
        run_opt("SELECT v FROM fast_t WHERE id = 1 AND id = 2");
    EXPECT_GE(st_contra.rewrite_iterations, 1u);
    EXPECT_TRUE(st_contra.rewrite_converged);
    EXPECT_TRUE(has_empty_values(p_contra.get()));

    auto [st_null, p_null] = run_opt("SELECT v FROM fast_t WHERE id IS NULL");
    EXPECT_GE(st_null.rewrite_iterations, 1u);
    EXPECT_TRUE(st_null.rewrite_converged);
    EXPECT_TRUE(has_empty_values(p_null.get()));

    auto [st_notin, p_notin] =
        run_opt("SELECT v FROM fast_t WHERE id NOT IN (1, 2)");
    EXPECT_GE(st_notin.rewrite_iterations, 1u);
    EXPECT_TRUE(st_notin.rewrite_converged);

    auto [st_join, p_join] =
        run_opt("SELECT a.id FROM fast_t a JOIN fast_t b ON a.id = b.id");
    EXPECT_GE(st_join.rewrite_iterations, 1u);
    EXPECT_TRUE(st_join.rewrite_converged);
  }
}

// =============================================================================
// H6.3: Lazy TxnWriteBuffer Spill Stores & Lazy ExecContext Registries
// =============================================================================

TEST(OltpFastPathTest, H6LazyTxnWriteBufferAndExecContextRegistries) {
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
      auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
      EXPECT_TRUE(bound.ok());
      auto logical = Planner::CreateLogicalPlan(*bound.value());
      EXPECT_TRUE(logical.ok());
      OptimizerContext octx;
      octx.catalog = db->catalog()->View();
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
    EXPECT_EQ(ctx_simple->state.subquery_cache, nullptr);
    EXPECT_EQ(ctx_simple->state.cte_registry, nullptr);
    EXPECT_EQ(ctx_simple->state.work_table_registry, nullptr);
    EXPECT_EQ(ctx_simple->state.runtime_filters, nullptr);

    auto cte_exec = build_exec(
        "WITH c AS MATERIALIZED (SELECT id, v FROM lazy_t) "
        "SELECT id FROM c WHERE v = (SELECT MAX(v) FROM lazy_t)");
    const ExecContext* ctx_cte = cte_exec->mutable_exec_ctx();
    ASSERT_NE(ctx_cte, nullptr);
    EXPECT_NE(ctx_cte->state.cte_registry, nullptr);
    EXPECT_NE(ctx_cte->state.subquery_cache, nullptr);
    EXPECT_EQ(ctx_cte->state.work_table_registry, nullptr);
  }
}

// =============================================================================
// H6.2: Single-Hop Simple Query Fusion & Extended Query Parse Bind Reuse
// =============================================================================

TEST(OltpFastPathTest, H6SingleHopSimpleQueryAndExtendedParseBindReuse) {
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
    wire_detail::PgWireBatchSink sink;
    auto step = sess->ExecuteSimpleQueryFirstStep(
        "SELECT id, v FROM wire_t WHERE id = 2", sink);
    ASSERT_TRUE(step.ok()) << step.status().message();
    EXPECT_TRUE(step.value().is_streaming);
    EXPECT_TRUE(step.value().first_batch.finished);
    EXPECT_FALSE(step.value().has_more_statements);
    EXPECT_FALSE(sink.TakeWireBytes().empty());
  }

  // 2. Single-statement Simple Query DML completes in 1 fused step
  //    (`is_streaming == false`, `has_more_statements == false`).
  {
    wire_detail::PgWireBatchSink sink;
    auto step = sess->ExecuteSimpleQueryFirstStep(
        "UPDATE wire_t SET v = 25 WHERE id = 2", sink);
    ASSERT_TRUE(step.ok()) << step.status().message();
    EXPECT_FALSE(step.value().is_streaming);
    EXPECT_FALSE(step.value().has_more_statements);
    EXPECT_EQ(step.value().non_streaming_result.rows_affected, 1u);
  }

  // 3. Multi-statement script reports `has_more_statements == true` on stmt #1
  //    and `has_more_statements == false` on the final statement (0 EOF hop).
  {
    wire_detail::PgWireBatchSink first_sink;
    auto first = sess->ExecuteSimpleQueryFirstStep(
        "SELECT v FROM wire_t WHERE id = 1; SELECT v FROM wire_t WHERE id = 2",
        first_sink);
    ASSERT_TRUE(first.ok()) << first.status().message();
    EXPECT_TRUE(first.value().is_streaming);
    EXPECT_TRUE(first.value().first_batch.finished);
    EXPECT_TRUE(first.value().has_more_statements);

    auto second = sess->StartNextSimpleStatement();
    ASSERT_TRUE(second.ok()) << second.status().message();
    EXPECT_TRUE(second.value().is_streaming);
    EXPECT_FALSE(second.value().has_more_statements);

    wire_detail::PgWireBatchSink second_sink;
    auto second_batch = sess->FetchNextSimpleBatch(second_sink);
    ASSERT_TRUE(second_batch.ok()) << second_batch.status().message();
    EXPECT_TRUE(second_batch.value().finished);
    EXPECT_FALSE(second_sink.TakeWireBytes().empty());
  }

  // 4. Immediate error in streaming statement #1 returns error status cleanly
  //    before any `RowDescription` is emitted.
  {
    wire_detail::PgWireBatchSink err_sink;
    auto err_step = sess->ExecuteSimpleQueryFirstStep("SELECT 1 / 0", err_sink);
    ASSERT_FALSE(err_step.ok());
    EXPECT_EQ(err_step.status().sql_state(), SqlState::DIVISION_BY_ZERO);
    EXPECT_TRUE(err_sink.TakeWireBytes().empty());
  }

  // 5. Extended Query `Parse` bind reuse: run #1 reuses `CachedParseBind`
  //    (`parse_bind_reuses == 1`) with zero double bind; DDL / `search_path`
  //    change between `Parse` and `Execute` discards stale `CachedParseBind`
  //    cleanly (`parse_bind_reuses == 0`).
  {
    ASSERT_TRUE(
        sess->Parse("reuse_pk", "SELECT v FROM wire_t WHERE id = $1", {}).ok());
    ASSERT_TRUE(sess->BindText("", "reuse_pk", {"2"}).ok());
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
    ASSERT_TRUE(sess->BindText("", "stale_bind", {"3"}).ok());
    auto r2 = sess->ExecutePortal("", 0);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    EXPECT_EQ(r2.value().rows[0][0].GetInt4(), 30);

    auto st2 = sess->GetPreparedStatementStats("stale_bind");
    ASSERT_TRUE(st2.has_value());
    EXPECT_EQ(st2->parse_bind_reuses, 0u);
  }
}

// -----------------------------------------------------------------------------
// H6.4: Adaptive Small-Capacity DataChunk & Lazy ExpressionState Sizing
// -----------------------------------------------------------------------------
TEST(OltpFastPathTest, H6AdaptiveSmallDataChunkAndExpressionState) {
  TempDirGuard dir("h6_adapt_chunk");
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE adapt_t (id INT PRIMARY KEY, v INT, pad TEXT)")
          .ok());
  for (int i = 1; i <= 50; ++i) {
    ASSERT_TRUE(
        sess->Execute("INSERT INTO adapt_t VALUES (" + std::to_string(i) +
                      ", " + std::to_string(i * 10) + ", 'row_" +
                      std::to_string(i) + "')")
            .ok());
  }

  auto build_phys = [&](const std::string& sql)
      -> std::unique_ptr<PhysicalPlanNode> {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok());
    EXPECT_FALSE(parsed.value().empty());
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    EXPECT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok());
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto opt = Optimizer::Optimize(std::move(logical.value()), octx);
    EXPECT_NE(opt, nullptr);
    auto phys = PhysicalOptimizer::Optimize(*opt, octx);
    EXPECT_TRUE(phys.ok());
    return std::move(phys).value();
  };

  auto find_seq = [](const PhysicalPlanNode* root) -> const PhysicalSeqScanNode* {
    const PhysicalSeqScanNode* found = nullptr;
    std::function<void(const PhysicalPlanNode*)> dfs =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr || found != nullptr) {
            return;
          }
          if (n->kind == PhysicalPlanKind::SEQ_SCAN) {
            found = static_cast<const PhysicalSeqScanNode*>(n);
            return;
          }
          for (const auto& ch : n->children) {
            dfs(ch.get());
          }
        };
    dfs(root);
    return found;
  };

  // 1. 1-row PK IndexScan streams with adaptive `capacity() == 1` (no 1024
  //    allocation) and exact result value.
  {
    auto plan = build_phys("SELECT v, pad FROM adapt_t WHERE id = 7");
    ASSERT_NE(plan, nullptr);
    auto txn = db->txn_manager()->Begin();
    ExecContext ectx;
    ectx.services.catalog = db->catalog();
    auto exec_res = PipelineBuilder::BuildExecutor(
        *plan, txn.get(), db->catalog(), /*collect_telemetry=*/false, &ectx);
    ASSERT_TRUE(exec_res.ok());
    auto exec = std::move(exec_res).value();
    ASSERT_TRUE(exec->ExecuteDependencies().ok());

    DataChunk out;
    auto pull = exec->PullNextChunk(&out);
    ASSERT_TRUE(pull.ok());
    EXPECT_EQ(pull.value(), SourceResult::HAVE_MORE_OUTPUT);
    EXPECT_EQ(out.size(), 1u);
    EXPECT_EQ(out.capacity(), 1u);
    EXPECT_EQ(out.data(0).GetValue(0).GetInt4(), 70);
    EXPECT_EQ(out.data(1).GetValue(0).GetText(), "row_7");

    auto eof = exec->PullNextChunk(&out);
    ASSERT_TRUE(eof.ok());
    EXPECT_EQ(eof.value(), SourceResult::FINISHED);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }

  // 2. Single-row `VALUES` (`SELECT 42, 'ok'`) streams with `capacity() == 1`.
  {
    auto plan = build_phys("SELECT 42, 'ok'");
    ASSERT_NE(plan, nullptr);
    auto txn = db->txn_manager()->Begin();
    ExecContext ectx;
    ectx.services.catalog = db->catalog();
    auto exec_res = PipelineBuilder::BuildExecutor(
        *plan, txn.get(), db->catalog(), /*collect_telemetry=*/false, &ectx);
    ASSERT_TRUE(exec_res.ok());
    auto exec = std::move(exec_res).value();
    ASSERT_TRUE(exec->ExecuteDependencies().ok());

    DataChunk out;
    auto pull = exec->PullNextChunk(&out);
    ASSERT_TRUE(pull.ok());
    EXPECT_EQ(out.size(), 1u);
    EXPECT_EQ(out.capacity(), 1u);
    EXPECT_EQ(out.data(0).GetValue(0).GetInt4(), 42);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }

  // 3. Unfiltered small `LIMIT 5 OFFSET 2` stamps `max_batch_rows = 7` on
  //    `PhysicalSeqScanNode` and streams with `capacity() == 7` (`<= 16`).
  {
    auto plan = build_phys("SELECT id, v FROM adapt_t LIMIT 5 OFFSET 2");
    ASSERT_NE(plan, nullptr);
    const PhysicalSeqScanNode* seq = find_seq(plan.get());
    ASSERT_NE(seq, nullptr);
    EXPECT_EQ(seq->max_batch_rows, 7u);

    auto txn = db->txn_manager()->Begin();
    ExecContext ectx;
    ectx.services.catalog = db->catalog();
    auto exec_res = PipelineBuilder::BuildExecutor(
        *plan, txn.get(), db->catalog(), /*collect_telemetry=*/false, &ectx);
    ASSERT_TRUE(exec_res.ok());
    auto exec = std::move(exec_res).value();
    ASSERT_TRUE(exec->ExecuteDependencies().ok());

    DataChunk out;
    auto pull = exec->PullNextChunk(&out);
    ASSERT_TRUE(pull.ok());
    EXPECT_EQ(out.size(), 5u);
    EXPECT_EQ(out.capacity(), 7u);
    EXPECT_EQ(out.data(0).GetValue(0).GetInt4(), 3);
    EXPECT_EQ(out.data(0).GetValue(4).GetInt4(), 7);
    ASSERT_TRUE(db->txn_manager()->Commit(txn.get()).ok());
  }

  // 4. Filtered `LIMIT 5` does NOT stamp `max_batch_rows` onto `SeqScan`,
  //    keeping full 1024-row batches for selective scans.
  {
    auto plan =
        build_phys("SELECT id, v FROM adapt_t WHERE v > 200 LIMIT 5");
    ASSERT_NE(plan, nullptr);
    const PhysicalSeqScanNode* seq = find_seq(plan.get());
    ASSERT_NE(seq, nullptr);
    EXPECT_EQ(seq->max_batch_rows, 0u);
  }

  // 5. Lazy `ExpressionState` buffers grow seamlessly from 1-row OLTP chunks
  //    to multi-row chunks when reusing the same `ExpressionExecutor`.
  {
    auto make_col = []() {
      return std::make_unique<PhysicalColumnRefExpr>(uint32_t{0},
                                                     LogicalType{TypeId::INT4});
    };
    auto add = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, LogicalType{TypeId::INT4}, make_col(),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));
    auto gt = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GT, LogicalType{TypeId::BOOLEAN}, std::move(add),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(10)));
    auto eq = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN}, make_col(),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(2)));
    auto or_expr = std::make_unique<PhysicalBoolExpr>(
        BoolOp::OR, std::move(gt), std::move(eq));

    ExpressionExecutor exec;
    exec.AddExpression(*or_expr);

    const std::vector<LogicalType> int4_schema{LogicalType{TypeId::INT4}};

    // First chunk: 1 row (cap = 1).
    DataChunk small_chunk;
    small_chunk.Initialize(int4_schema, 1);
    small_chunk.data(0).SetValue(0, Value::MakeInt4(2));
    small_chunk.SetCardinality(1);
    SelectionVector sel;
    auto sel1 = exec.Select(small_chunk, &sel);
    ASSERT_TRUE(sel1.ok());
    EXPECT_EQ(sel1.value(), 1u);

    // Second chunk: 32 rows (cap = 32) on the SAME `ExpressionExecutor`.
    DataChunk big_chunk;
    big_chunk.Initialize(int4_schema, 32);
    for (int i = 0; i < 32; ++i) {
      big_chunk.data(0).SetValue(static_cast<size_t>(i), Value::MakeInt4(i));
    }
    big_chunk.SetCardinality(32);
    auto sel2 = exec.Select(big_chunk, &sel);
    ASSERT_TRUE(sel2.ok());
    // Matches `i == 2` plus `i in [10..31]` (22 rows) = 23 rows.
    EXPECT_EQ(sel2.value(), 23u);
  }
}

// -----------------------------------------------------------------------------
// H6.5a & H6.5b: Column-Pruned DELETE, RowCodec::LiveRowBuilder Parity &
//                Low-Boxing Streaming UPDATE
// -----------------------------------------------------------------------------
TEST(OltpFastPathTest, H6ColumnPrunedDeleteAndLowBoxingUpdate) {
  // 1. Byte-for-byte parity between `RowCodec::LiveRowBuilder` and
  //    `RowCodec::EncodeLiveRow` across all scalar + composite types + NULLs.
  {
    PgUuid u{};
    for (size_t i = 0; i < 16; ++i) {
      u.bytes[i] = static_cast<uint8_t>(i * 11 + 3);
    }
    PgInterval iv{14, 5, 123456789LL};
    const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
    const Value arr_val = Value::MakeArray(
        arr_type, {Value::MakeInt4(10), Value::Null(LogicalType{TypeId::INT4}),
                   Value::MakeInt4(30)});
    const std::vector<Value> row = {
        Value::MakeBool(true),
        Value::MakeInt4(-42),
        Value::MakeInt8(9876543210123LL),
        Value::MakeFloat8(3.1415926535),
        Value::MakeText("hello_world_zero_copy"),
        Value::MakeNumeric(Int128{123456789}, 12, 2),
        Value::MakeDate(19500),
        Value::MakeTimestamp(1700000000123456LL),
        Value::MakeTimestampTz(1700000000654321LL),
        Value::MakeInterval(iv),
        Value::MakeUuid(u),
        Value::MakeBytea(std::string("\x00\x01\xfe\xff", 4)),
        Value::ParseFromText(TypeId::JSONB, "{\"a\":1}").value(),
        arr_val,
        Value::Null(LogicalType{TypeId::TEXT}),
        Value::Null(LogicalType{TypeId::INT4}),
    };

    const std::string expected = RowCodec::EncodeLiveRow(/*schema_version=*/7, row);

    std::string built;
    RowCodec::LiveRowBuilder b;
    b.Begin(/*schema_version=*/7, static_cast<uint16_t>(row.size()), &built);
    b.AppendBool(true);
    b.AppendInt4(-42);
    b.AppendInt8(9876543210123LL);
    b.AppendFloat8(3.1415926535);
    b.AppendRawBytes("hello_world_zero_copy");
    b.AppendNumeric(Int128{123456789});
    b.AppendDate(19500);
    b.AppendTimestamp(1700000000123456LL);
    b.AppendTimestampTz(1700000000654321LL);
    b.AppendInterval(iv);
    b.AppendUuid(u);
    b.AppendRawBytes(std::string_view("\x00\x01\xfe\xff", 4));
    b.AppendRawBytes(row[12].GetJsonb());
    b.AppendCompositeValue(arr_val);
    b.AppendNull();
    b.AppendNull();
    b.Finish();

    EXPECT_EQ(built, expected);
  }

  TempDirGuard dir("h6_dml_fast");
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  // Build a wide 60-column table (`id` + 59 payload columns).
  std::string create_sql = "CREATE TABLE wide_t (id INT PRIMARY KEY, "
                           "c1 INT NOT NULL, c2 INT, c3 TEXT";
  for (int i = 4; i <= 59; ++i) {
    create_sql += ", c" + std::to_string(i) +
                  ((i % 2 == 0) ? " INT" : " TEXT");
  }
  create_sql += ")";
  ASSERT_TRUE(sess->Execute(create_sql).ok());

  for (int id = 1; id <= 10; ++id) {
    std::string ins = "INSERT INTO wide_t VALUES (" + std::to_string(id) + ", " +
                      std::to_string(id * 10) + ", " + std::to_string(id * 100) +
                      ", 'txt_" + std::to_string(id) + "'";
    for (int i = 4; i <= 59; ++i) {
      if (i % 2 == 0) {
        ins += ", " + std::to_string(id * 1000 + i);
      } else {
        ins += ", 'pad_" + std::to_string(id) + "_" + std::to_string(i) + "'";
      }
    }
    ins += ")";
    ASSERT_TRUE(sess->Execute(ins).ok());
  }

  auto build_phys = [&](const std::string& sql)
      -> std::unique_ptr<PhysicalPlanNode> {
    auto parsed = Parser::Parse(sql);
    EXPECT_TRUE(parsed.ok());
    auto bound = Binder::Bind(*parsed.value()[0], db->catalog()->View());
    EXPECT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok());
    OptimizerContext octx;
    octx.catalog = db->catalog()->View();
    auto opt = Optimizer::Optimize(std::move(logical.value()), octx);
    EXPECT_NE(opt, nullptr);
    auto phys = PhysicalOptimizer::Optimize(*opt, octx);
    EXPECT_TRUE(phys.ok());
    return std::move(phys).value();
  };

  auto scan_proj_width = [](const PhysicalPlanNode* root) -> size_t {
    size_t width = 9999;
    std::function<void(const PhysicalPlanNode*)> dfs =
        [&](const PhysicalPlanNode* n) {
          if (n == nullptr) {
            return;
          }
          if (n->kind == PhysicalPlanKind::INDEX_SCAN) {
            width = static_cast<const PhysicalIndexScanNode*>(n)
                        ->projected_col_indices.size();
            return;
          }
          if (n->kind == PhysicalPlanKind::SEQ_SCAN) {
            width = static_cast<const PhysicalSeqScanNode*>(n)
                        ->projected_col_indices.size();
            return;
          }
          for (const auto& ch : n->children) {
            dfs(ch.get());
          }
        };
    dfs(root);
    return width;
  };

  // 2. Plain single-table `DELETE` on 60-column table prunes scan to ONLY PK
  //    (1 column instead of 60)!
  {
    auto plan = build_phys("DELETE FROM wide_t WHERE id = 1");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(scan_proj_width(plan.get()), 1u);

    auto del_res = sess->Execute("DELETE FROM wide_t WHERE id = 1");
    ASSERT_TRUE(del_res.ok()) << del_res.status().message();
    EXPECT_EQ(del_res.value()[0].rows_affected, 1u);

    auto chk = sess->Execute("SELECT COUNT(*) FROM wide_t WHERE id = 1");
    ASSERT_TRUE(chk.ok());
    EXPECT_EQ(chk.value()[0].rows[0][0].GetInt8(), 0);
  }

  // 3. Low-boxing streaming `UPDATE` (no secondary index yet) preserves all 59
  //    untouched columns and rejects `NOT NULL` violation with `23502`.
  {
    auto upd = sess->Execute(
        "UPDATE wide_t SET c1 = c1 + 5, c3 = 'updated_2' WHERE id = 2");
    ASSERT_TRUE(upd.ok()) << upd.status().message();
    EXPECT_EQ(upd.value()[0].rows_affected, 1u);

    auto chk = sess->Execute(
        "SELECT c1, c2, c3, c58, c59 FROM wide_t WHERE id = 2");
    ASSERT_TRUE(chk.ok());
    ASSERT_EQ(chk.value()[0].rows.size(), 1u);
    EXPECT_EQ(chk.value()[0].rows[0][0].GetInt4(), 25);
    EXPECT_EQ(chk.value()[0].rows[0][1].GetInt4(), 200);
    EXPECT_EQ(chk.value()[0].rows[0][2].GetText(), "updated_2");
    EXPECT_EQ(chk.value()[0].rows[0][3].GetInt4(), 2058);
    EXPECT_EQ(chk.value()[0].rows[0][4].GetText(), "pad_2_59");

    auto nn_err = sess->Execute("UPDATE wide_t SET c1 = NULL WHERE id = 2");
    ASSERT_FALSE(nn_err.ok());
    EXPECT_EQ(nn_err.status().sql_state(), SqlState::NOT_NULL_VIOLATION);
  }

  // 4. Add secondary index on `c2`: `DELETE` projects `{id, c2}` (2 columns),
  //    `UPDATE` updates the secondary index cleanly, and `DELETE ... RETURNING`
  //    retains requested `RETURNING` columns.
  ASSERT_TRUE(sess->Execute("CREATE INDEX idx_wide_c2 ON wide_t (c2)").ok());
  {
    auto plan = build_phys("DELETE FROM wide_t WHERE id = 3");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(scan_proj_width(plan.get()), 2u);

    auto upd = sess->Execute("UPDATE wide_t SET c2 = 9999 WHERE id = 3");
    ASSERT_TRUE(upd.ok()) << upd.status().message();

    auto idx_chk = sess->Execute("SELECT id FROM wide_t WHERE c2 = 9999");
    ASSERT_TRUE(idx_chk.ok());
    ASSERT_EQ(idx_chk.value()[0].rows.size(), 1u);
    EXPECT_EQ(idx_chk.value()[0].rows[0][0].GetInt4(), 3);

    auto ret_plan =
        build_phys("DELETE FROM wide_t WHERE id = 3 RETURNING id, c59");
    ASSERT_NE(ret_plan, nullptr);
    EXPECT_EQ(scan_proj_width(ret_plan.get()), 3u);

    auto del_ret =
        sess->Execute("DELETE FROM wide_t WHERE id = 3 RETURNING id, c59");
    ASSERT_TRUE(del_ret.ok()) << del_ret.status().message();
    ASSERT_EQ(del_ret.value()[0].rows.size(), 1u);
    EXPECT_EQ(del_ret.value()[0].rows[0][0].GetInt4(), 3);
    EXPECT_EQ(del_ret.value()[0].rows[0][1].GetText(), "pad_3_59");

    // Verify secondary index tombstone removed `c2 = 9999`.
    auto after_del = sess->Execute("SELECT id FROM wide_t WHERE c2 = 9999");
    ASSERT_TRUE(after_del.ok());
    EXPECT_TRUE(after_del.value()[0].rows.empty());
  }

  // 5. Incoming FK enforcement still fires under pruned `DELETE`.
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE fk_child (cid INT PRIMARY KEY, "
                    "pid INT REFERENCES wide_t(id))")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO fk_child VALUES (100, 4)").ok());
  {
    auto fk_err = sess->Execute("DELETE FROM wide_t WHERE id = 4");
    ASSERT_FALSE(fk_err.ok());
    EXPECT_EQ(fk_err.status().sql_state(), SqlState::FOREIGN_KEY_VIOLATION);

    // Unreferenced row deletes cleanly.
    auto ok_del = sess->Execute("DELETE FROM wide_t WHERE id = 5");
    ASSERT_TRUE(ok_del.ok()) << ok_del.status().message();
    EXPECT_EQ(ok_del.value()[0].rows_affected, 1u);
  }
}

// -----------------------------------------------------------------------------
// H6.5c: PhysicalSeqScan Contiguous Byte Arena & Inline Zero-Copy Late-Mat
// -----------------------------------------------------------------------------
TEST(OltpFastPathTest, H6SeqScanContiguousArenaLateMaterialization) {
  TempDirGuard dir("h6_seq_arena");
  DbConfig cfg;
  cfg.data_dir = dir.Path();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.parallel_query_threads = 4;
  cfg.max_parallel_workers_per_gather = 4;
  cfg.txn_buffer_spill_bytes = 4096;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE wide_scan ("
                    "  id INT PRIMARY KEY,"
                    "  k INT NOT NULL,"
                    "  payload TEXT NOT NULL,"
                    "  extra TEXT"
                    ")")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE probe_dim (k INT PRIMARY KEY)").ok());

  // Populate 2,500 rows (> 2 full 1024-row batches) with wide payloads.
  ASSERT_TRUE(
      sess->Execute("INSERT INTO wide_scan "
                    "SELECT g, g % 100, repeat('x', 80) || '_' || g::TEXT, "
                    "       CASE WHEN g % 7 = 0 THEN NULL ELSE 'e_' || g::TEXT END "
                    "FROM generate_series(1, 2500) g")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO probe_dim VALUES (0), (50)").ok());

  const std::string filter_sql =
      "SELECT COUNT(*), SUM(length(payload)), COUNT(extra) "
      "FROM wide_scan WHERE k = 0";

  // 1. Sequential Path A (pushed filter + deferred late `payload`/`extra`).
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  auto seq_res = sess->Execute(filter_sql);
  ASSERT_TRUE(seq_res.ok()) << seq_res.status().message();
  ASSERT_EQ(seq_res.value()[0].rows.size(), 1u);
  const int64_t expected_cnt = seq_res.value()[0].rows[0][0].GetInt8();
  const int64_t expected_len_sum = seq_res.value()[0].rows[0][1].GetInt8();
  const int64_t expected_nonnull_extra =
      seq_res.value()[0].rows[0][2].GetInt8();
  EXPECT_EQ(expected_cnt, 25);

  // 2. Parallel Path A (`max_parallel_workers_per_gather = 4`, Mode A / Mode B).
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
  auto par_res = sess->Execute(filter_sql);
  ASSERT_TRUE(par_res.ok()) << par_res.status().message();
  EXPECT_EQ(par_res.value()[0].rows[0][0].GetInt8(), expected_cnt);
  EXPECT_EQ(par_res.value()[0].rows[0][1].GetInt8(), expected_len_sum);
  EXPECT_EQ(par_res.value()[0].rows[0][2].GetInt8(), expected_nonnull_extra);

  // 3. Runtime-Filter + deferred late materialization via HashJoin.
  const std::string rf_sql =
      "SELECT COUNT(*), SUM(length(w.payload)) "
      "FROM wide_scan w JOIN probe_dim d ON w.k = d.k";
  auto rf_res = sess->Execute(rf_sql);
  ASSERT_TRUE(rf_res.ok()) << rf_res.status().message();
  EXPECT_EQ(rf_res.value()[0].rows[0][0].GetInt8(), 50);

  // 4. Spilled uncommitted write buffer inside an open transaction: validates
  //    `raw_arena_` + inline early decode never dangle across spilled
  //    `TxnIterator::Next()`.
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO wide_scan "
                    "SELECT 3000 + g, 0, repeat('y', 120) || '_' || g::TEXT, "
                    "       'sp_' || g::TEXT "
                    "FROM generate_series(1, 200) g")
          .ok());
  auto spilled_res = sess->Execute(filter_sql);
  ASSERT_TRUE(spilled_res.ok()) << spilled_res.status().message();
  EXPECT_EQ(spilled_res.value()[0].rows[0][0].GetInt8(), expected_cnt + 200);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
}

}  // namespace
}  // namespace rocksql
