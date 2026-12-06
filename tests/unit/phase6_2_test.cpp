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
#include "optimizer/cost_model.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/optimizer_context.hpp"
#include "parser/parser.hpp"
#include "planner/logical_plan.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"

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

}  // namespace
}  // namespace rocksql
