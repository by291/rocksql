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

}  // namespace
}  // namespace rocksql
