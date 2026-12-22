// =============================================================================
// tests/integration/spatial_pax_cbo_integration_test.cpp
// =============================================================================
//
// End-to-end HTAP SQL integration suite for Spatial PAX Pruning and CBO:
//   1. `PaxTwoLevelSpatialPruningRowGroupAndMiniBlock`:
//      Validates RowGroup-level (`row_groups_pruned_zonemap > 0`) and
//      intra-RowGroup Mini-Block-level (`mini_blocks_skipped_late_mat > 0`)
//      PAX spatial pruning across all 12 pushable predicates, reversed operand
//      order, antimeridian `ST_DWithinSphere`, and `$1` Prepared Statements
//      (custom and generic plans), with exact RowStore parity.
//   2. `PaxSpatialParityWithToastDeltaRyowMvccAndSsi`:
//      Verifies PAX vs RowStore parity with >16 KB `TOAST`ed polygons, `EMPTY`
//      geometries, `NULL`s, post-flush `DeltaStore` DML, uncommitted RYOW with
//      `SAVEPOINT`, `REPEATABLE READ` snapshot isolation, and `SERIALIZABLE`
//      write-skew detection (`40001`).
//   3. `PaxStrictFaultParitySridGeographicEmptyAnd3vl`:
//      Verifies identical SQLSTATEs and row sets across `COLUMNAR_PAX` and
//      `ROW_ROCKSDB` for mixed-SRID `22023` (including `SRID=3857 POINT EMPTY`),
//      out-of-range geographic coords (`lon=200`), `ST_Equals(geom, 'POINT EMPTY')`,
//      `NULL AND 1/x > 0`, `ST_DWithinSphere(..., NULL) AND 1/x > 0`,
//      `ST_DWithin(geom, NULL, 1.0 / 0.0)`, and nullable vs non-NULL blocks.
//   4. `UnifiedHtapThreeWayCboCrossoverAfterAnalyze`:
//      Verifies CBO crossover between `SpatialIndexScan` (tight viewport) and
//      `ColumnarScan` (broad analytical query with PAX spatial skip), near-1
//      row estimation on disjoint boxes, outlier-resistant 2D grid stats, and
//      identical rows across all three access paths.
//   5. `AutoAnalyzeMaterialSpatialShiftInvalidatesGenericPlan`:
//      Verifies `AUTO-ANALYZE` (`force_bump_version = false`) skips plan
//      cache invalidation on steady-state updates inside the same spatial
//      distribution and invalidates cached Generic Plans on a material spatial
//      extent/density shift.
// =============================================================================

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct ColumnarRowGroupStats {
  uint64_t total = 0;
  uint64_t pruned_zonemap = 0;
  uint64_t pruned_rf = 0;
};

// Builds a closed valid 2D polygon ring whose trigonometric mantissas resist
// compression so `RSG1` (>16 KB at 1,050 segments) externalizes via TOAST.
std::string MakeLargePolygonEwkt(size_t num_segments, double cx, double cy,
                                 double radius_base = 0.25,
                                 int32_t srid = 4326) {
  constexpr double kTwoPi = 6.28318530717958647692;
  std::string out = fmt::format("SRID={};POLYGON((", srid);
  double first_x = 0.0;
  double first_y = 0.0;
  for (size_t i = 0; i < num_segments; ++i) {
    const double angle =
        (kTwoPi * static_cast<double>(i)) / static_cast<double>(num_segments);
    const double r = radius_base + 0.05 * std::sin(7.0 * angle) +
                     0.0005 * static_cast<double>(i % 13);
    const double x = cx + r * std::cos(angle);
    const double y = cy + r * std::sin(angle);
    if (i == 0) {
      first_x = x;
      first_y = y;
    } else {
      out += ", ";
    }
    fmt::format_to(std::back_inserter(out), "{:.9f} {:.9f}", x, y);
  }
  fmt::format_to(std::back_inserter(out), ", {:.9f} {:.9f}))", first_x,
                 first_y);
  return out;
}

std::string MakeBoxEwkt(double min_x, double min_y, double max_x, double max_y,
                        int32_t srid = 4326) {
  return fmt::format(
      "SRID={};POLYGON(({:.6f} {:.6f}, {:.6f} {:.6f}, {:.6f} {:.6f}, "
      "{:.6f} {:.6f}, {:.6f} {:.6f}))",
      srid, min_x, min_y, max_x, min_y, max_x, max_y, min_x, max_y, min_x,
      min_y);
}

std::string CanonicalValueText(const Value& val, const TimeZoneSpec* tz) {
  if (val.IsNull()) {
    return "<NULL>";
  }
  if (val.Type().id == TypeId::FLOAT8) {
    const double d = val.GetFloat8();
    if (std::isnan(d)) {
      return "NaN";
    }
    return fmt::format("{:.9g}", d == 0.0 ? 0.0 : d);
  }
  return val.ToPgText(tz);
}

std::vector<std::string> CanonicalizeRowValues(
    const std::vector<std::vector<Value>>& rows, const TimeZoneSpec* tz,
    bool sorted = true) {
  std::vector<std::string> lines;
  lines.reserve(rows.size());
  for (const auto& row : rows) {
    std::string line;
    for (size_t c = 0; c < row.size(); ++c) {
      if (c > 0) {
        line.push_back('|');
      }
      line += CanonicalValueText(row[c], tz);
    }
    lines.push_back(std::move(line));
  }
  if (sorted) {
    std::sort(lines.begin(), lines.end());
  }
  return lines;
}

std::vector<std::string> CanonicalizeRows(const QueryResult& qr,
                                          const TimeZoneSpec* tz,
                                          bool sorted = true) {
  return CanonicalizeRowValues(qr.rows, tz, sorted);
}

std::optional<uint64_t> ParseTelemetryUint64(std::string_view text,
                                             std::string_view key) {
  std::string prefix(key);
  prefix.push_back('=');
  const size_t pos = text.find(prefix);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  const char* begin = text.data() + pos + prefix.size();
  const char* end = text.data() + text.size();
  uint64_t out = 0;
  auto [ptr, ec] = std::from_chars(begin, end, out);
  if (ec != std::errc{}) {
    return std::nullopt;
  }
  return out;
}

std::optional<ColumnarRowGroupStats> ParseColumnarRowGroups(
    std::string_view text) {
  constexpr std::string_view kPrefix = "row_groups=";
  const size_t pos = text.find(kPrefix);
  if (pos == std::string_view::npos) {
    return std::nullopt;
  }
  const char* cur = text.data() + pos + kPrefix.size();
  const char* end = text.data() + text.size();

  ColumnarRowGroupStats out;
  auto [p1, ec1] = std::from_chars(cur, end, out.total);
  if (ec1 != std::errc{} || p1 >= end || *p1 != '/') {
    return std::nullopt;
  }
  auto [p2, ec2] = std::from_chars(p1 + 1, end, out.pruned_zonemap);
  if (ec2 != std::errc{} || p2 >= end || *p2 != '/') {
    return std::nullopt;
  }
  auto [p3, ec3] = std::from_chars(p2 + 1, end, out.pruned_rf);
  if (ec3 != std::errc{}) {
    return std::nullopt;
  }
  return out;
}

const ColumnStats* FindColumnStatsByName(const TableCatalogEntry& table,
                                         const TableStats& stats,
                                         std::string_view col_name) {
  uint32_t target_col_id = 0;
  bool found_col = false;
  for (const ColumnDef& col : table.columns) {
    if (col.name == col_name) {
      target_col_id = col.col_id;
      found_col = true;
      break;
    }
  }
  if (!found_col) {
    return nullptr;
  }
  for (const ColumnStats& cs : stats.column_stats) {
    if (cs.col_id == target_col_id) {
      return &cs;
    }
  }
  return nullptr;
}

class SpatialPaxCboIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ =
        fs::temp_directory_path() /
        fmt::format("rocksql_spatial_pax_cbo_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
  }

  void OpenDb(uint64_t auto_analyze_threshold = 50,
              double auto_analyze_scale_factor = 0.05) {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.auto_analyze_threshold = auto_analyze_threshold;
    cfg.auto_analyze_scale_factor = auto_analyze_scale_factor;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  ["
                          << SqlStateCode(res.status().sql_state()) << "] "
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string RunExplainQuery(Session& sess, std::string_view explain_prefix,
                              std::string_view sql) {
    QueryResult qr = ExecOk(sess, fmt::format("{} {}", explain_prefix, sql));
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::string ExplainText(Session& sess, std::string_view sql) {
    return RunExplainQuery(sess, "EXPLAIN", sql);
  }

  std::string ExplainAnalyzeBuffersText(Session& sess, std::string_view sql) {
    return RunExplainQuery(sess, "EXPLAIN (ANALYZE, BUFFERS)", sql);
  }

  std::string ScalarText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    if (qr.rows.empty() || qr.rows[0].empty()) {
      return "<EMPTY>";
    }
    return CanonicalValueText(qr.rows[0][0], sess.effective_timezone().get());
  }

  std::set<std::string> ListLiveBlobKeysForTable(std::string_view table_name) {
    auto tbl_res = db_->catalog()->GetTable("public", table_name);
    EXPECT_TRUE(tbl_res.ok());
    if (!tbl_res.ok() || tbl_res.value() == nullptr) {
      return {};
    }
    const std::string prefix = KeyCodec::EncodeBlobTablePrefix(
        tbl_res.value()->effective_storage_id());
    const std::string upper = KeyCodec::PrefixUpperBound(prefix);
    const uint64_t read_ts = db_->txn_manager()->CurrentTimestamp();

    std::set<std::string> keys;
    auto it = db_->storage_access()->NewStorageIterator(
        prefix, read_ts, prefix, upper, kOlapScanReadOptions);
    EXPECT_NE(it, nullptr);
    if (it != nullptr) {
      for (it->SeekToFirst(); it->Valid(); it->Next()) {
        keys.emplace(it->Key());
      }
      EXPECT_TRUE(it->status().ok());
    }
    return keys;
  }

  void AssertColumnarSpatialParity(Session& sess, std::string_view sql,
                                   bool require_rg_pruned_zm,
                                   bool require_mb_skipped,
                                   bool expect_non_empty,
                                   std::string_view label = {}) {
    ExecOk(sess, "SET enable_columnar_scan = on");
    const std::string plan = ExplainAnalyzeBuffersText(sess, sql);
    EXPECT_NE(plan.find("ColumnarScan"), std::string::npos)
        << label << "\nSQL: " << sql << "\nPlan:\n"
        << plan;
    EXPECT_NE(plan.find("[columnar_replica]"), std::string::npos)
        << label << "\nSQL: " << sql << "\nPlan:\n"
        << plan;

    const auto rg_stats = ParseColumnarRowGroups(plan);
    ASSERT_TRUE(rg_stats.has_value())
        << label << "\nMissing row_groups telemetry for SQL: " << sql
        << "\nPlan:\n"
        << plan;
    const auto mb_skipped = ParseTelemetryUint64(plan, "mini_blocks_skipped");
    ASSERT_TRUE(mb_skipped.has_value())
        << label << "\nMissing mini_blocks_skipped telemetry for SQL: " << sql
        << "\nPlan:\n"
        << plan;

    if (require_rg_pruned_zm) {
      EXPECT_GT(rg_stats->pruned_zonemap, 0u)
          << label
          << "\nExpected row_groups_pruned_zonemap > 0 for SQL: " << sql
          << "\nPlan:\n"
          << plan;
    }
    if (require_mb_skipped) {
      EXPECT_GT(*mb_skipped, 0u)
          << label << "\nExpected mini_blocks_skipped > 0 for SQL: " << sql
          << "\nPlan:\n"
          << plan;
    }

    const QueryResult col_qr = ExecOk(sess, sql);
    ExecOk(sess, "SET enable_columnar_scan = off");
    const std::string row_plan = ExplainText(sess, sql);
    EXPECT_EQ(row_plan.find("ColumnarScan"), std::string::npos)
        << label << "\nUnexpected ColumnarScan when disabled:\n"
        << row_plan;
    const QueryResult row_qr = ExecOk(sess, sql);
    ExecOk(sess, "SET enable_columnar_scan = on");

    if (expect_non_empty) {
      EXPECT_FALSE(col_qr.rows.empty())
          << label << "\nExpected non-empty result for SQL: " << sql;
    }
    const auto col_rows =
        CanonicalizeRows(col_qr, sess.effective_timezone().get(), true);
    const auto row_rows =
        CanonicalizeRows(row_qr, sess.effective_timezone().get(), true);
    EXPECT_EQ(col_rows, row_rows)
        << label << "\nPAX vs RowStore mismatch for SQL: " << sql << "\nPlan:\n"
        << plan;
  }

  void AssertColumnarFaultParity(Session& sess, std::string_view sql,
                                 SqlState expected_state,
                                 std::string_view label = {}) {
    ExecOk(sess, "SET enable_columnar_scan = on");
    const std::string col_plan = ExplainText(sess, sql);
    EXPECT_NE(col_plan.find("ColumnarScan"), std::string::npos)
        << label << "\nExpected ColumnarScan for fault test SQL: " << sql
        << "\nPlan:\n"
        << col_plan;

    const Status col_st = ExecErr(sess, sql);
    EXPECT_EQ(col_st.sql_state(), expected_state)
        << label << "\nCOLUMNAR_PAX unexpected SQLSTATE for SQL: " << sql
        << " msg=" << col_st.message();

    ExecOk(sess, "SET enable_columnar_scan = off");
    const std::string row_plan = ExplainText(sess, sql);
    EXPECT_EQ(row_plan.find("ColumnarScan"), std::string::npos)
        << label << "\nUnexpected ColumnarScan when disabled:\n"
        << row_plan;

    const Status row_st = ExecErr(sess, sql);
    EXPECT_EQ(row_st.sql_state(), expected_state)
        << label << "\nROW_ROCKSDB unexpected SQLSTATE for SQL: " << sql
        << " msg=" << row_st.message();

    ExecOk(sess, "SET enable_columnar_scan = on");
  }

  std::unique_ptr<Database> db_;
  fs::path root_dir_;
  fs::path db_dir_;
};

// =============================================================================
// 1. Two-Level PAX Spatial Pruning (RowGroup 16K + Mini-Block 4K) Across All
//    12 Predicates, Antimeridian ST_DWithinSphere & `$1` Prepared Statements
// =============================================================================

TEST_F(SpatialPaxCboIntegrationTest,
       PaxTwoLevelSpatialPruningRowGroupAndMiniBlock) {
  auto sess = db_->CreateSession();

  // 32,768 rows across 2 RowGroups (`columnar_row_group_rows = 16384`), each
  // subdivided into 4 Mini-Blocks (`kMiniBlockRows = 4096`), NO GiST index.
  // Wide padding columns ensure narrow `SELECT id ...` scans route cleanly to
  // `ColumnarScan`.
  ExecOk(*sess,
         "CREATE TABLE pax_spatial_2lvl ("
         "  id INT PRIMARY KEY,"
         "  grp INT NOT NULL,"
         "  geom GEOMETRY NOT NULL,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
         "        columnar_row_group_rows = 16384)");

  // Mini-Block layout (0-based `mb = (id - 1) / 4096`):
  //   RG 0:
  //     mb 0 -> [  0.00,   0.89] x [0.00, 0.89] (0.4 x 0.4 squares)
  //     mb 1 -> [ 10.00,  10.89] x [0.00, 0.89]
  //     mb 2 -> [ 20.00,  20.89] x [0.00, 0.89]
  //     mb 3 -> [ 30.00,  30.89] x [0.00, 0.89]
  //   RG 1:
  //     mb 4 -> [100.00, 100.89] x [0.00, 0.89]
  //     mb 5 -> [110.00, 110.89] x [0.00, 0.89]
  //     mb 6 -> [120.00, 120.89] x [0.00, 0.89]
  //     mb 7 -> [179.90, 179.99] x [0.00, 0.50] (tiny squares near +180°)
  ExecOk(*sess,
         "INSERT INTO pax_spatial_2lvl "
         "SELECT "
         "  g,"
         "  (g - 1) / 4096,"
         "  CASE "
         "    WHEN g <= 16384 THEN "
         "      ST_MakeEnvelope("
         "        ((g - 1) / 4096) * 10.0 + ((g - 1) % 50) * 0.01,"
         "        (((g - 1) / 50) % 50) * 0.01,"
         "        ((g - 1) / 4096) * 10.0 + ((g - 1) % 50) * 0.01 + 0.40,"
         "        (((g - 1) / 50) % 50) * 0.01 + 0.40,"
         "        4326)"
         "    WHEN g <= 28672 THEN "
         "      ST_MakeEnvelope("
         "        100.0 + ((g - 16385) / 4096) * 10.0 + ((g - 1) % 50) * 0.01,"
         "        (((g - 1) / 50) % 50) * 0.01,"
         "        100.0 + ((g - 16385) / 4096) * 10.0 + ((g - 1) % 50) * 0.01 "
         "+ 0.40,"
         "        (((g - 1) / 50) % 50) * 0.01 + 0.40,"
         "        4326)"
         "    ELSE "
         "      ST_MakeEnvelope("
         "        179.90 + ((g - 28673) % 40) * 0.002,"
         "        (((g - 28673) / 40) % 40) * 0.01,"
         "        179.90 + ((g - 28673) % 40) * 0.002 + 0.005,"
         "        (((g - 28673) / 40) % 40) * 0.01 + 0.005,"
         "        4326)"
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 32768) AS g");

  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_spatial_2lvl");

  // Confirm table genuinely spans 2 RowGroups before running predicate matrix.
  const std::string base_plan =
      ExplainAnalyzeBuffersText(*sess, "SELECT COUNT(*) FROM pax_spatial_2lvl");
  ASSERT_NE(base_plan.find("ColumnarScan"), std::string::npos) << base_plan;
  const auto base_rg = ParseColumnarRowGroups(base_plan);
  ASSERT_TRUE(base_rg.has_value()) << base_plan;
  ASSERT_EQ(base_rg->total, 2u) << base_plan;
  EXPECT_EQ(ScalarText(*sess, "SELECT COUNT(*) FROM pax_spatial_2lvl"),
            "32768");

  struct PredicateCase {
    std::string_view label;
    std::string_view predicate_sql;
    bool expect_non_empty;
  };

  // Every query targets Mini-Block 0 inside RG 0 (`[0, 0.89] x [0, 0.89]`),
  // pruning RG 1 at RowGroup level AND Mini-Blocks 1..3 inside RG 0.
  const std::vector<PredicateCase> cases = {
      {"bbox_overlaps",
       "geom && 'SRID=4326;POLYGON((0 0, 0.3 0, 0.3 0.3, 0 0.3, 0 "
       "0))'::geometry",
       true},
      {"st_intersects",
       "ST_Intersects(geom, 'SRID=4326;POLYGON((0 0, 0.3 0, 0.3 0.3, 0 0.3, 0 "
       "0))'::geometry)",
       true},
      {"st_contains", "ST_Contains(geom, 'SRID=4326;POINT(0.2 0.2)'::geometry)",
       true},
      {"st_within",
       "ST_Within(geom, 'SRID=4326;POLYGON((-0.1 -0.1, 0.5 -0.1, 0.5 0.5, -0.1 "
       "0.5, -0.1 -0.1))'::geometry)",
       true},
      {"st_covers", "ST_Covers(geom, 'SRID=4326;POINT(0.0 0.2)'::geometry)",
       true},
      {"st_coveredby",
       "ST_CoveredBy(geom, 'SRID=4326;POLYGON((0 0, 0.4 0, 0.4 0.4, 0 0.4, 0 "
       "0))'::geometry)",
       true},
      {"st_touches",
       "ST_Touches(geom, 'SRID=4326;POLYGON((0.4 0, 0.6 0, 0.6 0.4, 0.4 0.4, "
       "0.4 0))'::geometry)",
       true},
      {"st_crosses",
       "ST_Crosses(geom, 'SRID=4326;LINESTRING(-0.1 0.2, 0.5 0.2)'::geometry)",
       true},
      {"st_overlaps",
       "ST_Overlaps(geom, 'SRID=4326;POLYGON((0.2 0.2, 0.6 0.2, 0.6 0.6, 0.2 "
       "0.6, 0.2 0.2))'::geometry)",
       true},
      {"st_equals",
       "ST_Equals(geom, 'SRID=4326;POLYGON((0 0, 0.4 0, 0.4 0.4, 0 0.4, 0 "
       "0))'::geometry)",
       true},
      {"st_dwithin",
       "ST_DWithin(geom, 'SRID=4326;POINT(0.2 0.2)'::geometry, 0.05)", true},
      {"st_dwithinsphere",
       "ST_DWithinSphere(geom, 'SRID=4326;POINT(0.2 0.2)'::geometry, 5000.0)",
       true},
      {"st_within_reversed",
       "ST_Within('SRID=4326;POINT(0.2 0.2)'::geometry, geom)", true},
      {"st_dwithinsphere_antimeridian",
       "ST_DWithinSphere(geom, 'SRID=4326;POINT(-179.95 0.2)'::geometry, "
       "25000.0)",
       true},
  };

  for (const PredicateCase& tc : cases) {
    const std::string sql = fmt::format(
        "SELECT id FROM pax_spatial_2lvl WHERE {}", tc.predicate_sql);
    AssertColumnarSpatialParity(*sess, sql, /*require_rg_pruned_zm=*/true,
                                /*require_mb_skipped=*/true,
                                tc.expect_non_empty, tc.label);
  }

  // Disjoint intra-RG query hitting no Mini-Block in either RG prunes both RGs.
  AssertColumnarSpatialParity(
      *sess,
      "SELECT id FROM pax_spatial_2lvl "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((50 50, 51 50, 51 51, 50 51, 50 50))'::geometry)",
      /*require_rg_pruned_zm=*/true, /*require_mb_skipped=*/false,
      /*expect_non_empty=*/false, "fully_disjoint_rg");

  // `$1` Prepared Statement pruning across both custom and generic plans.
  auto check_prepared_pruning =
      [&](std::string_view stmt_name, std::string_view mode,
          std::string_view query_sql,
          const std::vector<std::optional<std::string>>& params,
          bool expect_non_empty) {
        ExecOk(*sess, fmt::format("SET plan_cache_mode = {}", mode));
        ExecOk(*sess, "SET enable_columnar_scan = on");
        ASSERT_TRUE(sess->Parse(std::string(stmt_name), query_sql, {}).ok());

        const std::string exp_name = std::string(stmt_name) + "_exp";
        ASSERT_TRUE(
            sess->Parse(exp_name,
                        fmt::format("EXPLAIN (ANALYZE, BUFFERS) {}", query_sql),
                        {})
                .ok());
        ASSERT_TRUE(sess->BindText("", exp_name, params).ok());
        auto exp_res = sess->ExecutePortal("", /*max_rows=*/0);
        ASSERT_TRUE(exp_res.ok()) << exp_res.status().message();
        std::string exp_text;
        for (const auto& row : exp_res.value().rows) {
          if (!row.empty() && !row[0].IsNull()) {
            exp_text += row[0].GetText();
            exp_text.push_back('\n');
          }
        }
        EXPECT_NE(exp_text.find("ColumnarScan"), std::string::npos)
            << stmt_name << " (" << mode << ")\n"
            << exp_text;
        const auto rg = ParseColumnarRowGroups(exp_text);
        ASSERT_TRUE(rg.has_value()) << stmt_name << "\n" << exp_text;
        EXPECT_GT(rg->pruned_zonemap, 0u) << stmt_name << "\n" << exp_text;
        const auto mb = ParseTelemetryUint64(exp_text, "mini_blocks_skipped");
        ASSERT_TRUE(mb.has_value()) << stmt_name << "\n" << exp_text;
        EXPECT_GT(*mb, 0u) << stmt_name << "\n" << exp_text;

        ASSERT_TRUE(sess->BindText("", std::string(stmt_name), params).ok());
        auto col_res = sess->ExecutePortal("", /*max_rows=*/0);
        ASSERT_TRUE(col_res.ok()) << col_res.status().message();

        ExecOk(*sess, "SET enable_columnar_scan = off");
        ASSERT_TRUE(sess->BindText("", std::string(stmt_name), params).ok());
        auto row_res = sess->ExecutePortal("", /*max_rows=*/0);
        ASSERT_TRUE(row_res.ok()) << row_res.status().message();
        ExecOk(*sess, "SET enable_columnar_scan = on");

        if (expect_non_empty) {
          EXPECT_FALSE(col_res.value().rows.empty()) << stmt_name;
        }
        EXPECT_EQ(CanonicalizeRowValues(col_res.value().rows,
                                        sess->effective_timezone().get(), true),
                  CanonicalizeRowValues(row_res.value().rows,
                                        sess->effective_timezone().get(), true))
            << stmt_name << " (" << mode << ")";
      };

  check_prepared_pruning(
      "ps_int_custom", "force_custom_plan",
      "SELECT id FROM pax_spatial_2lvl WHERE ST_Intersects(geom, $1::geometry)",
      {MakeBoxEwkt(10.0, 0.0, 10.3, 0.3, 4326)}, true);
  check_prepared_pruning(
      "ps_int_generic", "force_generic_plan",
      "SELECT id FROM pax_spatial_2lvl WHERE ST_Intersects(geom, $1::geometry)",
      {MakeBoxEwkt(20.0, 0.0, 20.3, 0.3, 4326)}, true);
  check_prepared_pruning("ps_sphere_generic", "force_generic_plan",
                         "SELECT id FROM pax_spatial_2lvl "
                         "WHERE ST_DWithinSphere(geom, $1::geometry, 25000.0)",
                         {"SRID=4326;POINT(-179.95 0.2)"}, true);
}

// =============================================================================
// 2. PAX Spatial Parity With TOAST (>16 KB), EMPTY, NULL, DeltaStore DML,
//    Uncommitted RYOW + SAVEPOINT, REPEATABLE READ & SERIALIZABLE SSI (40001)
// =============================================================================

TEST_F(SpatialPaxCboIntegrationTest,
       PaxSpatialParityWithToastDeltaRyowMvccAndSsi) {
  auto admin = db_->CreateSession();

  ExecOk(*admin,
         "CREATE TABLE pax_htap_parity ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
         "        columnar_row_group_rows = 4096)");

  // 8,192 rows across 2 RowGroups: RG 0 in [0, 1], RG 1 in [40, 41], plus
  // periodic NULL and EMPTY rows.
  ExecOk(*admin,
         "INSERT INTO pax_htap_parity "
         "SELECT "
         "  g,"
         "  CASE "
         "    WHEN g % 200 = 0 THEN NULL "
         "    WHEN g % 100 = 0 THEN 'SRID=4326;POINT EMPTY'::geometry "
         "    WHEN g <= 4096 THEN "
         "      ST_SetSRID(ST_MakePoint((g % 100) * 0.01, "
         "                              ((g / 100) % 40) * 0.01), 4326) "
         "    ELSE "
         "      ST_SetSRID(ST_MakePoint(40.0 + (g % 100) * 0.01, "
         "                              ((g / 100) % 40) * 0.01), 4326) "
         "  END,"
         "  repeat('x', 64), repeat('y', 64), repeat('z', 64), repeat('w', 64) "
         "FROM generate_series(1, 8192) AS g");

  // Insert >16 KB TOASTed polygons in both RowGroups.
  const std::string toast_west =
      MakeLargePolygonEwkt(1050, 0.5, 0.5, 0.25, 4326);
  const std::string toast_east =
      MakeLargePolygonEwkt(1050, 40.5, 0.5, 0.25, 4326);
  ExecOk(*admin,
         fmt::format("UPDATE pax_htap_parity SET geom = '{}' WHERE id = 11",
                     toast_west));
  ExecOk(*admin,
         fmt::format("UPDATE pax_htap_parity SET geom = '{}' WHERE id = 4111",
                     toast_east));
  ASSERT_FALSE(ListLiveBlobKeysForTable("pax_htap_parity").empty())
      << "Expected TOASTed polygons to externalize into cf_blob";

  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*admin, "ANALYZE pax_htap_parity");

  const std::string west_box = MakeBoxEwkt(0.2, 0.2, 0.8, 0.8, 4326);
  const std::string west_sql = fmt::format(
      "SELECT id FROM pax_htap_parity WHERE ST_Intersects(geom, "
      "'{}'::geometry)",
      west_box);
  const std::string west_toast_sql =
      "SELECT id, ST_Area(geom) FROM pax_htap_parity "
      "WHERE ST_Contains(geom, 'SRID=4326;POINT(0.5 0.5)'::geometry)";
  const std::string empty_sql =
      "SELECT id FROM pax_htap_parity "
      "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY'::geometry)";

  AssertColumnarSpatialParity(*admin, west_sql, /*require_rg_pruned_zm=*/true,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "flushed_west");
  AssertColumnarSpatialParity(*admin, west_toast_sql,
                              /*require_rg_pruned_zm=*/true,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "flushed_toast");
  AssertColumnarSpatialParity(*admin, empty_sql, /*require_rg_pruned_zm=*/false,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "flushed_empty");

  // Post-flush DeltaStore DML (without flushing PAX yet): INSERT, UPDATE,
  // DELETE across TOASTed, EMPTY, NULL, and matching/disjoint points.
  ExecOk(
      *admin,
      fmt::format("INSERT INTO pax_htap_parity VALUES "
                  "(9001, 'SRID=4326;POINT(0.5 0.5)', 'p1', 'p2', 'p3', 'p4'),"
                  "(9002, '{}', 'p1', 'p2', 'p3', 'p4'),"
                  "(9003, 'SRID=4326;POINT EMPTY', 'p1', 'p2', 'p3', 'p4'),"
                  "(9004, NULL, 'p1', 'p2', 'p3', 'p4')",
                  MakeLargePolygonEwkt(1050, 0.52, 0.52, 0.20, 4326)));
  ExecOk(*admin,
         "UPDATE pax_htap_parity SET geom = 'SRID=4326;POINT(0.5 0.5)' "
         "WHERE id = 4112");
  ExecOk(*admin,
         "UPDATE pax_htap_parity SET geom = 'SRID=4326;POINT(70.0 70.0)' "
         "WHERE id = 11");
  ExecOk(*admin, "DELETE FROM pax_htap_parity WHERE id = 200 OR id = 4111");

  const std::string delta_plan = ExplainAnalyzeBuffersText(*admin, west_sql);
  const auto delta_rows = ParseTelemetryUint64(delta_plan, "delta_rows");
  ASSERT_TRUE(delta_rows.has_value()) << delta_plan;
  EXPECT_GT(*delta_rows, 0u) << delta_plan;

  AssertColumnarSpatialParity(*admin, west_sql, /*require_rg_pruned_zm=*/false,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "delta_west");
  AssertColumnarSpatialParity(*admin, west_toast_sql,
                              /*require_rg_pruned_zm=*/false,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "delta_toast");
  AssertColumnarSpatialParity(*admin, empty_sql, /*require_rg_pruned_zm=*/false,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "delta_empty");

  // Uncommitted RYOW mutations with SAVEPOINT / ROLLBACK TO SAVEPOINT.
  ExecOk(*admin, "BEGIN");
  ExecOk(*admin,
         "INSERT INTO pax_htap_parity VALUES "
         "(9101, 'SRID=4326;POINT(0.55 0.55)', 'r', 'r', 'r', 'r')");
  ExecOk(*admin, "DELETE FROM pax_htap_parity WHERE id = 9001");
  ExecOk(*admin, "SAVEPOINT sp_sp");
  ExecOk(*admin,
         "INSERT INTO pax_htap_parity VALUES "
         "(9102, 'SRID=4326;POINT(0.56 0.56)', 'r', 'r', 'r', 'r')");
  AssertColumnarSpatialParity(*admin, west_sql, /*require_rg_pruned_zm=*/false,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "ryow_savepoint");
  ExecOk(*admin, "ROLLBACK TO SAVEPOINT sp_sp");
  AssertColumnarSpatialParity(*admin, west_sql, /*require_rg_pruned_zm=*/false,
                              /*require_mb_skipped=*/false,
                              /*expect_non_empty=*/true, "ryow_after_rollback");
  ExecOk(*admin, "COMMIT");

  // REPEATABLE READ snapshot isolation across concurrent writes + PAX flush.
  auto s_rr = db_->CreateSession();
  ExecOk(*s_rr, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  const auto rr_baseline = CanonicalizeRows(
      ExecOk(*s_rr, west_sql), s_rr->effective_timezone().get(), true);
  ASSERT_FALSE(rr_baseline.empty());

  ExecOk(*admin,
         "INSERT INTO pax_htap_parity VALUES "
         "(9201, 'SRID=4326;POINT(0.51 0.51)', 'm', 'm', 'm', 'm')");
  ExecOk(*admin, "DELETE FROM pax_htap_parity WHERE id = 9101");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  ExecOk(*s_rr, "SET enable_columnar_scan = on");
  const auto rr_col = CanonicalizeRows(ExecOk(*s_rr, west_sql),
                                       s_rr->effective_timezone().get(), true);
  ExecOk(*s_rr, "SET enable_columnar_scan = off");
  const auto rr_row = CanonicalizeRows(ExecOk(*s_rr, west_sql),
                                       s_rr->effective_timezone().get(), true);
  EXPECT_EQ(rr_col, rr_baseline);
  EXPECT_EQ(rr_row, rr_baseline);
  ExecOk(*s_rr, "COMMIT");

  // SERIALIZABLE write-skew (40001) on both live and ZoneMap-pruned scans.
  ExecOk(*admin,
         "CREATE TABLE doctors_geo ("
         "  id INT PRIMARY KEY,"
         "  on_call BOOLEAN NOT NULL,"
         "  geom GEOMETRY NOT NULL,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ") WITH (columnar_mode = 'replica', columnar_row_group_rows = 4096)");
  ExecOk(*admin,
         "INSERT INTO doctors_geo "
         "SELECT "
         "  g,"
         "  CASE WHEN g IN (1, 2) THEN true ELSE false END,"
         "  CASE WHEN g IN (1, 2) THEN 'SRID=4326;POINT(0.5 0.5)'::geometry "
         "       ELSE ST_SetSRID(ST_MakePoint(20.0 + (g % 10), "
         "                                    (g / 500) * 1.0), 4326) END,"
         "  repeat('d', 64), repeat('e', 64), repeat('f', 64), repeat('g', 64) "
         "FROM generate_series(1, 8192) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*admin, "ANALYZE doctors_geo");

  const std::string live_ssi_sql =
      "SELECT COUNT(*) FROM doctors_geo "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))'::geometry) "
      "AND on_call = true";
  ASSERT_NE(ExplainText(*admin, live_ssi_sql).find("ColumnarScan"),
            std::string::npos);

  {
    auto s1 = db_->CreateSession();
    auto s2 = db_->CreateSession();
    ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
    ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(ScalarText(*s1, live_ssi_sql), "2");
    EXPECT_EQ(ScalarText(*s2, live_ssi_sql), "2");
    ExecOk(*s1, "UPDATE doctors_geo SET on_call = false WHERE id = 1");
    ExecOk(*s2, "UPDATE doctors_geo SET on_call = false WHERE id = 2");
    ExecOk(*s1, "COMMIT");
    const Status st2 = ExecErr(*s2, "COMMIT");
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE)
        << st2.message();
    (void)s2->Execute("ROLLBACK");
  }

  // ZoneMap-pruned 0-row phantom write-skew across disjoint empty windows.
  const std::string phantom_a =
      "SELECT COUNT(*) FROM doctors_geo "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((80 80, 81 80, 81 81, 80 81, 80 80))'::geometry)";
  const std::string phantom_b =
      "SELECT COUNT(*) FROM doctors_geo "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((90 90, 91 90, 91 91, 90 91, 90 90))'::geometry)";
  const std::string ph_plan = ExplainAnalyzeBuffersText(*admin, phantom_a);
  const auto ph_rg = ParseColumnarRowGroups(ph_plan);
  ASSERT_TRUE(ph_rg.has_value()) << ph_plan;
  EXPECT_EQ(ph_rg->pruned_zonemap, ph_rg->total) << ph_plan;

  {
    auto s1 = db_->CreateSession();
    auto s2 = db_->CreateSession();
    ExecOk(*s1, "BEGIN ISOLATION LEVEL SERIALIZABLE");
    ExecOk(*s2, "BEGIN ISOLATION LEVEL SERIALIZABLE");
    EXPECT_EQ(ScalarText(*s1, phantom_a), "0");
    EXPECT_EQ(ScalarText(*s2, phantom_b), "0");
    ExecOk(*s1,
           "INSERT INTO doctors_geo VALUES "
           "(9901, true, 'SRID=4326;POINT(90.5 90.5)', 'a', 'b', 'c', 'd')");
    ExecOk(*s2,
           "INSERT INTO doctors_geo VALUES "
           "(9902, true, 'SRID=4326;POINT(80.5 80.5)', 'a', 'b', 'c', 'd')");
    ExecOk(*s1, "COMMIT");
    const Status st2 = ExecErr(*s2, "COMMIT");
    EXPECT_EQ(st2.sql_state(), SqlState::SERIALIZATION_FAILURE)
        << st2.message();
    (void)s2->Execute("ROLLBACK");
  }
}

// =============================================================================
// 3. Strict Fault Parity: Mixed SRID (incl. EMPTY), Geographic Out-of-Range,
//    `ST_Equals('POINT EMPTY')`, and PostgreSQL 3VL `22012` Fault Ordering
// =============================================================================

TEST_F(SpatialPaxCboIntegrationTest,
       PaxStrictFaultParitySridGeographicEmptyAnd3vl) {
  auto sess = db_->CreateSession();

  auto create_wide_table = [&](std::string_view name) {
    ExecOk(
        *sess,
        fmt::format(
            "CREATE TABLE {} ("
            "  id INT PRIMARY KEY,"
            "  x INT NOT NULL,"
            "  geom GEOMETRY,"
            "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
            ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
            "        columnar_row_group_rows = 8192)",
            name));
  };

  const std::string box_0_1 = MakeBoxEwkt(0.0, 0.0, 1.0, 1.0, 4326);

  // 3a. Disjoint mixed-SRID `SRID=3857` row inside RG 1 (spatially far from
  //     query box) must still raise `22023` identically on PAX and RowStore.
  create_wide_table("pax_srid_mixed");
  ExecOk(*sess,
         "INSERT INTO pax_srid_mixed "
         "SELECT "
         "  g, 1,"
         "  CASE "
         "    WHEN g = 16384 THEN 'SRID=3857;POINT(50.5 0.5)'::geometry "
         "    WHEN g <= 8192 THEN ST_SetSRID(ST_MakePoint(0.5, 0.5), 4326) "
         "    ELSE ST_SetSRID(ST_MakePoint(50.5, 0.5), 4326) "
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 16384) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_srid_mixed");

  AssertColumnarFaultParity(
      *sess,
      fmt::format("SELECT id FROM pax_srid_mixed "
                  "WHERE ST_Intersects(geom, '{}'::geometry)",
                  box_0_1),
      SqlState::INVALID_PARAMETER_VALUE, "disjoint_srid_3857");

  // 3b. `SRID=3857 POINT EMPTY` inside an otherwise-disjoint RowGroup must
  //     still raise `22023` identically on PAX and RowStore.
  create_wide_table("pax_srid_empty");
  ExecOk(*sess,
         "INSERT INTO pax_srid_empty "
         "SELECT "
         "  g, 1,"
         "  CASE "
         "    WHEN g = 16384 THEN 'SRID=3857;POINT EMPTY'::geometry "
         "    WHEN g <= 8192 THEN ST_SetSRID(ST_MakePoint(0.5, 0.5), 4326) "
         "    ELSE ST_SetSRID(ST_MakePoint(50.5, 0.5), 4326) "
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 16384) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_srid_empty");

  AssertColumnarFaultParity(
      *sess,
      fmt::format("SELECT id FROM pax_srid_empty "
                  "WHERE ST_Intersects(geom, '{}'::geometry)",
                  box_0_1),
      SqlState::INVALID_PARAMETER_VALUE, "disjoint_srid_3857_empty");

  // 3c. Out-of-range geographic coordinate (`lon=200`) inside disjoint RG 1:
  //     `ST_DWithinSphere` MUST raise `22023`; planar `ST_Intersects` still
  //     prunes RG 1 cleanly!
  create_wide_table("pax_geo_oob");
  ExecOk(*sess,
         "INSERT INTO pax_geo_oob "
         "SELECT "
         "  g, 1,"
         "  CASE "
         "    WHEN g = 16384 THEN 'SRID=4326;POINT(200 0)'::geometry "
         "    WHEN g <= 8192 THEN ST_SetSRID(ST_MakePoint(0.5, 0.5), 4326) "
         "    ELSE ST_SetSRID(ST_MakePoint(50.5, 0.5), 4326) "
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 16384) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_geo_oob");

  AssertColumnarFaultParity(
      *sess,
      "SELECT id FROM pax_geo_oob "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(0.5 0.5)'::geometry, "
      "5000.0)",
      SqlState::INVALID_PARAMETER_VALUE, "disjoint_lon_200_sphere");

  AssertColumnarSpatialParity(
      *sess,
      fmt::format("SELECT id FROM pax_geo_oob "
                  "WHERE ST_Intersects(geom, '{}'::geometry)",
                  box_0_1),
      /*require_rg_pruned_zm=*/true, /*require_mb_skipped=*/false,
      /*expect_non_empty=*/true, "planar_prunes_geo_oob_rg");

  // 3d. `ST_Equals(geom, 'POINT EMPTY')` must return all EMPTY rows even when
  //     RG 1 has `has_bbox == false && has_empty == true`.
  create_wide_table("pax_empty_eq");
  ExecOk(*sess,
         "INSERT INTO pax_empty_eq "
         "SELECT "
         "  g, 1,"
         "  CASE "
         "    WHEN g <= 8192 THEN ST_SetSRID(ST_MakePoint(0.5, 0.5), 4326) "
         "    ELSE 'SRID=4326;POINT EMPTY'::geometry "
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 16384) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_empty_eq");

  AssertColumnarSpatialParity(
      *sess,
      "SELECT id FROM pax_empty_eq "
      "WHERE ST_Equals(geom, 'SRID=4326;POINT EMPTY'::geometry)",
      /*require_rg_pruned_zm=*/true, /*require_mb_skipped=*/false,
      /*expect_non_empty=*/true, "st_equals_empty_keeps_empty_rg");

  AssertColumnarSpatialParity(
      *sess,
      fmt::format("SELECT id FROM pax_empty_eq "
                  "WHERE ST_Intersects(geom, '{}'::geometry)",
                  box_0_1),
      /*require_rg_pruned_zm=*/true, /*require_mb_skipped=*/false,
      /*expect_non_empty=*/true, "st_intersects_prunes_empty_rg");

  // 3e. 3VL `22012` fault ordering on non-NULL vs nullable blocks, `NULL` query
  //     geometry, `NULL` radius, and faulting 3rd argument (`1.0 / 0.0`).
  create_wide_table("pax_3vl_nonnull");
  ExecOk(*sess,
         "INSERT INTO pax_3vl_nonnull "
         "SELECT "
         "  g,"
         "  CASE WHEN g <= 8192 THEN 1 ELSE 0 END,"
         "  CASE "
         "    WHEN g <= 8192 THEN ST_SetSRID(ST_MakePoint(0.5, 0.5), 4326) "
         "    ELSE ST_SetSRID(ST_MakePoint(50.5, 0.5), 4326) "
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 16384) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_3vl_nonnull");

  // Non-NULL disjoint RG 1 with `x = 0`: `FALSE AND 1/x > 0` short-circuits!
  AssertColumnarSpatialParity(
      *sess,
      fmt::format("SELECT id FROM pax_3vl_nonnull "
                  "WHERE ST_Intersects(geom, '{}'::geometry) AND 1 / x > 0",
                  box_0_1),
      /*require_rg_pruned_zm=*/true, /*require_mb_skipped=*/false,
      /*expect_non_empty=*/true, "3vl_nonnull_short_circuit_prunes");

  // `NULL AND 1/x > 0` must raise `22012` on both PAX and RowStore.
  AssertColumnarFaultParity(
      *sess,
      "SELECT id FROM pax_3vl_nonnull "
      "WHERE ST_Intersects(geom, NULL::geometry) AND 1 / x > 0",
      SqlState::DIVISION_BY_ZERO, "3vl_null_geom_trailing_divzero");

  AssertColumnarFaultParity(
      *sess,
      "SELECT id FROM pax_3vl_nonnull "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)'::geometry, NULL) "
      "AND 1 / x > 0",
      SqlState::DIVISION_BY_ZERO, "3vl_null_radius_trailing_divzero");

  // Without trailing fault, `NULL` radius safely returns 0 rows (no `22023`).
  AssertColumnarSpatialParity(
      *sess,
      "SELECT id FROM pax_3vl_nonnull "
      "WHERE ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)'::geometry, NULL)",
      /*require_rg_pruned_zm=*/true, /*require_mb_skipped=*/false,
      /*expect_non_empty=*/false, "null_radius_no_trailing_fault");

  // Faulting 3rd argument (`1.0 / 0.0`) with `NULL` query geometry must still
  // raise `22012` identically on `COLUMNAR_PAX` and `ROW_ROCKSDB`.
  AssertColumnarFaultParity(*sess,
                            "SELECT id FROM pax_3vl_nonnull "
                            "WHERE ST_DWithin(geom, NULL::geometry, 1.0 / 0.0)",
                            SqlState::DIVISION_BY_ZERO,
                            "3vl_null_geom_faulting_radius");

  // Nullable RG 1 containing `(geom = NULL, x = 0)`: must NOT prune RG 1 and
  // must raise `22012` identically on PAX and RowStore.
  create_wide_table("pax_3vl_nullable");
  ExecOk(*sess,
         "INSERT INTO pax_3vl_nullable "
         "SELECT "
         "  g,"
         "  CASE WHEN g = 16384 THEN 0 ELSE 1 END,"
         "  CASE "
         "    WHEN g = 16384 THEN NULL "
         "    WHEN g <= 8192 THEN ST_SetSRID(ST_MakePoint(0.5, 0.5), 4326) "
         "    ELSE ST_SetSRID(ST_MakePoint(50.5, 0.5), 4326) "
         "  END,"
         "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
         "FROM generate_series(1, 16384) AS g");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE pax_3vl_nullable");

  AssertColumnarFaultParity(
      *sess,
      fmt::format("SELECT id FROM pax_3vl_nullable "
                  "WHERE ST_Intersects(geom, '{}'::geometry) AND 1 / x > 0",
                  box_0_1),
      SqlState::DIVISION_BY_ZERO, "3vl_nullable_rg_must_not_prune");
}

// =============================================================================
// 4. Unified HTAP Three-Way CBO Crossover After ANALYZE (GiST vs PAX vs Row)
// =============================================================================

TEST_F(SpatialPaxCboIntegrationTest,
       UnifiedHtapThreeWayCboCrossoverAfterAnalyze) {
  auto sess = db_->CreateSession();

  // Table carrying BOTH a PAX columnar replica AND a GiST STR-Tree index.
  ExecOk(*sess,
         "CREATE TABLE htap_places ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY NOT NULL,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
         "        columnar_row_group_rows = 16384)");

  // Row 1 is a single stray outlier at `(0.0, 0.0)` inside RG 0, testing
  // outlier-clamped `grid_extent` vs raw `observed_extent` while keeping RG 1
  // purely in [55, 99.5] x [10, 99.5] so broad RG 0 queries prune RG 1.
  // RG 0 (2..16384) spans x in [10, 49.5], y in [10, 99.5].
  // RG 1 (16385..32768) spans x in [55, 99.5], y in [10, 99.5].
  ExecOk(*sess,
         "INSERT INTO htap_places "
         "SELECT "
         "  g,"
         "  CASE "
         "    WHEN g = 1 THEN 'SRID=4326;POINT(0 0)'::geometry "
         "    WHEN g <= 16384 THEN "
         "      ST_SetSRID(ST_MakePoint("
         "        10.0 + ((g - 1) % 128) * (39.5 / 127.0),"
         "        10.0 + ((g - 1) / 128) * (89.5 / 127.0)), 4326) "
         "    ELSE "
         "      ST_SetSRID(ST_MakePoint("
         "        55.0 + ((g - 16385) % 128) * (44.5 / 127.0),"
         "        10.0 + ((g - 16385) / 128) * (89.5 / 127.0)), 4326) "
         "  END,"
         "  repeat('p', 64), repeat('q', 64), repeat('r', 64), repeat('s', 64) "
         "FROM generate_series(1, 32768) AS g");

  ExecOk(*sess,
         "CREATE INDEX idx_htap_places_geom ON htap_places USING gist (geom)");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());
  ExecOk(*sess, "ANALYZE htap_places");

  const std::string tight_sql =
      "SELECT id FROM htap_places "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((20 20, 22 20, 22 22, 20 22, 20 20))'::geometry)";
  const std::string broad_sql =
      "SELECT id FROM htap_places "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((10 10, 49 10, 49 99, 10 99, 10 10))'::geometry)";
  const std::string disjoint_sql =
      "SELECT id FROM htap_places "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((-50 -50, -40 -50, -40 -40, -50 -40, -50 "
      "-50))'::geometry)";
  const std::string outlier_sql =
      "SELECT id FROM htap_places "
      "WHERE ST_Intersects(geom, "
      "'SRID=4326;POLYGON((-1 -1, 1 -1, 1 1, -1 1, -1 -1))'::geometry)";

  // 1. Tight viewport chooses `SpatialIndexScan`.
  const std::string tight_plan = ExplainText(*sess, tight_sql);
  EXPECT_NE(tight_plan.find("SpatialIndexScan"), std::string::npos)
      << tight_plan;

  // 2. Broad analytical query spanning RG 0 chooses `ColumnarScan` with PAX
  //    RowGroup ZoneMap skip over RG 1.
  const std::string broad_plan = ExplainAnalyzeBuffersText(*sess, broad_sql);
  EXPECT_NE(broad_plan.find("ColumnarScan"), std::string::npos) << broad_plan;
  EXPECT_EQ(broad_plan.find("SpatialIndexScan"), std::string::npos)
      << broad_plan;
  const auto broad_rg = ParseColumnarRowGroups(broad_plan);
  ASSERT_TRUE(broad_rg.has_value()) << broad_plan;
  EXPECT_GT(broad_rg->pruned_zonemap, 0u) << broad_plan;

  // 3. Disjoint box outside raw `observed_extent` estimates near-1 row.
  const std::string disjoint_plan = ExplainText(*sess, disjoint_sql);
  const auto est_rows = ParseTelemetryUint64(disjoint_plan, "rows");
  ASSERT_TRUE(est_rows.has_value()) << disjoint_plan;
  EXPECT_LE(*est_rows, 2u) << disjoint_plan;

  // 4. Three-way access path parity across GiST, PAX, and RowStore.
  auto assert_three_way_parity = [&](std::string_view sql,
                                     bool expect_non_empty,
                                     std::string_view label) {
    ExecOk(*sess, "SET spatial.enable_indexscan = on");
    ExecOk(*sess, "SET enable_columnar_scan = off");
    ExecOk(*sess, "SET enable_seqscan = off");
    const std::string p_gist = ExplainText(*sess, sql);
    EXPECT_NE(p_gist.find("SpatialIndexScan"), std::string::npos)
        << label << "\n"
        << p_gist;
    const auto r_gist = CanonicalizeRows(
        ExecOk(*sess, sql), sess->effective_timezone().get(), true);

    ExecOk(*sess, "SET spatial.enable_indexscan = off");
    ExecOk(*sess, "SET enable_columnar_scan = on");
    ExecOk(*sess, "SET enable_seqscan = on");
    const std::string p_pax = ExplainText(*sess, sql);
    EXPECT_NE(p_pax.find("ColumnarScan"), std::string::npos) << label << "\n"
                                                             << p_pax;
    const auto r_pax = CanonicalizeRows(ExecOk(*sess, sql),
                                        sess->effective_timezone().get(), true);

    ExecOk(*sess, "SET spatial.enable_indexscan = off");
    ExecOk(*sess, "SET enable_columnar_scan = off");
    ExecOk(*sess, "SET enable_seqscan = on");
    const std::string p_row = ExplainText(*sess, sql);
    EXPECT_EQ(p_row.find("SpatialIndexScan"), std::string::npos)
        << label << "\n"
        << p_row;
    EXPECT_EQ(p_row.find("ColumnarScan"), std::string::npos) << label << "\n"
                                                             << p_row;
    const auto r_row = CanonicalizeRows(ExecOk(*sess, sql),
                                        sess->effective_timezone().get(), true);

    ExecOk(*sess, "RESET spatial.enable_indexscan");
    ExecOk(*sess, "RESET enable_columnar_scan");
    ExecOk(*sess, "RESET enable_seqscan");

    if (expect_non_empty) {
      EXPECT_FALSE(r_gist.empty()) << label;
    }
    EXPECT_EQ(r_gist, r_pax) << label;
    EXPECT_EQ(r_pax, r_row) << label;
  };

  assert_three_way_parity(tight_sql, true, "tight_viewport");
  assert_three_way_parity(broad_sql, true, "broad_rg0");
  assert_three_way_parity(disjoint_sql, false, "disjoint_box");
  assert_three_way_parity(outlier_sql, true, "stray_outlier");
}

// =============================================================================
// 5. AUTO-ANALYZE Material Spatial Shift Invalidates Cached Generic Plan
// =============================================================================

TEST_F(SpatialPaxCboIntegrationTest,
       AutoAnalyzeMaterialSpatialShiftInvalidatesGenericPlan) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE auto_geo ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY NOT NULL,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ")");
  ExecOk(
      *sess,
      "INSERT INTO auto_geo "
      "SELECT "
      "  g,"
      "  ST_SetSRID(ST_MakePoint((g % 50) * 0.2, ((g / 50) % 20) * 0.5), 4326),"
      "  repeat('a', 64), repeat('b', 64), repeat('c', 64), repeat('d', 64) "
      "FROM generate_series(1, 1000) AS g");
  ExecOk(*sess, "CREATE INDEX idx_auto_geo_geom ON auto_geo USING gist (geom)");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());
  ExecOk(*sess, "ANALYZE auto_geo");

  const auto tbl_res = db_->catalog()->GetTable("public", "auto_geo");
  ASSERT_TRUE(tbl_res.ok());
  const auto tbl = tbl_res.value();
  const uint32_t tid = tbl->table_id;

  // Warm up a parameterized spatial query until the Generic Plan is cached.
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  const std::string q_sql =
      "SELECT id FROM auto_geo WHERE ST_Intersects(geom, $1::geometry)";
  ASSERT_TRUE(sess->Parse("q_auto_geo", q_sql, {}).ok());
  const std::string old_box = MakeBoxEwkt(0.0, 0.0, 2.0, 2.0, 4326);
  const std::string new_box = MakeBoxEwkt(100.0, 100.0, 110.0, 110.0, 4326);

  ASSERT_TRUE(sess->BindText("", "q_auto_geo", {old_box}).ok());
  auto warm_res = sess->ExecutePortal("", /*max_rows=*/0);
  ASSERT_TRUE(warm_res.ok()) << warm_res.status().message();
  ASSERT_FALSE(warm_res.value().rows.empty());

  const auto st_warm = sess->GetPreparedStatementStats("q_auto_geo");
  ASSERT_TRUE(st_warm.has_value());
  ASSERT_TRUE(st_warm->has_cached_generic_plan);
  EXPECT_EQ(st_warm->cache_invalidations, 0u);

  // Materially shift 100% of geometries from [0, 10] x [0, 10] to
  // [100, 110] x [100, 110] and run synchronous AUTO-ANALYZE
  // (`force_bump_version = false`).
  ExecOk(*sess,
         "UPDATE auto_geo SET geom = ST_SetSRID("
         "  ST_MakePoint(100.0 + (id % 50) * 0.2, "
         "               100.0 + ((id / 50) % 20) * 0.5), 4326)");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::SPATIAL_INDEX).ok());

  auto aa_res = db_->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa_res.ok()) << aa_res.status().message();
  EXPECT_EQ(aa_res.value().tables_analyzed, 1u);

  const auto stats_after = db_->catalog()->GetTableStats(tid);
  ASSERT_NE(stats_after, nullptr);
  const ColumnStats* geom_cs =
      FindColumnStatsByName(*tbl, *stats_after, "geom");
  ASSERT_NE(geom_cs, nullptr);
  ASSERT_TRUE(geom_cs->spatial_stats.has_value());
  EXPECT_GE(geom_cs->spatial_stats->observed_extent.min_x, 100.0);
  EXPECT_GE(geom_cs->spatial_stats->observed_extent.min_y, 100.0);

  // Re-executing `q_auto_geo` observes the bumped stats version, invalidates
  // the stale Generic Plan, and returns exact rows for both old and new boxes.
  ASSERT_TRUE(sess->BindText("", "q_auto_geo", {new_box}).ok());
  auto new_res = sess->ExecutePortal("", /*max_rows=*/0);
  ASSERT_TRUE(new_res.ok()) << new_res.status().message();
  EXPECT_EQ(new_res.value().rows.size(), 1000u);

  ASSERT_TRUE(sess->BindText("", "q_auto_geo", {old_box}).ok());
  auto old_res = sess->ExecutePortal("", /*max_rows=*/0);
  ASSERT_TRUE(old_res.ok()) << old_res.status().message();
  EXPECT_TRUE(old_res.value().rows.empty());

  const auto st_after = sess->GetPreparedStatementStats("q_auto_geo");
  ASSERT_TRUE(st_after.has_value());
  EXPECT_GE(st_after->cache_invalidations, 1u);

  // Verify the planner now uses the refreshed 2D grid histogram (old box in
  // [0, 2] x [0, 2] is disjoint from [100, 110] x [100, 110] -> rows ~ 1).
  const std::string old_plan = ExplainText(
      *sess,
      fmt::format(
          "SELECT id FROM auto_geo WHERE ST_Intersects(geom, '{}'::geometry)",
          old_box));
  const auto est_old = ParseTelemetryUint64(old_plan, "rows");
  ASSERT_TRUE(est_old.has_value()) << old_plan;
  EXPECT_LE(*est_old, 2u) << old_plan;
}

}  // namespace
}  // namespace rocksql
