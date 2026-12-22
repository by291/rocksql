// =============================================================================
// tests/integration/spatial_join_integration_test.cpp
// =============================================================================
//
// End-to-end HTAP SQL integration suite for Spatial Stage 3B (`SPATIAL_JOIN`):
//   1. `DifferentialParityAllPredicatesJoinTypesToastAndPax`:
//      Runs all 12 spatial predicates across all 6 relational join types
//      (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) on PAX tables
//      (`columnar_mode = 'replica'`) containing `NULL`s, `EMPTY` geometries
//      (`ST_Equals(EMPTY, EMPTY)`), and >4 KiB `TOAST`ed polygons, asserting
//      100% sorted multiset parity between `spatial.enable_join = on`
//      (`SpatialJoin`) and `spatial.enable_join = off` (`NestedLoopJoin`).
//   2. `ParallelMorselProbeAndPreparedGeometryTelemetry`:
//      Exercises morsel-driven parallel point-in-polygon probe
//      (`max_parallel_workers_per_gather = 4`) over multi-vertex polygons
//      (>= 32 vertices), asserting exact parity and verifying `EXPLAIN
//      (ANALYZE, BUFFERS)` reports `SpatialJoin`, `rtree_nodes=`,
//      `bbox_candidates=`, and `prepared_hits= > 0`.
//   3. `OutOfCoreBlockSpillAllSixJoinTypesAndMemoryReclaim`:
//      Lowers `work_mem = '64kB'` to trigger frame-aligned block spill across
//      all 6 join types, verifying exact parity, `spill=` in `EXPLAIN ANALYZE`,
//      zero `RootMemoryPool` leak, and zero leftover `.spill` files.
//   4. `StrictFaultParitySridGeoMultiTenantRadiiAndAntimeridian`:
//      Verifies `22023` fault parity on mixed SRID pure joins, Branch B
//      residual-first multi-tenant isolation (no false `22023`, real `22023`
//      on conflicting tenant match), invalid spherical lat/lon and non-4326
//      SRID, `NaN` / `< 0` / `+Inf` / `NULL` / probe-column / build-column
//      radii, and antimeridian `ST_DWithinSphere` with zero duplicates.
//   5. `CboSixWayCrossoverThreeWayTypmodReorderAndPlanCache`:
//      Verifies 6-way mixed equi + spatial crossover (`HashJoin` on high-NDV
//      equi-key vs `SpatialJoin` on low-NDV equi-key), 3-way typmod-safe DPhyp
//      reordering vs syntactic pinning (bare `GEOMETRY` and `ST_DWithinSphere`),
//      and prepared-statement generic plan cache reaction to
//      `spatial.enable_join` toggles.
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
#include "common/types/geometry_codec.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/key_codec.hpp"
#include "storage/scan_options.hpp"
#include "storage/storage_access.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr double kTwoPi = 6.28318530717958647692;

// -----------------------------------------------------------------------------
// Geometry Literal & Result Canonicalization Helpers
// -----------------------------------------------------------------------------

std::string MakePointEwkt(double x, double y, int32_t srid = 4326) {
  return fmt::format("SRID={};POINT({:.6f} {:.6f})", srid, x, y);
}

std::string MakeBoxEwkt(double min_x, double min_y, double max_x, double max_y,
                        int32_t srid = 4326) {
  return fmt::format(
      "SRID={};POLYGON(({:.6f} {:.6f}, {:.6f} {:.6f}, {:.6f} {:.6f}, "
      "{:.6f} {:.6f}, {:.6f} {:.6f}))",
      srid, min_x, min_y, max_x, min_y, max_x, max_y, min_x, max_y, min_x,
      min_y);
}

std::string MakeLineEwkt(double x1, double y1, double x2, double y2,
                         int32_t srid = 4326) {
  return fmt::format("SRID={};LINESTRING({:.6f} {:.6f}, {:.6f} {:.6f})", srid,
                     x1, y1, x2, y2);
}

// Builds a valid closed star-like polygon ring with `num_segments + 1` vertices
// whose mantissas resist compression so `RSG1` reliably exceeds TOAST threshold
// (> 4 KiB at 360+ segments).
std::string MakeMultiVertexPolygonEwkt(size_t num_segments, double cx,
                                       double cy, double radius_base,
                                       int32_t srid = 4326) {
  std::string out = fmt::format("SRID={};POLYGON((", srid);
  double first_x = 0.0;
  double first_y = 0.0;
  for (size_t i = 0; i < num_segments; ++i) {
    const double angle =
        (kTwoPi * static_cast<double>(i)) / static_cast<double>(num_segments);
    const double r = radius_base * (1.0 + 0.14 * std::sin(7.0 * angle) +
                                    0.002 * static_cast<double>(i % 13));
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

// Extracts the indented subtree belonging to the inner (second) `SpatialJoin`
// node inside a 3-way join `EXPLAIN` plan, stopping before any sibling line at
// equal or shallower indentation.
std::string ExtractInnerSpatialJoinSubtree(std::string_view plan_text) {
  const size_t first_pos = plan_text.find("SpatialJoin");
  if (first_pos == std::string_view::npos) {
    return {};
  }
  const size_t second_pos = plan_text.find("SpatialJoin", first_pos + 1);
  if (second_pos == std::string_view::npos) {
    return {};
  }

  size_t line_start = plan_text.rfind('\n', second_pos);
  line_start = (line_start == std::string_view::npos) ? 0 : line_start + 1;
  const size_t base_indent =
      plan_text.find_first_not_of(' ', line_start) - line_start;

  size_t line_end = plan_text.find('\n', line_start);
  if (line_end == std::string_view::npos) {
    return std::string(plan_text.substr(line_start));
  }
  std::string out(plan_text.substr(line_start, line_end - line_start + 1));

  size_t cur = line_end + 1;
  while (cur < plan_text.size()) {
    size_t next_end = plan_text.find('\n', cur);
    if (next_end == std::string_view::npos) {
      next_end = plan_text.size();
    }
    const std::string_view line = plan_text.substr(cur, next_end - cur);
    const size_t first_non_space = line.find_first_not_of(' ');
    if (first_non_space == std::string_view::npos) {
      cur = (next_end < plan_text.size()) ? next_end + 1 : next_end;
      continue;
    }
    if (first_non_space <= base_indent) {
      break;
    }
    out.append(line);
    out.push_back('\n');
    cur = (next_end < plan_text.size()) ? next_end + 1 : next_end;
  }
  return out;
}

// -----------------------------------------------------------------------------
// Integration Test Fixture
// -----------------------------------------------------------------------------

class SpatialJoinIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ =
        fs::temp_directory_path() /
        fmt::format("rocksql_spatial_join_integ_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
    OpenDb(/*worker_threads=*/4);
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
  }

  void OpenDb(uint32_t worker_threads) {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.worker_threads = worker_threads;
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

  size_t CountSpillFiles() const {
    const fs::path spill_path = db_->spill_dir();
    std::error_code ec;
    if (spill_path.empty() || !fs::exists(spill_path, ec)) {
      return 0;
    }
    size_t count = 0;
    for (const auto& entry : fs::directory_iterator(spill_path, ec)) {
      if (entry.is_regular_file(ec) &&
          entry.path().filename().string().ends_with(".spill")) {
        ++count;
      }
    }
    return count;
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

  // Runs `sql` with `spatial.enable_join = on` and `off`, verifying:
  //   1. `SpatialJoin` appears in `EXPLAIN` when `on` (and optional
  //      `expected_plan_substr` matches).
  //   2. `SpatialJoin` disappears (falling back to `NestedLoopJoin` when
  //      `require_nlj_when_off` is true) when `off`.
  //   3. Sorted multiset rows match identically.
  QueryResult AssertSpatialJoinParity(
      Session& sess, std::string_view sql, std::string_view label,
      bool require_nlj_when_off = true, bool require_non_empty = false,
      std::string_view expected_plan_substr = {}) {
    ExecOk(sess, "SET spatial.enable_join = on");
    const std::string plan_on = ExplainText(sess, sql);
    EXPECT_NE(plan_on.find("SpatialJoin"), std::string::npos)
        << label << "\nExpected SpatialJoin for SQL:\n  " << sql << "\nPlan:\n"
        << plan_on;
    if (!expected_plan_substr.empty()) {
      EXPECT_NE(plan_on.find(expected_plan_substr), std::string::npos)
          << label << "\nMissing '" << expected_plan_substr << "' in plan:\n"
          << plan_on;
    }
    QueryResult on_qr = ExecOk(sess, sql);

    ExecOk(sess, "SET spatial.enable_join = off");
    const std::string plan_off = ExplainText(sess, sql);
    EXPECT_EQ(plan_off.find("SpatialJoin"), std::string::npos)
        << label << "\nUnexpected SpatialJoin when disabled:\n"
        << plan_off;
    if (require_nlj_when_off) {
      EXPECT_NE(plan_off.find("NestedLoopJoin"), std::string::npos)
          << label << "\nExpected NestedLoopJoin fallback:\n"
          << plan_off;
    }
    QueryResult off_qr = ExecOk(sess, sql);
    ExecOk(sess, "SET spatial.enable_join = on");

    if (require_non_empty) {
      EXPECT_FALSE(on_qr.rows.empty())
          << label << "\nExpected non-empty result for SQL:\n  " << sql;
    }
    const TimeZoneSpec* tz = sess.effective_timezone().get();
    EXPECT_EQ(CanonicalizeRows(on_qr, tz, /*sorted=*/true),
              CanonicalizeRows(off_qr, tz, /*sorted=*/true))
        << label << "\nParity mismatch for SQL:\n  " << sql << "\nPlan on:\n"
        << plan_on << "\nPlan off:\n"
        << plan_off;
    return on_qr;
  }

  void AssertSpatialJoinFaultParity(Session& sess, std::string_view sql,
                                    SqlState expected_state,
                                    std::string_view label) {
    ExecOk(sess, "SET spatial.enable_join = on");
    const std::string plan_on = ExplainText(sess, sql);
    EXPECT_NE(plan_on.find("SpatialJoin"), std::string::npos)
        << label << "\nExpected SpatialJoin for fault SQL:\n  " << sql
        << "\nPlan:\n"
        << plan_on;
    const Status st_on = ExecErr(sess, sql);
    EXPECT_EQ(st_on.sql_state(), expected_state)
        << label << "\nSpatialJoin unexpected SQLSTATE msg=" << st_on.message();

    ExecOk(sess, "SET spatial.enable_join = off");
    const std::string plan_off = ExplainText(sess, sql);
    EXPECT_EQ(plan_off.find("SpatialJoin"), std::string::npos)
        << label << "\nUnexpected SpatialJoin when disabled:\n"
        << plan_off;
    EXPECT_NE(plan_off.find("NestedLoopJoin"), std::string::npos)
        << label << "\nExpected NestedLoopJoin fallback:\n"
        << plan_off;
    const Status st_off = ExecErr(sess, sql);
    EXPECT_EQ(st_off.sql_state(), expected_state)
        << label
        << "\nNestedLoopJoin unexpected SQLSTATE msg=" << st_off.message();

    ExecOk(sess, "SET spatial.enable_join = on");
  }

  fs::path root_dir_;
  fs::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Differential Parity: All 12 Predicates x All 6 Join Types + TOAST + PAX
// =============================================================================

TEST_F(SpatialJoinIntegrationTest,
       DifferentialParityAllPredicatesJoinTypesToastAndPax) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE sj_left ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
         "        toast_threshold = 2048, toast_compression = 'zstd')");
  ExecOk(*sess,
         "CREATE TABLE sj_right ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY,"
         "  pad1 TEXT, pad2 TEXT, pad3 TEXT, pad4 TEXT"
         ") WITH (columnar_mode = 'replica', columnar_compression = 'zstd', "
         "        toast_threshold = 2048, toast_compression = 'zstd')");

  // Populate 48 left rows and 44 right rows covering points, linestrings,
  // polygons (including boundary-touching, overlapping, and hole cases),
  // >4 KiB TOASTed polygons (360 segments), EMPTY geometries, and SQL NULLs.
  auto populate_table = [&](std::string_view table_name, int total_rows,
                            double shift) {
    std::string sql = fmt::format("INSERT INTO {} VALUES ", table_name);
    bool first = true;
    auto add_row = [&](int id, std::string_view geom_sql) {
      if (!first) {
        sql += ", ";
      }
      first = false;
      fmt::format_to(
          std::back_inserter(sql),
          "({}, {}, repeat('a', 64), repeat('b', 64), repeat('c', 64), "
          "repeat('d', 64))",
          id, geom_sql);
    };

    for (int id = 1; id <= total_rows; ++id) {
      if (id <= 12) {
        const double x = static_cast<double>((id - 1) % 4) * 2.0 + shift;
        const double y = static_cast<double>((id - 1) / 4) * 2.0;
        add_row(id, fmt::format("'{}'", MakePointEwkt(x, y, 4326)));
      } else if (id <= 20) {
        const double y = static_cast<double>(id - 13) * 1.5;
        add_row(id,
                fmt::format("'{}'", MakeLineEwkt(-1.0 + shift, y, 9.0 + shift,
                                                 y + 1.0, 4326)));
      } else if (id <= 32) {
        const double x0 = static_cast<double>((id - 21) % 4) * 2.0 + shift;
        const double y0 = static_cast<double>((id - 21) / 4) * 2.0;
        add_row(id, fmt::format("'{}'",
                                MakeBoxEwkt(x0, y0, x0 + 2.0, y0 + 2.0, 4326)));
      } else if (id <= 36) {
        // Large polygons (> 4 KiB RSG1) reliably externalized to TOAST.
        const double cx = 2.0 + static_cast<double>(id - 33) * 2.0 + shift;
        const double cy = 2.0 + static_cast<double>(id - 33) * 0.5;
        const std::string poly =
            MakeMultiVertexPolygonEwkt(360, cx, cy, 2.5, 4326);
        auto encoded = geometry_codec::ParseText(poly);
        ASSERT_TRUE(encoded.ok());
        ASSERT_GT(encoded.value().size(), 4u * 1024u);
        add_row(id, fmt::format("'{}'", poly));
      } else if (id <= 40) {
        const char* empty_ewkt = (id % 2 == 0) ? "'SRID=4326;POINT EMPTY'"
                                               : "'SRID=4326;POLYGON EMPTY'";
        add_row(id, empty_ewkt);
      } else {
        add_row(id, "NULL");
      }
    }
    ExecOk(*sess, sql);
  };

  populate_table("sj_left", 48, /*shift=*/0.0);
  populate_table("sj_right", 44, /*shift=*/0.5);

  ASSERT_EQ(ListLiveBlobKeysForTable("sj_left").size(), 4u);
  ASSERT_EQ(ListLiveBlobKeysForTable("sj_right").size(), 4u);
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE sj_left");
  ExecOk(*sess, "ANALYZE sj_right");

  // Confirm PAX `ColumnarScan` feeds `SpatialJoin` directly.
  {
    const std::string pax_plan = ExplainAnalyzeBuffersText(
        *sess,
        "SELECT a.id, b.id FROM sj_left a INNER JOIN sj_right b "
        "ON ST_Intersects(a.geom, b.geom)");
    EXPECT_NE(pax_plan.find("SpatialJoin"), std::string::npos) << pax_plan;
    EXPECT_NE(pax_plan.find("ColumnarScan"), std::string::npos) << pax_plan;
  }

  struct PredSpec {
    std::string_view label;
    std::string_view on_expr;
  };
  const std::vector<PredSpec> kPreds = {
      {"bbox_overlaps", "a.geom && b.geom"},
      {"st_intersects", "ST_Intersects(a.geom, b.geom)"},
      {"st_contains", "ST_Contains(a.geom, b.geom)"},
      {"st_within", "ST_Within(a.geom, b.geom)"},
      {"st_covers", "ST_Covers(a.geom, b.geom)"},
      {"st_coveredby", "ST_CoveredBy(a.geom, b.geom)"},
      {"st_touches", "ST_Touches(a.geom, b.geom)"},
      {"st_crosses", "ST_Crosses(a.geom, b.geom)"},
      {"st_overlaps", "ST_Overlaps(a.geom, b.geom)"},
      {"st_equals", "ST_Equals(a.geom, b.geom)"},
      {"st_dwithin", "ST_DWithin(a.geom, b.geom, 1.5)"},
      {"st_dwithinsphere", "ST_DWithinSphere(a.geom, b.geom, 60000.0)"},
  };

  for (const PredSpec& pred : kPreds) {
    for (std::string_view jt : {"INNER", "LEFT", "RIGHT", "FULL"}) {
      const std::string sql = fmt::format(
          "SELECT a.id, b.id FROM sj_left a {} JOIN sj_right b ON {}", jt,
          pred.on_expr);
      AssertSpatialJoinParity(*sess, sql, fmt::format("{}_{}", pred.label, jt));
    }

    const std::string semi_sql = fmt::format(
        "SELECT a.id FROM sj_left a WHERE EXISTS ("
        "SELECT 1 FROM sj_right b WHERE {})",
        pred.on_expr);
    AssertSpatialJoinParity(*sess, semi_sql, fmt::format("{}_SEMI", pred.label),
                            /*require_nlj_when_off=*/true,
                            /*require_non_empty=*/false, "SpatialJoin [SEMI]");

    const std::string anti_sql = fmt::format(
        "SELECT a.id FROM sj_left a WHERE NOT EXISTS ("
        "SELECT 1 FROM sj_right b WHERE {})",
        pred.on_expr);
    AssertSpatialJoinParity(*sess, anti_sql, fmt::format("{}_ANTI", pred.label),
                            /*require_nlj_when_off=*/true,
                            /*require_non_empty=*/false, "SpatialJoin [ANTI]");
  }

  // Explicitly verify `ST_Equals(EMPTY, EMPTY)` matches all 16 EMPTY pairs
  // (without pushing `id BETWEEN 37 AND 40` down into a 3-row IndexScan).
  {
    const QueryResult empty_qr = AssertSpatialJoinParity(
        *sess,
        "SELECT a.id, b.id FROM sj_left a INNER JOIN sj_right b "
        "ON ST_Equals(a.geom, b.geom)",
        "st_equals_empty_pairs", /*require_nlj_when_off=*/true,
        /*require_non_empty=*/true);
    size_t empty_pair_count = 0;
    for (const auto& row : empty_qr.rows) {
      ASSERT_GE(row.size(), 2u);
      const int32_t lid = row[0].GetInt4();
      const int32_t rid = row[1].GetInt4();
      if (lid >= 37 && lid <= 40 && rid >= 37 && rid <= 40) {
        ++empty_pair_count;
      }
    }
    EXPECT_EQ(empty_pair_count, 16u);
  }
}

// =============================================================================
// 2. Parallel Morsel Probe & PreparedGeometryLruCache Telemetry
// =============================================================================

TEST_F(SpatialJoinIntegrationTest,
       ParallelMorselProbeAndPreparedGeometryTelemetry) {
  auto sess = db_->CreateSession();
  ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");

  ExecOk(*sess,
         "CREATE TABLE pip_polys ("
         "  poly_id INT PRIMARY KEY,"
         "  geom GEOMETRY(Polygon, 4326) NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE TABLE pip_pts ("
         "  pt_id INT PRIMARY KEY,"
         "  geom GEOMETRY(Point, 4326) NOT NULL"
         ")");

  // 40 polygons each with 48 segments (>= 32 vertices, WKB > 128 bytes so
  // `PreparedGeometryLruCache` caches every build polygon across probes).
  {
    std::string poly_sql = "INSERT INTO pip_polys VALUES ";
    for (int i = 0; i < 40; ++i) {
      if (i > 0) {
        poly_sql += ", ";
      }
      const double cx = static_cast<double>(i % 8) * 2.5;
      const double cy = static_cast<double>(i / 8) * 2.5;
      const std::string poly =
          MakeMultiVertexPolygonEwkt(48, cx, cy, 1.0, 4326);
      auto encoded = geometry_codec::ParseText(poly);
      ASSERT_TRUE(encoded.ok());
      ASSERT_GE(geometry_codec::WkbSlice(encoded.value()).size(), 128u);
      fmt::format_to(std::back_inserter(poly_sql), "({}, '{}')", i + 1, poly);
    }
    ExecOk(*sess, poly_sql);
  }

  // 5,000 points (> `min_parallel_rows = 4096`) spanning the polygon grid so
  // morsel-driven parallel probing activates with worker-local prepared caches.
  ExecOk(*sess,
         "INSERT INTO pip_pts "
         "SELECT "
         "  g,"
         "  ST_SetSRID(ST_MakePoint(((g - 1) % 100) * 0.20, "
         "                          (((g - 1) / 100) % 50) * 0.24), 4326) "
         "FROM generate_series(1, 5000) AS g");
  ExecOk(*sess, "ANALYZE pip_polys");
  ExecOk(*sess, "ANALYZE pip_pts");

  const std::string sql =
      "SELECT p.pt_id, g.poly_id FROM pip_pts p INNER JOIN pip_polys g "
      "ON ST_Contains(g.geom, p.geom)";

  const std::string plan_analyze = ExplainAnalyzeBuffersText(*sess, sql);
  EXPECT_NE(plan_analyze.find("SpatialJoin"), std::string::npos)
      << plan_analyze;
  const auto rtree_nodes = ParseTelemetryUint64(plan_analyze, "rtree_nodes");
  const auto bbox_cands = ParseTelemetryUint64(plan_analyze, "bbox_candidates");
  const auto prep_hits = ParseTelemetryUint64(plan_analyze, "prepared_hits");
  const auto workers = ParseTelemetryUint64(plan_analyze, "workers");
  ASSERT_TRUE(rtree_nodes.has_value()) << plan_analyze;
  ASSERT_TRUE(bbox_cands.has_value()) << plan_analyze;
  ASSERT_TRUE(prep_hits.has_value()) << plan_analyze;
  ASSERT_TRUE(workers.has_value()) << plan_analyze;
  EXPECT_GT(*rtree_nodes, 0u) << plan_analyze;
  EXPECT_GT(*bbox_cands, 0u) << plan_analyze;
  EXPECT_GT(*prep_hits, 0u) << plan_analyze;
  EXPECT_GE(*workers, 2u) << plan_analyze;

  AssertSpatialJoinParity(*sess, sql, "parallel_pip_parity",
                          /*require_nlj_when_off=*/true,
                          /*require_non_empty=*/true);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
}

// =============================================================================
// 3. Out-of-Core Block Spill Across All 6 Join Types & Zero Memory/File Leak
// =============================================================================

TEST_F(SpatialJoinIntegrationTest,
       OutOfCoreBlockSpillAllSixJoinTypesAndMemoryReclaim) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE spill_a ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY,"
         "  payload TEXT NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE TABLE spill_b ("
         "  id INT PRIMARY KEY,"
         "  geom GEOMETRY,"
         "  payload TEXT NOT NULL"
         ")");

  // ~320 rows each with 16-segment polygons and 600-byte payload (~250+ KiB
  // per table), forcing multi-block spill under `work_mem = '64kB'`.
  auto load_spill_table = [&](std::string_view table_name, int count,
                              double shift) {
    std::string sql = fmt::format("INSERT INTO {} VALUES ", table_name);
    for (int i = 1; i <= count; ++i) {
      if (i > 1) {
        sql += ", ";
      }
      std::string geom_sql;
      if (i % 50 == 0) {
        geom_sql = "NULL";
      } else if (i % 25 == 0) {
        geom_sql = "'SRID=4326;POINT EMPTY'";
      } else {
        const double cx = static_cast<double>(i % 20) * 1.2 + shift;
        const double cy = static_cast<double>((i / 20) % 20) * 1.2;
        geom_sql = fmt::format(
            "'{}'", MakeMultiVertexPolygonEwkt(16, cx, cy, 0.75, 4326));
      }
      fmt::format_to(std::back_inserter(sql), "({}, {}, repeat('p', 600))", i,
                     geom_sql);
    }
    ExecOk(*sess, sql);
  };

  load_spill_table("spill_a", 320, /*shift=*/0.0);
  load_spill_table("spill_b", 280, /*shift=*/0.6);
  ExecOk(*sess, "ANALYZE spill_a");
  ExecOk(*sess, "ANALYZE spill_b");

  ExecOk(*sess, "SET work_mem = '64kB'");

  struct SpillCase {
    std::string_view label;
    std::string_view sql;
  };
  const std::vector<SpillCase> kCases = {
      {"spill_inner",
       "SELECT a.id, b.id FROM spill_a a INNER JOIN spill_b b "
       "ON ST_Intersects(a.geom, b.geom)"},
      {"spill_left",
       "SELECT a.id, b.id FROM spill_a a LEFT JOIN spill_b b "
       "ON ST_Intersects(a.geom, b.geom)"},
      {"spill_right",
       "SELECT a.id, b.id FROM spill_a a RIGHT JOIN spill_b b "
       "ON ST_Intersects(a.geom, b.geom)"},
      {"spill_full",
       "SELECT a.id, b.id FROM spill_a a FULL JOIN spill_b b "
       "ON ST_Intersects(a.geom, b.geom)"},
      {"spill_semi",
       "SELECT a.id FROM spill_a a WHERE EXISTS ("
       "SELECT 1 FROM spill_b b WHERE ST_Intersects(a.geom, b.geom))"},
      {"spill_anti",
       "SELECT a.id FROM spill_a a WHERE NOT EXISTS ("
       "SELECT 1 FROM spill_b b WHERE ST_Intersects(a.geom, b.geom))"},
  };

  for (const SpillCase& tc : kCases) {
    ExecOk(*sess, "SET spatial.enable_join = on");
    const std::string plan = ExplainAnalyzeBuffersText(*sess, tc.sql);
    EXPECT_NE(plan.find("SpatialJoin"), std::string::npos) << tc.label << "\n"
                                                           << plan;
    EXPECT_NE(plan.find("spill="), std::string::npos)
        << tc.label << "\nExpected block spill telemetry:\n"
        << plan;

    AssertSpatialJoinParity(*sess, tc.sql, tc.label,
                            /*require_nlj_when_off=*/true,
                            /*require_non_empty=*/true);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u) << tc.label;
    EXPECT_EQ(CountSpillFiles(), 0u) << tc.label;
  }

  ExecOk(*sess, "RESET work_mem");
}

// =============================================================================
// 4. Fault Parity: SRID, Multi-Tenant, Geo Bounds, Radii & Antimeridian
// =============================================================================

TEST_F(SpatialJoinIntegrationTest,
       StrictFaultParitySridGeoMultiTenantRadiiAndAntimeridian) {
  auto sess = db_->CreateSession();

  // --- 4a. Mixed SRID pure spatial join -> 22023 ----------------------------
  ExecOk(*sess,
         "CREATE TABLE srid_a (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE srid_b (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO srid_a "
         "SELECT g, ST_SetSRID(ST_MakePoint(g * 0.1, 0.0), 4326) "
         "FROM generate_series(1, 32) AS g");
  ExecOk(*sess,
         "INSERT INTO srid_b "
         "SELECT g, ST_SetSRID(ST_MakePoint(g * 0.1, 0.0), 3857) "
         "FROM generate_series(1, 32) AS g");
  ExecOk(*sess, "ANALYZE srid_a");
  ExecOk(*sess, "ANALYZE srid_b");

  AssertSpatialJoinFaultParity(
      *sess,
      "SELECT a.id, b.id FROM srid_a a INNER JOIN srid_b b "
      "ON ST_Intersects(a.geom, b.geom)",
      SqlState::INVALID_PARAMETER_VALUE, "mixed_srid_pure_join");

  // --- 4b. Multi-tenant Branch B: disjoint tenants succeed, conflict errors --
  ExecOk(*sess,
         "CREATE TABLE mt_a (id INT PRIMARY KEY, tenant INT NOT NULL, "
         "geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE mt_b (id INT PRIMARY KEY, tenant INT NOT NULL, "
         "geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO mt_a "
         "SELECT g, CASE WHEN g <= 200 THEN 1 ELSE 2 END, "
         "  ST_SetSRID(ST_MakePoint((g % 20) * 0.5, (g / 20) * 0.5), "
         "             CASE WHEN g <= 200 THEN 4326 ELSE 3857 END) "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess,
         "INSERT INTO mt_b "
         "SELECT g, CASE WHEN g <= 200 THEN 1 ELSE 2 END, "
         "  ST_SetSRID(ST_MakePoint((g % 20) * 0.5, (g / 20) * 0.5), "
         "             CASE WHEN g <= 200 THEN 4326 ELSE 3857 END) "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess, "ANALYZE mt_a");
  ExecOk(*sess, "ANALYZE mt_b");

  AssertSpatialJoinParity(
      *sess,
      "SELECT a.id, b.id FROM mt_a a INNER JOIN mt_b b "
      "ON a.tenant = b.tenant AND ST_Intersects(a.geom, b.geom)",
      "multi_tenant_isolated_no_false_22023",
      /*require_nlj_when_off=*/false, /*require_non_empty=*/true);

  // Add tenant 3 with conflicting SRIDs across matching tenant rows -> 22023.
  ExecOk(*sess, "INSERT INTO mt_a VALUES (999, 3, 'SRID=4326;POINT(1.0 1.0)')");
  ExecOk(*sess, "INSERT INTO mt_b VALUES (999, 3, 'SRID=3857;POINT(1.0 1.0)')");
  ExecOk(*sess, "SET enable_hashjoin = off");
  ExecOk(*sess, "SET enable_mergejoin = off");
  AssertSpatialJoinFaultParity(
      *sess,
      "SELECT a.id, b.id FROM mt_a a INNER JOIN mt_b b "
      "ON a.tenant = b.tenant AND ST_Intersects(a.geom, b.geom)",
      SqlState::INVALID_PARAMETER_VALUE, "multi_tenant_conflict_real_22023");
  ExecOk(*sess, "RESET enable_hashjoin");
  ExecOk(*sess, "RESET enable_mergejoin");

  // --- 4c. Spherical bounds & non-4326 SRID -> 22023 --------------------------
  ExecOk(*sess,
         "CREATE TABLE geo_bad (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE geo_ok (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO geo_bad "
         "SELECT g, ST_SetSRID(ST_MakePoint(CASE WHEN g = 1 THEN 200.0 "
         "                                       ELSE g * 0.1 END, 0.0), 4326) "
         "FROM generate_series(1, 32) AS g");
  ExecOk(*sess,
         "INSERT INTO geo_ok "
         "SELECT g, ST_SetSRID(ST_MakePoint(g * 0.1, 0.0), 4326) "
         "FROM generate_series(1, 32) AS g");
  ExecOk(*sess, "ANALYZE geo_bad");
  ExecOk(*sess, "ANALYZE geo_ok");

  AssertSpatialJoinFaultParity(
      *sess,
      "SELECT a.id, b.id FROM geo_ok a INNER JOIN geo_bad b "
      "ON ST_DWithinSphere(a.geom, b.geom, 1000.0)",
      SqlState::INVALID_PARAMETER_VALUE, "spherical_invalid_lon_22023");
  AssertSpatialJoinFaultParity(
      *sess,
      "SELECT a.id, b.id FROM srid_b a INNER JOIN srid_b b "
      "ON ST_DWithinSphere(a.geom, b.geom, 1000.0)",
      SqlState::INVALID_PARAMETER_VALUE, "spherical_non_4326_srid_22023");

  // --- 4d. Radii edge cases: NaN, < 0, +Inf, NULL, probe-col, build-col -----
  ExecOk(*sess,
         "CREATE TABLE rad_a (id INT PRIMARY KEY, r FLOAT8, "
         "geom GEOMETRY(Point, 4326))");
  ExecOk(*sess,
         "CREATE TABLE rad_b (id INT PRIMARY KEY, r FLOAT8, "
         "geom GEOMETRY(Point, 4326))");
  ExecOk(*sess,
         "INSERT INTO rad_a "
         "SELECT g, CASE WHEN g % 7 = 0 THEN NULL WHEN g % 5 = 0 THEN -1.0 "
         "               ELSE 0.5 END, "
         "       CASE WHEN g % 11 = 0 THEN NULL "
         "            ELSE ST_SetSRID(ST_MakePoint(g * 0.2, 0.0), 4326) END "
         "FROM generate_series(1, 36) AS g");
  ExecOk(
      *sess,
      "INSERT INTO rad_b "
      "SELECT g, CASE WHEN g % 6 = 0 THEN NULL ELSE 0.6 END, "
      "       CASE WHEN g % 10 = 0 THEN 'SRID=4326;POINT EMPTY'::geometry "
      "            ELSE ST_SetSRID(ST_MakePoint(g * 0.2 + 0.1, 0.0), 4326) END "
      "FROM generate_series(1, 36) AS g");
  ExecOk(*sess, "ANALYZE rad_a");
  ExecOk(*sess, "ANALYZE rad_b");

  AssertSpatialJoinFaultParity(
      *sess,
      "SELECT a.id, b.id FROM rad_a a INNER JOIN rad_b b "
      "ON ST_DWithin(a.geom, b.geom, 'NaN'::float8)",
      SqlState::INVALID_PARAMETER_VALUE, "dwithin_nan_radius_22023");

  EXPECT_TRUE(AssertSpatialJoinParity(
                  *sess,
                  "SELECT a.id, b.id FROM rad_a a INNER JOIN rad_b b "
                  "ON ST_DWithin(a.geom, b.geom, -5.0)",
                  "dwithin_negative_radius")
                  .rows.empty());
  EXPECT_TRUE(AssertSpatialJoinParity(
                  *sess,
                  "SELECT a.id, b.id FROM rad_a a INNER JOIN rad_b b "
                  "ON ST_DWithin(a.geom, b.geom, NULL::float8)",
                  "dwithin_null_radius")
                  .rows.empty());
  // `+Inf` radius naturally produces a full non-NULL/non-EMPTY cross product,
  // so disable `enable_nestloop` on the `SpatialJoin` leg to exercise its
  // `+Inf` fast path directly against `NestedLoopJoin`.
  {
    const std::string inf_sql =
        "SELECT a.id, b.id FROM rad_a a INNER JOIN rad_b b "
        "ON ST_DWithin(a.geom, b.geom, 'Infinity'::float8)";
    ExecOk(*sess, "SET spatial.enable_join = on");
    ExecOk(*sess, "SET enable_nestloop = off");
    const std::string plan_on = ExplainText(*sess, inf_sql);
    EXPECT_NE(plan_on.find("SpatialJoin"), std::string::npos) << plan_on;
    const QueryResult on_qr = ExecOk(*sess, inf_sql);
    ExecOk(*sess, "SET enable_nestloop = on");
    ExecOk(*sess, "SET spatial.enable_join = off");
    const std::string plan_off = ExplainText(*sess, inf_sql);
    EXPECT_NE(plan_off.find("NestedLoopJoin"), std::string::npos) << plan_off;
    const QueryResult off_qr = ExecOk(*sess, inf_sql);
    ExecOk(*sess, "SET spatial.enable_join = on");

    const TimeZoneSpec* tz = sess->effective_timezone().get();
    EXPECT_FALSE(on_qr.rows.empty());
    EXPECT_EQ(CanonicalizeRows(on_qr, tz, /*sorted=*/true),
              CanonicalizeRows(off_qr, tz, /*sorted=*/true));
  }
  AssertSpatialJoinParity(*sess,
                          "SELECT a.id, b.id FROM rad_a a INNER JOIN rad_b b "
                          "ON ST_DWithin(a.geom, b.geom, a.r)",
                          "dwithin_left_column_radius",
                          /*require_nlj_when_off=*/true,
                          /*require_non_empty=*/true);
  AssertSpatialJoinParity(*sess,
                          "SELECT a.id, b.id FROM rad_a a INNER JOIN rad_b b "
                          "ON ST_DWithin(a.geom, b.geom, b.r)",
                          "dwithin_right_column_radius",
                          /*require_nlj_when_off=*/true,
                          /*require_non_empty=*/true);

  // Build-pinned radius on SEMI falls back cleanly to NestedLoopJoin.
  {
    const std::string semi_build_rad_sql =
        "SELECT a.id FROM rad_a a WHERE EXISTS ("
        "SELECT 1 FROM rad_b b WHERE ST_DWithin(a.geom, b.geom, b.r))";
    const std::string plan = ExplainText(*sess, semi_build_rad_sql);
    EXPECT_EQ(plan.find("SpatialJoin"), std::string::npos) << plan;
    EXPECT_NE(plan.find("NestedLoopJoin"), std::string::npos) << plan;
  }

  // --- 4e. Antimeridian `ST_DWithinSphere` across +/-179.9 with zero dups ---
  ExecOk(*sess,
         "CREATE TABLE am_a (id INT PRIMARY KEY, "
         "geom GEOMETRY(Point, 4326) NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE am_b (id INT PRIMARY KEY, "
         "geom GEOMETRY(Point, 4326) NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO am_a "
         "SELECT g, ST_SetSRID(ST_MakePoint("
         "  CASE WHEN g <= 16 THEN 179.90 + (g - 1) * 0.005 "
         "       ELSE -179.98 + (g - 17) * 0.005 END, "
         "  ((g - 1) % 4) * 0.01), 4326) "
         "FROM generate_series(1, 32) AS g");
  ExecOk(*sess,
         "INSERT INTO am_b "
         "SELECT g, ST_SetSRID(ST_MakePoint("
         "  CASE WHEN g <= 16 THEN -179.90 - (g - 1) * 0.005 "
         "       ELSE 179.98 - (g - 17) * 0.005 END, "
         "  ((g - 1) % 4) * 0.01), 4326) "
         "FROM generate_series(1, 32) AS g");
  ExecOk(*sess, "ANALYZE am_a");
  ExecOk(*sess, "ANALYZE am_b");

  const QueryResult am_qr = AssertSpatialJoinParity(
      *sess,
      "SELECT a.id, b.id FROM am_a a INNER JOIN am_b b "
      "ON ST_DWithinSphere(a.geom, b.geom, 50000.0)",
      "antimeridian_dwithinsphere_no_dups", /*require_nlj_when_off=*/true,
      /*require_non_empty=*/true);
  const auto am_lines = CanonicalizeRows(
      am_qr, sess->effective_timezone().get(), /*sorted=*/true);
  EXPECT_EQ(std::adjacent_find(am_lines.begin(), am_lines.end()),
            am_lines.end())
      << "Duplicate antimeridian ST_DWithinSphere emission detected";
}

// =============================================================================
// 5. CBO 6-Way Crossover, 3-Way Typmod Reordering & Prepared Plan Cache
// =============================================================================

TEST_F(SpatialJoinIntegrationTest,
       CboSixWayCrossoverThreeWayTypmodReorderAndPlanCache) {
  auto sess = db_->CreateSession();

  // --- 5a. 6-way mixed equi + spatial crossover -----------------------------
  ExecOk(*sess,
         "CREATE TABLE cbo_a ("
         "  id INT PRIMARY KEY,"
         "  region INT NOT NULL,"
         "  hi_key INT NOT NULL,"
         "  geom GEOMETRY(Polygon, 4326) NOT NULL"
         ")");
  ExecOk(*sess,
         "CREATE TABLE cbo_b ("
         "  id INT PRIMARY KEY,"
         "  region INT NOT NULL,"
         "  hi_key INT NOT NULL,"
         "  geom GEOMETRY(Polygon, 4326) NOT NULL"
         ")");

  auto load_cbo_table = [&](std::string_view name) {
    ExecOk(*sess,
           fmt::format(
               "INSERT INTO {} "
               "SELECT "
               "  g,"
               "  g % 5,"
               "  (g * 7919) % 10000,"
               "  ST_MakeEnvelope("
               "    ((g - 1) % 100) * 1.0, ((g - 1) / 100) * 1.0,"
               "    ((g - 1) % 100) * 1.0 + 0.5, ((g - 1) / 100) * 1.0 + 0.5,"
               "    4326) "
               "FROM generate_series(1, 4000) AS g",
               name));
    ExecOk(*sess, fmt::format("ANALYZE {}", name));
  };
  load_cbo_table("cbo_a");
  load_cbo_table("cbo_b");

  // High-NDV non-PK equi + spatial -> `HashJoin` wins.
  {
    const std::string hi_sql =
        "SELECT a.id, b.id FROM cbo_a a INNER JOIN cbo_b b "
        "ON a.hi_key = b.hi_key AND ST_Intersects(a.geom, b.geom)";
    const std::string hi_plan = ExplainText(*sess, hi_sql);
    EXPECT_NE(hi_plan.find("HashJoin"), std::string::npos) << hi_plan;
    EXPECT_EQ(hi_plan.find("SpatialJoin"), std::string::npos) << hi_plan;
  }

  // Low-NDV equi (`region`, NDV=5) + selective 2D spatial grid -> `SpatialJoin`.
  {
    const std::string lo_sql =
        "SELECT a.id, b.id FROM cbo_a a INNER JOIN cbo_b b "
        "ON a.region = b.region AND ST_Intersects(a.geom, b.geom)";
    const std::string lo_plan = ExplainText(*sess, lo_sql);
    EXPECT_NE(lo_plan.find("SpatialJoin"), std::string::npos) << lo_plan;
    EXPECT_EQ(lo_plan.find("HashJoin"), std::string::npos) << lo_plan;
  }

  // --- 5b. 3-way typmod-safe reordering vs bare / spherical pinning ---------
  ExecOk(*sess,
         "CREATE TABLE big_4326 (id INT PRIMARY KEY, "
         "geom GEOMETRY(Point, 4326) NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE med_4326 (id INT PRIMARY KEY, "
         "geom GEOMETRY(Polygon, 4326) NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE tiny_4326 (id INT PRIMARY KEY, "
         "geom GEOMETRY(Polygon, 4326) NOT NULL)");

  ExecOk(*sess,
         "CREATE TABLE big_bare (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE med_bare (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");
  ExecOk(*sess,
         "CREATE TABLE tiny_bare (id INT PRIMARY KEY, geom GEOMETRY NOT NULL)");

  ExecOk(*sess,
         "INSERT INTO big_4326 "
         "SELECT g, ST_SetSRID(ST_MakePoint((g % 50) * 1.0, (g / 50) * 1.0), "
         "                    4326) FROM generate_series(1, 2000) AS g");
  ExecOk(
      *sess,
      "INSERT INTO med_4326 "
      "SELECT g, ST_MakeEnvelope((g % 20) * 1.0, (g / 20) * 1.0, "
      "                          (g % 20) * 1.0 + 1.5, (g / 20) * 1.0 + 1.5, "
      "                          4326) FROM generate_series(1, 200) AS g");
  ExecOk(*sess,
         "INSERT INTO tiny_4326 "
         "SELECT g, ST_MakeEnvelope(g * 1.0, 0.0, g * 1.0 + 2.0, 2.0, 4326) "
         "FROM generate_series(1, 20) AS g");
  ExecOk(*sess, "INSERT INTO big_bare SELECT * FROM big_4326");
  ExecOk(*sess, "INSERT INTO med_bare SELECT * FROM med_4326");
  ExecOk(*sess, "INSERT INTO tiny_bare SELECT * FROM tiny_4326");

  for (std::string_view tbl : {"big_4326", "med_4326", "tiny_4326", "big_bare",
                               "med_bare", "tiny_bare"}) {
    ExecOk(*sess, fmt::format("ANALYZE {}", tbl));
  }

  // Matching typmod SRID 4326: DPhyp reorders to join `med_4326` and `tiny_4326`
  // before joining `big_4326`.
  {
    const std::string plan = ExplainText(
        *sess,
        "SELECT big_4326.id, med_4326.id, tiny_4326.id "
        "FROM big_4326 INNER JOIN med_4326 "
        "ON ST_Intersects(big_4326.geom, med_4326.geom) "
        "INNER JOIN tiny_4326 ON ST_Intersects(med_4326.geom, tiny_4326.geom)");
    const std::string inner = ExtractInnerSpatialJoinSubtree(plan);
    ASSERT_FALSE(inner.empty()) << plan;
    EXPECT_NE(inner.find("med_4326"), std::string::npos) << plan;
    EXPECT_NE(inner.find("tiny_4326"), std::string::npos) << plan;
    EXPECT_EQ(inner.find("big_4326"), std::string::npos) << plan;
  }

  // Bare `GEOMETRY` preserves syntactic `(big_bare JOIN med_bare) JOIN tiny_bare`.
  {
    const std::string plan = ExplainText(
        *sess,
        "SELECT big_bare.id, med_bare.id, tiny_bare.id "
        "FROM big_bare INNER JOIN med_bare "
        "ON ST_Intersects(big_bare.geom, med_bare.geom) "
        "INNER JOIN tiny_bare ON ST_Intersects(med_bare.geom, tiny_bare.geom)");
    const std::string inner = ExtractInnerSpatialJoinSubtree(plan);
    ASSERT_FALSE(inner.empty()) << plan;
    EXPECT_NE(inner.find("big_bare"), std::string::npos) << plan;
    EXPECT_NE(inner.find("med_bare"), std::string::npos) << plan;
    EXPECT_EQ(inner.find("tiny_bare"), std::string::npos) << plan;
  }

  // `ST_DWithinSphere` on typmod `4326` still preserves syntactic pinning.
  {
    const std::string plan = ExplainText(
        *sess,
        "SELECT big_4326.id, med_4326.id, tiny_4326.id "
        "FROM big_4326 INNER JOIN med_4326 "
        "ON ST_DWithinSphere(big_4326.geom, med_4326.geom, 100000.0) "
        "INNER JOIN tiny_4326 "
        "ON ST_DWithinSphere(med_4326.geom, tiny_4326.geom, 100000.0)");
    const std::string inner = ExtractInnerSpatialJoinSubtree(plan);
    ASSERT_FALSE(inner.empty()) << plan;
    EXPECT_NE(inner.find("big_4326"), std::string::npos) << plan;
    EXPECT_NE(inner.find("med_4326"), std::string::npos) << plan;
    EXPECT_EQ(inner.find("tiny_4326"), std::string::npos) << plan;
  }

  // --- 5c. Prepared-statement generic plan cache respects toggle ------------
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  const std::string prep_sql =
      "SELECT a.id, b.id FROM med_4326 a INNER JOIN tiny_4326 b "
      "ON ST_DWithin(a.geom, b.geom, $1::float8)";
  const std::string prep_exp_sql = "EXPLAIN " + prep_sql;
  ASSERT_TRUE(sess->Parse("ps_sj", prep_sql, {}).ok());
  ASSERT_TRUE(sess->Parse("ps_sj_exp", prep_exp_sql, {}).ok());

  auto run_ps = [&](std::string_view stmt_name,
                    const std::vector<std::optional<std::string>>& params) {
    Status bst = sess->BindText("", std::string(stmt_name), params);
    EXPECT_TRUE(bst.ok()) << bst.message();
    auto eres = sess->ExecutePortal("", /*max_rows=*/0);
    EXPECT_TRUE(eres.ok()) << (eres.ok() ? "" : eres.status().message());
    (void)sess->ClosePortal("");
    sess->Sync();
    return eres.ok() ? std::move(eres).value() : PortalExecuteResult{};
  };
  auto explain_ps = [&](std::string_view radius_text) {
    const PortalExecuteResult qr =
        run_ps("ps_sj_exp", {std::string(radius_text)});
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  };

  ExecOk(*sess, "SET spatial.enable_join = on");
  const std::string p_on_1 = explain_ps("1.0");
  EXPECT_NE(p_on_1.find("SpatialJoin"), std::string::npos) << p_on_1;
  const PortalExecuteResult r_on_1 = run_ps("ps_sj", {"1.0"});
  const PortalExecuteResult r_on_2 = run_ps("ps_sj", {"1.0"});
  auto st1 = sess->GetPreparedStatementStats("ps_sj");
  ASSERT_TRUE(st1.has_value());
  EXPECT_TRUE(st1->has_cached_generic_plan);

  ExecOk(*sess, "SET spatial.enable_join = off");
  const std::string p_off = explain_ps("1.0");
  EXPECT_EQ(p_off.find("SpatialJoin"), std::string::npos) << p_off;
  EXPECT_NE(p_off.find("NestedLoopJoin"), std::string::npos) << p_off;
  const PortalExecuteResult r_off = run_ps("ps_sj", {"1.0"});
  auto st2 = sess->GetPreparedStatementStats("ps_sj");
  ASSERT_TRUE(st2.has_value());
  EXPECT_GT(st2->cache_invalidations, st1->cache_invalidations);

  ExecOk(*sess, "SET spatial.enable_join = on");
  const std::string p_on_2 = explain_ps("1.0");
  EXPECT_NE(p_on_2.find("SpatialJoin"), std::string::npos) << p_on_2;
  const PortalExecuteResult r_on_3 = run_ps("ps_sj", {"1.0"});

  const TimeZoneSpec* tz = sess->effective_timezone().get();
  const auto expected_rows = CanonicalizeRowValues(r_off.rows, tz, true);
  EXPECT_FALSE(expected_rows.empty());
  EXPECT_EQ(CanonicalizeRowValues(r_on_1.rows, tz, true), expected_rows);
  EXPECT_EQ(CanonicalizeRowValues(r_on_2.rows, tz, true), expected_rows);
  EXPECT_EQ(CanonicalizeRowValues(r_on_3.rows, tz, true), expected_rows);
}

}  // namespace
}  // namespace rocksql
