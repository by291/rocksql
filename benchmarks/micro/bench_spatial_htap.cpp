// =============================================================================
// benchmarks/micro/bench_spatial_htap.cpp — Full-Stack Spatial HTAP Benchmark
// =============================================================================
//
// Layer 1 Google Benchmark suite covering all six stages of RockSQL's native
// Spatial HTAP stack (both direct C++20 compute/index kernels and
// apples-to-apples embedded SQL A/B comparisons):
//
//   Stage 1A / 1B — RSG1 Envelope Codec & Hybrid Geometry Compute Kernels:
//     - `BM_SpatialCodec_ParseWkt_Point` / `BM_SpatialCodec_ParseWkt_Polygon64`
//       / `BM_SpatialCodec_ParseGeoJson_Polygon64`: WKT & GeoJSON -> canonical
//       40-byte-header `RSG1` encoding throughput.
//     - `BM_SpatialOps_PointDistance_Euclidean` /
//       `BM_SpatialOps_PointDistance_Sphere`: O(1) header fast-path Euclidean
//       and WGS84 Haversine distance.
//     - `BM_SpatialOps_PolygonContains_Prepared` vs.
//       `BM_SpatialOps_PolygonContains_Unprepared`: 128-vertex polygon
//       point-in-polygon speedup via `GEOSPreparedGeometry`.
//
//   Stage 2A — Flat-Array STR-Tree Kernel (`src/common/types/str_tree.*`):
//     - `BM_StrTree_Build_10K`: Bulk Sort-Tile-Recursive tree construction.
//     - `BM_StrTree_QueryBBox_10K`: Iterative BBox window search (~1% window).
//     - `BM_StrTree_KnnTop10_10K`: Best-First incremental Euclidean Top-10 KNN.
//
//   Stage 2B — SQL OLTP Sidecar Spatial Index (`USING gist`) A/B (10K POIs):
//     - `BM_SqlSpatialIntersects_RTree` vs. `BM_SqlSpatialIntersects_SeqScan`:
//       Selective polygon containment/intersection (`spatial.enable_indexscan`).
//     - `BM_SqlSpatialDWithinSphere_RTree` vs.
//       `BM_SqlSpatialDWithinSphere_SeqScan`: WGS84 spherical radius lookup.
//     - `BM_SqlSpatialFilteredKnnTop10_RTree` vs.
//       `BM_SqlSpatialFilteredKnnTop10_SeqScan`: Exact filtered KNN
//       (`WHERE category = 'cafe' ORDER BY geom <-> pt LIMIT 10`).
//
//   Stage 3A — SQL OLAP PAX Two-Level Spatial ZoneMap Pruning A/B (24K Rows):
//     - `BM_SqlPaxSpatialZoneMap_ColumnarPruned` vs.
//       `BM_SqlPaxSpatialZoneMap_RowStoreSeqScan`: Zero-index RowGroup (8K) +
//       Mini-Block (4K) spatial ZoneMap pruning over a wide `columnar_mode = 'replica'`
//       table (`enable_columnar_scan = on` vs. `off`).
//
//   Stage 3B — SQL OLAP Native Parallel `SPATIAL_JOIN` A/B (Zero Index):
//     - `BM_SqlSpatialJoin_PointInPolygon_Parallel` vs.
//       `BM_SqlSpatialJoin_PointInPolygon_NestLoop`: 4,000 points x 64
//       48-vertex polygons (`StrTree` + worker-local `PreparedGeometryLruCache`
//       vs. `NestedLoopJoin`).
//     - `BM_SqlSpatialJoin_DWithinSphere_SpatialJoin` vs.
//       `BM_SqlSpatialJoin_DWithinSphere_NestLoop`: 1,000 x 200 WGS84 spherical
//       proximity join (`spatial.enable_join = on` vs. `off`).
// =============================================================================

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/base/config.hpp"
#include "common/obs/logging.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr int kPoiRowCount = 10000;
constexpr int kPaxRowCount =
    24576;  // 3 RowGroups (8,192) = 6 Mini-Blocks (4,096)
constexpr int kJoinPointCount = 4000;
constexpr int kJoinDistrictCount = 64;
constexpr int kSphereProbeCount = 1000;
constexpr int kSphereStationCount = 200;

constexpr std::array<std::string_view, 5> kCategories = {
    "cafe", "restaurant", "hotel", "park", "shop",
};

void EnsureErrorLoggingOnce() {
  static const bool kInit = []() {
    LogConfig log_cfg;
    log_cfg.level = "error";
    (void)InitLogging(log_cfg);
    return true;
  }();
  (void)kInit;
}

// Builds a deterministic regular convex polygon WKT with `num_segments` edges
// centered at `(cx, cy)` with radius `radius` degrees.
[[nodiscard]] std::string MakeRegularPolygonWkt(double cx, double cy,
                                                double radius,
                                                int num_segments) {
  std::string wkt = "POLYGON((";
  wkt.reserve(static_cast<size_t>(num_segments) * 28u + 32u);

  const double two_pi = 2.0 * std::numbers::pi;
  for (int i = 0; i <= num_segments; ++i) {
    const double angle = two_pi * static_cast<double>(i % num_segments) /
                         static_cast<double>(num_segments);
    const double x = cx + radius * std::cos(angle);
    const double y = cy + radius * std::sin(angle);
    if (i > 0) {
      wkt += ", ";
    }
    wkt += fmt::format("{:.6f} {:.6f}", x, y);
  }
  wkt += "))";
  return wkt;
}

// Builds a deterministic regular convex polygon GeoJSON string with
// `num_segments` edges centered at `(cx, cy)` with radius `radius` degrees.
[[nodiscard]] std::string MakeRegularPolygonGeoJson(double cx, double cy,
                                                    double radius,
                                                    int num_segments) {
  std::string json = R"({"type":"Polygon","coordinates":[[)";
  json.reserve(static_cast<size_t>(num_segments) * 30u + 48u);

  const double two_pi = 2.0 * std::numbers::pi;
  for (int i = 0; i <= num_segments; ++i) {
    const double angle = two_pi * static_cast<double>(i % num_segments) /
                         static_cast<double>(num_segments);
    const double x = cx + radius * std::cos(angle);
    const double y = cy + radius * std::sin(angle);
    if (i > 0) {
      json += ',';
    }
    json += fmt::format("[{:.6f},{:.6f}]", x, y);
  }
  json += "]]}";
  return json;
}

// Deterministic SplitMix64 helper for reproducible coordinates.
[[nodiscard]] uint64_t SplitMix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

[[nodiscard]] double UnitDouble(uint64_t seed) noexcept {
  return static_cast<double>(SplitMix64(seed) >> 11) *
         (1.0 / 9007199254740992.0);
}

void MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    std::fprintf(stderr, "[bench_spatial_htap] SQL failed: %s\n  error: %s\n",
                 std::string(sql).c_str(), res.status().message().c_str());
    std::abort();
  }
}

[[nodiscard]] int64_t QueryScalarInt8(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok() || res.value().empty() || res.value().back().rows.empty()) {
    std::fprintf(stderr, "[bench_spatial_htap] query failed: %s\n",
                 std::string(sql).c_str());
    std::abort();
  }
  return res.value().back().rows[0][0].GetInt8();
}

[[nodiscard]] std::string ExplainText(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  if (!res.ok() || res.value().empty()) {
    std::fprintf(stderr, "[bench_spatial_htap] EXPLAIN failed: %s\n",
                 std::string(sql).c_str());
    std::abort();
  }
  std::string out;
  for (const auto& row : res.value().back().rows) {
    if (!row.empty()) {
      out += row[0].GetText();
      out.push_back('\n');
    }
  }
  return out;
}

void AssertPlanContains(Session* sess, std::string_view explain_sql,
                        std::string_view needle) {
  const std::string plan = ExplainText(sess, explain_sql);
  if (plan.find(needle) == std::string::npos) {
    std::fprintf(stderr,
                 "[bench_spatial_htap] expected '%.*s' in plan for:\n%.*s\n"
                 "Actual plan:\n%s\n",
                 static_cast<int>(needle.size()), needle.data(),
                 static_cast<int>(explain_sql.size()), explain_sql.data(),
                 plan.c_str());
    std::abort();
  }
}

// =============================================================================
// Shared Embedded Benchmark Fixture (Constructed Once Across All Suites)
// =============================================================================

struct SpatialBenchEnv {
  fs::path data_dir;
  std::unique_ptr<Database> db;

  // Stage 1A / 1B / 2A direct kernel inputs.
  std::string wkt_point;
  std::string wkt_poly64;
  std::string geojson_poly64;
  std::string rsg1_pt_beijing;
  std::string rsg1_pt_shanghai;
  std::string rsg1_poly128;
  std::string rsg1_pt_inside_poly128;
  std::shared_ptr<const geometry_geos::PreparedGeometryHandle> prep_poly128;

  std::vector<StrTreeItem> str_items_10k;
  StrTree str_tree_10k;

  // Expected SQL query row counts verified once during setup so benchmark loops
  // catch silent plan regressions without extra overhead.
  int64_t expected_rtree_intersects_cnt = 0;
  int64_t expected_rtree_dwithin_cnt = 0;
  int64_t expected_knn_rows = 0;
  int64_t expected_pax_pruned_cnt = 0;
  int64_t expected_pip_join_cnt = 0;
  int64_t expected_sphere_join_cnt = 0;

  SpatialBenchEnv() {
    EnsureErrorLoggingOnce();

    // -------------------------------------------------------------------------
    // 1. Pre-build Stage 1A / 1B / 2A direct kernel inputs
    // -------------------------------------------------------------------------
    wkt_point = "SRID=4326;POINT(116.397428 39.909230)";
    wkt_poly64 = MakeRegularPolygonWkt(116.40, 39.91, 0.05, 64);
    geojson_poly64 = MakeRegularPolygonGeoJson(116.40, 39.91, 0.05, 64);

    rsg1_pt_beijing =
        geometry_codec::ParseText("SRID=4326;POINT(116.397428 39.909230)")
            .value();
    rsg1_pt_shanghai =
        geometry_codec::ParseText("SRID=4326;POINT(121.473701 31.230416)")
            .value();

    const std::string poly128_wkt =
        "SRID=4326;" + MakeRegularPolygonWkt(116.40, 39.91, 0.10, 128);
    rsg1_poly128 = geometry_codec::ParseText(poly128_wkt).value();
    rsg1_pt_inside_poly128 =
        geometry_codec::ParseText("SRID=4326;POINT(116.42 39.93)").value();
    prep_poly128 =
        geometry_geos::PrepareWkb(geometry_codec::WkbSlice(rsg1_poly128))
            .value();

    str_items_10k.reserve(kPoiRowCount);
    for (int i = 0; i < kPoiRowCount; ++i) {
      const double x = 116.0 + UnitDouble(static_cast<uint64_t>(i) * 2u + 1u);
      const double y = 39.5 + UnitDouble(static_cast<uint64_t>(i) * 2u + 2u);
      str_items_10k.push_back(
          StrTreeItem{BBox2D{x, y, x, y}, static_cast<uint64_t>(i)});
    }
    str_tree_10k = StrTree::Build(str_items_10k, /*node_capacity=*/16).value();

    // -------------------------------------------------------------------------
    // 2. Open an isolated embedded Database (`worker_threads = 4`, deterministic)
    // -------------------------------------------------------------------------
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    data_dir = fs::temp_directory_path() /
               ("rocksql_bench_spatial_htap_" + std::to_string(nonce));
    std::error_code ec;
    fs::remove_all(data_dir, ec);

    DbConfig cfg;
    cfg.data_dir = data_dir.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.worker_threads = 4;

    auto db_res = Database::Open(cfg);
    if (!db_res.ok()) {
      std::fprintf(stderr, "[bench_spatial_htap] Database::Open failed: %s\n",
                   db_res.status().message().c_str());
      std::abort();
    }
    db = std::move(db_res).value();

    auto sess = db->CreateSession();

    // -------------------------------------------------------------------------
    // 3. Dataset A: 10,000 POIs with Sidecar `USING gist` STR-Tree Index
    // -------------------------------------------------------------------------
    MustExec(sess.get(),
             "CREATE TABLE pois ("
             "  id       INT PRIMARY KEY,"
             "  category TEXT NOT NULL,"
             "  rating   INT NOT NULL,"
             "  geom     GEOMETRY(Point, 4326) NOT NULL"
             ")");

    constexpr int kBatch = 500;
    for (int base = 1; base <= kPoiRowCount; base += kBatch) {
      const int end = std::min(base + kBatch - 1, kPoiRowCount);
      std::string values_sql;
      values_sql.reserve(static_cast<size_t>(kBatch) * 80u);
      for (int id = base; id <= end; ++id) {
        if (id > base) {
          values_sql += ',';
        }
        const double lon =
            116.0 + UnitDouble(static_cast<uint64_t>(id) * 3u + 11u);
        const double lat =
            39.5 + UnitDouble(static_cast<uint64_t>(id) * 3u + 17u);
        const std::string_view cat =
            kCategories[static_cast<size_t>(id) % kCategories.size()];
        values_sql += fmt::format(
            "({},'{}',{},ST_SetSRID(ST_MakePoint({:.6f},{:.6f}),4326))", id,
            cat, (id % 5) + 1, lon, lat);
      }
      MustExec(sess.get(), "INSERT INTO pois VALUES " + values_sql);
    }

    MustExec(sess.get(),
             "CREATE INDEX idx_pois_geom ON pois USING gist (geom)");
    MustExec(sess.get(), "ANALYZE pois");

    // -------------------------------------------------------------------------
    // 4. Dataset B: 24,576-Row Spatially-Clustered PAX Table (Zero Spatial Index)
    // -------------------------------------------------------------------------
    // 3 RowGroups (8,192 rows) x 2 Mini-Blocks (4,096 rows) = 6 disjoint tiles.
    // Querying tile 4 skips 2 RowGroups + 1 Mini-Block (5/6 blocks pruned).
    MustExec(sess.get(),
             "CREATE TABLE telemetry_pax ("
             "  id      INT PRIMARY KEY,"
             "  tile_id INT NOT NULL,"
             "  metric  INT NOT NULL,"
             "  pad1    TEXT NOT NULL,"
             "  pad2    TEXT NOT NULL,"
             "  geom    GEOMETRY(Point, 4326) NOT NULL"
             ") WITH ("
             "  columnar_mode = 'replica',"
             "  columnar_compression = 'zstd',"
             "  columnar_row_group_rows = 8192"
             ")");

    for (int base = 0; base < kPaxRowCount; base += kBatch) {
      const int end = std::min(base + kBatch, kPaxRowCount);
      std::string values_sql;
      values_sql.reserve(static_cast<size_t>(kBatch) * 160u);
      for (int idx = base; idx < end; ++idx) {
        if (idx > base) {
          values_sql += ',';
        }
        const int tile = idx / 4096;  // 0..5 -> disjoint 1 deg x 1 deg tiles
        const double lon = 100.0 + static_cast<double>(tile) * 5.0 +
                           UnitDouble(static_cast<uint64_t>(idx) * 5u + 1u);
        const double lat =
            20.0 + UnitDouble(static_cast<uint64_t>(idx) * 5u + 2u);
        values_sql += fmt::format(
            "({},{},{},'device_telemetry_region_payload_{:02d}',"
            "'sensor_diagnostic_attribute_block_{:04d}',"
            "ST_SetSRID(ST_MakePoint({:.6f},{:.6f}),4326))",
            idx + 1, tile, (idx % 100) + 1, tile, idx % 1000, lon, lat);
      }
      MustExec(sess.get(), "INSERT INTO telemetry_pax VALUES " + values_sql);
    }

    if (Status st = db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA); !st.ok()) {
      std::fprintf(
          stderr,
          "[bench_spatial_htap] FlushSidecar(COLUMNAR_REPLICA) failed: %s\n",
          st.message().c_str());
      std::abort();
    }
    MustExec(sess.get(), "ANALYZE telemetry_pax");

    // -------------------------------------------------------------------------
    // 5. Dataset C: Index-Free Native Parallel `SPATIAL_JOIN` Tables
    // -------------------------------------------------------------------------
    MustExec(sess.get(),
             "CREATE TABLE join_districts ("
             "  district_id INT PRIMARY KEY,"
             "  zone_name   TEXT NOT NULL,"
             "  geom        GEOMETRY(Polygon, 4326) NOT NULL"
             ")");
    MustExec(sess.get(),
             "CREATE TABLE join_points ("
             "  pt_id INT PRIMARY KEY,"
             "  val   INT NOT NULL,"
             "  geom  GEOMETRY(Point, 4326) NOT NULL"
             ")");

    // 8 x 8 grid of 48-vertex districts covering [116.0, 117.0] x [39.5, 40.5].
    {
      std::string dist_sql;
      for (int d = 0; d < kJoinDistrictCount; ++d) {
        if (d > 0) {
          dist_sql += ',';
        }
        const int gx = d % 8;
        const int gy = d / 8;
        const double cx = 116.0625 + static_cast<double>(gx) * 0.125;
        const double cy = 39.5625 + static_cast<double>(gy) * 0.125;
        const std::string wkt = MakeRegularPolygonWkt(cx, cy, 0.055, 48);
        dist_sql +=
            fmt::format("({},'district_{:02d}',ST_GeomFromText('{}',4326))",
                        d + 1, d + 1, wkt);
      }
      MustExec(sess.get(), "INSERT INTO join_districts VALUES " + dist_sql);
    }

    for (int base = 1; base <= kJoinPointCount; base += kBatch) {
      const int end = std::min(base + kBatch - 1, kJoinPointCount);
      std::string pts_sql;
      pts_sql.reserve(static_cast<size_t>(kBatch) * 72u);
      for (int id = base; id <= end; ++id) {
        if (id > base) {
          pts_sql += ',';
        }
        const double lon =
            116.0 + UnitDouble(static_cast<uint64_t>(id) * 7u + 3u);
        const double lat =
            39.5 + UnitDouble(static_cast<uint64_t>(id) * 7u + 9u);
        pts_sql +=
            fmt::format("({},{},ST_SetSRID(ST_MakePoint({:.6f},{:.6f}),4326))",
                        id, (id % 50) + 1, lon, lat);
      }
      MustExec(sess.get(), "INSERT INTO join_points VALUES " + pts_sql);
    }

    MustExec(sess.get(),
             "CREATE TABLE sphere_probes ("
             "  id   INT PRIMARY KEY,"
             "  geom GEOMETRY(Point, 4326) NOT NULL"
             ")");
    MustExec(sess.get(),
             "CREATE TABLE sphere_stations ("
             "  id   INT PRIMARY KEY,"
             "  geom GEOMETRY(Point, 4326) NOT NULL"
             ")");

    for (int base = 1; base <= kSphereProbeCount; base += kBatch) {
      const int end = std::min(base + kBatch - 1, kSphereProbeCount);
      std::string sql;
      for (int id = base; id <= end; ++id) {
        if (id > base) {
          sql += ',';
        }
        const double lon =
            116.0 + UnitDouble(static_cast<uint64_t>(id) * 11u + 1u);
        const double lat =
            39.5 + UnitDouble(static_cast<uint64_t>(id) * 11u + 5u);
        sql += fmt::format("({},ST_SetSRID(ST_MakePoint({:.6f},{:.6f}),4326))",
                           id, lon, lat);
      }
      MustExec(sess.get(), "INSERT INTO sphere_probes VALUES " + sql);
    }

    {
      std::string sql;
      for (int id = 1; id <= kSphereStationCount; ++id) {
        if (id > 1) {
          sql += ',';
        }
        const double lon =
            116.0 + UnitDouble(static_cast<uint64_t>(id) * 13u + 2u);
        const double lat =
            39.5 + UnitDouble(static_cast<uint64_t>(id) * 13u + 7u);
        sql += fmt::format("({},ST_SetSRID(ST_MakePoint({:.6f},{:.6f}),4326))",
                           id, lon, lat);
      }
      MustExec(sess.get(), "INSERT INTO sphere_stations VALUES " + sql);
    }

    MustExec(sess.get(), "ANALYZE join_districts");
    MustExec(sess.get(), "ANALYZE join_points");
    MustExec(sess.get(), "ANALYZE sphere_probes");
    MustExec(sess.get(), "ANALYZE sphere_stations");

    // -------------------------------------------------------------------------
    // 6. Verify Plan Selection & Record Exact Ground-Truth Counts
    // -------------------------------------------------------------------------
    MustExec(sess.get(), "SET max_parallel_workers_per_gather = 4");

    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*) FROM pois WHERE ST_Intersects(geom, "
        "ST_MakeEnvelope(116.42, 39.88, 116.49, 39.95, 4326))",
        "SpatialIndexScan");
    expected_rtree_intersects_cnt =
        QueryScalarInt8(sess.get(),
                        "SELECT COUNT(*) FROM pois WHERE ST_Intersects(geom, "
                        "ST_MakeEnvelope(116.42, 39.88, 116.49, 39.95, 4326))");

    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*) FROM pois WHERE ST_DWithinSphere(geom, "
        "ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326), 4000.0)",
        "SpatialIndexScan");
    expected_rtree_dwithin_cnt = QueryScalarInt8(
        sess.get(),
        "SELECT COUNT(*) FROM pois WHERE ST_DWithinSphere(geom, "
        "ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326), 4000.0)");

    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT id FROM pois WHERE category = 'cafe' "
        "ORDER BY geom <-> ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326) "
        "LIMIT 10",
        "SpatialIndexScan");
    expected_knn_rows = 10;

    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*) FROM telemetry_pax WHERE ST_Intersects(geom, "
        "ST_MakeEnvelope(120.2, 20.2, 120.6, 20.6, 4326))",
        "columnar_replica");
    expected_pax_pruned_cnt = QueryScalarInt8(
        sess.get(),
        "SELECT COUNT(*) FROM telemetry_pax WHERE ST_Intersects(geom, "
        "ST_MakeEnvelope(120.2, 20.2, 120.6, 20.6, 4326))");

    AssertPlanContains(sess.get(),
                       "EXPLAIN SELECT COUNT(*) FROM join_points p "
                       "JOIN join_districts d ON ST_Within(p.geom, d.geom)",
                       "SpatialJoin");
    expected_pip_join_cnt =
        QueryScalarInt8(sess.get(),
                        "SELECT COUNT(*) FROM join_points p "
                        "JOIN join_districts d ON ST_Within(p.geom, d.geom)");

    AssertPlanContains(
        sess.get(),
        "EXPLAIN SELECT COUNT(*) FROM sphere_probes p "
        "JOIN sphere_stations s ON ST_DWithinSphere(p.geom, s.geom, 3000.0)",
        "SpatialJoin");
    expected_sphere_join_cnt = QueryScalarInt8(
        sess.get(),
        "SELECT COUNT(*) FROM sphere_probes p "
        "JOIN sphere_stations s ON ST_DWithinSphere(p.geom, s.geom, 3000.0)");
  }

  ~SpatialBenchEnv() {
    db.reset();
    std::error_code ec;
    fs::remove_all(data_dir, ec);
  }
};

SpatialBenchEnv& Env() {
  static SpatialBenchEnv env;
  return env;
}

// =============================================================================
// Stage 1A / 1B — RSG1 Codec & Hybrid Geometry Compute Kernel Benchmarks
// =============================================================================

void BM_SpatialCodec_ParseWkt_Point(benchmark::State& state) {
  const std::string& wkt = Env().wkt_point;
  for (auto _ : state) {
    auto res = geometry_codec::ParseText(wkt);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialCodec_ParseWkt_Point);

void BM_SpatialCodec_ParseWkt_Polygon64(benchmark::State& state) {
  const std::string& wkt = Env().wkt_poly64;
  for (auto _ : state) {
    auto res = geometry_codec::ParseText(wkt, 4326);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialCodec_ParseWkt_Polygon64);

void BM_SpatialCodec_ParseGeoJson_Polygon64(benchmark::State& state) {
  const std::string& json = Env().geojson_poly64;
  for (auto _ : state) {
    auto res = geometry_codec::ParseGeoJsonText(json);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialCodec_ParseGeoJson_Polygon64);

void BM_SpatialOps_PointDistance_Euclidean(benchmark::State& state) {
  const std::string& a = Env().rsg1_pt_beijing;
  const std::string& b = Env().rsg1_pt_shanghai;
  for (auto _ : state) {
    auto res = geometry_ops::EvalDistance(a, b);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialOps_PointDistance_Euclidean);

void BM_SpatialOps_PointDistance_Sphere(benchmark::State& state) {
  const std::string& a = Env().rsg1_pt_beijing;
  const std::string& b = Env().rsg1_pt_shanghai;
  for (auto _ : state) {
    auto res = geometry_ops::EvalDistanceSphere(a, b);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialOps_PointDistance_Sphere);

void BM_SpatialOps_PolygonContains_Prepared(benchmark::State& state) {
  const std::string& poly = Env().rsg1_poly128;
  const std::string& pt = Env().rsg1_pt_inside_poly128;
  const geometry_ops::PreparedPairView prep{Env().prep_poly128.get(), nullptr};
  for (auto _ : state) {
    auto res = geometry_ops::EvalSpatialPredicate(
        geometry_geos::SpatialRelOp::CONTAINS, poly, pt, prep);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialOps_PolygonContains_Prepared);

void BM_SpatialOps_PolygonContains_Unprepared(benchmark::State& state) {
  const std::string& poly = Env().rsg1_poly128;
  const std::string& pt = Env().rsg1_pt_inside_poly128;
  for (auto _ : state) {
    auto res = geometry_ops::EvalSpatialPredicate(
        geometry_geos::SpatialRelOp::CONTAINS, poly, pt);
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SpatialOps_PolygonContains_Unprepared);

// =============================================================================
// Stage 2A — Reusable Flat-Array STR-Tree Kernel Benchmarks
// =============================================================================

void BM_StrTree_Build_10K(benchmark::State& state) {
  const auto& items = Env().str_items_10k;
  for (auto _ : state) {
    auto tree = StrTree::Build(items, /*node_capacity=*/16);
    benchmark::DoNotOptimize(tree);
  }
  state.SetItemsProcessed(state.iterations() * kPoiRowCount);
}
BENCHMARK(BM_StrTree_Build_10K);

void BM_StrTree_QueryBBox_10K(benchmark::State& state) {
  const StrTree& tree = Env().str_tree_10k;
  const BBox2D query{116.40, 39.85, 116.50, 39.95};
  for (auto _ : state) {
    uint64_t hits = 0;
    tree.QueryBBox(query, [&hits](uint64_t) { ++hits; });
    benchmark::DoNotOptimize(hits);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_StrTree_QueryBBox_10K);

void BM_StrTree_KnnTop10_10K(benchmark::State& state) {
  const StrTree& tree = Env().str_tree_10k;
  const BBox2D query{116.40, 39.91, 116.40, 39.91};
  for (auto _ : state) {
    StrTreeKnnCursor cursor(&tree, query, StrTreeDistanceMetric::EUCLIDEAN_SQ);
    uint64_t payload = 0;
    double dist = 0.0;
    uint64_t acc = 0;
    for (int k = 0; k < 10 && cursor.Next(&payload, &dist); ++k) {
      acc += payload;
    }
    benchmark::DoNotOptimize(acc);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_StrTree_KnnTop10_10K);

// =============================================================================
// Stage 2B — SQL OLTP Sidecar STR-Tree (`USING gist`) vs. `SeqScan` A/B
// =============================================================================

void BM_SqlSpatialIntersects_RTree(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_indexscan = on");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM pois WHERE ST_Intersects(geom, "
      "ST_MakeEnvelope(116.42, 39.88, 116.49, 39.95, 4326))";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_rtree_intersects_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSpatialIntersects_RTree);

void BM_SqlSpatialIntersects_SeqScan(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_indexscan = off");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM pois WHERE ST_Intersects(geom, "
      "ST_MakeEnvelope(116.42, 39.88, 116.49, 39.95, 4326))";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_rtree_intersects_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSpatialIntersects_SeqScan);

void BM_SqlSpatialDWithinSphere_RTree(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_indexscan = on");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM pois WHERE ST_DWithinSphere(geom, "
      "ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326), 4000.0)";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_rtree_dwithin_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSpatialDWithinSphere_RTree);

void BM_SqlSpatialDWithinSphere_SeqScan(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_indexscan = off");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM pois WHERE ST_DWithinSphere(geom, "
      "ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326), 4000.0)";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_rtree_dwithin_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSpatialDWithinSphere_SeqScan);

void BM_SqlSpatialFilteredKnnTop10_RTree(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_indexscan = on");
  constexpr std::string_view kSql =
      "SELECT id FROM pois WHERE category = 'cafe' "
      "ORDER BY geom <-> ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326) "
      "LIMIT 10";
  for (auto _ : state) {
    auto res = sess->Execute(kSql);
    if (!res.ok() || static_cast<int64_t>(res.value().back().rows.size()) !=
                         Env().expected_knn_rows) {
      std::abort();
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSpatialFilteredKnnTop10_RTree);

void BM_SqlSpatialFilteredKnnTop10_SeqScan(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_indexscan = off");
  constexpr std::string_view kSql =
      "SELECT id FROM pois WHERE category = 'cafe' "
      "ORDER BY geom <-> ST_SetSRID(ST_MakePoint(116.40, 39.91), 4326) "
      "LIMIT 10";
  for (auto _ : state) {
    auto res = sess->Execute(kSql);
    if (!res.ok() || static_cast<int64_t>(res.value().back().rows.size()) !=
                         Env().expected_knn_rows) {
      std::abort();
    }
    benchmark::DoNotOptimize(res);
  }
  state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SqlSpatialFilteredKnnTop10_SeqScan);

// =============================================================================
// Stage 3A — SQL OLAP PAX Two-Level Spatial ZoneMap Pruning vs. RowStore A/B
// =============================================================================

void BM_SqlPaxSpatialZoneMap_ColumnarPruned(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET enable_columnar_scan = on");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM telemetry_pax WHERE ST_Intersects(geom, "
      "ST_MakeEnvelope(120.2, 20.2, 120.6, 20.6, 4326))";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_pax_pruned_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kPaxRowCount);
}
BENCHMARK(BM_SqlPaxSpatialZoneMap_ColumnarPruned);

void BM_SqlPaxSpatialZoneMap_RowStoreSeqScan(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET enable_columnar_scan = off");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM telemetry_pax WHERE ST_Intersects(geom, "
      "ST_MakeEnvelope(120.2, 20.2, 120.6, 20.6, 4326))";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_pax_pruned_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kPaxRowCount);
}
BENCHMARK(BM_SqlPaxSpatialZoneMap_RowStoreSeqScan);

// =============================================================================
// Stage 3B — SQL OLAP Native Parallel `SPATIAL_JOIN` vs. `NestedLoopJoin` A/B
// =============================================================================

void BM_SqlSpatialJoin_PointInPolygon_Parallel(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_join = on");
  MustExec(sess.get(), "SET max_parallel_workers_per_gather = 4");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM join_points p "
      "JOIN join_districts d ON ST_Within(p.geom, d.geom)";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_pip_join_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kJoinPointCount);
}
BENCHMARK(BM_SqlSpatialJoin_PointInPolygon_Parallel);

void BM_SqlSpatialJoin_PointInPolygon_NestLoop(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_join = off");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM join_points p "
      "JOIN join_districts d ON ST_Within(p.geom, d.geom)";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_pip_join_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kJoinPointCount);
}
BENCHMARK(BM_SqlSpatialJoin_PointInPolygon_NestLoop);

void BM_SqlSpatialJoin_DWithinSphere_SpatialJoin(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_join = on");
  MustExec(sess.get(), "SET max_parallel_workers_per_gather = 4");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM sphere_probes p "
      "JOIN sphere_stations s ON ST_DWithinSphere(p.geom, s.geom, 3000.0)";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_sphere_join_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kSphereProbeCount);
}
BENCHMARK(BM_SqlSpatialJoin_DWithinSphere_SpatialJoin);

void BM_SqlSpatialJoin_DWithinSphere_NestLoop(benchmark::State& state) {
  auto sess = Env().db->CreateSession();
  MustExec(sess.get(), "SET spatial.enable_join = off");
  constexpr std::string_view kSql =
      "SELECT COUNT(*) FROM sphere_probes p "
      "JOIN sphere_stations s ON ST_DWithinSphere(p.geom, s.geom, 3000.0)";
  for (auto _ : state) {
    int64_t cnt = QueryScalarInt8(sess.get(), kSql);
    if (cnt != Env().expected_sphere_join_cnt) {
      std::abort();
    }
    benchmark::DoNotOptimize(cnt);
  }
  state.SetItemsProcessed(state.iterations() * kSphereProbeCount);
}
BENCHMARK(BM_SqlSpatialJoin_DWithinSphere_NestLoop);

}  // namespace
}  // namespace rocksql
