// =============================================================================
// tests/integration/geometry_ops_sql_test.cpp — End-to-End Stage 1B Spatial Suite
// =============================================================================
//
// End-to-end SQL integration tests verifying Stage 1B Spatial Compute across
// the full parser -> binder -> planner -> optimizer -> execution pipeline:
//   1. Multi-chunk `PreparedGeometry` filter & symmetry (`10,000` rows, 10
//      `DataChunk`s): `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`,
//      `ST_Touches`, `ST_Intersects`, `&&`, hole exclusion vs BBox overlap,
//      parameterized `$1` polygon queries, and sequential/parallel parity.
//   2. KNN ordering (`<->` & `ST_Distance`) with `NULL` & `EMPTY` `NULLS LAST`:
//      `LIMIT 5` equivalence, finite distances ordered first, `EMPTY`/`NULL`
//      sorted at the tail, and parameterized `$1` KNN queries.
//   3. LBS spherical queries (`ST_DistanceSphere` & `ST_DWithinSphere`): real
//      city coordinates (Beijing/Tianjin/Shanghai), antimeridian `±179.999°`
//      proximity, point inside district polygon (`0.0` m), negative distance ->
//      `false`, `EMPTY`, and `22023` error parity (`NaN`, `SRID=3857`, `|lat|>90`,
//      mixed SRID).
//   4. Measurements, centroid, `GENERATED ALWAYS AS (...) STORED`, views,
//      `CHECK (g && ...)` constraints, reopen persistence, and mixed-SRID
//      `22023` rejection across all Stage 1B binary predicates and distances.
//   5. `ST_Extent` parallel & spilled `HashAgg`: multi-group `GROUP BY` across
//      normal (`64MB`) vs tight (`64kB`) `work_mem` and `workers={0, 4}`,
//      verifying `HashAgg` spill telemetry, all-`NULL`/all-`EMPTY` -> `NULL`,
//      single-point -> `POINT`, collinear -> `LINESTRING`, zero leaked spill
//      files / query RAM, and mixed-SRID (`4326` + `3857;POINT EMPTY`) -> `22023`.
//   6. Non-regression: `ARRAY && ARRAY` (`'{2,3}'`, `NULL`, `$1`, cross-type
//      `42883`) and `VECTOR <-> VECTOR` HNSW (`VectorIndexScan`) remain intact.
// =============================================================================

#include <fmt/format.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/value.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

class GeometryOpsSqlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    root_dir_ = fs::temp_directory_path() /
                fmt::format("rocksql_geom_ops_sql_{}_{}", info->name(), nonce);
    db_dir_ = root_dir_ / "db";
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    fs::remove_all(root_dir_, ec);
  }

  void OpenDb() {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    cfg.olap_max_cores = 4;
    cfg.max_parallel_workers_per_gather = 4;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure, but succeeded: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  std::string ExplainText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  QueryResult ExecParamText(
      Session& sess, std::string_view sql,
      const std::vector<std::optional<std::string>>& params,
      const std::vector<uint32_t>& param_oids = {}) {
    const int tag = ++param_seq_;
    const std::string stmt_name = fmt::format("gops_stmt_{}", tag);
    const std::string portal_name = fmt::format("gops_portal_{}", tag);

    Status pst = sess.Parse(stmt_name, sql, param_oids);
    EXPECT_TRUE(pst.ok()) << "Parse failed: " << sql << "\n  " << pst.message();
    if (!pst.ok()) {
      return QueryResult{};
    }

    Status bst = sess.BindText(portal_name, stmt_name, params);
    EXPECT_TRUE(bst.ok()) << "BindText failed: " << sql << "\n  "
                          << bst.message();
    if (!bst.ok()) {
      (void)sess.CloseStatement(stmt_name);
      sess.Sync();
      return QueryResult{};
    }

    auto eres = sess.ExecutePortal(portal_name, /*max_rows=*/0);
    EXPECT_TRUE(eres.ok()) << "ExecutePortal failed: " << sql << "\n  "
                           << eres.status().message();

    QueryResult out;
    if (eres.ok()) {
      out.command_tag = std::move(eres.value().command_tag);
      out.columns = std::move(eres.value().columns);
      out.rows = std::move(eres.value().rows);
    }

    EXPECT_TRUE(sess.ClosePortal(portal_name).ok());
    EXPECT_TRUE(sess.CloseStatement(stmt_name).ok());
    sess.Sync();
    return out;
  }

  [[nodiscard]] size_t CountSpillFiles() const {
    const fs::path tmp_dir = db_dir_ / "tmp";
    std::error_code ec;
    if (!fs::exists(tmp_dir, ec)) {
      return 0;
    }
    size_t count = 0;
    for (const auto& entry : fs::directory_iterator(tmp_dir, ec)) {
      if (entry.is_regular_file(ec) &&
          entry.path().filename().string().ends_with(".spill")) {
        ++count;
      }
    }
    return count;
  }

  fs::path root_dir_;
  fs::path db_dir_;
  std::unique_ptr<Database> db_;
  int param_seq_ = 0;
};

// =============================================================================
// 1. Multi-Chunk PreparedGeometry Filter & Symmetry (10,000 Rows, 10 Chunks)
// =============================================================================

TEST_F(GeometryOpsSqlTest, MultiChunkPreparedGeometryFilterAndSymmetry10kRows) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE spatial_grid ("
         "  id INT PRIMARY KEY,"
         "  pt GEOMETRY(Point, 4326),"
         "  poly GEOMETRY(Polygon, 4326)"
         ")");

  // Populate 10,000 rows spanning 10 DataChunks (`kStandardVectorSize = 1024`):
  //   - Rows 0..9997 sit on a 100x100 integer grid `(x, y)` where
  //     `x = id % 100`, `y = id / 100`, with point `ST_Point(x, y, 4326)` and
  //     unit square `ST_MakeEnvelope(x, y, x + 1, y + 1, 4326)`.
  //   - Row 9998 holds `EMPTY` geometries.
  //   - Row 9999 holds SQL `NULL` geometries.
  ExecOk(
      *sess,
      "INSERT INTO spatial_grid "
      "SELECT g,"
      "       CASE WHEN g = 9998 THEN 'SRID=4326;POINT EMPTY'::geometry "
      "            WHEN g = 9999 THEN NULL "
      "            ELSE ST_Point((g % 100)::float8, "
      "                          ((g - (g % 100)) / 100)::float8, 4326) "
      "       END,"
      "       CASE WHEN g = 9998 THEN 'SRID=4326;POLYGON EMPTY'::geometry "
      "            WHEN g = 9999 THEN NULL "
      "            ELSE ST_MakeEnvelope((g % 100)::float8, "
      "                                 ((g - (g % 100)) / 100)::float8, "
      "                                 (g % 100 + 1)::float8, "
      "                                 ((g - (g % 100)) / 100 + 1)::float8, "
      "                                 4326) "
      "       END "
      "FROM generate_series(0, 9999) AS g");
  ExecOk(*sess, "ANALYZE spatial_grid");

  // Constant polygon with a hole:
  //   Outer ring: [10, 30] x [10, 30]
  //   Hole ring:  [15, 20] x [15, 20]
  // Ground-truth integer grid point counts across rows 0..9997:
  //   - Strictly inside (`ST_Contains` / `ST_Within`):
  //       (11..29)^2 minus [15..20]^2 (interior + hole boundary) = 361 - 36 = 325
  //   - Covered (`ST_Covers` / `ST_CoveredBy` / `ST_Intersects`):
  //       [10..30]^2 minus (16..19)^2 (strictly inside hole) = 441 - 16 = 425
  //   - Boundary touches (`ST_Touches`):
  //       425 - 325 = 100 (80 outer ring + 20 hole ring points)
  //   - Bounding-box overlap (`&&`):
  //       [10..30]^2 = 441 (includes the 16 points strictly inside the hole!)
  // Ground-truth unit square `[x, x+1] x [y, y+1]` counts:
  //   - BBox overlap (`&&`): [9..30]^2 = 484
  //   - `ST_Intersects(poly, const_poly_with_hole)`:
  //       484 minus squares strictly inside open hole `(15, 20)^2`
  //       (`16 <= x <= 18 && 16 <= y <= 18`, 3*3 = 9) = 475
  const std::string poly_hole_ewkt =
      "SRID=4326;POLYGON((10 10, 30 10, 30 30, 10 30, 10 10), "
      "(15 15, 15 20, 20 20, 20 15, 15 15))";
  const std::string env_ewkt =
      "SRID=4326;POLYGON((10 10, 30 10, 30 30, 10 30, 10 10))";

  // Verify exact ground truth independently in C++ over all 10,000 rows.
  int64_t expected_pt_contains = 0;
  int64_t expected_pt_covers = 0;
  int64_t expected_pt_bbox = 0;
  int64_t expected_poly_bbox = 0;
  int64_t expected_poly_intersects = 0;
  for (int g = 0; g < 9998; ++g) {
    const int x = g % 100;
    const int y = g / 100;

    const bool in_outer_strict = (x > 10 && x < 30 && y > 10 && y < 30);
    const bool in_hole_closed = (x >= 15 && x <= 20 && y >= 15 && y <= 20);
    if (in_outer_strict && !in_hole_closed) {
      ++expected_pt_contains;
    }

    const bool in_outer_closed = (x >= 10 && x <= 30 && y >= 10 && y <= 30);
    const bool in_hole_strict = (x > 15 && x < 20 && y > 15 && y < 20);
    if (in_outer_closed && !in_hole_strict) {
      ++expected_pt_covers;
    }
    if (in_outer_closed) {
      ++expected_pt_bbox;
    }

    const bool sq_ov_outer = (x + 1 >= 10 && x <= 30 && y + 1 >= 10 && y <= 30);
    const bool sq_in_hole_strict =
        (x > 15 && x + 1 < 20 && y > 15 && y + 1 < 20);
    if (sq_ov_outer) {
      ++expected_poly_bbox;
      if (!sq_in_hole_strict) {
        ++expected_poly_intersects;
      }
    }
  }
  ASSERT_EQ(expected_pt_contains, 325);
  ASSERT_EQ(expected_pt_covers, 425);
  ASSERT_EQ(expected_pt_bbox, 441);
  ASSERT_EQ(expected_poly_bbox, 484);
  ASSERT_EQ(expected_poly_intersects, 475);

  const auto verify_all_filters = [&](int workers) {
    SCOPED_TRACE(fmt::format("workers={}", workers));
    ExecOk(*sess,
           fmt::format("SET max_parallel_workers_per_gather = {}", workers));

    // Symmetry: `ST_Contains(poly, pt)` == `ST_Within(pt, poly)`.
    const int64_t cnt_contains =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_Contains('{}', pt)",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    const int64_t cnt_within =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_Within(pt, '{}')",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    EXPECT_EQ(cnt_contains, expected_pt_contains);
    EXPECT_EQ(cnt_within, expected_pt_contains);

    // Boundary points: `ST_Covers` / `ST_CoveredBy` include outer + hole edges.
    const int64_t cnt_covers =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_Covers('{}', pt)",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    const int64_t cnt_coveredby =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_CoveredBy(pt, '{}')",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    const int64_t cnt_touches =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_Touches('{}', pt)",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    const int64_t cnt_pt_intersects =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_Intersects(pt, '{}')",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    EXPECT_EQ(cnt_covers, expected_pt_covers);
    EXPECT_EQ(cnt_coveredby, expected_pt_covers);
    EXPECT_EQ(cnt_pt_intersects, expected_pt_covers);
    EXPECT_EQ(cnt_touches, expected_pt_covers - expected_pt_contains);

    // BBox overlap `&&` matches the bounding envelope, including hole points.
    const int64_t cnt_pt_bbox =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE pt && '{}'",
                                  env_ewkt))
            .rows[0][0]
            .GetInt8();
    EXPECT_EQ(cnt_pt_bbox, expected_pt_bbox);

    // Polygon-polygon `ST_Intersects` vs `&&` over 10 chunks.
    const int64_t cnt_poly_intersects =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE ST_Intersects(poly, '{}')",
                                  poly_hole_ewkt))
            .rows[0][0]
            .GetInt8();
    const int64_t cnt_poly_bbox =
        ExecOk(*sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                                  "WHERE poly && '{}'",
                                  env_ewkt))
            .rows[0][0]
            .GetInt8();
    EXPECT_EQ(cnt_poly_intersects, expected_poly_intersects);
    EXPECT_EQ(cnt_poly_bbox, expected_poly_bbox);

    // Verify exact row IDs for points strictly inside the hole (16..19)^2
    // satisfy `pt && poly_hole` yet fail `ST_Intersects(poly_hole, pt)`.
    QueryResult hole_only = ExecOk(
        *sess, fmt::format("SELECT COUNT(*) FROM spatial_grid "
                           "WHERE pt && '{}' AND NOT ST_Intersects('{}', pt)",
                           poly_hole_ewkt, poly_hole_ewkt));
    EXPECT_EQ(hole_only.rows[0][0].GetInt8(), 16);
  };

  verify_all_filters(0);
  verify_all_filters(4);

  // Confirm parallel execution activates on the 10,000-row filter scan.
  const std::string par_plan = ExplainText(
      *sess, fmt::format("EXPLAIN ANALYZE SELECT COUNT(*) FROM spatial_grid "
                         "WHERE ST_Contains('{}', pt)",
                         poly_hole_ewkt));
  EXPECT_NE(par_plan.find("workers="), std::string::npos) << par_plan;

  // Parameterized `$1` polygon queries across `ST_Contains`, `ST_Within`,
  // `ST_Intersects`, and `&&` (plus re-binding `$1` on a prepared statement).
  EXPECT_EQ(ExecParamText(*sess,
                          "SELECT COUNT(*) FROM spatial_grid "
                          "WHERE ST_Contains($1, pt)",
                          {poly_hole_ewkt})
                .rows[0][0]
                .GetInt8(),
            expected_pt_contains);
  EXPECT_EQ(ExecParamText(*sess,
                          "SELECT COUNT(*) FROM spatial_grid "
                          "WHERE ST_Within(pt, $1)",
                          {poly_hole_ewkt})
                .rows[0][0]
                .GetInt8(),
            expected_pt_contains);
  EXPECT_EQ(ExecParamText(*sess,
                          "SELECT COUNT(*) FROM spatial_grid "
                          "WHERE ST_Intersects(poly, $1)",
                          {poly_hole_ewkt})
                .rows[0][0]
                .GetInt8(),
            expected_poly_intersects);
  EXPECT_EQ(ExecParamText(*sess,
                          "SELECT COUNT(*) FROM spatial_grid "
                          "WHERE pt && $1",
                          {env_ewkt})
                .rows[0][0]
                .GetInt8(),
            expected_pt_bbox);

  // Re-bind the same prepared statement with two different `$1` polygons to
  // verify `PreparedGeometryCache` invalidates cleanly when `$1` changes.
  ASSERT_TRUE(
      sess->Parse("param_poly_reuse",
                  "SELECT COUNT(*) FROM spatial_grid WHERE ST_Contains($1, pt)",
                  {})
          .ok());
  ASSERT_TRUE(sess->BindText("p1", "param_poly_reuse", {poly_hole_ewkt}).ok());
  auto r1 = sess->ExecutePortal("p1", 0);
  ASSERT_TRUE(r1.ok()) << r1.status().message();
  EXPECT_EQ(r1.value().rows[0][0].GetInt8(), expected_pt_contains);
  ASSERT_TRUE(sess->ClosePortal("p1").ok());

  const std::string small_box =
      "SRID=4326;POLYGON((0 0, 5 0, 5 5, 0 5, 0 0))";  // strictly inside: (1..4)^2 = 16
  ASSERT_TRUE(sess->BindText("p2", "param_poly_reuse", {small_box}).ok());
  auto r2 = sess->ExecutePortal("p2", 0);
  ASSERT_TRUE(r2.ok()) << r2.status().message();
  EXPECT_EQ(r2.value().rows[0][0].GetInt8(), 16);
  ASSERT_TRUE(sess->ClosePortal("p2").ok());
  ASSERT_TRUE(sess->CloseStatement("param_poly_reuse").ok());
  sess->Sync();
}

// =============================================================================
// 2. KNN Ordering (<-> & ST_Distance) with NULL & EMPTY NULLS LAST
// =============================================================================

TEST_F(GeometryOpsSqlTest, KnnOrderingDistanceAndOperatorWithNullsLast) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE knn_items ("
         "  id INT PRIMARY KEY,"
         "  tag TEXT NOT NULL,"
         "  geom GEOMETRY(Geometry, 4326)"
         ")");

  ExecOk(*sess,
         "INSERT INTO knn_items VALUES "
         "(1, 'null_row', NULL),"
         "(2, 'far_pt', 'SRID=4326;POINT(10 0)'),"
         "(3, 'empty_pt', 'SRID=4326;POINT EMPTY'),"
         "(4, 'poly_contains_origin', "
         " 'SRID=4326;POLYGON((-1 -1, 1 -1, 1 1, -1 1, -1 -1))'),"
         "(5, 'dist_3', 'SRID=4326;POINT(0 3)'),"
         "(6, 'empty_poly', 'SRID=4326;POLYGON EMPTY'),"
         "(7, 'origin_pt', 'SRID=4326;POINT(0 0)'),"
         "(8, 'dist_1', 'SRID=4326;LINESTRING(1 -2, 1 2)'),"
         "(9, 'dist_5', 'SRID=4326;POINT(3 4)'),"
         "(10, 'dist_2', 'SRID=4326;POLYGON((2 1, 4 1, 4 3, 2 3, 2 1))')");

  // 2a. Top-5 KNN via `<->` and `ST_Distance` must match identically.
  const QueryResult knn_op =
      ExecOk(*sess,
             "SELECT id, tag, geom <-> ST_Point(0, 0, 4326) AS d "
             "FROM knn_items "
             "ORDER BY geom <-> ST_Point(0, 0, 4326), id "
             "LIMIT 5");
  const QueryResult knn_fn =
      ExecOk(*sess,
             "SELECT id, tag, ST_Distance(geom, ST_Point(0, 0, 4326)) AS d "
             "FROM knn_items "
             "ORDER BY ST_Distance(geom, ST_Point(0, 0, 4326)), id "
             "LIMIT 5");

  ASSERT_EQ(knn_op.rows.size(), 5u);
  ASSERT_EQ(knn_fn.rows.size(), 5u);
  const std::vector<int32_t> expected_top5_ids = {4, 7, 8, 10, 5};
  const std::vector<double> expected_top5_dists = {0.0, 0.0, 1.0,
                                                   std::hypot(2.0, 1.0), 3.0};
  for (size_t i = 0; i < 5u; ++i) {
    EXPECT_EQ(knn_op.rows[i][0].GetInt4(), expected_top5_ids[i]) << i;
    EXPECT_EQ(knn_fn.rows[i][0].GetInt4(), expected_top5_ids[i]) << i;
    EXPECT_NEAR(knn_op.rows[i][2].GetFloat8(), expected_top5_dists[i], 1e-12)
        << i;
    EXPECT_NEAR(knn_fn.rows[i][2].GetFloat8(), expected_top5_dists[i], 1e-12)
        << i;
  }

  // 2b. Full ordering without LIMIT: all 7 finite rows precede the 3 NULL/EMPTY
  //     rows (`NULLS LAST` default for ASC).
  const QueryResult full_op =
      ExecOk(*sess,
             "SELECT id, geom <-> ST_Point(0, 0, 4326) AS d "
             "FROM knn_items "
             "ORDER BY geom <-> ST_Point(0, 0, 4326), id");
  const QueryResult full_fn =
      ExecOk(*sess,
             "SELECT id, ST_Distance(geom, ST_Point(0, 0, 4326)) AS d "
             "FROM knn_items "
             "ORDER BY ST_Distance(geom, ST_Point(0, 0, 4326)), id");
  ASSERT_EQ(full_op.rows.size(), 10u);
  ASSERT_EQ(full_fn.rows.size(), 10u);

  const std::vector<int32_t> expected_all_ids = {4, 7, 8, 10, 5, 9, 2, 1, 3, 6};
  for (size_t i = 0; i < 10u; ++i) {
    EXPECT_EQ(full_op.rows[i][0].GetInt4(), expected_all_ids[i]) << i;
    EXPECT_EQ(full_fn.rows[i][0].GetInt4(), expected_all_ids[i]) << i;
    if (i < 7u) {
      EXPECT_FALSE(full_op.rows[i][1].IsNull()) << i;
      EXPECT_FALSE(full_fn.rows[i][1].IsNull()) << i;
      EXPECT_DOUBLE_EQ(full_op.rows[i][1].GetFloat8(),
                       full_fn.rows[i][1].GetFloat8());
    } else {
      EXPECT_TRUE(full_op.rows[i][1].IsNull()) << i;
      EXPECT_TRUE(full_fn.rows[i][1].IsNull()) << i;
    }
  }

  // 2c. Explicit `DESC NULLS LAST` keeps NULL/EMPTY rows at the tail as well.
  const QueryResult desc_nulls_last =
      ExecOk(*sess,
             "SELECT id, geom <-> ST_Point(0, 0, 4326) AS d "
             "FROM knn_items "
             "ORDER BY geom <-> ST_Point(0, 0, 4326) DESC NULLS LAST, id");
  ASSERT_EQ(desc_nulls_last.rows.size(), 10u);
  EXPECT_EQ(desc_nulls_last.rows[0][0].GetInt4(), 2);  // far_pt (10.0)
  EXPECT_EQ(desc_nulls_last.rows[1][0].GetInt4(), 9);  // dist_5 (5.0)
  for (size_t i = 7; i < 10u; ++i) {
    EXPECT_TRUE(desc_nulls_last.rows[i][1].IsNull()) << i;
  }

  // 2d. Parameterized `$1` KNN query via `<->`.
  const QueryResult param_knn =
      ExecParamText(*sess,
                    "SELECT id, geom <-> $1 AS d FROM knn_items ORDER BY geom "
                    "<-> $1, id LIMIT 5",
                    {"SRID=4326;POINT(0 0)"});
  ASSERT_EQ(param_knn.rows.size(), 5u);
  for (size_t i = 0; i < 5u; ++i) {
    EXPECT_EQ(param_knn.rows[i][0].GetInt4(), expected_top5_ids[i]);
  }
}

// =============================================================================
// 3. LBS Spherical Queries (ST_DistanceSphere & ST_DWithinSphere)
// =============================================================================

TEST_F(GeometryOpsSqlTest, LbsSphericalQueriesAntimeridianDistrictAndErrors) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE cities ("
         "  id INT PRIMARY KEY,"
         "  name TEXT NOT NULL,"
         "  loc GEOMETRY(Point, 4326)"
         ")");
  ExecOk(*sess,
         "INSERT INTO cities VALUES "
         "(1, 'Beijing',  'SRID=4326;POINT(116.4074 39.9042)'),"
         "(2, 'Tianjin',  'SRID=4326;POINT(117.2009 39.0842)'),"
         "(3, 'Shanghai', 'SRID=4326;POINT(121.4737 31.2304)'),"
         "(4, 'EmptyPt',  'SRID=4326;POINT EMPTY'),"
         "(5, 'NullPt',   NULL)");

  const double expected_bj_tj =
      geometry_ops::HaversineMeters(116.4074, 39.9042, 117.2009, 39.0842);
  const double expected_bj_sh =
      geometry_ops::HaversineMeters(116.4074, 39.9042, 121.4737, 31.2304);
  EXPECT_NEAR(expected_bj_tj, 113800.0, 2000.0);
  EXPECT_NEAR(expected_bj_sh, 1067300.0, 5000.0);

  // Nearby city search around Beijing within 150 km.
  const QueryResult nearby =
      ExecOk(*sess,
             "SELECT name, ST_DistanceSphere(loc, ST_Point(116.4074, 39.9042, "
             "4326)) AS m "
             "FROM cities "
             "WHERE ST_DWithinSphere(loc, ST_Point(116.4074, 39.9042, 4326), "
             "150000.0) "
             "ORDER BY m");
  ASSERT_EQ(nearby.rows.size(), 2u);
  EXPECT_EQ(nearby.rows[0][0].GetText(), "Beijing");
  EXPECT_DOUBLE_EQ(nearby.rows[0][1].GetFloat8(), 0.0);
  EXPECT_EQ(nearby.rows[1][0].GetText(), "Tianjin");
  EXPECT_NEAR(nearby.rows[1][1].GetFloat8(), expected_bj_tj, 1e-6);

  // Beijing-Shanghai distance and threshold boundary.
  const QueryResult sh_check = ExecOk(
      *sess,
      "SELECT "
      "  ST_DistanceSphere(loc, ST_Point(116.4074, 39.9042, 4326)), "
      "  ST_DWithinSphere(loc, ST_Point(116.4074, 39.9042, 4326), 1100000.0), "
      "  ST_DWithinSphere(loc, ST_Point(116.4074, 39.9042, 4326), 1000000.0) "
      "FROM cities WHERE name = 'Shanghai'");
  ASSERT_EQ(sh_check.rows.size(), 1u);
  EXPECT_NEAR(sh_check.rows[0][0].GetFloat8(), expected_bj_sh, 1e-6);
  EXPECT_TRUE(sh_check.rows[0][1].GetBool());
  EXPECT_FALSE(sh_check.rows[0][2].GetBool());

  // EMPTY -> NULL for ST_DistanceSphere, false for ST_DWithinSphere.
  const QueryResult empty_res =
      ExecOk(*sess,
             "SELECT "
             "  ST_DistanceSphere(loc, ST_Point(116.4074, 39.9042, 4326)), "
             "  ST_DWithinSphere(loc, ST_Point(116.4074, 39.9042, 4326), 1e9) "
             "FROM cities WHERE name = 'EmptyPt'");
  ASSERT_EQ(empty_res.rows.size(), 1u);
  EXPECT_TRUE(empty_res.rows[0][0].IsNull());
  EXPECT_FALSE(empty_res.rows[0][1].GetBool());

  // Antimeridian `±179.999°` (~222.39 m) across point-point, point-linestring,
  // and point-polygon (testing conservative spherical BBox pruning).
  const double expected_anti =
      geometry_ops::HaversineMeters(179.999, 0.0, -179.999, 0.0);
  EXPECT_NEAR(expected_anti, 222.39, 1.0);
  const QueryResult anti = ExecOk(
      *sess,
      "SELECT "
      "  ST_DistanceSphere('SRID=4326;POINT(179.999 0)', "
      "                    'SRID=4326;POINT(-179.999 0)'), "
      "  ST_DWithinSphere('SRID=4326;POINT(179.999 0)', "
      "                   'SRID=4326;POINT(-179.999 0)', 250.0), "
      "  ST_DWithinSphere('SRID=4326;POINT(179.999 0)', "
      "                   'SRID=4326;POINT(-179.999 0)', 200.0), "
      "  ST_DWithinSphere('SRID=4326;LINESTRING(179.999 -0.001, 179.999 "
      "0.001)', "
      "                   'SRID=4326;POINT(-179.999 0)', 250.0), "
      "  ST_DWithinSphere('SRID=4326;POINT(179.999 0)', "
      "                   'SRID=4326;POLYGON((-179.9995 -0.001, -179.999 "
      "-0.001, "
      "                                      -179.999 0.001, -179.9995 0.001, "
      "                                      -179.9995 -0.001))', 250.0), "
      "  ST_DWithinSphere('SRID=4326;POINT(179.999 0)', "
      "                   'SRID=4326;POLYGON((-179.9995 -0.001, -179.999 "
      "-0.001, "
      "                                      -179.999 0.001, -179.9995 0.001, "
      "                                      -179.9995 -0.001))', 200.0)");
  ASSERT_EQ(anti.rows.size(), 1u);
  EXPECT_NEAR(anti.rows[0][0].GetFloat8(), expected_anti, 1e-6);
  EXPECT_TRUE(anti.rows[0][1].GetBool());
  EXPECT_FALSE(anti.rows[0][2].GetBool());
  EXPECT_TRUE(anti.rows[0][3].GetBool());
  EXPECT_TRUE(anti.rows[0][4].GetBool());
  EXPECT_FALSE(anti.rows[0][5].GetBool());

  // Point strictly inside a district polygon -> 0.0 m & ST_DWithinSphere = true.
  const QueryResult district = ExecOk(
      *sess,
      "SELECT "
      "  ST_DistanceSphere('SRID=4326;POINT(116.4074 39.9042)', "
      "                    'SRID=4326;POLYGON((116.30 39.85, 116.50 39.85, "
      "                                       116.50 40.00, 116.30 40.00, "
      "                                       116.30 39.85))'), "
      "  ST_DWithinSphere('SRID=4326;POINT(116.4074 39.9042)', "
      "                   'SRID=4326;POLYGON((116.30 39.85, 116.50 39.85, "
      "                                      116.50 40.00, 116.30 40.00, "
      "                                      116.30 39.85))', 100.0), "
      "  ST_DWithinSphere('SRID=4326;POINT(116.4074 39.9042)', "
      "                   'SRID=4326;POLYGON((116.30 39.85, 116.50 39.85, "
      "                                      116.50 40.00, 116.30 40.00, "
      "                                      116.30 39.85))', 0.0)");
  ASSERT_EQ(district.rows.size(), 1u);
  EXPECT_DOUBLE_EQ(district.rows[0][0].GetFloat8(), 0.0);
  EXPECT_TRUE(district.rows[0][1].GetBool());
  EXPECT_TRUE(district.rows[0][2].GetBool());

  // Negative distance returns false (never errors).
  const QueryResult neg_d =
      ExecOk(*sess,
             "SELECT ST_DWithinSphere('SRID=4326;POINT(116.4 39.9)', "
             "                        'SRID=4326;POINT(116.4 39.9)', -1.0)");
  ASSERT_EQ(neg_d.rows.size(), 1u);
  EXPECT_FALSE(neg_d.rows[0][0].GetBool());

  // Error parity (`22023`): NaN distance, non-geographic SRID=3857, |lat| > 90,
  // |lon| > 180, and mixed SRID.
  for (const char* bad_sql : {
           "SELECT ST_DWithinSphere('SRID=4326;POINT(116.4 39.9)', "
           "                        'SRID=4326;POINT(116.4 39.9)', "
           "'NaN'::float8)",
           "SELECT ST_DistanceSphere('SRID=3857;POINT(0 0)', "
           "                         'SRID=3857;POINT(100 100)')",
           "SELECT ST_DWithinSphere('SRID=3857;POINT(0 0)', "
           "                        'SRID=3857;POINT(100 100)', 1000.0)",
           "SELECT ST_DistanceSphere('SRID=4326;POINT(0 90.001)', "
           "                         'SRID=4326;POINT(0 0)')",
           "SELECT ST_DWithinSphere('SRID=4326;POINT(0 -95)', "
           "                        'SRID=4326;POINT(0 0)', 1000.0)",
           "SELECT ST_DistanceSphere('SRID=4326;POINT(180.5 0)', "
           "                         'SRID=4326;POINT(0 0)')",
           "SELECT ST_DistanceSphere('SRID=4326;POINT(0 0)', "
           "                         'SRID=3857;POINT EMPTY')",
       }) {
    EXPECT_EQ(ExecErr(*sess, bad_sql).sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << bad_sql;
  }
}

// =============================================================================
// 4. Measurements, Centroid, GENERATED STORED, Views, CHECK & Mixed-SRID
// =============================================================================

TEST_F(GeometryOpsSqlTest,
       MeasurementsCentroidGeneratedStoredViewsCheckAndMixedSrid) {
  {
    auto sess = db_->CreateSession();

    // Table with `GENERATED ALWAYS AS (ST_Area(poly)) STORED` (plus perimeter
    // and centroid), and a `CHECK (poly && ...)` spatial constraint.
    ExecOk(*sess,
           "CREATE TABLE parcels ("
           "  id INT PRIMARY KEY,"
           "  poly GEOMETRY(Polygon, 4326),"
           "  area_val FLOAT8 GENERATED ALWAYS AS (ST_Area(poly)) STORED,"
           "  perim_val FLOAT8 GENERATED ALWAYS AS (ST_Perimeter(poly)) STORED,"
           "  centroid_pt GEOMETRY(Point, 4326) "
           "    GENERATED ALWAYS AS (ST_Centroid(poly)) STORED,"
           "  CHECK (poly && 'SRID=4326;POLYGON((0 0, 100 0, 100 100, 0 100, 0 "
           "0))')"
           ")");

    // Insert polygon with hole, solid rectangle, and NULL (passes CHECK).
    ExecOk(*sess,
           "INSERT INTO parcels (id, poly) VALUES "
           "(1, 'SRID=4326;POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), "
           "                       (2 2, 2 4, 4 4, 4 2, 2 2))'),"
           "(2, 'SRID=4326;POLYGON((20 10, 26 10, 26 14, 20 14, 20 10))'),"
           "(3, NULL)");

    // Explicit write to GENERATED STORED column fails (`428C9`).
    EXPECT_EQ(
        ExecErr(*sess,
                "INSERT INTO parcels (id, poly, area_val) "
                "VALUES (99, 'SRID=4326;POLYGON((0 0, 1 0, 1 1, 0 0))', 1.0)")
            .sql_state(),
        SqlState::GENERATED_ALWAYS);

    // CHECK (g && ...) rejects disjoint polygon and EMPTY polygon (`23514`).
    EXPECT_EQ(
        ExecErr(
            *sess,
            "INSERT INTO parcels (id, poly) VALUES "
            "(99, 'SRID=4326;POLYGON((200 200, 210 200, 210 210, 200 200))')")
            .sql_state(),
        SqlState::CHECK_VIOLATION);
    EXPECT_EQ(ExecErr(*sess,
                      "INSERT INTO parcels (id, poly) VALUES "
                      "(99, 'SRID=4326;POLYGON EMPTY')")
                  .sql_state(),
              SqlState::CHECK_VIOLATION);

    // UPDATE recomputes GENERATED STORED and still enforces CHECK.
    ExecOk(
        *sess,
        "UPDATE parcels "
        "SET poly = 'SRID=4326;POLYGON((20 10, 28 10, 28 15, 20 15, 20 10))' "
        "WHERE id = 2");
    EXPECT_EQ(ExecErr(*sess,
                      "UPDATE parcels "
                      "SET poly = 'SRID=4326;POLYGON((500 500, 501 500, 501 "
                      "501, 500 500))' "
                      "WHERE id = 2")
                  .sql_state(),
              SqlState::CHECK_VIOLATION);

    // `CREATE VIEW` referencing `&&` and `<->` alongside `ST_Area` / `ST_Centroid`.
    ExecOk(*sess,
           "CREATE VIEW v_near_parcels AS "
           "SELECT id, area_val, perim_val, ST_AsEWKT(centroid_pt) AS ctr, "
           "       poly <-> ST_Point(0, 0, 4326) AS dist_origin "
           "FROM parcels "
           "WHERE poly && 'SRID=4326;POLYGON((0 0, 25 0, 25 25, 0 25, 0 0))'");

    const QueryResult v1 =
        ExecOk(*sess,
               "SELECT id, area_val, perim_val, ctr, dist_origin "
               "FROM v_near_parcels ORDER BY dist_origin, id");
    ASSERT_EQ(v1.rows.size(), 2u);
    EXPECT_EQ(v1.rows[0][0].GetInt4(), 1);
    EXPECT_DOUBLE_EQ(v1.rows[0][1].GetFloat8(), 96.0);
    EXPECT_DOUBLE_EQ(v1.rows[0][2].GetFloat8(), 48.0);
    EXPECT_DOUBLE_EQ(v1.rows[0][4].GetFloat8(), 0.0);

    EXPECT_EQ(v1.rows[1][0].GetInt4(), 2);
    EXPECT_DOUBLE_EQ(v1.rows[1][1].GetFloat8(), 40.0);
    EXPECT_DOUBLE_EQ(v1.rows[1][2].GetFloat8(), 26.0);
    EXPECT_EQ(v1.rows[1][3].GetText(), "SRID=4326;POINT (24 12.5)");
    EXPECT_NEAR(v1.rows[1][4].GetFloat8(), std::hypot(20.0, 10.0), 1e-12);

    // Verify ST_Length and ST_Centroid across linear, areal, collection, and EMPTY.
    const QueryResult m = ExecOk(
        *sess,
        "SELECT "
        "  ST_Length('LINESTRING(0 0, 3 4, 3 9)'), "
        "  ST_Area('LINESTRING(0 0, 3 4)'), "
        "  ST_Perimeter('LINESTRING(0 0, 3 4)'), "
        "  ST_Length('POLYGON((0 0, 4 0, 4 3, 0 3, 0 0))'), "
        "  ST_Length('GEOMETRYCOLLECTION(POINT(1 1), LINESTRING(0 0, 0 5), "
        "                               POLYGON((0 0, 4 0, 4 3, 0 3, 0 0)))'), "
        "  ST_Area('GEOMETRYCOLLECTION(POINT(1 1), LINESTRING(0 0, 0 5), "
        "                             POLYGON((0 0, 4 0, 4 3, 0 3, 0 0)))'), "
        "  ST_Perimeter('GEOMETRYCOLLECTION(POINT(1 1), LINESTRING(0 0, 0 5), "
        "                                  POLYGON((0 0, 4 0, 4 3, 0 3, 0 "
        "0)))'), "
        "  ST_AsEWKT(ST_Centroid('SRID=4326;POLYGON EMPTY'))");
    ASSERT_EQ(m.rows.size(), 1u);
    EXPECT_DOUBLE_EQ(m.rows[0][0].GetFloat8(), 10.0);
    EXPECT_DOUBLE_EQ(m.rows[0][1].GetFloat8(), 0.0);
    EXPECT_DOUBLE_EQ(m.rows[0][2].GetFloat8(), 0.0);
    EXPECT_DOUBLE_EQ(m.rows[0][3].GetFloat8(), 0.0);
    EXPECT_DOUBLE_EQ(m.rows[0][4].GetFloat8(), 5.0);
    EXPECT_DOUBLE_EQ(m.rows[0][5].GetFloat8(), 12.0);
    EXPECT_DOUBLE_EQ(m.rows[0][6].GetFloat8(), 14.0);
    EXPECT_EQ(m.rows[0][7].GetText(), "SRID=4326;POINT EMPTY");

    // Mixed-SRID `22023` parity across all 11 predicates and all distances,
    // including non-zero SRID + different non-zero SRID EMPTY!
    for (const char* mixed_sql : {
             "SELECT 'SRID=4326;POINT(0 0)'::geometry && 'SRID=3857;POINT(0 "
             "0)'::geometry",
             "SELECT ST_BBox_Overlaps('SRID=4326;POINT(0 0)', 'SRID=3857;POINT "
             "EMPTY')",
             "SELECT ST_Intersects('SRID=4326;POINT(0 0)', 'SRID=3857;POINT(0 "
             "0)')",
             "SELECT ST_Contains('SRID=4326;POLYGON((0 0,2 0,2 2,0 2,0 0))', "
             "'SRID=3857;POINT(1 1)')",
             "SELECT ST_Within('SRID=3857;POINT(1 1)', 'SRID=4326;POLYGON((0 "
             "0,2 0,2 2,0 2,0 0))')",
             "SELECT ST_Covers('SRID=4326;POLYGON((0 0,2 0,2 2,0 2,0 0))', "
             "'SRID=3857;POINT(1 1)')",
             "SELECT ST_CoveredBy('SRID=3857;POINT(1 1)', "
             "'SRID=4326;POLYGON((0 0,2 0,2 2,0 2,0 0))')",
             "SELECT ST_Touches('SRID=4326;POLYGON((0 0,2 0,2 2,0 2,0 0))', "
             "'SRID=3857;POINT(0 1)')",
             "SELECT ST_Crosses('SRID=4326;LINESTRING(0 0,2 2)', "
             "'SRID=3857;LINESTRING(0 2,2 0)')",
             "SELECT ST_Overlaps('SRID=4326;POLYGON((0 0,2 0,2 2,0 2,0 0))', "
             "'SRID=3857;POLYGON((1 1,3 1,3 3,1 3,1 1))')",
             "SELECT ST_Equals('SRID=4326;POINT EMPTY', 'SRID=3857;POINT "
             "EMPTY')",
             "SELECT ST_Disjoint('SRID=4326;POINT(0 0)', 'SRID=3857;POINT(10 "
             "10)')",
             "SELECT 'SRID=4326;POINT(0 0)'::geometry <-> 'SRID=3857;POINT(1 "
             "1)'::geometry",
             "SELECT ST_Distance('SRID=4326;POINT(0 0)', 'SRID=3857;POINT "
             "EMPTY')",
             "SELECT ST_DWithin('SRID=4326;POINT(0 0)', 'SRID=3857;POINT(1 "
             "1)', 10.0)",
             "SELECT ST_DistanceSphere('SRID=4326;POINT(0 0)', "
             "'SRID=3857;POINT(1 1)')",
             "SELECT ST_DWithinSphere('SRID=4326;POINT(0 0)', "
             "'SRID=3857;POINT(1 1)', 1000.0)",
         }) {
      EXPECT_EQ(ExecErr(*sess, mixed_sql).sql_state(),
                SqlState::INVALID_PARAMETER_VALUE)
          << mixed_sql;
    }

    // SRID=0 remains compatible with non-zero SRID across predicates & operators.
    const QueryResult compat = ExecOk(
        *sess,
        "SELECT 'POINT(11 11)'::geometry && 'SRID=4326;POLYGON((10 10,12 10,12 "
        "12,10 12,10 10))'::geometry, "
        "       'POINT(3 4)'::geometry <-> 'SRID=4326;POINT(0 0)'::geometry");
    ASSERT_EQ(compat.rows.size(), 1u);
    EXPECT_TRUE(compat.rows[0][0].GetBool());
    EXPECT_DOUBLE_EQ(compat.rows[0][1].GetFloat8(), 5.0);
  }

  // Reopen database and confirm `GENERATED STORED`, `CHECK`, and `CREATE VIEW`
  // with `&&` and `<->` survive restart cleanly.
  OpenDb();
  {
    auto sess = db_->CreateSession();
    const QueryResult reopened = ExecOk(
        *sess,
        "SELECT id, area_val, dist_origin FROM v_near_parcels ORDER BY id");
    ASSERT_EQ(reopened.rows.size(), 2u);
    EXPECT_EQ(reopened.rows[0][0].GetInt4(), 1);
    EXPECT_DOUBLE_EQ(reopened.rows[0][1].GetFloat8(), 96.0);
    EXPECT_EQ(reopened.rows[1][0].GetInt4(), 2);
    EXPECT_DOUBLE_EQ(reopened.rows[1][1].GetFloat8(), 40.0);
    EXPECT_NEAR(reopened.rows[1][2].GetFloat8(), std::hypot(20.0, 10.0), 1e-12);

    // Persisted GENERATED STORED and CHECK (poly && ...) reload and enforce
    // cleanly after restart.
    ExecOk(*sess,
           "INSERT INTO parcels (id, poly) VALUES "
           "(4, 'SRID=4326;POLYGON((3 4, 7 4, 7 7, 3 7, 3 4))')");
    const QueryResult after_insert = ExecOk(
        *sess, "SELECT area_val, dist_origin FROM v_near_parcels WHERE id = 4");
    ASSERT_EQ(after_insert.rows.size(), 1u);
    EXPECT_DOUBLE_EQ(after_insert.rows[0][0].GetFloat8(), 12.0);
    EXPECT_DOUBLE_EQ(after_insert.rows[0][1].GetFloat8(), 5.0);

    EXPECT_EQ(ExecErr(*sess,
                      "INSERT INTO parcels (id, poly) VALUES "
                      "(99, 'SRID=4326;POLYGON((200 200, 210 200, 210 210, "
                      "200 210, 200 200))')")
                  .sql_state(),
              SqlState::CHECK_VIOLATION);
  }
}

// =============================================================================
// 5. ST_Extent Parallel & Spilled HashAgg
// =============================================================================

TEST_F(GeometryOpsSqlTest, StExtentParallelAndSpilledHashAgg) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE extent_regions ("
         "  id INT PRIMARY KEY,"
         "  region TEXT NOT NULL,"
         "  geom GEOMETRY"
         ")");

  // Named edge-case groups:
  //   - REG_MULTI: points, linestrings, polygons, NULL, and EMPTY -> POLYGON
  //   - REG_SINGLE_PT: identical points + EMPTY + NULL -> POINT
  //   - REG_COLLINEAR: collinear horizontal points -> 2-point LINESTRING
  //   - REG_ALL_NULL: only NULLs -> NULL
  //   - REG_ALL_EMPTY: only EMPTY geometries (+ NULL) -> NULL
  ExecOk(
      *sess,
      "INSERT INTO extent_regions VALUES "
      "(1,  'REG_MULTI',     'SRID=4326;POINT(-5 2)'),"
      "(2,  'REG_MULTI',     'SRID=4326;LINESTRING(0 10, 4 -3)'),"
      "(3,  'REG_MULTI',     'SRID=4326;POLYGON((1 1, 12 1, 12 6, 1 6, 1 1))'),"
      "(4,  'REG_MULTI',     'SRID=4326;POINT EMPTY'),"
      "(5,  'REG_MULTI',     NULL),"
      "(6,  'REG_SINGLE_PT', 'SRID=4326;POINT(42 17)'),"
      "(7,  'REG_SINGLE_PT', 'SRID=4326;POINT(42 17)'),"
      "(8,  'REG_SINGLE_PT', 'SRID=4326;POINT EMPTY'),"
      "(9,  'REG_SINGLE_PT', NULL),"
      "(10, 'REG_COLLINEAR', 'POINT(1 5)'),"
      "(11, 'REG_COLLINEAR', 'POINT(9 5)'),"
      "(12, 'REG_COLLINEAR', 'POINT EMPTY'),"
      "(13, 'REG_ALL_NULL',  NULL),"
      "(14, 'REG_ALL_NULL',  NULL),"
      "(15, 'REG_ALL_EMPTY', 'SRID=4326;POINT EMPTY'),"
      "(16, 'REG_ALL_EMPTY', 'POLYGON EMPTY'),"
      "(17, 'REG_ALL_EMPTY', NULL)");

  // Add 4,800 rows across 2,400 wide regions (`>= 4096` total rows for parallel
  // execution and ~1 MiB key footprint >> `64kB` `work_mem` to guarantee spill).
  ExecOk(*sess,
         "INSERT INTO extent_regions "
         "SELECT 100 + g,"
         "       repeat('R', 400) || '_' || (g % 2400)::text,"
         "       ST_Point((g % 100)::float8, ((g * 7) % 100)::float8, 4326) "
         "FROM generate_series(0, 4799) AS g");
  ExecOk(*sess, "ANALYZE extent_regions");

  // Keep top-level query free of `ORDER BY region` so the optimizer selects
  // `HashAgg` (rather than `StreamAgg(Sort)`); sort rows in C++ for comparison.
  const std::string agg_sql =
      "SELECT region, ST_AsEWKT(ST_Extent(geom)), ST_Extent(geom) "
      "FROM extent_regions GROUP BY region";

  const auto run_and_collect = [&](std::string_view work_mem, int workers) {
    ExecOk(*sess, fmt::format("SET work_mem = '{}'", work_mem));
    ExecOk(*sess,
           fmt::format("SET max_parallel_workers_per_gather = {}", workers));
    QueryResult res = ExecOk(*sess, agg_sql);
    EXPECT_EQ(CountSpillFiles(), 0u);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
    std::sort(res.rows.begin(), res.rows.end(),
              [](const std::vector<Value>& a, const std::vector<Value>& b) {
                return a[0].GetText() < b[0].GetText();
              });
    return res;
  };

  const QueryResult seq_mem = run_and_collect("64MB", 0);
  const QueryResult par_mem = run_and_collect("64MB", 4);
  const QueryResult seq_spill = run_and_collect("64kB", 0);
  const QueryResult par_spill = run_and_collect("64kB", 4);

  ASSERT_EQ(seq_mem.rows.size(), 2405u);
  EXPECT_EQ(par_mem.rows, seq_mem.rows);
  EXPECT_EQ(seq_spill.rows, seq_mem.rows);
  EXPECT_EQ(par_spill.rows, seq_mem.rows);

  // Confirm `EXPLAIN ANALYZE` under `work_mem = '64kB'` and `workers = 4`
  // exercises BOTH parallel execution (`workers=`) AND `HashAgg` spill (`spill=`).
  ExecOk(*sess, "SET work_mem = '64kB'");
  ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
  const std::string plan = ExplainText(*sess, "EXPLAIN ANALYZE " + agg_sql);
  EXPECT_NE(plan.find("HashAgg"), std::string::npos) << plan;
  EXPECT_NE(plan.find("spill="), std::string::npos) << plan;
  EXPECT_NE(plan.find("workers="), std::string::npos) << plan;
  EXPECT_EQ(CountSpillFiles(), 0u);
  EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);

  // Verify specific edge-case groups in the spilled parallel output.
  auto find_group = [&](std::string_view name) -> const std::vector<Value>& {
    for (const auto& r : par_spill.rows) {
      if (r[0].GetText() == name) {
        return r;
      }
    }
    ADD_FAILURE() << "Missing group: " << name;
    return par_spill.rows[0];
  };
  EXPECT_EQ(find_group("REG_MULTI")[1].GetText(),
            "SRID=4326;POLYGON ((-5 -3, 12 -3, 12 10, -5 10, -5 -3))");
  EXPECT_EQ(find_group("REG_SINGLE_PT")[1].GetText(),
            "SRID=4326;POINT (42 17)");
  EXPECT_EQ(find_group("REG_COLLINEAR")[1].GetText(), "LINESTRING (1 5, 9 5)");
  EXPECT_TRUE(find_group("REG_ALL_NULL")[1].IsNull());
  EXPECT_TRUE(find_group("REG_ALL_NULL")[2].IsNull());
  EXPECT_TRUE(find_group("REG_ALL_EMPTY")[1].IsNull());
  EXPECT_TRUE(find_group("REG_ALL_EMPTY")[2].IsNull());

  // Verify mixed-SRID (`SRID=4326` + `SRID=3857;POINT EMPTY`) fails with
  // `22023` both in-memory and mid-spill across parallel workers/chunks (4,802
  // rows >= 4,096 parallel threshold, one BAD_MIX row early and one late) with
  // zero leaked spill files / RAM.
  ExecOk(*sess,
         "CREATE TABLE extent_mixed (id INT PRIMARY KEY, region TEXT NOT NULL, "
         "geom GEOMETRY)");
  ExecOk(*sess,
         "INSERT INTO extent_mixed VALUES "
         "(1, 'BAD_MIX', 'SRID=4326;POINT(1 2)')");
  ExecOk(*sess,
         "INSERT INTO extent_mixed "
         "SELECT g, repeat('M', 400) || '_' || (g % 2400)::text, "
         "       ST_Point(g::float8, g::float8, 4326) "
         "FROM generate_series(2, 4801) AS g");
  ExecOk(*sess,
         "INSERT INTO extent_mixed VALUES "
         "(9002, 'BAD_MIX', 'SRID=3857;POINT EMPTY')");
  ExecOk(*sess, "ANALYZE extent_mixed");

  ExecOk(*sess, "SET max_parallel_workers_per_gather = 4");
  for (const char* wm : {"64MB", "64kB"}) {
    ExecOk(*sess, fmt::format("SET work_mem = '{}'", wm));
    EXPECT_EQ(ExecErr(*sess,
                      "SELECT region, ST_Extent(geom) "
                      "FROM extent_mixed GROUP BY region")
                  .sql_state(),
              SqlState::INVALID_PARAMETER_VALUE)
        << "work_mem=" << wm;
    EXPECT_EQ(CountSpillFiles(), 0u);
    EXPECT_EQ(db_->memory_pool()->QueryCurrentBytes(), 0u);
  }

  ExecOk(*sess, "RESET work_mem");
  ExecOk(*sess, "RESET max_parallel_workers_per_gather");
}

// =============================================================================
// 6. Non-Regression: ARRAY && ARRAY and VECTOR <-> VECTOR HNSW Index Queries
// =============================================================================

TEST_F(GeometryOpsSqlTest, ArrayOverlapAndVectorHnswKnnNonRegression) {
  auto sess = db_->CreateSession();

  // 6a. `ARRAY && ARRAY` operator dispatch (`'{2,3}'`, `NULL`, `$1`, 42883).
  const QueryResult arr_scalar = ExecOk(*sess,
                                        "SELECT "
                                        "  ARRAY[1, 2] && ARRAY[2, 3], "
                                        "  ARRAY[1, 2] && '{2,3}', "
                                        "  ARRAY[1, 2] && '{3,4}', "
                                        "  ARRAY[1, 2] && NULL, "
                                        "  NULL && ARRAY[1, 2], "
                                        "  ARRAY[1, NULL] && ARRAY[NULL::int]");
  ASSERT_EQ(arr_scalar.rows.size(), 1u);
  EXPECT_TRUE(arr_scalar.rows[0][0].GetBool());
  EXPECT_TRUE(arr_scalar.rows[0][1].GetBool());
  EXPECT_FALSE(arr_scalar.rows[0][2].GetBool());
  EXPECT_TRUE(arr_scalar.rows[0][3].IsNull());
  EXPECT_TRUE(arr_scalar.rows[0][4].IsNull());
  EXPECT_FALSE(arr_scalar.rows[0][5].GetBool());

  ExecOk(*sess, "CREATE TABLE arr_t (id INT PRIMARY KEY, tags INT[])");
  ExecOk(*sess,
         "INSERT INTO arr_t VALUES "
         "(1, ARRAY[1, 2]), (2, ARRAY[3, 4]), (3, ARRAY[5, 6]), (4, NULL)");

  const QueryResult arr_lit =
      ExecOk(*sess, "SELECT id FROM arr_t WHERE tags && '{2,3}' ORDER BY id");
  ASSERT_EQ(arr_lit.rows.size(), 2u);
  EXPECT_EQ(arr_lit.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(arr_lit.rows[1][0].GetInt4(), 2);

  EXPECT_TRUE(
      ExecOk(*sess, "SELECT id FROM arr_t WHERE tags && NULL").rows.empty());
  EXPECT_EQ(
      ExecParamText(*sess, "SELECT id FROM arr_t WHERE tags && $1 ORDER BY id",
                    {"{2,5}"})
          .rows.size(),
      2u);

  // Cross-type operator errors (`42883`).
  for (const char* bad_op : {
           "SELECT ARRAY[1, 2] && 'POINT(0 0)'::geometry",
           "SELECT 'POINT(0 0)'::geometry && ARRAY[1, 2]",
           "SELECT '[1,2]'::vector <-> 'POINT(1 2)'::geometry",
           "SELECT 'POINT(1 2)'::geometry <-> '[1,2]'::vector",
       }) {
    EXPECT_EQ(ExecErr(*sess, bad_op).sql_state(), SqlState::UNDEFINED_FUNCTION)
        << bad_op;
  }

  // 6b. `VECTOR <-> VECTOR` HNSW index scan (`VectorIndexScan`) alongside
  //     a `GEOMETRY` column on the same table.
  ExecOk(*sess,
         "CREATE TABLE vec_geo_docs ("
         "  id INT PRIMARY KEY,"
         "  emb VECTOR(4) NOT NULL,"
         "  pt GEOMETRY(Point, 4326) NOT NULL"
         ")");

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::string ins = "INSERT INTO vec_geo_docs VALUES ";
  for (int i = 0; i < 200; ++i) {
    if (i > 0) {
      ins += ",";
    }
    const float v0 = dist(rng);
    const float v1 = dist(rng);
    const float v2 = dist(rng);
    const float v3 = dist(rng);
    fmt::format_to(std::back_inserter(ins),
                   "({}, '[{:.5f},{:.5f},{:.5f},{:.5f}]', "
                   "ST_Point({}.0, {}.0, 4326))",
                   i, v0, v1, v2, v3, i % 20, i / 20);
  }
  ExecOk(*sess, ins);

  ExecOk(*sess,
         "CREATE INDEX idx_vec_geo_hnsw ON vec_geo_docs "
         "USING hnsw (emb vector_l2_ops) WITH (m = 16, ef_construction = 64)");
  ExecOk(*sess, "ANALYZE vec_geo_docs");
  ExecOk(*sess, "SET hnsw.ef_search = 64");

  const std::string knn_sql =
      "SELECT id, emb <-> '[0.25,-0.5,0.5,-0.25]' AS vdist, "
      "       pt <-> 'SRID=4326;POINT(0 0)'::geometry AS gdist "
      "FROM vec_geo_docs "
      "ORDER BY vdist LIMIT 5";

  const std::string vec_plan =
      ExplainText(*sess, "EXPLAIN (ANALYZE, BUFFERS) " + knn_sql);
  EXPECT_NE(vec_plan.find("VectorIndexScan on vec_geo_docs using "
                          "idx_vec_geo_hnsw"),
            std::string::npos)
      << vec_plan;
  EXPECT_NE(vec_plan.find("hnsw_visited="), std::string::npos) << vec_plan;
  EXPECT_EQ(vec_plan.find("fallback=exact"), std::string::npos) << vec_plan;

  ExecOk(*sess, "SET enable_indexscan = on");
  const QueryResult hnsw_res = ExecOk(*sess, knn_sql);
  ASSERT_EQ(hnsw_res.rows.size(), 5u);

  ExecOk(*sess, "SET enable_indexscan = off");
  const QueryResult exact_res = ExecOk(*sess, knn_sql);
  ASSERT_EQ(exact_res.rows.size(), 5u);
  ExecOk(*sess, "SET enable_indexscan = on");

  std::set<int32_t> exact_ids;
  for (const auto& row : exact_res.rows) {
    exact_ids.insert(row[0].GetInt4());
  }
  int hits = 0;
  for (size_t i = 0; i < 5u; ++i) {
    if (exact_ids.contains(hnsw_res.rows[i][0].GetInt4())) {
      ++hits;
    }
    const int32_t id = hnsw_res.rows[i][0].GetInt4();
    EXPECT_DOUBLE_EQ(
        hnsw_res.rows[i][2].GetFloat8(),
        std::hypot(static_cast<double>(id % 20), static_cast<double>(id / 20)));
  }
  EXPECT_EQ(hits, 5);
}

}  // namespace
}  // namespace rocksql
