// =============================================================================
// tests/unit/geometry_ops_test.cpp — GEOS Compute & Fast-Path Unit Tests
// =============================================================================
//
// Exercises `geometry_types.hpp` BBox primitives, `geometry_geos.{hpp,cpp}`
// GEOS 3.15 compute & prepared geometry gateway, and `geometry_ops.{hpp,cpp}`
// hybrid fast-path dispatcher:
//   - BBox helpers (`BBoxOverlaps`, `BBoxContains`, `BBoxEquals`,
//     `BBoxMinDistSq`) and `EvalBBoxOverlaps` (`&&`).
//   - Full 10-predicate OGC DE-9IM matrix across all 7 geometry subtypes,
//     boundary touch vs interior containment (`ST_Covers` vs `ST_Contains`),
//     polygon holes, `ST_Crosses` vs `ST_Overlaps`, `ST_Equals` vertex
//     reordering, and `ST_Disjoint == !ST_Intersects`.
//   - Symmetric `PreparedPairView` parity for `(prep_a, nullptr)`,
//     `(nullptr, prep_b)`, and `(prep_a, prep_b)` against unprepared GEOS.
//   - Review Focus #1: Cross-thread migration safety of `PreparedGeometryHandle`
//     (create on Thread A and join -> query on Thread B -> destroy on Thread C).
//   - Review Focus #2: `ST_DistanceSphere` & `ST_DWithinSphere` (Beijing-
//     Shanghai, antimeridian wrap, polar pairs, point inside polygon, mixed
//     SRID / non-geographic SRID / out-of-range bounds `22023`, `NaN`/`<0`/`+Inf`).
//   - Review Focus #3: `ST_Area`, `ST_Length`, `ST_Perimeter`, and
//     `ST_Centroid` (including polygon holes and `GeometryCollection` recursion).
//   - `EMPTY` & mixed-SRID `22023` matrix across all operations.
//   - `PreparedGeometryCache` and `PreparedGeometryLruCache` behavior.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"

namespace rocksql {
namespace {

using geometry_geos::PreparedGeometryCache;
using geometry_geos::PreparedGeometryHandle;
using geometry_geos::PreparedGeometryLruCache;
using geometry_geos::SpatialRelOp;
using geometry_ops::PreparedPairView;

std::string MustParse(std::string_view text, int32_t override_srid = -1) {
  auto res = geometry_codec::ParseText(text, override_srid);
  EXPECT_TRUE(res.ok()) << "ParseText failed for \"" << text
                        << "\": " << res.status().message();
  return res.ok() ? std::move(res).value() : std::string{};
}

std::shared_ptr<const PreparedGeometryHandle> MustPrepare(
    std::string_view rsg1) {
  auto res = geometry_geos::PrepareWkb(geometry_codec::WkbSlice(rsg1));
  EXPECT_TRUE(res.ok()) << "PrepareWkb failed: " << res.status().message();
  return res.ok() ? std::move(res).value() : nullptr;
}

bool MustPred(SpatialRelOp op, std::string_view a, std::string_view b,
              PreparedPairView prep = {}) {
  auto res = geometry_ops::EvalSpatialPredicate(op, a, b, prep);
  EXPECT_TRUE(res.ok()) << "EvalSpatialPredicate failed: "
                        << res.status().message();
  return res.ok() ? res.value() : false;
}

// -----------------------------------------------------------------------------
// 1. BBox Primitives & `&&` Overlap
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, BBoxPrimitivesAndEvalBBoxOverlaps) {
  const BBox2D a{0.0, 0.0, 10.0, 10.0};
  const BBox2D b_inside{2.0, 3.0, 5.0, 7.0};
  const BBox2D b_touch{10.0, 10.0, 12.0, 12.0};
  const BBox2D b_disjoint{13.0, 14.0, 15.0, 16.0};
  const BBox2D b_partial{5.0, 5.0, 15.0, 15.0};

  EXPECT_TRUE(BBoxOverlaps(a, b_inside));
  EXPECT_TRUE(BBoxOverlaps(a, b_touch));
  EXPECT_TRUE(BBoxOverlaps(a, b_partial));
  EXPECT_FALSE(BBoxOverlaps(a, b_disjoint));

  EXPECT_TRUE(BBoxContains(a, a));
  EXPECT_TRUE(BBoxContains(a, b_inside));
  EXPECT_FALSE(BBoxContains(a, b_partial));
  EXPECT_FALSE(BBoxContains(b_inside, a));

  EXPECT_TRUE(BBoxEquals(a, BBox2D{0.0, 0.0, 10.0, 10.0}));
  EXPECT_FALSE(BBoxEquals(a, b_inside));

  EXPECT_DOUBLE_EQ(BBoxMinDistSq(a, b_inside), 0.0);
  EXPECT_DOUBLE_EQ(BBoxMinDistSq(a, b_touch), 0.0);
  EXPECT_DOUBLE_EQ(BBoxMinDistSq(a, b_disjoint), 25.0);  // dx=3, dy=4
  EXPECT_DOUBLE_EQ(BBoxMinDistSq(a, BBox2D{13.0, 2.0, 15.0, 5.0}), 9.0);
  EXPECT_DOUBLE_EQ(BBoxMinDistSq(a, BBox2D{2.0, 14.0, 5.0, 16.0}), 16.0);

  const std::string poly1 =
      MustParse("SRID=4326;POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))");
  const std::string poly2 =
      MustParse("SRID=4326;POLYGON((2 2, 6 2, 6 6, 2 6, 2 2))");
  const std::string poly3 =
      MustParse("SRID=4326;POLYGON((5 5, 7 5, 7 7, 5 7, 5 5))");
  const std::string poly0 = MustParse("POLYGON((5 5, 7 5, 7 7, 5 7, 5 5))");
  const std::string empty_pt = MustParse("SRID=4326;POINT EMPTY");

  auto ov12 = geometry_ops::EvalBBoxOverlaps(poly1, poly2);
  ASSERT_TRUE(ov12.ok());
  EXPECT_TRUE(ov12.value());

  auto ov13 = geometry_ops::EvalBBoxOverlaps(poly1, poly3);
  ASSERT_TRUE(ov13.ok());
  EXPECT_FALSE(ov13.value());

  // SRID=0 is compatible with SRID=4326.
  auto ov20 = geometry_ops::EvalBBoxOverlaps(poly2, poly0);
  ASSERT_TRUE(ov20.ok());
  EXPECT_TRUE(ov20.value());

  auto ov_empty = geometry_ops::EvalBBoxOverlaps(poly1, empty_pt);
  ASSERT_TRUE(ov_empty.ok());
  EXPECT_FALSE(ov_empty.value());
}

// -----------------------------------------------------------------------------
// 2. Full 10-Predicate OGC DE-9IM Matrix Across All Subtypes
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, TenDe9imPredicatesAcrossSubtypes) {
  const std::string poly_hole = MustParse(
      "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 4, 4 4, 4 2, 2 2))");
  const std::string pt_inside = MustParse("POINT(6 6)");
  const std::string pt_boundary = MustParse("POINT(0 5)");
  const std::string pt_in_hole = MustParse("POINT(3 3)");
  const std::string pt_outside = MustParse("POINT(12 12)");

  // Interior point vs polygon with hole.
  EXPECT_TRUE(MustPred(SpatialRelOp::INTERSECTS, poly_hole, pt_inside));
  EXPECT_TRUE(MustPred(SpatialRelOp::CONTAINS, poly_hole, pt_inside));
  EXPECT_TRUE(MustPred(SpatialRelOp::COVERS, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::WITHIN, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::COVERED_BY, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::TOUCHES, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::CROSSES, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::OVERLAPS, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::DISJOINT, poly_hole, pt_inside));
  EXPECT_FALSE(MustPred(SpatialRelOp::EQUALS, poly_hole, pt_inside));

  EXPECT_TRUE(MustPred(SpatialRelOp::WITHIN, pt_inside, poly_hole));
  EXPECT_TRUE(MustPred(SpatialRelOp::COVERED_BY, pt_inside, poly_hole));

  // Boundary point: ST_Covers is TRUE while ST_Contains is FALSE!
  EXPECT_TRUE(MustPred(SpatialRelOp::INTERSECTS, poly_hole, pt_boundary));
  EXPECT_FALSE(MustPred(SpatialRelOp::CONTAINS, poly_hole, pt_boundary));
  EXPECT_TRUE(MustPred(SpatialRelOp::COVERS, poly_hole, pt_boundary));
  EXPECT_TRUE(MustPred(SpatialRelOp::TOUCHES, poly_hole, pt_boundary));
  EXPECT_FALSE(MustPred(SpatialRelOp::WITHIN, pt_boundary, poly_hole));
  EXPECT_TRUE(MustPred(SpatialRelOp::COVERED_BY, pt_boundary, poly_hole));

  // Point inside hole: BBox overlaps & contains, yet topologically disjoint!
  EXPECT_FALSE(MustPred(SpatialRelOp::INTERSECTS, poly_hole, pt_in_hole));
  EXPECT_TRUE(MustPred(SpatialRelOp::DISJOINT, poly_hole, pt_in_hole));
  EXPECT_FALSE(MustPred(SpatialRelOp::CONTAINS, poly_hole, pt_in_hole));
  EXPECT_FALSE(MustPred(SpatialRelOp::COVERS, poly_hole, pt_in_hole));
  EXPECT_FALSE(MustPred(SpatialRelOp::WITHIN, pt_in_hole, poly_hole));
  EXPECT_FALSE(MustPred(SpatialRelOp::COVERED_BY, pt_in_hole, poly_hole));

  // Point outside BBox.
  EXPECT_FALSE(MustPred(SpatialRelOp::INTERSECTS, poly_hole, pt_outside));
  EXPECT_TRUE(MustPred(SpatialRelOp::DISJOINT, poly_hole, pt_outside));

  // Point-Point predicates.
  const std::string pt_a = MustParse("POINT(1 2)");
  const std::string pt_a_dup = MustParse("POINT(1 2)");
  const std::string pt_b = MustParse("POINT(3 4)");
  EXPECT_TRUE(MustPred(SpatialRelOp::INTERSECTS, pt_a, pt_a_dup));
  EXPECT_TRUE(MustPred(SpatialRelOp::CONTAINS, pt_a, pt_a_dup));
  EXPECT_TRUE(MustPred(SpatialRelOp::WITHIN, pt_a, pt_a_dup));
  EXPECT_TRUE(MustPred(SpatialRelOp::COVERS, pt_a, pt_a_dup));
  EXPECT_TRUE(MustPred(SpatialRelOp::COVERED_BY, pt_a, pt_a_dup));
  EXPECT_TRUE(MustPred(SpatialRelOp::EQUALS, pt_a, pt_a_dup));
  EXPECT_FALSE(MustPred(SpatialRelOp::TOUCHES, pt_a, pt_a_dup));
  EXPECT_FALSE(MustPred(SpatialRelOp::CROSSES, pt_a, pt_a_dup));
  EXPECT_FALSE(MustPred(SpatialRelOp::OVERLAPS, pt_a, pt_a_dup));
  EXPECT_FALSE(MustPred(SpatialRelOp::DISJOINT, pt_a, pt_a_dup));
  EXPECT_TRUE(MustPred(SpatialRelOp::DISJOINT, pt_a, pt_b));
  EXPECT_FALSE(MustPred(SpatialRelOp::EQUALS, pt_a, pt_b));

  // Line-Line: ST_Crosses vs ST_Overlaps vs ST_Touches.
  const std::string line_diag1 = MustParse("LINESTRING(0 0, 2 2)");
  const std::string line_diag2 = MustParse("LINESTRING(0 2, 2 0)");
  EXPECT_TRUE(MustPred(SpatialRelOp::CROSSES, line_diag1, line_diag2));
  EXPECT_FALSE(MustPred(SpatialRelOp::OVERLAPS, line_diag1, line_diag2));
  EXPECT_FALSE(MustPred(SpatialRelOp::TOUCHES, line_diag1, line_diag2));

  const std::string line_h1 = MustParse("LINESTRING(0 0, 2 0)");
  const std::string line_h2 = MustParse("LINESTRING(1 0, 3 0)");
  const std::string line_h3 = MustParse("LINESTRING(2 0, 4 0)");
  EXPECT_TRUE(MustPred(SpatialRelOp::OVERLAPS, line_h1, line_h2));
  EXPECT_FALSE(MustPred(SpatialRelOp::CROSSES, line_h1, line_h2));
  EXPECT_TRUE(MustPred(SpatialRelOp::TOUCHES, line_h1, line_h3));
  EXPECT_FALSE(MustPred(SpatialRelOp::OVERLAPS, line_h1, line_h3));

  // Polygon-Polygon: ST_Overlaps vs ST_Touches vs ST_Contains.
  const std::string sq_a = MustParse("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))");
  const std::string sq_b = MustParse("POLYGON((1 1, 3 1, 3 3, 1 3, 1 1))");
  const std::string sq_touch = MustParse("POLYGON((2 0, 4 0, 4 2, 2 2, 2 0))");
  EXPECT_TRUE(MustPred(SpatialRelOp::OVERLAPS, sq_a, sq_b));
  EXPECT_FALSE(MustPred(SpatialRelOp::CROSSES, sq_a, sq_b));
  EXPECT_TRUE(MustPred(SpatialRelOp::TOUCHES, sq_a, sq_touch));
  EXPECT_FALSE(MustPred(SpatialRelOp::OVERLAPS, sq_a, sq_touch));

  // ST_Equals with vertex reordering and orientation reversal.
  const std::string sq_reordered =
      MustParse("POLYGON((2 2, 0 2, 0 0, 2 0, 2 2))");
  EXPECT_TRUE(MustPred(SpatialRelOp::EQUALS, sq_a, sq_reordered));
  EXPECT_TRUE(MustPred(SpatialRelOp::EQUALS,
                       MustParse("LINESTRING(0 0, 1 0, 2 0)"),
                       MustParse("LINESTRING(2 0, 0 0)")));

  // MultiPoint / MultiLineString / MultiPolygon / GeometryCollection.
  const std::string mp1 = MustParse("MULTIPOINT((0 0), (1 1))");
  const std::string mp2 = MustParse("MULTIPOINT((1 1), (2 2))");
  EXPECT_TRUE(MustPred(SpatialRelOp::OVERLAPS, mp1, mp2));

  const std::string mpoly = MustParse(
      "MULTIPOLYGON(((0 0, 2 0, 2 2, 0 2, 0 0)), "
      "((10 10, 12 10, 12 12, 10 12, 10 10)))");
  EXPECT_TRUE(
      MustPred(SpatialRelOp::CONTAINS, mpoly, MustParse("POINT(11 11)")));
  EXPECT_FALSE(
      MustPred(SpatialRelOp::CONTAINS, mpoly, MustParse("POINT(5 5)")));

  const std::string gc =
      MustParse("GEOMETRYCOLLECTION(POINT(1 1), LINESTRING(5 5, 8 8))");
  EXPECT_TRUE(MustPred(SpatialRelOp::INTERSECTS, gc, MustParse("POINT(1 1)")));
  EXPECT_TRUE(MustPred(SpatialRelOp::INTERSECTS, gc,
                       MustParse("LINESTRING(5 8, 8 5)")));
}

// -----------------------------------------------------------------------------
// 3. Symmetric `PreparedPairView` Parity Across Predicates & Distances
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, SymmetricPreparedPairViewParity) {
  const std::string poly_hole = MustParse(
      "SRID=4326;POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), "
      "(2 2, 2 4, 4 4, 4 2, 2 2))");
  const std::string pt_interior = MustParse("SRID=4326;POINT(6 6)");
  const std::string pt_boundary = MustParse("SRID=4326;POINT(0 5)");
  const std::string pt_hole = MustParse("SRID=4326;POINT(3 3)");
  const std::string pt_far = MustParse("SRID=4326;POINT(15 0)");
  const std::string line_cross = MustParse("SRID=4326;LINESTRING(-1 5, 11 5)");
  const std::string line_touch = MustParse("SRID=4326;LINESTRING(0 0, 0 5)");
  const std::string poly_overlap =
      MustParse("SRID=4326;POLYGON((5 5, 12 5, 12 12, 5 12, 5 5))");
  const std::string poly_reordered = MustParse(
      "SRID=4326;POLYGON((10 10, 0 10, 0 0, 10 0, 10 10), "
      "(4 4, 4 2, 2 2, 2 4, 4 4))");

  const std::vector<std::pair<std::string, std::string>> pairs = {
      {poly_hole, pt_interior},  {pt_interior, poly_hole},
      {poly_hole, pt_boundary},  {pt_boundary, poly_hole},
      {poly_hole, pt_hole},      {pt_hole, poly_hole},
      {poly_hole, pt_far},       {pt_far, poly_hole},
      {poly_hole, line_cross},   {line_cross, poly_hole},
      {poly_hole, line_touch},   {line_touch, poly_hole},
      {poly_hole, poly_overlap}, {poly_hole, poly_reordered},
  };

  const std::vector<SpatialRelOp> all_ops = {
      SpatialRelOp::INTERSECTS, SpatialRelOp::CONTAINS,
      SpatialRelOp::WITHIN,     SpatialRelOp::COVERS,
      SpatialRelOp::COVERED_BY, SpatialRelOp::TOUCHES,
      SpatialRelOp::CROSSES,    SpatialRelOp::OVERLAPS,
      SpatialRelOp::DISJOINT,   SpatialRelOp::EQUALS,
  };

  for (const auto& [a, b] : pairs) {
    auto prep_a = MustPrepare(a);
    auto prep_b = MustPrepare(b);

    for (SpatialRelOp op : all_ops) {
      const bool expected = MustPred(op, a, b, {nullptr, nullptr});
      EXPECT_EQ(MustPred(op, a, b, {prep_a.get(), nullptr}), expected)
          << "op=" << static_cast<int>(op) << " (prep_a, nullptr)";
      EXPECT_EQ(MustPred(op, a, b, {nullptr, prep_b.get()}), expected)
          << "op=" << static_cast<int>(op) << " (nullptr, prep_b)";
      EXPECT_EQ(MustPred(op, a, b, {prep_a.get(), prep_b.get()}), expected)
          << "op=" << static_cast<int>(op) << " (prep_a, prep_b)";
    }

    auto d0 = geometry_ops::EvalDistance(a, b, {nullptr, nullptr});
    auto d1 = geometry_ops::EvalDistance(a, b, {prep_a.get(), nullptr});
    auto d2 = geometry_ops::EvalDistance(a, b, {nullptr, prep_b.get()});
    ASSERT_TRUE(d0.ok() && d1.ok() && d2.ok());
    ASSERT_TRUE(d0.value().has_value());
    EXPECT_DOUBLE_EQ(*d1.value(), *d0.value());
    EXPECT_DOUBLE_EQ(*d2.value(), *d0.value());

    const double dist = *d0.value();
    for (double probe : {dist, dist + 0.5, std::max(0.0, dist - 0.5)}) {
      auto w0 = geometry_ops::EvalDWithin(a, b, probe, {nullptr, nullptr});
      auto w1 = geometry_ops::EvalDWithin(a, b, probe, {prep_a.get(), nullptr});
      auto w2 = geometry_ops::EvalDWithin(a, b, probe, {nullptr, prep_b.get()});
      ASSERT_TRUE(w0.ok() && w1.ok() && w2.ok());
      EXPECT_EQ(w1.value(), w0.value());
      EXPECT_EQ(w2.value(), w0.value());
    }

    auto ds0 = geometry_ops::EvalDistanceSphere(a, b, {nullptr, nullptr});
    auto ds1 = geometry_ops::EvalDistanceSphere(a, b, {prep_a.get(), nullptr});
    auto ds2 = geometry_ops::EvalDistanceSphere(a, b, {nullptr, prep_b.get()});
    ASSERT_TRUE(ds0.ok() && ds1.ok() && ds2.ok());
    ASSERT_TRUE(ds0.value().has_value());
    EXPECT_DOUBLE_EQ(*ds1.value(), *ds0.value());
    EXPECT_DOUBLE_EQ(*ds2.value(), *ds0.value());
  }

  // Direct GEOS 3.15 zero-alloc XY point probes vs unprepared GEOS.
  auto prep_hole = MustPrepare(poly_hole);
  for (auto [x, y, exp_intersects, exp_contains] :
       std::vector<std::tuple<double, double, bool, bool>>{
           {6.0, 6.0, true, true},
           {0.0, 5.0, true, false},
           {3.0, 3.0, false, false},
           {12.0, 12.0, false, false},
       }) {
    auto r_ix = geometry_geos::EvalPreparedIntersectsXY(*prep_hole, x, y);
    auto r_ct = geometry_geos::EvalPreparedContainsXY(*prep_hole, x, y);
    ASSERT_TRUE(r_ix.ok() && r_ct.ok());
    EXPECT_EQ(r_ix.value(), exp_intersects);
    EXPECT_EQ(r_ct.value(), exp_contains);
  }
}

// -----------------------------------------------------------------------------
// 4. Review Focus #1: Cross-Thread Migration Safety of `PreparedGeometryHandle`
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, PreparedGeometryCrossThreadMigrationSafety) {
  const std::string poly = MustParse(
      "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 4, 4 4, 4 2, 2 2))");
  const std::string pt_inside = MustParse("POINT(6 6)");
  const std::string pt_hole = MustParse("POINT(3 3)");
  const std::string pt_boundary = MustParse("POINT(0 5)");

  for (int round = 0; round < 5; ++round) {
    std::shared_ptr<const PreparedGeometryHandle> handle_a;

    // Thread A prepares the geometry and completely exits before Thread B runs.
    std::thread thread_a([&]() {
      auto res = geometry_geos::PrepareWkb(geometry_codec::WkbSlice(poly));
      ASSERT_TRUE(res.ok()) << res.status().message();
      handle_a = std::move(res).value();
      ASSERT_TRUE(handle_a->valid());
    });
    thread_a.join();

    // Thread B queries the handle built on exited Thread A.
    std::thread thread_b([&]() {
      auto r_in = geometry_ops::EvalSpatialPredicate(
          SpatialRelOp::CONTAINS, poly, pt_inside, {handle_a.get(), nullptr});
      ASSERT_TRUE(r_in.ok());
      EXPECT_TRUE(r_in.value());

      auto r_within = geometry_ops::EvalSpatialPredicate(
          SpatialRelOp::WITHIN, pt_inside, poly, {nullptr, handle_a.get()});
      ASSERT_TRUE(r_within.ok());
      EXPECT_TRUE(r_within.value());

      auto r_hole = geometry_geos::EvalPreparedContainsXY(*handle_a, 3.0, 3.0);
      ASSERT_TRUE(r_hole.ok());
      EXPECT_FALSE(r_hole.value());

      auto r_bnd = geometry_geos::EvalPreparedContainsXY(*handle_a, 0.0, 5.0);
      ASSERT_TRUE(r_bnd.ok());
      EXPECT_FALSE(r_bnd.value());

      auto r_cov = geometry_ops::EvalSpatialPredicate(
          SpatialRelOp::COVERS, poly, pt_boundary, {handle_a.get(), nullptr});
      ASSERT_TRUE(r_cov.ok());
      EXPECT_TRUE(r_cov.value());

      auto r_dist = geometry_ops::EvalDistance(poly, MustParse("POINT(13 4)"),
                                               {handle_a.get(), nullptr});
      ASSERT_TRUE(r_dist.ok() && r_dist.value().has_value());
      EXPECT_DOUBLE_EQ(*r_dist.value(), 3.0);
    });
    thread_b.join();

    // Thread C moves and destroys the handle on a third distinct thread.
    std::thread thread_c([h = std::move(handle_a)]() mutable {
      ASSERT_TRUE(h->valid());
      ASSERT_EQ(h.use_count(), 1);
      PreparedGeometryHandle moved_out =
          std::move(const_cast<PreparedGeometryHandle&>(*h));
      EXPECT_FALSE(h->valid());
      EXPECT_TRUE(moved_out.valid());
      auto xy = geometry_geos::EvalPreparedContainsXY(moved_out, 6.0, 6.0);
      ASSERT_TRUE(xy.ok());
      EXPECT_TRUE(xy.value());
      h.reset();
      // `moved_out` destroys GEOSPreparedGeometry and GEOSGeometry on Thread C.
    });
    thread_c.join();
  }
}

// -----------------------------------------------------------------------------
// 5. Review Focus #2: `ST_DistanceSphere` & `ST_DWithinSphere`
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, SphericalDistanceAntimeridianPolesAndGuards) {
  // Beijing (116.4074, 39.9042) to Shanghai (121.4737, 31.2304) ~ 1,067.3 km.
  const std::string beijing = MustParse("SRID=4326;POINT(116.4074 39.9042)");
  const std::string shanghai = MustParse("SRID=4326;POINT(121.4737 31.2304)");
  auto d_bj_sh = geometry_ops::EvalDistanceSphere(beijing, shanghai);
  ASSERT_TRUE(d_bj_sh.ok() && d_bj_sh.value().has_value());
  EXPECT_NEAR(*d_bj_sh.value(), 1067311.65, 1.0);

  auto dw_yes = geometry_ops::EvalDWithinSphere(beijing, shanghai, 1070000.0);
  ASSERT_TRUE(dw_yes.ok());
  EXPECT_TRUE(dw_yes.value());
  auto dw_no = geometry_ops::EvalDWithinSphere(beijing, shanghai, 1060000.0);
  ASSERT_TRUE(dw_no.ok());
  EXPECT_FALSE(dw_no.value());

  // Antimeridian pair: POINT(179.999 0) vs POINT(-179.999 0) ~ 222.4 m.
  const std::string anti_east = MustParse("SRID=4326;POINT(179.999 0)");
  const std::string anti_west = MustParse("SRID=4326;POINT(-179.999 0)");
  auto d_anti = geometry_ops::EvalDistanceSphere(anti_east, anti_west);
  ASSERT_TRUE(d_anti.ok() && d_anti.value().has_value());
  EXPECT_NEAR(*d_anti.value(), 222.39, 0.5);

  auto anti_within_500 =
      geometry_ops::EvalDWithinSphere(anti_east, anti_west, 500.0);
  ASSERT_TRUE(anti_within_500.ok());
  EXPECT_TRUE(anti_within_500.value());
  auto anti_within_200 =
      geometry_ops::EvalDWithinSphere(anti_east, anti_west, 200.0);
  ASSERT_TRUE(anti_within_200.ok());
  EXPECT_FALSE(anti_within_200.value());

  // Non-point antimeridian pair must also never be falsely pruned!
  const std::string anti_line =
      MustParse("SRID=4326;LINESTRING(179.999 -0.001, 179.999 0.001)");
  auto anti_line_within =
      geometry_ops::EvalDWithinSphere(anti_line, anti_west, 500.0);
  ASSERT_TRUE(anti_line_within.ok());
  EXPECT_TRUE(anti_line_within.value());

  // Polar pair: POINT(0 89.99) vs POINT(180 89.99) ~ 2,223.9 m.
  const std::string pole_a = MustParse("SRID=4326;POINT(0 89.99)");
  const std::string pole_b = MustParse("SRID=4326;POINT(180 89.99)");
  auto d_pole = geometry_ops::EvalDistanceSphere(pole_a, pole_b);
  ASSERT_TRUE(d_pole.ok() && d_pole.value().has_value());
  EXPECT_NEAR(*d_pole.value(), 2223.9, 1.0);
  EXPECT_TRUE(geometry_ops::EvalDWithinSphere(pole_a, pole_b, 2500.0).value());
  EXPECT_FALSE(geometry_ops::EvalDWithinSphere(pole_a, pole_b, 2000.0).value());

  // Exact pole (90 lat): distance is 0.0 m.
  const std::string north_pole_0 = MustParse("SRID=4326;POINT(0 90)");
  const std::string north_pole_180 = MustParse("SRID=4326;POINT(180 90)");
  auto d_np = geometry_ops::EvalDistanceSphere(north_pole_0, north_pole_180);
  ASSERT_TRUE(d_np.ok() && d_np.value().has_value());
  EXPECT_NEAR(*d_np.value(), 0.0, 1e-6);
  EXPECT_TRUE(geometry_ops::EvalDWithinSphere(north_pole_0, north_pole_180, 0.0)
                  .value());

  // Great-circle over pole shortcut at lat=60, dlon=180 (~6,671.7 km).
  const std::string lat60_0 = MustParse("SRID=4326;POINT(0 60)");
  const std::string lat60_180 = MustParse("SRID=4326;POINT(180 60)");
  auto d_lat60 = geometry_ops::EvalDistanceSphere(lat60_0, lat60_180);
  ASSERT_TRUE(d_lat60.ok() && d_lat60.value().has_value());
  EXPECT_NEAR(*d_lat60.value(), 6671704.8, 10.0);
  EXPECT_TRUE(
      geometry_ops::EvalDWithinSphere(lat60_0, lat60_180, 7000000.0).value());

  // Non-point high-latitude wide-longitude pair must NOT be falsely pruned.
  const std::string line_lat60_0 =
      MustParse("SRID=4326;LINESTRING(0 60, 0 60.001)");
  const std::string line_lat60_180 =
      MustParse("SRID=4326;LINESTRING(180 60, 180 60.001)");
  EXPECT_TRUE(
      geometry_ops::EvalDWithinSphere(line_lat60_0, line_lat60_180, 7000000.0)
          .value());

  // Non-point latitude gap BBox pruning vs acceptance.
  const std::string line_lat0 = MustParse("SRID=4326;LINESTRING(0 0, 10 0)");
  const std::string line_lat2 = MustParse("SRID=4326;LINESTRING(0 2, 10 2)");
  EXPECT_FALSE(
      geometry_ops::EvalDWithinSphere(line_lat0, line_lat2, 200000.0).value());
  EXPECT_TRUE(
      geometry_ops::EvalDWithinSphere(line_lat0, line_lat2, 223000.0).value());

  // Point inside polygon -> 0.0 m.
  const std::string poly_4326 =
      MustParse("SRID=4326;POLYGON((116 39, 117 39, 117 40, 116 40, 116 39))");
  const std::string pt_inside = MustParse("SRID=4326;POINT(116.5 39.5)");
  auto d_inside = geometry_ops::EvalDistanceSphere(poly_4326, pt_inside);
  ASSERT_TRUE(d_inside.ok() && d_inside.value().has_value());
  EXPECT_DOUBLE_EQ(*d_inside.value(), 0.0);
  EXPECT_TRUE(
      geometry_ops::EvalDWithinSphere(poly_4326, pt_inside, 0.0).value());

  // SRID=0 compatible with SRID=4326.
  const std::string pt_srid0 = MustParse("POINT(116.4074 39.9042)");
  auto d_compat = geometry_ops::EvalDistanceSphere(pt_srid0, shanghai);
  ASSERT_TRUE(d_compat.ok() && d_compat.value().has_value());
  EXPECT_DOUBLE_EQ(*d_compat.value(), *d_bj_sh.value());

  // Reject SRID=3857 -> 22023.
  const std::string pt_3857 = MustParse("SRID=3857;POINT(0 0)");
  auto bad_srid = geometry_ops::EvalDistanceSphere(pt_3857, pt_srid0);
  ASSERT_FALSE(bad_srid.ok());
  EXPECT_EQ(bad_srid.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto bad_srid_dw = geometry_ops::EvalDWithinSphere(pt_3857, pt_3857, 100.0);
  ASSERT_FALSE(bad_srid_dw.ok());
  EXPECT_EQ(bad_srid_dw.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Reject out-of-range coordinates -> 22023.
  for (std::string_view bad_wkt :
       {"SRID=4326;POINT(181 0)", "SRID=4326;POINT(-180.001 0)",
        "SRID=4326;POINT(0 91)", "SRID=4326;POINT(0 -90.001)"}) {
    const std::string bad_pt = MustParse(bad_wkt);
    auto r1 = geometry_ops::EvalDistanceSphere(bad_pt, beijing);
    ASSERT_FALSE(r1.ok()) << bad_wkt;
    EXPECT_EQ(r1.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto r2 = geometry_ops::EvalDWithinSphere(beijing, bad_pt, 1000.0);
    ASSERT_FALSE(r2.ok()) << bad_wkt;
    EXPECT_EQ(r2.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // NaN / negative / +Inf distance bounds on both EvalDWithin and EvalDWithinSphere.
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pos_inf = std::numeric_limits<double>::infinity();

  auto nan_euc = geometry_ops::EvalDWithin(beijing, shanghai, qnan);
  ASSERT_FALSE(nan_euc.ok());
  EXPECT_EQ(nan_euc.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto nan_sph = geometry_ops::EvalDWithinSphere(beijing, shanghai, qnan);
  ASSERT_FALSE(nan_sph.ok());
  EXPECT_EQ(nan_sph.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto neg_euc = geometry_ops::EvalDWithin(beijing, beijing, -1.0);
  ASSERT_TRUE(neg_euc.ok());
  EXPECT_FALSE(neg_euc.value());

  auto neg_sph = geometry_ops::EvalDWithinSphere(beijing, beijing, -1.0);
  ASSERT_TRUE(neg_sph.ok());
  EXPECT_FALSE(neg_sph.value());

  auto inf_euc = geometry_ops::EvalDWithin(beijing, shanghai, pos_inf);
  ASSERT_TRUE(inf_euc.ok());
  EXPECT_TRUE(inf_euc.value());

  auto inf_sph = geometry_ops::EvalDWithinSphere(beijing, shanghai, pos_inf);
  ASSERT_TRUE(inf_sph.ok());
  EXPECT_TRUE(inf_sph.value());

  // NaN on EMPTY still -> 22023; +Inf on EMPTY -> false; DWithin exact boundary.
  const std::string empty_4326 = MustParse("SRID=4326;POINT EMPTY");
  EXPECT_EQ(
      geometry_ops::EvalDWithin(empty_4326, beijing, qnan).status().sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(geometry_ops::EvalDWithinSphere(empty_4326, beijing, qnan)
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_FALSE(geometry_ops::EvalDWithin(empty_4326, beijing, pos_inf).value());
  EXPECT_FALSE(
      geometry_ops::EvalDWithinSphere(empty_4326, beijing, pos_inf).value());

  const std::string p00 = MustParse("POINT(0 0)");
  const std::string p34 = MustParse("POINT(3 4)");
  EXPECT_TRUE(geometry_ops::EvalDWithin(p00, p34, 5.0).value());
  EXPECT_FALSE(geometry_ops::EvalDWithin(p00, p34, 4.999999).value());
  EXPECT_TRUE(geometry_ops::EvalDWithin(p00, p00, 0.0).value());
  EXPECT_FALSE(geometry_ops::EvalDWithin(p00, p34, 0.0).value());
}

// -----------------------------------------------------------------------------
// 6. Review Focus #3: `ST_Area`, `ST_Length`, `ST_Perimeter`, `ST_Centroid`
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, AreaLengthPerimeterAndCentroid) {
  const std::string unit_sq = MustParse("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(unit_sq).value(), 1.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(unit_sq).value(), 0.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(unit_sq).value(), 4.0);

  const std::string line = MustParse("LINESTRING(0 0, 3 4, 3 0)");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(line).value(), 0.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(line).value(), 9.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(line).value(), 0.0);

  const std::string pt = MustParse("POINT(1 2)");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(pt).value(), 0.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(pt).value(), 0.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(pt).value(), 0.0);

  const std::string mline =
      MustParse("MULTILINESTRING((0 0, 3 4), (0 0, 0 2))");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(mline).value(), 0.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(mline).value(), 7.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(mline).value(), 0.0);

  // Polygon with hole: perimeter includes inner ring!
  const std::string poly_hole = MustParse(
      "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 4, 4 4, 4 2, 2 2))");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(poly_hole).value(), 96.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(poly_hole).value(), 0.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(poly_hole).value(), 48.0);

  // GeometryCollection recursively separates linear vs areal components.
  const std::string gc = MustParse(
      "GEOMETRYCOLLECTION(LINESTRING(0 0, 3 4), "
      "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0)))");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(gc).value(), 4.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(gc).value(), 5.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(gc).value(), 8.0);

  const std::string nested_gc = MustParse(
      "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(LINESTRING(0 0, 3 4)), "
      "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0)))");
  EXPECT_DOUBLE_EQ(geometry_ops::EvalArea(nested_gc).value(), 4.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalLength(nested_gc).value(), 5.0);
  EXPECT_DOUBLE_EQ(geometry_ops::EvalPerimeter(nested_gc).value(), 8.0);

  // Centroid preserves SRID and returns POINT EMPTY on empty inputs.
  const std::string sq_4326 =
      MustParse("SRID=4326;POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))");
  auto c_sq = geometry_ops::EvalCentroid(sq_4326);
  ASSERT_TRUE(c_sq.ok());
  auto c_sq_hdr = geometry_codec::ReadHeader(c_sq.value());
  ASSERT_TRUE(c_sq_hdr.ok());
  EXPECT_EQ(c_sq_hdr.value().subtype, GeometrySubtype::POINT);
  EXPECT_EQ(c_sq_hdr.value().srid, 4326);
  EXPECT_FALSE(c_sq_hdr.value().is_empty());
  EXPECT_DOUBLE_EQ(c_sq_hdr.value().bbox.min_x, 1.0);
  EXPECT_DOUBLE_EQ(c_sq_hdr.value().bbox.min_y, 1.0);

  const std::string pt_3857 = MustParse("SRID=3857;POINT(5 6)");
  auto c_pt = geometry_ops::EvalCentroid(pt_3857);
  ASSERT_TRUE(c_pt.ok());
  EXPECT_EQ(c_pt.value(), pt_3857);

  const std::string poly_empty_4326 = MustParse("SRID=4326;POLYGON EMPTY");
  auto c_empty = geometry_ops::EvalCentroid(poly_empty_4326);
  ASSERT_TRUE(c_empty.ok());
  auto c_empty_hdr = geometry_codec::ReadHeader(c_empty.value());
  ASSERT_TRUE(c_empty_hdr.ok());
  EXPECT_EQ(c_empty_hdr.value().subtype, GeometrySubtype::POINT);
  EXPECT_EQ(c_empty_hdr.value().srid, 4326);
  EXPECT_TRUE(c_empty_hdr.value().is_empty());

  // GeometryCollection centroid uses highest-dimension components (polygon).
  const std::string gc_centroid = MustParse(
      "SRID=4326;GEOMETRYCOLLECTION(POINT(10 10), "
      "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0)))");
  auto c_gc = geometry_ops::EvalCentroid(gc_centroid);
  ASSERT_TRUE(c_gc.ok());
  auto c_gc_hdr = geometry_codec::ReadHeader(c_gc.value());
  ASSERT_TRUE(c_gc_hdr.ok());
  EXPECT_EQ(c_gc_hdr.value().subtype, GeometrySubtype::POINT);
  EXPECT_EQ(c_gc_hdr.value().srid, 4326);
  EXPECT_DOUBLE_EQ(c_gc_hdr.value().bbox.min_x, 1.0);
  EXPECT_DOUBLE_EQ(c_gc_hdr.value().bbox.min_y, 1.0);

  // Direct GEOS EvalNearestPoints & EvalPreparedNearestPoints check.
  const std::string box = MustParse("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))");
  const std::string far_pt = MustParse("POINT(5 1)");
  auto np1 = geometry_geos::EvalNearestPoints(geometry_codec::WkbSlice(box),
                                              geometry_codec::WkbSlice(far_pt));
  ASSERT_TRUE(np1.ok());
  EXPECT_DOUBLE_EQ(np1.value().x1, 2.0);
  EXPECT_DOUBLE_EQ(np1.value().y1, 1.0);
  EXPECT_DOUBLE_EQ(np1.value().x2, 5.0);
  EXPECT_DOUBLE_EQ(np1.value().y2, 1.0);

  auto prep_box = MustPrepare(box);
  auto np2 = geometry_geos::EvalPreparedNearestPoints(
      *prep_box, geometry_codec::WkbSlice(far_pt));
  ASSERT_TRUE(np2.ok());
  EXPECT_DOUBLE_EQ(np2.value().x1, 2.0);
  EXPECT_DOUBLE_EQ(np2.value().y1, 1.0);
  EXPECT_DOUBLE_EQ(np2.value().x2, 5.0);
  EXPECT_DOUBLE_EQ(np2.value().y2, 1.0);
}

// -----------------------------------------------------------------------------
// 7. `EMPTY` & Mixed-SRID `22023` Matrix
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, EmptyAndMixedSridMatrix) {
  const std::string pt_4326 = MustParse("SRID=4326;POINT(1 2)");
  const std::string pt_3857 = MustParse("SRID=3857;POINT(1 2)");
  const std::string empty_pt_4326 = MustParse("SRID=4326;POINT EMPTY");
  const std::string empty_pt_3857 = MustParse("SRID=3857;POINT EMPTY");
  const std::string empty_pt_0 = MustParse("POINT EMPTY");
  const std::string empty_poly_0 = MustParse("POLYGON EMPTY");
  const std::string poly_0 = MustParse("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))");

  const std::vector<SpatialRelOp> all_ops = {
      SpatialRelOp::INTERSECTS, SpatialRelOp::CONTAINS,
      SpatialRelOp::WITHIN,     SpatialRelOp::COVERS,
      SpatialRelOp::COVERED_BY, SpatialRelOp::TOUCHES,
      SpatialRelOp::CROSSES,    SpatialRelOp::OVERLAPS,
      SpatialRelOp::DISJOINT,   SpatialRelOp::EQUALS,
  };

  // Mixed SRID (both non-empty and both EMPTY) -> 22023 on every binary op.
  for (const auto& [a, b] : std::vector<std::pair<std::string, std::string>>{
           {pt_4326, pt_3857},
           {empty_pt_4326, empty_pt_3857},
       }) {
    auto ov = geometry_ops::EvalBBoxOverlaps(a, b);
    ASSERT_FALSE(ov.ok());
    EXPECT_EQ(ov.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    for (SpatialRelOp op : all_ops) {
      auto r = geometry_ops::EvalSpatialPredicate(op, a, b);
      ASSERT_FALSE(r.ok()) << "op=" << static_cast<int>(op);
      EXPECT_EQ(r.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    }

    auto d = geometry_ops::EvalDistance(a, b);
    ASSERT_FALSE(d.ok());
    EXPECT_EQ(d.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto dw = geometry_ops::EvalDWithin(a, b, 10.0);
    ASSERT_FALSE(dw.ok());
    EXPECT_EQ(dw.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // EMPTY semantics with compatible SRIDs.
  EXPECT_TRUE(MustPred(SpatialRelOp::EQUALS, empty_pt_0, empty_poly_0));
  EXPECT_TRUE(MustPred(SpatialRelOp::EQUALS, empty_pt_4326, empty_poly_0));
  EXPECT_FALSE(MustPred(SpatialRelOp::EQUALS, empty_pt_0, poly_0));

  EXPECT_TRUE(MustPred(SpatialRelOp::DISJOINT, empty_pt_0, poly_0));
  EXPECT_TRUE(MustPred(SpatialRelOp::DISJOINT, empty_pt_0, empty_poly_0));

  for (SpatialRelOp op : {
           SpatialRelOp::INTERSECTS,
           SpatialRelOp::CONTAINS,
           SpatialRelOp::WITHIN,
           SpatialRelOp::COVERS,
           SpatialRelOp::COVERED_BY,
           SpatialRelOp::TOUCHES,
           SpatialRelOp::CROSSES,
           SpatialRelOp::OVERLAPS,
       }) {
    EXPECT_FALSE(MustPred(op, empty_pt_0, poly_0));
    EXPECT_FALSE(MustPred(op, poly_0, empty_pt_0));
    EXPECT_FALSE(MustPred(op, empty_pt_0, empty_poly_0));
  }

  auto d_emp1 = geometry_ops::EvalDistance(empty_pt_0, poly_0);
  ASSERT_TRUE(d_emp1.ok());
  EXPECT_FALSE(d_emp1.value().has_value());

  auto d_emp_sph = geometry_ops::EvalDistanceSphere(empty_pt_4326, pt_4326);
  ASSERT_TRUE(d_emp_sph.ok());
  EXPECT_FALSE(d_emp_sph.value().has_value());

  EXPECT_FALSE(geometry_ops::EvalDWithin(empty_pt_0, poly_0, 100.0).value());
  EXPECT_FALSE(
      geometry_ops::EvalDWithinSphere(empty_pt_4326, pt_4326, 100.0).value());
}

// -----------------------------------------------------------------------------
// 8. `PreparedGeometryCache` & `PreparedGeometryLruCache`
// -----------------------------------------------------------------------------

TEST(GeometryOpsTest, PreparedCachesBehaviorAndEviction) {
  const std::string p1 = MustParse("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))");
  const std::string p2 = MustParse("POLYGON((0 0, 3 0, 3 3, 0 3, 0 0))");
  const std::string p3 = MustParse("POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))");
  const std::string_view w1 = geometry_codec::WkbSlice(p1);
  const std::string_view w2 = geometry_codec::WkbSlice(p2);
  const std::string_view w3 = geometry_codec::WkbSlice(p3);

  PreparedGeometryCache cache;

  // Non-constant slot 0 requires consecutive_hits >= 2 before preparing.
  auto r1 = cache.MaybeGetOrPrepare(0, w1, /*force_prepare=*/false);
  ASSERT_TRUE(r1.ok());
  EXPECT_EQ(r1.value(), nullptr);
  EXPECT_EQ(cache.slots[0].consecutive_hits, 1u);

  auto r2 = cache.MaybeGetOrPrepare(0, w1, /*force_prepare=*/false);
  ASSERT_TRUE(r2.ok());
  ASSERT_NE(r2.value(), nullptr);
  EXPECT_EQ(cache.slots[0].consecutive_hits, 2u);

  auto r3 = cache.MaybeGetOrPrepare(0, w1, /*force_prepare=*/false);
  ASSERT_TRUE(r3.ok());
  EXPECT_EQ(r3.value().get(), r2.value().get());

  // Changing geometry resets streak to 1 and drops cached handle.
  auto r4 = cache.MaybeGetOrPrepare(0, w2, /*force_prepare=*/false);
  ASSERT_TRUE(r4.ok());
  EXPECT_EQ(r4.value(), nullptr);
  EXPECT_EQ(cache.slots[0].consecutive_hits, 1u);

  // Constant slot 1 (force_prepare = true) prepares immediately on miss.
  auto c1 = cache.MaybeGetOrPrepare(1, w2, /*force_prepare=*/true);
  ASSERT_TRUE(c1.ok());
  ASSERT_NE(c1.value(), nullptr);
  auto c2 = cache.MaybeGetOrPrepare(1, w2, /*force_prepare=*/true);
  ASSERT_TRUE(c2.ok());
  EXPECT_EQ(c2.value().get(), c1.value().get());

  cache.Clear();
  EXPECT_EQ(cache.slots[0].prepared, nullptr);
  EXPECT_EQ(cache.slots[1].prepared, nullptr);

  // Bounded LRU cache eviction check (capacity = 2).
  PreparedGeometryLruCache lru(2);
  EXPECT_EQ(lru.size(), 0u);

  auto l1 = lru.GetOrPrepare(101, w1);
  ASSERT_TRUE(l1.ok() && l1.value() != nullptr);
  EXPECT_EQ(lru.size(), 1u);

  auto l2 = lru.GetOrPrepare(102, w2);
  ASSERT_TRUE(l2.ok() && l2.value() != nullptr);
  EXPECT_EQ(lru.size(), 2u);

  // Touch 101 so 102 becomes LRU.
  auto l1_hit = lru.GetOrPrepare(101, w1);
  ASSERT_TRUE(l1_hit.ok());
  EXPECT_EQ(l1_hit.value().get(), l1.value().get());

  // Insert 103 -> evicts 102.
  auto l3 = lru.GetOrPrepare(103, w3);
  ASSERT_TRUE(l3.ok() && l3.value() != nullptr);
  EXPECT_EQ(lru.size(), 2u);

  // 101 must still be cached.
  auto l1_still = lru.GetOrPrepare(101, w1);
  ASSERT_TRUE(l1_still.ok());
  EXPECT_EQ(l1_still.value().get(), l1.value().get());

  // 102 was evicted so re-fetching allocates a fresh handle.
  auto l2_miss = lru.GetOrPrepare(102, w2);
  ASSERT_TRUE(l2_miss.ok() && l2_miss.value() != nullptr);
  EXPECT_NE(l2_miss.value().get(), l2.value().get());
  EXPECT_EQ(lru.size(), 2u);

  // Failed PrepareWkb at full capacity does not corrupt or evict valid cache
  // entries.
  auto bad_lru = lru.GetOrPrepare(999, "bad_wkb");
  ASSERT_FALSE(bad_lru.ok());
  EXPECT_EQ(bad_lru.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(lru.size(), 2u);

  auto l1_after_bad = lru.GetOrPrepare(101, w1);
  ASSERT_TRUE(l1_after_bad.ok());
  EXPECT_EQ(l1_after_bad.value().get(), l1.value().get());

  auto l2_after_bad = lru.GetOrPrepare(102, w2);
  ASSERT_TRUE(l2_after_bad.ok());
  EXPECT_EQ(l2_after_bad.value().get(), l2_miss.value().get());

  lru.Clear();
  EXPECT_EQ(lru.size(), 0u);

  // Zero-capacity LRU still succeeds without retaining entries.
  PreparedGeometryLruCache lru_zero(0);
  auto lz = lru_zero.GetOrPrepare(1, w1);
  ASSERT_TRUE(lz.ok() && lz.value() != nullptr);
  EXPECT_EQ(lru_zero.size(), 0u);
}

}  // namespace
}  // namespace rocksql
