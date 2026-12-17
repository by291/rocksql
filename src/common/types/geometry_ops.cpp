// =============================================================================
// common/types/geometry_ops.cpp — Hybrid Fast-Path & Prepared GEOS Dispatcher
// =============================================================================

#include "common/types/geometry_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/types/geometry_codec.hpp"

namespace rocksql::geometry_ops {
namespace {

using geometry_geos::PreparedGeometryHandle;
using geometry_geos::SpatialRelOp;

[[nodiscard]] bool IsNonEmptyPoint(const GeometryHeader& h,
                                   std::string_view rsg1) noexcept {
  return !h.is_empty() && h.subtype == GeometrySubtype::POINT &&
         geometry_codec::WkbSlice(rsg1).size() >= 21u;
}

[[nodiscard]] Result<std::pair<GeometryHeader, GeometryHeader>>
ReadCompatiblePairHeaders(std::string_view rsg1_a, std::string_view rsg1_b,
                          PreparedPairView prep) {
  auto ha_res = geometry_codec::ReadHeader(rsg1_a);
  if (!ha_res.ok()) {
    return ha_res.status();
  }
  auto hb_res = geometry_codec::ReadHeader(rsg1_b);
  if (!hb_res.ok()) {
    return hb_res.status();
  }

  const GeometryHeader& ha = ha_res.value();
  const GeometryHeader& hb = hb_res.value();
  if (Status st = CheckCompatibleSrid(ha.srid, hb.srid); !st.ok()) {
    return st;
  }
  if ((prep.prep_a != nullptr && !prep.prep_a->valid()) ||
      (prep.prep_b != nullptr && !prep.prep_b->valid())) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid prepared geometry handle");
  }

  return std::pair<GeometryHeader, GeometryHeader>{ha, hb};
}

// Conservative, mathematically sound spherical lower bound (in meters) between
// two non-overlapping geographic `BBox2D`s. Immune to antimeridian wrap
// (`±180°`) and polar convergence (`±90°`).
[[nodiscard]] double SphericalBBoxMinDistMetersLowerBound(
    const BBox2D& a, const BBox2D& b) noexcept {
  constexpr double kDegToRad = std::numbers::pi / 180.0;
  const double dy_deg =
      std::max(0.0, std::max(a.min_y - b.max_y, b.min_y - a.max_y));
  const double dx_raw =
      std::max(0.0, std::max(a.min_x - b.max_x, b.min_x - a.max_x));
  const double max_span_x = std::max(a.max_x - b.min_x, b.max_x - a.min_x);
  const double dx_deg = std::min(dx_raw, std::max(0.0, 360.0 - max_span_x));

  const double max_abs_lat =
      std::max(std::max(std::abs(a.min_y), std::abs(a.max_y)),
               std::max(std::abs(b.min_y), std::abs(b.max_y)));
  const double cos_lat = (max_abs_lat >= 90.0)
                             ? 0.0
                             : std::max(0.0, std::cos(max_abs_lat * kDegToRad));

  const double sin_dphi = std::sin(dy_deg * kDegToRad * 0.5);
  const double sin_dlam = std::sin(dx_deg * kDegToRad * 0.5);
  double h = sin_dphi * sin_dphi + cos_lat * cos_lat * sin_dlam * sin_dlam;
  if (h < 0.0) {
    h = 0.0;
  } else if (h > 1.0) {
    h = 1.0;
  }

  const double min_dist =
      2.0 * kWgs84MeanRadiusMeters * std::asin(std::sqrt(h));
  // 1e-12 relative guard prevents 1-ulp FPU rounding from falsely pruning
  // boundary-exact pairs.
  return min_dist * (1.0 - 1e-12);
}

// Encodes canonical 2D LE `POINT EMPTY` wrapped in `RSG1` with `srid` in O(1)
// without calling GEOS.
[[nodiscard]] Result<std::string> MakeEmptyPointRsg1(int32_t srid) {
  std::string wkb;
  wkb.reserve(21u);
  wkb.push_back(0x01);
  binary_codec::AppendU32Le(&wkb,
                            static_cast<uint32_t>(GeometrySubtype::POINT));
  const uint64_t qnan_bits =
      std::bit_cast<uint64_t>(std::numeric_limits<double>::quiet_NaN());
  binary_codec::AppendU64Le(&wkb, qnan_bits);
  binary_codec::AppendU64Le(&wkb, qnan_bits);
  return geometry_codec::EncodeFromWkb(wkb, srid);
}

// Evaluates symmetric predicates (`INTERSECTS`, `TOUCHES`, `CROSSES`,
// `OVERLAPS`), preferring XY point probes when available for `INTERSECTS`.
[[nodiscard]] Result<bool> EvalSymmetricPred(
    SpatialRelOp op, const GeometryHeader& ha, const GeometryHeader& hb,
    std::string_view rsg1_a, std::string_view rsg1_b, std::string_view wkb_a,
    std::string_view wkb_b, PreparedPairView prep) {
  if (prep.prep_a != nullptr) {
    if (op == SpatialRelOp::INTERSECTS && IsNonEmptyPoint(hb, rsg1_b)) {
      return geometry_geos::EvalPreparedIntersectsXY(
          *prep.prep_a, hb.bbox.min_x, hb.bbox.min_y);
    }
    return geometry_geos::EvalPreparedRel(op, *prep.prep_a, wkb_b);
  }
  if (prep.prep_b != nullptr) {
    if (op == SpatialRelOp::INTERSECTS && IsNonEmptyPoint(ha, rsg1_a)) {
      return geometry_geos::EvalPreparedIntersectsXY(
          *prep.prep_b, ha.bbox.min_x, ha.bbox.min_y);
    }
    return geometry_geos::EvalPreparedRel(op, *prep.prep_b, wkb_a);
  }
  return geometry_geos::EvalSpatialRel(op, wkb_a, wkb_b);
}

// Shared fast-skip dispatcher for unary areal (`ST_Area`/`ST_Perimeter`) and
// linear (`ST_Length`) measurements.
template <typename GeosFn>
[[nodiscard]] Result<double> EvalGeometricMetric(std::string_view rsg1,
                                                 bool areal_metric,
                                                 GeosFn&& geos_fn) {
  auto hdr_res = geometry_codec::ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();
  if (hdr.is_empty()) {
    return 0.0;
  }

  switch (hdr.subtype) {
    case GeometrySubtype::POINT:
    case GeometrySubtype::MULTIPOINT:
      return 0.0;
    case GeometrySubtype::LINESTRING:
    case GeometrySubtype::MULTILINESTRING:
      if (areal_metric) {
        return 0.0;
      }
      return geos_fn(geometry_codec::WkbSlice(rsg1));
    case GeometrySubtype::POLYGON:
    case GeometrySubtype::MULTIPOLYGON:
      if (!areal_metric) {
        return 0.0;
      }
      return geos_fn(geometry_codec::WkbSlice(rsg1));
    case GeometrySubtype::GEOMETRYCOLLECTION:
      return geos_fn(geometry_codec::WkbSlice(rsg1));
    case GeometrySubtype::ANY:
      break;
  }
  return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                       "invalid geometry subtype");
}

}  // namespace

// -----------------------------------------------------------------------------
// Shared Guards & Spherical Distance Primitives
// -----------------------------------------------------------------------------

Status CheckCompatibleSrid(int32_t srid_a, int32_t srid_b) {
  if (srid_a != 0 && srid_b != 0 && srid_a != srid_b) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "Operation on mixed SRID geometries ({} and {})",
                          srid_a, srid_b);
  }
  return Status::Ok();
}

Status CheckGeographicOperand(const GeometryHeader& h) {
  if (h.srid != 0 && h.srid != 4326) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ST_DistanceSphere requires geographic coordinates (SRID 0 or 4326)");
  }
  if (!h.is_empty()) {
    if (h.bbox.min_x < -180.0 || h.bbox.max_x > 180.0 || h.bbox.min_y < -90.0 ||
        h.bbox.max_y > 90.0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "Geographic coordinate out of range: longitude must be in "
          "[-180, 180] and latitude in [-90, 90]");
    }
  }
  return Status::Ok();
}

double HaversineMeters(double lon1, double lat1, double lon2,
                       double lat2) noexcept {
  if (lon1 == lon2 && lat1 == lat2) {
    return 0.0;
  }

  constexpr double kDegToRad = std::numbers::pi / 180.0;
  const double phi1 = lat1 * kDegToRad;
  const double phi2 = lat2 * kDegToRad;
  const double dphi = (lat2 - lat1) * kDegToRad;
  const double dlambda = (lon2 - lon1) * kDegToRad;

  // Clamp exact ±90° pole cosines to 0.0 to eliminate ~1e-17 FPU residue.
  const double cos_phi1 = (std::abs(lat1) == 90.0) ? 0.0 : std::cos(phi1);
  const double cos_phi2 = (std::abs(lat2) == 90.0) ? 0.0 : std::cos(phi2);

  const double sin_dphi = std::sin(dphi * 0.5);
  const double sin_dlambda = std::sin(dlambda * 0.5);
  double a =
      sin_dphi * sin_dphi + cos_phi1 * cos_phi2 * sin_dlambda * sin_dlambda;
  if (a < 0.0) {
    a = 0.0;
  } else if (a > 1.0) {
    a = 1.0;
  }
  return 2.0 * kWgs84MeanRadiusMeters * std::asin(std::sqrt(a));
}

// -----------------------------------------------------------------------------
// Bounding-Box & Topological Predicate Evaluation
// -----------------------------------------------------------------------------

Result<bool> EvalBBoxOverlaps(std::string_view rsg1_a,
                              std::string_view rsg1_b) {
  auto hdrs = ReadCompatiblePairHeaders(rsg1_a, rsg1_b, {});
  if (!hdrs.ok()) {
    return hdrs.status();
  }
  const auto& [ha, hb] = hdrs.value();
  if (ha.is_empty() || hb.is_empty()) {
    return false;
  }
  return BBoxOverlaps(ha.bbox, hb.bbox);
}

Result<bool> EvalSpatialPredicate(SpatialRelOp op, std::string_view rsg1_a,
                                  std::string_view rsg1_b,
                                  PreparedPairView prep) {
  if (op == SpatialRelOp::DISJOINT) {
    auto ix =
        EvalSpatialPredicate(SpatialRelOp::INTERSECTS, rsg1_a, rsg1_b, prep);
    if (!ix.ok()) {
      return ix.status();
    }
    return !ix.value();
  }

  auto hdrs = ReadCompatiblePairHeaders(rsg1_a, rsg1_b, prep);
  if (!hdrs.ok()) {
    return hdrs.status();
  }
  const auto& [ha, hb] = hdrs.value();

  const std::string_view wkb_a = geometry_codec::WkbSlice(rsg1_a);
  const std::string_view wkb_b = geometry_codec::WkbSlice(rsg1_b);
  const bool pt_a = IsNonEmptyPoint(ha, rsg1_a);
  const bool pt_b = IsNonEmptyPoint(hb, rsg1_b);

  if (op == SpatialRelOp::EQUALS) {
    if (ha.is_empty() && hb.is_empty()) {
      return true;
    }
    if (ha.is_empty() != hb.is_empty()) {
      return false;
    }
    if (!BBoxEquals(ha.bbox, hb.bbox)) {
      return false;
    }
    if (pt_a && pt_b) {
      return ha.bbox.min_x == hb.bbox.min_x && ha.bbox.min_y == hb.bbox.min_y;
    }
    if (prep.prep_a != nullptr) {
      return geometry_geos::EvalPreparedRel(SpatialRelOp::EQUALS, *prep.prep_a,
                                            wkb_b);
    }
    if (prep.prep_b != nullptr) {
      return geometry_geos::EvalPreparedRel(SpatialRelOp::EQUALS, *prep.prep_b,
                                            wkb_a);
    }
    return geometry_geos::EvalSpatialRel(SpatialRelOp::EQUALS, wkb_a, wkb_b);
  }

  // Remaining 8 OGC predicates are always false when either operand is EMPTY.
  if (ha.is_empty() || hb.is_empty()) {
    return false;
  }

  // O(1) BBox fast-reject gate.
  switch (op) {
    case SpatialRelOp::CONTAINS:
    case SpatialRelOp::COVERS:
      if (!BBoxContains(ha.bbox, hb.bbox)) {
        return false;
      }
      break;
    case SpatialRelOp::WITHIN:
    case SpatialRelOp::COVERED_BY:
      if (!BBoxContains(hb.bbox, ha.bbox)) {
        return false;
      }
      break;
    case SpatialRelOp::INTERSECTS:
    case SpatialRelOp::TOUCHES:
    case SpatialRelOp::CROSSES:
    case SpatialRelOp::OVERLAPS:
      if (!BBoxOverlaps(ha.bbox, hb.bbox)) {
        return false;
      }
      break;
    case SpatialRelOp::DISJOINT:
    case SpatialRelOp::EQUALS:
      break;
  }

  // Zero-GEOS Point-Point fast path.
  if (pt_a && pt_b) {
    switch (op) {
      case SpatialRelOp::INTERSECTS:
      case SpatialRelOp::CONTAINS:
      case SpatialRelOp::WITHIN:
      case SpatialRelOp::COVERS:
      case SpatialRelOp::COVERED_BY:
        return ha.bbox.min_x == hb.bbox.min_x && ha.bbox.min_y == hb.bbox.min_y;
      case SpatialRelOp::TOUCHES:
      case SpatialRelOp::CROSSES:
      case SpatialRelOp::OVERLAPS:
        // Two single 0D points have empty boundaries and equal dimension with
        // no disjoint interior points, so these three predicates are always false.
        return false;
      case SpatialRelOp::DISJOINT:
      case SpatialRelOp::EQUALS:
        break;
    }
  }

  // Symmetric PreparedGeometry dispatch.
  switch (op) {
    case SpatialRelOp::INTERSECTS:
    case SpatialRelOp::TOUCHES:
    case SpatialRelOp::CROSSES:
    case SpatialRelOp::OVERLAPS:
      return EvalSymmetricPred(op, ha, hb, rsg1_a, rsg1_b, wkb_a, wkb_b, prep);

    case SpatialRelOp::CONTAINS:
      if (prep.prep_a != nullptr) {
        if (pt_b) {
          return geometry_geos::EvalPreparedContainsXY(
              *prep.prep_a, hb.bbox.min_x, hb.bbox.min_y);
        }
        return geometry_geos::EvalPreparedRel(SpatialRelOp::CONTAINS,
                                              *prep.prep_a, wkb_b);
      }
      if (prep.prep_b != nullptr) {
        return geometry_geos::EvalPreparedRel(SpatialRelOp::WITHIN,
                                              *prep.prep_b, wkb_a);
      }
      return geometry_geos::EvalSpatialRel(SpatialRelOp::CONTAINS, wkb_a,
                                           wkb_b);

    case SpatialRelOp::WITHIN:
      // Prefer prepared container `prep_b` so `ST_Within(pt, prep_poly)` hits
      // the zero-allocation `GEOSPreparedContainsXY_r` fast probe.
      if (prep.prep_b != nullptr) {
        if (pt_a) {
          return geometry_geos::EvalPreparedContainsXY(
              *prep.prep_b, ha.bbox.min_x, ha.bbox.min_y);
        }
        return geometry_geos::EvalPreparedRel(SpatialRelOp::CONTAINS,
                                              *prep.prep_b, wkb_a);
      }
      if (prep.prep_a != nullptr) {
        return geometry_geos::EvalPreparedRel(SpatialRelOp::WITHIN,
                                              *prep.prep_a, wkb_b);
      }
      return geometry_geos::EvalSpatialRel(SpatialRelOp::WITHIN, wkb_a, wkb_b);

    case SpatialRelOp::COVERS:
      if (prep.prep_a != nullptr) {
        return geometry_geos::EvalPreparedRel(SpatialRelOp::COVERS,
                                              *prep.prep_a, wkb_b);
      }
      if (prep.prep_b != nullptr) {
        return geometry_geos::EvalPreparedRel(SpatialRelOp::COVERED_BY,
                                              *prep.prep_b, wkb_a);
      }
      return geometry_geos::EvalSpatialRel(SpatialRelOp::COVERS, wkb_a, wkb_b);

    case SpatialRelOp::COVERED_BY:
      if (prep.prep_b != nullptr) {
        return geometry_geos::EvalPreparedRel(SpatialRelOp::COVERS,
                                              *prep.prep_b, wkb_a);
      }
      if (prep.prep_a != nullptr) {
        return geometry_geos::EvalPreparedRel(SpatialRelOp::COVERED_BY,
                                              *prep.prep_a, wkb_b);
      }
      return geometry_geos::EvalSpatialRel(SpatialRelOp::COVERED_BY, wkb_a,
                                           wkb_b);

    case SpatialRelOp::DISJOINT:
    case SpatialRelOp::EQUALS:
      break;
  }

  return geometry_geos::EvalSpatialRel(op, wkb_a, wkb_b);
}

// -----------------------------------------------------------------------------
// Euclidean & Spherical Distance / Proximity Evaluation
// -----------------------------------------------------------------------------

Result<std::optional<double>> EvalDistance(std::string_view rsg1_a,
                                           std::string_view rsg1_b,
                                           PreparedPairView prep) {
  auto hdrs = ReadCompatiblePairHeaders(rsg1_a, rsg1_b, prep);
  if (!hdrs.ok()) {
    return hdrs.status();
  }
  const auto& [ha, hb] = hdrs.value();
  if (ha.is_empty() || hb.is_empty()) {
    return std::optional<double>{std::nullopt};
  }

  if (IsNonEmptyPoint(ha, rsg1_a) && IsNonEmptyPoint(hb, rsg1_b)) {
    return std::optional<double>{std::hypot(ha.bbox.min_x - hb.bbox.min_x,
                                            ha.bbox.min_y - hb.bbox.min_y)};
  }

  const std::string_view wkb_a = geometry_codec::WkbSlice(rsg1_a);
  const std::string_view wkb_b = geometry_codec::WkbSlice(rsg1_b);
  Result<double> dist_res =
      (prep.prep_a != nullptr)
          ? geometry_geos::EvalPreparedDistance(*prep.prep_a, wkb_b)
          : ((prep.prep_b != nullptr)
                 ? geometry_geos::EvalPreparedDistance(*prep.prep_b, wkb_a)
                 : geometry_geos::EvalDistance(wkb_a, wkb_b));
  if (!dist_res.ok()) {
    return dist_res.status();
  }
  return std::optional<double>{dist_res.value()};
}

Result<bool> EvalDWithin(std::string_view rsg1_a, std::string_view rsg1_b,
                         double dist, PreparedPairView prep) {
  auto hdrs = ReadCompatiblePairHeaders(rsg1_a, rsg1_b, prep);
  if (!hdrs.ok()) {
    return hdrs.status();
  }
  const auto& [ha, hb] = hdrs.value();

  if (std::isnan(dist)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "ST_DWithin distance cannot be NaN");
  }
  if (ha.is_empty() || hb.is_empty() || dist < 0.0) {
    return false;
  }
  if (std::isinf(dist)) {
    return true;
  }

  if (dist == 0.0 && !BBoxOverlaps(ha.bbox, hb.bbox)) {
    return false;
  }
  if (BBoxMinDistSq(ha.bbox, hb.bbox) > dist * dist * (1.0 + 1e-13)) {
    return false;
  }

  if (IsNonEmptyPoint(ha, rsg1_a) && IsNonEmptyPoint(hb, rsg1_b)) {
    return std::hypot(ha.bbox.min_x - hb.bbox.min_x,
                      ha.bbox.min_y - hb.bbox.min_y) <= dist;
  }

  const std::string_view wkb_a = geometry_codec::WkbSlice(rsg1_a);
  const std::string_view wkb_b = geometry_codec::WkbSlice(rsg1_b);
  if (prep.prep_a != nullptr) {
    return geometry_geos::EvalPreparedDWithin(*prep.prep_a, wkb_b, dist);
  }
  if (prep.prep_b != nullptr) {
    return geometry_geos::EvalPreparedDWithin(*prep.prep_b, wkb_a, dist);
  }
  return geometry_geos::EvalDWithin(wkb_a, wkb_b, dist);
}

Result<std::optional<double>> EvalDistanceSphere(std::string_view rsg1_a,
                                                 std::string_view rsg1_b,
                                                 PreparedPairView prep) {
  auto hdrs = ReadCompatiblePairHeaders(rsg1_a, rsg1_b, prep);
  if (!hdrs.ok()) {
    return hdrs.status();
  }
  const auto& [ha, hb] = hdrs.value();
  if (Status st = CheckGeographicOperand(ha); !st.ok()) {
    return st;
  }
  if (Status st = CheckGeographicOperand(hb); !st.ok()) {
    return st;
  }
  if (ha.is_empty() || hb.is_empty()) {
    return std::optional<double>{std::nullopt};
  }

  if (IsNonEmptyPoint(ha, rsg1_a) && IsNonEmptyPoint(hb, rsg1_b)) {
    return std::optional<double>{HaversineMeters(ha.bbox.min_x, ha.bbox.min_y,
                                                 hb.bbox.min_x, hb.bbox.min_y)};
  }

  if (BBoxOverlaps(ha.bbox, hb.bbox)) {
    auto ix_res =
        EvalSpatialPredicate(SpatialRelOp::INTERSECTS, rsg1_a, rsg1_b, prep);
    if (!ix_res.ok()) {
      return ix_res.status();
    }
    if (ix_res.value()) {
      return std::optional<double>{0.0};
    }
  }

  const std::string_view wkb_a = geometry_codec::WkbSlice(rsg1_a);
  const std::string_view wkb_b = geometry_codec::WkbSlice(rsg1_b);
  auto pair_res =
      (prep.prep_a != nullptr)
          ? geometry_geos::EvalPreparedNearestPoints(*prep.prep_a, wkb_b)
          : ((prep.prep_b != nullptr)
                 ? geometry_geos::EvalPreparedNearestPoints(*prep.prep_b, wkb_a)
                 : geometry_geos::EvalNearestPoints(wkb_a, wkb_b));
  if (!pair_res.ok()) {
    return pair_res.status();
  }

  const geometry_geos::NearestPointPair& np = pair_res.value();
  return std::optional<double>{HaversineMeters(np.x1, np.y1, np.x2, np.y2)};
}

Result<bool> EvalDWithinSphere(std::string_view rsg1_a, std::string_view rsg1_b,
                               double meters, PreparedPairView prep) {
  auto hdrs = ReadCompatiblePairHeaders(rsg1_a, rsg1_b, prep);
  if (!hdrs.ok()) {
    return hdrs.status();
  }
  const auto& [ha, hb] = hdrs.value();
  if (Status st = CheckGeographicOperand(ha); !st.ok()) {
    return st;
  }
  if (Status st = CheckGeographicOperand(hb); !st.ok()) {
    return st;
  }
  if (std::isnan(meters)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "ST_DWithinSphere distance cannot be NaN");
  }
  if (ha.is_empty() || hb.is_empty() || meters < 0.0) {
    return false;
  }
  if (std::isinf(meters)) {
    return true;
  }

  if (IsNonEmptyPoint(ha, rsg1_a) && IsNonEmptyPoint(hb, rsg1_b)) {
    return HaversineMeters(ha.bbox.min_x, ha.bbox.min_y, hb.bbox.min_x,
                           hb.bbox.min_y) <= meters;
  }

  if (!BBoxOverlaps(ha.bbox, hb.bbox) &&
      SphericalBBoxMinDistMetersLowerBound(ha.bbox, hb.bbox) > meters) {
    return false;
  }

  auto dist_res = EvalDistanceSphere(rsg1_a, rsg1_b, prep);
  if (!dist_res.ok()) {
    return dist_res.status();
  }
  if (!dist_res.value().has_value()) {
    return false;
  }
  return *dist_res.value() <= meters;
}

// -----------------------------------------------------------------------------
// Measurements & Centroid
// -----------------------------------------------------------------------------

Result<double> EvalArea(std::string_view rsg1) {
  return EvalGeometricMetric(rsg1, /*areal_metric=*/true,
                             geometry_geos::EvalArea);
}

Result<double> EvalLength(std::string_view rsg1) {
  return EvalGeometricMetric(rsg1, /*areal_metric=*/false,
                             geometry_geos::EvalLength);
}

Result<double> EvalPerimeter(std::string_view rsg1) {
  return EvalGeometricMetric(rsg1, /*areal_metric=*/true,
                             geometry_geos::EvalPerimeter);
}

Result<std::string> EvalCentroid(std::string_view rsg1) {
  auto hdr_res = geometry_codec::ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();

  if (hdr.is_empty()) {
    if (hdr.subtype == GeometrySubtype::POINT) {
      return std::string(rsg1);
    }
    return MakeEmptyPointRsg1(hdr.srid);
  }

  if (hdr.subtype == GeometrySubtype::POINT) {
    return std::string(rsg1);
  }

  auto wkb_res = geometry_geos::EvalCentroidWkb(geometry_codec::WkbSlice(rsg1));
  if (!wkb_res.ok()) {
    return wkb_res.status();
  }
  return geometry_codec::EncodeFromWkb(wkb_res.value(), hdr.srid);
}

}  // namespace rocksql::geometry_ops
