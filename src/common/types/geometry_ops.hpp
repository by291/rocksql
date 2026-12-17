#pragma once

// =============================================================================
// common/types/geometry_ops.hpp — Hybrid Fast-Path & Prepared GEOS Dispatcher
// =============================================================================
//
// Unified spatial compute engine over `RSG1` geometry payloads:
//   - Strict mixed-SRID guard (`22023`) and geographic coordinate/SRID checks
//     for `ST_DistanceSphere` / `ST_DWithinSphere`.
//   - O(1) 32-byte `BBox2D` short-circuiting (`BBoxOverlaps`, `BBoxContains`,
//     `BBoxEquals`, `BBoxMinDistSq`, and antimeridian/pole-safe spherical BBox
//     lower bounds).
//   - Zero-allocation `Point-Point` Euclidean and WGS84 Haversine math.
//   - Symmetric `PreparedPairView` dispatching (`ST_Within` / `ST_CoveredBy`
//     handle flipping and GEOS 3.15 zero-alloc XY point fast probes).
//   - PostGIS-exact `EMPTY`, `ST_Length` vs `ST_Perimeter`, and `ST_Centroid`
//     semantics.
//
// Dependency Invariant:
//   Zero `<geos_c.h>` includes; delegates GEOS operations strictly through
//   `geometry_geos.hpp`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_types.hpp"

namespace rocksql::geometry_ops {

// IUGG/PostGIS WGS84 mean spherical Earth radius in meters.
inline constexpr double kWgs84MeanRadiusMeters = 6371008.8;

// Enforces PostGIS SRID compatibility: `0` (unspecified) is compatible with any
// SRID, whereas two distinct non-zero SRIDs fail with `SQLSTATE 22023`.
[[nodiscard]] Status CheckCompatibleSrid(int32_t srid_a, int32_t srid_b);

// Enforces `SRID in {0, 4326}` and `lon in [-180, 180]`, `lat in [-90, 90]`
// for non-empty geometries in O(1) via `RSG1`'s exact `BBox2D` extrema.
[[nodiscard]] Status CheckGeographicOperand(const GeometryHeader& h);

// Computes great-circle WGS84 spherical distance in meters between two
// `(lon, lat)` degree pairs using the numerically stable Haversine formula.
[[nodiscard]] double HaversineMeters(double lon1, double lat1, double lon2,
                                     double lat2) noexcept;

// Optional non-owning view of pre-prepared handles for either or both operands.
struct PreparedPairView {
  const geometry_geos::PreparedGeometryHandle* prep_a = nullptr;
  const geometry_geos::PreparedGeometryHandle* prep_b = nullptr;
};

// `&&` bounding-box overlap (`false` if either geometry is `EMPTY`).
[[nodiscard]] Result<bool> EvalBBoxOverlaps(std::string_view rsg1_a,
                                            std::string_view rsg1_b);

// Evaluates any of the 10 OGC DE-9IM predicates using O(1) `EMPTY`/BBox/Point
// fast paths, symmetric prepared dispatch, and GEOS fallback.
[[nodiscard]] Result<bool> EvalSpatialPredicate(geometry_geos::SpatialRelOp op,
                                                std::string_view rsg1_a,
                                                std::string_view rsg1_b,
                                                PreparedPairView prep = {});

// Euclidean 2D minimum distance (`std::nullopt` when either geometry is `EMPTY`).
[[nodiscard]] Result<std::optional<double>> EvalDistance(
    std::string_view rsg1_a, std::string_view rsg1_b,
    PreparedPairView prep = {});

// Euclidean 2D proximity predicate (`NaN -> 22023`, `dist < 0 -> false`,
// `EMPTY -> false`, `+Inf -> true` for valid non-empty inputs).
[[nodiscard]] Result<bool> EvalDWithin(std::string_view rsg1_a,
                                       std::string_view rsg1_b, double dist,
                                       PreparedPairView prep = {});

// WGS84 spherical minimum distance in meters (`std::nullopt` when either
// geometry is `EMPTY`, after SRID and geographic bounds validation).
[[nodiscard]] Result<std::optional<double>> EvalDistanceSphere(
    std::string_view rsg1_a, std::string_view rsg1_b,
    PreparedPairView prep = {});

// WGS84 spherical proximity predicate in meters with antimeridian- and
// pole-safe conservative BBox pruning.
[[nodiscard]] Result<bool> EvalDWithinSphere(std::string_view rsg1_a,
                                             std::string_view rsg1_b,
                                             double meters,
                                             PreparedPairView prep = {});

// Planar 2D area (`0.0` for points, lines, and `EMPTY` geometries).
[[nodiscard]] Result<double> EvalArea(std::string_view rsg1);

// Planar 2D length of linear components (`0.0` for points, polygons, and
// `EMPTY`; recurses into `GeometryCollection` linear members only).
[[nodiscard]] Result<double> EvalLength(std::string_view rsg1);

// Planar 2D perimeter of areal boundaries (`0.0` for points, lines, and
// `EMPTY`; recurses into `GeometryCollection` areal members only).
[[nodiscard]] Result<double> EvalPerimeter(std::string_view rsg1);

// Geometric centroid as canonical `RSG1` preserving the input's SRID (`POINT
// EMPTY` on any `EMPTY` input).
[[nodiscard]] Result<std::string> EvalCentroid(std::string_view rsg1);

}  // namespace rocksql::geometry_ops
