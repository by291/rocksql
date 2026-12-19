#pragma once

// =============================================================================
// common/types/geometry_types.hpp — Spatial Subtypes, Typmod & `RSG1` Header
// =============================================================================
//
// Defines RockSQL's lightweight, zero-GEOS geometry vocabulary shared across
// `common/types`, `catalog`, `parser`, `binder`, `execution`, and `spatial_index`:
//   - `GeometrySubtype`: OGC 2D Simple Features discriminator (`0 = ANY`,
//     `1..7 = Point..GeometryCollection`).
//   - `BBox2D`: 32-byte axis-aligned 2D bounding box (`4 x IEEE-754 float64`).
//   - `GeometryHeader`: unpacked representation of the fixed 40-byte `RSG1`
//     envelope prefix stored at the front of every `TypeId::GEOMETRY` payload:
//       [version_flags:1B][geom_subtype:1B][reserved:2B][srid:4B LE]
//       [bbox:32B (min_x, min_y, max_x, max_y as float64 LE)]
//       [canonical 2D LE ISO WKB bytes...]
//   - PostGIS-compatible `typmod` bit-packing helpers (`EncodeGeometryTypmod` /
//     `DecodeGeometryTypmod`) and case-insensitive subtype name parsers.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers (never includes GEOS headers).
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <string_view>
#include <utility>

namespace rocksql {

// -----------------------------------------------------------------------------
// OGC 2D Geometry Subtypes & `RSG1` Binary Envelope Constants
// -----------------------------------------------------------------------------

// Discriminator for OGC 2D Simple Features subtypes (`0 = ANY` for unconstrained
// `GEOMETRY` columns/typmods; `1..7` match standard WKB 2D type codes).
enum class GeometrySubtype : uint8_t {
  ANY = 0,
  POINT = 1,
  LINESTRING = 2,
  POLYGON = 3,
  MULTIPOINT = 4,
  MULTILINESTRING = 5,
  MULTIPOLYGON = 6,
  GEOMETRYCOLLECTION = 7,
};

// Fixed byte length of the `RSG1` envelope header preceding canonical WKB.
inline constexpr size_t kGeomHeaderBytes = 40;

// IUGG/PostGIS WGS84 mean spherical Earth radius in meters.
inline constexpr double kWgs84MeanRadiusMeters = 6371008.8;

// Maximum supported spatial reference identifier (`0` means unconstrained /
// unspecified SRID; positive values fit cleanly in 24-bit typmod SRID bits).
inline constexpr int32_t kMaxGeometrySrid = 999999;

// Bit layout inside `GeometryHeader::version_flags` (offset 0 of `RSG1`).
inline constexpr uint8_t kGeomFormatVersionMask = 0x0Fu;
inline constexpr uint8_t kGeomFormatVersion1 = 0x01u;
inline constexpr uint8_t kGeomFlagEmpty = 0x10u;    // bit 4: 1 iff EMPTY
inline constexpr uint8_t kGeomFlagHasSrid = 0x20u;  // bit 5: 1 iff srid != 0
inline constexpr uint8_t kGeomFlagHasZ = 0x40u;     // bit 6: reserved 0 in v1
inline constexpr uint8_t kGeomFlagHasM = 0x80u;     // bit 7: reserved 0 in v1

// Axis-aligned 2D bounding box (`32` bytes). For `EMPTY` geometries, `RSG1`
// stores `{+inf, +inf, -inf, -inf}` so `BBox2D` stays an identity element under
// union; callers should check `GeometryHeader::is_empty()` before reading coords.
struct BBox2D {
  double min_x = 0.0;
  double min_y = 0.0;
  double max_x = 0.0;
  double max_y = 0.0;

  constexpr bool operator==(const BBox2D&) const noexcept = default;
};

// Combines an accumulated SRID summary (`0` = none/unspecified-only, `> 0` =
// single non-zero SRID, `-1` = mixed non-zero SRIDs) with `next_srid`.
// Identical lattice across PAX ZoneMaps, `SpatialColumnStats`, `SpatialSegment`,
// and `SpatialIndex`.
[[nodiscard]] constexpr int32_t MergeUniformSrid(
    int32_t current, int32_t next_srid) noexcept {
  if (next_srid == 0) {
    return current;
  }
  if (current == 0) {
    return next_srid;
  }
  if (current == next_srid) {
    return current;
  }
  return -1;
}

// Compact 40-byte POD spatial summary for one PAX RowGroup or 4K Mini-Block.
// Tracks exact union MBR of non-empty geometries, homogeneous SRID across ALL
// non-NULL geometries (including `EMPTY` rows), and `EMPTY` row presence.
struct SpatialZoneMap {
  BBox2D bbox{};
  int32_t uniform_srid = 0;  // 0 = all 0/NULL; >0 = single non-zero SRID; -1 = mixed
  bool has_bbox = false;     // true iff >= 1 non-NULL, non-EMPTY geometry exists
  bool has_empty = false;    // true iff >= 1 non-NULL `EMPTY` geometry exists

  constexpr bool operator==(const SpatialZoneMap&) const noexcept = default;
};
static_assert(sizeof(SpatialZoneMap) == 40);

// -----------------------------------------------------------------------------
// Axis-Aligned 2D Bounding Box Primitives
// -----------------------------------------------------------------------------

// Returns true iff `a` and `b` share at least one point (inclusive of shared
// boundary edges/corners). Callers must check `is_empty()` before invoking.
[[nodiscard]] constexpr bool BBoxOverlaps(const BBox2D& a,
                                          const BBox2D& b) noexcept {
  return a.min_x <= b.max_x && a.max_x >= b.min_x && a.min_y <= b.max_y &&
         a.max_y >= b.min_y;
}

// Returns true iff `outer` completely encloses `inner` (inclusive of shared
// boundaries). Callers must check `is_empty()` before invoking.
[[nodiscard]] constexpr bool BBoxContains(const BBox2D& outer,
                                          const BBox2D& inner) noexcept {
  return outer.min_x <= inner.min_x && outer.max_x >= inner.max_x &&
         outer.min_y <= inner.min_y && outer.max_y >= inner.max_y;
}

// Returns true iff `a` and `b` have identical coordinate extrema.
[[nodiscard]] constexpr bool BBoxEquals(const BBox2D& a,
                                        const BBox2D& b) noexcept {
  return a.min_x == b.min_x && a.min_y == b.min_y && a.max_x == b.max_x &&
         a.max_y == b.max_y;
}

// Computes the exact squared minimum Euclidean distance between two non-empty
// axis-aligned bounding boxes (`0.0` when overlapping).
[[nodiscard]] constexpr double BBoxMinDistSq(const BBox2D& a,
                                             const BBox2D& b) noexcept {
  double dx = 0.0;
  if (a.max_x < b.min_x) {
    dx = b.min_x - a.max_x;
  } else if (b.max_x < a.min_x) {
    dx = a.min_x - b.max_x;
  }

  double dy = 0.0;
  if (a.max_y < b.min_y) {
    dy = b.min_y - a.max_y;
  } else if (b.max_y < a.min_y) {
    dy = a.min_y - b.max_y;
  }

  return dx * dx + dy * dy;
}

// Returns the intersection of two axis-aligned bounding boxes (inclusive of
// shared boundary edges/corners), or `std::nullopt` when disjoint, inverted,
// or containing `NaN`.
[[nodiscard]] constexpr std::optional<BBox2D> BBoxIntersection(
    const BBox2D& a, const BBox2D& b) noexcept {
  if (!BBoxOverlaps(a, b)) {
    return std::nullopt;
  }

  const double min_x = a.min_x > b.min_x ? a.min_x : b.min_x;
  const double min_y = a.min_y > b.min_y ? a.min_y : b.min_y;
  const double max_x = a.max_x < b.max_x ? a.max_x : b.max_x;
  const double max_y = a.max_y < b.max_y ? a.max_y : b.max_y;
  if (!(min_x <= max_x && min_y <= max_y)) {
    return std::nullopt;
  }

  return BBox2D{min_x, min_y, max_x, max_y};
}

// Expands `b` by `radius` in every Euclidean axis direction (with a tiny
// `1e-12` relative guard when `radius > 0` so IEEE-754 rounding never falsely
// prunes exact boundary matches). Returns `std::nullopt` on invalid/inverted
// input, negative/non-finite `radius`, or floating-point overflow.
[[nodiscard]] inline std::optional<BBox2D> ExpandBBoxEuclidean(
    const BBox2D& b, double radius) noexcept {
  if (!std::isfinite(b.min_x) || !std::isfinite(b.min_y) ||
      !std::isfinite(b.max_x) || !std::isfinite(b.max_y) ||
      b.min_x > b.max_x || b.min_y > b.max_y ||
      !std::isfinite(radius) || radius < 0.0) {
    return std::nullopt;
  }
  if (radius == 0.0) {
    return b;
  }

  const double pad = radius * (1.0 + 1e-12);
  const double min_x = b.min_x - pad;
  const double min_y = b.min_y - pad;
  const double max_x = b.max_x + pad;
  const double max_y = b.max_y + pad;
  if (!std::isfinite(min_x) || !std::isfinite(min_y) ||
      !std::isfinite(max_x) || !std::isfinite(max_y)) {
    return std::nullopt;
  }

  return BBox2D{min_x, min_y, max_x, max_y};
}

// Conservative, mathematically sound spherical lower bound (in meters) between
// two non-overlapping geographic `BBox2D`s. Immune to antimeridian wrap
// (`±180°`) and polar convergence (`±90°`).
[[nodiscard]] inline double BBoxMinSphericalDistMeters(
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
  // Relative + absolute guards prevent 1-ulp FPU rounding on tiny gaps, and the
  // antipodal cap protects near-antipodal pairs from exceeding Haversine.
  constexpr double kMaxBound =
      (std::numbers::pi - 1e-6) * kWgs84MeanRadiusMeters;
  return std::clamp(min_dist * (1.0 - 1e-12) - 1e-7, 0.0, kMaxBound);
}

// Expands a geographic `BBox2D` (`lon in [-180, 180], lat in [-90, 90]`) by
// `meters` on the WGS84 mean sphere, splitting cleanly into 2 boxes when
// crossing `±180°` or returning 1 full-longitude band near the poles
// (`|lat| >= 89.9°`). Returns `0` when `meters` is non-finite/negative,
// `out_boxes` is null, or `b` is invalid/out of geographic bounds (signaling
// exact fallback).
[[nodiscard]] inline size_t ExpandBBoxSpherical(
    const BBox2D& b, double meters,
    std::array<BBox2D, 2>* out_boxes) noexcept {
  if (out_boxes == nullptr || !std::isfinite(meters) || meters < 0.0) {
    return 0;
  }
  if (!std::isfinite(b.min_x) || !std::isfinite(b.min_y) ||
      !std::isfinite(b.max_x) || !std::isfinite(b.max_y) ||
      b.min_x > b.max_x || b.min_y > b.max_y ||
      b.min_x < -180.0 || b.max_x > 180.0 ||
      b.min_y < -90.0 || b.max_y > 90.0) {
    return 0;
  }

  constexpr double kRadToDeg = 180.0 / std::numbers::pi;
  constexpr double kDegToRad = std::numbers::pi / 180.0;
  // Angular guard guarantees tiny radii (including 0 m) still split across
  // +/-180 deg so both date-line longitude representations stay mutually
  // reachable despite float64 ULP spacing at 180.0.
  constexpr double kAngularGuard =
      8.0 * std::numeric_limits<double>::epsilon() * 360.0;
  const double delta_lat =
      (meters / kWgs84MeanRadiusMeters) * kRadToDeg * (1.0 + 1e-6) +
      kAngularGuard;
  const double lat_min = std::max(-90.0, b.min_y - delta_lat);
  const double lat_max = std::min(90.0, b.max_y + delta_lat);
  if (lat_min <= -89.9 || lat_max >= 89.9) {
    (*out_boxes)[0] = BBox2D{-180.0, lat_min, 180.0, lat_max};
    return 1;
  }

  const double max_abs_lat = std::max(std::abs(lat_min), std::abs(lat_max));
  const double delta_lon = delta_lat / std::cos(max_abs_lat * kDegToRad);
  if (delta_lon >= 180.0 || (b.max_x - b.min_x) + 2.0 * delta_lon >= 360.0) {
    (*out_boxes)[0] = BBox2D{-180.0, lat_min, 180.0, lat_max};
    return 1;
  }

  if (b.min_x - delta_lon < -180.0) {
    (*out_boxes)[0] = BBox2D{
        -180.0, lat_min, std::min(180.0, b.max_x + delta_lon), lat_max};
    (*out_boxes)[1] =
        BBox2D{b.min_x - delta_lon + 360.0, lat_min, 180.0, lat_max};
    return 2;
  }

  if (b.max_x + delta_lon > 180.0) {
    (*out_boxes)[0] = BBox2D{
        std::max(-180.0, b.min_x - delta_lon), lat_min, 180.0, lat_max};
    (*out_boxes)[1] =
        BBox2D{-180.0, lat_min, b.max_x + delta_lon - 360.0, lat_max};
    return 2;
  }

  (*out_boxes)[0] =
      BBox2D{b.min_x - delta_lon, lat_min, b.max_x + delta_lon, lat_max};
  return 1;
}

// Unpacked representation of the 40-byte `RSG1` envelope header.
struct GeometryHeader {
  uint8_t version_flags = kGeomFormatVersion1;
  GeometrySubtype subtype = GeometrySubtype::ANY;
  int32_t srid = 0;
  BBox2D bbox{};

  [[nodiscard]] constexpr bool is_empty() const noexcept {
    return (version_flags & kGeomFlagEmpty) != 0;
  }

  [[nodiscard]] constexpr bool has_srid() const noexcept {
    return (version_flags & kGeomFlagHasSrid) != 0;
  }
};

// -----------------------------------------------------------------------------
// SRID Validation & PostgreSQL/PostGIS `typmod` Packing
// -----------------------------------------------------------------------------

// Returns true iff `srid` is within `[0, kMaxGeometrySrid]`.
[[nodiscard]] constexpr bool IsValidGeometrySrid(int32_t srid) noexcept {
  return srid >= 0 && srid <= kMaxGeometrySrid;
}

// Returns true iff `raw` corresponds to a valid `GeometrySubtype` enumerator.
[[nodiscard]] constexpr bool IsValidGeometrySubtypeValue(uint8_t raw) noexcept {
  return raw <= static_cast<uint8_t>(GeometrySubtype::GEOMETRYCOLLECTION);
}

// Packs `(subtype, srid)` into a PostgreSQL `atttypmod` integer:
//   - Returns `-1` when unconstrained (`subtype == ANY && srid == 0`) or when
//     inputs are out of range.
//   - Otherwise returns `(srid << 8) | (subtype << 2)` (always non-negative for
//     `0 <= srid <= kMaxGeometrySrid`).
[[nodiscard]] inline int32_t EncodeGeometryTypmod(GeometrySubtype subtype,
                                                  int32_t srid) noexcept {
  const uint8_t sub_raw = static_cast<uint8_t>(subtype);
  if (!IsValidGeometrySubtypeValue(sub_raw) || !IsValidGeometrySrid(srid)) {
    return -1;
  }
  if (subtype == GeometrySubtype::ANY && srid == 0) {
    return -1;
  }

  const uint32_t packed = (static_cast<uint32_t>(srid) << 8u) |
                          (static_cast<uint32_t>(sub_raw) << 2u);
  return static_cast<int32_t>(packed);
}

// Unpacks a PostgreSQL `atttypmod` back into `(GeometrySubtype, srid)`,
// normalizing negative or out-of-range typmods to `(GeometrySubtype::ANY, 0)`.
[[nodiscard]] inline std::pair<GeometrySubtype, int32_t> DecodeGeometryTypmod(
    int32_t typmod) noexcept {
  if (typmod < 0) {
    return {GeometrySubtype::ANY, 0};
  }

  const uint32_t raw = static_cast<uint32_t>(typmod);
  const uint8_t sub_raw = static_cast<uint8_t>((raw >> 2u) & 0x3Fu);
  const int32_t srid = static_cast<int32_t>(raw >> 8u);
  if (!IsValidGeometrySubtypeValue(sub_raw) || !IsValidGeometrySrid(srid)) {
    return {GeometrySubtype::ANY, 0};
  }

  return {static_cast<GeometrySubtype>(sub_raw), srid};
}

// -----------------------------------------------------------------------------
// Subtype Name Parsing & Formatting
// -----------------------------------------------------------------------------

namespace detail {

[[nodiscard]] constexpr char ToLowerAsciiGeom(char ch) noexcept {
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

[[nodiscard]] constexpr bool AsciiIEqualsGeom(std::string_view a,
                                              std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (ToLowerAsciiGeom(a[i]) != ToLowerAsciiGeom(b[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace detail

// Parses a case-insensitive SQL `GEOMETRY(...)` subtype name (`"geometry"` ->
// `ANY`, `"point"`, `"linestring"`, `"polygon"`, `"multipoint"`,
// `"multilinestring"`, `"multipolygon"`, `"geometrycollection"`).
[[nodiscard]] inline std::optional<GeometrySubtype> ParseGeometrySubtypeName(
    std::string_view name) noexcept {
  if (detail::AsciiIEqualsGeom(name, "geometry")) {
    return GeometrySubtype::ANY;
  }
  if (detail::AsciiIEqualsGeom(name, "point")) {
    return GeometrySubtype::POINT;
  }
  if (detail::AsciiIEqualsGeom(name, "linestring")) {
    return GeometrySubtype::LINESTRING;
  }
  if (detail::AsciiIEqualsGeom(name, "polygon")) {
    return GeometrySubtype::POLYGON;
  }
  if (detail::AsciiIEqualsGeom(name, "multipoint")) {
    return GeometrySubtype::MULTIPOINT;
  }
  if (detail::AsciiIEqualsGeom(name, "multilinestring")) {
    return GeometrySubtype::MULTILINESTRING;
  }
  if (detail::AsciiIEqualsGeom(name, "multipolygon")) {
    return GeometrySubtype::MULTIPOLYGON;
  }
  if (detail::AsciiIEqualsGeom(name, "geometrycollection")) {
    return GeometrySubtype::GEOMETRYCOLLECTION;
  }
  return std::nullopt;
}

// Returns the canonical PascalCase PostGIS subtype display name (`"Geometry"`,
// `"Point"`, `"LineString"`, ..., `"GeometryCollection"`).
[[nodiscard]] constexpr std::string_view GeometrySubtypeName(
    GeometrySubtype subtype) noexcept {
  switch (subtype) {
    case GeometrySubtype::ANY:
      return "Geometry";
    case GeometrySubtype::POINT:
      return "Point";
    case GeometrySubtype::LINESTRING:
      return "LineString";
    case GeometrySubtype::POLYGON:
      return "Polygon";
    case GeometrySubtype::MULTIPOINT:
      return "MultiPoint";
    case GeometrySubtype::MULTILINESTRING:
      return "MultiLineString";
    case GeometrySubtype::MULTIPOLYGON:
      return "MultiPolygon";
    case GeometrySubtype::GEOMETRYCOLLECTION:
      return "GeometryCollection";
  }
  return "Geometry";
}

// Returns the PostGIS `ST_GeometryType` name (`"ST_Point"`, `"ST_LineString"`,
// etc.).
[[nodiscard]] constexpr std::string_view GeometrySubtypeStName(
    GeometrySubtype subtype) noexcept {
  switch (subtype) {
    case GeometrySubtype::ANY:
      return "ST_Geometry";
    case GeometrySubtype::POINT:
      return "ST_Point";
    case GeometrySubtype::LINESTRING:
      return "ST_LineString";
    case GeometrySubtype::POLYGON:
      return "ST_Polygon";
    case GeometrySubtype::MULTIPOINT:
      return "ST_MultiPoint";
    case GeometrySubtype::MULTILINESTRING:
      return "ST_MultiLineString";
    case GeometrySubtype::MULTIPOLYGON:
      return "ST_MultiPolygon";
    case GeometrySubtype::GEOMETRYCOLLECTION:
      return "ST_GeometryCollection";
  }
  return "ST_Geometry";
}

}  // namespace rocksql
