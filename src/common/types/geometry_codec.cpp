// =============================================================================
// common/types/geometry_codec.cpp — `RSG1` Envelope & WKT/WKB/GeoJSON Codec
// =============================================================================
//
// Implements pure C++20 WKB/EWKB canonicalization, `RSG1` header packing,
// O(1) envelope/SRID transformations, EWKB-hex/EWKT/WKT text dispatching, and
// RFC 7946 GeoJSON parsing/formatting backed by `jsonb_utils.hpp`.
// =============================================================================

#include "common/types/geometry_codec.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/jsonb_utils.hpp"

namespace rocksql::geometry_codec {
namespace {

// -----------------------------------------------------------------------------
// Binary Primitives & Coordinate Normalization Helpers
// -----------------------------------------------------------------------------

constexpr uint32_t kWkbFlagZ = 0x80000000u;
constexpr uint32_t kWkbFlagM = 0x40000000u;
constexpr uint32_t kWkbFlagSrid = 0x20000000u;
constexpr uint32_t kWkbTypeMask = 0x1FFFFFFFu;
constexpr int kMaxGeometryNestingDepth = 64;

[[nodiscard]] constexpr double NormalizeZero(double v) noexcept {
  return (v == 0.0) ? 0.0 : v;
}

void AppendDoubleLe(std::string* out, double v) {
  const uint64_t bits = std::bit_cast<uint64_t>(v);
  binary_codec::AppendU64Le(out, bits);
}

[[nodiscard]] double DecodeDoubleLe(const char* p) noexcept {
  const uint64_t bits = binary_codec::DecodeU64Le(p);
  return std::bit_cast<double>(bits);
}

[[nodiscard]] bool ReadU32Order(std::string_view buf, size_t* pos, bool is_le,
                                uint32_t* out) noexcept {
  return is_le ? binary_codec::ReadU32Le(buf, pos, out)
               : binary_codec::ReadU32Be(buf, pos, out);
}

[[nodiscard]] bool ReadDoubleOrder(std::string_view buf, size_t* pos,
                                   bool is_le, double* out) noexcept {
  uint64_t bits = 0;
  const bool ok = is_le ? binary_codec::ReadU64Le(buf, pos, &bits)
                        : binary_codec::ReadU64Be(buf, pos, &bits);
  if (!ok) {
    return false;
  }
  *out = std::bit_cast<double>(bits);
  return true;
}

[[nodiscard]] BBox2D EmptyBBox() noexcept {
  const double inf = std::numeric_limits<double>::infinity();
  return BBox2D{inf, inf, -inf, -inf};
}

void ExpandBBox(BBox2D* bbox, double x, double y) noexcept {
  if (x < bbox->min_x) {
    bbox->min_x = x;
  }
  if (y < bbox->min_y) {
    bbox->min_y = y;
  }
  if (x > bbox->max_x) {
    bbox->max_x = x;
  }
  if (y > bbox->max_y) {
    bbox->max_y = y;
  }
}

void AppendRsg1Header(GeometrySubtype subtype, int32_t srid, bool is_empty,
                      const BBox2D& bbox, std::string* out) {
  uint8_t flags = kGeomFormatVersion1;
  if (is_empty) {
    flags |= kGeomFlagEmpty;
  }
  if (srid != 0) {
    flags |= kGeomFlagHasSrid;
  }

  out->push_back(static_cast<char>(flags));
  out->push_back(static_cast<char>(subtype));
  binary_codec::AppendU16Le(out, 0u);
  binary_codec::AppendU32Le(out, static_cast<uint32_t>(srid));

  const BBox2D effective_bbox = is_empty ? EmptyBBox() : bbox;
  AppendDoubleLe(out, effective_bbox.min_x);
  AppendDoubleLe(out, effective_bbox.min_y);
  AppendDoubleLe(out, effective_bbox.max_x);
  AppendDoubleLe(out, effective_bbox.max_y);
}

[[nodiscard]] std::string AssembleRsg1(GeometrySubtype subtype, int32_t srid,
                                       bool is_empty, const BBox2D& bbox,
                                       std::string_view canonical_wkb) {
  std::string out;
  out.reserve(kGeomHeaderBytes + canonical_wkb.size());
  AppendRsg1Header(subtype, srid, is_empty, bbox, &out);
  out.append(canonical_wkb);
  return out;
}

// -----------------------------------------------------------------------------
// Recursive WKB / EWKB Parser & Canonicalizer
// -----------------------------------------------------------------------------

[[nodiscard]] Status ParseWkbPointSeq(std::string_view buf, size_t* pos,
                                      bool is_le, uint32_t npts, BBox2D* bbox,
                                      bool* has_coords, std::string* out_wkb) {
  if (static_cast<uint64_t>(npts) * 16ull > buf.size() - *pos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB coordinate sequence");
  }

  for (uint32_t i = 0; i < npts; ++i) {
    double x = 0.0;
    double y = 0.0;
    if (!ReadDoubleOrder(buf, pos, is_le, &x) ||
        !ReadDoubleOrder(buf, pos, is_le, &y)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "truncated WKB coordinate");
    }
    if (!std::isfinite(x) || !std::isfinite(y)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "non-finite coordinate is not allowed in geometry");
    }

    x = NormalizeZero(x);
    y = NormalizeZero(y);
    ExpandBBox(bbox, x, y);
    *has_coords = true;
    AppendDoubleLe(out_wkb, x);
    AppendDoubleLe(out_wkb, y);
  }
  return Status::Ok();
}

[[nodiscard]] Status ParseWkbGeometryRec(std::string_view buf, size_t* pos,
                                         int depth, bool is_top_level,
                                         GeometrySubtype* out_subtype,
                                         int32_t* out_embedded_srid,
                                         BBox2D* bbox, bool* has_coords,
                                         std::string* out_wkb) {
  if (depth > kMaxGeometryNestingDepth) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "geometry nesting depth exceeded");
  }
  if (*pos >= buf.size()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB geometry");
  }

  const uint8_t byte_order = static_cast<uint8_t>(buf[*pos]);
  ++(*pos);
  if (byte_order != 0x00u && byte_order != 0x01u) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid WKB byte order tag: {}", byte_order);
  }
  const bool is_le = (byte_order == 0x01u);

  uint32_t type_word = 0;
  if (!ReadU32Order(buf, pos, is_le, &type_word)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB geometry type");
  }

  if ((type_word & (kWkbFlagZ | kWkbFlagM)) != 0u) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "3D (Z) and measured (M) WKB geometries are not supported");
  }

  if ((type_word & kWkbFlagSrid) != 0u) {
    uint32_t raw_srid = 0;
    if (!ReadU32Order(buf, pos, is_le, &raw_srid)) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "truncated EWKB SRID");
    }
    const int32_t srid = static_cast<int32_t>(raw_srid);
    if (!IsValidGeometrySrid(srid)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "geometry SRID {} out of range [0, {}]", srid,
                            kMaxGeometrySrid);
    }
    if (is_top_level) {
      *out_embedded_srid = srid;
    } else if (srid != 0 && srid != *out_embedded_srid) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "nested EWKB geometry SRID mismatch");
    }
  }

  const uint32_t raw_type = type_word & kWkbTypeMask;
  if (raw_type >= 1000u && raw_type <= 3999u) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "3D (Z) and measured (M) ISO WKB geometries are not supported");
  }
  if (raw_type < 1u || raw_type > 7u) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unsupported or invalid WKB geometry type: {}",
                          raw_type);
  }

  const GeometrySubtype subtype = static_cast<GeometrySubtype>(raw_type);
  *out_subtype = subtype;

  // Canonical output uses little-endian (NDR) ISO 2D WKB without SRID flag.
  out_wkb->push_back(0x01);
  binary_codec::AppendU32Le(out_wkb, raw_type);

  switch (subtype) {
    case GeometrySubtype::POINT: {
      double x = 0.0;
      double y = 0.0;
      if (!ReadDoubleOrder(buf, pos, is_le, &x) ||
          !ReadDoubleOrder(buf, pos, is_le, &y)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB Point");
      }
      if (std::isnan(x) && std::isnan(y)) {
        // ISO/OGC WKB represents `POINT EMPTY` with `(NaN, NaN)`.
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        AppendDoubleLe(out_wkb, qnan);
        AppendDoubleLe(out_wkb, qnan);
        return Status::Ok();
      }
      if (!std::isfinite(x) || !std::isfinite(y)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "non-finite coordinate is not allowed in geometry");
      }

      x = NormalizeZero(x);
      y = NormalizeZero(y);
      ExpandBBox(bbox, x, y);
      *has_coords = true;
      AppendDoubleLe(out_wkb, x);
      AppendDoubleLe(out_wkb, y);
      return Status::Ok();
    }

    case GeometrySubtype::LINESTRING: {
      uint32_t npts = 0;
      if (!ReadU32Order(buf, pos, is_le, &npts)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB LineString point count");
      }
      binary_codec::AppendU32Le(out_wkb, npts);
      return ParseWkbPointSeq(buf, pos, is_le, npts, bbox, has_coords, out_wkb);
    }

    case GeometrySubtype::POLYGON: {
      uint32_t nrings = 0;
      if (!ReadU32Order(buf, pos, is_le, &nrings)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB Polygon ring count");
      }
      if (static_cast<uint64_t>(nrings) * 4ull > buf.size() - *pos) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB Polygon rings");
      }
      binary_codec::AppendU32Le(out_wkb, nrings);
      for (uint32_t r = 0; r < nrings; ++r) {
        uint32_t npts = 0;
        if (!ReadU32Order(buf, pos, is_le, &npts)) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "truncated WKB Polygon ring point count");
        }
        binary_codec::AppendU32Le(out_wkb, npts);
        if (Status st = ParseWkbPointSeq(buf, pos, is_le, npts, bbox, has_coords,
                                         out_wkb);
            !st.ok()) {
          return st;
        }
      }
      return Status::Ok();
    }

    case GeometrySubtype::MULTIPOINT:
    case GeometrySubtype::MULTILINESTRING:
    case GeometrySubtype::MULTIPOLYGON:
    case GeometrySubtype::GEOMETRYCOLLECTION: {
      uint32_t ngeoms = 0;
      if (!ReadU32Order(buf, pos, is_le, &ngeoms)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB collection count");
      }
      if (static_cast<uint64_t>(ngeoms) * 5ull > buf.size() - *pos) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB collection elements");
      }
      binary_codec::AppendU32Le(out_wkb, ngeoms);

      for (uint32_t i = 0; i < ngeoms; ++i) {
        GeometrySubtype child_sub = GeometrySubtype::ANY;
        if (Status st = ParseWkbGeometryRec(buf, pos, depth + 1,
                                            /*is_top_level=*/false, &child_sub,
                                            out_embedded_srid, bbox, has_coords,
                                            out_wkb);
            !st.ok()) {
          return st;
        }

        const bool valid_child =
            (subtype == GeometrySubtype::GEOMETRYCOLLECTION) ||
            (subtype == GeometrySubtype::MULTIPOINT &&
             child_sub == GeometrySubtype::POINT) ||
            (subtype == GeometrySubtype::MULTILINESTRING &&
             child_sub == GeometrySubtype::LINESTRING) ||
            (subtype == GeometrySubtype::MULTIPOLYGON &&
             child_sub == GeometrySubtype::POLYGON);
        if (!valid_child) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "incompatible member type in WKB collection");
        }
      }
      return Status::Ok();
    }

    case GeometrySubtype::ANY:
      break;
  }

  return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                       "invalid WKB geometry subtype");
}

// -----------------------------------------------------------------------------
// Text Parsing Helpers (Whitespace, Hex, EWKT SRID Prefix)
// -----------------------------------------------------------------------------

[[nodiscard]] constexpr bool IsAsciiSpace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' ||
         ch == '\f';
}

[[nodiscard]] std::string_view TrimAsciiSpace(std::string_view sv) noexcept {
  while (!sv.empty() && IsAsciiSpace(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && IsAsciiSpace(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

[[nodiscard]] int HexDigitValue(char ch) noexcept {
  if (ch >= '0' && ch <= '9') {
    return ch - '0';
  }
  if (ch >= 'a' && ch <= 'f') {
    return 10 + (ch - 'a');
  }
  if (ch >= 'A' && ch <= 'F') {
    return 10 + (ch - 'A');
  }
  return -1;
}

[[nodiscard]] bool StartsWithAsciiIEquals(std::string_view sv,
                                          std::string_view prefix) noexcept {
  if (sv.size() < prefix.size()) {
    return false;
  }
  return rocksql::detail::AsciiIEqualsGeom(sv.substr(0, prefix.size()), prefix);
}

[[nodiscard]] Result<int32_t> ParseStrictSridDigits(std::string_view s) {
  s = TrimAsciiSpace(s);
  if (s.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "empty SRID in EWKT");
  }
  int64_t val = 0;
  for (char ch : s) {
    if (ch < '0' || ch > '9') {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "invalid SRID \"{}\" in EWKT", s);
    }
    val = val * 10 + (ch - '0');
    if (val > kMaxGeometrySrid) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "SRID \"{}\" out of range [0, {}]", s,
                            kMaxGeometrySrid);
    }
  }
  return static_cast<int32_t>(val);
}

// -----------------------------------------------------------------------------
// GeoJSON <-> Canonical WKB Helpers (Backed by `jsonb::JsonbNode`)
// -----------------------------------------------------------------------------

[[nodiscard]] const jsonb::JsonbNode* FindObjectMember(
    const jsonb::JsonbNode& obj, std::string_view key) noexcept {
  for (const auto& [k, v] : obj.object_entries) {
    if (k == key) {
      return &v;
    }
  }
  return nullptr;
}

[[nodiscard]] Result<double> ParseJsonNumberToDouble(
    const jsonb::JsonbNode& node) {
  if (node.kind != jsonb::JsonbKind::NUMBER) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON coordinate element must be a number");
  }

  const std::string& raw = node.num_val.raw;
  char* end_ptr = nullptr;
  const double d = std::strtod(raw.c_str(), &end_ptr);
  // `std::strtod` returns `±HUGE_VAL` on float64 overflow, so `!std::isfinite`
  // rejects overflow without rejecting valid IEEE-754 subnormals (`1e-310`).
  if (end_ptr != raw.c_str() + raw.size() || !std::isfinite(d)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "GeoJSON coordinate \"{}\" is out of float64 range",
                          raw);
  }
  return NormalizeZero(d);
}

[[nodiscard]] Status ParseGeoJsonPosition(const jsonb::JsonbNode& node,
                                          double* out_x, double* out_y) {
  if (node.kind != jsonb::JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON position must be an array");
  }
  const auto& elems = node.array_elems;
  if (elems.size() < 2u) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON position must contain at least 2 numbers");
  }
  if (elems.size() > 2u) {
    // Distinguish 3D/4D positions (0A000) from malformed non-numeric arrays.
    for (const auto& elem : elems) {
      if (elem.kind != jsonb::JsonbKind::NUMBER) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "GeoJSON coordinate element must be a number");
      }
    }
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "GeoJSON coordinates with >2 dimensions are not supported");
  }

  auto x_res = ParseJsonNumberToDouble(elems[0]);
  if (!x_res.ok()) {
    return x_res.status();
  }
  auto y_res = ParseJsonNumberToDouble(elems[1]);
  if (!y_res.ok()) {
    return y_res.status();
  }

  *out_x = x_res.value();
  *out_y = y_res.value();
  return Status::Ok();
}

[[nodiscard]] Status AppendGeoJsonPointCoords(const jsonb::JsonbNode& arr_node,
                                              BBox2D* bbox, bool* has_coords,
                                              std::string* out_wkb) {
  if (arr_node.kind != jsonb::JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON coordinates must be an array");
  }
  if (arr_node.array_elems.empty()) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    AppendDoubleLe(out_wkb, qnan);
    AppendDoubleLe(out_wkb, qnan);
    return Status::Ok();
  }

  double x = 0.0;
  double y = 0.0;
  if (Status st = ParseGeoJsonPosition(arr_node, &x, &y); !st.ok()) {
    return st;
  }
  ExpandBBox(bbox, x, y);
  *has_coords = true;
  AppendDoubleLe(out_wkb, x);
  AppendDoubleLe(out_wkb, y);
  return Status::Ok();
}

[[nodiscard]] Status AppendGeoJsonLineCoords(const jsonb::JsonbNode& arr_node,
                                             BBox2D* bbox, bool* has_coords,
                                             std::string* out_wkb) {
  if (arr_node.kind != jsonb::JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON LineString coordinates must be an array");
  }
  const auto& pts = arr_node.array_elems;
  if (pts.size() == 1u) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "GeoJSON LineString must have 0 or at least 2 positions");
  }
  binary_codec::AppendU32Le(out_wkb, static_cast<uint32_t>(pts.size()));
  for (const auto& pt_node : pts) {
    double x = 0.0;
    double y = 0.0;
    if (Status st = ParseGeoJsonPosition(pt_node, &x, &y); !st.ok()) {
      return st;
    }
    ExpandBBox(bbox, x, y);
    *has_coords = true;
    AppendDoubleLe(out_wkb, x);
    AppendDoubleLe(out_wkb, y);
  }
  return Status::Ok();
}

[[nodiscard]] Status AppendGeoJsonPolygonCoords(
    const jsonb::JsonbNode& arr_node, BBox2D* bbox, bool* has_coords,
    std::string* out_wkb) {
  if (arr_node.kind != jsonb::JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON Polygon coordinates must be an array");
  }
  const auto& rings = arr_node.array_elems;
  binary_codec::AppendU32Le(out_wkb, static_cast<uint32_t>(rings.size()));
  for (const auto& ring_node : rings) {
    if (ring_node.kind != jsonb::JsonbKind::ARRAY) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "GeoJSON Polygon ring must be an array");
    }
    const auto& pts = ring_node.array_elems;
    if (pts.size() < 4u) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "GeoJSON Polygon ring must have at least 4 positions");
    }

    double first_x = 0.0;
    double first_y = 0.0;
    double last_x = 0.0;
    double last_y = 0.0;
    binary_codec::AppendU32Le(out_wkb, static_cast<uint32_t>(pts.size()));
    for (size_t i = 0; i < pts.size(); ++i) {
      double x = 0.0;
      double y = 0.0;
      if (Status st = ParseGeoJsonPosition(pts[i], &x, &y); !st.ok()) {
        return st;
      }
      if (i == 0) {
        first_x = x;
        first_y = y;
      }
      if (i + 1 == pts.size()) {
        last_x = x;
        last_y = y;
      }
      ExpandBBox(bbox, x, y);
      *has_coords = true;
      AppendDoubleLe(out_wkb, x);
      AppendDoubleLe(out_wkb, y);
    }
    if (first_x != last_x || first_y != last_y) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "GeoJSON Polygon ring must be closed");
    }
  }
  return Status::Ok();
}

[[nodiscard]] Status EncodeGeoJsonNodeRec(const jsonb::JsonbNode& node,
                                          int depth,
                                          GeometrySubtype* out_subtype,
                                          BBox2D* bbox, bool* has_coords,
                                          std::string* out_wkb) {
  if (depth > kMaxGeometryNestingDepth) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON nesting depth exceeded");
  }
  if (node.kind != jsonb::JsonbKind::OBJECT) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON geometry must be a JSON object");
  }

  const jsonb::JsonbNode* type_node = FindObjectMember(node, "type");
  if (type_node == nullptr || type_node->kind != jsonb::JsonbKind::STRING) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON object missing string \"type\" member");
  }
  const std::string& type_name = type_node->str_val;

  if (type_name == "GeometryCollection") {
    const jsonb::JsonbNode* geoms_node = FindObjectMember(node, "geometries");
    if (geoms_node == nullptr || geoms_node->kind != jsonb::JsonbKind::ARRAY) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "GeoJSON GeometryCollection missing array \"geometries\" member");
    }
    *out_subtype = GeometrySubtype::GEOMETRYCOLLECTION;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(
        out_wkb, static_cast<uint32_t>(GeometrySubtype::GEOMETRYCOLLECTION));
    binary_codec::AppendU32Le(
        out_wkb, static_cast<uint32_t>(geoms_node->array_elems.size()));
    for (const auto& child : geoms_node->array_elems) {
      GeometrySubtype unused_sub = GeometrySubtype::ANY;
      if (Status st = EncodeGeoJsonNodeRec(child, depth + 1, &unused_sub, bbox,
                                           has_coords, out_wkb);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  const jsonb::JsonbNode* coords_node = FindObjectMember(node, "coordinates");
  if (coords_node == nullptr || coords_node->kind != jsonb::JsonbKind::ARRAY) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GeoJSON geometry missing array \"coordinates\" member");
  }

  if (type_name == "Point") {
    *out_subtype = GeometrySubtype::POINT;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(out_wkb,
                              static_cast<uint32_t>(GeometrySubtype::POINT));
    return AppendGeoJsonPointCoords(*coords_node, bbox, has_coords, out_wkb);
  }

  if (type_name == "LineString") {
    *out_subtype = GeometrySubtype::LINESTRING;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(
        out_wkb, static_cast<uint32_t>(GeometrySubtype::LINESTRING));
    return AppendGeoJsonLineCoords(*coords_node, bbox, has_coords, out_wkb);
  }

  if (type_name == "Polygon") {
    *out_subtype = GeometrySubtype::POLYGON;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(out_wkb,
                              static_cast<uint32_t>(GeometrySubtype::POLYGON));
    return AppendGeoJsonPolygonCoords(*coords_node, bbox, has_coords, out_wkb);
  }

  if (type_name == "MultiPoint") {
    *out_subtype = GeometrySubtype::MULTIPOINT;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(
        out_wkb, static_cast<uint32_t>(GeometrySubtype::MULTIPOINT));
    const auto& pts = coords_node->array_elems;
    binary_codec::AppendU32Le(out_wkb, static_cast<uint32_t>(pts.size()));
    for (const auto& pt_node : pts) {
      out_wkb->push_back(0x01);
      binary_codec::AppendU32Le(out_wkb,
                                static_cast<uint32_t>(GeometrySubtype::POINT));
      if (Status st = AppendGeoJsonPointCoords(pt_node, bbox, has_coords, out_wkb);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  if (type_name == "MultiLineString") {
    *out_subtype = GeometrySubtype::MULTILINESTRING;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(
        out_wkb, static_cast<uint32_t>(GeometrySubtype::MULTILINESTRING));
    const auto& lines = coords_node->array_elems;
    binary_codec::AppendU32Le(out_wkb, static_cast<uint32_t>(lines.size()));
    for (const auto& line_node : lines) {
      out_wkb->push_back(0x01);
      binary_codec::AppendU32Le(
          out_wkb, static_cast<uint32_t>(GeometrySubtype::LINESTRING));
      if (Status st =
              AppendGeoJsonLineCoords(line_node, bbox, has_coords, out_wkb);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  if (type_name == "MultiPolygon") {
    *out_subtype = GeometrySubtype::MULTIPOLYGON;
    out_wkb->push_back(0x01);
    binary_codec::AppendU32Le(
        out_wkb, static_cast<uint32_t>(GeometrySubtype::MULTIPOLYGON));
    const auto& polys = coords_node->array_elems;
    binary_codec::AppendU32Le(out_wkb, static_cast<uint32_t>(polys.size()));
    for (const auto& poly_node : polys) {
      out_wkb->push_back(0x01);
      binary_codec::AppendU32Le(
          out_wkb, static_cast<uint32_t>(GeometrySubtype::POLYGON));
      if (Status st =
              AppendGeoJsonPolygonCoords(poly_node, bbox, has_coords, out_wkb);
          !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "unsupported GeoJSON geometry type \"{}\"", type_name);
}

[[nodiscard]] Result<jsonb::JsonbNode> DoubleToJsonbNode(double v) {
  v = NormalizeZero(v);
  char buf[64];
  auto [ptr, ec] =
      std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general);
  if (ec != std::errc{}) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "failed to format GeoJSON float64 coordinate");
  }
  auto num_res =
      jsonb::ParseJsonbNumber(std::string_view(buf, static_cast<size_t>(ptr - buf)));
  if (!num_res.ok()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         num_res.status().message());
  }
  return jsonb::JsonbNode::MakeNumber(std::move(num_res).value());
}

[[nodiscard]] Result<jsonb::JsonbNode> DecodeWkbPointPosToNode(
    std::string_view wkb, size_t* pos, bool* out_was_empty = nullptr) {
  double x = 0.0;
  double y = 0.0;
  if (!ReadDoubleOrder(wkb, pos, /*is_le=*/true, &x) ||
      !ReadDoubleOrder(wkb, pos, /*is_le=*/true, &y)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB coordinate");
  }
  if (std::isnan(x) && std::isnan(y)) {
    if (out_was_empty != nullptr) {
      *out_was_empty = true;
    }
    return jsonb::JsonbNode::MakeArray({});
  }
  if (out_was_empty != nullptr) {
    *out_was_empty = false;
  }
  auto xn = DoubleToJsonbNode(x);
  if (!xn.ok()) {
    return xn.status();
  }
  auto yn = DoubleToJsonbNode(y);
  if (!yn.ok()) {
    return yn.status();
  }
  std::vector<jsonb::JsonbNode> coords;
  coords.reserve(2);
  coords.push_back(std::move(xn).value());
  coords.push_back(std::move(yn).value());
  return jsonb::JsonbNode::MakeArray(std::move(coords));
}

[[nodiscard]] Result<jsonb::JsonbNode> DecodeWkbLineCoordsToNode(
    std::string_view wkb, size_t* pos) {
  uint32_t npts = 0;
  if (!binary_codec::ReadU32Le(wkb, pos, &npts)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB point count");
  }
  if (static_cast<uint64_t>(npts) * 16ull > wkb.size() - *pos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB point array");
  }
  std::vector<jsonb::JsonbNode> elems;
  elems.reserve(npts);
  for (uint32_t i = 0; i < npts; ++i) {
    auto pt = DecodeWkbPointPosToNode(wkb, pos);
    if (!pt.ok()) {
      return pt.status();
    }
    elems.push_back(std::move(pt).value());
  }
  return jsonb::JsonbNode::MakeArray(std::move(elems));
}

[[nodiscard]] Result<jsonb::JsonbNode> DecodeWkbPolygonCoordsToNode(
    std::string_view wkb, size_t* pos) {
  uint32_t nrings = 0;
  if (!binary_codec::ReadU32Le(wkb, pos, &nrings)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB ring count");
  }
  if (static_cast<uint64_t>(nrings) * 4ull > wkb.size() - *pos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB rings");
  }
  std::vector<jsonb::JsonbNode> rings;
  rings.reserve(nrings);
  for (uint32_t r = 0; r < nrings; ++r) {
    auto ring = DecodeWkbLineCoordsToNode(wkb, pos);
    if (!ring.ok()) {
      return ring.status();
    }
    rings.push_back(std::move(ring).value());
  }
  return jsonb::JsonbNode::MakeArray(std::move(rings));
}

[[nodiscard]] Status DecodeWkbHeaderSub(std::string_view wkb, size_t* pos,
                                        GeometrySubtype* out_sub) {
  if (*pos >= wkb.size() || static_cast<uint8_t>(wkb[*pos]) != 0x01u) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "expected canonical LE WKB byte order");
  }
  ++(*pos);
  uint32_t raw_type = 0;
  if (!binary_codec::ReadU32Le(wkb, pos, &raw_type) || raw_type < 1u ||
      raw_type > 7u) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid canonical WKB type");
  }
  *out_sub = static_cast<GeometrySubtype>(raw_type);
  return Status::Ok();
}

[[nodiscard]] Result<jsonb::JsonbNode> DecodeWkbToGeoJsonNodeRec(
    std::string_view wkb, size_t* pos, int depth) {
  if (depth > kMaxGeometryNestingDepth) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "geometry nesting depth exceeded");
  }

  GeometrySubtype sub = GeometrySubtype::ANY;
  if (Status st = DecodeWkbHeaderSub(wkb, pos, &sub); !st.ok()) {
    return st;
  }

  switch (sub) {
    case GeometrySubtype::POINT: {
      auto coords = DecodeWkbPointPosToNode(wkb, pos);
      if (!coords.ok()) {
        return coords.status();
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("Point")},
          {"coordinates", std::move(coords).value()},
      });
    }

    case GeometrySubtype::LINESTRING: {
      auto coords = DecodeWkbLineCoordsToNode(wkb, pos);
      if (!coords.ok()) {
        return coords.status();
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("LineString")},
          {"coordinates", std::move(coords).value()},
      });
    }

    case GeometrySubtype::POLYGON: {
      auto coords = DecodeWkbPolygonCoordsToNode(wkb, pos);
      if (!coords.ok()) {
        return coords.status();
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("Polygon")},
          {"coordinates", std::move(coords).value()},
      });
    }

    case GeometrySubtype::MULTIPOINT: {
      uint32_t n = 0;
      if (!binary_codec::ReadU32Le(wkb, pos, &n)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB MultiPoint count");
      }
      if (static_cast<uint64_t>(n) * 5ull > wkb.size() - *pos) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB MultiPoint elements");
      }
      std::vector<jsonb::JsonbNode> pts;
      pts.reserve(n);
      for (uint32_t i = 0; i < n; ++i) {
        GeometrySubtype child_sub = GeometrySubtype::ANY;
        if (Status st = DecodeWkbHeaderSub(wkb, pos, &child_sub); !st.ok()) {
          return st;
        }
        if (child_sub != GeometrySubtype::POINT) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "expected Point inside MultiPoint");
        }
        auto pt = DecodeWkbPointPosToNode(wkb, pos);
        if (!pt.ok()) {
          return pt.status();
        }
        pts.push_back(std::move(pt).value());
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("MultiPoint")},
          {"coordinates", jsonb::JsonbNode::MakeArray(std::move(pts))},
      });
    }

    case GeometrySubtype::MULTILINESTRING: {
      uint32_t n = 0;
      if (!binary_codec::ReadU32Le(wkb, pos, &n)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB MultiLineString count");
      }
      if (static_cast<uint64_t>(n) * 5ull > wkb.size() - *pos) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB MultiLineString elements");
      }
      std::vector<jsonb::JsonbNode> lines;
      lines.reserve(n);
      for (uint32_t i = 0; i < n; ++i) {
        GeometrySubtype child_sub = GeometrySubtype::ANY;
        if (Status st = DecodeWkbHeaderSub(wkb, pos, &child_sub); !st.ok()) {
          return st;
        }
        if (child_sub != GeometrySubtype::LINESTRING) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "expected LineString inside MultiLineString");
        }
        auto line = DecodeWkbLineCoordsToNode(wkb, pos);
        if (!line.ok()) {
          return line.status();
        }
        lines.push_back(std::move(line).value());
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("MultiLineString")},
          {"coordinates", jsonb::JsonbNode::MakeArray(std::move(lines))},
      });
    }

    case GeometrySubtype::MULTIPOLYGON: {
      uint32_t n = 0;
      if (!binary_codec::ReadU32Le(wkb, pos, &n)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB MultiPolygon count");
      }
      if (static_cast<uint64_t>(n) * 5ull > wkb.size() - *pos) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB MultiPolygon elements");
      }
      std::vector<jsonb::JsonbNode> polys;
      polys.reserve(n);
      for (uint32_t i = 0; i < n; ++i) {
        GeometrySubtype child_sub = GeometrySubtype::ANY;
        if (Status st = DecodeWkbHeaderSub(wkb, pos, &child_sub); !st.ok()) {
          return st;
        }
        if (child_sub != GeometrySubtype::POLYGON) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               "expected Polygon inside MultiPolygon");
        }
        auto poly = DecodeWkbPolygonCoordsToNode(wkb, pos);
        if (!poly.ok()) {
          return poly.status();
        }
        polys.push_back(std::move(poly).value());
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("MultiPolygon")},
          {"coordinates", jsonb::JsonbNode::MakeArray(std::move(polys))},
      });
    }

    case GeometrySubtype::GEOMETRYCOLLECTION: {
      uint32_t n = 0;
      if (!binary_codec::ReadU32Le(wkb, pos, &n)) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB GeometryCollection count");
      }
      if (static_cast<uint64_t>(n) * 5ull > wkb.size() - *pos) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "truncated WKB GeometryCollection elements");
      }
      std::vector<jsonb::JsonbNode> geoms;
      geoms.reserve(n);
      for (uint32_t i = 0; i < n; ++i) {
        auto child = DecodeWkbToGeoJsonNodeRec(wkb, pos, depth + 1);
        if (!child.ok()) {
          return child.status();
        }
        geoms.push_back(std::move(child).value());
      }
      return jsonb::JsonbNode::MakeObject({
          {"type", jsonb::JsonbNode::MakeString("GeometryCollection")},
          {"geometries", jsonb::JsonbNode::MakeArray(std::move(geoms))},
      });
    }

    case GeometrySubtype::ANY:
      break;
  }

  return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                       "invalid canonical WKB subtype");
}

}  // namespace

// -----------------------------------------------------------------------------
// Zero-Allocation `RSG1` Header Inspection & Canonical Ordering
// -----------------------------------------------------------------------------

Result<GeometryHeader> ReadHeader(std::string_view rsg1) {
  if (rsg1.size() <= kGeomHeaderBytes) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid RSG1 geometry buffer: truncated payload");
  }

  const uint8_t version_flags = static_cast<uint8_t>(rsg1[0]);
  if ((version_flags & kGeomFormatVersionMask) != kGeomFormatVersion1) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unsupported RSG1 geometry format version: {}",
                          version_flags & kGeomFormatVersionMask);
  }
  if ((version_flags & (kGeomFlagHasZ | kGeomFlagHasM)) != 0u) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "3D (Z) and measured (M) geometries are not supported");
  }

  const uint8_t sub_raw = static_cast<uint8_t>(rsg1[1]);
  if (sub_raw < 1u || sub_raw > 7u) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid RSG1 geometry subtype: {}", sub_raw);
  }

  const int32_t srid =
      static_cast<int32_t>(binary_codec::DecodeU32Le(rsg1.data() + 4));
  if (!IsValidGeometrySrid(srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid RSG1 geometry SRID: {}", srid);
  }

  GeometryHeader hdr;
  hdr.version_flags = version_flags;
  hdr.subtype = static_cast<GeometrySubtype>(sub_raw);
  hdr.srid = srid;
  hdr.bbox.min_x = DecodeDoubleLe(rsg1.data() + 8);
  hdr.bbox.min_y = DecodeDoubleLe(rsg1.data() + 16);
  hdr.bbox.max_x = DecodeDoubleLe(rsg1.data() + 24);
  hdr.bbox.max_y = DecodeDoubleLe(rsg1.data() + 32);

  if (!hdr.is_empty()) {
    if (!std::isfinite(hdr.bbox.min_x) || !std::isfinite(hdr.bbox.min_y) ||
        !std::isfinite(hdr.bbox.max_x) || !std::isfinite(hdr.bbox.max_y) ||
        hdr.bbox.min_x > hdr.bbox.max_x || hdr.bbox.min_y > hdr.bbox.max_y) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "invalid RSG1 bounding box");
    }
  }

  return hdr;
}

std::string_view WkbSlice(std::string_view rsg1) noexcept {
  return (rsg1.size() > kGeomHeaderBytes) ? rsg1.substr(kGeomHeaderBytes)
                                          : std::string_view{};
}

int CompareGeometryBytes(std::string_view a, std::string_view b) noexcept {
  if (a.size() < kGeomHeaderBytes || b.size() < kGeomHeaderBytes) {
    const int cmp = a.compare(b);
    return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
  }

  const int32_t srid_a =
      static_cast<int32_t>(binary_codec::DecodeU32Le(a.data() + 4));
  const int32_t srid_b =
      static_cast<int32_t>(binary_codec::DecodeU32Le(b.data() + 4));
  if (srid_a != srid_b) {
    return (srid_a < srid_b) ? -1 : 1;
  }

  const std::string_view wkb_a = WkbSlice(a);
  const std::string_view wkb_b = WkbSlice(b);
  const int cmp = wkb_a.compare(wkb_b);
  return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
}

// -----------------------------------------------------------------------------
// Direct Binary & Text Ingestion -> Canonical `RSG1`
// -----------------------------------------------------------------------------

Result<std::string> EncodeFromWkb(std::string_view wkb_or_ewkb,
                                  int32_t override_srid) {
  if (override_srid > kMaxGeometrySrid) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]",
                          override_srid, kMaxGeometrySrid);
  }
  if (wkb_or_ewkb.size() < 5u) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB geometry");
  }

  size_t pos = 0;
  GeometrySubtype subtype = GeometrySubtype::ANY;
  int32_t embedded_srid = 0;
  BBox2D bbox = EmptyBBox();
  bool has_coords = false;
  std::string canonical_wkb;
  canonical_wkb.reserve(wkb_or_ewkb.size());

  if (Status st = ParseWkbGeometryRec(wkb_or_ewkb, &pos, /*depth=*/0,
                                      /*is_top_level=*/true, &subtype,
                                      &embedded_srid, &bbox, &has_coords,
                                      &canonical_wkb);
      !st.ok()) {
    return st;
  }
  if (pos != wkb_or_ewkb.size()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "trailing bytes in WKB geometry");
  }

  const int32_t final_srid =
      (override_srid >= 0) ? override_srid : embedded_srid;
  if (!IsValidGeometrySrid(final_srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]", final_srid,
                          kMaxGeometrySrid);
  }

  return AssembleRsg1(subtype, final_srid, /*is_empty=*/!has_coords, bbox,
                      canonical_wkb);
}

Result<std::string> EncodePoint(double x, double y, int32_t srid) {
  if (!IsValidGeometrySrid(srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]", srid,
                          kMaxGeometrySrid);
  }
  if (!std::isfinite(x) || !std::isfinite(y)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "non-finite coordinate is not allowed in geometry");
  }

  x = NormalizeZero(x);
  y = NormalizeZero(y);

  std::string out;
  out.reserve(kGeomHeaderBytes + 21u);
  AppendRsg1Header(GeometrySubtype::POINT, srid, /*is_empty=*/false,
                   BBox2D{x, y, x, y}, &out);
  out.push_back(0x01);
  binary_codec::AppendU32Le(&out,
                            static_cast<uint32_t>(GeometrySubtype::POINT));
  AppendDoubleLe(&out, x);
  AppendDoubleLe(&out, y);
  return out;
}

Result<std::string> EncodeEnvelope(double xmin, double ymin, double xmax,
                                   double ymax, int32_t srid) {
  if (!IsValidGeometrySrid(srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]", srid,
                          kMaxGeometrySrid);
  }
  if (!std::isfinite(xmin) || !std::isfinite(ymin) || !std::isfinite(xmax) ||
      !std::isfinite(ymax)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "non-finite bound is not allowed in envelope");
  }
  if (xmin > xmax || ymin > ymax) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid envelope bounds: xmin > xmax or ymin > ymax");
  }

  xmin = NormalizeZero(xmin);
  ymin = NormalizeZero(ymin);
  xmax = NormalizeZero(xmax);
  ymax = NormalizeZero(ymax);

  if (xmin == xmax && ymin == ymax) {
    return EncodePoint(xmin, ymin, srid);
  }

  const BBox2D bbox{xmin, ymin, xmax, ymax};
  if (xmin == xmax || ymin == ymax) {
    std::string out;
    out.reserve(kGeomHeaderBytes + 41u);
    AppendRsg1Header(GeometrySubtype::LINESTRING, srid, /*is_empty=*/false, bbox,
                     &out);
    out.push_back(0x01);
    binary_codec::AppendU32Le(
        &out, static_cast<uint32_t>(GeometrySubtype::LINESTRING));
    binary_codec::AppendU32Le(&out, 2u);
    AppendDoubleLe(&out, xmin);
    AppendDoubleLe(&out, ymin);
    AppendDoubleLe(&out, xmax);
    AppendDoubleLe(&out, ymax);
    return out;
  }

  // Non-degenerate 2D envelope: 1 exterior CCW ring with 5 closed vertices.
  std::string out;
  out.reserve(kGeomHeaderBytes + 93u);
  AppendRsg1Header(GeometrySubtype::POLYGON, srid, /*is_empty=*/false, bbox,
                   &out);
  out.push_back(0x01);
  binary_codec::AppendU32Le(&out,
                            static_cast<uint32_t>(GeometrySubtype::POLYGON));
  binary_codec::AppendU32Le(&out, 1u);
  binary_codec::AppendU32Le(&out, 5u);
  AppendDoubleLe(&out, xmin);
  AppendDoubleLe(&out, ymin);
  AppendDoubleLe(&out, xmax);
  AppendDoubleLe(&out, ymin);
  AppendDoubleLe(&out, xmax);
  AppendDoubleLe(&out, ymax);
  AppendDoubleLe(&out, xmin);
  AppendDoubleLe(&out, ymax);
  AppendDoubleLe(&out, xmin);
  AppendDoubleLe(&out, ymin);
  return out;
}

Result<std::string> ParseText(std::string_view text, int32_t override_srid) {
  if (override_srid > kMaxGeometrySrid) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]",
                          override_srid, kMaxGeometrySrid);
  }

  const std::string_view trimmed = TrimAsciiSpace(text);
  if (trimmed.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "empty geometry text");
  }

  // Auto-detect EWKB hex: valid WKT/EWKT always starts with an ASCII letter
  // (`POINT`, `SRID=...`, etc.), whereas EWKB hex starts with endian byte `00`
  // or `01` (or any leading digit on malformed hex).
  if (std::isdigit(static_cast<unsigned char>(trimmed.front())) != 0) {
    if ((trimmed.size() % 2u) != 0 || trimmed.size() < 10u) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "invalid EWKB hex length");
    }
    std::string raw_wkb;
    raw_wkb.reserve(trimmed.size() / 2u);
    for (size_t i = 0; i < trimmed.size(); i += 2u) {
      const int hi = HexDigitValue(trimmed[i]);
      const int lo = HexDigitValue(trimmed[i + 1u]);
      if (hi < 0 || lo < 0) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "invalid hex character in EWKB");
      }
      raw_wkb.push_back(static_cast<char>((hi << 4) | lo));
    }
    return EncodeFromWkb(raw_wkb, override_srid);
  }

  int32_t parsed_srid = 0;
  std::string_view wkt_part = trimmed;
  if (StartsWithAsciiIEquals(trimmed, "SRID=")) {
    const size_t semi = trimmed.find(';');
    if (semi == std::string_view::npos) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "invalid EWKT: missing ';' after SRID");
    }
    auto srid_res = ParseStrictSridDigits(trimmed.substr(5, semi - 5));
    if (!srid_res.ok()) {
      return srid_res.status();
    }
    parsed_srid = srid_res.value();
    wkt_part = TrimAsciiSpace(trimmed.substr(semi + 1));
    if (wkt_part.empty() || StartsWithAsciiIEquals(wkt_part, "SRID=")) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "invalid EWKT geometry body");
    }
  }

  auto wkb_res = geometry_geos::ParseWktToCanonicalWkb(wkt_part);
  if (!wkb_res.ok()) {
    return wkb_res.status();
  }

  const int32_t final_srid =
      (override_srid >= 0) ? override_srid : parsed_srid;
  return EncodeFromWkb(wkb_res.value(), final_srid);
}

Result<std::string> ParseGeoJsonText(std::string_view json_text) {
  auto bin_res = jsonb::ParseTextToBinary(json_text);
  if (!bin_res.ok()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         bin_res.status().message());
  }
  return ParseGeoJsonBinary(bin_res.value());
}

Result<std::string> ParseGeoJsonBinary(std::string_view jsonb_bytes) {
  auto node_res = jsonb::DecodeBinaryToNode(jsonb_bytes);
  if (!node_res.ok()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         node_res.status().message());
  }

  GeometrySubtype subtype = GeometrySubtype::ANY;
  BBox2D bbox = EmptyBBox();
  bool has_coords = false;
  std::string canonical_wkb;
  if (Status st = EncodeGeoJsonNodeRec(node_res.value(), /*depth=*/0, &subtype,
                                       &bbox, &has_coords, &canonical_wkb);
      !st.ok()) {
    return st;
  }

  return AssembleRsg1(subtype, /*srid=*/0, /*is_empty=*/!has_coords, bbox,
                      canonical_wkb);
}

// -----------------------------------------------------------------------------
// Formatting, SRID Transform, Envelope Derivation & Typmod Enforcement
// -----------------------------------------------------------------------------

Result<std::string> FormatEwkbHex(std::string_view rsg1) {
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();
  const std::string_view wkb = WkbSlice(rsg1);
  if (wkb.size() < 5u) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "truncated WKB payload in RSG1");
  }

  std::string ewkb;
  if (hdr.srid != 0) {
    ewkb.reserve(wkb.size() + 4u);
    ewkb.push_back(wkb[0]);
    const uint32_t base_type = binary_codec::DecodeU32Le(wkb.data() + 1);
    binary_codec::AppendU32Le(&ewkb, base_type | kWkbFlagSrid);
    binary_codec::AppendU32Le(&ewkb, static_cast<uint32_t>(hdr.srid));
    ewkb.append(wkb.substr(5));
  } else {
    ewkb.assign(wkb);
  }

  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string hex;
  hex.reserve(ewkb.size() * 2u);
  for (unsigned char b : ewkb) {
    hex.push_back(kHex[(b >> 4u) & 0x0Fu]);
    hex.push_back(kHex[b & 0x0Fu]);
  }
  return hex;
}

Result<std::string> FormatWkt(std::string_view rsg1) {
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  return geometry_geos::FormatWkbToWkt(WkbSlice(rsg1));
}

Result<std::string> FormatEwkt(std::string_view rsg1) {
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  auto wkt_res = geometry_geos::FormatWkbToWkt(WkbSlice(rsg1));
  if (!wkt_res.ok()) {
    return wkt_res.status();
  }
  if (hdr_res.value().srid == 0) {
    return wkt_res;
  }
  return fmt::format("SRID={};{}", hdr_res.value().srid, wkt_res.value());
}

Result<std::string> FormatWkb(std::string_view rsg1) {
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  return std::string(WkbSlice(rsg1));
}

Result<std::string> FormatGeoJson(std::string_view rsg1) {
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }

  const std::string_view wkb = WkbSlice(rsg1);
  size_t pos = 0;
  auto node_res = DecodeWkbToGeoJsonNodeRec(wkb, &pos, /*depth=*/0);
  if (!node_res.ok()) {
    return node_res.status();
  }
  if (pos != wkb.size()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "trailing bytes in canonical WKB");
  }

  return jsonb::FormatBinaryToText(
      jsonb::EncodeNodeToBinary(node_res.value()));
}

Result<std::string> WithSrid(std::string_view rsg1, int32_t new_srid) {
  if (!IsValidGeometrySrid(new_srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry SRID {} out of range [0, {}]", new_srid,
                          kMaxGeometrySrid);
  }
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }

  std::string out(rsg1);
  uint8_t flags = static_cast<uint8_t>(out[0]);
  if (new_srid != 0) {
    flags |= kGeomFlagHasSrid;
  } else {
    flags &= static_cast<uint8_t>(~kGeomFlagHasSrid);
  }
  out[0] = static_cast<char>(flags);
  binary_codec::EncodeU32Le(static_cast<uint32_t>(new_srid), out.data() + 4);
  return out;
}

Result<std::string> ComputeEnvelopeGeometry(std::string_view rsg1) {
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();
  if (hdr.is_empty()) {
    return std::string(rsg1);
  }
  return EncodeEnvelope(hdr.bbox.min_x, hdr.bbox.min_y, hdr.bbox.max_x,
                        hdr.bbox.max_y, hdr.srid);
}

Status ValidateTypmod(std::string_view rsg1, GeometrySubtype expected_subtype,
                      int32_t expected_srid) {
  if (!IsValidGeometrySrid(expected_srid)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "geometry typmod SRID {} out of range [0, {}]",
                          expected_srid, kMaxGeometrySrid);
  }
  auto hdr_res = ReadHeader(rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  const GeometryHeader& hdr = hdr_res.value();

  if (expected_subtype != GeometrySubtype::ANY &&
      hdr.subtype != expected_subtype) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "Geometry type ({}) does not match column type ({})",
        GeometrySubtypeName(hdr.subtype),
        GeometrySubtypeName(expected_subtype));
  }

  if (expected_srid != 0 && hdr.srid != expected_srid) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "Geometry SRID ({}) does not match column SRID ({})", hdr.srid,
        expected_srid);
  }

  return Status::Ok();
}

}  // namespace rocksql::geometry_codec
