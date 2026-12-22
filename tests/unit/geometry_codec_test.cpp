// =============================================================================
// tests/unit/geometry_codec_test.cpp — RSG1 Envelope & Spatial Codec Unit Tests
// =============================================================================
//
// Exercises `src/common/types/geometry_types.hpp`, `geometry_geos.{hpp,cpp}`,
// and `geometry_codec.{hpp,cpp}`:
//   - Typmod packing/unpacking (`EncodeGeometryTypmod` / `DecodeGeometryTypmod`),
//     subtype name parsing/formatting, and SRID bounds validation.
//   - 40-byte `RSG1` header layout, O(1) BBox extraction, and `WithSrid`.
//   - Round-trips for all 7 OGC 2D subtypes across WKT, EWKT, WKB (LE/BE + EWKB
//     `0x20000000` SRID), EWKB hex, and GeoJSON (text + binary JSONB).
//   - Review Focus #1: `NaN`/`Inf`/truncated WKB -> `22023`; Z/M/3D WKT/WKB/
//     GeoJSON -> `0A000`; XDR BE EWKB -> canonical 2D LE ISO WKB normalization.
//   - Review Focus #2: `EMPTY` geometries across all formats, `is_empty()`,
//     `ValidateTypmod`, and `CountWkbPoints`.
//   - Deterministic `CompareGeometryBytes` total ordering.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/jsonb_utils.hpp"

namespace rocksql {
namespace {

std::string MustParseText(std::string_view text, int32_t override_srid = -1) {
  auto res = geometry_codec::ParseText(text, override_srid);
  EXPECT_TRUE(res.ok()) << "Failed ParseText(\"" << text
                        << "\"): " << res.status().message();
  return res.ok() ? std::move(res).value() : std::string{};
}

// Builds a big-endian (XDR) 2D EWKB Point with optional SRID flag (`0x20000000`).
std::string MakeXdrPointEwkb(double x, double y, int32_t srid,
                             bool include_srid) {
  std::string out;
  out.push_back(0x00);  // XDR big-endian
  uint32_t type_word = 1u;
  if (include_srid) {
    type_word |= 0x20000000u;
  }
  binary_codec::AppendU32Be(&out, type_word);
  if (include_srid) {
    binary_codec::AppendU32Be(&out, static_cast<uint32_t>(srid));
  }
  uint64_t x_bits = 0;
  uint64_t y_bits = 0;
  std::memcpy(&x_bits, &x, sizeof(x_bits));
  std::memcpy(&y_bits, &y, sizeof(y_bits));
  binary_codec::AppendU64Be(&out, x_bits);
  binary_codec::AppendU64Be(&out, y_bits);
  return out;
}

TEST(GeometryCodecTest, TypmodRoundTripAndSubtypeNames) {
  EXPECT_EQ(EncodeGeometryTypmod(GeometrySubtype::ANY, 0), -1);
  auto [any_sub, any_srid] = DecodeGeometryTypmod(-1);
  EXPECT_EQ(any_sub, GeometrySubtype::ANY);
  EXPECT_EQ(any_srid, 0);

  const int32_t pt_4326 = EncodeGeometryTypmod(GeometrySubtype::POINT, 4326);
  EXPECT_EQ(pt_4326, (4326 << 8) | (1 << 2));
  auto [dec_sub, dec_srid] = DecodeGeometryTypmod(pt_4326);
  EXPECT_EQ(dec_sub, GeometrySubtype::POINT);
  EXPECT_EQ(dec_srid, 4326);

  const int32_t max_mod = EncodeGeometryTypmod(
      GeometrySubtype::GEOMETRYCOLLECTION, kMaxGeometrySrid);
  EXPECT_GE(max_mod, 0);
  auto [max_sub, max_srid] = DecodeGeometryTypmod(max_mod);
  EXPECT_EQ(max_sub, GeometrySubtype::GEOMETRYCOLLECTION);
  EXPECT_EQ(max_srid, kMaxGeometrySrid);

  // Negative or out-of-range SRIDs must never produce constrained typmods and
  // must be rejected cleanly by geometry constructors/parsers with SQLSTATE 22023.
  EXPECT_EQ(EncodeGeometryTypmod(GeometrySubtype::POINT, -1), -1);
  EXPECT_EQ(EncodeGeometryTypmod(GeometrySubtype::POINT, kMaxGeometrySrid + 1),
            -1);

  auto bad_pt_neg = geometry_codec::EncodePoint(1.0, 2.0, -1);
  ASSERT_FALSE(bad_pt_neg.ok());
  EXPECT_EQ(bad_pt_neg.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto bad_pt_big = geometry_codec::EncodePoint(1.0, 2.0, kMaxGeometrySrid + 1);
  ASSERT_FALSE(bad_pt_big.ok());
  EXPECT_EQ(bad_pt_big.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto bad_ewkt_neg = geometry_codec::ParseText("SRID=-1;POINT(1 2)");
  ASSERT_FALSE(bad_ewkt_neg.ok());
  EXPECT_EQ(bad_ewkt_neg.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  auto bad_ewkt_big = geometry_codec::ParseText("SRID=1000000;POINT(1 2)");
  ASSERT_FALSE(bad_ewkt_big.ok());
  EXPECT_EQ(bad_ewkt_big.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  EXPECT_EQ(ParseGeometrySubtypeName("geometry"), GeometrySubtype::ANY);
  EXPECT_EQ(ParseGeometrySubtypeName("POINT"), GeometrySubtype::POINT);
  EXPECT_EQ(ParseGeometrySubtypeName("LineString"),
            GeometrySubtype::LINESTRING);
  EXPECT_EQ(ParseGeometrySubtypeName("polygon"), GeometrySubtype::POLYGON);
  EXPECT_EQ(ParseGeometrySubtypeName("MultiPoint"),
            GeometrySubtype::MULTIPOINT);
  EXPECT_EQ(ParseGeometrySubtypeName("multilinestring"),
            GeometrySubtype::MULTILINESTRING);
  EXPECT_EQ(ParseGeometrySubtypeName("MULTIPOLYGON"),
            GeometrySubtype::MULTIPOLYGON);
  EXPECT_EQ(ParseGeometrySubtypeName("GeometryCollection"),
            GeometrySubtype::GEOMETRYCOLLECTION);
  EXPECT_FALSE(ParseGeometrySubtypeName("ST_Point").has_value());
  EXPECT_FALSE(ParseGeometrySubtypeName("bogus").has_value());

  EXPECT_EQ(GeometrySubtypeName(GeometrySubtype::ANY), "Geometry");
  EXPECT_EQ(GeometrySubtypeName(GeometrySubtype::POINT), "Point");
  EXPECT_EQ(GeometrySubtypeName(GeometrySubtype::GEOMETRYCOLLECTION),
            "GeometryCollection");
  EXPECT_EQ(GeometrySubtypeStName(GeometrySubtype::POINT), "ST_Point");
  EXPECT_EQ(GeometrySubtypeStName(GeometrySubtype::MULTIPOLYGON),
            "ST_MultiPolygon");
}

TEST(GeometryCodecTest, Rsg1HeaderLayoutAndPointEnvelope) {
  auto pt_res = geometry_codec::EncodePoint(116.4, 39.9, 4326);
  ASSERT_TRUE(pt_res.ok()) << pt_res.status().message();
  const std::string& rsg1 = pt_res.value();
  EXPECT_EQ(rsg1.size(), kGeomHeaderBytes + 21u);

  auto hdr_res = geometry_codec::ReadHeader(rsg1);
  ASSERT_TRUE(hdr_res.ok()) << hdr_res.status().message();
  const GeometryHeader& hdr = hdr_res.value();
  EXPECT_EQ(hdr.subtype, GeometrySubtype::POINT);
  EXPECT_EQ(hdr.srid, 4326);
  EXPECT_FALSE(hdr.is_empty());
  EXPECT_DOUBLE_EQ(hdr.bbox.min_x, 116.4);
  EXPECT_DOUBLE_EQ(hdr.bbox.min_y, 39.9);
  EXPECT_DOUBLE_EQ(hdr.bbox.max_x, 116.4);
  EXPECT_DOUBLE_EQ(hdr.bbox.max_y, 39.9);

  const std::string_view wkb = geometry_codec::WkbSlice(rsg1);
  EXPECT_EQ(wkb.size(), 21u);
  EXPECT_EQ(static_cast<uint8_t>(wkb[0]), 0x01u);  // Canonical LE NDR

  auto env_pt = geometry_codec::EncodeEnvelope(1.0, 2.0, 1.0, 2.0, 4326);
  ASSERT_TRUE(env_pt.ok());
  auto env_pt_hdr = geometry_codec::ReadHeader(env_pt.value());
  ASSERT_TRUE(env_pt_hdr.ok());
  EXPECT_EQ(env_pt_hdr.value().subtype, GeometrySubtype::POINT);
  EXPECT_EQ(env_pt_hdr.value().srid, 4326);

  auto env_line = geometry_codec::EncodeEnvelope(1.0, 2.0, 5.0, 2.0, 0);
  ASSERT_TRUE(env_line.ok());
  auto env_line_hdr = geometry_codec::ReadHeader(env_line.value());
  ASSERT_TRUE(env_line_hdr.ok());
  EXPECT_EQ(env_line_hdr.value().subtype, GeometrySubtype::LINESTRING);

  auto env_poly = geometry_codec::EncodeEnvelope(0.0, 0.0, 10.0, 20.0, 3857);
  ASSERT_TRUE(env_poly.ok());
  auto env_poly_hdr = geometry_codec::ReadHeader(env_poly.value());
  ASSERT_TRUE(env_poly_hdr.ok());
  EXPECT_EQ(env_poly_hdr.value().subtype, GeometrySubtype::POLYGON);
  EXPECT_EQ(env_poly_hdr.value().srid, 3857);
  auto env_pts =
      geometry_geos::CountWkbPoints(geometry_codec::WkbSlice(env_poly.value()));
  ASSERT_TRUE(env_pts.ok());
  EXPECT_EQ(env_pts.value(), 5);

  auto env_bad = geometry_codec::EncodeEnvelope(10.0, 0.0, 5.0, 5.0, 0);
  ASSERT_FALSE(env_bad.ok());
  EXPECT_EQ(env_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto with_srid = geometry_codec::WithSrid(env_poly.value(), 4326);
  ASSERT_TRUE(with_srid.ok());
  auto with_srid_hdr = geometry_codec::ReadHeader(with_srid.value());
  ASSERT_TRUE(with_srid_hdr.ok());
  EXPECT_EQ(with_srid_hdr.value().srid, 4326);
  EXPECT_EQ(geometry_codec::WkbSlice(with_srid.value()),
            geometry_codec::WkbSlice(env_poly.value()));
}

TEST(GeometryCodecTest, AllSevenSubtypesRoundTripAcrossFormats) {
  struct SubtypeCase {
    GeometrySubtype subtype;
    const char* wkt;
    int64_t expected_points;
  };

  const std::vector<SubtypeCase> cases = {
      {GeometrySubtype::POINT, "POINT(116.4 39.9)", 1},
      {GeometrySubtype::LINESTRING, "LINESTRING(0 0, 1.5 2.5, 4 0)", 3},
      {GeometrySubtype::POLYGON,
       "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 4, 4 4, 4 2, 2 2))", 10},
      {GeometrySubtype::MULTIPOINT, "MULTIPOINT((1 2), (3 4))", 2},
      {GeometrySubtype::MULTILINESTRING,
       "MULTILINESTRING((0 0, 1 1), (2 2, 3 4, 5 5))", 5},
      {GeometrySubtype::MULTIPOLYGON,
       "MULTIPOLYGON(((0 0, 2 0, 2 2, 0 2, 0 0)), "
       "((10 10, 12 10, 12 12, 10 12, 10 10)))",
       10},
      {GeometrySubtype::GEOMETRYCOLLECTION,
       "GEOMETRYCOLLECTION(POINT(1 2), LINESTRING(0 0, 3 4))", 3},
  };

  for (const SubtypeCase& c : cases) {
    // 1. WKT & EWKT round-trip.
    const std::string ewkt_in = std::string("SRID=4326;") + c.wkt;
    const std::string g_ewkt = MustParseText(ewkt_in);
    auto hdr = geometry_codec::ReadHeader(g_ewkt);
    ASSERT_TRUE(hdr.ok());
    EXPECT_EQ(hdr.value().subtype, c.subtype);
    EXPECT_EQ(hdr.value().srid, 4326);
    EXPECT_FALSE(hdr.value().is_empty());

    auto wkt_out = geometry_codec::FormatWkt(g_ewkt);
    ASSERT_TRUE(wkt_out.ok());
    const std::string g_wkt_rt = MustParseText(wkt_out.value(), 4326);
    EXPECT_EQ(g_wkt_rt, g_ewkt);

    auto ewkt_out = geometry_codec::FormatEwkt(g_ewkt);
    ASSERT_TRUE(ewkt_out.ok());
    EXPECT_EQ(ewkt_out.value().rfind("SRID=4326;", 0), 0u);
    EXPECT_EQ(MustParseText(ewkt_out.value()), g_ewkt);

    // 2. Canonical ISO WKB round-trip (SRID stripped in WKB, preserved via override).
    auto wkb_out = geometry_codec::FormatWkb(g_ewkt);
    ASSERT_TRUE(wkb_out.ok());
    auto from_wkb = geometry_codec::EncodeFromWkb(wkb_out.value(), 4326);
    ASSERT_TRUE(from_wkb.ok());
    EXPECT_EQ(from_wkb.value(), g_ewkt);

    // 3. EWKB hex round-trip (uppercase hex, embedded SRID preserved).
    auto hex_out = geometry_codec::FormatEwkbHex(g_ewkt);
    ASSERT_TRUE(hex_out.ok());
    for (char ch : hex_out.value()) {
      EXPECT_TRUE((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F'))
          << "Expected uppercase hex in " << hex_out.value();
    }
    EXPECT_EQ(MustParseText(hex_out.value()), g_ewkt);

    // 4. GeoJSON text + JSONB binary round-trip (SRID defaults to 0).
    const std::string g_srid0 = MustParseText(c.wkt);
    auto geojson = geometry_codec::FormatGeoJson(g_srid0);
    ASSERT_TRUE(geojson.ok()) << geojson.status().message();
    auto from_gj_text = geometry_codec::ParseGeoJsonText(geojson.value());
    ASSERT_TRUE(from_gj_text.ok()) << from_gj_text.status().message();
    EXPECT_EQ(from_gj_text.value(), g_srid0);

    auto jsonb_bin = jsonb::ParseTextToBinary(geojson.value());
    ASSERT_TRUE(jsonb_bin.ok());
    auto from_gj_bin = geometry_codec::ParseGeoJsonBinary(jsonb_bin.value());
    ASSERT_TRUE(from_gj_bin.ok());
    EXPECT_EQ(from_gj_bin.value(), g_srid0);

    // 5. GEOS validity and coordinate count checks.
    auto valid_res =
        geometry_geos::IsValidWkb(geometry_codec::WkbSlice(g_srid0));
    ASSERT_TRUE(valid_res.ok());
    EXPECT_TRUE(valid_res.value());

    auto npts_res =
        geometry_geos::CountWkbPoints(geometry_codec::WkbSlice(g_srid0));
    ASSERT_TRUE(npts_res.ok());
    EXPECT_EQ(npts_res.value(), c.expected_points);
  }
}

TEST(GeometryCodecTest, RejectsInvalidCoordsTruncatedWkbAndNon2dInputs) {
  // Non-finite coordinates and truncated/malformed WKB -> 22023.
  for (std::string_view bad_wkt :
       {"POINT(NaN 1)", "POINT(Inf 0)", "POINT(-Infinity 1)", "POINT(1)",
        "NOT_WKT", ""}) {
    auto res = geometry_codec::ParseText(bad_wkt);
    ASSERT_FALSE(res.ok()) << "Expected failure for " << bad_wkt;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << "Input: " << bad_wkt << " msg=" << res.status().message();
  }

  // Raw WKB with NaN/Inf coordinate -> 22023.
  {
    std::string bad_wkb;
    bad_wkb.push_back(0x01);
    binary_codec::AppendU32Le(&bad_wkb, 1u);
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double one_v = 1.0;
    uint64_t b1 = 0;
    uint64_t b2 = 0;
    std::memcpy(&b1, &nan_v, sizeof(b1));
    std::memcpy(&b2, &one_v, sizeof(b2));
    binary_codec::AppendU64Le(&bad_wkb, b1);
    binary_codec::AppendU64Le(&bad_wkb, b2);
    auto res = geometry_codec::EncodeFromWkb(bad_wkb);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // Truncated WKB -> 22023.
  auto pt = geometry_codec::EncodePoint(1.0, 2.0, 0);
  ASSERT_TRUE(pt.ok());
  const std::string_view full_wkb = geometry_codec::WkbSlice(pt.value());
  auto trunc_res =
      geometry_codec::EncodeFromWkb(full_wkb.substr(0, full_wkb.size() - 3));
  ASSERT_FALSE(trunc_res.ok());
  EXPECT_EQ(trunc_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 3D Z / M / ZM WKT -> 0A000.
  for (std::string_view zm_wkt :
       {"POINT Z (1 2 3)", "POINT M (1 2 3)", "POINT ZM (1 2 3 4)",
        "LINESTRING Z (0 0 0, 1 1 1)"}) {
    auto res = geometry_codec::ParseText(zm_wkt);
    ASSERT_FALSE(res.ok()) << "Expected failure for " << zm_wkt;
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
        << "Input: " << zm_wkt;
  }

  // 3D WKB (0x80000000) and M WKB (0x40000000) and ISO Z (1001) -> 0A000.
  for (uint32_t type_word : {0x80000001u, 0x40000001u, 1001u, 2001u, 3001u}) {
    std::string wkb_3d;
    wkb_3d.push_back(0x01);
    binary_codec::AppendU32Le(&wkb_3d, type_word);
    binary_codec::AppendU64Le(&wkb_3d, 0);
    binary_codec::AppendU64Le(&wkb_3d, 0);
    binary_codec::AppendU64Le(&wkb_3d, 0);
    auto res = geometry_codec::EncodeFromWkb(wkb_3d);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }

  // 3D GeoJSON coordinates -> 0A000; invalid GeoJSON structure -> 22023.
  auto gj_3d = geometry_codec::ParseGeoJsonText(
      R"({"type":"Point","coordinates":[1.0,2.0,3.0]})");
  ASSERT_FALSE(gj_3d.ok());
  EXPECT_EQ(gj_3d.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

  auto gj_bad = geometry_codec::ParseGeoJsonText(
      R"({"type":"UnknownType","coordinates":[1,2]})");
  ASSERT_FALSE(gj_bad.ok());
  EXPECT_EQ(gj_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Valid IEEE-754 subnormals must succeed, while float64 overflow -> 22023.
  auto gj_subnormal = geometry_codec::ParseGeoJsonText(
      R"({"type":"Point","coordinates":[1e-310,-1e-310]})");
  ASSERT_TRUE(gj_subnormal.ok()) << gj_subnormal.status().message();
  auto subnormal_hdr = geometry_codec::ReadHeader(gj_subnormal.value());
  ASSERT_TRUE(subnormal_hdr.ok());
  EXPECT_DOUBLE_EQ(subnormal_hdr.value().bbox.min_x, 1e-310);
  EXPECT_DOUBLE_EQ(subnormal_hdr.value().bbox.min_y, -1e-310);

  auto gj_overflow = geometry_codec::ParseGeoJsonText(
      R"({"type":"Point","coordinates":[1e400,0]})");
  ASSERT_FALSE(gj_overflow.ok());
  EXPECT_EQ(gj_overflow.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Big-endian XDR EWKB with SRID=4326 normalizes to canonical 2D LE ISO WKB.
  const std::string xdr_ewkb = MakeXdrPointEwkb(116.4, 39.9, 4326, true);
  auto norm_res = geometry_codec::EncodeFromWkb(xdr_ewkb);
  ASSERT_TRUE(norm_res.ok()) << norm_res.status().message();
  auto le_ref = geometry_codec::EncodePoint(116.4, 39.9, 4326);
  ASSERT_TRUE(le_ref.ok());
  EXPECT_EQ(norm_res.value(), le_ref.value());
}

TEST(GeometryCodecTest, EmptyGeometriesPreserveSubtypeSridAndRoundTrip) {
  struct EmptyCase {
    GeometrySubtype subtype;
    const char* wkt;
  };

  const std::vector<EmptyCase> cases = {
      {GeometrySubtype::POINT, "SRID=4326;POINT EMPTY"},
      {GeometrySubtype::LINESTRING, "SRID=4326;LINESTRING EMPTY"},
      {GeometrySubtype::POLYGON, "SRID=4326;POLYGON EMPTY"},
      {GeometrySubtype::MULTIPOINT, "SRID=4326;MULTIPOINT EMPTY"},
      {GeometrySubtype::MULTILINESTRING, "SRID=4326;MULTILINESTRING EMPTY"},
      {GeometrySubtype::MULTIPOLYGON, "SRID=4326;MULTIPOLYGON EMPTY"},
      {GeometrySubtype::GEOMETRYCOLLECTION,
       "SRID=4326;GEOMETRYCOLLECTION EMPTY"},
  };

  for (const EmptyCase& c : cases) {
    const std::string g = MustParseText(c.wkt);
    auto hdr = geometry_codec::ReadHeader(g);
    ASSERT_TRUE(hdr.ok());
    EXPECT_TRUE(hdr.value().is_empty()) << c.wkt;
    EXPECT_EQ(hdr.value().subtype, c.subtype) << c.wkt;
    EXPECT_EQ(hdr.value().srid, 4326) << c.wkt;

    EXPECT_TRUE(geometry_codec::ValidateTypmod(g, c.subtype, 4326).ok())
        << c.wkt;
    EXPECT_TRUE(
        geometry_codec::ValidateTypmod(g, GeometrySubtype::ANY, 0).ok());

    auto hex = geometry_codec::FormatEwkbHex(g);
    ASSERT_TRUE(hex.ok());
    const std::string g_rt = MustParseText(hex.value());
    auto hdr_rt = geometry_codec::ReadHeader(g_rt);
    ASSERT_TRUE(hdr_rt.ok());
    EXPECT_TRUE(hdr_rt.value().is_empty());
    EXPECT_EQ(hdr_rt.value().subtype, c.subtype);
    EXPECT_EQ(hdr_rt.value().srid, 4326);
    EXPECT_EQ(g_rt, g);

    auto npts = geometry_geos::CountWkbPoints(geometry_codec::WkbSlice(g));
    ASSERT_TRUE(npts.ok());
    EXPECT_EQ(npts.value(), 0);

    auto wkt_rt = geometry_codec::FormatWkt(g);
    ASSERT_TRUE(wkt_rt.ok());
    EXPECT_EQ(MustParseText(wkt_rt.value(), 4326), g);

    auto ewkt_rt = geometry_codec::FormatEwkt(g);
    ASSERT_TRUE(ewkt_rt.ok());
    EXPECT_EQ(MustParseText(ewkt_rt.value()), g);

    auto gj_rt = geometry_codec::FormatGeoJson(g);
    ASSERT_TRUE(gj_rt.ok());
    auto gj_parsed = geometry_codec::ParseGeoJsonText(gj_rt.value());
    ASSERT_TRUE(gj_parsed.ok());
    auto gj_hdr = geometry_codec::ReadHeader(gj_parsed.value());
    ASSERT_TRUE(gj_hdr.ok());
    EXPECT_TRUE(gj_hdr.value().is_empty());
    EXPECT_EQ(gj_hdr.value().subtype, c.subtype);

    auto env_empty = geometry_codec::ComputeEnvelopeGeometry(g);
    ASSERT_TRUE(env_empty.ok());
    EXPECT_EQ(env_empty.value(), g);
  }
}

TEST(GeometryCodecTest, ValidityBowtieComputeEnvelopeAndThreadSafety) {
  // Bowtie polygon is syntactically valid WKB/WKT but topologically invalid.
  const std::string bowtie =
      MustParseText("POLYGON((0 0, 2 2, 2 0, 0 2, 0 0))");
  auto valid_bowtie =
      geometry_geos::IsValidWkb(geometry_codec::WkbSlice(bowtie));
  ASSERT_TRUE(valid_bowtie.ok());
  EXPECT_FALSE(valid_bowtie.value());

  const std::string line = MustParseText("SRID=4326;LINESTRING(1 2, 5 6)");
  auto line_env = geometry_codec::ComputeEnvelopeGeometry(line);
  ASSERT_TRUE(line_env.ok());
  auto line_env_hdr = geometry_codec::ReadHeader(line_env.value());
  ASSERT_TRUE(line_env_hdr.ok());
  EXPECT_EQ(line_env_hdr.value().subtype, GeometrySubtype::POLYGON);
  EXPECT_EQ(line_env_hdr.value().srid, 4326);
  EXPECT_DOUBLE_EQ(line_env_hdr.value().bbox.min_x, 1.0);
  EXPECT_DOUBLE_EQ(line_env_hdr.value().bbox.min_y, 2.0);
  EXPECT_DOUBLE_EQ(line_env_hdr.value().bbox.max_x, 5.0);
  EXPECT_DOUBLE_EQ(line_env_hdr.value().bbox.max_y, 6.0);

  // Also reject NaN NaN in WKT (must not coerce to POINT EMPTY) and invalid
  // GeoJSON shapes (1-point LineString, unclosed Polygon ring).
  auto nan_nan = geometry_codec::ParseText("POINT(NaN NaN)");
  ASSERT_FALSE(nan_nan.ok());
  EXPECT_EQ(nan_nan.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto bad_gj_line = geometry_codec::ParseGeoJsonText(
      R"({"type":"LineString","coordinates":[[0,0]]})");
  ASSERT_FALSE(bad_gj_line.ok());
  EXPECT_EQ(bad_gj_line.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  auto bad_gj_poly = geometry_codec::ParseGeoJsonText(
      R"({"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1]]]})");
  ASSERT_FALSE(bad_gj_poly.ok());
  EXPECT_EQ(bad_gj_poly.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Multi-threaded thread-local GEOS context isolation check.
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([t]() {
      for (int i = 0; i < 20; ++i) {
        const std::string wkt = "SRID=4326;POINT(" + std::to_string(t) + " " +
                                std::to_string(i) + ")";
        auto parsed = geometry_codec::ParseText(wkt);
        ASSERT_TRUE(parsed.ok());
        auto fmt = geometry_codec::FormatWkt(parsed.value());
        ASSERT_TRUE(fmt.ok());
        auto bad = geometry_codec::ParseText("NOT VALID WKT");
        ASSERT_FALSE(bad.ok());
        EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
}

TEST(GeometryCodecTest, ValidateTypmodAndCompareOrdering) {
  const std::string pt4326 = MustParseText("SRID=4326;POINT(1 2)");
  const std::string pt0 = MustParseText("POINT(1 2)");
  const std::string pt3857 = MustParseText("SRID=3857;POINT(1 2)");
  const std::string poly4326 =
      MustParseText("SRID=4326;POLYGON((0 0, 1 0, 1 1, 0 0))");

  EXPECT_TRUE(
      geometry_codec::ValidateTypmod(pt4326, GeometrySubtype::POINT, 4326)
          .ok());
  EXPECT_TRUE(
      geometry_codec::ValidateTypmod(pt4326, GeometrySubtype::ANY, 4326).ok());
  EXPECT_TRUE(
      geometry_codec::ValidateTypmod(pt4326, GeometrySubtype::POINT, 0).ok());
  EXPECT_TRUE(
      geometry_codec::ValidateTypmod(pt4326, GeometrySubtype::ANY, 0).ok());

  auto bad_sub =
      geometry_codec::ValidateTypmod(pt4326, GeometrySubtype::POLYGON, 4326);
  EXPECT_FALSE(bad_sub.ok());
  EXPECT_EQ(bad_sub.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto bad_srid =
      geometry_codec::ValidateTypmod(pt4326, GeometrySubtype::POINT, 3857);
  EXPECT_FALSE(bad_srid.ok());
  EXPECT_EQ(bad_srid.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto missing_srid =
      geometry_codec::ValidateTypmod(pt0, GeometrySubtype::POINT, 4326);
  EXPECT_FALSE(missing_srid.ok());
  EXPECT_EQ(missing_srid.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Reflexive, antisymmetric, ordered by (srid, wkb_bytes).
  EXPECT_EQ(geometry_codec::CompareGeometryBytes(pt4326, pt4326), 0);
  EXPECT_LT(geometry_codec::CompareGeometryBytes(pt0, pt3857), 0);
  EXPECT_GT(geometry_codec::CompareGeometryBytes(pt3857, pt0), 0);
  EXPECT_LT(geometry_codec::CompareGeometryBytes(pt3857, pt4326), 0);
  EXPECT_GT(geometry_codec::CompareGeometryBytes(pt4326, pt3857), 0);

  const int cmp_diff_sub =
      geometry_codec::CompareGeometryBytes(pt4326, poly4326);
  EXPECT_NE(cmp_diff_sub, 0);
  EXPECT_EQ(geometry_codec::CompareGeometryBytes(poly4326, pt4326),
            -cmp_diff_sub);
}

}  // namespace
}  // namespace rocksql
