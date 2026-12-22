// =============================================================================
// tests/unit/geometry_type_test.cpp — `TypeId::GEOMETRY` Type & Storage Tests
// =============================================================================
//
// Verifies Task 2 contracts for `TypeId::GEOMETRY`:
//   1. `LogicalType` size (`24B`), `GeometryTypeInfo` typmod equality, PG OIDs
//      (`6010` / `6011`), `IsVarLenBytes`/`IsHashable`/`IsOrderable`,
//      `CommonSuperType`, and `IsAssignmentCoercible`.
//   2. `Value::ParseFromText` / `ToPgText` EWKB-hex round-trips and checked
//      `CastTo` (`GEOMETRY <-> GEOMETRY` typmod check, `TEXT <-> GEOMETRY`,
//      `BYTEA <-> GEOMETRY`).
//   3. `Vector` (`SetGeometryBytes`/`GetGeometryBytes` across `FLAT`/`CONSTANT`/
//      `DICTIONARY`) and `RowLayout` / `TupleDataCollection` compare, canonical
//      `(srid, wkb)` hash equivalence, and spill round-trips.
//   4. `CompositeCodec` and `RowCodec` round-trips for `ARRAY<GEOMETRY>` and
//      `STRUCT<id INT, loc GEOMETRY(Point, 4326)>`.
//   5. `KeyCodec::EncodeValueAsc` / `DecodeValueAsc` / `DecodeValueDesc` order
//      preservation matching `geometry_codec::CompareGeometryBytes`.
//   6. `ToastCodec` compression and `cf_blob` externalization of a >16 KB
//      1,100-vertex polygon via `ExternalToastPointer` + bit-identical resolve.
//   7. `Catalog` Protobuf (`SerializeTableProto` / `DeserializeTableProto`) and
//      `pg_catalog` (`FormatPgTypeName`, `LookupPgTypeOidByName`, `pg_type`).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/binary_codec.hpp"
#include "common/base/status.hpp"
#include "common/types/composite_codec.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/tuple_utils.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/tuple_data_collection.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "storage/toast_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

class ScopedTestDir {
 public:
  explicit ScopedTestDir(std::string_view prefix) {
    static std::atomic<uint64_t> seq{0};
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" +
             std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + "_" +
             std::to_string(std::random_device{}()));
    std::filesystem::create_directories(path_);
  }

  ~ScopedTestDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::string str() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

// Builds a valid closed polygon (>16 KB canonical `RSG1` at 1,100 vertices)
// with an irregular radius so it exceeds `ToastStorageOptions::toast_threshold`.
std::string MakeLargePolygonWkt(size_t num_vertices) {
  std::string wkt = "POLYGON((";
  constexpr double kTwoPi = 6.28318530717958647692;
  double first_x = 0.0;
  double first_y = 0.0;
  for (size_t i = 0; i < num_vertices; ++i) {
    const double angle =
        (kTwoPi * static_cast<double>(i)) / static_cast<double>(num_vertices);
    const double radius = 10.0 + 0.5 * std::sin(7.0 * angle) +
                          0.001 * static_cast<double>(i % 13);
    const double x = radius * std::cos(angle);
    const double y = radius * std::sin(angle);
    if (i == 0) {
      first_x = x;
      first_y = y;
    } else {
      wkt += ", ";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9f %.9f", x, y);
    wkt += buf;
  }
  char close_buf[64];
  std::snprintf(close_buf, sizeof(close_buf), ", %.9f %.9f))", first_x,
                first_y);
  wkt += close_buf;
  return wkt;
}

TEST(GeometryTypeTest, LogicalTypeSizeTypmodOidsAndCoercion) {
  static_assert(sizeof(LogicalType) == 24,
                "LogicalType must remain 24 bytes with GeometryTypeInfo");

  const LogicalType bare = LogicalType::Geometry();
  const LogicalType bare_agg{TypeId::GEOMETRY};
  const LogicalType pt_4326 =
      LogicalType::Geometry(GeometrySubtype::POINT, 4326);
  const LogicalType poly_4326 =
      LogicalType::Geometry(GeometrySubtype::POLYGON, 4326);
  const LogicalType pt_3857 =
      LogicalType::Geometry(GeometrySubtype::POINT, 3857);
  const LogicalType pt_0 = LogicalType::Geometry(GeometrySubtype::POINT, 0);
  const LogicalType any_4326 =
      LogicalType::Geometry(GeometrySubtype::ANY, 4326);

  EXPECT_EQ(bare.id, TypeId::GEOMETRY);
  EXPECT_EQ(bare.extra_info, nullptr);
  EXPECT_EQ(bare, bare_agg);
  EXPECT_EQ(bare.GeomSubtype(), GeometrySubtype::ANY);
  EXPECT_EQ(bare.GeomSrid(), 0);

  EXPECT_NE(pt_4326.extra_info, nullptr);
  EXPECT_EQ(pt_4326.GeomSubtype(), GeometrySubtype::POINT);
  EXPECT_EQ(pt_4326.GeomSrid(), 4326);

  // `operator==` must distinguish typmod constraints.
  EXPECT_NE(bare, pt_4326);
  EXPECT_NE(pt_4326, poly_4326);
  EXPECT_NE(pt_4326, pt_3857);
  EXPECT_NE(pt_4326, pt_0);
  EXPECT_EQ(pt_4326, LogicalType::Geometry(GeometrySubtype::POINT, 4326));

  // Storage & operator-class properties.
  EXPECT_TRUE(bare.IsVarLenBytes());
  EXPECT_TRUE(bare.UsesCompactSlot());
  EXPECT_FALSE(bare.IsComposite());
  EXPECT_TRUE(bare.IsOrderable());
  EXPECT_TRUE(bare.IsHashable());
  EXPECT_EQ(bare.NestingDepth(), 0u);
  EXPECT_TRUE(pt_4326.TypeContains(TypeId::GEOMETRY));
  EXPECT_TRUE(LogicalType::Array(pt_4326).TypeContains(TypeId::GEOMETRY));
  EXPECT_GT(DefaultTypeWidthBytes(bare), 0);

  // PG OIDs.
  EXPECT_EQ(LogicalType::kGeometryPgOid, 6010u);
  EXPECT_EQ(LogicalType::kGeometryArrayPgOid, 6011u);
  EXPECT_EQ(bare.PgOid(), 6010u);
  EXPECT_EQ(pt_4326.PgOid(), 6010u);
  EXPECT_EQ(LogicalType::Array(bare).PgOid(), 6011u);
  EXPECT_EQ(LogicalType::Array(pt_4326).PgOid(), 6011u);
  EXPECT_EQ(LogicalType::FromPgOid(6010u), bare);
  EXPECT_EQ(LogicalType::FromPgOid(6011u), LogicalType::Array(bare));

  // `CommonSuperType` and `IsAssignmentCoercible`.
  EXPECT_EQ(CommonSuperType(pt_4326, poly_4326), any_4326);
  EXPECT_EQ(CommonSuperType(poly_4326, pt_4326), any_4326);
  EXPECT_EQ(CommonSuperType(pt_4326, pt_3857), pt_0);
  EXPECT_EQ(CommonSuperType(pt_4326, pt_4326), pt_4326);
  EXPECT_EQ(CommonSuperType(pt_4326, bare), bare);
  EXPECT_EQ(CommonSuperType(pt_4326, LogicalType{TypeId::SQL_NULL}), pt_4326);
  EXPECT_EQ(CommonSuperType(LogicalType{TypeId::SQL_NULL}, pt_4326), pt_4326);
  EXPECT_EQ(CommonSuperType(pt_4326, LogicalType{TypeId::TEXT}).id,
            TypeId::INVALID);

  EXPECT_TRUE(IsAssignmentCoercible(bare, pt_4326));
  EXPECT_TRUE(IsAssignmentCoercible(pt_4326, bare));
  EXPECT_TRUE(IsAssignmentCoercible(pt_4326, poly_4326));
}

TEST(GeometryTypeTest, ValueParseFormatAndCheckedCasts) {
  const LogicalType pt_4326 =
      LogicalType::Geometry(GeometrySubtype::POINT, 4326);
  const LogicalType poly_4326 =
      LogicalType::Geometry(GeometrySubtype::POLYGON, 4326);
  const LogicalType bare = LogicalType::Geometry();

  auto parsed = Value::ParseFromText(pt_4326, "SRID=4326;POINT(1 2)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const Value val = parsed.value();
  EXPECT_EQ(val.Type(), pt_4326);

  // `ToPgText()` emits canonical uppercase EWKB hex and round-trips cleanly.
  const std::string ewkb_hex = val.ToPgText();
  EXPECT_FALSE(ewkb_hex.empty());
  auto reparsed = Value::ParseFromText(pt_4326, ewkb_hex);
  ASSERT_TRUE(reparsed.ok()) << reparsed.status().message();
  EXPECT_EQ(reparsed.value(), val);
  EXPECT_EQ(CompareNonNullPgValues(reparsed.value(), val), 0);

  // Mismatched SRID or subtype must fail with SQLSTATE 22023.
  auto missing_srid = Value::ParseFromText(pt_4326, "POINT(1 2)");
  ASSERT_FALSE(missing_srid.ok());
  EXPECT_EQ(missing_srid.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  auto wrong_sub = val.CastTo(poly_4326);
  ASSERT_FALSE(wrong_sub.ok());
  EXPECT_EQ(wrong_sub.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Valid typmod widening/narrowing succeeds.
  auto to_bare = val.CastTo(bare);
  ASSERT_TRUE(to_bare.ok()) << to_bare.status().message();
  EXPECT_EQ(to_bare.value().Type(), bare);
  auto back_pt = to_bare.value().CastTo(pt_4326);
  ASSERT_TRUE(back_pt.ok()) << back_pt.status().message();
  EXPECT_EQ(back_pt.value(), val);

  // `TEXT <-> GEOMETRY`.
  auto as_text = val.CastTo(LogicalType{TypeId::TEXT});
  ASSERT_TRUE(as_text.ok());
  EXPECT_EQ(as_text.value().GetText(), ewkb_hex);
  auto from_text = as_text.value().CastTo(pt_4326);
  ASSERT_TRUE(from_text.ok());
  EXPECT_EQ(from_text.value(), val);

  // `GEOMETRY -> BYTEA` yields raw WKB, and `BYTEA -> GEOMETRY` decodes WKB.
  auto as_bytea = val.CastTo(LogicalType{TypeId::BYTEA});
  ASSERT_TRUE(as_bytea.ok()) << as_bytea.status().message();
  EXPECT_EQ(as_bytea.value().GetBytea(),
            geometry_codec::FormatWkb(val.GetGeometryBytes()).value());

  const LogicalType pt_0 = LogicalType::Geometry(GeometrySubtype::POINT, 0);
  auto from_wkb = as_bytea.value().CastTo(pt_0);
  ASSERT_TRUE(from_wkb.ok()) << from_wkb.status().message();
  EXPECT_EQ(from_wkb.value().Type(), pt_0);
  EXPECT_EQ(geometry_codec::WkbSlice(from_wkb.value().GetGeometryBytes()),
            as_bytea.value().GetBytea());
  // Raw WKB has SRID=0, so casting it to SRID=4326 typmod fails with 22023.
  auto wkb_bad_srid = as_bytea.value().CastTo(pt_4326);
  ASSERT_FALSE(wkb_bad_srid.ok());
  EXPECT_EQ(wkb_bad_srid.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // `jsonb_ops`/`jsonb_patch`: exports EWKB hex JSON string, imports both
  // EWKB-hex strings and GeoJSON objects while validating typmod.
  auto jb_out = jsonb::ValueToJsonbBinary(val);
  ASSERT_TRUE(jb_out.ok()) << jb_out.status().message();
  auto from_jb_str = jsonb::ConvertJsonbSliceToValue(jb_out.value(), pt_4326);
  ASSERT_TRUE(from_jb_str.ok()) << from_jb_str.status().message();
  EXPECT_EQ(from_jb_str.value(), val);

  auto geojson_bin =
      jsonb::ParseTextToBinary(R"({"type":"Point","coordinates":[1,2]})");
  ASSERT_TRUE(geojson_bin.ok()) << geojson_bin.status().message();
  auto from_geojson =
      jsonb::ConvertJsonbSliceToValue(geojson_bin.value(), pt_0);
  ASSERT_TRUE(from_geojson.ok()) << from_geojson.status().message();
  EXPECT_EQ(from_geojson.value(), from_wkb.value());

  auto geojson_bad_sub =
      jsonb::ConvertJsonbSliceToValue(geojson_bin.value(), poly_4326);
  ASSERT_FALSE(geojson_bad_sub.ok());
  EXPECT_EQ(geojson_bad_sub.status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
}

TEST(GeometryTypeTest, VectorAndRowLayoutCompareHashAndSpillRoundTrip) {
  const LogicalType pt_4326 =
      LogicalType::Geometry(GeometrySubtype::POINT, 4326);
  const std::string g0 =
      geometry_codec::ParseText("SRID=4326;POINT(1 2)").value();
  const std::string g1 =
      geometry_codec::ParseText("SRID=4326;POINT(3 4)").value();
  const std::string g2 =
      geometry_codec::ParseText("SRID=4326;POINT EMPTY").value();

  // Construct a synthetic `g0_alt` whose BBox carries `-0.0` float sign bits
  // while keeping identical `(srid, wkb)` bytes to `g0`. Hashing MUST ignore
  // the 32B BBox header so `g0` and `g0_alt` hash identically.
  std::string g0_alt = g0;
  const double neg_zero = -0.0;
  std::memcpy(g0_alt.data() + 8, &neg_zero, sizeof(double));
  ASSERT_NE(g0_alt, g0);
  EXPECT_EQ(geometry_codec::CompareGeometryBytes(g0, g0_alt), 0);

  Vector vec(pt_4326, 4);
  vec.SetGeometryBytes(0, g0);
  vec.SetGeometryBytes(1, g1);
  vec.SetNull(2);
  vec.SetGeometryBytes(3, g2);

  EXPECT_EQ(vec.GetGeometryBytes(0), g0);
  EXPECT_EQ(vec.GetGeometryBytes(1), g1);
  EXPECT_TRUE(vec.IsNull(2));
  EXPECT_EQ(vec.GetGeometryBytes(3), g2);
  EXPECT_EQ(vec.GetValue(0),
            Value::MakeGeometry(g0, GeometrySubtype::POINT, 4326));

  // Verify `CONSTANT` (`SetConstant`) and `DICTIONARY` (`Slice`) `Vector` views.
  Vector const_vec(pt_4326, 1);
  const_vec.SetConstant(Value::MakeGeometry(g0, GeometrySubtype::POINT, 4326));
  ASSERT_EQ(const_vec.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(const_vec.GetGeometryBytes(0), g0);
  EXPECT_EQ(const_vec.GetGeometryBytes(3), g0);

  Vector dict_vec(pt_4326, 4);
  dict_vec.Reference(vec);
  dict_vec.Slice(SelectionVector{{3, 2, 0}}, 3);
  ASSERT_EQ(dict_vec.vector_type(), VectorType::DICTIONARY);
  EXPECT_EQ(dict_vec.GetGeometryBytes(0), g2);
  EXPECT_TRUE(dict_vec.IsNull(1));
  EXPECT_EQ(dict_vec.GetGeometryBytes(2), g0);

  // Verify `RowLayout` / `TupleDataCollection` compare, hash, equality, spill.
  const std::vector<LogicalType> schema = {LogicalType{TypeId::INT4}, pt_4326};
  RowLayout layout(schema);
  OperatorMemoryPool pool(nullptr, 1024 * 1024, /*is_spillable=*/true);
  TupleDataCollection tdc(layout, &pool);

  DataChunk chunk;
  chunk.Initialize(schema, 4);
  chunk.data(0).SetInt4(0, 10);
  chunk.data(0).SetInt4(1, 20);
  chunk.data(0).SetInt4(2, 30);
  chunk.data(0).SetInt4(3, 40);
  chunk.data(1).CopySlotFrom(0, vec, 0);
  chunk.data(1).CopySlotFrom(1, vec, 1);
  chunk.data(1).CopySlotFrom(2, vec, 2);
  chunk.data(1).CopySlotFrom(3, vec, 3);
  chunk.SetCardinality(4);

  tdc.AppendChunk(chunk);
  ASSERT_EQ(tdc.RowCount(), 4u);

  std::string scratch;
  for (size_t r = 0; r < 4; ++r) {
    const uint64_t h_vec =
        layout.HashVectorTuple(chunk.columns(), r, /*seed=*/99, &scratch);
    const uint64_t h_row =
        layout.HashCompactRow(tdc.RowPtr(r), /*seed=*/99, &scratch);
    EXPECT_EQ(h_vec, h_row) << "row=" << r;
    EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(tdc.RowPtr(r), 0,
                                                     chunk.columns(), r));

    std::string serialized;
    ASSERT_TRUE(layout.SerializeRow(tdc.RowPtr(r), &serialized).ok());
    DataChunk dst;
    dst.Initialize(schema, 1);
    ASSERT_TRUE(
        layout.DeserializeRowToChunkAt(serialized, 0, 2, &dst, 0, 0).ok());
    dst.SetCardinality(1);
    EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(tdc.RowPtr(r), 0,
                                                     dst.columns(), 0));
  }

  // Verify `HashVectorTuple` and `EqualCompactRowRangeToVectors` across
  // `CONSTANT` and `DICTIONARY`-sliced `Vector` layouts.
  {
    DataChunk const_chunk;
    const_chunk.Initialize(schema, 2);
    const_chunk.data(0).SetConstant(Value::MakeInt4(10));
    const_chunk.data(1).SetConstant(
        Value::MakeGeometry(g0, GeometrySubtype::POINT, 4326));
    const_chunk.SetCardinality(2);
    EXPECT_EQ(
        layout.HashVectorTuple(const_chunk.columns(), 1, /*seed=*/99, &scratch),
        layout.HashCompactRow(tdc.RowPtr(0), /*seed=*/99, &scratch));
    EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(tdc.RowPtr(0), 0,
                                                     const_chunk.columns(), 1));

    DataChunk const_null_chunk;
    const_null_chunk.Initialize(schema, 2);
    const_null_chunk.data(0).SetConstant(Value::MakeInt4(30));
    const_null_chunk.data(1).SetConstant(Value::Null(pt_4326));
    const_null_chunk.SetCardinality(2);
    EXPECT_EQ(layout.HashVectorTuple(const_null_chunk.columns(), 1, /*seed=*/99,
                                     &scratch),
              layout.HashCompactRow(tdc.RowPtr(2), /*seed=*/99, &scratch));
    EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(
        tdc.RowPtr(2), 0, const_null_chunk.columns(), 1));

    DataChunk dict_chunk;
    dict_chunk.Reference(chunk);
    const SelectionVector sel{{3, 2, 0}};
    dict_chunk.data(0).Slice(sel, 3);
    dict_chunk.data(1).Slice(sel, 3);
    dict_chunk.SetCardinality(3);
    ASSERT_EQ(dict_chunk.data(1).vector_type(), VectorType::DICTIONARY);

    const size_t expected_rows[3] = {3, 2, 0};
    for (size_t i = 0; i < 3; ++i) {
      const size_t r = expected_rows[i];
      EXPECT_EQ(layout.HashVectorTuple(dict_chunk.columns(), i, /*seed=*/99,
                                       &scratch),
                layout.HashCompactRow(tdc.RowPtr(r), /*seed=*/99, &scratch));
      EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(
          tdc.RowPtr(r), 0, dict_chunk.columns(), i));
    }
    EXPECT_FALSE(layout.EqualCompactRowRangeToVectors(tdc.RowPtr(0), 0,
                                                      dict_chunk.columns(), 0));
  }

  // Verify hash invariance when `-0.0` appears in the BBox header.
  DataChunk alt_chunk;
  alt_chunk.Initialize(schema, 1);
  alt_chunk.data(0).SetInt4(0, 10);
  alt_chunk.data(1).SetGeometryBytes(0, g0_alt);
  alt_chunk.SetCardinality(1);
  EXPECT_EQ(layout.HashVectorTuple(chunk.columns(), 0, 99, &scratch),
            layout.HashVectorTuple(alt_chunk.columns(), 0, 99, &scratch));
  EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(tdc.RowPtr(0), 0,
                                                   alt_chunk.columns(), 0));

  // Verify `RowLayout::CompareColumn` and `CompareVectorColumns`.
  const int expected_01 = geometry_codec::CompareGeometryBytes(g0, g1);
  EXPECT_EQ(layout.CompareColumn(tdc.RowPtr(0), tdc.RowPtr(1), 1,
                                 /*is_desc=*/false, /*nulls_first=*/false),
            expected_01);
  EXPECT_EQ(layout.CompareColumn(tdc.RowPtr(0), tdc.RowPtr(1), 1,
                                 /*is_desc=*/true, /*nulls_first=*/false),
            -expected_01);
  EXPECT_EQ(RowLayout::CompareVectorColumns(chunk.data(1), 0, chunk.data(1), 1,
                                            /*is_desc=*/false,
                                            /*nulls_first=*/false),
            expected_01);
  // NULL sorts last when `nulls_first=false`.
  EXPECT_LT(layout.CompareColumn(tdc.RowPtr(0), tdc.RowPtr(2), 1, false, false),
            0);
}

TEST(GeometryTypeTest, CompositeCodecAndRowCodecArrayStructRoundTrip) {
  const LogicalType bare = LogicalType::Geometry();
  const LogicalType pt_4326 =
      LogicalType::Geometry(GeometrySubtype::POINT, 4326);
  const LogicalType arr_t = LogicalType::Array(bare);
  const LogicalType struct_t = LogicalType::Struct(
      {{"id", LogicalType{TypeId::INT4}}, {"loc", pt_4326}});

  const Value g_pt =
      Value::ParseFromText(bare, "SRID=4326;POINT(10 20)").value();
  const Value g_poly =
      Value::ParseFromText(bare, "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))").value();
  const Value arr_val =
      Value::MakeArray(arr_t, {g_pt, Value::Null(bare), g_poly});

  const Value loc_val =
      Value::ParseFromText(pt_4326, "SRID=4326;POINT(116.4 39.9)").value();
  const Value struct_val =
      Value::MakeStruct(struct_t, {Value::MakeInt4(7), loc_val});

  // `CompositeCodec` cell round-trip.
  {
    std::string encoded_arr;
    EncodeCompositeCell(arr_val, &encoded_arr);
    auto dec_arr = DecodeCompositeCell(arr_t, encoded_arr);
    ASSERT_TRUE(dec_arr.ok()) << dec_arr.status().message();
    EXPECT_EQ(dec_arr.value(), arr_val);

    std::string encoded_struct;
    EncodeCompositeCell(struct_val, &encoded_struct);
    auto dec_struct = DecodeCompositeCell(struct_t, encoded_struct);
    ASSERT_TRUE(dec_struct.ok()) << dec_struct.status().message();
    EXPECT_EQ(dec_struct.value(), struct_val);
  }

  // `Value` PG text round-trip for `ARRAY<GEOMETRY>` and `STRUCT<...>`.
  {
    const std::string arr_pg = arr_val.ToPgText();
    auto parsed_arr = Value::ParseFromText(arr_t, arr_pg);
    ASSERT_TRUE(parsed_arr.ok()) << parsed_arr.status().message();
    EXPECT_EQ(parsed_arr.value(), arr_val);

    const std::string st_pg = struct_val.ToPgText();
    auto parsed_st = Value::ParseFromText(struct_t, st_pg);
    ASSERT_TRUE(parsed_st.ok()) << parsed_st.status().message();
    EXPECT_EQ(parsed_st.value(), struct_val);
  }

  // `RowCodec` multi-column row round-trip.
  const std::vector<LogicalType> row_schema = {arr_t, struct_t};
  const std::vector<Value> row_vals = {arr_val, struct_val};
  const std::string encoded_row = RowCodec::EncodeLiveRow(1, row_vals);
  const std::vector<uint32_t> proj = {0, 1};
  auto decoded_row = RowCodec::DecodeRow(encoded_row, row_schema, proj);
  ASSERT_TRUE(decoded_row.ok()) << decoded_row.status().message();
  ASSERT_EQ(decoded_row.value().size(), 2u);
  EXPECT_EQ(decoded_row.value()[0], arr_val);
  EXPECT_EQ(decoded_row.value()[1], struct_val);
}

TEST(GeometryTypeTest, KeyCodecAscDescPreservesSridWkbOrder) {
  const LogicalType bare = LogicalType::Geometry();
  const std::vector<Value> samples = {
      Value::ParseFromText(bare, "POINT EMPTY").value(),
      Value::ParseFromText(bare, "POINT(1 2)").value(),
      Value::ParseFromText(bare, "POINT(1 3)").value(),
      Value::ParseFromText(bare, "LINESTRING(0 0, 1 1)").value(),
      Value::ParseFromText(bare, "SRID=3857;POINT(0 0)").value(),
      Value::ParseFromText(bare, "SRID=4326;POINT(-10 -10)").value(),
      Value::ParseFromText(bare, "SRID=4326;POLYGON((0 0, 1 0, 1 1, 0 0))")
          .value(),
  };

  std::vector<std::string> asc_keys;
  std::vector<std::string> desc_keys;
  for (const Value& v : samples) {
    std::string k_asc;
    KeyCodec::EncodeValueAsc(v, &k_asc);
    std::string k_desc;
    KeyCodec::EncodeValueDesc(v, &k_desc);

    std::string_view asc_cur(k_asc);
    auto dec_asc = KeyCodec::DecodeValueAsc(bare, &asc_cur);
    ASSERT_TRUE(dec_asc.ok()) << dec_asc.status().message();
    EXPECT_TRUE(asc_cur.empty());
    EXPECT_EQ(CompareNonNullPgValues(dec_asc.value(), v), 0);
    EXPECT_EQ(dec_asc.value().GetGeometryBytes(), v.GetGeometryBytes());

    std::string_view desc_cur(k_desc);
    auto dec_desc = KeyCodec::DecodeValueDesc(bare, &desc_cur);
    ASSERT_TRUE(dec_desc.ok()) << dec_desc.status().message();
    EXPECT_TRUE(desc_cur.empty());
    EXPECT_EQ(CompareNonNullPgValues(dec_desc.value(), v), 0);
    EXPECT_EQ(dec_desc.value().GetGeometryBytes(), v.GetGeometryBytes());

    asc_keys.push_back(std::move(k_asc));
    desc_keys.push_back(std::move(k_desc));
  }

  for (size_t i = 0; i < samples.size(); ++i) {
    for (size_t j = 0; j < samples.size(); ++j) {
      const int pg_cmp = CompareNonNullPgValues(samples[i], samples[j]);
      const int asc_cmp = (asc_keys[i] < asc_keys[j])
                              ? -1
                              : ((asc_keys[i] > asc_keys[j]) ? 1 : 0);
      const int desc_cmp = (desc_keys[i] < desc_keys[j])
                               ? -1
                               : ((desc_keys[i] > desc_keys[j]) ? 1 : 0);
      EXPECT_EQ(asc_cmp, pg_cmp) << "i=" << i << " j=" << j;
      EXPECT_EQ(desc_cmp, -pg_cmp) << "i=" << i << " j=" << j;
    }
  }

  // NULL sorts last in ASC and first in DESC.
  std::string k_null_asc;
  std::string k_null_desc;
  KeyCodec::EncodeValueAsc(Value::Null(bare), &k_null_asc);
  KeyCodec::EncodeValueDesc(Value::Null(bare), &k_null_desc);
  EXPECT_GT(k_null_asc, asc_keys.back());
  EXPECT_LT(k_null_desc, desc_keys.back());
}

TEST(GeometryTypeTest, ToastExternalizesLargePolygonToCfBlobBitIdentically) {
  EXPECT_TRUE(IsToastEligibleType(TypeId::GEOMETRY));

  const LogicalType poly_4326 =
      LogicalType::Geometry(GeometrySubtype::POLYGON, 4326);
  const std::string wkt = "SRID=4326;" + MakeLargePolygonWkt(1100);
  auto parsed = Value::ParseFromText(poly_4326, wkt);
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  const Value large_poly = std::move(parsed).value();
  ASSERT_GT(large_poly.GetGeometryBytes().size(), 16u * 1024u);

  ScopedTestDir dir("rocksql_geom_toast_test");
  RocksEngineOptions opts;
  opts.sync_wal = false;
  auto engine_res = RocksEngine::Open(dir.str(), opts);
  ASSERT_TRUE(engine_res.ok()) << engine_res.status().message();
  auto engine = std::move(engine_res).value();

  TxnManager txn_mgr(engine.get(), /*sync_wal=*/false);

  const uint32_t table_id = 55;
  const uint32_t col_ids[] = {1, 2};
  const std::vector<LogicalType> schema = {LogicalType{TypeId::INT4},
                                           poly_4326};
  const std::vector<Value> row_vals = {Value::MakeInt4(1), large_poly};

  // Use default threshold (4096) with ZSTD; a 1,100-vertex polygon (>16 KB of
  // trig-varying float64 coords) exceeds the threshold and triggers
  // ExternalToastPointer.
  ToastStorageOptions toast_opts;
  toast_opts.toast_threshold = 4096;
  toast_opts.compression = ToastCompression::ZSTD;

  auto enc_res = ToastCodec::EncodeRowWithToast(
      /*schema_version=*/1, table_id, col_ids, row_vals, toast_opts,
      engine.get());
  ASSERT_TRUE(enc_res.ok()) << enc_res.status().message();
  ASSERT_TRUE(RowCodec::HasToastMeta(enc_res.value().encoded_row));
  ASSERT_EQ(enc_res.value().new_blobs.size(), 1u);

  std::vector<ExternalToastPointer> ptrs;
  ASSERT_TRUE(ToastCodec::ExtractExternalToastPointers(
                  enc_res.value().encoded_row, &ptrs)
                  .ok());
  ASSERT_EQ(ptrs.size(), 1u);
  EXPECT_EQ(ptrs[0].raw_size, large_poly.GetGeometryBytes().size());
  EXPECT_EQ(ptrs[0].storage_id, table_id);
  EXPECT_EQ(ptrs[0].col_id, 2u);

  // Persist row and external blob atomically via transaction.
  const Value pk[] = {Value::MakeInt4(1)};
  const std::string row_key = KeyCodec::EncodeTableLogicalKey(table_id, pk);
  {
    auto txn = txn_mgr.Begin();
    ASSERT_TRUE(txn->BufferPut(row_key, enc_res.value().encoded_row,
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(txn->BufferPut(enc_res.value().new_blobs[0].first,
                               enc_res.value().new_blobs[0].second,
                               WriteIntent::INSERT)
                    .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr.Commit(txn.get()).ok());
  }

  // Read back and detoast through SnapshotToastResolver.
  auto reader = txn_mgr.Begin();
  auto got_row = reader->Get(row_key);
  ASSERT_TRUE(got_row.ok() && got_row.value().has_value());
  SnapshotToastResolver resolver(engine.get(), reader->read_ts());

  const uint32_t proj[] = {0, 1};
  std::vector<Value> decoded_vals;
  ASSERT_TRUE(RowCodec::ForEachProjectedCellEx(
                  *got_row.value(), schema, proj,
                  [&](size_t out_c, const LogicalType& t, bool is_null,
                      std::string_view cell, bool is_toasted) -> Status {
                    if (is_null) {
                      decoded_vals.push_back(Value::Null(t));
                      return Status::Ok();
                    }
                    if (!is_toasted) {
                      auto v = DecodeCellPayload(t, cell);
                      if (!v.ok()) {
                        return v.status();
                      }
                      decoded_vals.push_back(std::move(v).value());
                      return Status::Ok();
                    }
                    EXPECT_EQ(out_c, 1u);
                    auto v =
                        ToastCodec::DecodeToastedCellValue(t, cell, &resolver);
                    if (!v.ok()) {
                      return v.status();
                    }
                    decoded_vals.push_back(std::move(v).value());
                    return Status::Ok();
                  })
                  .ok());

  ASSERT_EQ(decoded_vals.size(), 2u);
  EXPECT_EQ(decoded_vals[1].Type(), poly_4326);
  EXPECT_EQ(decoded_vals[1].GetGeometryBytes(), large_poly.GetGeometryBytes());
  EXPECT_EQ(resolver.toast_fetches(), 1u);
}

TEST(GeometryTypeTest, CatalogProtobufAndPgCatalogFormatting) {
  const LogicalType bare = LogicalType::Geometry();
  const LogicalType poly_4326 =
      LogicalType::Geometry(GeometrySubtype::POLYGON, 4326);
  const LogicalType arr_geom = LogicalType::Array(bare);

  TableCatalogEntry tbl;
  tbl.table_id = 77;
  tbl.storage_id = 77;
  tbl.schema_name = "public";
  tbl.table_name = "spatial_items";
  tbl.pk_constraint_name = "spatial_items_pkey";
  tbl.schema_version = 1;
  tbl.next_col_id = 4;
  tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "g_bare", bare, true},
      ColumnDef{3, "g_poly", poly_4326, true},
      ColumnDef{4, "g_arr", arr_geom, true},
  };
  tbl.pk_col_indices = {0};

  auto raw_pb = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(raw_pb.ok()) << raw_pb.status().message();
  auto dec_pb =
      catalog_detail::DeserializeTableProto(raw_pb.value(), tbl.table_id);
  ASSERT_TRUE(dec_pb.ok()) << dec_pb.status().message();

  ASSERT_EQ(dec_pb.value().columns.size(), 4u);
  EXPECT_EQ(dec_pb.value().columns[1].type, bare);
  EXPECT_EQ(dec_pb.value().columns[2].type, poly_4326);
  EXPECT_EQ(dec_pb.value().columns[3].type, arr_geom);

  // `TableStats` StatValuePb round-trip for GEOMETRY min/max.
  const Value g_min =
      Value::ParseFromText(poly_4326, "SRID=4326;POLYGON((0 0, 1 0, 1 1, 0 0))")
          .value();
  TableStats stats;
  stats.table_id = tbl.table_id;
  stats.row_count = 1;
  ColumnStats cs;
  cs.col_id = 3;
  cs.ndv = 1;
  cs.avg_width = 96;
  cs.min_val = g_min;
  cs.max_val = g_min;
  stats.column_stats = {cs};

  auto stats_pb = catalog_detail::SerializeTableStatsProto(stats);
  ASSERT_TRUE(stats_pb.ok()) << stats_pb.status().message();
  auto dec_stats =
      catalog_detail::DeserializeTableStatsProto(stats_pb.value(), tbl);
  ASSERT_TRUE(dec_stats.ok()) << dec_stats.status().message();
  ASSERT_EQ(dec_stats.value().column_stats.size(), 1u);
  ASSERT_TRUE(dec_stats.value().column_stats[0].min_val.has_value());
  EXPECT_EQ(*dec_stats.value().column_stats[0].min_val, g_min);

  // `pg_formatters` and `pg_type`.
  EXPECT_EQ(FormatPgTypeName(6010, -1), "geometry");
  EXPECT_EQ(FormatPgTypeName(
                6010, EncodeGeometryTypmod(GeometrySubtype::POLYGON, 4326)),
            "geometry(Polygon,4326)");
  EXPECT_EQ(
      FormatPgTypeName(6010, EncodeGeometryTypmod(GeometrySubtype::POINT, 0)),
      "geometry(Point)");
  EXPECT_EQ(FormatPgTypeName(6011, -1), "geometry[]");

  EXPECT_EQ(LookupPgTypeOidByName("geometry"), std::optional<int64_t>{6010});
  EXPECT_EQ(LookupPgTypeOidByName("pg_catalog.geometry"),
            std::optional<int64_t>{6010});
  EXPECT_EQ(LookupPgTypeOidByName("geometry[]"), std::optional<int64_t>{6011});

  const VirtualTable* pg_type = LookupVirtualCatalogTable("pg_type");
  ASSERT_NE(pg_type, nullptr);
  const uint32_t proj_cols[] = {0u, 1u};
  auto rows = MaterializeVirtualTableRows(pg_type, CatalogView{}, proj_cols);
  bool found_geom = false;
  bool found_arr = false;
  for (const auto& r : rows) {
    if (r[0].GetInt8() == 6010 && r[1].GetText() == "geometry") {
      found_geom = true;
    }
    if (r[0].GetInt8() == 6011 && r[1].GetText() == "_geometry") {
      found_arr = true;
    }
  }
  EXPECT_TRUE(found_geom);
  EXPECT_TRUE(found_arr);
}

}  // namespace
}  // namespace rocksql
