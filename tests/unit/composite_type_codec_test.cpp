// =============================================================================
// tests/unit/composite_type_codec_test.cpp — Unit Test Suite
// =============================================================================
//
// Verifies foundations for native recursive `ARRAY<T>` and
// `STRUCT` (`RECORD`) composite types:
//   1. `LogicalType` / `ExtraTypeInfo` deep structural equality, commutative
//      `CommonSuperType`, PG OID round-trips, `NestingDepth`, and
//      `TypeContains(..., TIMESTAMPTZ)`.
//   2. `Value` PostgreSQL text format/parse round-trip (empty arrays, empty
//      strings, `"NULL"` vs `NULL`, quotes/backslashes/braces/parens, 2D
//      arrays, nested `ARRAY<STRUCT>` and `STRUCT<ARRAY>`) and `CastTo`.
//   3. `RowCodec` & `KeyCodec` (ASC & recursive DESC ordering verified against
//      `CompareNonNullPgValues` across tricky composite payloads).
//   4. Columnar nested `Vector` (`FLAT`/`CONSTANT`/`DICTIONARY`, `Flatten`,
//      recursive `EnsureCapacity`, deep CoW `DetachForWrite`, zero-copy
//      `ProjectStructField` preserving parent NULLs) and `RowLayout` /
//      `TupleDataCollection` canonical hash equivalence & spill round-trip.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/tuple_utils.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/tuple_data_collection.hpp"
#include "runtime/vector/vector.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

TEST(CompositeTypeCodecTest, LogicalTypeEqualitySuperTypeOidsAndDepth) {
  const LogicalType int_arr = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType bigint_arr = LogicalType::Array(LogicalType{TypeId::INT8});
  const LogicalType int_arr2 = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType mat_int = LogicalType::Array(int_arr);

  EXPECT_EQ(int_arr, int_arr2);
  EXPECT_NE(int_arr, bigint_arr);
  EXPECT_EQ(int_arr.NestingDepth(), 1u);
  EXPECT_EQ(mat_int.NestingDepth(), 2u);
  EXPECT_TRUE(int_arr.UsesCompactSlot());

  // Commutative `CommonSuperType` across arrays.
  EXPECT_EQ(CommonSuperType(int_arr, bigint_arr), bigint_arr);
  EXPECT_EQ(CommonSuperType(bigint_arr, int_arr), bigint_arr);
  EXPECT_EQ(CommonSuperType(int_arr, LogicalType{TypeId::SQL_NULL}), int_arr);
  EXPECT_EQ(CommonSuperType(LogicalType{TypeId::SQL_NULL}, int_arr), int_arr);

  // Struct equality distinguishes field names, types, and named type OIDs.
  const LogicalType anon_pt = LogicalType::Struct(
      {{"x", LogicalType{TypeId::INT4}}, {"y", LogicalType{TypeId::INT4}}});
  const LogicalType named_a = LogicalType::Struct(
      {{"x", LogicalType{TypeId::INT4}}, {"y", LogicalType{TypeId::INT4}}},
      "point_a", 20001);
  const LogicalType named_b = LogicalType::Struct(
      {{"x", LogicalType{TypeId::INT4}}, {"y", LogicalType{TypeId::INT4}}},
      "point_b", 20002);

  EXPECT_NE(named_a, named_b);
  EXPECT_EQ(CommonSuperType(named_a, named_a), named_a);
  EXPECT_EQ(CommonSuperType(named_a, named_b).id, TypeId::INVALID);
  EXPECT_EQ(CommonSuperType(named_a, anon_pt), named_a);
  EXPECT_EQ(CommonSuperType(anon_pt, named_a), named_a);

  // Recursive `TypeContains` detects nested `TIMESTAMPTZ`.
  const LogicalType tz_arr =
      LogicalType::Array(LogicalType{TypeId::TIMESTAMPTZ});
  const LogicalType nested_tz_struct = LogicalType::Struct(
      {{"id", LogicalType{TypeId::INT4}}, {"ts_list", tz_arr}});
  EXPECT_TRUE(tz_arr.TypeContains(TypeId::TIMESTAMPTZ));
  EXPECT_TRUE(nested_tz_struct.TypeContains(TypeId::TIMESTAMPTZ));
  EXPECT_FALSE(mat_int.TypeContains(TypeId::TIMESTAMPTZ));

  // Built-in PG array & record OID mappings.
  EXPECT_EQ(int_arr.PgOid(), 1007u);
  EXPECT_EQ(LogicalType::Array(LogicalType{TypeId::TEXT}).PgOid(), 1009u);
  EXPECT_EQ(LogicalType::Array(LogicalType{TypeId::NUMERIC}).PgOid(), 1231u);
  EXPECT_EQ(anon_pt.PgOid(), 2249u);
  EXPECT_EQ(named_a.PgOid(), 20001u);
  EXPECT_EQ(LogicalType::FromPgOid(1007u), int_arr);
  EXPECT_EQ(LogicalType::FromPgOid(1009u),
            LogicalType::Array(LogicalType{TypeId::TEXT}));
}

TEST(CompositeTypeCodecTest, ValuePgTextFormatParseAndCastRoundTrip) {
  const LogicalType text_arr_t = LogicalType::Array(LogicalType{TypeId::TEXT});

  // Tricky PG text-array quoting: empty array, empty string, literal "NULL" vs
  // SQL NULL, quotes, backslashes, commas, braces, and whitespace.
  const std::vector<Value> tricky_texts = {
      Value::MakeArray(text_arr_t, {}),
      Value::MakeArray(text_arr_t, {Value::MakeText("")}),
      Value::MakeArray(text_arr_t,
                       {Value::Null(LogicalType{TypeId::TEXT}),
                        Value::MakeText("NULL"), Value::MakeText("null"),
                        Value::MakeText("a,b"), Value::MakeText("x\"y\\z"),
                        Value::MakeText("{braced}"), Value::MakeText(" led ")}),
  };

  for (const Value& orig : tricky_texts) {
    const std::string pg = orig.ToPgText();
    auto parsed = Value::ParseFromText(text_arr_t, pg);
    ASSERT_TRUE(parsed.ok()) << pg << " -> " << parsed.status().message();
    EXPECT_EQ(CompareNonNullPgValues(orig, parsed.value()), 0)
        << "pg=" << pg << " reparsed=" << parsed.value().ToPgText();
  }

  // Nested 2D integer array + NULL sub-array and NULL element.
  const LogicalType int_arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType mat_t = LogicalType::Array(int_arr_t);
  const Value mat = Value::MakeArray(
      mat_t, {Value::MakeArray(int_arr_t,
                               {Value::MakeInt4(1),
                                Value::Null(LogicalType{TypeId::INT4})}),
              Value::MakeArray(int_arr_t,
                               {Value::MakeInt4(-42), Value::MakeInt4(7)})});
  const std::string mat_pg = mat.ToPgText();
  EXPECT_EQ(mat_pg, "{{1,NULL},{-42,7}}");
  auto mat_parsed = Value::ParseFromText(mat_t, mat_pg);
  ASSERT_TRUE(mat_parsed.ok()) << mat_parsed.status().message();
  EXPECT_EQ(CompareNonNullPgValues(mat, mat_parsed.value()), 0);

  // Nested STRUCT containing ARRAY and special characters.
  const LogicalType rec_t = LogicalType::Struct(
      {{"id", LogicalType{TypeId::INT4}},
       {"label", LogicalType{TypeId::TEXT}},
       {"tags", text_arr_t}},
      "item_rec", 20010);
  const Value rec = Value::MakeStruct(
      rec_t,
      {Value::MakeInt4(9), Value::MakeText("a, \"b\" (c)\\d"),
       Value::MakeArray(text_arr_t,
                        {Value::MakeText("x"),
                         Value::Null(LogicalType{TypeId::TEXT}),
                         Value::MakeText("y,z")})});
  const std::string rec_pg = rec.ToPgText();
  auto rec_parsed = Value::ParseFromText(rec_t, rec_pg);
  ASSERT_TRUE(rec_parsed.ok()) << rec_pg << " -> "
                               << rec_parsed.status().message();
  EXPECT_EQ(CompareNonNullPgValues(rec, rec_parsed.value()), 0);

  // ARRAY<STRUCT> round-trip + JSONB cast.
  const LogicalType rec_arr_t = LogicalType::Array(rec_t);
  const Value rec_arr =
      Value::MakeArray(rec_arr_t, {rec, Value::Null(rec_t)});
  auto arr_rec_parsed = Value::ParseFromText(rec_arr_t, rec_arr.ToPgText());
  ASSERT_TRUE(arr_rec_parsed.ok()) << arr_rec_parsed.status().message();
  EXPECT_EQ(CompareNonNullPgValues(rec_arr, arr_rec_parsed.value()), 0);

  auto jb_res = rec.CastTo(LogicalType{TypeId::JSONB});
  ASSERT_TRUE(jb_res.ok()) << jb_res.status().message();
  EXPECT_NE(jb_res.value().ToPgText().find("\"label\""), std::string::npos);
}

TEST(CompositeTypeCodecTest, RowCodecAndKeyCodecAscDescOrderingMatchesPg) {
  const LogicalType int_arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType flt_arr_t = LogicalType::Array(LogicalType{TypeId::FLOAT8});
  const LogicalType pt_t = LogicalType::Struct(
      {{"x", LogicalType{TypeId::INT4}}, {"tag", LogicalType{TypeId::TEXT}}});
  const LogicalType pt_arr_t = LogicalType::Array(pt_t);

  // 1. RowCodec round-trip for a multi-column row with ARRAY & STRUCT & NULLs.
  const std::vector<LogicalType> row_schema = {int_arr_t, pt_t, pt_arr_t};
  const std::vector<Value> row = {
      Value::MakeArray(int_arr_t,
                       {Value::MakeInt4(-5),
                        Value::Null(LogicalType{TypeId::INT4}),
                        Value::MakeInt4(100)}),
      Value::MakeStruct(pt_t, {Value::MakeInt4(7), Value::MakeText("alpha")}),
      Value::MakeArray(
          pt_arr_t,
          {Value::MakeStruct(pt_t,
                             {Value::Null(LogicalType{TypeId::INT4}),
                              Value::MakeText("z")}),
           Value::Null(pt_t)}),
  };
  const std::string encoded = RowCodec::EncodeLiveRow(1, row);
  const std::vector<uint32_t> proj = {0, 1, 2};
  auto decoded = RowCodec::DecodeRow(encoded, row_schema, proj);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  ASSERT_EQ(decoded.value().size(), 3u);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(CompareNonNullPgValues(row[i], decoded.value()[i]), 0) << i;
  }

  // 2. KeyCodec ASC and DESC ordering must strictly agree with
  //    `CompareNonNullPgValues` across tricky arrays (empty, prefix, negatives,
  //    NULLs sorting last inside composites).
  const std::vector<Value> arr_samples = {
      Value::MakeArray(int_arr_t, {}),
      Value::MakeArray(int_arr_t, {Value::MakeInt4(-10)}),
      Value::MakeArray(int_arr_t, {Value::MakeInt4(-10), Value::MakeInt4(0)}),
      Value::MakeArray(int_arr_t,
                       {Value::MakeInt4(-10),
                        Value::Null(LogicalType{TypeId::INT4})}),
      Value::MakeArray(int_arr_t, {Value::MakeInt4(0)}),
      Value::MakeArray(int_arr_t, {Value::MakeInt4(1), Value::MakeInt4(2)}),
      Value::MakeArray(int_arr_t,
                       {Value::MakeInt4(1), Value::MakeInt4(2),
                        Value::MakeInt4(3)}),
      Value::MakeArray(int_arr_t,
                       {Value::Null(LogicalType{TypeId::INT4}),
                        Value::MakeInt4(1)}),
  };

  for (size_t i = 0; i < arr_samples.size(); ++i) {
    std::string ki_asc;
    std::string ki_desc;
    KeyCodec::EncodeValueAsc(arr_samples[i], &ki_asc);
    KeyCodec::EncodeValueDesc(arr_samples[i], &ki_desc);

    for (size_t j = 0; j < arr_samples.size(); ++j) {
      std::string kj_asc;
      std::string kj_desc;
      KeyCodec::EncodeValueAsc(arr_samples[j], &kj_asc);
      KeyCodec::EncodeValueDesc(arr_samples[j], &kj_desc);

      const int pg_cmp = CompareNonNullPgValues(arr_samples[i], arr_samples[j]);
      const int asc_cmp = (ki_asc < kj_asc) ? -1 : (ki_asc > kj_asc ? 1 : 0);
      const int desc_cmp =
          (ki_desc < kj_desc) ? -1 : (ki_desc > kj_desc ? 1 : 0);

      EXPECT_EQ(asc_cmp, pg_cmp) << "ASC mismatch i=" << i << " j=" << j;
      EXPECT_EQ(desc_cmp, -pg_cmp) << "DESC mismatch i=" << i << " j=" << j;
    }
  }

  // 3. Canonical float8 array keys: `-0.0 == +0.0` and `NaN == NaN` (> +Inf).
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const double inf_val = std::numeric_limits<double>::infinity();
  const Value f_neg0 = Value::MakeArray(flt_arr_t, {Value::MakeFloat8(-0.0)});
  const Value f_pos0 = Value::MakeArray(flt_arr_t, {Value::MakeFloat8(+0.0)});
  const Value f_inf = Value::MakeArray(flt_arr_t, {Value::MakeFloat8(inf_val)});
  const Value f_nan = Value::MakeArray(flt_arr_t, {Value::MakeFloat8(nan_val)});

  std::string k_neg0, k_pos0, k_inf, k_nan;
  KeyCodec::EncodeValueAsc(f_neg0, &k_neg0);
  KeyCodec::EncodeValueAsc(f_pos0, &k_pos0);
  KeyCodec::EncodeValueAsc(f_inf, &k_inf);
  KeyCodec::EncodeValueAsc(f_nan, &k_nan);
  EXPECT_EQ(k_neg0, k_pos0);
  EXPECT_LT(k_pos0, k_inf);
  EXPECT_LT(k_inf, k_nan);

  // 4. Struct ASC/DESC ordering agreement.
  const std::vector<Value> struct_samples = {
      Value::MakeStruct(pt_t, {Value::MakeInt4(1), Value::MakeText("a")}),
      Value::MakeStruct(pt_t, {Value::MakeInt4(1), Value::MakeText("b")}),
      Value::MakeStruct(pt_t, {Value::MakeInt4(1),
                               Value::Null(LogicalType{TypeId::TEXT})}),
      Value::MakeStruct(pt_t, {Value::MakeInt4(2), Value::MakeText("a")}),
      Value::MakeStruct(pt_t, {Value::Null(LogicalType{TypeId::INT4}),
                               Value::MakeText("a")}),
  };
  for (size_t i = 0; i < struct_samples.size(); ++i) {
    std::string ki_asc, ki_desc;
    KeyCodec::EncodeValueAsc(struct_samples[i], &ki_asc);
    KeyCodec::EncodeValueDesc(struct_samples[i], &ki_desc);
    for (size_t j = 0; j < struct_samples.size(); ++j) {
      std::string kj_asc, kj_desc;
      KeyCodec::EncodeValueAsc(struct_samples[j], &kj_asc);
      KeyCodec::EncodeValueDesc(struct_samples[j], &kj_desc);

      const int pg_cmp =
          CompareNonNullPgValues(struct_samples[i], struct_samples[j]);
      const int asc_cmp = (ki_asc < kj_asc) ? -1 : (ki_asc > kj_asc ? 1 : 0);
      const int desc_cmp =
          (ki_desc < kj_desc) ? -1 : (ki_desc > kj_desc ? 1 : 0);
      EXPECT_EQ(asc_cmp, pg_cmp) << "STRUCT ASC i=" << i << " j=" << j;
      EXPECT_EQ(desc_cmp, -pg_cmp) << "STRUCT DESC i=" << i << " j=" << j;
    }
  }
}

TEST(CompositeTypeCodecTest,
     ColumnarVectorCowProjectionAndRowLayoutHashSpill) {
  const LogicalType int_arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType pt_t = LogicalType::Struct(
      {{"x", LogicalType{TypeId::INT4}}, {"tags", int_arr_t}});

  // 1. Deep CoW isolation: shallow-copied `Vector` must NOT alias nested child
  //    buffers when mutated.
  Vector orig(pt_t, 3);
  orig.SetValue(0, Value::MakeStruct(
                       pt_t,
                       {Value::MakeInt4(10),
                        Value::MakeArray(int_arr_t, {Value::MakeInt4(1)})}));
  orig.SetNull(1);
  orig.SetValue(2, Value::MakeStruct(
                       pt_t,
                       {Value::MakeInt4(30),
                        Value::MakeArray(int_arr_t,
                                         {Value::MakeInt4(2),
                                          Value::MakeInt4(3)})}));

  Vector shallow_copy = orig;
  shallow_copy.SetValue(
      0, Value::MakeStruct(
             pt_t, {Value::MakeInt4(999),
                    Value::MakeArray(int_arr_t, {Value::MakeInt4(777)})}));
  EXPECT_EQ(orig.GetValue(0).GetStruct()[0].GetInt4(), 10);
  EXPECT_EQ(orig.GetValue(0).GetStruct()[1].GetArray()[0].GetInt4(), 1);
  EXPECT_EQ(shallow_copy.GetValue(0).GetStruct()[0].GetInt4(), 999);

  // 2. Zero-copy `ProjectStructField` must merge whole-struct NULLs into the
  //    projected field vector.
  Vector proj_x(LogicalType{TypeId::INT4}, 3);
  proj_x.ProjectStructField(orig, 0, 3);
  EXPECT_FALSE(proj_x.IsNull(0));
  EXPECT_EQ(proj_x.GetInt4(0), 10);
  EXPECT_TRUE(proj_x.IsNull(1));
  EXPECT_FALSE(proj_x.IsNull(2));
  EXPECT_EQ(proj_x.GetInt4(2), 30);

  // 3. Dictionary slicing & Flatten on nested STRUCT<ARRAY>.
  SelectionVector sel;
  sel.indices = {2, 1, 0};
  Vector sliced = orig;
  sliced.Slice(sel, 3);
  EXPECT_EQ(sliced.vector_type(), VectorType::DICTIONARY);
  EXPECT_EQ(sliced.GetValue(0).GetStruct()[0].GetInt4(), 30);
  EXPECT_TRUE(sliced.IsNull(1));
  EXPECT_EQ(sliced.GetValue(2).GetStruct()[0].GetInt4(), 10);
  sliced.Flatten(3);
  EXPECT_EQ(sliced.vector_type(), VectorType::FLAT);
  EXPECT_EQ(sliced.GetValue(0).GetStruct()[0].GetInt4(), 30);
  EXPECT_TRUE(sliced.IsNull(1));
  EXPECT_EQ(sliced.GetValue(2).GetStruct()[0].GetInt4(), 10);

  // 4. RowLayout & TupleDataCollection: canonical hash equivalence across
  //    `HashVectorTuple` and `HashCompactRow`, equality, and spill round-trip.
  const std::vector<LogicalType> types = {int_arr_t, pt_t};
  RowLayout layout(types);
  OperatorMemoryPool tracker(nullptr, 1024 * 1024, /*is_spillable=*/true);
  TupleDataCollection col(layout, &tracker);

  DataChunk chunk;
  chunk.Initialize(types, 3);
  chunk.data(0).SetValue(
      0, Value::MakeArray(int_arr_t, {Value::MakeInt4(1), Value::MakeInt4(2)}));
  chunk.data(0).SetNull(1);
  chunk.data(0).SetValue(2, Value::MakeArray(int_arr_t, {}));
  chunk.data(1).CopySlotFrom(0, orig, 0);
  chunk.data(1).CopySlotFrom(1, orig, 1);
  chunk.data(1).CopySlotFrom(2, orig, 2);
  chunk.SetCardinality(3);

  col.AppendChunk(chunk);
  ASSERT_EQ(col.RowCount(), 3u);

  std::string scratch;
  for (size_t r = 0; r < 3; ++r) {
    const uint64_t h_vec = layout.HashVectorTuple(chunk.columns(), r, 42, &scratch);
    const uint64_t h_row = layout.HashCompactRow(col.RowPtr(r), 42, &scratch);
    EXPECT_EQ(h_vec, h_row) << "hash mismatch at row " << r;
    EXPECT_TRUE(layout.EqualCompactRowRangeToVectors(col.RowPtr(r), 0,
                                                     chunk.columns(), r));

    // Spill serialize & deserialize round-trip.
    std::string serialized;
    ASSERT_TRUE(layout.SerializeRow(col.RowPtr(r), &serialized).ok());
    DataChunk dst;
    dst.Initialize(types, 1);
    ASSERT_TRUE(
        layout.DeserializeRowToChunkAt(serialized, 0, 2, &dst, 0, 0).ok());
    dst.SetCardinality(1);
    EXPECT_TRUE(
        layout.EqualCompactRowRangeToVectors(col.RowPtr(r), 0, dst.columns(), 0));
  }
}

}  // namespace
}  // namespace rocksql
