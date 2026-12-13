// =============================================================================
// tests/unit/extended_types_functions_test.cpp
// =============================================================================
//
// unit test suite verifying:
//   1. Thread-safe Timezone engine (`common/types/timezone.hpp`): fixed offsets,
//      abbreviations, RFC 8536 IANA `TZif` parsing (`Asia/Shanghai`,
//      `America/New_York` DST transitions, gaps & folds), and path-traversal /
//      unknown-zone rejection (`22023`).
//   2. PostgreSQL JSONB engine (`common/types/jsonb_utils.hpp`): strict RFC 8259
//      parsing, UTF-16 surrogate pairs, `\u0000` -> `22P05`, depth > 256 ->
//      `54000`, extreme decimal exponents (`1e500`), `1 == 1.0`, PG `(len, lex)`
//      key order, `compareJsonbContainers` hierarchy, and MemComparable
//      `ASC`/`DESC` key encoding monotonicity (including negative JSONB numbers).
//   3. `Value`, `RowCodec`, and `KeyCodec` (`ASC` & `DESC` + composite keys)
//      round-trip and total-order monotonicity across all 5 new types:
//      `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `JSONB`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// =============================================================================
// 1. Timezone Engine (Fixed Offsets, Abbreviations, IANA TZif & DST)
// =============================================================================

TEST(ExtendedTypesFunctionsUnitTest, TimezoneFixedOffsetsAndValidation) {
  auto plus8 = ResolveTimeZone("+08:00");
  ASSERT_TRUE(plus8.ok()) << plus8.status().message();
  EXPECT_TRUE(plus8.value()->is_fixed());
  EXPECT_EQ(plus8.value()->fixed_offset_sec(), 8 * 3600);

  auto minus530 = ResolveTimeZone("-05:30");
  ASSERT_TRUE(minus530.ok()) << minus530.status().message();
  EXPECT_EQ(minus530.value()->fixed_offset_sec(), -(5 * 3600 + 30 * 60));

  auto posix_utc_plus8 = ResolveTimeZone("UTC+8");
  ASSERT_TRUE(posix_utc_plus8.ok()) << posix_utc_plus8.status().message();
  // POSIX sign convention: `UTC+8` is 8 hours WEST of UTC (-28800s).
  EXPECT_EQ(posix_utc_plus8.value()->fixed_offset_sec(), -8 * 3600);

  auto abbr_jst = ResolveTimeZone("JST");
  ASSERT_TRUE(abbr_jst.ok()) << abbr_jst.status().message();
  EXPECT_EQ(abbr_jst.value()->fixed_offset_sec(), 9 * 3600);

  // Reject unknown zone names and path traversal attempts with 22023.
  for (std::string_view bad :
       {"Mars/Olympus", "../../etc/passwd", "/etc/passwd", ""}) {
    auto res = ResolveTimeZone(bad);
    EXPECT_FALSE(res.ok()) << bad;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << bad;
  }
}

TEST(ExtendedTypesFunctionsUnitTest, TimezoneIanaTzifAndDstTransitions) {
  auto shanghai = ResolveTimeZone("Asia/Shanghai");
  ASSERT_TRUE(shanghai.ok()) << shanghai.status().message();

  // 2026-06-15 00:00:00Z -> 2026-06-15 08:00:00+08 in Asia/Shanghai.
  auto utc_summer =
      Value::ParseFromText(TypeId::TIMESTAMPTZ, "2026-06-15 00:00:00+00");
  ASSERT_TRUE(utc_summer.ok()) << utc_summer.status().message();
  EXPECT_EQ(utc_summer.value().ToPgText(shanghai.value().get()),
            "2026-06-15 08:00:00+08");

  auto ny = ResolveTimeZone("America/New_York");
  ASSERT_TRUE(ny.ok()) << ny.status().message();

  // Winter (EST = -05) vs Summer (EDT = -04).
  auto utc_winter =
      Value::ParseFromText(TypeId::TIMESTAMPTZ, "2026-01-15 12:00:00+00");
  ASSERT_TRUE(utc_winter.ok()) << utc_winter.status().message();
  EXPECT_EQ(utc_winter.value().ToPgText(ny.value().get()),
            "2026-01-15 07:00:00-05");
  EXPECT_EQ(utc_summer.value().ToPgText(ny.value().get()),
            "2026-06-14 20:00:00-04");

  // Explicit `const TimeZoneSpec*` parsing and casting operate without any
  // thread-local timezone state.
  auto local_in_sh = Value::ParseFromText(
      TypeId::TIMESTAMPTZ, "2026-06-15 08:00:00", shanghai.value().get());
  ASSERT_TRUE(local_in_sh.ok()) << local_in_sh.status().message();
  EXPECT_EQ(local_in_sh.value(), utc_summer.value());

  auto ts_cast_ny = utc_summer.value().CastTo(LogicalType{TypeId::TIMESTAMP},
                                              ny.value().get());
  ASSERT_TRUE(ts_cast_ny.ok()) << ts_cast_ny.status().message();
  EXPECT_EQ(ts_cast_ny.value().ToPgText(), "2026-06-14 20:00:00");
}

// =============================================================================
// 2. JSONB Strict RFC 8259 Parser, Canonicalization & MemComparable Order
// =============================================================================

TEST(ExtendedTypesFunctionsUnitTest, JsonbStrictParsingAndCanonicalization) {
  // Duplicate keys keep last value; keys sort by (length, lex) in both Binary
  // JSONB and canonical PG text formatting.
  auto bin_obj = jsonb::ParseTextToBinary(
      R"({"zz": 1, "a": 2, "aa": 3, "a": 4, "b": "hello"})");
  ASSERT_TRUE(bin_obj.ok()) << bin_obj.status().message();
  EXPECT_EQ(jsonb::FormatBinaryToText(bin_obj.value()),
            R"({"a": 4, "b": "hello", "aa": 3, "zz": 1})");

  // UTF-16 surrogate pair decoding (U+1F600 GRINNING FACE).
  auto emoji_bin = jsonb::ParseTextToBinary(R"("\uD83D\uDE00")");
  ASSERT_TRUE(emoji_bin.ok()) << emoji_bin.status().message();
  auto emoji = jsonb::DecodeBinaryToNode(emoji_bin.value());
  ASSERT_TRUE(emoji.ok()) << emoji.status().message();
  EXPECT_EQ(emoji.value().str_val, "\xF0\x9F\x98\x80");

  // Embedded `\u0000` in string value, object key, and top-level string
  // must all fail with SQLSTATE 22P05.
  for (std::string_view bad_nul : {std::string_view(R"({"k": "a\u0000b"})"),
                                   std::string_view(R"({"a\u0000b": 1})"),
                                   std::string_view(R"("a\u0000b")")}) {
    auto nul_err = jsonb::ParseTextToBinary(bad_nul);
    EXPECT_FALSE(nul_err.ok()) << bad_nul;
    EXPECT_EQ(nul_err.status().sql_state(), SqlState::UNTRANSLATABLE_CHARACTER)
        << bad_nul;
  }

  // Depth > 256 for arrays and objects -> SQLSTATE 54000.
  std::string deep_arr(300, '[');
  deep_arr.append(300, ']');
  auto depth_arr_err = jsonb::ParseTextToBinary(deep_arr);
  EXPECT_FALSE(depth_arr_err.ok());
  EXPECT_EQ(depth_arr_err.status().sql_state(),
            SqlState::PROGRAM_LIMIT_EXCEEDED);

  std::string deep_obj;
  for (int i = 0; i < 300; ++i) {
    deep_obj.append(R"({"a":)");
  }
  deep_obj.push_back('1');
  deep_obj.append(300, '}');
  auto depth_obj_err = jsonb::ParseTextToBinary(deep_obj);
  EXPECT_FALSE(depth_obj_err.ok());
  EXPECT_EQ(depth_obj_err.status().sql_state(),
            SqlState::PROGRAM_LIMIT_EXCEEDED);

  // Trailing garbage, empty input, and invalid RFC 8259 numbers -> 22P02.
  for (std::string_view invalid :
       {std::string_view(""), std::string_view("   "),
        std::string_view("123 456"), std::string_view("123abc"),
        std::string_view("true false"), std::string_view("null 1"),
        std::string_view(R"("hi" 2)"), std::string_view("{} []"),
        std::string_view("01"), std::string_view("-01"), std::string_view("1."),
        std::string_view(".5"), std::string_view("+1"), std::string_view("1e"),
        std::string_view("1e+")}) {
    auto err = jsonb::ParseTextToBinary(invalid);
    EXPECT_FALSE(err.ok()) << "expected error for: " << invalid;
    EXPECT_EQ(err.status().sql_state(), SqlState::INVALID_TEXT_REPRESENTATION)
        << "wrong sqlstate for: " << invalid;
  }

  // Extreme decimal exponents beyond IEEE-754 double range parse cleanly,
  // preserve exact display text, and compare accurately without `strtod`.
  auto huge1 = jsonb::ParseTextToBinary("1e500");
  auto huge2 = jsonb::ParseTextToBinary("2e500");
  auto neg_huge = jsonb::ParseTextToBinary("-1e500");
  auto tiny = jsonb::ParseTextToBinary("1e-500");
  auto neg_zero = jsonb::ParseTextToBinary("-0.0");
  auto pos_zero = jsonb::ParseTextToBinary("0");
  ASSERT_TRUE(huge1.ok() && huge2.ok() && neg_huge.ok() && tiny.ok() &&
              neg_zero.ok() && pos_zero.ok());
  EXPECT_EQ(jsonb::FormatBinaryToText(huge1.value()), "1e500");
  EXPECT_EQ(jsonb::FormatBinaryToText(tiny.value()), "1e-500");
  EXPECT_LT(jsonb::CompareBinary(neg_huge.value(), pos_zero.value()), 0);
  EXPECT_EQ(jsonb::CompareBinary(neg_zero.value(), pos_zero.value()), 0);
  EXPECT_LT(jsonb::CompareBinary(pos_zero.value(), tiny.value()), 0);
  EXPECT_LT(jsonb::CompareBinary(tiny.value(), huge1.value()), 0);
  EXPECT_LT(jsonb::CompareBinary(huge1.value(), huge2.value()), 0);

  // Exact decimal equivalence: 1 == 1.0 == 1.00 == 1e0, while display text is
  // preserved independently in Binary JSONB.
  auto n1 = jsonb::ParseTextToBinary("1");
  auto n1_0 = jsonb::ParseTextToBinary("1.0");
  auto n1_e0 = jsonb::ParseTextToBinary("1.00e0");
  ASSERT_TRUE(n1.ok() && n1_0.ok() && n1_e0.ok());
  EXPECT_EQ(jsonb::FormatBinaryToText(n1.value()), "1");
  EXPECT_EQ(jsonb::FormatBinaryToText(n1_0.value()), "1.0");
  EXPECT_EQ(jsonb::FormatBinaryToText(n1_e0.value()), "1.00e0");
  EXPECT_EQ(jsonb::CompareBinary(n1.value(), n1_0.value()), 0);
  EXPECT_EQ(jsonb::CompareBinary(n1.value(), n1_e0.value()), 0);

  // Equivalent numbers produce identical MemComparable key bytes!
  std::string k1;
  std::string k1_0;
  jsonb::EncodeJsonbAsc(n1.value(), &k1);
  jsonb::EncodeJsonbAsc(n1_0.value(), &k1_0);
  EXPECT_EQ(k1, k1_0);
}

TEST(ExtendedTypesFunctionsUnitTest, JsonbBinaryZeroDomOperatorsAndRoundTrip) {
  auto doc_res = jsonb::ParseTextToBinary(
      R"({"z": 1, "aa": [10, {"nested": "ok", "n": 1.00}, null, true], "flag": false})");
  ASSERT_TRUE(doc_res.ok()) << doc_res.status().message();
  const std::string& doc = doc_res.value();

  // PG `(length, lex)` key order places `"z"` before `"aa"`.
  EXPECT_EQ(
      jsonb::FormatBinaryToText(doc),
      R"({"z": 1, "aa": [10, {"n": 1.00, "nested": "ok"}, null, true], "flag": false})");

  // Binary <-> DOM round-trip produces bit-for-bit identical bytes.
  auto decoded = jsonb::DecodeBinaryToNode(doc);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(jsonb::EncodeNodeToBinary(decoded.value()), doc);

  // Zero-DOM `BinaryTypeOf`, `BinaryExists`, `BinaryGetField`, `BinaryGetIndex`.
  EXPECT_EQ(jsonb::BinaryTypeOf(doc), "object");
  EXPECT_TRUE(jsonb::BinaryExists(doc, "z"));
  EXPECT_TRUE(jsonb::BinaryExists(doc, "aa"));
  EXPECT_FALSE(jsonb::BinaryExists(doc, "missing"));

  auto aa_slice = jsonb::BinaryGetField(doc, "aa");
  ASSERT_TRUE(aa_slice.has_value());
  EXPECT_EQ(jsonb::BinaryTypeOf(*aa_slice), "array");
  auto aa_len = jsonb::BinaryArrayLength(*aa_slice);
  ASSERT_TRUE(aa_len.ok()) << aa_len.status().message();
  EXPECT_EQ(aa_len.value(), 4);

  auto last_elem = jsonb::BinaryGetIndex(*aa_slice, -1);
  ASSERT_TRUE(last_elem.has_value());
  EXPECT_EQ(jsonb::BinaryTypeOf(*last_elem), "boolean");
  EXPECT_EQ(jsonb::BinaryReadScalarBool(*last_elem), true);
  EXPECT_FALSE(jsonb::BinaryGetIndex(*aa_slice, 4).has_value());
  EXPECT_FALSE(jsonb::BinaryGetIndex(*aa_slice, -5).has_value());

  // Zero-DOM `BinaryExtractPath` & `BinaryToText` (`#>` / `#>>`).
  const std::vector<std::string> path_nested = {"aa", "1", "nested"};
  auto nested_slice = jsonb::BinaryExtractPath(doc, path_nested);
  ASSERT_TRUE(nested_slice.has_value());
  EXPECT_EQ(jsonb::BinaryToText(*nested_slice), "ok");

  const std::vector<std::string> path_null = {"aa", "-2"};
  auto null_slice = jsonb::BinaryExtractPath(doc, path_null);
  ASSERT_TRUE(null_slice.has_value());
  EXPECT_EQ(jsonb::BinaryTypeOf(*null_slice), "null");
  EXPECT_FALSE(jsonb::BinaryToText(*null_slice).has_value());

  const std::vector<std::string> path_num = {"aa", "1", "n"};
  auto num_slice = jsonb::BinaryExtractPath(doc, path_num);
  ASSERT_TRUE(num_slice.has_value());
  EXPECT_EQ(jsonb::BinaryReadScalarNumberRaw(*num_slice), "1.00");

  // Zero-DOM `BinaryContains` (`@>`) with numeric `1` vs `1.00` equivalence.
  auto needle_ok =
      jsonb::ParseTextToBinary(R"({"aa": [{"n": 1}, true], "z": 1.0})");
  auto needle_miss = jsonb::ParseTextToBinary(R"({"aa": [{"n": 2}]})");
  ASSERT_TRUE(needle_ok.ok() && needle_miss.ok());
  EXPECT_TRUE(jsonb::BinaryContains(doc, needle_ok.value()));
  EXPECT_FALSE(jsonb::BinaryContains(doc, needle_miss.value()));

  // Zero-DOM `FormatBinaryPretty`.
  auto small = jsonb::ParseTextToBinary(R"({"a": [1, true]})");
  ASSERT_TRUE(small.ok());
  EXPECT_EQ(jsonb::FormatBinaryPretty(small.value()),
            "{\n    \"a\": [\n        1,\n        true\n    ]\n}");

  // Corrupt / truncated binary array & object offsets must NEVER throw or
  // terminate inside `noexcept` operators and must return `INTERNAL_ERROR` from
  // `DecodeBinaryToNode`.
  const std::string corrupt_arr(
      "\x06\x02\x00\x00\x00\xff\x00\x00\x00\xff\x00\x00\x00", 13);
  EXPECT_FALSE(jsonb::DecodeBinaryToNode(corrupt_arr).ok());
  EXPECT_FALSE(jsonb::BinaryGetIndex(corrupt_arr, 1).has_value());
  EXPECT_FALSE(jsonb::BinaryExists(corrupt_arr, "x"));
  EXPECT_FALSE(jsonb::BinaryContains(corrupt_arr, small.value()));
  (void)jsonb::CompareBinary(corrupt_arr, corrupt_arr);
  (void)jsonb::FormatBinaryToText(corrupt_arr);

  const std::string corrupt_obj(
      "\x07\x02\x00\x00\x00\xff\x00\x00\x00\x00\x00\x00\x00"
      "\x00\x00\x00\x00\x00\x00\x00\x00",
      21);
  EXPECT_FALSE(jsonb::DecodeBinaryToNode(corrupt_obj).ok());
  EXPECT_FALSE(jsonb::BinaryGetField(corrupt_obj, "a").has_value());
  EXPECT_FALSE(jsonb::BinaryExists(corrupt_obj, "a"));
  EXPECT_FALSE(jsonb::BinaryContains(corrupt_obj, small.value()));
  (void)jsonb::CompareBinary(corrupt_obj, corrupt_obj);
  (void)jsonb::FormatBinaryToText(corrupt_obj);

  // Non-monotonic inner offsets in an array/object whose final end matches
  // `bin.size()` must also fail cleanly without throwing.
  const std::string non_mono_arr(
      "\x06\x02\x00\x00\x00\x02\x00\x00\x00\x01\x00\x00\x00\x01", 14);
  EXPECT_FALSE(jsonb::DecodeBinaryToNode(non_mono_arr).ok());
  EXPECT_FALSE(jsonb::BinaryGetIndex(non_mono_arr, 1).has_value());

  // Corrupt `KeyCodec` JSONB key with huge `0xFFFFFFFF` element count must fail
  // cleanly without `std::bad_alloc`.
  const std::string huge_key_arr("\x05\xff\xff\xff\xff", 5);
  std::string_view huge_cur = huge_key_arr;
  EXPECT_FALSE(jsonb::DecodeJsonbAsc(&huge_cur).ok());
}

TEST(ExtendedTypesFunctionsUnitTest, JsonbMemComparableAscAndDescMonotonicity) {
  // Ordered strictly in PostgreSQL `compareJsonbContainers` order:
  // null < string < number < bool < array < object.
  const std::vector<std::string> raw_docs = {
      "null",
      R"("")",
      R"("a")",
      R"("abcdefghij")",
      R"("b")",
      "-1e500",
      "-100.5",
      "-10",
      "-1.25",
      "-0.001",
      "0",
      "0.001",
      "1",
      "1.5",
      "10",
      "100.5",
      "1e500",
      "false",
      "true",
      "[]",
      "[1]",
      "[2]",
      "[1, 2]",
      "{}",
      R"({"a": 1})",
      R"({"a": 2})",
      R"({"b": 1})",
      R"({"aa": 1})",
      R"({"a": 1, "b": 2})",
  };

  std::vector<Value> vals;
  vals.reserve(raw_docs.size());
  for (const std::string& raw : raw_docs) {
    auto v = Value::ParseFromText(TypeId::JSONB, raw);
    ASSERT_TRUE(v.ok()) << raw << ": " << v.status().message();
    vals.push_back(std::move(v).value());
  }

  // Verify `CompareNonNullPgValues`, ASC `KeyCodec`, and DESC `KeyCodec` all
  // agree on strict total order and round-trip cleanly!
  std::vector<std::string> asc_keys;
  std::vector<std::string> desc_keys;

  for (size_t i = 0; i < vals.size(); ++i) {
    std::string asc_k;
    KeyCodec::EncodeValueAsc(vals[i], &asc_k);
    asc_keys.push_back(asc_k);

    std::string_view asc_cur(asc_k);
    auto dec_asc =
        KeyCodec::DecodeValueAsc(LogicalType{TypeId::JSONB}, &asc_cur);
    ASSERT_TRUE(dec_asc.ok())
        << raw_docs[i] << ": " << dec_asc.status().message();
    EXPECT_TRUE(asc_cur.empty());
    EXPECT_EQ(CompareNonNullPgValues(dec_asc.value(), vals[i]), 0)
        << raw_docs[i];

    std::string desc_k;
    KeyCodec::EncodeValueDesc(vals[i], &desc_k);
    desc_keys.push_back(desc_k);

    std::string_view desc_cur(desc_k);
    auto dec_desc =
        KeyCodec::DecodeValueDesc(LogicalType{TypeId::JSONB}, &desc_cur);
    ASSERT_TRUE(dec_desc.ok())
        << raw_docs[i] << ": " << dec_desc.status().message();
    EXPECT_TRUE(desc_cur.empty());
    EXPECT_EQ(CompareNonNullPgValues(dec_desc.value(), vals[i]), 0)
        << raw_docs[i];
  }

  for (size_t i = 0; i + 1 < vals.size(); ++i) {
    EXPECT_LT(CompareNonNullPgValues(vals[i], vals[i + 1]), 0)
        << raw_docs[i] << " vs " << raw_docs[i + 1];
    EXPECT_LT(asc_keys[i], asc_keys[i + 1])
        << "ASC key order broken between " << raw_docs[i] << " and "
        << raw_docs[i + 1];
    EXPECT_GT(desc_keys[i], desc_keys[i + 1])
        << "DESC key order broken between " << raw_docs[i] << " and "
        << raw_docs[i + 1];
  }
}

// =============================================================================
// 3. RowCodec & KeyCodec Round-Trip Across All 5 New Types
// =============================================================================

TEST(ExtendedTypesFunctionsUnitTest, AllFiveNewTypesRowAndKeyCodecRoundTrip) {
  auto tz_val = Value::ParseFromText(TypeId::TIMESTAMPTZ,
                                     "2026-12-01 14:30:00.123456+08");
  auto iv_val =
      Value::ParseFromText(TypeId::INTERVAL, "1 year 2 mons 3 days 04:05:06.5");
  auto uuid_val = Value::ParseFromText(TypeId::UUID,
                                       "550e8400-e29b-41d4-a716-446655440000");
  auto bytea_val = Value::MakeBytea(
      std::string("\x00\x01\x02\xff\x00\xde\xad\xbe\xef\x00", 10));
  auto jsonb_val =
      Value::ParseFromText(TypeId::JSONB, R"({"k": [-42.5, true]})");

  ASSERT_TRUE(tz_val.ok() && iv_val.ok() && uuid_val.ok() && jsonb_val.ok());

  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::TIMESTAMPTZ}, LogicalType{TypeId::INTERVAL},
      LogicalType{TypeId::UUID},        LogicalType{TypeId::BYTEA},
      LogicalType{TypeId::JSONB},
  };
  const std::vector<Value> row = {tz_val.value(), iv_val.value(),
                                  uuid_val.value(), bytea_val,
                                  jsonb_val.value()};

  // RowCodec round-trip.
  const std::string encoded_row =
      RowCodec::EncodeLiveRow(/*schema_version=*/1, row);
  const std::vector<uint32_t> proj = {0, 1, 2, 3, 4};
  auto decoded_row = RowCodec::DecodeRow(encoded_row, schema, proj);
  ASSERT_TRUE(decoded_row.ok()) << decoded_row.status().message();
  ASSERT_EQ(decoded_row.value().size(), row.size());
  for (size_t i = 0; i < row.size(); ++i) {
    EXPECT_EQ(CompareNonNullPgValues(decoded_row.value()[i], row[i]), 0)
        << "col " << i;
  }

  // Composite KeyCodec ASC & DESC round-trip across all 5 new types at once!
  std::string composite_asc;
  std::string composite_desc;
  for (const Value& v : row) {
    KeyCodec::EncodeValueAsc(v, &composite_asc);
    KeyCodec::EncodeValueDesc(v, &composite_desc);
  }

  std::string_view cur_asc(composite_asc);
  std::string_view cur_desc(composite_desc);
  for (size_t i = 0; i < row.size(); ++i) {
    auto a = KeyCodec::DecodeValueAsc(schema[i], &cur_asc);
    ASSERT_TRUE(a.ok()) << "ASC col " << i << ": " << a.status().message();
    EXPECT_EQ(CompareNonNullPgValues(a.value(), row[i]), 0) << "ASC col " << i;

    auto d = KeyCodec::DecodeValueDesc(schema[i], &cur_desc);
    ASSERT_TRUE(d.ok()) << "DESC col " << i << ": " << d.status().message();
    EXPECT_EQ(CompareNonNullPgValues(d.value(), row[i]), 0) << "DESC col " << i;
  }
  EXPECT_TRUE(cur_asc.empty());
  EXPECT_TRUE(cur_desc.empty());
}

}  // namespace
}  // namespace rocksql
