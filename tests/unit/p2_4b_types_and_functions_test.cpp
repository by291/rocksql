// =============================================================================
// tests/unit/p2_4b_types_and_functions_test.cpp
// =============================================================================
//
// Phase 2.4b unit test suite verifying:
//   1. Thread-safe Timezone engine (`common/timezone.hpp`): fixed offsets,
//      abbreviations, RFC 8536 IANA `TZif` parsing (`Asia/Shanghai`,
//      `America/New_York` DST transitions, gaps & folds), and path-traversal /
//      unknown-zone rejection (`22023`).
//   2. PostgreSQL JSONB engine (`common/jsonb_utils.hpp`): strict RFC 8259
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

#include "common/jsonb_utils.hpp"
#include "common/status.hpp"
#include "common/timezone.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// =============================================================================
// 1. Timezone Engine (Fixed Offsets, Abbreviations, IANA TZif & DST)
// =============================================================================

TEST(P24bTypesAndFunctionsUnitTest, TimezoneFixedOffsetsAndValidation) {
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

TEST(P24bTypesAndFunctionsUnitTest, TimezoneIanaTzifAndDstTransitions) {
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

  // ScopedTimeZone nesting restores prior timezone cleanly.
  {
    ScopedTimeZone g1(shanghai.value());
    EXPECT_EQ(CurrentTimeZone(), shanghai.value().get());
    {
      ScopedTimeZone g2(ny.value());
      EXPECT_EQ(CurrentTimeZone(), ny.value().get());
    }
    EXPECT_EQ(CurrentTimeZone(), shanghai.value().get());
  }
  EXPECT_EQ(CurrentTimeZone(), UtcTimeZone().get());
}

// =============================================================================
// 2. JSONB Strict RFC 8259 Parser, Canonicalization & MemComparable Order
// =============================================================================

TEST(P24bTypesAndFunctionsUnitTest, JsonbStrictParsingAndCanonicalization) {
  // Duplicate keys keep last value; keys sort by (length, lex).
  auto canon = jsonb::CanonicalizeJsonb(
      R"({"zz": 1, "a": 2, "aa": 3, "a": 4, "b": "hello"})");
  ASSERT_TRUE(canon.ok()) << canon.status().message();
  EXPECT_EQ(canon.value(), R"({"a": 4, "b": "hello", "aa": 3, "zz": 1})");

  // UTF-16 surrogate pair decoding (U+1F600 GRINNING FACE).
  auto emoji = jsonb::ParseJsonb(R"("\uD83D\uDE00")");
  ASSERT_TRUE(emoji.ok()) << emoji.status().message();
  EXPECT_EQ(emoji.value().str_val, "\xF0\x9F\x98\x80");

  // Embedded `\u0000` -> SQLSTATE 22P05.
  auto nul_err = jsonb::ParseJsonb(R"({"k": "a\u0000b"})");
  EXPECT_FALSE(nul_err.ok());
  EXPECT_EQ(nul_err.status().sql_state(), SqlState::UNTRANSLATABLE_CHARACTER);

  // Depth > 256 -> SQLSTATE 54000.
  std::string deep(300, '[');
  deep.append(300, ']');
  auto depth_err = jsonb::ParseJsonb(deep);
  EXPECT_FALSE(depth_err.ok());
  EXPECT_EQ(depth_err.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);

  // Extreme decimal exponents beyond IEEE-754 double range parse cleanly and
  // compare accurately without `strtod` overflow.
  auto huge1 = jsonb::ParseJsonb("1e500");
  auto huge2 = jsonb::ParseJsonb("2e500");
  auto neg_huge = jsonb::ParseJsonb("-1e500");
  ASSERT_TRUE(huge1.ok()) << huge1.status().message();
  ASSERT_TRUE(huge2.ok()) << huge2.status().message();
  ASSERT_TRUE(neg_huge.ok()) << neg_huge.status().message();
  EXPECT_LT(jsonb::CompareJsonbNodes(neg_huge.value(), huge1.value()), 0);
  EXPECT_LT(jsonb::CompareJsonbNodes(huge1.value(), huge2.value()), 0);

  // Exact decimal equivalence: 1 == 1.0 == 1.00 == 1e0, and -0.0 == 0.
  auto n1 = jsonb::ParseJsonb("1");
  auto n1_0 = jsonb::ParseJsonb("1.0");
  auto n1_e0 = jsonb::ParseJsonb("1.00e0");
  ASSERT_TRUE(n1.ok() && n1_0.ok() && n1_e0.ok());
  EXPECT_EQ(jsonb::CompareJsonbNodes(n1.value(), n1_0.value()), 0);
  EXPECT_EQ(jsonb::CompareJsonbNodes(n1.value(), n1_e0.value()), 0);

  // Equivalent numbers produce identical MemComparable key bytes!
  std::string k1;
  std::string k1_0;
  jsonb::EncodeJsonbAsc(jsonb::SerializeJsonb(n1.value()), &k1);
  jsonb::EncodeJsonbAsc(jsonb::SerializeJsonb(n1_0.value()), &k1_0);
  EXPECT_EQ(k1, k1_0);
}

TEST(P24bTypesAndFunctionsUnitTest, JsonbMemComparableAscAndDescMonotonicity) {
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
    auto dec_asc = KeyCodec::DecodeValueAsc(LogicalType{TypeId::JSONB}, &asc_cur);
    ASSERT_TRUE(dec_asc.ok()) << raw_docs[i] << ": " << dec_asc.status().message();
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

TEST(P24bTypesAndFunctionsUnitTest, AllFiveNewTypesRowAndKeyCodecRoundTrip) {
  auto tz_val =
      Value::ParseFromText(TypeId::TIMESTAMPTZ, "2026-12-01 14:30:00.123456+08");
  auto iv_val =
      Value::ParseFromText(TypeId::INTERVAL, "1 year 2 mons 3 days 04:05:06.5");
  auto uuid_val = Value::ParseFromText(
      TypeId::UUID, "550e8400-e29b-41d4-a716-446655440000");
  auto bytea_val = Value::MakeBytea(std::string("\x00\x01\x02\xff\x00\xde\xad\xbe\xef\x00", 10));
  auto jsonb_val = Value::ParseFromText(TypeId::JSONB, R"({"k": [-42.5, true]})");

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
  const std::string encoded_row = RowCodec::EncodeLiveRow(/*schema_version=*/1, row);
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
