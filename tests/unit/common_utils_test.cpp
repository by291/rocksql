// =============================================================================
// tests/unit/common_utils_test.cpp — Centralized Common Utilities Unit Tests
// =============================================================================

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <gtest/gtest.h>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/scope_exit.hpp"
#include "common/base/sql_ident.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/timezone.hpp"

namespace rocksql {
namespace {

TEST(CommonUtilsTest, ScopeExitRunsAndCanBeDismissed) {
  int count = 0;
  {
    ScopeExit inc([&count]() noexcept { ++count; });
    EXPECT_EQ(count, 0);
  }
  EXPECT_EQ(count, 1);

  {
    ScopeExit dismissed([&count]() noexcept { count += 100; });
    dismissed.Dismiss();
  }
  EXPECT_EQ(count, 1);
}

TEST(CommonUtilsTest, BinaryCodecRoundTripsLeBeAndLenPrefixed) {
  std::string buf;
  binary_codec::AppendU16Le(&buf, 0x1234u);
  binary_codec::AppendU32Le(&buf, 0xDEADBEEFu);
  binary_codec::AppendU64Le(&buf, 0x0123456789ABCDEFULL);
  binary_codec::AppendI64Le(&buf, -9876543210LL);
  binary_codec::AppendU32Be(&buf, 0xCAFEBABEu);
  binary_codec::AppendU64Be(&buf, 0xFEDCBA9876543210ULL);
  binary_codec::AppendLenPrefixed(&buf, "rocksql-htap");

  size_t pos = 0;
  uint16_t u16 = 0;
  uint32_t u32_le = 0;
  uint64_t u64_le = 0;
  int64_t i64_le = 0;
  uint32_t u32_be = 0;
  uint64_t u64_be = 0;
  std::string_view payload;

  ASSERT_TRUE(binary_codec::ReadU16Le(buf, &pos, &u16));
  ASSERT_TRUE(binary_codec::ReadU32Le(buf, &pos, &u32_le));
  ASSERT_TRUE(binary_codec::ReadU64Le(buf, &pos, &u64_le));
  ASSERT_TRUE(binary_codec::ReadI64Le(buf, &pos, &i64_le));
  ASSERT_TRUE(binary_codec::ReadU32Be(buf, &pos, &u32_be));
  ASSERT_TRUE(binary_codec::ReadU64Be(buf, &pos, &u64_be));
  ASSERT_TRUE(binary_codec::ReadLenPrefixed(buf, &pos, &payload));

  EXPECT_EQ(u16, 0x1234u);
  EXPECT_EQ(u32_le, 0xDEADBEEFu);
  EXPECT_EQ(u64_le, 0x0123456789ABCDEFULL);
  EXPECT_EQ(i64_le, -9876543210LL);
  EXPECT_EQ(u32_be, 0xCAFEBABEu);
  EXPECT_EQ(u64_be, 0xFEDCBA9876543210ULL);
  EXPECT_EQ(payload, "rocksql-htap");
  EXPECT_EQ(pos, buf.size());

  // Truncated reads fail cleanly without advancing `pos`.
  EXPECT_FALSE(binary_codec::ReadU32Le(buf, &pos, &u32_le));
  EXPECT_EQ(pos, buf.size());

  std::string trunc;
  binary_codec::AppendU32Le(&trunc, 100u);
  trunc.append("short");
  size_t tpos = 0;
  EXPECT_FALSE(binary_codec::ReadLenPrefixed(trunc, &tpos, &payload));
  EXPECT_EQ(tpos, 0u);
}

TEST(CommonUtilsTest, BinaryCodecFloatAndDoubleRoundTrip) {
  const float f_values[] = {
      0.0f,
      -0.0f,
      1.5f,
      -42.25f,
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::lowest(),
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };

  const double d_values[] = {
      0.0,
      -0.0,
      1.5,
      -42.25,
      std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::lowest(),
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
  };

  // Raw pointer float/double/u64-be round-trips (uint8_t* and char* overloads).
  for (float v : f_values) {
    uint8_t ubuf[sizeof(float)] = {};
    char cbuf[sizeof(float)] = {};
    binary_codec::EncodeF32Le(v, ubuf);
    binary_codec::EncodeF32Le(v, cbuf);
    const float ud = binary_codec::DecodeF32Le(ubuf);
    const float cd = binary_codec::DecodeF32Le(cbuf);
    EXPECT_EQ(std::memcmp(&v, &ud, sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(&v, &cd, sizeof(float)), 0);
  }

  for (double v : d_values) {
    uint8_t ubuf[sizeof(double)] = {};
    char cbuf[sizeof(double)] = {};
    binary_codec::EncodeF64Le(v, ubuf);
    binary_codec::EncodeF64Le(v, cbuf);
    const double ud = binary_codec::DecodeF64Le(ubuf);
    const double cd = binary_codec::DecodeF64Le(cbuf);
    EXPECT_EQ(std::memcmp(&v, &ud, sizeof(double)), 0);
    EXPECT_EQ(std::memcmp(&v, &cd, sizeof(double)), 0);
  }

  const uint64_t be_val = 0x0123456789ABCDEFULL;
  uint8_t u64_ubuf[8] = {};
  char u64_cbuf[8] = {};
  binary_codec::EncodeU64Be(be_val, u64_ubuf);
  binary_codec::EncodeU64Be(be_val, u64_cbuf);
  EXPECT_EQ(u64_ubuf[0], 0x01u);
  EXPECT_EQ(u64_ubuf[7], 0xEFu);
  EXPECT_EQ(binary_codec::DecodeU64Be(u64_ubuf), be_val);
  EXPECT_EQ(binary_codec::DecodeU64Be(u64_cbuf), be_val);

  // Append/Read cursor round-trips.
  std::string buf;
  for (float v : f_values) {
    binary_codec::AppendF32Le(&buf, v);
  }

  for (double v : d_values) {
    binary_codec::AppendF64Le(&buf, v);
  }

  size_t pos = 0;
  for (float expected : f_values) {
    float actual = 0.0f;
    ASSERT_TRUE(binary_codec::ReadF32Le(buf, &pos, &actual));
    EXPECT_EQ(std::memcmp(&expected, &actual, sizeof(float)), 0);
  }

  for (double expected : d_values) {
    double actual = 0.0;
    ASSERT_TRUE(binary_codec::ReadF64Le(buf, &pos, &actual));
    EXPECT_EQ(std::memcmp(&expected, &actual, sizeof(double)), 0);
  }
  EXPECT_EQ(pos, buf.size());

  // Truncated reads return false and leave `*pos` unchanged.
  float f_out = 1.0f;
  double d_out = 1.0;
  size_t short_pos = buf.size() - 3;
  EXPECT_FALSE(binary_codec::ReadF32Le(buf, &short_pos, &f_out));
  EXPECT_EQ(short_pos, buf.size() - 3);
  short_pos = buf.size() - 7;
  EXPECT_FALSE(binary_codec::ReadF64Le(buf, &short_pos, &d_out));
  EXPECT_EQ(short_pos, buf.size() - 7);
}

TEST(CommonUtilsTest, BinaryCodecVarintRoundTripAndErrors) {
  const uint32_t u32_values[] = {
      0u, 1u, 127u, 128u, 16383u, 16384u, 0x0FFFFFFFu, UINT32_MAX,
  };
  const uint64_t u64_values[] = {
      0ULL,
      1ULL,
      127ULL,
      128ULL,
      16383ULL,
      16384ULL,
      static_cast<uint64_t>(UINT32_MAX),
      (1ULL << 56) - 1ULL,
      UINT64_MAX,
  };

  std::vector<uint8_t> u32_buf;
  for (uint32_t v : u32_values) {
    binary_codec::AppendVarintU32(&u32_buf, v);
  }

  size_t pos = 0;
  for (uint32_t expected : u32_values) {
    uint32_t actual = 0;
    ASSERT_TRUE(binary_codec::ReadVarintU32(u32_buf.data(), u32_buf.size(),
                                            &pos, &actual));
    EXPECT_EQ(actual, expected);
  }
  EXPECT_EQ(pos, u32_buf.size());

  std::vector<uint8_t> u64_buf;
  for (uint64_t v : u64_values) {
    binary_codec::AppendVarintU64(&u64_buf, v);
  }

  pos = 0;
  for (uint64_t expected : u64_values) {
    uint64_t actual = 0;
    ASSERT_TRUE(binary_codec::ReadVarintU64(u64_buf.data(), u64_buf.size(),
                                            &pos, &actual));
    EXPECT_EQ(actual, expected);
  }
  EXPECT_EQ(pos, u64_buf.size());

  // Truncated varints fail without advancing `*pos`.
  const uint8_t trunc[] = {0x80u};
  pos = 0;
  uint32_t u32_out = 0;
  uint64_t u64_out = 0;
  EXPECT_FALSE(binary_codec::ReadVarintU32(trunc, sizeof(trunc), &pos,
                                           &u32_out));
  EXPECT_EQ(pos, 0u);
  EXPECT_FALSE(binary_codec::ReadVarintU64(trunc, sizeof(trunc), &pos,
                                           &u64_out));
  EXPECT_EQ(pos, 0u);

  // Overflowing 5th byte (> 0x0F) for U32 fails without advancing `*pos`.
  const uint8_t u32_overflow[] = {0x80u, 0x80u, 0x80u, 0x80u, 0x10u};
  pos = 0;
  EXPECT_FALSE(binary_codec::ReadVarintU32(u32_overflow, sizeof(u32_overflow),
                                           &pos, &u32_out));
  EXPECT_EQ(pos, 0u);

  // Overflowing 10th byte (> 0x01) for U64 fails without advancing `*pos`.
  const uint8_t u64_overflow[] = {
      0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
      0x80u, 0x80u, 0x80u, 0x80u, 0x02u,
  };
  pos = 0;
  EXPECT_FALSE(binary_codec::ReadVarintU64(u64_overflow, sizeof(u64_overflow),
                                           &pos, &u64_out));
  EXPECT_EQ(pos, 0u);

  // Continued 5th/10th byte fails without advancing `*pos`.
  const uint8_t u32_too_long[] = {0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x01u};
  pos = 0;
  EXPECT_FALSE(binary_codec::ReadVarintU32(u32_too_long, sizeof(u32_too_long),
                                           &pos, &u32_out));
  EXPECT_EQ(pos, 0u);

  const uint8_t u64_too_long[] = {
      0x80u, 0x80u, 0x80u, 0x80u, 0x80u,
      0x80u, 0x80u, 0x80u, 0x80u, 0x80u, 0x01u,
  };
  pos = 0;
  EXPECT_FALSE(binary_codec::ReadVarintU64(u64_too_long, sizeof(u64_too_long),
                                           &pos, &u64_out));
  EXPECT_EQ(pos, 0u);
}

TEST(CommonUtilsTest, TextUtilsTrimAndToLower) {
  static_assert(text_utils::TrimAscii(" \t\r\nhello \f\v") == "hello");
  static_assert(text_utils::TrimAscii("   ").empty());
  EXPECT_EQ(text_utils::TrimAscii(" \t\r\nhello \f\v"), "hello");
  EXPECT_TRUE(text_utils::TrimAscii("   ").empty());
  EXPECT_TRUE(text_utils::TrimAscii("").empty());
  EXPECT_EQ(text_utils::TrimAscii("no-trim"), "no-trim");
  EXPECT_EQ(text_utils::ToLowerAscii("AbC_123"), "abc_123");
  EXPECT_EQ(text_utils::ToLowerAscii(""), "");
}

TEST(CommonUtilsTest, TransparentStringHashAndEqual) {
  ankerl::unordered_dense::map<std::string, int, TransparentStringHash,
                               TransparentStringEqual>
      dense_map;
  dense_map.emplace("k", 7);
  ASSERT_NE(dense_map.find(std::string_view("k")), dense_map.end());
  EXPECT_EQ(dense_map.find(std::string_view("k"))->second, 7);
  ASSERT_NE(dense_map.find("k"), dense_map.end());
  EXPECT_EQ(dense_map.find("k")->second, 7);
  EXPECT_EQ(dense_map.find(std::string_view("missing")), dense_map.end());
}

TEST(CommonUtilsTest, HashUtilsXxh3AndUnorderedDense) {
  const uint64_t h1 = HashBytes64("alpha", 0);
  const uint64_t h2 = HashBytes64("alpha", 0);
  const uint64_t h3 = HashBytes64("alpha", 42);
  const uint64_t h4 = HashBytes64("beta", 0);

  EXPECT_EQ(h1, h2);
  EXPECT_NE(h1, h3);
  EXPECT_NE(h1, h4);

  std::unordered_map<std::string, int, TransparentStringHash, std::equal_to<>>
      std_map;
  std_map.emplace("k1", 11);
  EXPECT_EQ(std_map.find(std::string_view("k1"))->second, 11);

  ankerl::unordered_dense::map<std::string, int, TransparentStringHash,
                               std::equal_to<>>
      dense_map;
  dense_map.emplace("k2", 22);
  EXPECT_EQ(dense_map.find(std::string_view("k2"))->second, 22);
}

TEST(CommonUtilsTest, ParseQualifiedIdentifierHandlesQuotesEscapesAndErrors) {
  std::string schema;
  std::string name;

  ASSERT_TRUE(ParseQualifiedIdentifier("  Users ", &schema, &name));
  EXPECT_EQ(schema, "");
  EXPECT_EQ(name, "users");

  ASSERT_TRUE(ParseQualifiedIdentifier("MySchema.MyTable", &schema, &name));
  EXPECT_EQ(schema, "myschema");
  EXPECT_EQ(name, "mytable");

  ASSERT_TRUE(
      ParseQualifiedIdentifier("\"My.Schema\".\"Ta\"\"ble\"", &schema, &name));
  EXPECT_EQ(schema, "My.Schema");
  EXPECT_EQ(name, "Ta\"ble");

  EXPECT_FALSE(ParseQualifiedIdentifier("", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("   ", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("a.b.c", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier(".foo", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("foo.", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("\"unclosed", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("a\"b\"c", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("\"a\"b", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("a\"b\"", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("\"a\" \"b\"", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("\"a\"b\"c\"", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("a\"b\"c.idx", &schema, &name));
  EXPECT_FALSE(ParseQualifiedIdentifier("\"\"", &schema, &name));
}

TEST(CommonUtilsTest, UnifiedPgEpochOffsetMatchesTimezoneConstants) {
  EXPECT_EQ(kPgUnixEpochOffsetUsecs, kPgEpochUnixSec * kUsecsPerSec);
  EXPECT_EQ(kPgEpochUnixSec, 946'684'800LL);
}

}  // namespace
}  // namespace rocksql
