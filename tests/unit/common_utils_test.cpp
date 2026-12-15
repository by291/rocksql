// =============================================================================
// tests/unit/common_utils_test.cpp — Centralized Common Utilities Unit Tests
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

#include <ankerl/unordered_dense.h>
#include <gtest/gtest.h>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/scope_exit.hpp"
#include "common/base/sql_ident.hpp"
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
