// Unit tests for RockSQL common foundation types: Status, Result<T>, SqlState,
// LogicalType/CommonSuperType, Value parsing/formatting/casting, and DbConfig.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

using namespace rocksql;

TEST(CommonTest, StatusAndSqlStateCodes) {
  EXPECT_TRUE(Status::Ok().ok());
  EXPECT_EQ(SqlStateCode(Status::Ok().sql_state()), "00000");

  auto err = Status::Error(SqlState::UNIQUE_VIOLATION, "dup key");
  EXPECT_FALSE(err.ok());
  EXPECT_EQ(err.sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(SqlStateCode(err.sql_state()), "23505");
  EXPECT_EQ(err.message(), "dup key");

  Result<int> r = err;
  EXPECT_FALSE(r.ok());
  EXPECT_EQ(r.status().sql_state(), SqlState::UNIQUE_VIOLATION);

  Result<int> ok_r = 42;
  ASSERT_TRUE(ok_r.ok());
  EXPECT_EQ(ok_r.value(), 42);
  EXPECT_TRUE(ok_r.status().ok());
}

TEST(CommonTest, AllSqlStateMappingsAndMoveOnlyResult) {
  EXPECT_EQ(SqlStateCode(SqlState::OK), "00000");
  EXPECT_EQ(SqlStateCode(SqlState::SYNTAX_ERROR), "42601");
  EXPECT_EQ(SqlStateCode(SqlState::UNDEFINED_TABLE), "42P01");
  EXPECT_EQ(SqlStateCode(SqlState::DUPLICATE_TABLE), "42P07");
  EXPECT_EQ(SqlStateCode(SqlState::UNDEFINED_COLUMN), "42703");
  EXPECT_EQ(SqlStateCode(SqlState::UNDEFINED_FUNCTION), "42883");
  EXPECT_EQ(SqlStateCode(SqlState::NOT_NULL_VIOLATION), "23502");
  EXPECT_EQ(SqlStateCode(SqlState::UNIQUE_VIOLATION), "23505");
  EXPECT_EQ(SqlStateCode(SqlState::NUMERIC_OUT_OF_RANGE), "22003");
  EXPECT_EQ(SqlStateCode(SqlState::DIVISION_BY_ZERO), "22012");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_PARAMETER_VALUE), "22023");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_TEXT_REPRESENTATION), "22P02");
  EXPECT_EQ(SqlStateCode(SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT),
            "25P03");
  EXPECT_EQ(SqlStateCode(SqlState::SERIALIZATION_FAILURE), "40001");
  EXPECT_EQ(SqlStateCode(SqlState::DEADLOCK_DETECTED), "40P01");
  EXPECT_EQ(SqlStateCode(SqlState::LOCK_NOT_AVAILABLE), "55P03");
  EXPECT_EQ(SqlStateCode(SqlState::QUERY_CANCELED), "57014");
  EXPECT_EQ(SqlStateCode(SqlState::ADMIN_SHUTDOWN), "57P01");
  EXPECT_EQ(SqlStateCode(SqlState::FEATURE_NOT_SUPPORTED), "0A000");
  EXPECT_EQ(SqlStateCode(SqlState::INTERNAL_ERROR), "XX000");

  // Move-only payload (e.g. std::unique_ptr) must move cleanly out of rvalue Result.
  auto ptr_result = []() -> Result<std::unique_ptr<int>> {
    return std::make_unique<int>(99);
  }();
  ASSERT_TRUE(ptr_result.ok());
  std::unique_ptr<int> moved = std::move(ptr_result).value();
  ASSERT_NE(moved, nullptr);
  EXPECT_EQ(*moved, 99);
}

TEST(CommonTest, LogicalTypePgOidsAndPromotion) {
  EXPECT_EQ(LogicalType{TypeId::BOOLEAN}.PgOid(), 16u);
  EXPECT_EQ(LogicalType{TypeId::INT8}.PgOid(), 20u);
  EXPECT_EQ(LogicalType{TypeId::INT4}.PgOid(), 23u);
  EXPECT_EQ(LogicalType{TypeId::TEXT}.PgOid(), 25u);
  EXPECT_EQ(LogicalType{TypeId::FLOAT8}.PgOid(), 701u);

  EXPECT_TRUE(LogicalType{TypeId::INT4}.IsNumeric());
  EXPECT_TRUE(LogicalType{TypeId::INT8}.IsNumeric());
  EXPECT_TRUE(LogicalType{TypeId::FLOAT8}.IsNumeric());
  EXPECT_FALSE(LogicalType{TypeId::BOOLEAN}.IsNumeric());
  EXPECT_FALSE(LogicalType{TypeId::TEXT}.IsNumeric());
  EXPECT_FALSE(LogicalType{TypeId::SQL_NULL}.IsNumeric());
  EXPECT_FALSE(LogicalType{TypeId::INVALID}.IsNumeric());

  EXPECT_FALSE(LogicalType{TypeId::INT4}.Name().empty());
  EXPECT_EQ(CommonSuperType({TypeId::INT4}, {TypeId::INT8}).id, TypeId::INT8);
  EXPECT_EQ(CommonSuperType({TypeId::INT8}, {TypeId::INT4}).id, TypeId::INT8);
  EXPECT_EQ(CommonSuperType({TypeId::INT4}, {TypeId::FLOAT8}).id,
            TypeId::FLOAT8);
  EXPECT_EQ(CommonSuperType({TypeId::INT8}, {TypeId::FLOAT8}).id,
            TypeId::FLOAT8);
  EXPECT_EQ(CommonSuperType({TypeId::FLOAT8}, {TypeId::INT4}).id,
            TypeId::FLOAT8);
  EXPECT_EQ(CommonSuperType({TypeId::SQL_NULL}, {TypeId::TEXT}).id,
            TypeId::TEXT);
  EXPECT_EQ(CommonSuperType({TypeId::TEXT}, {TypeId::SQL_NULL}).id,
            TypeId::TEXT);
  EXPECT_EQ(CommonSuperType({TypeId::BOOLEAN}, {TypeId::INT4}).id,
            TypeId::INVALID);
  EXPECT_EQ(CommonSuperType({TypeId::TEXT}, {TypeId::INT8}).id,
            TypeId::INVALID);
}

TEST(CommonTest, ValueParsingFormattingAndOverflowCast) {
  auto v = Value::ParseFromText(TypeId::INT4, "-42");
  ASSERT_TRUE(v.ok());
  EXPECT_EQ(v.value().GetInt4(), -42);
  EXPECT_EQ(v.value().ToPgText(), "-42");
  EXPECT_EQ(Value::MakeBool(true).ToPgText(), "t");
  EXPECT_EQ(Value::MakeBool(false).ToPgText(), "f");

  auto bad = Value::ParseFromText(TypeId::INT4, "999999999999");
  EXPECT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  auto cast_overflow =
      Value::MakeInt8(int64_t{INT32_MAX} + 1).CastTo({TypeId::INT4});
  EXPECT_FALSE(cast_overflow.ok());
  EXPECT_EQ(cast_overflow.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}

TEST(CommonTest, ValueParsingEdgeCasesAndCastMatrix) {
  // Boundary integers & whitespace tolerance (PostgreSQL semantics)
  auto min_i32 = Value::ParseFromText(TypeId::INT4, " -2147483648 ");
  ASSERT_TRUE(min_i32.ok());
  EXPECT_EQ(min_i32.value().GetInt4(), std::numeric_limits<int32_t>::min());

  auto plus_i32 = Value::ParseFromText(TypeId::INT4, "+7");
  ASSERT_TRUE(plus_i32.ok());
  EXPECT_EQ(plus_i32.value().GetInt4(), 7);

  auto min_i64 = Value::ParseFromText(TypeId::INT8, "-9223372036854775808");
  ASSERT_TRUE(min_i64.ok());
  EXPECT_EQ(min_i64.value().GetInt8(), std::numeric_limits<int64_t>::min());

  // Malformed numbers -> 22P02 (even when leading digits overflow)
  EXPECT_EQ(Value::ParseFromText(TypeId::INT4, "").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(Value::ParseFromText(TypeId::INT4, "12abc").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(Value::ParseFromText(TypeId::INT4, "999999999999abc")
                .status()
                .sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(Value::ParseFromText(TypeId::INT4, "+-5").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);

  // Boolean literals (PG style)
  for (const char* t : {"true", "TRUE", "t", "1", "yes", "on", " t "}) {
    auto r = Value::ParseFromText(TypeId::BOOLEAN, t);
    ASSERT_TRUE(r.ok()) << t;
    EXPECT_TRUE(r.value().GetBool());
  }
  for (const char* f : {"false", "FALSE", "f", "0", "no", "off", " f "}) {
    auto r = Value::ParseFromText(TypeId::BOOLEAN, f);
    ASSERT_TRUE(r.ok()) << f;
    EXPECT_FALSE(r.value().GetBool());
  }
  EXPECT_EQ(Value::ParseFromText(TypeId::BOOLEAN, "maybe").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);

  // Float8 special values and scientific notation
  auto f_inf = Value::ParseFromText(TypeId::FLOAT8, "Infinity");
  ASSERT_TRUE(f_inf.ok());
  EXPECT_TRUE(std::isinf(f_inf.value().GetFloat8()) &&
              f_inf.value().GetFloat8() > 0);
  EXPECT_EQ(f_inf.value().ToPgText(), "Infinity");

  auto f_nan = Value::ParseFromText(TypeId::FLOAT8, "NaN");
  ASSERT_TRUE(f_nan.ok());
  EXPECT_TRUE(std::isnan(f_nan.value().GetFloat8()));
  EXPECT_EQ(f_nan.value().ToPgText(), "NaN");

  EXPECT_EQ(Value::ParseFromText(TypeId::FLOAT8, "1e400").status().sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);
  EXPECT_EQ(Value::ParseFromText(TypeId::FLOAT8, "1.5xyz").status().sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);

  // Typed NULL preservation and CastTo
  auto null_text = Value::Null(TypeId::TEXT);
  EXPECT_TRUE(null_text.IsNull());
  EXPECT_EQ(null_text.Type().id, TypeId::TEXT);
  auto null_cast = null_text.CastTo({TypeId::INT8});
  ASSERT_TRUE(null_cast.ok());
  EXPECT_TRUE(null_cast.value().IsNull());
  EXPECT_EQ(null_cast.value().Type().id, TypeId::INT8);

  // Widening & narrowing casts (including 2^63 float8 -> int64 boundary)
  auto widened = Value::MakeInt4(42).CastTo({TypeId::INT8});
  ASSERT_TRUE(widened.ok());
  EXPECT_EQ(widened.value().GetInt8(), 42);

  auto to_text = Value::MakeInt4(-7).CastTo({TypeId::TEXT});
  ASSERT_TRUE(to_text.ok());
  EXPECT_EQ(to_text.value().GetText(), "-7");

  auto from_text = Value::MakeText("3.25").CastTo({TypeId::FLOAT8});
  ASSERT_TRUE(from_text.ok());
  EXPECT_DOUBLE_EQ(from_text.value().GetFloat8(), 3.25);

  auto i8_underflow =
      Value::MakeInt8(int64_t{INT32_MIN} - 1).CastTo({TypeId::INT4});
  EXPECT_EQ(i8_underflow.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // 2^63 is representable in double (approx INT64_MAX + 1) and must fail INT8 cast cleanly!
  double two_pow_63 = std::ldexp(1.0, 63);
  auto f_to_i8_overflow = Value::MakeFloat8(two_pow_63).CastTo({TypeId::INT8});
  EXPECT_FALSE(f_to_i8_overflow.ok());
  EXPECT_EQ(f_to_i8_overflow.status().sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);

  auto f_nan_to_i4 = Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())
                         .CastTo({TypeId::INT4});
  EXPECT_EQ(f_nan_to_i4.status().sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
}

TEST(CommonTest, DbConfigDefaults) {
  DbConfig cfg;
  EXPECT_EQ(cfg.data_dir, "./rocksql_data");
  EXPECT_TRUE(cfg.sync_wal);
  EXPECT_EQ(cfg.host, "127.0.0.1");
  EXPECT_EQ(cfg.port, 7654);
  EXPECT_EQ(cfg.io_threads, 0u);
  EXPECT_TRUE(cfg.unix_socket_dir.empty());
  EXPECT_EQ(cfg.statement_timeout_ms, 0u);
  EXPECT_EQ(cfg.idle_in_transaction_timeout_ms, 0u);
  EXPECT_EQ(cfg.lock_timeout_ms, 0u);
}

TEST(TextUtilsTest, LikeAndUtf8) {
  // Verify UTF-8 lead-byte length decoding across 1..4 byte code points and
  // truncated trailing bytes.
  EXPECT_EQ(text_utils::Utf8CharLen("a", 0), 1u);
  EXPECT_EQ(text_utils::Utf8CharLen("\xC3\xA9", 0), 2u);          // 'é'
  EXPECT_EQ(text_utils::Utf8CharLen("\xE4\xB8\xAD", 0), 3u);      // '中'
  EXPECT_EQ(text_utils::Utf8CharLen("\xF0\x9F\x98\x80", 0), 4u);  // '😀'
  EXPECT_EQ(text_utils::Utf8CharLen("\xE4\xB8", 0), 1u);          // truncated

  // Verify SQL LIKE / ILIKE wildcards (`%`, `_` as one UTF-8 char) and `\` escapes.
  EXPECT_TRUE(text_utils::MatchLike("hello world", "hello%", false));
  EXPECT_FALSE(text_utils::MatchLike("Hello World", "hello%", false));
  EXPECT_TRUE(text_utils::MatchLike("Hello World", "hello%", true));
  EXPECT_TRUE(text_utils::MatchLike("\xE4\xB8\xAD\xE6\x96\x87", "__", false));
  EXPECT_FALSE(text_utils::MatchLike("\xE4\xB8\xAD\xE6\x96\x87", "_", false));
  EXPECT_TRUE(text_utils::MatchLike("100%", "100\\%", false));
  EXPECT_FALSE(text_utils::MatchLike("1000", "100\\%", false));
}

TEST(TextUtilsTest, PosixRegex) {
  bool matched = false;

  ASSERT_TRUE(
      text_utils::EvalPosixRegex("abc123", "[0-9]+", false, false, &matched)
          .ok());
  EXPECT_TRUE(matched);

  ASSERT_TRUE(
      text_utils::EvalPosixRegex("abc123", "[0-9]+", false, true, &matched)
          .ok());
  EXPECT_FALSE(matched);

  ASSERT_TRUE(
      text_utils::EvalPosixRegex("Hello", "^hello$", true, false, &matched)
          .ok());
  EXPECT_TRUE(matched);

  Status bad =
      text_utils::EvalPosixRegex("abc", "[unclosed", false, false, &matched);
  EXPECT_FALSE(bad.ok());
  EXPECT_EQ(bad.sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);
}

TEST(TextUtilsTest, PgArrayTextRoundTrip) {
  std::vector<std::optional<std::string>> elems;
  bool braced = false;

  text_utils::ParsePgArrayText(R"({a,"b,c",NULL,"d\"e"})", &elems, &braced);
  EXPECT_TRUE(braced);
  ASSERT_EQ(elems.size(), 4u);
  EXPECT_EQ(elems[0], "a");
  EXPECT_EQ(elems[1], "b,c");
  EXPECT_FALSE(elems[2].has_value());
  EXPECT_EQ(elems[3], R"(d"e)");

  text_utils::ParsePgArrayText("{}", &elems, &braced);
  EXPECT_TRUE(braced);
  EXPECT_TRUE(elems.empty());

  text_utils::ParsePgArrayText("1 2 3", &elems, &braced);
  EXPECT_FALSE(braced);
  ASSERT_EQ(elems.size(), 3u);
  EXPECT_EQ(elems[0], "1");
  EXPECT_EQ(elems[1], "2");
  EXPECT_EQ(elems[2], "3");

  // Verify quoting rules for empty strings, literal "null", commas, spaces,
  // quotes, and backslashes.
  std::string out;
  text_utils::FormatPgArrayElement("", &out);
  EXPECT_EQ(out, "\"\"");

  out.clear();
  text_utils::FormatPgArrayElement("null", &out);
  EXPECT_EQ(out, "\"null\"");

  out.clear();
  text_utils::FormatPgArrayElement("plain", &out);
  EXPECT_EQ(out, "plain");

  out.clear();
  text_utils::FormatPgArrayElement("a, b", &out);
  EXPECT_EQ(out, "\"a, b\"");

  out.clear();
  text_utils::FormatPgArrayElement(R"(x"y\z)", &out);
  EXPECT_EQ(out, R"("x\"y\\z")");
}
