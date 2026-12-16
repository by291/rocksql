// =============================================================================
// tests/unit/jsonpath_test.cpp — SQL/JSON Path Unit Tests
// =============================================================================
//
// Exercises Stage 3 Tier-1/Tier-2 building blocks:
//   - SQL/JSON SQLSTATE codes (`22030`..`2203G`)
//   - RE2-backed `CompiledPosixRegex::CompileJsonPathRegex` flags (`i/m/s/q/x`)
//   - Shared PG datetime template parser & ISO auto-recognition (`datetime_fmt`)
//   - SQL/JSON Path lexer, parser, canonical formatter, zero-DOM evaluator, and
//     sound GIN/CBO extractor (expanded in Tasks 2 & 3).
// =============================================================================

#include <gtest/gtest.h>

#include <string>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/datetime_format.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/timezone.hpp"

namespace rocksql {
namespace {

TEST(JsonPathFoundationTest, SqlJsonSqlStateCodesMatchPostgresAppendixA) {
  EXPECT_EQ(SqlStateCode(SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE), "22030");
  EXPECT_EQ(
      SqlStateCode(SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION),
      "22031");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_JSON_TEXT), "22032");
  EXPECT_EQ(SqlStateCode(SqlState::INVALID_SQL_JSON_SUBSCRIPT), "22033");
  EXPECT_EQ(SqlStateCode(SqlState::MORE_THAN_ONE_SQL_JSON_ITEM), "22034");
  EXPECT_EQ(SqlStateCode(SqlState::NO_SQL_JSON_ITEM), "22035");
  EXPECT_EQ(SqlStateCode(SqlState::NON_NUMERIC_SQL_JSON_ITEM), "22036");
  EXPECT_EQ(SqlStateCode(SqlState::NON_UNIQUE_KEYS_IN_A_JSON_OBJECT), "22037");
  EXPECT_EQ(SqlStateCode(SqlState::SINGLETON_SQL_JSON_ITEM_REQUIRED), "22038");
  EXPECT_EQ(SqlStateCode(SqlState::SQL_JSON_ARRAY_NOT_FOUND), "22039");
  EXPECT_EQ(SqlStateCode(SqlState::SQL_JSON_MEMBER_NOT_FOUND), "2203A");
  EXPECT_EQ(SqlStateCode(SqlState::SQL_JSON_NUMBER_NOT_FOUND), "2203B");
  EXPECT_EQ(SqlStateCode(SqlState::SQL_JSON_OBJECT_NOT_FOUND), "2203C");
  EXPECT_EQ(SqlStateCode(SqlState::TOO_MANY_JSON_ARRAY_ELEMENTS), "2203D");
  EXPECT_EQ(SqlStateCode(SqlState::TOO_MANY_JSON_OBJECT_MEMBERS), "2203E");
  EXPECT_EQ(SqlStateCode(SqlState::SQL_JSON_SCALAR_REQUIRED), "2203F");
  EXPECT_EQ(SqlStateCode(SqlState::SQL_JSON_ITEM_CANNOT_BE_CAST_TO_TARGET_TYPE),
            "2203G");
}

TEST(JsonPathFoundationTest, CompileJsonPathRegexSupportsAllSqlJsonFlags) {
  using text_utils::CompiledPosixRegex;

  // Default (no flags): `\d` works, case-sensitive, `.` does NOT match `\n`.
  auto r_def =
      CompiledPosixRegex::CompileJsonPathRegex("^a.\\d+$",
                                               text_utils::kJsonPathRegexNone);
  ASSERT_TRUE(r_def.ok()) << r_def.status().message();
  EXPECT_TRUE(r_def.value().PartialMatch("ax42"));
  EXPECT_FALSE(r_def.value().PartialMatch("AX42"));
  EXPECT_FALSE(r_def.value().PartialMatch("a\n42"));

  // Flag `i` (case-insensitive) + `s` (dot matches newline).
  auto r_is = CompiledPosixRegex::CompileJsonPathRegex(
      "^a.\\d+$", text_utils::kJsonPathRegexI | text_utils::kJsonPathRegexS);
  ASSERT_TRUE(r_is.ok());
  EXPECT_TRUE(r_is.value().PartialMatch("A\n99"));

  // Flag `m` (multiline `^`/`$`).
  auto r_m = CompiledPosixRegex::CompileJsonPathRegex(
      "^bar$", text_utils::kJsonPathRegexM);
  ASSERT_TRUE(r_m.ok());
  EXPECT_TRUE(r_m.value().PartialMatch("foo\nbar\nbaz"));

  // Flag `q` (literal substring; metacharacters ignored).
  auto r_q = CompiledPosixRegex::CompileJsonPathRegex(
      "[a-z]+(1)", text_utils::kJsonPathRegexQ);
  ASSERT_TRUE(r_q.ok());
  EXPECT_TRUE(r_q.value().PartialMatch("xx[a-z]+(1)yy"));
  EXPECT_FALSE(r_q.value().PartialMatch("abc1"));

  // Flag `x` (free-spacing strips whitespace & `#` comments outside `[...]`).
  auto r_x = CompiledPosixRegex::CompileJsonPathRegex(
      "foo # comment\n [ ] bar", text_utils::kJsonPathRegexX);
  ASSERT_TRUE(r_x.ok());
  EXPECT_TRUE(r_x.value().PartialMatch("foo bar"));
  EXPECT_FALSE(r_x.value().PartialMatch("foobar"));

  // Invalid regex syntax returns SQLSTATE 2201B.
  auto r_bad = CompiledPosixRegex::CompileJsonPathRegex(
      "([unclosed", text_utils::kJsonPathRegexNone);
  ASSERT_FALSE(r_bad.ok());
  EXPECT_EQ(r_bad.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);
}

TEST(JsonPathFoundationTest, DatetimeAutoIsoTemplatesAndTimezoneGuards) {
  // Auto ISO detection across all 5 SQL/JSON temporal kinds.
  auto d = datetime_fmt::ParseAutoIsoDatetime("2026-03-15");
  ASSERT_TRUE(d.ok());
  EXPECT_EQ(d.value().kind, datetime_fmt::JsonPathDatetimeKind::DATE);
  EXPECT_EQ(datetime_fmt::FormatJsonPathDatetimeIso(d.value()), "2026-03-15");

  auto ts = datetime_fmt::ParseAutoIsoDatetime("2026-03-15T10:30:00");
  ASSERT_TRUE(ts.ok());
  EXPECT_EQ(ts.value().kind, datetime_fmt::JsonPathDatetimeKind::TIMESTAMP);

  auto tstz = datetime_fmt::ParseAutoIsoDatetime("2026-03-15T10:30:00+08:00");
  ASSERT_TRUE(tstz.ok());
  EXPECT_EQ(tstz.value().kind, datetime_fmt::JsonPathDatetimeKind::TIMESTAMPTZ);

  auto tm = datetime_fmt::ParseAutoIsoDatetime("14:05:09.5");
  ASSERT_TRUE(tm.ok());
  EXPECT_EQ(tm.value().kind, datetime_fmt::JsonPathDatetimeKind::TIME);
  EXPECT_EQ(datetime_fmt::FormatJsonPathDatetimeIso(tm.value()), "14:05:09.5");

  auto tmtz = datetime_fmt::ParseAutoIsoDatetime("14:05:09+02:00");
  ASSERT_TRUE(tmtz.ok());
  EXPECT_EQ(tmtz.value().kind, datetime_fmt::JsonPathDatetimeKind::TIMETZ);

  // Template parsing (`YYYY/MON/DD HH12:MI:SS PM TZH:TZM`).
  auto tmpl =
      datetime_fmt::ParseDatetimeTemplate("YYYY/MON/DD HH12:MI:SS PM TZH:TZM");
  ASSERT_TRUE(tmpl.ok()) << tmpl.status().message();
  auto parsed = datetime_fmt::ParseDatetimeWithTemplate(
      "2026/Mar/15 02:30:00 PM +08:00", tmpl.value());
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  EXPECT_EQ(parsed.value().kind,
            datetime_fmt::JsonPathDatetimeKind::TIMESTAMPTZ);
  EXPECT_EQ(datetime_fmt::FormatJsonPathDatetimeIso(parsed.value()),
            "2026-03-15T06:30:00+00:00");

  // Immutable (`use_tz = false`) rejects `TIMESTAMP` vs `TIMESTAMPTZ` (`22023`),
  // while `use_tz = true` succeeds under UTC vs +08:00.
  auto cmp_no_tz =
      datetime_fmt::CompareJsonPathDatetimes(ts.value(), tstz.value(), false,
                                             nullptr);
  ASSERT_FALSE(cmp_no_tz.ok());
  EXPECT_EQ(cmp_no_tz.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  auto tz_plus8 = TimeZoneSpec::MakeFixed("+08:00", 8 * 3600);
  auto cmp_tz = datetime_fmt::CompareJsonPathDatetimes(ts.value(), tstz.value(),
                                                       true, tz_plus8.get());
  ASSERT_TRUE(cmp_tz.ok());
  ASSERT_TRUE(cmp_tz.value().has_value());
  EXPECT_EQ(*cmp_tz.value(), 0);

  // `DATE` vs `TIME` is fundamentally incomparable (`std::nullopt` -> UNKNOWN).
  auto cmp_incomp =
      datetime_fmt::CompareJsonPathDatetimes(d.value(), tm.value(), true,
                                             tz_plus8.get());
  ASSERT_TRUE(cmp_incomp.ok());
  EXPECT_FALSE(cmp_incomp.value().has_value());
}

TEST(JsonPathParserTest, CanonicalRoundTripAndFullPg17Syntax) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"$", "$"},
      {"lax $.a.b", "$.a.b"},
      {"strict $.a.\"has space\"[*].c", "strict $.a.\"has space\"[*].c"},
      {"$.items[0, 1 to last - 1]", "$.items[0,1 to last - 1]"},
      {"$.**.id", "$.**.id"},
      {"$.**{1 to 3}.name", "$.**{1 to 3}.name"},
      {"$.**{2 to last}.x", "$.**{2 to last}.x"},
      {"$.items ? (@.price > 10 && @.name like_regex \"^foo\" flag \"i\")",
       "$.items?(@.price > 10 && @.name like_regex \"^foo\" flag \"i\")"},
      {"$.a ? (exists(@.b) && (@.c == 1) is unknown)",
       "$.a?(exists (@.b) && (@.c == 1) is unknown)"},
      {"$.v.decimal(10, 2)", "$.v.decimal(10,2)"},
      {"$.ts.datetime(\"YYYY-MM-DD\")", "$.ts.datetime(\"YYYY-MM-DD\")"},
      {"0x1_0 + 0b1010 + 0o12 + 1_000", "16 + 10 + 10 + 1000"},
      {"$var + $\"my var\"", "$var + $\"my var\""},
      {"$.a.type().string().boolean().integer().bigint().number().double()"
       ".ceiling().floor().abs().size().keyvalue()",
       "$.a.type().string().boolean().integer().bigint().number().double()"
       ".ceiling().floor().abs().size().keyvalue()"},
      {"$.name starts with \"pre\" || !($.x == null)",
       "$.name starts with \"pre\" || !($.x == null)"},
  };

  for (const auto& [input, expected] : cases) {
    auto res = jsonpath::ParseAndCanonicalizeJsonPath(input);
    ASSERT_TRUE(res.ok()) << "input=" << input
                          << " err=" << res.status().message();
    EXPECT_EQ(res.value(), expected) << "input=" << input;
    // Round-trip canonical output through parser again!
    auto rt = jsonpath::ParseAndCanonicalizeJsonPath(res.value());
    ASSERT_TRUE(rt.ok());
    EXPECT_EQ(rt.value(), res.value());
  }
}

TEST(JsonPathParserTest, RejectsInvalidSyntaxFlagsEscapesAndDepth) {
  // `@` outside filter -> 42601.
  auto bad_at = jsonpath::ParseJsonPath("@.a");
  ASSERT_FALSE(bad_at.ok());
  EXPECT_EQ(bad_at.status().sql_state(), SqlState::SYNTAX_ERROR);

  // `last` outside array subscript -> 42601.
  auto bad_last = jsonpath::ParseJsonPath("$.a + last");
  ASSERT_FALSE(bad_last.ok());
  EXPECT_EQ(bad_last.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Unknown `like_regex` flag -> 22023.
  auto bad_flag = jsonpath::ParseJsonPath("$ ? (@ like_regex \"a\" flag \"z\")");
  ASSERT_FALSE(bad_flag.ok());
  EXPECT_EQ(bad_flag.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Invalid regex syntax -> 2201B.
  auto bad_re = jsonpath::ParseJsonPath("$ ? (@ like_regex \"([bad\")");
  ASSERT_FALSE(bad_re.ok());
  EXPECT_EQ(bad_re.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);

  // Invalid `.datetime("")` template -> 22031.
  auto bad_dt = jsonpath::ParseJsonPath("$.d.datetime(\"\")");
  ASSERT_FALSE(bad_dt.ok());
  EXPECT_EQ(bad_dt.status().sql_state(),
            SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION);

  // `\u0000` -> 22P05.
  auto bad_nul = jsonpath::ParseJsonPath("\"\\u0000\"");
  ASSERT_FALSE(bad_nul.ok());
  EXPECT_EQ(bad_nul.status().sql_state(), SqlState::UNTRANSLATABLE_CHARACTER);

  // Excessive parenthesis nesting > 256 -> 54000.
  std::string deep(300, '(');
  deep += "1";
  deep += std::string(300, ')');
  auto bad_depth = jsonpath::ParseJsonPath(deep);
  ASSERT_FALSE(bad_depth.ok());
  EXPECT_EQ(bad_depth.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);
}

}  // namespace
}  // namespace rocksql
