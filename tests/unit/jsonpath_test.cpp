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
#include "common/types/jsonb_gin.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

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

namespace {

std::string ParseJsonbOrDie(std::string_view text) {
  auto res = jsonb::ParseTextToBinary(text);
  EXPECT_TRUE(res.ok()) << text << ": " << res.status().message();
  return res.ok() ? std::move(res).value() : std::string{};
}

std::string FormatItemsArray(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += jsonb::FormatBinaryToText(items[i]);
  }
  out += "]";
  return out;
}

// Evaluates a `GinQueryNode` in-memory against a document's sorted `gin_keys`
// (used to exhaustively verify zero false negatives in GIN pushdown).
bool GinPlanMatchesKeys(const jsonb::GinQueryNode& node,
                        const std::vector<std::string>& keys) {
  switch (node.kind) {
    case jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED:
      return true;
    case jsonb::GinQueryNodeKind::EMPTY_MATCH:
      return false;
    case jsonb::GinQueryNodeKind::TERM:
      return std::binary_search(keys.begin(), keys.end(), node.key);
    case jsonb::GinQueryNodeKind::AND:
      for (const auto& ch : node.children) {
        if (!GinPlanMatchesKeys(ch, keys)) {
          return false;
        }
      }
      return true;
    case jsonb::GinQueryNodeKind::OR:
      for (const auto& ch : node.children) {
        if (GinPlanMatchesKeys(ch, keys)) {
          return true;
        }
      }
      return false;
  }
  return true;
}

}  // namespace

TEST(JsonPathEvalTest, LaxVsStrictNull3VlMethodsArithmeticAndDatetime) {
  const std::string doc = ParseJsonbOrDie(
      R"({"a": 10, "b": "hello", "n": null, "arr": [1, 2, 3, 4],
          "items": [{"sku": "A1", "price": 12.5, "tags": ["gin", "sql"]},
                    {"sku": "B2", "price": 5, "tags": ["fts"]}],
          "ts": "2026-03-15T10:30:00",
          "tstz": "2026-03-15T10:30:00+08:00"})");

  jsonpath::JsonPathEvalOptions opts;

  // 1. Exact PG `compareItems` 3VL matrix for JSON `null` & cross-type items.
  auto eval_match = [&](std::string_view p, const std::string& d = "")
      -> Result<std::optional<bool>> {
    auto cp = jsonpath::ParseJsonPath(p);
    EXPECT_TRUE(cp.ok()) << p << ": " << cp.status().message();
    return jsonpath::EvalJsonPathMatch(d.empty() ? doc : d, *cp.value(), opts);
  };

  EXPECT_EQ(eval_match("$.n == null").value(), std::optional<bool>(true));
  EXPECT_EQ(eval_match("$.n != null").value(), std::optional<bool>(false));
  EXPECT_EQ(eval_match("$.n == 1").value(), std::optional<bool>(false));
  EXPECT_EQ(eval_match("$.n != 1").value(), std::optional<bool>(true));
  EXPECT_EQ(eval_match("$.n < 1").value(), std::nullopt);
  EXPECT_EQ(eval_match("($.n < 1) is unknown").value(),
            std::optional<bool>(true));
  EXPECT_EQ(eval_match("\"10\" == 10").value(), std::nullopt);
  EXPECT_EQ(eval_match("\"10\" != 10").value(), std::nullopt);
  // `lax` auto-unwraps arrays in comparisons (`[10, 20, 30]` -> `10 == 10` -> true),
  // while `strict` array-vs-array and any object-vs-object return UNKNOWN.
  EXPECT_EQ(eval_match("$.arr == $.arr").value(), std::optional<bool>(true));
  EXPECT_EQ(eval_match("strict $.arr == $.arr").value(), std::nullopt);
  EXPECT_EQ(eval_match("$ == $").value(), std::nullopt);
  EXPECT_EQ(eval_match("1 == 1.0").value(), std::optional<bool>(true));

  // 2. `lax` vs `strict` structural errors.
  {
    auto cp_lax = jsonpath::ParseJsonPath("$.missing");
    ASSERT_TRUE(cp_lax.ok());
    auto res = jsonpath::EvalJsonPathQueryCore(doc, *cp_lax.value(), opts);
    EXPECT_EQ(res.outcome, jsonpath::JsonPathOutcome::EMPTY);

    auto cp_strict = jsonpath::ParseJsonPath("strict $.missing");
    ASSERT_TRUE(cp_strict.ok());
    auto res_s = jsonpath::EvalJsonPathQueryCore(doc, *cp_strict.value(), opts);
    EXPECT_EQ(res_s.outcome, jsonpath::JsonPathOutcome::ERROR);
    EXPECT_EQ(res_s.error_status.sql_state(),
              SqlState::SQL_JSON_MEMBER_NOT_FOUND);

    // Same strict path with `silent = true` suppresses error -> EMPTY.
    jsonpath::JsonPathEvalOptions silent_opts = opts;
    silent_opts.silent = true;
    auto res_sil =
        jsonpath::EvalJsonPathQueryCore(doc, *cp_strict.value(), silent_opts);
    EXPECT_EQ(res_sil.outcome, jsonpath::JsonPathOutcome::EMPTY);
  }

  // 3. Array slices with `last`, `.**{m to n}`, filters, `like_regex`, `starts with`.
  {
    auto cp = jsonpath::ParseJsonPath("$.arr[1 to last - 1]");
    ASSERT_TRUE(cp.ok());
    auto res = jsonpath::EvalJsonPathQueryCore(doc, *cp.value(), opts);
    ASSERT_EQ(res.outcome, jsonpath::JsonPathOutcome::FOUND);
    EXPECT_EQ(FormatItemsArray(res.items_jsonb), "[2, 3]");
  }
  {
    auto cp = jsonpath::ParseJsonPath(
        "$.items[*] ? (@.price > 10 && @.sku like_regex \"^a\" flag \"i\" && "
        "@.tags == \"gin\").sku");
    ASSERT_TRUE(cp.ok());
    auto res = jsonpath::EvalJsonPathQueryCore(doc, *cp.value(), opts);
    ASSERT_EQ(res.outcome, jsonpath::JsonPathOutcome::FOUND);
    EXPECT_EQ(FormatItemsArray(res.items_jsonb), "[\"A1\"]");
  }
  {
    auto cp = jsonpath::ParseJsonPath("$.b starts with \"hel\"");
    ASSERT_TRUE(cp.ok());
    auto r = jsonpath::EvalJsonPathMatch(doc, *cp.value(), opts);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r.value(), std::optional<bool>(true));
  }

  // 4. Arithmetic & all PG 16/17 item methods.
  {
    auto cp = jsonpath::ParseJsonPath("($.a + 5) * 2 - 3");
    ASSERT_TRUE(cp.ok());
    auto f = jsonpath::EvalJsonPathQueryFirst(doc, *cp.value(), opts);
    ASSERT_TRUE(f.ok() && f.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*f.value()), "27");
  }
  {
    auto cp = jsonpath::ParseJsonPath(
        "$.items[0].price.ceiling()");
    ASSERT_TRUE(cp.ok());
    auto f = jsonpath::EvalJsonPathQueryFirst(doc, *cp.value(), opts);
    ASSERT_TRUE(f.ok() && f.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*f.value()), "13");
  }
  {
    auto cp = jsonpath::ParseJsonPath("$.arr.size()");
    ASSERT_TRUE(cp.ok());
    auto f = jsonpath::EvalJsonPathQueryFirst(doc, *cp.value(), opts);
    ASSERT_TRUE(f.ok() && f.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*f.value()), "4");
  }
  {
    const std::string kv_doc = ParseJsonbOrDie(R"({"x": 1, "y": 2})");
    auto cp = jsonpath::ParseJsonPath("$.keyvalue().key");
    ASSERT_TRUE(cp.ok());
    auto res = jsonpath::EvalJsonPathQueryCore(kv_doc, *cp.value(), opts);
    ASSERT_EQ(res.outcome, jsonpath::JsonPathOutcome::FOUND);
    EXPECT_EQ(FormatItemsArray(res.items_jsonb), "[\"x\", \"y\"]");
  }
  {
    auto cp = jsonpath::ParseJsonPath("\"42.567\".decimal(5, 2)");
    ASSERT_TRUE(cp.ok());
    auto f = jsonpath::EvalJsonPathQueryFirst(doc, *cp.value(), opts);
    ASSERT_TRUE(f.ok() && f.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*f.value()), "42.57");
  }

  // 5. `.datetime()` TZ immutability boundary (`use_tz = false` -> 22023).
  {
    auto cp = jsonpath::ParseJsonPath("$.ts.datetime() == $.tstz.datetime()");
    ASSERT_TRUE(cp.ok());
    auto no_tz = jsonpath::EvalJsonPathMatch(doc, *cp.value(), opts);
    ASSERT_FALSE(no_tz.ok());
    EXPECT_EQ(no_tz.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto tz_plus8 = TimeZoneSpec::MakeFixed("+08:00", 8 * 3600);
    jsonpath::JsonPathEvalOptions tz_opts = opts;
    tz_opts.use_tz = true;
    tz_opts.tz = tz_plus8.get();
    auto with_tz = jsonpath::EvalJsonPathMatch(doc, *cp.value(), tz_opts);
    ASSERT_TRUE(with_tz.ok());
    EXPECT_EQ(with_tz.value(), std::optional<bool>(true));
  }
}

TEST(JsonPathGinTest, ZeroFalseNegativesAndSilentErrorParityMatrix) {
  const std::vector<std::string> docs_text = {
      R"({})",
      R"([])",
      R"("x")",
      R"({"a": "x"})",
      R"({"a": ["x", "y"]})",
      R"({"a": [{"b": 1.0}, {"b": 2}]})",
      R"({"tier": "vip", "active": true, "n": null, "items": [{"sku": "ABC", "qty": 5}]})",
      R"({"tier": "std", "active": false, "tags": ["gin", "fts"]})",
      R"({"nested": {"deep": {"k": 1e0}}})",
  };

  const std::string vars_bin = ParseJsonbOrDie(R"({"target_sku": "ABC"})");

  struct QueryCase {
    std::string path;
    bool is_match;
    bool silent;
    bool use_vars;
    bool expect_prunable_ops;
    bool expect_prunable_path;
  };

  const std::vector<QueryCase> queries = {
      {"$.a ? (@ == \"x\")", false, true, false, true, true},
      {"$.a ? (@ == \"x\")", false, false, false, true, true},
      {"strict $.a ? (@ == \"x\")", false, true, false, true, true},
      // `strict` with `silent = false` MUST NOT prune (error parity!).
      {"strict $.a ? (@ == \"x\")", false, false, false, false, false},
      {"$.tier == \"vip\" && $.active == true", true, true, false, true, true},
      {"$.tier == \"vip\" && $.active == true", true, false, false, true, true},
      // Predicate root under `@?` (`is_match = false`) MUST NOT prune!
      {"$.tier == \"vip\"", false, true, false, false, false},
      // Non-predicate root under `jsonb_path_match(..., silent=false)` MUST NOT prune!
      {"$.active", true, false, false, false, false},
      {"$.items[*] ? (@.sku == $target_sku && @.qty > 0)", false, true, true,
       true, true},
      {"$.tags[*] ? (@ == \"gin\" || @ == \"fts\")", false, true, false, true,
       true},
      {"$.a[*].b ? (@ == 1)", false, true, false, true, true},
      {"$.n == null", true, true, false, true, true},
      {"$.**.k ? (@ == 1)", false, true, false, true, false},
  };

  for (const QueryCase& qc : queries) {
    auto cp = jsonpath::ParseJsonPath(qc.path);
    ASSERT_TRUE(cp.ok()) << qc.path;
    const std::optional<std::string_view> v_opt =
        qc.use_vars ? std::optional<std::string_view>(vars_bin)
                    : std::optional<std::string_view>(std::string_view{});

    const auto plan_ops = jsonpath::ExtractJsonPathGinQueryPlan(
        GinOpClassKind::JSONB_OPS, qc.is_match, *cp.value(), v_opt, qc.silent);
    const auto plan_path = jsonpath::ExtractJsonPathGinQueryPlan(
        GinOpClassKind::JSONB_PATH_OPS, qc.is_match, *cp.value(), v_opt,
        qc.silent);

    EXPECT_EQ(plan_ops.kind != jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED,
              qc.expect_prunable_ops)
        << "jsonb_ops pruning mismatch for: " << qc.path
        << " silent=" << qc.silent << " is_match=" << qc.is_match;
    EXPECT_EQ(plan_path.kind != jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED,
              qc.expect_prunable_path)
        << "jsonb_path_ops pruning mismatch for: " << qc.path
        << " silent=" << qc.silent << " is_match=" << qc.is_match;

    // Verify ZERO false negatives across every document for BOTH opclasses!
    jsonpath::JsonPathEvalOptions ev_opts;
    ev_opts.silent = qc.silent;
    if (qc.use_vars) {
      ev_opts.vars_jsonb = vars_bin;
    }

    for (const std::string& dtxt : docs_text) {
      const std::string dbin = ParseJsonbOrDie(dtxt);
      bool matched = false;
      bool errored = false;
      if (qc.is_match) {
        auto r = jsonpath::EvalJsonPathMatch(dbin, *cp.value(), ev_opts);
        if (!r.ok()) {
          errored = true;
        } else {
          matched = r.value().has_value() && *r.value();
        }
      } else {
        auto r = jsonpath::EvalJsonPathExists(dbin, *cp.value(), ev_opts);
        if (!r.ok()) {
          errored = true;
        } else {
          matched = r.value();
        }
      }

      if (matched || errored) {
        std::vector<std::string> ops_keys;
        std::vector<std::string> path_keys;
        jsonb::ExtractGinKeys(GinOpClassKind::JSONB_OPS, dbin, &ops_keys);
        jsonb::ExtractGinKeys(GinOpClassKind::JSONB_PATH_OPS, dbin, &path_keys);
        EXPECT_TRUE(GinPlanMatchesKeys(plan_ops, ops_keys))
            << "FALSE NEGATIVE (or missed error) in jsonb_ops! path=" << qc.path
            << " doc=" << dtxt;
        EXPECT_TRUE(GinPlanMatchesKeys(plan_path, path_keys))
            << "FALSE NEGATIVE (or missed error) in jsonb_path_ops! path="
            << qc.path << " doc=" << dtxt;
      }
    }
  }
}

TEST(JsonPathTypeTest, OidSizeRecursiveOrderabilityCastsAndVectorRoundTrip) {
  static_assert(sizeof(LogicalType) == 24,
                "LogicalType must remain 24 bytes after adding JSONPATH");

  const LogicalType jp{TypeId::JSONPATH};
  const LogicalType jp_arr = LogicalType::Array(jp);
  const LogicalType jp_struct = LogicalType::Struct(
      {StructField{"id", LogicalType{TypeId::INT4}}, StructField{"p", jp}});
  const LogicalType nested_arr = LogicalType::Array(jp_struct);
  const LogicalType int_struct = LogicalType::Struct(
      {StructField{"id", LogicalType{TypeId::INT4}},
       StructField{"name", LogicalType{TypeId::TEXT}}});

  EXPECT_EQ(jp.PgOid(), 4072u);
  EXPECT_EQ(jp_arr.PgOid(), 4073u);
  EXPECT_EQ(LogicalType::FromPgOid(4072u), jp);
  EXPECT_EQ(LogicalType::FromPgOid(4073u), jp_arr);
  EXPECT_EQ(jp.Name(), "JSONPATH");
  EXPECT_TRUE(jp.IsVarLenBytes());
  EXPECT_TRUE(jp.UsesCompactSlot());

  // Recursive non-orderable / non-hashable invariants.
  EXPECT_FALSE(jp.IsOrderable());
  EXPECT_FALSE(jp.IsHashable());
  EXPECT_FALSE(jp_arr.IsOrderable());
  EXPECT_FALSE(jp_arr.IsHashable());
  EXPECT_FALSE(jp_struct.IsOrderable());
  EXPECT_FALSE(jp_struct.IsHashable());
  EXPECT_FALSE(nested_arr.IsOrderable());
  EXPECT_FALSE(nested_arr.IsHashable());
  EXPECT_TRUE(int_struct.IsOrderable());
  EXPECT_TRUE(int_struct.IsHashable());
  EXPECT_TRUE(LogicalType{TypeId::JSONB}.IsOrderable());
  EXPECT_TRUE(LogicalType::Vector(3).IsOrderable());

  // Value text I/O canonicalization and cast guards.
  auto parsed = Value::ParseFromText(jp, "lax $.a.b ? (@ > 1)");
  ASSERT_TRUE(parsed.ok()) << parsed.status().message();
  EXPECT_EQ(parsed.value().ToPgText(), "$.a.b?(@ > 1)");

  auto bad = Value::ParseFromText(jp, "$.");
  EXPECT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::SYNTAX_ERROR);

  auto to_txt = parsed.value().CastTo(LogicalType{TypeId::TEXT});
  ASSERT_TRUE(to_txt.ok());
  EXPECT_EQ(to_txt.value().GetText(), "$.a.b?(@ > 1)");

  auto back = to_txt.value().CastTo(jp);
  ASSERT_TRUE(back.ok());
  EXPECT_EQ(back.value().GetJsonpath(), "$.a.b?(@ > 1)");

  EXPECT_FALSE(parsed.value().CastTo(LogicalType{TypeId::JSONB}).ok());
  EXPECT_FALSE(parsed.value().CastTo(LogicalType{TypeId::INT4}).ok());
  EXPECT_FALSE(Value::MakeInt4(1).CastTo(jp).ok());
}

TEST(JsonPathReviewHardeningTest,
     StopEarlyUafParserLimitsArithmeticDatetimeAndGinParity) {
  // C1: `stop_early` must never leak into non-leaf steps (`$[*].b`, etc.).
  {
    const std::string d = ParseJsonbOrDie(R"([{"k": 1}, {"k": 2, "b": 99}])");
    const std::string nested = ParseJsonbOrDie(R"({"x": {"a": 1}, "y": {"z": {"b": 42}}})");
    jsonpath::JsonPathEvalOptions opts;

    for (std::string_view p : {"$[*].b", "$[0, 1].b", "$.**.b"}) {
      auto cp = jsonpath::ParseJsonPath(p);
      ASSERT_TRUE(cp.ok()) << p;
      auto ex = jsonpath::EvalJsonPathExists(d, *cp.value(), opts);
      ASSERT_TRUE(ex.ok()) << p;
      EXPECT_TRUE(ex.value()) << p;
      auto first = jsonpath::EvalJsonPathQueryFirst(d, *cp.value(), opts);
      ASSERT_TRUE(first.ok()) << p;
      ASSERT_TRUE(first.value().has_value()) << p;
      EXPECT_EQ(jsonb::FormatBinaryToText(*first.value()), "99") << p;
    }

    auto cp_star = jsonpath::ParseJsonPath("$.*.*.b");
    ASSERT_TRUE(cp_star.ok());
    auto ex_star = jsonpath::EvalJsonPathExists(nested, *cp_star.value(), opts);
    ASSERT_TRUE(ex_star.ok());
    EXPECT_TRUE(ex_star.value());
    auto first_star =
        jsonpath::EvalJsonPathQueryFirst(nested, *cp_star.value(), opts);
    ASSERT_TRUE(first_star.ok());
    ASSERT_TRUE(first_star.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*first_star.value()), "42");
  }

  // C2: Recursive `UnwrapArrayIfLax` over `OWNED` `.keyvalue()` output must
  // never dangle (`SLICE` into freed temporary `OWNED` buffer).
  {
    const std::string d = ParseJsonbOrDie(R"({"a": [[{"b": {"c": 1}}]]})");
    auto cp = jsonpath::ParseJsonPath("lax $.keyvalue().value.b");
    ASSERT_TRUE(cp.ok());
    auto q = jsonpath::EvalJsonPathQueryCore(d, *cp.value(), {});
    ASSERT_EQ(q.outcome, jsonpath::JsonPathOutcome::FOUND);
    ASSERT_EQ(q.items_jsonb.size(), 1u);
    EXPECT_EQ(jsonb::FormatBinaryToText(q.items_jsonb[0]), R"({"c": 1})");
  }

  // C3 & I1.1: `strict $.a[*] ? (@ == "x")` must NOT false-negative under
  // `jsonb_ops`, and missing `$var` must force `FULL_SCAN_REQUIRED` even when
  // `silent = true`.
  {
    const std::string d = ParseJsonbOrDie(R"({"a": ["x"]})");
    std::vector<std::string> ops_keys;
    jsonb::ExtractGinKeys(GinOpClassKind::JSONB_OPS, d, &ops_keys);

    for (std::string_view p :
         {R"(strict $.a[*] ? (@ == "x"))", R"(strict $.a[0] ? (@ == "x"))"}) {
      auto cp = jsonpath::ParseJsonPath(p);
      ASSERT_TRUE(cp.ok()) << p;
      auto plan = jsonpath::ExtractJsonPathGinQueryPlan(
          GinOpClassKind::JSONB_OPS, /*is_match=*/false, *cp.value(),
          std::string_view{}, /*silent=*/true);
      EXPECT_TRUE(GinPlanMatchesKeys(plan, ops_keys)) << p;
    }

    auto cp_missing = jsonpath::ParseJsonPath("$.a == $missing");
    ASSERT_TRUE(cp_missing.ok());
    auto plan_missing = jsonpath::ExtractJsonPathGinQueryPlan(
        GinOpClassKind::JSONB_OPS, /*is_match=*/true, *cp_missing.value(),
        ParseJsonbOrDie("{}"), /*silent=*/true);
    EXPECT_EQ(plan_missing.kind, jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);
  }

  // C4 & N4: Iterative formatter handles long chains without stack overflow;
  // excessive `!`, `-`, or node counts reject cleanly with `54000`;
  // `.**{4294967295}` does not collide with `last`.
  {
    std::string long_ok = "$";
    for (int i = 0; i < 1000; ++i) {
      long_ok += ".a";
    }
    auto ok_res = jsonpath::ParseAndCanonicalizeJsonPath(long_ok);
    ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
    EXPECT_EQ(ok_res.value(), long_ok);

    std::string too_many = "$";
    for (int i = 0; i < 17000; ++i) {
      too_many += ".a";
    }
    auto lim_nodes = jsonpath::ParseJsonPath(too_many);
    ASSERT_FALSE(lim_nodes.ok());
    EXPECT_EQ(lim_nodes.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);

    std::string many_not(300, '!');
    many_not += "$.a == 1";
    auto lim_not = jsonpath::ParseJsonPath(many_not);
    ASSERT_FALSE(lim_not.ok());
    EXPECT_EQ(lim_not.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);

    std::string many_neg(300, '-');
    many_neg += "1";
    auto lim_neg = jsonpath::ParseJsonPath(many_neg);
    ASSERT_FALSE(lim_neg.ok());
    EXPECT_EQ(lim_neg.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);

    auto u32_max_single =
        jsonpath::ParseAndCanonicalizeJsonPath("$.**{4294967295}");
    ASSERT_TRUE(u32_max_single.ok());
    EXPECT_EQ(u32_max_single.value(), "$.**{4294967295}");

    auto u32_max_range =
        jsonpath::ParseAndCanonicalizeJsonPath("$.**{0 to 4294967295}");
    ASSERT_TRUE(u32_max_range.ok());
    EXPECT_EQ(u32_max_range.value(), "$.**{0 to 4294967295}");
  }

  // I2: Hard errors (`22023` missing `$var`) propagate in `IS_UNKNOWN` and
  // `EvalIndexArrayAccess` even in `lax` mode.
  {
    const std::string d = ParseJsonbOrDie(R"({"a": 1})");
    const std::string arr = ParseJsonbOrDie("[1, 2]");
    auto cp_unk = jsonpath::ParseJsonPath("($missing == 1) is unknown");
    ASSERT_TRUE(cp_unk.ok());
    auto r_unk = jsonpath::EvalJsonPathMatch(d, *cp_unk.value(), {});
    ASSERT_FALSE(r_unk.ok());
    EXPECT_EQ(r_unk.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto cp_sub = jsonpath::ParseJsonPath("$[$missing]");
    ASSERT_TRUE(cp_sub.ok());
    auto r_sub = jsonpath::EvalJsonPathQueryCore(arr, *cp_sub.value(), {});
    EXPECT_EQ(r_sub.outcome, jsonpath::JsonPathOutcome::ERROR);
    EXPECT_EQ(r_sub.error_status.sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);
  }

  // I3: `lax` binary arithmetic unwraps 1-element arrays, and sub-1e-12
  // numbers do not silently round/underflow to 0.
  {
    const std::string d =
        ParseJsonbOrDie(R"({"a": [2], "x": 1e-13, "y": -1e-13, "z": 1.0000000000001})");
    auto q_unwrap = jsonpath::EvalJsonPathQueryFirst(
        d, *jsonpath::ParseJsonPath("lax $.a + 3").value(), {});
    ASSERT_TRUE(q_unwrap.ok() && q_unwrap.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*q_unwrap.value()), "5");

    auto q_ceil = jsonpath::EvalJsonPathQueryFirst(
        d, *jsonpath::ParseJsonPath("$.x.ceiling()").value(), {});
    ASSERT_TRUE(q_ceil.ok() && q_ceil.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*q_ceil.value()), "1");

    auto q_floor = jsonpath::EvalJsonPathQueryFirst(
        d, *jsonpath::ParseJsonPath("$.y.floor()").value(), {});
    ASSERT_TRUE(q_floor.ok() && q_floor.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*q_floor.value()), "-1");

    auto q_ceil_tiny_frac = jsonpath::EvalJsonPathQueryFirst(
        d, *jsonpath::ParseJsonPath("$.z.ceiling()").value(), {});
    ASSERT_TRUE(q_ceil_tiny_frac.ok() && q_ceil_tiny_frac.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*q_ceil_tiny_frac.value()), "2");

    auto q_add = jsonpath::EvalJsonPathQueryFirst(
        d, *jsonpath::ParseJsonPath("$.x + 1e-13").value(), {});
    ASSERT_TRUE(q_add.ok() && q_add.value().has_value());
    EXPECT_NE(jsonb::FormatBinaryToText(*q_add.value()), "0");
  }

  // I4: Datetime fixes (`TIMETZ` tie-break sign, `HH24 AM`, year `0`,
  // `TIMESTAMPTZ` session TZ formatting).
  {
    auto t1 = datetime_fmt::ParseAutoIsoDatetime("12:00:00+02:00");
    auto t2 = datetime_fmt::ParseAutoIsoDatetime("10:00:00+00:00");
    ASSERT_TRUE(t1.ok() && t2.ok());
    auto cmp = datetime_fmt::CompareJsonPathDatetimes(t1.value(), t2.value(),
                                                      false, nullptr);
    ASSERT_TRUE(cmp.ok() && cmp.value().has_value());
    // PG `timetz_cmp`: `+02:00` has west-of-UTC zone `-7200` < `0` (`+00:00`).
    EXPECT_LT(*cmp.value(), 0);

    auto tmpl_hh24_ampm = datetime_fmt::ParseDatetimeTemplate("HH24 AM");
    ASSERT_TRUE(tmpl_hh24_ampm.ok());
    auto bad_hh24 =
        datetime_fmt::ParseDatetimeWithTemplate("13 PM", tmpl_hh24_ampm.value());
    ASSERT_FALSE(bad_hh24.ok());
    EXPECT_EQ(bad_hh24.status().sql_state(),
              SqlState::INVALID_ARGUMENT_FOR_SQL_JSON_DATETIME_FUNCTION);

    auto tmpl_ymd = datetime_fmt::ParseDatetimeTemplate("YYYY-MM-DD");
    ASSERT_TRUE(tmpl_ymd.ok());
    auto bad_y0 =
        datetime_fmt::ParseDatetimeWithTemplate("0000-01-01", tmpl_ymd.value());
    ASSERT_FALSE(bad_y0.ok());
    EXPECT_EQ(bad_y0.status().sql_state(), SqlState::DATETIME_FIELD_OVERFLOW);

    auto sh = ResolveTimeZone("Asia/Shanghai");
    ASSERT_TRUE(sh.ok());
    auto ts = datetime_fmt::ParseAutoIsoDatetime("2026-01-15T00:00:00Z");
    ASSERT_TRUE(ts.ok());
    EXPECT_EQ(datetime_fmt::FormatJsonPathDatetimeIso(ts.value(), true,
                                                      sh.value().get()),
              "2026-01-15T08:00:00+08:00");
  }

  // I5: Lexer / parser compliance & POSIX bracket class in free-spacing regex.
  {
    auto unterm = jsonpath::ParseJsonPath("$ /* ");
    ASSERT_FALSE(unterm.ok());
    EXPECT_EQ(unterm.status().sql_state(), SqlState::SYNTAX_ERROR);

    auto unterm2 = jsonpath::ParseJsonPath("$ /*x");
    ASSERT_FALSE(unterm2.ok());
    EXPECT_EQ(unterm2.status().sql_state(), SqlState::SYNTAX_ERROR);

    auto bad_re_paren = jsonpath::ParseJsonPath(R"($ ? ((@ like_regex "(")))");
    ASSERT_FALSE(bad_re_paren.ok());
    EXPECT_EQ(bad_re_paren.status().sql_state(),
              SqlState::INVALID_REGULAR_EXPRESSION);

    auto bad_hex_us = jsonpath::ParseJsonPath("0x_1");
    ASSERT_FALSE(bad_hex_us.ok());
    EXPECT_EQ(bad_hex_us.status().sql_state(), SqlState::SYNTAX_ERROR);

    auto sci = jsonpath::ParseJsonPath("1.e2");
    ASSERT_TRUE(sci.ok()) << sci.status().message();
    auto sci_val =
        jsonpath::EvalJsonPathQueryFirst(ParseJsonbOrDie("{}"), *sci.value(), {});
    ASSERT_TRUE(sci_val.ok() && sci_val.value().has_value());
    EXPECT_EQ(jsonb::FormatBinaryToText(*sci_val.value()), "1.0e2");

    auto upper_kw = jsonpath::ParseAndCanonicalizeJsonPath(
        R"(STRICT $.**{0 TO LAST} ? (EXISTS(@.a) && @.b STARTS WITH "x" && (@.c == 1) IS UNKNOWN))");
    ASSERT_TRUE(upper_kw.ok()) << upper_kw.status().message();

    auto re_posix = text_utils::CompiledPosixRegex::CompileJsonPathRegex(
        "^[[:digit:] ]+$", text_utils::kJsonPathRegexX);
    ASSERT_TRUE(re_posix.ok()) << re_posix.status().message();
    EXPECT_TRUE(re_posix.value().PartialMatch("1 2 3"));
  }
}

}  // namespace
}  // namespace rocksql
