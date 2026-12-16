// =============================================================================
// tests/unit/sql_json_test.cpp — SQL/JSON Codec & Value/Query Conversion Tests
// =============================================================================
//
// Unit tests for Stage 4 Part 4A common-layer primitives:
//   - Unique-key JSON text parsing (`ParseTextToBinary(sv, true)`)
//   - UTF-8 & embedded-NUL validation (`ValidateUtf8Bytes`)
//   - Zero-DOM binary builders (`BuildBinaryJsonbObject`, `BuildBinaryJsonbArray`)
//   - `CoerceJsonInputToBinary` & `ConvertBinaryJsonbToReturning`
//   - `ConvertJsonValueResult` & `ConvertJsonQueryResult` (WRAPPER, QUOTES,
//     JSON null vs SQL NULL, multiplicity, container & cast error routing)
// =============================================================================

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/jsonpath.hpp"
#include "common/types/sql_json_convert.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {
namespace {

std::string ParseOrDie(std::string_view text) {
  auto res = jsonb::ParseTextToBinary(text);
  EXPECT_TRUE(res.ok()) << text << ": " << res.status().message();
  return res.ok() ? std::move(res).value() : std::string{};
}

TEST(SqlJsonCommonTest, ParseUniqueKeysAndUtf8Validation) {
  // Default last-wins parsing accepts duplicate keys.
  auto dup_ok = jsonb::ParseTextToBinary(R"({"a": 1, "a": 2})", false);
  ASSERT_TRUE(dup_ok.ok());
  EXPECT_EQ(jsonb::FormatBinaryToText(dup_ok.value()), R"({"a": 2})");

  // `check_unique_keys = true` rejects top-level and nested duplicates (`22030`).
  auto dup_top = jsonb::ParseTextToBinary(R"({"a": 1, "a": 2})", true);
  ASSERT_FALSE(dup_top.ok());
  EXPECT_EQ(dup_top.status().sql_state(),
            SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE);

  auto dup_nested =
      jsonb::ParseTextToBinary(R"({"outer": [{"k": 1, "k": 2}]})", true);
  ASSERT_FALSE(dup_nested.ok());
  EXPECT_EQ(dup_nested.status().sql_state(),
            SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE);

  // Unique keys succeed.
  auto uniq_ok =
      jsonb::ParseTextToBinary(R"({"a": 1, "b": {"c": 2, "d": 3}})", true);
  ASSERT_TRUE(uniq_ok.ok());

  // UTF-8 validation for BYTEA inputs.
  EXPECT_TRUE(jsonb::ValidateUtf8Bytes("{\"ok\": \"\xE4\xB8\xAD\xE6\x96\x87\"}").ok());

  std::string with_nul("{\"a\": \"x", 8);
  with_nul.push_back('\0');
  with_nul.append("\"}");
  auto nul_st = jsonb::ValidateUtf8Bytes(with_nul);
  ASSERT_FALSE(nul_st.ok());
  EXPECT_EQ(nul_st.sql_state(), SqlState::UNTRANSLATABLE_CHARACTER);

  std::string bad_utf8("\xFF\xFE");
  auto bad_st = jsonb::ValidateUtf8Bytes(bad_utf8);
  ASSERT_FALSE(bad_st.ok());
  EXPECT_EQ(bad_st.sql_state(), SqlState::CHARACTER_NOT_IN_REPERTOIRE);
}

TEST(SqlJsonCommonTest, ZeroDomBinaryObjectAndArrayBuilders) {
  const std::string v1 = ParseOrDie("1");
  const std::string v2 = ParseOrDie("\"two\"");
  const std::string v3 = ParseOrDie("[3, 4]");

  // Object builder: last-wins when `check_unique_keys = false`.
  std::vector<std::pair<std::string_view, std::string_view>> entries = {
      {"b", v1},
      {"a", v2},
      {"b", v3},
  };
  auto obj_lw = jsonb::BuildBinaryJsonbObject(entries, /*check_unique_keys=*/false);
  ASSERT_TRUE(obj_lw.ok()) << obj_lw.status().message();
  EXPECT_EQ(jsonb::FormatBinaryToText(obj_lw.value()),
            R"({"a": "two", "b": [3, 4]})");

  // Object builder: rejects duplicate keys when `check_unique_keys = true`.
  auto obj_uniq =
      jsonb::BuildBinaryJsonbObject(entries, /*check_unique_keys=*/true);
  ASSERT_FALSE(obj_uniq.ok());
  EXPECT_EQ(obj_uniq.status().sql_state(),
            SqlState::DUPLICATE_JSON_OBJECT_KEY_VALUE);

  // Empty object & array builders.
  auto empty_obj = jsonb::BuildBinaryJsonbObject({}, true);
  ASSERT_TRUE(empty_obj.ok());
  EXPECT_EQ(jsonb::FormatBinaryToText(empty_obj.value()), "{}");

  std::vector<std::string_view> elems = {v1, v2, v3};
  auto arr = jsonb::BuildBinaryJsonbArray(elems);
  ASSERT_TRUE(arr.ok());
  EXPECT_EQ(jsonb::FormatBinaryToText(arr.value()), R"([1, "two", [3, 4]])");

  auto empty_arr = jsonb::BuildBinaryJsonbArray({});
  ASSERT_TRUE(empty_arr.ok());
  EXPECT_EQ(jsonb::FormatBinaryToText(empty_arr.value()), "[]");
}

TEST(SqlJsonCommonTest, ConvertJsonValueResultSemantics) {
  const auto run_val = [&](std::string_view doc_txt, std::string_view path_txt,
                           LogicalType target) -> sql_json::SqlJsonEvalStep {
    const std::string doc = ParseOrDie(doc_txt);
    auto cp = jsonpath::ParseJsonPath(path_txt);
    EXPECT_TRUE(cp.ok());
    auto qres = jsonpath::EvalJsonPathQueryCore(doc, *cp.value(), {});
    return sql_json::ConvertJsonValueResult(qres, target, nullptr);
  };

  // Singleton scalar -> typed SQL value.
  {
    auto r = run_val(R"({"n": 42, "s": "hi", "b": true})", "$.n",
                     LogicalType{TypeId::INT4});
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r.value.GetInt4(), 42);
  }
  {
    auto r = run_val(R"({"s": "hi"})", "$.s", LogicalType{TypeId::TEXT});
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r.value.GetText(), "hi");
  }

  // JSON `null` -> SQL `NULL` (VALUE outcome, NOT EMPTY / ERROR), even for JSONB.
  {
    auto r = run_val(R"({"n": null})", "$.n", LogicalType{TypeId::JSONB});
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_TRUE(r.value.IsNull());
    EXPECT_EQ(r.value.Type().id, TypeId::JSONB);
  }

  // Missing key in `lax` -> EMPTY.
  {
    auto r = run_val(R"({"a": 1})", "$.missing", LogicalType{TypeId::INT4});
    EXPECT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::EMPTY);
  }

  // Multi-item result -> ERROR (`22034`).
  {
    auto r = run_val(R"([1, 2])", "$[*]", LogicalType{TypeId::INT4});
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::ERROR);
    EXPECT_EQ(r.error.sql_state(), SqlState::MORE_THAN_ONE_SQL_JSON_ITEM);
  }

  // Non-scalar container (object or array) -> ERROR (`2203F`).
  {
    auto r = run_val(R"({"obj": {"x": 1}})", "$.obj", LogicalType{TypeId::TEXT});
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::ERROR);
    EXPECT_EQ(r.error.sql_state(), SqlState::SQL_JSON_SCALAR_REQUIRED);
  }

  // Cast failure (`"not_an_int"` -> INT4) -> ERROR.
  {
    auto r = run_val(R"({"s": "abc"})", "$.s", LogicalType{TypeId::INT4});
    EXPECT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::ERROR);
  }
}

TEST(SqlJsonCommonTest, ConvertJsonQueryResultWrappersQuotesAndNullPreservation) {
  const auto run_query = [&](std::string_view doc_txt,
                             std::string_view path_txt, LogicalType target,
                             JsonWrapperKind wrapper,
                             JsonQuotesKind quotes) -> sql_json::SqlJsonEvalStep {
    const std::string doc = ParseOrDie(doc_txt);
    auto cp = jsonpath::ParseJsonPath(path_txt);
    EXPECT_TRUE(cp.ok());
    auto qres = jsonpath::EvalJsonPathQueryCore(doc, *cp.value(), {});
    return sql_json::ConvertJsonQueryResult(qres, target, wrapper, quotes,
                                            nullptr);
  };

  // JSON `null` in `JSON_QUERY(... RETURNING jsonb)` stays `'null'::jsonb`, NOT SQL NULL!
  {
    auto r = run_query(R"({"n": null})", "$.n", LogicalType{TypeId::JSONB},
                       JsonWrapperKind::NONE, JsonQuotesKind::KEEP);
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    ASSERT_FALSE(r.value.IsNull());
    EXPECT_EQ(r.value.ToPgText(), "null");
  }

  // `UNCONDITIONAL` wrapper wraps 0 items -> `[]`, 1 item -> `[x]`, N items -> `[...]`.
  {
    auto r0 = run_query(R"({})", "$.missing", LogicalType{TypeId::JSONB},
                        JsonWrapperKind::UNCONDITIONAL, JsonQuotesKind::KEEP);
    ASSERT_EQ(r0.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r0.value.ToPgText(), "[]");

    auto r1 = run_query(R"({"a": [1, 2]})", "$.a", LogicalType{TypeId::JSONB},
                        JsonWrapperKind::UNCONDITIONAL, JsonQuotesKind::KEEP);
    ASSERT_EQ(r1.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r1.value.ToPgText(), "[[1, 2]]");
  }

  // `CONDITIONAL` wrapper: 0 -> EMPTY, 1 array/object -> unwrapped, 1 scalar -> `[s]`, N -> `[...]`.
  {
    auto r0 = run_query(R"({})", "$.missing", LogicalType{TypeId::JSONB},
                        JsonWrapperKind::CONDITIONAL, JsonQuotesKind::KEEP);
    EXPECT_EQ(r0.outcome, sql_json::SqlJsonStepOutcome::EMPTY);

    auto r_arr = run_query(R"({"a": [1, 2]})", "$.a", LogicalType{TypeId::JSONB},
                           JsonWrapperKind::CONDITIONAL, JsonQuotesKind::KEEP);
    ASSERT_EQ(r_arr.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_arr.value.ToPgText(), "[1, 2]");

    auto r_scalar = run_query(R"({"a": 7})", "$.a", LogicalType{TypeId::JSONB},
                              JsonWrapperKind::CONDITIONAL, JsonQuotesKind::KEEP);
    ASSERT_EQ(r_scalar.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_scalar.value.ToPgText(), "[7]");

    auto r_multi = run_query(R"([1, 2, 3])", "$[*]", LogicalType{TypeId::JSONB},
                             JsonWrapperKind::CONDITIONAL, JsonQuotesKind::KEEP);
    ASSERT_EQ(r_multi.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_multi.value.ToPgText(), "[1, 2, 3]");
  }

  // `NONE` wrapper with multiple items -> ERROR (`22034`).
  {
    auto r = run_query(R"([1, 2])", "$[*]", LogicalType{TypeId::JSONB},
                       JsonWrapperKind::NONE, JsonQuotesKind::KEEP);
    ASSERT_EQ(r.outcome, sql_json::SqlJsonStepOutcome::ERROR);
    EXPECT_EQ(r.error.sql_state(), SqlState::MORE_THAN_ONE_SQL_JSON_ITEM);
  }

  // `KEEP QUOTES` vs `OMIT QUOTES` on `RETURNING text` and `RETURNING bytea`.
  {
    auto r_keep = run_query(R"({"s": "hello"})", "$.s",
                            LogicalType{TypeId::TEXT}, JsonWrapperKind::NONE,
                            JsonQuotesKind::KEEP);
    ASSERT_EQ(r_keep.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_keep.value.GetText(), "\"hello\"");

    auto r_omit = run_query(R"({"s": "hello"})", "$.s",
                            LogicalType{TypeId::TEXT}, JsonWrapperKind::NONE,
                            JsonQuotesKind::OMIT);
    ASSERT_EQ(r_omit.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_omit.value.GetText(), "hello");

    auto r_omit_bytes = run_query(R"({"s": "hi"})", "$.s",
                                  LogicalType{TypeId::BYTEA},
                                  JsonWrapperKind::NONE, JsonQuotesKind::OMIT);
    ASSERT_EQ(r_omit_bytes.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_omit_bytes.value.GetBytea(), "hi");
  }

  // `JSON_QUERY(... RETURNING int[])` composite/array conversion.
  {
    auto r_arr = run_query(R"({"nums": [10, 20, 30]})", "$.nums",
                           LogicalType::Array(LogicalType{TypeId::INT4}),
                           JsonWrapperKind::NONE, JsonQuotesKind::KEEP);
    ASSERT_EQ(r_arr.outcome, sql_json::SqlJsonStepOutcome::VALUE);
    EXPECT_EQ(r_arr.value.ToPgText(), "{10,20,30}");
  }
}

TEST(SqlJsonCommonTest, DefaultJsonTablePathEscapingAndEmptyContainerValues) {
  // Simple identifier, quotes, backslashes, and control characters escape cleanly
  // and parse as valid canonical JSONPath expressions.
  const std::string p_simple =
      sql_json::FormatDefaultJsonTableColumnPath("user_id");
  EXPECT_EQ(p_simple, R"(lax $."user_id")");
  EXPECT_TRUE(jsonpath::ParseJsonPath(p_simple).ok());

  const std::string p_special =
      sql_json::FormatDefaultJsonTableColumnPath("a\"b\\c\nd\te");
  EXPECT_EQ(p_special, R"(lax $."a\"b\\c\nd\te")");
  EXPECT_TRUE(jsonpath::ParseJsonPath(p_special).ok());

  // `MakeEmptyContainerValue` supports `JSONB`, `TEXT`, `BYTEA`, `ARRAY`.
  auto arr_jsonb = sql_json::MakeEmptyContainerValue(
      JsonBehaviorKind::EMPTY_ARRAY, LogicalType{TypeId::JSONB},
      UtcTimeZone().get());
  ASSERT_TRUE(arr_jsonb.ok());
  EXPECT_EQ(arr_jsonb.value().ToPgText(), "[]");

  auto obj_text = sql_json::MakeEmptyContainerValue(
      JsonBehaviorKind::EMPTY_OBJECT, LogicalType{TypeId::TEXT},
      UtcTimeZone().get());
  ASSERT_TRUE(obj_text.ok());
  EXPECT_EQ(obj_text.value().GetText(), "{}");

  auto arr_int = sql_json::MakeEmptyContainerValue(
      JsonBehaviorKind::EMPTY_ARRAY,
      LogicalType::Array(LogicalType{TypeId::INT4}), UtcTimeZone().get());
  ASSERT_TRUE(arr_int.ok());
  EXPECT_EQ(arr_int.value().ToPgText(), "{}");
}

}  // namespace
}  // namespace rocksql
