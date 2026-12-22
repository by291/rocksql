// =============================================================================
// tests/unit/jsonb_gin_test.cpp — Unit Tests for JSONB GIN Codecs & Query Plan
// =============================================================================
//
// Covers prefix-freedom, canonical numeric equivalence, `jsonb_ops` &
// `jsonb_path_ops` containment soundness (`Keys(rhs) ⊆ Keys(lhs)`), >1024B
// XXH3_128 hashed fallback, top-level `BinaryExists` extraction, and
// `GinQueryNode` simplification (including AND truncation vs OR degradation).
// =============================================================================

#include "common/types/jsonb_gin.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/expr_enums.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/value.hpp"

namespace rocksql {
namespace {

std::string MustParseJsonb(std::string_view text) {
  auto res = jsonb::ParseTextToBinary(text);
  EXPECT_TRUE(res.ok()) << "Failed to parse JSONB: " << text << " ("
                        << res.status().message() << ")";
  return res.ok() ? std::move(res).value() : std::string{};
}

Value MakeTextArrayValue(std::vector<Value> elems) {
  return Value::MakeArray(LogicalType::Array(LogicalType{TypeId::TEXT}),
                          std::move(elems));
}

bool IsSubset(const std::vector<std::string>& sub,
              const std::vector<std::string>& sup) {
  return std::includes(sup.begin(), sup.end(), sub.begin(), sub.end());
}

// -----------------------------------------------------------------------------
// 128-bit Hash Helper & Prefix-Freedom
// -----------------------------------------------------------------------------

TEST(JsonbGinTest, Hash128DeterministicAndDistinct) {
  const auto h1 = HashBytes128("alpha");
  const auto h2 = HashBytes128("alpha");
  const auto h3 = HashBytes128("beta");
  const auto h4 = HashBytes128("alpha", /*seed=*/42);

  EXPECT_EQ(h1, h2);
  EXPECT_NE(h1, h3);
  EXPECT_NE(h1, h4);
}

TEST(JsonbGinTest, ExtractedKeysAreSortedUniqueAndPrefixFree) {
  const std::string doc = MustParseJsonb(R"json({
    "": "",
    "a": "a",
    "ab": "ab",
    "abc": "abc",
    "arr": ["", "a", "ab", 0, -0.0, 1, 1.0, 1e0, true, false, null],
    "nested": {"k": "v", "num": -123.4500, "big": 999999999999999999999999},
    "long_key_container": "x"
  })json");

  for (GinOpClassKind opclass :
       {GinOpClassKind::JSONB_OPS, GinOpClassKind::JSONB_PATH_OPS}) {
    std::vector<std::string> keys;
    jsonb::ExtractGinKeys(opclass, doc, &keys);
    ASSERT_FALSE(keys.empty());

    // Keys must be strictly ascending and deduplicated.
    for (size_t i = 1; i < keys.size(); ++i) {
      EXPECT_LT(keys[i - 1], keys[i]);
    }

    // Prefix-freedom invariant: in a lexicographically sorted list of strings,
    // any prefix relationship MUST appear between adjacent elements.
    for (size_t i = 1; i < keys.size(); ++i) {
      EXPECT_FALSE(keys[i].starts_with(keys[i - 1]))
          << "Key " << (i - 1) << " is a prefix of key " << i;
    }
  }
}

// -----------------------------------------------------------------------------
// Canonical Number Equivalence & Long String Hashing (> 1024B)
// -----------------------------------------------------------------------------

TEST(JsonbGinTest, CanonicalNumberEquivalenceAcrossFormats) {
  const std::vector<std::string> equiv_one = {
      MustParseJsonb(R"({"n": 1})"),     MustParseJsonb(R"({"n": 1.0})"),
      MustParseJsonb(R"({"n": 1.000})"), MustParseJsonb(R"({"n": 1e0})"),
      MustParseJsonb(R"({"n": 10e-1})"),
  };

  for (GinOpClassKind opclass :
       {GinOpClassKind::JSONB_OPS, GinOpClassKind::JSONB_PATH_OPS}) {
    std::vector<std::string> expected;
    jsonb::ExtractGinKeys(opclass, equiv_one[0], &expected);
    ASSERT_FALSE(expected.empty());

    for (size_t i = 1; i < equiv_one.size(); ++i) {
      std::vector<std::string> actual;
      jsonb::ExtractGinKeys(opclass, equiv_one[i], &actual);
      EXPECT_EQ(actual, expected) << "Mismatch at variant " << i;
    }
  }

  // Zero and negative zero must also emit identical keys.
  const std::string zero_pos = MustParseJsonb(R"({"z": 0})");
  const std::string zero_neg = MustParseJsonb(R"({"z": -0.0})");
  for (GinOpClassKind opclass :
       {GinOpClassKind::JSONB_OPS, GinOpClassKind::JSONB_PATH_OPS}) {
    std::vector<std::string> k1;
    std::vector<std::string> k2;
    jsonb::ExtractGinKeys(opclass, zero_pos, &k1);
    jsonb::ExtractGinKeys(opclass, zero_neg, &k2);
    EXPECT_EQ(k1, k2);
  }
}

TEST(JsonbGinTest, LongStringsUseHashedFallbackAndStayPrefixFree) {
  const std::string s_short(1024, 'x');
  const std::string s_long(1025, 'x');
  const std::string s_long2(2048, 'x');

  const std::string k_short = jsonb::EncodeGinKeyOrElemString(s_short);
  const std::string k_long = jsonb::EncodeGinKeyOrElemString(s_long);
  const std::string k_long2 = jsonb::EncodeGinKeyOrElemString(s_long2);

  EXPECT_EQ(static_cast<uint8_t>(k_short[0]), 0x01u);
  EXPECT_EQ(static_cast<uint8_t>(k_long[0]), 0x02u);
  EXPECT_EQ(k_long.size(), 17u);
  EXPECT_EQ(static_cast<uint8_t>(k_long2[0]), 0x02u);
  EXPECT_EQ(k_long2.size(), 17u);
  EXPECT_NE(k_long, k_long2);

  const std::string v_short = jsonb::EncodeGinObjectValueString(s_short);
  const std::string v_long = jsonb::EncodeGinObjectValueString(s_long);
  EXPECT_EQ(static_cast<uint8_t>(v_short[0]), 0x03u);
  EXPECT_EQ(static_cast<uint8_t>(v_long[0]), 0x04u);
  EXPECT_EQ(v_long.size(), 17u);
}

// -----------------------------------------------------------------------------
// Containment & Exists Soundness (Zero False Negatives!)
// -----------------------------------------------------------------------------

TEST(JsonbGinTest, ContainmentSoundnessMatrix) {
  const std::vector<std::string> docs = {
      MustParseJsonb(R"({})"),
      MustParseJsonb(R"([])"),
      MustParseJsonb(R"("root_str")"),
      MustParseJsonb(R"(42.0)"),
      MustParseJsonb(R"([1, "a", {"x": "y", "n": 1.0}, [true, null]])"),
      MustParseJsonb(
          R"({"a": "hello", "b": ["hello", 2], "c": {"d": -0.0, "e": true}})"),
      MustParseJsonb(R"({"tags": ["sql", "jsonb"], "meta": {"v": 100}})"),
  };

  const std::vector<std::string> queries = {
      MustParseJsonb(R"({})"),
      MustParseJsonb(R"([])"),
      MustParseJsonb(R"("root_str")"),
      MustParseJsonb(R"("a")"),
      MustParseJsonb(R"(42)"),
      MustParseJsonb(R"(1)"),
      MustParseJsonb(R"({"x": "y"})"),
      MustParseJsonb(R"([{"n": 1}])"),
      MustParseJsonb(R"({"a": "hello"})"),
      MustParseJsonb(R"({"b": "hello"})"),
      MustParseJsonb(R"({"b": ["hello"]})"),
      MustParseJsonb(R"({"c": {"d": 0}})"),
      MustParseJsonb(R"({"c": {}})"),
      MustParseJsonb(R"({"tags": ["jsonb"]})"),
      MustParseJsonb(R"({"meta": {"v": 100.0}})"),
  };

  for (const auto& doc : docs) {
    for (GinOpClassKind opclass :
         {GinOpClassKind::JSONB_OPS, GinOpClassKind::JSONB_PATH_OPS}) {
      std::vector<std::string> doc_keys;
      jsonb::ExtractGinKeys(opclass, doc, &doc_keys);

      for (const auto& q : queries) {
        if (!jsonb::BinaryContains(doc, q)) {
          continue;
        }

        std::vector<std::string> q_keys;
        jsonb::ExtractGinKeys(opclass, q, &q_keys);
        EXPECT_TRUE(IsSubset(q_keys, doc_keys))
            << "Soundness violation for opclass=" << static_cast<int>(opclass);
      }
    }
  }
}

TEST(JsonbGinTest, JsonbPathOpsFixedWidthKeysAndLeafHelperMatch) {
  const std::string doc =
      MustParseJsonb(R"({"a": {"b": "val", "n": 42.0, "t": true, "z": null}})");

  std::vector<std::string> keys;
  jsonb::ExtractGinKeys(GinOpClassKind::JSONB_PATH_OPS, doc, &keys);
  ASSERT_EQ(keys.size(), 4u);
  for (const auto& k : keys) {
    EXPECT_EQ(k.size(), 9u);
    EXPECT_EQ(static_cast<uint8_t>(k[0]), 0x10u);
  }

  // `ExtractJsonbPathLeafHashes` and `ComputeJsonbPathLeafHash` must agree
  // bit-for-bit so `ANALYZE` and CBO `doc->>'a' = 'v'` lookups align!
  std::vector<uint64_t> hashes;
  jsonb::ExtractJsonbPathLeafHashes(doc, &hashes);
  ASSERT_EQ(hashes.size(), 4u);

  const std::string_view path_b[] = {"a", "b"};
  const uint64_t h_str =
      jsonb::ComputeJsonbPathLeafHash(path_b, jsonb::BinaryTag::kString, "val");
  EXPECT_TRUE(std::binary_search(hashes.begin(), hashes.end(), h_str));

  const std::string_view path_t[] = {"a", "t"};
  const uint64_t h_true =
      jsonb::ComputeJsonbPathLeafHash(path_t, jsonb::BinaryTag::kBoolTrue, {});
  EXPECT_TRUE(std::binary_search(hashes.begin(), hashes.end(), h_true));
}

TEST(JsonbGinTest, TopLevelExistsKeysExcludesNestedObjectKeys) {
  const std::string doc =
      MustParseJsonb(R"({"top": {"nested": "val"}, "arr": ["elem"]})");

  std::vector<std::string> top_keys;
  jsonb::ExtractJsonbTopLevelExistsKeys(doc, /*max_key_bytes=*/256, &top_keys);
  EXPECT_EQ(top_keys, (std::vector<std::string>{"arr", "top"}));

  const std::string arr_doc = MustParseJsonb(R"(["x", "y", {"z": 1}, 42])");
  jsonb::ExtractJsonbTopLevelExistsKeys(arr_doc, /*max_key_bytes=*/256,
                                        &top_keys);
  EXPECT_EQ(top_keys, (std::vector<std::string>{"x", "y"}));
}

// -----------------------------------------------------------------------------
// Query Plan Extraction & Simplification
// -----------------------------------------------------------------------------

TEST(JsonbGinTest, ExtractGinQueryPlanCoversAllOperatorsAndEdgeCases) {
  const Value null_val = Value::Null(LogicalType{TypeId::JSONB});

  // NULL RHS -> EMPTY_MATCH across all operators.
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                       BinaryOp::JSON_CONTAINS, null_val)
                .kind,
            jsonb::GinQueryNodeKind::EMPTY_MATCH);
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                       BinaryOp::JSON_EXISTS,
                                       Value::Null(LogicalType{TypeId::TEXT}))
                .kind,
            jsonb::GinQueryNodeKind::EMPTY_MATCH);

  // Empty container @> '{}' -> FULL_SCAN_REQUIRED.
  const Value empty_obj = Value::MakeJsonb(MustParseJsonb("{}"));
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                       BinaryOp::JSON_CONTAINS, empty_obj)
                .kind,
            jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_PATH_OPS,
                                       BinaryOp::JSON_CONTAINS, empty_obj)
                .kind,
            jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);

  // jsonb_path_ops rejects ? / ?| / ?& with FULL_SCAN_REQUIRED.
  EXPECT_EQ(
      jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_PATH_OPS,
                                 BinaryOp::JSON_EXISTS, Value::MakeText("k"))
          .kind,
      jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);

  // ?| accepts only native ARRAY<TEXT>; raw TEXT values degrade to
  // FULL_SCAN_REQUIRED because bind-time coercion rejects non-literal TEXT
  // with 42883 and casts bare string literals to ARRAY<TEXT> before planning.
  const auto any_arr = jsonb::ExtractGinQueryPlan(
      GinOpClassKind::JSONB_OPS, BinaryOp::JSON_EXISTS_ANY,
      MakeTextArrayValue({Value::MakeText("a"), Value::MakeText("b")}));
  EXPECT_EQ(any_arr.kind, jsonb::GinQueryNodeKind::OR);
  EXPECT_EQ(any_arr.children.size(), 2u);

  const auto any_text = jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                                   BinaryOp::JSON_EXISTS_ANY,
                                                   Value::MakeText("{a,b}"));
  EXPECT_EQ(any_text.kind, jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);

  // ?| with only NULL elements or empty array -> EMPTY_MATCH.
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(
                GinOpClassKind::JSONB_OPS, BinaryOp::JSON_EXISTS_ANY,
                MakeTextArrayValue({Value::Null(LogicalType{TypeId::TEXT})}))
                .kind,
            jsonb::GinQueryNodeKind::EMPTY_MATCH);
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                       BinaryOp::JSON_EXISTS_ANY,
                                       MakeTextArrayValue({}))
                .kind,
            jsonb::GinQueryNodeKind::EMPTY_MATCH);

  // ?& with any NULL element -> EMPTY_MATCH; empty array -> FULL_SCAN_REQUIRED.
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(
                GinOpClassKind::JSONB_OPS, BinaryOp::JSON_EXISTS_ALL,
                MakeTextArrayValue({Value::MakeText("a"),
                                    Value::Null(LogicalType{TypeId::TEXT})}))
                .kind,
            jsonb::GinQueryNodeKind::EMPTY_MATCH);
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                       BinaryOp::JSON_EXISTS_ALL,
                                       MakeTextArrayValue({}))
                .kind,
            jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);

  // Malformed raw TEXT value -> FULL_SCAN_REQUIRED.
  EXPECT_EQ(jsonb::ExtractGinQueryPlan(GinOpClassKind::JSONB_OPS,
                                       BinaryOp::JSON_EXISTS_ANY,
                                       Value::MakeText("not_an_array"))
                .kind,
            jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);
}

TEST(JsonbGinTest, SimplifyCapsAndSoundlyButDegradesLargeOrToFullScan) {
  // 100 distinct terms under AND -> truncated soundly to 64 terms.
  jsonb::GinQueryNode big_and;
  big_and.kind = jsonb::GinQueryNodeKind::AND;
  for (int i = 0; i < 100; ++i) {
    jsonb::GinQueryNode t;
    t.kind = jsonb::GinQueryNodeKind::TERM;
    t.key = jsonb::EncodeGinKeyOrElemString("k_" + std::to_string(i));
    big_and.children.push_back(std::move(t));
  }
  const auto simp_and = jsonb::SimplifyGinQueryNode(std::move(big_and));
  EXPECT_EQ(simp_and.kind, jsonb::GinQueryNodeKind::AND);
  EXPECT_EQ(simp_and.children.size(), jsonb::kMaxGinQueryTerms);

  // 100 distinct terms under OR -> NEVER truncate; degrade to
  // FULL_SCAN_REQUIRED!
  jsonb::GinQueryNode big_or;
  big_or.kind = jsonb::GinQueryNodeKind::OR;
  for (int i = 0; i < 100; ++i) {
    jsonb::GinQueryNode t;
    t.kind = jsonb::GinQueryNodeKind::TERM;
    t.key = jsonb::EncodeGinKeyOrElemString("k_" + std::to_string(i));
    big_or.children.push_back(std::move(t));
  }
  const auto simp_or = jsonb::SimplifyGinQueryNode(std::move(big_or));
  EXPECT_EQ(simp_or.kind, jsonb::GinQueryNodeKind::FULL_SCAN_REQUIRED);
}

}  // namespace
}  // namespace rocksql
