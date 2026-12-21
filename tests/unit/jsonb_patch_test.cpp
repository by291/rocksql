// =============================================================================
// tests/unit/jsonb_patch_test.cpp — Zero-DOM Binary JSONB Mutation Kernel Tests
// =============================================================================
//
// Exercises `src/common/types/jsonb_patch.cpp`:
//   - Expected-output checks for zero-DOM `BinaryJsonbSet`, `BinaryJsonbConcat`,
//     `BinaryJsonbDeleteKey`, `BinaryJsonbDeleteIndex`, and
//     `BinaryJsonbDeletePath`.
//   - `BinaryJsonbSetLax` across all 4 `JsonbNullTreatment` modes.
//   - `BinaryJsonbInsert` on objects and arrays (`insert_after = false/true`,
//     negative and out-of-bounds indices).
//   - `BinaryJsonbDeleteKeys` (`jsonb - text[]`).
//   - `BinaryJsonbSubscriptAssignBatch` (sibling coalescing, ancestor overwrite,
//     descending into newly assigned containers, NULL base / NULL RHS / NULL
//     subscript, array `null`-padding, `kMaxSubscriptArrayExpand` -> `54000`,
//     spliced nesting depth > `kMaxNestingDepth` -> `54000`).
//   - `ConvertJsonbSliceToValue` & `PopulateStructFromJsonb`.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {
namespace {

std::string MustParseJsonb(std::string_view text) {
  auto res = jsonb::ParseTextToBinary(text);
  EXPECT_TRUE(res.ok()) << "Failed to parse JSONB: " << text << " ("
                        << res.status().message() << ")";
  return res.ok() ? res.value() : std::string{};
}

std::string Format(std::string_view bin) {
  return jsonb::FormatBinaryToText(bin);
}

// Builds a deeply nested JSONB array of exact nesting depth `depth` (`[[...1...]]`).
std::string MakeNestedArrayJsonb(size_t depth) {
  std::string json;
  json.reserve(depth * 2u + 1u);
  json.append(depth, '[');
  json.push_back('1');
  json.append(depth, ']');
  return MustParseJsonb(json);
}

TEST(JsonbPatchTest, ZeroDomSetMatchesDomReference) {
  const std::string doc = MustParseJsonb(
      R"({"a": 1, "b": {"x": [10, 20, 30], "y": "hi"}, "z": true})");
  const std::string val99 = MustParseJsonb("99");

  struct Case {
    std::vector<std::string> path;
    bool create;
    std::string_view expected;
  };

  constexpr std::string_view kUnchanged =
      R"({"a": 1, "b": {"x": [10, 20, 30], "y": "hi"}, "z": true})";
  const std::vector<Case> cases = {
      {{"a"}, true,
       R"({"a": 99, "b": {"x": [10, 20, 30], "y": "hi"}, "z": true})"},
      {{"a"}, false,
       R"({"a": 99, "b": {"x": [10, 20, 30], "y": "hi"}, "z": true})"},
      {{"new_key"}, true,
       R"({"a": 1, "b": {"x": [10, 20, 30], "y": "hi"}, "z": true, "new_key": 99})"},
      {{"new_key"}, false, kUnchanged},
      {{"b", "x", "1"}, true,
       R"({"a": 1, "b": {"x": [10, 99, 30], "y": "hi"}, "z": true})"},
      {{"b", "x", "-1"}, true,
       R"({"a": 1, "b": {"x": [10, 20, 99], "y": "hi"}, "z": true})"},
      {{"b", "x", "10"}, true,
       R"({"a": 1, "b": {"x": [10, 20, 30, 99], "y": "hi"}, "z": true})"},
      {{"b", "x", "10"}, false, kUnchanged},
      {{"b", "x", "-10"}, true,
       R"({"a": 1, "b": {"x": [99, 10, 20, 30], "y": "hi"}, "z": true})"},
      {{"b", "x", "-10"}, false, kUnchanged},
      {{"b", "missing", "deep"}, true, kUnchanged},
      {{}, true, kUnchanged},
  };

  for (const Case& c : cases) {
    auto fast = jsonb::BinaryJsonbSet(doc, c.path, val99, c.create);
    ASSERT_TRUE(fast.ok()) << fast.status().message();
    EXPECT_EQ(Format(fast.value()), c.expected) << "Mismatch on create="
                                                << c.create;
  }
}

TEST(JsonbPatchTest, SetLaxAllNullModes) {
  const std::string doc = MustParseJsonb(R"({"a": 1, "b": 2})");
  const std::vector<std::string> path_a = {"a"};
  const std::vector<std::string> path_c = {"c"};

  // 1. use_json_null (replaces existing & creates missing when create=true).
  auto r1 = jsonb::BinaryJsonbSetLax(doc, path_a, std::nullopt, true,
                                     jsonb::JsonbNullTreatment::kUseJsonNull);
  ASSERT_TRUE(r1.ok());
  EXPECT_EQ(Format(r1.value()), R"({"a": null, "b": 2})");

  auto r1_new = jsonb::BinaryJsonbSetLax(
      doc, path_c, std::nullopt, true, jsonb::JsonbNullTreatment::kUseJsonNull);
  ASSERT_TRUE(r1_new.ok());
  EXPECT_EQ(Format(r1_new.value()), R"({"a": 1, "b": 2, "c": null})");

  // 2. raise_exception -> SQLSTATE 22004.
  auto r2 = jsonb::BinaryJsonbSetLax(doc, path_a, std::nullopt, true,
                                     jsonb::JsonbNullTreatment::kRaiseException);
  ASSERT_FALSE(r2.ok());
  EXPECT_EQ(r2.status().sql_state(), SqlState::NULL_VALUE_NOT_ALLOWED);

  // 3. return_target -> unchanged.
  auto r3 = jsonb::BinaryJsonbSetLax(doc, path_a, std::nullopt, true,
                                     jsonb::JsonbNullTreatment::kReturnTarget);
  ASSERT_TRUE(r3.ok());
  EXPECT_EQ(r3.value(), doc);

  // 4. delete_key -> removes key at path.
  auto r4 = jsonb::BinaryJsonbSetLax(doc, path_a, std::nullopt, true,
                                     jsonb::JsonbNullTreatment::kDeleteKey);
  ASSERT_TRUE(r4.ok());
  EXPECT_EQ(Format(r4.value()), R"({"b": 2})");
}

TEST(JsonbPatchTest, InsertObjectAndArraySemantics) {
  const std::string obj = MustParseJsonb(R"({"a": [0, 1, 2], "b": 10})");
  const std::string v99 = MustParseJsonb("99");

  // Object: inserts new key, never overwrites existing key.
  auto r_new = jsonb::BinaryJsonbInsert(obj, std::vector<std::string>{"c"}, v99,
                                        false);
  ASSERT_TRUE(r_new.ok());
  EXPECT_EQ(Format(r_new.value()), R"({"a": [0, 1, 2], "b": 10, "c": 99})");

  auto r_existing = jsonb::BinaryJsonbInsert(obj, std::vector<std::string>{"b"},
                                             v99, false);
  ASSERT_TRUE(r_existing.ok());
  EXPECT_EQ(r_existing.value(), obj);

  // Array: insert before index 0 and after index 0.
  auto r_before0 = jsonb::BinaryJsonbInsert(
      obj, std::vector<std::string>{"a", "0"}, v99, false);
  ASSERT_TRUE(r_before0.ok());
  EXPECT_EQ(Format(r_before0.value()), R"({"a": [99, 0, 1, 2], "b": 10})");

  auto r_after0 = jsonb::BinaryJsonbInsert(
      obj, std::vector<std::string>{"a", "0"}, v99, true);
  ASSERT_TRUE(r_after0.ok());
  EXPECT_EQ(Format(r_after0.value()), R"({"a": [0, 99, 1, 2], "b": 10})");

  // Array: negative `-1` with insert_after=false inserts before last,
  // insert_after=true appends at the end.
  auto r_neg_before = jsonb::BinaryJsonbInsert(
      obj, std::vector<std::string>{"a", "-1"}, v99, false);
  ASSERT_TRUE(r_neg_before.ok());
  EXPECT_EQ(Format(r_neg_before.value()), R"({"a": [0, 1, 99, 2], "b": 10})");

  auto r_neg_after = jsonb::BinaryJsonbInsert(
      obj, std::vector<std::string>{"a", "-1"}, v99, true);
  ASSERT_TRUE(r_neg_after.ok());
  EXPECT_EQ(Format(r_neg_after.value()), R"({"a": [0, 1, 2, 99], "b": 10})");
}

TEST(JsonbPatchTest, ZeroDomConcatAndDeletesMatchDom) {
  const std::string o1 = MustParseJsonb(R"({"a": 1, "b": 2, "long_key": 3})");
  const std::string o2 = MustParseJsonb(R"({"b": 20, "c": 30})");
  auto cat_obj = jsonb::BinaryJsonbConcat(o1, o2);
  ASSERT_TRUE(cat_obj.ok());
  EXPECT_EQ(Format(cat_obj.value()),
            R"({"a": 1, "b": 20, "c": 30, "long_key": 3})");

  const std::string a1 = MustParseJsonb(R"([1, "x", "y", "x"])");
  const std::string a2 = MustParseJsonb(R"([2, 3])");
  auto cat_arr = jsonb::BinaryJsonbConcat(a1, a2);
  ASSERT_TRUE(cat_arr.ok());
  EXPECT_EQ(Format(cat_arr.value()), R"([1, "x", "y", "x", 2, 3])");

  auto cat_scalar = jsonb::BinaryJsonbConcat(a1, MustParseJsonb("42"));
  ASSERT_TRUE(cat_scalar.ok());
  EXPECT_EQ(Format(cat_scalar.value()), R"([1, "x", "y", "x", 42])");

  auto del_key = jsonb::BinaryJsonbDeleteKey(o1, "b");
  ASSERT_TRUE(del_key.ok());
  EXPECT_EQ(Format(del_key.value()), R"({"a": 1, "long_key": 3})");

  const std::vector<std::string_view> multi_keys = {"a", "long_key", "missing"};
  auto del_keys = jsonb::BinaryJsonbDeleteKeys(o1, multi_keys);
  ASSERT_TRUE(del_keys.ok());
  EXPECT_EQ(Format(del_keys.value()), R"({"b": 2})");

  auto del_arr_keys = jsonb::BinaryJsonbDeleteKeys(
      a1, std::vector<std::string_view>{"x", "z"});
  ASSERT_TRUE(del_arr_keys.ok());
  EXPECT_EQ(Format(del_arr_keys.value()), R"([1, "y"])");

  auto del_idx = jsonb::BinaryJsonbDeleteIndex(a1, -2);
  ASSERT_TRUE(del_idx.ok());
  EXPECT_EQ(Format(del_idx.value()), R"([1, "x", "x"])");

  auto del_idx_err = jsonb::BinaryJsonbDeleteIndex(o1, 0);
  ASSERT_FALSE(del_idx_err.ok());
  EXPECT_EQ(del_idx_err.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  const std::string nested = MustParseJsonb(R"({"a": {"b": [10, 20, 30]}})");
  auto del_path =
      jsonb::BinaryJsonbDeletePath(nested, std::vector<std::string>{"a", "b", "1"});
  ASSERT_TRUE(del_path.ok());
  EXPECT_EQ(Format(del_path.value()), R"({"a": {"b": [10, 30]}})");
}

TEST(JsonbPatchTest, BatchedSubscriptAssignmentSemanticsAndEdgeCases) {
  const std::string v1 = MustParseJsonb("1");
  const std::string v2 = MustParseJsonb("2");
  const std::string v99 = MustParseJsonb("99");
  const std::string obj_x1 = MustParseJsonb(R"({"x": 1})");

  // 1. Sibling coalescing + descending into newly assigned object in one batch.
  const std::string base = MustParseJsonb(R"({"keep": true, "a": 0})");
  std::vector<jsonb::JsonbSubscriptPatch> patches = {
      {.path = {{.key = "a"}}, .new_val_bin = obj_x1},
      {.path = {{.key = "a"}, {.key = "y"}}, .new_val_bin = v2},
      {.path = {{.key = "b"}}, .val_is_sql_null = true},
  };
  auto r1 = jsonb::BinaryJsonbSubscriptAssignBatch(base, patches);
  ASSERT_TRUE(r1.ok());
  ASSERT_TRUE(r1.value().has_value());
  EXPECT_EQ(Format(*r1.value()),
            R"({"a": {"x": 1, "y": 2}, "b": null, "keep": true})");

  // 2. Later ancestor overwrite discards earlier child edit.
  std::vector<jsonb::JsonbSubscriptPatch> overwrite_patches = {
      {.path = {{.key = "a"}, {.key = "x"}}, .new_val_bin = v1},
      {.path = {{.key = "a"}}, .new_val_bin = v99},
  };
  auto r2 = jsonb::BinaryJsonbSubscriptAssignBatch(
      MustParseJsonb(R"({"a": {"x": 0}})"), overwrite_patches);
  ASSERT_TRUE(r2.ok());
  EXPECT_EQ(Format(*r2.value()), R"({"a": 99})");

  // 3. SQL NULL base initializes object for text key, array for int key.
  std::vector<jsonb::JsonbSubscriptPatch> null_text_patch = {
      {.path = {{.key = "a"}, {.key = "0", .is_int_typed = true, .int_val = 0}},
       .new_val_bin = v1},
  };
  auto r3 = jsonb::BinaryJsonbSubscriptAssignBatch(std::nullopt, null_text_patch);
  ASSERT_TRUE(r3.ok());
  EXPECT_EQ(Format(*r3.value()), R"({"a": [1]})");

  std::vector<jsonb::JsonbSubscriptPatch> null_int_patch = {
      {.path = {{.key = "2", .is_int_typed = true, .int_val = 2}},
       .new_val_bin = v99},
  };
  auto r4 = jsonb::BinaryJsonbSubscriptAssignBatch(std::nullopt, null_int_patch);
  ASSERT_TRUE(r4.ok());
  EXPECT_EQ(Format(*r4.value()), R"([null, null, 99])");

  // 4. All-NULL subscript steps keep SQL NULL base as SQL NULL.
  std::vector<jsonb::JsonbSubscriptPatch> null_step_patch = {
      {.path = {{.key = ""}}, .has_null_step = true, .new_val_bin = v1},
  };
  auto r5 = jsonb::BinaryJsonbSubscriptAssignBatch(std::nullopt, null_step_patch);
  ASSERT_TRUE(r5.ok());
  EXPECT_FALSE(r5.value().has_value());

  // 5. Multi-patch array expansion + negative index sees updated length.
  std::vector<jsonb::JsonbSubscriptPatch> arr_patches = {
      {.path = {{.key = "4", .is_int_typed = true, .int_val = 4}},
       .new_val_bin = v1},
      {.path = {{.key = "-1", .is_int_typed = true, .int_val = -1}},
       .new_val_bin = v99},
  };
  auto r6 = jsonb::BinaryJsonbSubscriptAssignBatch(MustParseJsonb("[10, 20]"),
                                                   arr_patches);
  ASSERT_TRUE(r6.ok());
  EXPECT_EQ(Format(*r6.value()), R"([10, 20, null, null, 99])");

  // 6. Blocking scalar ancestor raises `22023`.
  auto r_scalar = jsonb::BinaryJsonbSubscriptAssignBatch(
      MustParseJsonb("123"), null_text_patch);
  ASSERT_FALSE(r_scalar.ok());
  EXPECT_EQ(r_scalar.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 7. Excessive array expansion rejected with `54000` before allocation.
  std::vector<jsonb::JsonbSubscriptPatch> huge_expand = {
      {.path = {{.key = "2000000",
                 .is_int_typed = true,
                 .int_val = 2'000'000}},
       .new_val_bin = v1},
  };
  auto r_huge =
      jsonb::BinaryJsonbSubscriptAssignBatch(MustParseJsonb("[]"), huge_expand);
  ASSERT_FALSE(r_huge.ok());
  EXPECT_EQ(r_huge.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);
}

TEST(JsonbPatchTest, SplicedDepthOverflowRejectedWith54000) {
  // Depth 200 container + spliced depth 100 slice at depth 200 -> 300 > 256.
  const std::string deep_base = MakeNestedArrayJsonb(200);
  const std::string deep_splice = MakeNestedArrayJsonb(100);

  std::vector<std::string> path(200, "0");
  auto res = jsonb::BinaryJsonbSet(deep_base, path, deep_splice, true);
  ASSERT_FALSE(res.ok());
  EXPECT_EQ(res.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);

  // Concat wrapping a depth-256 object inside a new array -> 257 > 256.
  const std::string max_arr = MakeNestedArrayJsonb(jsonb::kMaxNestingDepth);
  auto cat_res = jsonb::BinaryJsonbConcat(MustParseJsonb("1"), max_arr);
  // Note: `1 || [..]` prepends `1` at depth 1 inside existing array (depth stays
  // 256), whereas `max_arr || max_arr` keeps depth 256, and `1 || nested_obj`
  // wraps into `[1, nested_obj]` which increases depth by 1!
  EXPECT_TRUE(cat_res.ok());

  std::string max_obj_json;
  for (size_t i = 0; i < jsonb::kMaxNestingDepth; ++i) {
    max_obj_json.append(R"({"a":)");
  }
  max_obj_json.push_back('1');
  max_obj_json.append(jsonb::kMaxNestingDepth, '}');
  const std::string max_obj = MustParseJsonb(max_obj_json);

  auto wrap_res = jsonb::BinaryJsonbConcat(MustParseJsonb("1"), max_obj);
  ASSERT_FALSE(wrap_res.ok());
  EXPECT_EQ(wrap_res.status().sql_state(), SqlState::PROGRAM_LIMIT_EXCEEDED);
}

TEST(JsonbPatchTest, ConvertJsonbSliceToValueAndPopulateStruct) {
  const LogicalType struct_t = LogicalType::Struct({
      StructField{"id", LogicalType{TypeId::INT4}},
      StructField{"name", LogicalType{TypeId::TEXT}},
      StructField{"tags", LogicalType::Array(LogicalType{TypeId::TEXT})},
      StructField{"active", LogicalType{TypeId::BOOLEAN}},
  });

  const Value base = Value::MakeStruct(
      struct_t,
      {Value::MakeInt4(7), Value::MakeText("default_name"),
       Value::Null(LogicalType::Array(LogicalType{TypeId::TEXT})),
       Value::MakeBool(false)});

  const std::string patch_obj = MustParseJsonb(
      R"({"id": 42, "tags": ["vip", null, "pro"], "active": true, "extra": 9})");

  auto populated =
      jsonb::PopulateStructFromJsonb(base, struct_t, patch_obj, nullptr);
  ASSERT_TRUE(populated.ok()) << populated.status().message();
  const auto& fields = populated.value().GetStruct();
  ASSERT_EQ(fields.size(), 4u);
  EXPECT_EQ(fields[0].GetInt4(), 42);
  EXPECT_EQ(fields[1].GetText(), "default_name");
  ASSERT_FALSE(fields[2].IsNull());
  ASSERT_EQ(fields[2].GetArray().size(), 3u);
  EXPECT_EQ(fields[2].GetArray()[0].GetText(), "vip");
  EXPECT_TRUE(fields[2].GetArray()[1].IsNull());
  EXPECT_EQ(fields[2].GetArray()[2].GetText(), "pro");
  EXPECT_TRUE(fields[3].GetBool());

  // JSON `null` converts to SQL `NULL` even for JSONB target columns.
  auto null_jsonb = jsonb::ConvertJsonbSliceToValue(
      MustParseJsonb("null"), LogicalType{TypeId::JSONB}, nullptr);
  ASSERT_TRUE(null_jsonb.ok());
  EXPECT_TRUE(null_jsonb.value().IsNull());
}

}  // namespace
}  // namespace rocksql
