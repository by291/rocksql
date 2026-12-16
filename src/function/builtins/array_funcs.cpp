// =============================================================================
// function/builtins/array_funcs.cpp — Built-In Array Scalar Functions
// =============================================================================
//
// Self-contained metadata, type resolution, and vectorized evaluators for
// SQL array introspection, string conversion, mutation, and search functions:
//   - Introspection: `array_length`, `array_upper`, `array_lower`,
//     `cardinality`, `array_ndims`, `array_dims`
//   - String conversion: `array_to_string`, `string_to_array`
//   - Concatenation & mutation: `array_append`, `array_prepend`, `array_cat`,
//     `array_remove`, `array_replace`, `array_fill`, `trim_array`
//   - Search: `array_position`, `array_positions`
// =============================================================================

#include "function/builtins/builtin_registration.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/base/text_utils.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/vector.hpp"
#include "function/builtins/array_internal.hpp"
#include "function/eval_helpers.hpp"
#include "function/function_bind.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"

namespace rocksql::function_detail {
namespace {

constexpr int32_t kMaxArrayFillLength = 1000000;

// -----------------------------------------------------------------------------
// Shared Array Value Helpers
// -----------------------------------------------------------------------------

// PG `IS NOT DISTINCT FROM` equality between two possibly-NULL values of
// matching type (used by `array_position`, `array_positions`, `array_remove`,
// and `array_replace`).
bool ValuesNotDistinct(const Value& a, const Value& b) noexcept {
  if (a.IsNull() && b.IsNull()) {
    return true;
  }
  if (a.IsNull() || b.IsNull()) {
    return false;
  }
  return CompareNonNullPgValues(a, b) == 0;
}

// Walks `dim - 1` nested array levels along the first non-null sub-array to
// compute the length of dimension `dim` (1-based). Returns `std::nullopt` when
// the dimension does not exist or the array is empty.
std::optional<int32_t> ComputeArrayDimLength(const Value& arr_val,
                                             int32_t dim) noexcept {
  if (dim < 1 || arr_val.IsNull() || arr_val.Type().id != TypeId::ARRAY) {
    return std::nullopt;
  }

  const Value* cur = &arr_val;
  for (int32_t d = 1; d < dim; ++d) {
    const auto& elems = cur->GetArray();
    if (elems.empty()) {
      return std::nullopt;
    }
    const Value* next = nullptr;
    for (const Value& e : elems) {
      if (!e.IsNull() && e.Type().id == TypeId::ARRAY) {
        next = &e;
        break;
      }
    }
    if (next == nullptr) {
      return std::nullopt;
    }
    cur = next;
  }

  const auto& elems = cur->GetArray();
  if (elems.empty()) {
    return std::nullopt;
  }
  return static_cast<int32_t>(elems.size());
}

// Counts total leaf elements recursively across nested `ARRAY<ARRAY<...>>`.
int64_t CountArrayCardinality(const Value& arr_val) noexcept {
  if (arr_val.IsNull() || arr_val.Type().id != TypeId::ARRAY) {
    return 0;
  }
  const auto& elems = arr_val.GetArray();
  if (arr_val.Type().ArrayElemType().id != TypeId::ARRAY) {
    return static_cast<int64_t>(elems.size());
  }
  int64_t total = 0;
  for (const Value& e : elems) {
    total += CountArrayCardinality(e);
  }
  return total;
}

// Appends flattened leaf elements of `arr_val` into `joined` separated by
// `delim` (PostgreSQL `array_to_string` semantics).
void FlattenArrayToString(const Value& arr_val, std::string_view delim,
                          bool has_null_str, std::string_view null_str,
                          const TimeZoneSpec* tz, bool* first,
                          std::string* joined) {
  const auto& elems = arr_val.GetArray();
  const bool nested_array =
      (arr_val.Type().ArrayElemType().id == TypeId::ARRAY);
  for (const Value& e : elems) {
    if (e.IsNull()) {
      if (!has_null_str) {
        continue;
      }
      if (!*first) {
        joined->append(delim);
      }
      *first = false;
      joined->append(null_str);
      continue;
    }
    if (nested_array) {
      FlattenArrayToString(e, delim, has_null_str, null_str, tz, first, joined);
    } else {
      if (!*first) {
        joined->append(delim);
      }
      *first = false;
      joined->append(e.ToPgText(tz));
    }
  }
}

// -----------------------------------------------------------------------------
// 1. Introspection: array_length, array_upper, array_lower, cardinality,
//    array_ndims, array_dims
// -----------------------------------------------------------------------------

LogicalType HintInt4Arg1(size_t arg_idx, size_t /*total_args*/,
                         const std::vector<BoundArgInfo>& /*bound_so_far*/,
                         const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx == 1) ? LogicalType{TypeId::INT4}
                        : LogicalType{TypeId::INVALID};
}

template <bool AllowLegacyText>
Result<FunctionBindResult> ResolveArrayDimFunc(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  const LogicalType& t = input.args[0].type;
  if (t.id != TypeId::ARRAY && t.id != TypeId::SQL_NULL &&
      (!AllowLegacyText || t.id != TypeId::TEXT)) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + std::string(input.func_name) + "(" +
                             t.Name() + ", integer) does not exist");
  }

  auto dim_act =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!dim_act.ok()) {
    return dim_act.status();
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT4},
      .arg_actions = {BoundArgAction::Keep(), std::move(dim_act.value())},
  };
}

template <bool ReturnLower>
Status EvalArrayDimLengthRow(const LogicalType& /*return_type*/,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int32_t dim = arg_vecs[1].GetInt4(in_idx);
  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    auto len_opt = ComputeArrayDimLength(arg_vecs[0].GetValue(in_idx), dim);
    if (!len_opt.has_value()) {
      dst->SetNull(out_idx);
    } else {
      dst->SetInt4(out_idx, ReturnLower ? 1 : *len_opt);
    }
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback (`array_upper`).
  if (dim != 1) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  std::vector<std::optional<std::string>> elems;
  text_utils::ParsePgArrayText(arg_vecs[0].GetText(in_idx), &elems);
  if (elems.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, ReturnLower ? 1 : static_cast<int32_t>(elems.size()));
  }
  return Status::Ok();
}

template <TypeId RetTypeId>
Result<FunctionBindResult> ResolveUnaryNativeArray(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 1) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 1 argument, got {}",
                          input.func_name, input.args.size());
  }
  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }
  return FunctionBindResult{
      .return_type = LogicalType{RetTypeId},
  };
}

Status EvalCardinalityRow(const LogicalType& /*return_type*/,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const int64_t total = CountArrayCardinality(arg_vecs[0].GetValue(in_idx));
  if (total > std::numeric_limits<int32_t>::max()) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         "array cardinality exceeds int32 range");
  }
  dst->SetInt4(out_idx, static_cast<int32_t>(total));
  return Status::Ok();
}

Status EvalArrayNdimsRow(const LogicalType& /*return_type*/,
                         const std::vector<Vector>& arg_vecs, size_t in_idx,
                         Vector* dst, size_t out_idx,
                         const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const Value val = arg_vecs[0].GetValue(in_idx);
  int32_t ndims = 0;
  for (int32_t d = 1; d <= static_cast<int32_t>(LogicalType::kMaxNestingDepth);
       ++d) {
    if (!ComputeArrayDimLength(val, d).has_value()) {
      break;
    }
    ndims = d;
  }
  if (ndims == 0) {
    dst->SetNull(out_idx);
  } else {
    dst->SetInt4(out_idx, ndims);
  }
  return Status::Ok();
}

Status EvalArrayDimsRow(const LogicalType& /*return_type*/,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  const Value val = arg_vecs[0].GetValue(in_idx);
  std::string out;
  for (int32_t d = 1; d <= static_cast<int32_t>(LogicalType::kMaxNestingDepth);
       ++d) {
    auto len_opt = ComputeArrayDimLength(val, d);
    if (!len_opt.has_value()) {
      break;
    }
    out.append("[1:");
    out.append(std::to_string(*len_opt));
    out.push_back(']');
  }
  if (out.empty()) {
    dst->SetNull(out_idx);
  } else {
    dst->SetText(out_idx, out);
  }
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 2. String Conversion: array_to_string & string_to_array
// -----------------------------------------------------------------------------

LogicalType HintTextAfterArg0(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& /*bound_so_far*/,
                              const LogicalType& /*expected_type*/) noexcept {
  return (arg_idx >= 1) ? LogicalType{TypeId::TEXT}
                        : LogicalType{TypeId::INVALID};
}

Result<FunctionBindResult> ResolveArrayToString(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function array_to_string expects 2 or 3 arguments, "
                          "got {}",
                          input.args.size());
  }

  const LogicalType& t = input.args[0].type;
  if (t.id != TypeId::ARRAY && t.id != TypeId::TEXT &&
      t.id != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "function array_to_string(" + t.Name() + ", text) does not exist");
  }

  auto delim_act = CheckTextArg(input.func_name, input.args[1]);
  if (!delim_act.ok()) {
    return delim_act.status();
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(BoundArgAction::Keep());
  actions.push_back(std::move(delim_act.value()));

  if (input.args.size() == 3) {
    auto null_act = CheckTextArg(input.func_name, input.args[2]);
    if (!null_act.ok()) {
      return null_act.status();
    }
    actions.push_back(std::move(null_act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::TEXT},
      .arg_actions = std::move(actions),
  };
}

Status EvalArrayToStringRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* ctx) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view delim = arg_vecs[1].GetText(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  if (arg_vecs[0].type().id == TypeId::ARRAY) {
    std::string joined;
    bool first = true;
    const TimeZoneSpec* tz = (ctx != nullptr) ? ctx->TimeZone() : nullptr;
    FlattenArrayToString(arg_vecs[0].GetValue(in_idx), delim, has_null_str,
                         null_str, tz, &first, &joined);
    dst->SetText(out_idx, joined);
    return Status::Ok();
  }

  // Legacy `TEXT`-encoded array fallback.
  const std::string_view raw_arr = arg_vecs[0].GetText(in_idx);
  std::vector<std::optional<std::string>> elems;
  bool braced = false;
  text_utils::ParsePgArrayText(raw_arr, &elems, &braced);
  if (!braced) {
    dst->SetText(out_idx, raw_arr);
    return Status::Ok();
  }

  std::string joined;
  bool first = true;
  for (const auto& elem : elems) {
    if (!elem.has_value() && !has_null_str) {
      continue;
    }
    if (!first) {
      joined.append(delim);
    }
    first = false;
    joined.append(elem.has_value() ? *elem : null_str);
  }
  dst->SetText(out_idx, joined);
  return Status::Ok();
}

Result<FunctionBindResult> ResolveStringToArray(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function string_to_array expects 2 or 3 arguments, "
                          "got {}",
                          input.args.size());
  }

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  for (const BoundArgInfo& arg : input.args) {
    auto act = CheckTextArg(input.func_name, arg);
    if (!act.ok()) {
      return act.status();
    }
    actions.push_back(std::move(act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType::Array(LogicalType{TypeId::TEXT}),
      .arg_actions = std::move(actions),
  };
}

Status EvalStringToArrayRow(const LogicalType& return_type,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const std::string_view str = arg_vecs[0].GetText(in_idx);
  const bool delim_is_null = arg_vecs[1].IsNull(in_idx);
  const bool has_null_str =
      (arg_vecs.size() >= 3 && !arg_vecs[2].IsNull(in_idx));
  const std::string_view null_str =
      has_null_str ? arg_vecs[2].GetText(in_idx) : std::string_view{};

  std::vector<Value> elems;
  auto push_seg = [&](std::string_view seg) {
    if (has_null_str && seg == null_str) {
      elems.push_back(Value::Null(LogicalType{TypeId::TEXT}));
    } else {
      elems.push_back(Value::MakeText(std::string(seg)));
    }
  };

  if (str.empty()) {
    dst->SetValue(out_idx, Value::MakeArray(return_type, {}));
    return Status::Ok();
  }

  if (delim_is_null) {
    // PG: NULL delimiter splits into individual UTF-8 characters.
    size_t i = 0;
    while (i < str.size()) {
      const unsigned char c = static_cast<unsigned char>(str[i]);
      size_t char_len = 1;
      if ((c & 0xE0) == 0xC0) {
        char_len = 2;
      } else if ((c & 0xF0) == 0xE0) {
        char_len = 3;
      } else if ((c & 0xF8) == 0xF0) {
        char_len = 4;
      }
      char_len = std::min(char_len, str.size() - i);
      push_seg(str.substr(i, char_len));
      i += char_len;
    }
  } else {
    const std::string_view delim = arg_vecs[1].GetText(in_idx);
    if (delim.empty()) {
      push_seg(str);
    } else {
      size_t pos = 0;
      while (true) {
        const size_t found = str.find(delim, pos);
        if (found == std::string_view::npos) {
          push_seg(str.substr(pos));
          break;
        }
        push_seg(str.substr(pos, found - pos));
        pos = found + delim.size();
      }
    }
  }

  dst->SetValue(out_idx, Value::MakeArray(return_type, std::move(elems)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 3. Concatenation & Mutation: array_append, array_prepend, array_cat,
//    array_remove, array_replace, array_fill, trim_array
// -----------------------------------------------------------------------------

// Hints argument 0 (`elem`) from already-bound argument 1 (`arr`) when
// `array_prepend` runs with `bind_args_reverse = true`.
LogicalType HintArrayPrepend(size_t arg_idx, size_t /*total_args*/,
                             const std::vector<BoundArgInfo>& bound_so_far,
                             const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 0 && bound_so_far.size() >= 2 &&
      bound_so_far[1].type.id == TypeId::ARRAY) {
    return bound_so_far[1].type.ArrayElemType();
  }
  return LogicalType{TypeId::SQL_NULL};
}

template <bool IsPrepend>
Result<FunctionBindResult> ResolveArrayAppendPrepend(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  const size_t arr_idx = IsPrepend ? 1 : 0;
  const size_t elem_idx = IsPrepend ? 0 : 1;

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[arr_idx]);
      !st.ok()) {
    return st;
  }

  const LogicalType arr_elem = (input.args[arr_idx].type.id == TypeId::ARRAY)
                                   ? input.args[arr_idx].type.ArrayElemType()
                                   : LogicalType{TypeId::SQL_NULL};
  auto unified_res = UnifyArrayElementType(
      input.func_name, arr_elem, input.args[elem_idx].type,
      input.args[elem_idx].is_string_literal);
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType& elem_t = unified_res.value();
  const LogicalType arr_t = LogicalType::Array(elem_t);
  const bool prop_arr = (input.args[arr_idx].type.id == TypeId::SQL_NULL &&
                         input.args[elem_idx].type.id != TypeId::SQL_NULL);
  const bool prop_elem = (input.args[elem_idx].type.id == TypeId::SQL_NULL &&
                          input.args[arr_idx].type.id != TypeId::SQL_NULL);

  BoundArgAction arr_act = prop_arr
                               ? BoundArgAction::CastAndPropagate(arr_t, false)
                               : BoundArgAction::Cast(arr_t);
  BoundArgAction elem_act =
      prop_elem ? BoundArgAction::CastAndPropagate(elem_t, false)
                : BoundArgAction::Cast(elem_t);

  std::vector<BoundArgAction> actions(2);
  actions[arr_idx] = std::move(arr_act);
  actions[elem_idx] = std::move(elem_act);
  return FunctionBindResult{
      .return_type = arr_t,
      .arg_actions = std::move(actions),
  };
}

template <bool IsPrepend>
Status EvalArrayAppendPrependRow(const LogicalType& return_type,
                                 const std::vector<Vector>& arg_vecs,
                                 size_t in_idx, Vector* dst, size_t out_idx,
                                 const FunctionContext* /*ctx*/) {
  const size_t arr_idx = IsPrepend ? 1 : 0;
  const size_t elem_idx = IsPrepend ? 0 : 1;

  const Value elem_val = arg_vecs[elem_idx].GetValue(in_idx);
  if (arg_vecs[arr_idx].IsNull(in_idx)) {
    std::vector<Value> single;
    single.push_back(elem_val);
    dst->SetValue(out_idx, Value::MakeArray(return_type, std::move(single)));
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[arr_idx].GetValue(in_idx);
  const auto& src = arr_val.GetArray();
  std::vector<Value> out_elems;
  out_elems.reserve(src.size() + 1);
  if constexpr (IsPrepend) {
    out_elems.push_back(elem_val);
    out_elems.insert(out_elems.end(), src.begin(), src.end());
  } else {
    out_elems.insert(out_elems.end(), src.begin(), src.end());
    out_elems.push_back(elem_val);
  }
  dst->SetValue(out_idx, Value::MakeArray(return_type, std::move(out_elems)));
  return Status::Ok();
}

Result<FunctionBindResult> ResolveArrayCat(const ScalarFunction& /*self*/,
                                           const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function array_cat expects 2 arguments, got {}",
                          input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }
  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[1]);
      !st.ok()) {
    return st;
  }

  const LogicalType ea = (input.args[0].type.id == TypeId::ARRAY)
                             ? input.args[0].type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  const LogicalType eb = (input.args[1].type.id == TypeId::ARRAY)
                             ? input.args[1].type.ArrayElemType()
                             : LogicalType{TypeId::SQL_NULL};
  auto unified_res = UnifyArrayElementType(input.func_name, ea, eb, false);
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType arr_t = LogicalType::Array(unified_res.value());
  const bool prop_a = (input.args[0].type.id == TypeId::SQL_NULL &&
                       input.args[1].type.id != TypeId::SQL_NULL);
  const bool prop_b = (input.args[1].type.id == TypeId::SQL_NULL &&
                       input.args[0].type.id != TypeId::SQL_NULL);

  return FunctionBindResult{
      .return_type = arr_t,
      .arg_actions = {prop_a ? BoundArgAction::CastAndPropagate(arr_t, false)
                             : BoundArgAction::Cast(arr_t),
                      prop_b ? BoundArgAction::CastAndPropagate(arr_t, false)
                             : BoundArgAction::Cast(arr_t)},
  };
}

Status EvalArrayCatRow(LogicalType return_type,
                       const std::vector<Vector>& arg_vecs, size_t in_idx,
                       Vector* dst, size_t out_idx,
                       const FunctionContext* /*ctx*/) {
  const bool a_null = arg_vecs[0].IsNull(in_idx);
  const bool b_null = arg_vecs[1].IsNull(in_idx);
  if (a_null && b_null) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }
  if (a_null) {
    dst->SetValue(out_idx, arg_vecs[1].GetValue(in_idx));
    return Status::Ok();
  }
  if (b_null) {
    dst->SetValue(out_idx, arg_vecs[0].GetValue(in_idx));
    return Status::Ok();
  }

  const Value av = arg_vecs[0].GetValue(in_idx);
  const Value bv = arg_vecs[1].GetValue(in_idx);
  std::vector<Value> elems;
  elems.reserve(av.GetArray().size() + bv.GetArray().size());
  elems.insert(elems.end(), av.GetArray().begin(), av.GetArray().end());
  elems.insert(elems.end(), bv.GetArray().begin(), bv.GetArray().end());
  dst->SetValue(out_idx,
                Value::MakeArray(std::move(return_type), std::move(elems)));
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// 4. Search & Edit: array_position, array_positions, array_remove,
//    array_replace, array_fill, trim_array
// -----------------------------------------------------------------------------

LogicalType HintArrayPosition(size_t arg_idx, size_t /*total_args*/,
                              const std::vector<BoundArgInfo>& bound_so_far,
                              const LogicalType& /*expected_type*/) noexcept {
  if (arg_idx == 1 && !bound_so_far.empty() &&
      bound_so_far[0].type.id == TypeId::ARRAY) {
    return bound_so_far[0].type.ArrayElemType();
  }
  if (arg_idx == 2) {
    return LogicalType{TypeId::INT4};
  }
  return LogicalType{TypeId::SQL_NULL};
}

Result<FunctionBindResult> ResolveArrayPosition(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() < 2 || input.args.size() > 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function array_position expects 2 or 3 arguments, "
                          "got {}",
                          input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }

  const LogicalType arr_elem = (input.args[0].type.id == TypeId::ARRAY)
                                   ? input.args[0].type.ArrayElemType()
                                   : LogicalType{TypeId::SQL_NULL};
  auto unified_res =
      UnifyArrayElementType(input.func_name, arr_elem, input.args[1].type,
                            input.args[1].is_string_literal);
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType& elem_t = unified_res.value();
  if (elem_t.id != TypeId::SQL_NULL && !elem_t.IsHashable()) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "could not identify an equality operator for type {}", elem_t.Name());
  }
  const LogicalType arr_t = LogicalType::Array(elem_t);
  const bool prop_arr = (input.args[0].type.id == TypeId::SQL_NULL &&
                         input.args[1].type.id != TypeId::SQL_NULL);
  const bool prop_elem = (input.args[1].type.id == TypeId::SQL_NULL &&
                          input.args[0].type.id != TypeId::SQL_NULL);

  std::vector<BoundArgAction> actions;
  actions.reserve(input.args.size());
  actions.push_back(prop_arr ? BoundArgAction::CastAndPropagate(arr_t, false)
                             : BoundArgAction::Cast(arr_t));
  actions.push_back(prop_elem ? BoundArgAction::CastAndPropagate(elem_t, false)
                              : BoundArgAction::Cast(elem_t));

  if (input.args.size() == 3) {
    auto start_act =
        CheckIntArg(input.func_name, input.args[2], LogicalType{TypeId::INT4});
    if (!start_act.ok()) {
      return start_act.status();
    }
    actions.push_back(std::move(start_act.value()));
  }

  return FunctionBindResult{
      .return_type = LogicalType{TypeId::INT4},
      .arg_actions = std::move(actions),
  };
}

Status EvalArrayPositionRow(const LogicalType& /*return_type*/,
                            const std::vector<Vector>& arg_vecs, size_t in_idx,
                            Vector* dst, size_t out_idx,
                            const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) ||
      (arg_vecs.size() == 3 && arg_vecs[2].IsNull(in_idx))) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const int64_t start_1based =
      (arg_vecs.size() == 3)
          ? std::max<int64_t>(1,
                              static_cast<int64_t>(arg_vecs[2].GetInt4(in_idx)))
          : 1;
  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value needle = arg_vecs[1].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();

  for (size_t i = static_cast<size_t>(start_1based - 1); i < elems.size();
       ++i) {
    if (ValuesNotDistinct(elems[i], needle)) {
      dst->SetInt4(out_idx, static_cast<int32_t>(i + 1));
      return Status::Ok();
    }
  }

  dst->SetNull(out_idx);
  return Status::Ok();
}

template <bool ReturnsArrayOfInt4>
Result<FunctionBindResult> ResolveArrayElemSearchOrRemove(
    const ScalarFunction& /*self*/, const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function {} expects 2 arguments, got {}",
                          input.func_name, input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }

  const LogicalType arr_elem = (input.args[0].type.id == TypeId::ARRAY)
                                   ? input.args[0].type.ArrayElemType()
                                   : LogicalType{TypeId::SQL_NULL};
  auto unified_res =
      UnifyArrayElementType(input.func_name, arr_elem, input.args[1].type,
                            input.args[1].is_string_literal);
  if (!unified_res.ok()) {
    return unified_res.status();
  }

  const LogicalType& elem_t = unified_res.value();
  if (elem_t.id != TypeId::SQL_NULL && !elem_t.IsHashable()) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "could not identify an equality operator for type {}", elem_t.Name());
  }
  const LogicalType arr_t = LogicalType::Array(elem_t);
  const bool prop_arr = (input.args[0].type.id == TypeId::SQL_NULL &&
                         input.args[1].type.id != TypeId::SQL_NULL);
  const bool prop_elem = (input.args[1].type.id == TypeId::SQL_NULL &&
                          input.args[0].type.id != TypeId::SQL_NULL);

  return FunctionBindResult{
      .return_type = ReturnsArrayOfInt4
                         ? LogicalType::Array(LogicalType{TypeId::INT4})
                         : arr_t,
      .arg_actions = {prop_arr ? BoundArgAction::CastAndPropagate(arr_t, false)
                               : BoundArgAction::Cast(arr_t),
                      prop_elem
                          ? BoundArgAction::CastAndPropagate(elem_t, false)
                          : BoundArgAction::Cast(elem_t)},
  };
}

Status EvalArrayPositionsRow(LogicalType return_type,
                             const std::vector<Vector>& arg_vecs, size_t in_idx,
                             Vector* dst, size_t out_idx,
                             const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value needle = arg_vecs[1].GetValue(in_idx);
  const auto& elems = arr_val.GetArray();

  std::vector<Value> positions;
  for (size_t i = 0; i < elems.size(); ++i) {
    if (ValuesNotDistinct(elems[i], needle)) {
      positions.push_back(Value::MakeInt4(static_cast<int32_t>(i + 1)));
    }
  }
  dst->SetValue(out_idx,
                Value::MakeArray(std::move(return_type), std::move(positions)));
  return Status::Ok();
}

Status EvalArrayRemoveRow(LogicalType return_type,
                          const std::vector<Vector>& arg_vecs, size_t in_idx,
                          Vector* dst, size_t out_idx,
                          const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value target = arg_vecs[1].GetValue(in_idx);
  std::vector<Value> kept;
  for (const Value& e : arr_val.GetArray()) {
    if (!ValuesNotDistinct(e, target)) {
      kept.push_back(e);
    }
  }
  dst->SetValue(out_idx,
                Value::MakeArray(std::move(return_type), std::move(kept)));
  return Status::Ok();
}

Result<FunctionBindResult> ResolveArrayReplace(const ScalarFunction& /*self*/,
                                               const FunctionBindInput& input) {
  if (input.args.size() != 3) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function array_replace expects 3 arguments, got {}",
                          input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }

  const LogicalType arr_elem = (input.args[0].type.id == TypeId::ARRAY)
                                   ? input.args[0].type.ArrayElemType()
                                   : LogicalType{TypeId::SQL_NULL};
  auto u1 = UnifyArrayElementType(input.func_name, arr_elem, input.args[1].type,
                                  input.args[1].is_string_literal);
  if (!u1.ok()) {
    return u1.status();
  }
  auto u2 =
      UnifyArrayElementType(input.func_name, u1.value(), input.args[2].type,
                            input.args[2].is_string_literal);
  if (!u2.ok()) {
    return u2.status();
  }

  const LogicalType& elem_t = u2.value();
  if (elem_t.id != TypeId::SQL_NULL && !elem_t.IsHashable()) {
    return Status::Errorf(
        SqlState::UNDEFINED_FUNCTION,
        "could not identify an equality operator for type {}", elem_t.Name());
  }
  const LogicalType arr_t = LogicalType::Array(elem_t);
  const bool has_concrete = (input.args[0].type.id != TypeId::SQL_NULL) ||
                            (input.args[1].type.id != TypeId::SQL_NULL) ||
                            (input.args[2].type.id != TypeId::SQL_NULL);

  const bool prop_arr =
      has_concrete && (input.args[0].type.id == TypeId::SQL_NULL);
  const bool prop_from =
      has_concrete && (input.args[1].type.id == TypeId::SQL_NULL);
  const bool prop_to =
      has_concrete && (input.args[2].type.id == TypeId::SQL_NULL);

  return FunctionBindResult{
      .return_type = arr_t,
      .arg_actions = {prop_arr ? BoundArgAction::CastAndPropagate(arr_t, false)
                               : BoundArgAction::Cast(arr_t),
                      prop_from
                          ? BoundArgAction::CastAndPropagate(elem_t, false)
                          : BoundArgAction::Cast(elem_t),
                      prop_to ? BoundArgAction::CastAndPropagate(elem_t, false)
                              : BoundArgAction::Cast(elem_t)},
  };
}

Status EvalArrayReplaceRow(LogicalType return_type,
                           const std::vector<Vector>& arg_vecs, size_t in_idx,
                           Vector* dst, size_t out_idx,
                           const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const Value from_val = arg_vecs[1].GetValue(in_idx);
  const Value to_val = arg_vecs[2].GetValue(in_idx);
  std::vector<Value> out_elems;
  out_elems.reserve(arr_val.GetArray().size());
  for (const Value& e : arr_val.GetArray()) {
    out_elems.push_back(ValuesNotDistinct(e, from_val) ? to_val : e);
  }
  dst->SetValue(out_idx,
                Value::MakeArray(std::move(return_type), std::move(out_elems)));
  return Status::Ok();
}

LogicalType HintArrayFill(size_t arg_idx, size_t /*total_args*/,
                          const std::vector<BoundArgInfo>& /*bound_so_far*/,
                          const LogicalType& expected_type) noexcept {
  if (arg_idx == 0) {
    return (expected_type.id == TypeId::ARRAY) ? expected_type.ArrayElemType()
                                               : LogicalType{TypeId::SQL_NULL};
  }
  if (arg_idx == 1) {
    return LogicalType::Array(LogicalType{TypeId::INT4});
  }
  return LogicalType{TypeId::SQL_NULL};
}

Result<FunctionBindResult> ResolveArrayFill(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function array_fill expects 2 arguments, got {}",
                          input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[1]);
      !st.ok()) {
    return st;
  }

  if (input.args[1].type.id == TypeId::ARRAY) {
    const TypeId dt = input.args[1].type.ArrayElemType().id;
    if (dt != TypeId::INT4 && dt != TypeId::INT8 && dt != TypeId::SQL_NULL) {
      return Status::Error(SqlState::UNDEFINED_FUNCTION,
                           "array_fill second argument must be integer[]");
    }
  }

  const LogicalType elem_hint = (input.expected_type.id == TypeId::ARRAY)
                                    ? input.expected_type.ArrayElemType()
                                    : LogicalType{TypeId::SQL_NULL};
  LogicalType elem_t = input.args[0].type;
  if (elem_t.id == TypeId::SQL_NULL) {
    elem_t =
        (elem_hint.id != TypeId::SQL_NULL && elem_hint.id != TypeId::INVALID)
            ? elem_hint
            : LogicalType{TypeId::TEXT};
  }

  const LogicalType int_arr_t = LogicalType::Array(LogicalType{TypeId::INT4});
  return FunctionBindResult{
      .return_type = LogicalType::Array(elem_t),
      .arg_actions = {BoundArgAction::Cast(elem_t),
                      BoundArgAction::Cast(int_arr_t)},
  };
}

Status EvalArrayFillRow(const LogicalType& return_type,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[1].IsNull(in_idx)) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "dimension array must not be null");
  }

  const Value dims_val = arg_vecs[1].GetValue(in_idx);
  const auto& dims = dims_val.GetArray();
  if (dims.empty()) {
    dst->SetValue(out_idx, Value::MakeArray(return_type, {}));
    return Status::Ok();
  }
  if (dims.size() > 1) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "multi-dimensional array_fill is not supported");
  }
  if (dims[0].IsNull()) {
    return Status::Error(SqlState::NULL_VALUE_NOT_ALLOWED,
                         "dimension values cannot be null");
  }

  const int32_t len = dims[0].GetInt4();
  if (len < 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "array_fill dimension length cannot be negative");
  }
  if (len > kMaxArrayFillLength) {
    return Status::Errorf(SqlState::PROGRAM_LIMIT_EXCEEDED,
                          "array_fill length {} exceeds maximum {}", len,
                          kMaxArrayFillLength);
  }

  const Value elem = arg_vecs[0].GetValue(in_idx);
  std::vector<Value> out_elems(static_cast<size_t>(len), elem);
  dst->SetValue(out_idx, Value::MakeArray(return_type, std::move(out_elems)));
  return Status::Ok();
}

Result<FunctionBindResult> ResolveTrimArray(const ScalarFunction& /*self*/,
                                            const FunctionBindInput& input) {
  if (input.args.size() != 2) {
    return Status::Errorf(SqlState::UNDEFINED_FUNCTION,
                          "function trim_array expects 2 arguments, got {}",
                          input.args.size());
  }

  if (Status st = ValidateNativeArrayArg(input.func_name, input.args[0]);
      !st.ok()) {
    return st;
  }
  auto n_act =
      CheckIntArg(input.func_name, input.args[1], LogicalType{TypeId::INT4});
  if (!n_act.ok()) {
    return n_act.status();
  }

  const LogicalType ret_t = (input.args[0].type.id == TypeId::ARRAY)
                                ? input.args[0].type
                                : LogicalType::Array(LogicalType{TypeId::TEXT});

  return FunctionBindResult{
      .return_type = ret_t,
      .arg_actions = {BoundArgAction::Cast(ret_t), std::move(n_act.value())},
  };
}

Status EvalTrimArrayRow(LogicalType return_type,
                        const std::vector<Vector>& arg_vecs, size_t in_idx,
                        Vector* dst, size_t out_idx,
                        const FunctionContext* /*ctx*/) {
  if (arg_vecs[0].IsNull(in_idx) || arg_vecs[1].IsNull(in_idx)) {
    dst->SetNull(out_idx);
    return Status::Ok();
  }

  const Value arr_val = arg_vecs[0].GetValue(in_idx);
  const auto& src = arr_val.GetArray();
  const int32_t n = arg_vecs[1].GetInt4(in_idx);
  if (n < 0 || static_cast<size_t>(n) > src.size()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "number of elements to trim ({}) must be between 0 "
                          "and {}",
                          n, src.size());
  }

  const size_t keep = src.size() - static_cast<size_t>(n);
  std::vector<Value> trimmed(src.begin(),
                             src.begin() + static_cast<ptrdiff_t>(keep));
  dst->SetValue(out_idx,
                Value::MakeArray(std::move(return_type), std::move(trimmed)));
  return Status::Ok();
}

}  // namespace

void RegisterArrayFuncsBuiltins(FunctionRegistry& registry) {
  registry.RegisterScalar(ScalarFunction{
      .name = "array_length",
      .explain_name = "array_length",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintInt4Arg1,
      .resolve = &ResolveArrayDimFunc<false>,
      .eval = &RunScalarRowLoop<&EvalArrayDimLengthRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_upper",
      .explain_name = "array_upper",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintInt4Arg1,
      .resolve = &ResolveArrayDimFunc<true>,
      .eval = &RunScalarRowLoop<&EvalArrayDimLengthRow<false>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_lower",
      .explain_name = "array_lower",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintInt4Arg1,
      .resolve = &ResolveArrayDimFunc<false>,
      .eval = &RunScalarRowLoop<&EvalArrayDimLengthRow<true>>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "cardinality",
      .explain_name = "cardinality",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveUnaryNativeArray<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalCardinalityRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_ndims",
      .explain_name = "array_ndims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveUnaryNativeArray<TypeId::INT4>,
      .eval = &RunScalarRowLoop<&EvalArrayNdimsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_dims",
      .explain_name = "array_dims",
      .aliases = {},
      .min_args = 1,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .resolve = &ResolveUnaryNativeArray<TypeId::TEXT>,
      .eval = &RunScalarRowLoop<&EvalArrayDimsRow>,
      .is_strict = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_to_string",
      .explain_name = "array_to_string",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintTextAfterArg0,
      .resolve = &ResolveArrayToString,
      .eval = &RunScalarRowLoop<&EvalArrayToStringRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "string_to_array",
      .explain_name = "string_to_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintAllText,
      .resolve = &ResolveStringToArray,
      .eval = &RunScalarRowLoop<&EvalStringToArrayRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_append",
      .explain_name = "array_append",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintElemOfArg0,
      .resolve = &ResolveArrayAppendPrepend<false>,
      .eval = &RunScalarRowLoop<&EvalArrayAppendPrependRow<false>>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_prepend",
      .explain_name = "array_prepend",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayPrepend,
      .resolve = &ResolveArrayAppendPrepend<true>,
      .eval = &RunScalarRowLoop<&EvalArrayAppendPrependRow<true>>,
      .bind_args_reverse = true,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_cat",
      .explain_name = "array_cat",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayOfArg0,
      .resolve = &ResolveArrayCat,
      .eval = &RunScalarRowLoop<&EvalArrayCatRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_position",
      .explain_name = "array_position",
      .aliases = {},
      .min_args = 2,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayPosition,
      .resolve = &ResolveArrayPosition,
      .eval = &RunScalarRowLoop<&EvalArrayPositionRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_positions",
      .explain_name = "array_positions",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintElemOfArg0,
      .resolve = &ResolveArrayElemSearchOrRemove<true>,
      .eval = &RunScalarRowLoop<&EvalArrayPositionsRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_remove",
      .explain_name = "array_remove",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintElemOfArg0,
      .resolve = &ResolveArrayElemSearchOrRemove<false>,
      .eval = &RunScalarRowLoop<&EvalArrayRemoveRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_replace",
      .explain_name = "array_replace",
      .aliases = {},
      .min_args = 3,
      .max_args = 3,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintElemOfArg0,
      .resolve = &ResolveArrayReplace,
      .eval = &RunScalarRowLoop<&EvalArrayReplaceRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "array_fill",
      .explain_name = "array_fill",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintArrayFill,
      .resolve = &ResolveArrayFill,
      .eval = &RunScalarRowLoop<&EvalArrayFillRow>,
  });

  registry.RegisterScalar(ScalarFunction{
      .name = "trim_array",
      .explain_name = "trim_array",
      .aliases = {},
      .min_args = 2,
      .max_args = 2,
      .volatility = FunctionVolatility::IMMUTABLE,
      .arg_hint = &HintInt4Arg1,
      .resolve = &ResolveTrimArray,
      .eval = &RunScalarRowLoop<&EvalTrimArrayRow>,
      .is_strict = true,
  });
}

}  // namespace rocksql::function_detail
