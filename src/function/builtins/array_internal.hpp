#pragma once

// =============================================================================
// function/builtins/array_internal.hpp — Private Helpers for Array Built-Ins
// =============================================================================
//
// Internal header shared exclusively by `src/function/builtins/array_ops.cpp`
// and `src/function/builtins/array_funcs.cpp`. Do not include from outside
// `src/function/builtins/`.
// =============================================================================

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "function/function_bind.hpp"

namespace rocksql::function_detail {

// Resolves a unified element type across an array operand and an element
// operand (or two array element types), handling untyped `SQL_NULL` and bare
// string literals (`unknown` in PostgreSQL).
inline Result<LogicalType> UnifyArrayElementType(
    std::string_view func_name, const LogicalType& arr_elem_type,
    const LogicalType& elem_type, bool elem_is_string_lit) {
  if (arr_elem_type.id == TypeId::SQL_NULL &&
      elem_type.id == TypeId::SQL_NULL) {
    return LogicalType{TypeId::TEXT};
  }
  if (arr_elem_type.id == TypeId::SQL_NULL) {
    return elem_type;
  }
  if (elem_type.id == TypeId::SQL_NULL) {
    return arr_elem_type;
  }

  if (elem_is_string_lit && elem_type.id == TypeId::TEXT &&
      arr_elem_type.id != TypeId::TEXT) {
    return arr_elem_type;
  }

  const LogicalType common = CommonSuperType(arr_elem_type, elem_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + std::string(func_name) +
                             " cannot combine element types " +
                             arr_elem_type.Name() + " and " + elem_type.Name());
  }
  return common;
}

// Validates that an argument is a native `ARRAY<T>` or untyped `SQL_NULL`.
inline Status ValidateNativeArrayArg(std::string_view func_name,
                                     const BoundArgInfo& arg) {
  if (arg.type.id != TypeId::ARRAY && arg.type.id != TypeId::SQL_NULL) {
    return Status::Error(SqlState::UNDEFINED_FUNCTION,
                         "function " + std::string(func_name) + "(" +
                             arg.type.Name() + ") does not exist");
  }
  return Status::Ok();
}

// Hints argument 1 with argument 0's concrete `ARRAY<T>` type (used by
// `array_cat`, `array_contains`, `array_contained_by`, `array_overlap`).
inline LogicalType HintArrayOfArg0(
    size_t arg_idx, size_t /*total_args*/,
    const std::vector<BoundArgInfo>& bound_so_far,
    LogicalType /*expected_type*/) noexcept {
  if (arg_idx == 1 && !bound_so_far.empty() &&
      bound_so_far[0].type.id == TypeId::ARRAY) {
    return bound_so_far[0].type;
  }
  return LogicalType{TypeId::SQL_NULL};
}

// Hints arguments `>= 1` with argument 0's `ArrayElemType()` (used by
// `array_append`, `array_positions`, `array_remove`, `array_replace`).
inline LogicalType HintElemOfArg0(size_t arg_idx, size_t /*total_args*/,
                                  const std::vector<BoundArgInfo>& bound_so_far,
                                  LogicalType /*expected_type*/) noexcept {
  if (arg_idx >= 1 && !bound_so_far.empty() &&
      bound_so_far[0].type.id == TypeId::ARRAY) {
    return bound_so_far[0].type.ArrayElemType();
  }
  return LogicalType{TypeId::SQL_NULL};
}

}  // namespace rocksql::function_detail
