#pragma once

// =============================================================================
// function/builtins/agg_internal.hpp — Private Helpers for Aggregate Built-Ins
// =============================================================================
//
// Internal header shared exclusively by `src/function/builtins/agg_*.cpp`.
// Do not include from outside `src/function/builtins/`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/vector.hpp"

namespace rocksql::function_detail {

// Normalizes unparameterized `NUMERIC(0, 0)` to default `(precision, scale)`.
inline LogicalType NormalizeNumericSpec(LogicalType t) noexcept {
  if (t.id == TypeId::NUMERIC && t.precision == 0 && t.scale == 0) {
    return LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                LogicalType::kDefaultNumericScale);
  }
  return t;
}

// Reads a non-NULL scalar/composite `Value` at logical row `row_idx`,
// normalizing unparameterized `NUMERIC(0, 0)` strictly before calling
// `Value::MakeNumeric` so Debug-build `precision >= 1` assertions hold.
inline Value ReadNormalizedVectorValue(const Vector& vec, size_t row_idx) {
  if (vec.type().id == TypeId::NUMERIC && vec.type().precision == 0) {
    const LogicalType num_t = NormalizeNumericSpec(vec.type());
    return Value::MakeNumeric(vec.GetNumeric(row_idx), num_t.precision,
                              num_t.scale);
  }
  return vec.GetValue(row_idx);
}

// Returns true iff `vec` is unconditionally NULL across all rows (`SQL_NULL`
// type or broadcast `CONSTANT` NULL), enabling O(1) batch aggregate no-ops.
[[nodiscard]] inline bool IsAllNullArgVector(const Vector& vec) noexcept {
  return vec.type().id == TypeId::SQL_NULL ||
         (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0));
}

// -----------------------------------------------------------------------------
// Compact Binary Serialization Primitives for Spilled Parallel Aggregate States
// -----------------------------------------------------------------------------

template <typename T>
inline void AppendPod(std::string* out, const T& val) {
  const char* ptr = reinterpret_cast<const char*>(&val);
  out->append(ptr, sizeof(T));
}

template <typename T>
inline bool ReadPod(std::string_view* sv, T* out) noexcept {
  if (sv->size() < sizeof(T)) {
    return false;
  }
  std::memcpy(out, sv->data(), sizeof(T));
  sv->remove_prefix(sizeof(T));
  return true;
}

inline void AppendBytes(std::string* out, std::string_view bytes) {
  const uint32_t len = static_cast<uint32_t>(bytes.size());
  AppendPod(out, len);
  out->append(bytes.data(), bytes.size());
}

inline bool ReadBytes(std::string_view* sv, std::string* out) {
  uint32_t len = 0;
  if (!ReadPod(sv, &len) || sv->size() < len) {
    return false;
  }
  out->assign(sv->data(), len);
  sv->remove_prefix(len);
  return true;
}

// Defined in `agg_collection.cpp` and shared with `agg_ordered.cpp`.
[[nodiscard]] uint64_t EstimateValueHeapBytes(const Value& val) noexcept;
[[nodiscard]] Status SerializeNonNullValue(const Value& val, std::string* out);
[[nodiscard]] Result<Value> DeserializeNonNullValue(
    std::string_view* sv, const LogicalType& expected_type);

}  // namespace rocksql::function_detail
