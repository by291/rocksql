// =============================================================================
// runtime/tuple_data_internal.hpp — Private RowLayout & TupleData Helpers
// =============================================================================
//
// Strictly private to `src/runtime/{row_layout,row_layout_codec,
// tuple_data_collection}.cpp` (enforced by `scripts/check_layer_deps.py`
// Rule 2ac). Never included by public headers, upper layers, or tests.
//
// Holds tiny hot-path POD, alignment, comparison, and vector-cell helpers
// shared across compact row layout, hashing/serialization, and block storage.
// =============================================================================

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/types/composite_codec.hpp"
#include "common/types/value_compare.hpp"
#include "common/vector/type_traits.hpp"
#include "runtime/tuple_data_collection.hpp"

namespace rocksql::tuple_data_detail {

// Rounds `value` up to a multiple of `alignment` (power of two).
[[nodiscard]] constexpr size_t AlignUp(size_t value,
                                       size_t alignment) noexcept {
  return (value + (alignment - 1)) & ~(alignment - 1);
}

// Strict-aliasing and unaligned-access safe POD readers/writers.
template <typename T>
[[nodiscard]] inline T ReadPod(const uint8_t* ptr) noexcept {
  T value;
  std::memcpy(static_cast<void*>(&value), ptr, sizeof(T));
  return value;
}

template <typename T>
inline void WritePod(uint8_t* ptr, const T& value) noexcept {
  std::memcpy(ptr, static_cast<const void*>(&value), sizeof(T));
}

template <TypeId T>
[[nodiscard]] inline int CompareNonNullFixed(
    typename TypeTraits<T>::VectorStorageType a,
    typename TypeTraits<T>::VectorStorageType b) noexcept {
  if constexpr (T == TypeId::BOOLEAN) {
    const bool ba = (a != 0);
    const bool bb = (b != 0);
    return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
  } else if constexpr (T == TypeId::FLOAT8) {
    return CompareFloat8Pg(a, b);
  } else if constexpr (T == TypeId::INTERVAL) {
    return ComparePgInterval(a, b);
  } else if constexpr (T == TypeId::UUID) {
    return ComparePgUuid(a, b);
  } else {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  }
}

template <TypeId T>
[[nodiscard]] inline bool EqualNonNullFixed(
    typename TypeTraits<T>::VectorStorageType a,
    typename TypeTraits<T>::VectorStorageType b) noexcept {
  if constexpr (T == TypeId::BOOLEAN) {
    return (a != 0) == (b != 0);
  } else if constexpr (T == TypeId::FLOAT8) {
    return CompareFloat8Pg(a, b) == 0;
  } else if constexpr (T == TypeId::INTERVAL) {
    return ComparePgInterval(a, b) == 0;
  } else {
    return a == b;
  }
}

template <TypeId T>
[[nodiscard]] inline typename TypeTraits<T>::VectorStorageType ReadVectorFixed(
    const Vector& vec, size_t row_idx) noexcept {
  using StorageT = typename TypeTraits<T>::VectorStorageType;
  return vec.GetData<StorageT>()[vec.PhysicalIndex(row_idx)];
}

template <TypeId T>
inline void WriteVectorFixed(Vector* dst_vec, size_t dst_row,
                             typename TypeTraits<T>::VectorStorageType val) {
  using StorageT = typename TypeTraits<T>::VectorStorageType;
  if constexpr (T == TypeId::BOOLEAN) {
    dst_vec->SetBool(dst_row, val != 0);
  } else {
    StorageT* data = dst_vec->GetData<StorageT>();
    const size_t phys = dst_vec->PhysicalIndex(dst_row);
    data[phys] = val;
    dst_vec->validity().SetValid(phys);
  }
}

[[nodiscard]] inline std::string_view ReadVectorVarLen(
    const Vector& vec, size_t row_idx) noexcept {
  return vec.GetData<std::string_view>()[vec.PhysicalIndex(row_idx)];
}

[[nodiscard]] inline Value DecodeCompactComposite(const LogicalType& type,
                                                  std::string_view bytes) {
  auto res = DecodeCompositeCell(type, bytes);
  assert(res.ok() && "Corrupt composite cell in compact row");
  return res.ok() ? std::move(res).value() : Value::Null(type);
}

[[nodiscard]] inline int CompareUnsignedBytes(std::string_view a,
                                              std::string_view b) noexcept {
  const size_t min_len = std::min(a.size(), b.size());
  if (min_len > 0) {
    const int cmp = std::memcmp(a.data(), b.data(), min_len);
    if (cmp != 0) {
      return (cmp < 0) ? -1 : 1;
    }
  }
  return (a.size() < b.size()) ? -1 : ((a.size() > b.size()) ? 1 : 0);
}

// Writes a single raw fixed-width or varlen value from compact row `row` at
// column `col` into `dst_vec` at `dst_row`.
void WriteCompactCellToVector(const RowLayout& layout, const uint8_t* row,
                              size_t col, Vector* dst_vec, size_t dst_row);

}  // namespace rocksql::tuple_data_detail
