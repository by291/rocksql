#pragma once

// =============================================================================
// common/vector/type_traits.hpp — Compile-Time `TypeId` Traits & Exhaustive Visitors
// =============================================================================
//
// Centralizes the mapping between runtime `TypeId` tags and their compile-time
// C++ representations across RockSQL's columnar `Vector`, `RowLayout`, and
// `Value` layers:
//
//   - `VectorStorageType`: Physical element type inside `VectorBuffer::data`
//     and `RowLayout` fixed-width slots (`uint8_t` for `BOOLEAN`, `int32_t` for
//     `INT4`/`DATE`, `int64_t` for `INT8`/`TIMESTAMP`/`TIMESTAMPTZ`, `double`
//     for `FLOAT8`, `Int128` for `NUMERIC`, `PgInterval` for `INTERVAL`,
//     `PgUuid` for `UUID`, `std::string_view` for `TEXT`/`BYTEA`/`JSONB`,
//     `ListEntry` for `ARRAY`, `void` for `STRUCT`/`SQL_NULL`/`INVALID`).
//   - `ValueType`: Boxed scalar/composite representation inside `Value`
//     (`bool` for `BOOLEAN`, `std::string` for `TEXT`/`BYTEA`/`JSONB`,
//     `std::vector<Value>` for `ARRAY`/`STRUCT`).
//   - `kIsFixedWidth`, `kIsVarLenBytes`, `kIsComposite`, `kFixedByteSize`,
//     `kCompactSlotBytes`: Compile-time layout predicates replacing ad-hoc
//     17-arm `switch (type.id)` ladders in `vector.cpp` and
//     `tuple_data_collection.cpp`.
//   - `VisitType` / `VisitFixedType`: Zero-overhead exhaustive dispatchers
//     passing `TypeTag<T>` to a generic lambda.
// =============================================================================

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// Forward declaration so `TypeTraits<TypeId::ARRAY>` can name `ListEntry`
// without pulling `common/vector/vector.hpp` into `common/vector/type_traits.hpp`.
struct ListEntry;

// Compact string slot byte width shared by `RowLayout` varlen/composite cells.
inline constexpr size_t kCompactStringSlotBytes = 16;

// Primary template (specialized exhaustively for all 17 `TypeId` enumerators).
template <TypeId T>
struct TypeTraits;

// Compile-time carrier passed to `VisitType` / `VisitFixedType` callbacks.
template <TypeId T>
struct TypeTag {
  static constexpr TypeId value = T;
  using Traits = TypeTraits<T>;
};

// -----------------------------------------------------------------------------
// Fixed-Width Scalar Specializations (10 Types)
// -----------------------------------------------------------------------------

template <>
struct TypeTraits<TypeId::BOOLEAN> {
  static constexpr TypeId kTypeId = TypeId::BOOLEAN;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  // `Vector` and `RowLayout` store `BOOLEAN` as `uint8_t` (`0` / `1`) to avoid
  // `std::vector<bool>` bit-proxy pitfalls, whereas `Value` boxes `bool`.
  using VectorStorageType = uint8_t;
  using ValueType = bool;

  static constexpr size_t kFixedByteSize = sizeof(uint8_t);
  static constexpr size_t kCompactSlotBytes = sizeof(uint8_t);

  [[nodiscard]] static uint8_t ReadFromValue(const Value& v) noexcept {
    return v.GetBool() ? uint8_t{1} : uint8_t{0};
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       uint8_t raw) {
    return Value::MakeBool(raw != 0);
  }
};

template <>
struct TypeTraits<TypeId::INT4> {
  static constexpr TypeId kTypeId = TypeId::INT4;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = int32_t;
  using ValueType = int32_t;

  static constexpr size_t kFixedByteSize = sizeof(int32_t);
  static constexpr size_t kCompactSlotBytes = sizeof(int32_t);

  [[nodiscard]] static int32_t ReadFromValue(const Value& v) noexcept {
    return v.GetInt4();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       int32_t raw) {
    return Value::MakeInt4(raw);
  }
};

template <>
struct TypeTraits<TypeId::INT8> {
  static constexpr TypeId kTypeId = TypeId::INT8;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = int64_t;
  using ValueType = int64_t;

  static constexpr size_t kFixedByteSize = sizeof(int64_t);
  static constexpr size_t kCompactSlotBytes = sizeof(int64_t);

  [[nodiscard]] static int64_t ReadFromValue(const Value& v) noexcept {
    return v.GetInt8();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       int64_t raw) {
    return Value::MakeInt8(raw);
  }
};

template <>
struct TypeTraits<TypeId::FLOAT8> {
  static constexpr TypeId kTypeId = TypeId::FLOAT8;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = double;
  using ValueType = double;

  static constexpr size_t kFixedByteSize = sizeof(double);
  static constexpr size_t kCompactSlotBytes = sizeof(double);

  [[nodiscard]] static double ReadFromValue(const Value& v) noexcept {
    return v.GetFloat8();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       double raw) {
    return Value::MakeFloat8(raw);
  }
};

template <>
struct TypeTraits<TypeId::NUMERIC> {
  static constexpr TypeId kTypeId = TypeId::NUMERIC;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = Int128;
  using ValueType = Int128;

  static constexpr size_t kFixedByteSize = sizeof(Int128);
  static constexpr size_t kCompactSlotBytes = sizeof(Int128);

  [[nodiscard]] static Int128 ReadFromValue(const Value& v) noexcept {
    return v.GetNumeric();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& type, Int128 raw) {
    return Value::MakeNumeric(raw, type.precision, type.scale);
  }
};

template <>
struct TypeTraits<TypeId::DATE> {
  static constexpr TypeId kTypeId = TypeId::DATE;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = int32_t;
  using ValueType = int32_t;

  static constexpr size_t kFixedByteSize = sizeof(int32_t);
  static constexpr size_t kCompactSlotBytes = sizeof(int32_t);

  [[nodiscard]] static int32_t ReadFromValue(const Value& v) noexcept {
    return v.GetDate();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       int32_t raw) {
    return Value::MakeDate(raw);
  }
};

template <>
struct TypeTraits<TypeId::TIMESTAMP> {
  static constexpr TypeId kTypeId = TypeId::TIMESTAMP;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = int64_t;
  using ValueType = int64_t;

  static constexpr size_t kFixedByteSize = sizeof(int64_t);
  static constexpr size_t kCompactSlotBytes = sizeof(int64_t);

  [[nodiscard]] static int64_t ReadFromValue(const Value& v) noexcept {
    return v.GetTimestamp();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       int64_t raw) {
    return Value::MakeTimestamp(raw);
  }
};

template <>
struct TypeTraits<TypeId::TIMESTAMPTZ> {
  static constexpr TypeId kTypeId = TypeId::TIMESTAMPTZ;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = int64_t;
  using ValueType = int64_t;

  static constexpr size_t kFixedByteSize = sizeof(int64_t);
  static constexpr size_t kCompactSlotBytes = sizeof(int64_t);

  [[nodiscard]] static int64_t ReadFromValue(const Value& v) noexcept {
    return v.GetTimestampTz();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       int64_t raw) {
    return Value::MakeTimestampTz(raw);
  }
};

template <>
struct TypeTraits<TypeId::INTERVAL> {
  static constexpr TypeId kTypeId = TypeId::INTERVAL;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = PgInterval;
  using ValueType = PgInterval;

  static constexpr size_t kFixedByteSize = sizeof(PgInterval);
  static constexpr size_t kCompactSlotBytes = sizeof(PgInterval);

  [[nodiscard]] static PgInterval ReadFromValue(const Value& v) noexcept {
    return v.GetInterval();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       PgInterval raw) {
    return Value::MakeInterval(raw);
  }
};

template <>
struct TypeTraits<TypeId::UUID> {
  static constexpr TypeId kTypeId = TypeId::UUID;
  static constexpr bool kIsFixedWidth = true;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = PgUuid;
  using ValueType = PgUuid;

  static constexpr size_t kFixedByteSize = sizeof(PgUuid);
  static constexpr size_t kCompactSlotBytes = sizeof(PgUuid);

  [[nodiscard]] static PgUuid ReadFromValue(const Value& v) noexcept {
    return v.GetUuid();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       PgUuid raw) {
    return Value::MakeUuid(raw);
  }
};

// -----------------------------------------------------------------------------
// Variable-Length Byte-Buffer Specializations (3 Types)
// -----------------------------------------------------------------------------

template <>
struct TypeTraits<TypeId::TEXT> {
  static constexpr TypeId kTypeId = TypeId::TEXT;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = true;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = std::string_view;
  using ValueType = std::string;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;

  [[nodiscard]] static std::string_view ReadFromValue(const Value& v) noexcept {
    return v.GetText();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       std::string_view raw) {
    return Value::MakeText(std::string(raw));
  }
};

template <>
struct TypeTraits<TypeId::BYTEA> {
  static constexpr TypeId kTypeId = TypeId::BYTEA;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = true;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = std::string_view;
  using ValueType = std::string;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;

  [[nodiscard]] static std::string_view ReadFromValue(const Value& v) noexcept {
    return v.GetBytea();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       std::string_view raw) {
    return Value::MakeBytea(std::string(raw));
  }
};

template <>
struct TypeTraits<TypeId::JSONB> {
  static constexpr TypeId kTypeId = TypeId::JSONB;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = true;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = std::string_view;
  using ValueType = std::string;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;

  [[nodiscard]] static std::string_view ReadFromValue(const Value& v) noexcept {
    return v.GetJsonb();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       std::string_view raw) {
    return Value::MakeJsonb(std::string(raw));
  }
};

template <>
struct TypeTraits<TypeId::JSONPATH> {
  static constexpr TypeId kTypeId = TypeId::JSONPATH;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = true;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = std::string_view;
  using ValueType = std::string;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;

  [[nodiscard]] static std::string_view ReadFromValue(const Value& v) noexcept {
    return v.GetJsonpath();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& /*type*/,
                                       std::string_view raw) {
    return Value::MakeJsonpath(std::string(raw));
  }
};

template <>
struct TypeTraits<TypeId::VECTOR> {
  static constexpr TypeId kTypeId = TypeId::VECTOR;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = true;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = std::string_view;
  using ValueType = std::string;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;

  [[nodiscard]] static std::string_view ReadFromValue(const Value& v) noexcept {
    return v.GetVectorBytes();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& type,
                                       std::string_view raw) {
    return Value::MakeVector(std::string(raw), type.vector_dim);
  }
};

template <>
struct TypeTraits<TypeId::GEOMETRY> {
  static constexpr TypeId kTypeId = TypeId::GEOMETRY;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = true;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = std::string_view;
  using ValueType = std::string;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;

  [[nodiscard]] static std::string_view ReadFromValue(const Value& v) noexcept {
    return v.GetGeometryBytes();
  }
  [[nodiscard]] static Value MakeValue(const LogicalType& type,
                                       std::string_view raw) {
    return Value::MakeGeometry(std::string(raw), type.GeomSubtype(),
                               type.GeomSrid());
  }
};

// -----------------------------------------------------------------------------
// Composite & Sentinel Specializations (4 Types)
// -----------------------------------------------------------------------------

template <>
struct TypeTraits<TypeId::ARRAY> {
  static constexpr TypeId kTypeId = TypeId::ARRAY;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = true;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = ListEntry;
  using ValueType = std::vector<Value>;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;
};

template <>
struct TypeTraits<TypeId::STRUCT> {
  static constexpr TypeId kTypeId = TypeId::STRUCT;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = true;
  static constexpr bool kIsNullOrInvalid = false;

  using VectorStorageType = void;
  using ValueType = std::vector<Value>;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = kCompactStringSlotBytes;
};

template <>
struct TypeTraits<TypeId::SQL_NULL> {
  static constexpr TypeId kTypeId = TypeId::SQL_NULL;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = true;

  using VectorStorageType = void;
  using ValueType = std::monostate;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = 0;
};

template <>
struct TypeTraits<TypeId::INVALID> {
  static constexpr TypeId kTypeId = TypeId::INVALID;
  static constexpr bool kIsFixedWidth = false;
  static constexpr bool kIsVarLenBytes = false;
  static constexpr bool kIsComposite = false;
  static constexpr bool kIsNullOrInvalid = true;

  using VectorStorageType = void;
  using ValueType = std::monostate;

  static constexpr size_t kFixedByteSize = 0;
  static constexpr size_t kCompactSlotBytes = 0;
};

// -----------------------------------------------------------------------------
// Exhaustive Runtime-to-Compile-Time Type Dispatchers
// -----------------------------------------------------------------------------

// Dispatches any `TypeId` to `fn(TypeTag<T>{})`, preserving its return value.
template <typename Visitor>
constexpr decltype(auto) VisitType(TypeId id, Visitor&& fn) {
  switch (id) {
    case TypeId::BOOLEAN:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::BOOLEAN>{});
    case TypeId::INT4:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::INT4>{});
    case TypeId::INT8:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::INT8>{});
    case TypeId::FLOAT8:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::FLOAT8>{});
    case TypeId::TEXT:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::TEXT>{});
    case TypeId::NUMERIC:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::NUMERIC>{});
    case TypeId::DATE:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::DATE>{});
    case TypeId::TIMESTAMP:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::TIMESTAMP>{});
    case TypeId::TIMESTAMPTZ:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::TIMESTAMPTZ>{});
    case TypeId::INTERVAL:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::INTERVAL>{});
    case TypeId::UUID:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::UUID>{});
    case TypeId::BYTEA:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::BYTEA>{});
    case TypeId::JSONB:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::JSONB>{});
    case TypeId::JSONPATH:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::JSONPATH>{});
    case TypeId::VECTOR:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::VECTOR>{});
    case TypeId::GEOMETRY:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::GEOMETRY>{});
    case TypeId::ARRAY:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::ARRAY>{});
    case TypeId::STRUCT:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::STRUCT>{});
    case TypeId::SQL_NULL:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::SQL_NULL>{});
    case TypeId::INVALID:
      return std::forward<Visitor>(fn)(TypeTag<TypeId::INVALID>{});
  }
  return std::forward<Visitor>(fn)(TypeTag<TypeId::INVALID>{});
}

// Dispatches the 10 fixed-width scalar `TypeId`s to `fn(TypeTag<T>{})`,
// returning `true` if `id` was fixed-width and handled, or `false` for varlen,
// composite, `SQL_NULL`, or `INVALID` types.
template <typename Visitor>
constexpr bool VisitFixedType(TypeId id, Visitor&& fn) {
  switch (id) {
    case TypeId::BOOLEAN:
      std::forward<Visitor>(fn)(TypeTag<TypeId::BOOLEAN>{});
      return true;
    case TypeId::INT4:
      std::forward<Visitor>(fn)(TypeTag<TypeId::INT4>{});
      return true;
    case TypeId::INT8:
      std::forward<Visitor>(fn)(TypeTag<TypeId::INT8>{});
      return true;
    case TypeId::FLOAT8:
      std::forward<Visitor>(fn)(TypeTag<TypeId::FLOAT8>{});
      return true;
    case TypeId::NUMERIC:
      std::forward<Visitor>(fn)(TypeTag<TypeId::NUMERIC>{});
      return true;
    case TypeId::DATE:
      std::forward<Visitor>(fn)(TypeTag<TypeId::DATE>{});
      return true;
    case TypeId::TIMESTAMP:
      std::forward<Visitor>(fn)(TypeTag<TypeId::TIMESTAMP>{});
      return true;
    case TypeId::TIMESTAMPTZ:
      std::forward<Visitor>(fn)(TypeTag<TypeId::TIMESTAMPTZ>{});
      return true;
    case TypeId::INTERVAL:
      std::forward<Visitor>(fn)(TypeTag<TypeId::INTERVAL>{});
      return true;
    case TypeId::UUID:
      std::forward<Visitor>(fn)(TypeTag<TypeId::UUID>{});
      return true;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }
  return false;
}

}  // namespace rocksql
