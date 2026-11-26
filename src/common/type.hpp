#pragma once

// =============================================================================
// common/type.hpp — Logical SQL Type System & PostgreSQL OID Mappings
// =============================================================================
//
// Separates the compact TypeId tag (used in variant dispatch, key encoding, and
// vector storage layouts) from LogicalType, which will later carry type
// modifiers such as NUMERIC(precision, scale) in Milestone 3 without breaking
// M1/M2 interfaces.
// =============================================================================

#include <cstdint>
#include <string>

namespace rocksql {

// Compact enum identifying each built-in SQL data type supported by RockSQL.
// - INVALID: sentinel for unresolved expressions or incompatible type pairs.
// - SQL_NULL: untyped SQL `NULL` literal before contextual coercion in Binder.
enum class TypeId : uint8_t {
  INVALID = 0,
  SQL_NULL,
  BOOLEAN,
  INT4,
  INT8,
  FLOAT8,
  TEXT
};

// Represents a SQL column or expression type together with PostgreSQL metadata.
// Aggregate initialization `LogicalType{TypeId::INT4}` and `{TypeId::INT4}` is
// intentionally preserved by keeping no user-declared constructors.
struct LogicalType {
  TypeId id = TypeId::INVALID;

  // Returns the PostgreSQL `pg_type.oid` sent in RowDescription ('T') messages
  // so clients (`psql`, `libpq`) interpret text-encoded DataRow payloads cleanly.
  //   BOOL=16, INT8=20, INT4=23, TEXT=25, FLOAT8=701, UNKNOWN=705.
  [[nodiscard]] constexpr uint32_t PgOid() const noexcept {
    switch (id) {
      case TypeId::BOOLEAN:
        return 16;
      case TypeId::INT8:
        return 20;
      case TypeId::INT4:
        return 23;
      case TypeId::TEXT:
        return 25;
      case TypeId::FLOAT8:
        return 701;
      case TypeId::SQL_NULL:
        return 705;  // PG UNKNOWNOID for untyped NULL/unknown constants
      case TypeId::INVALID:
        return 0;    // PG InvalidOid
    }
    return 0;
  }

  // Canonical human-readable type name for diagnostics, EXPLAIN, and logs.
  [[nodiscard]] std::string Name() const {
    switch (id) {
      case TypeId::INVALID:
        return "INVALID";
      case TypeId::SQL_NULL:
        return "NULL";
      case TypeId::BOOLEAN:
        return "BOOLEAN";
      case TypeId::INT4:
        return "INT4";
      case TypeId::INT8:
        return "INT8";
      case TypeId::FLOAT8:
        return "FLOAT8";
      case TypeId::TEXT:
        return "TEXT";
    }
    return "INVALID";
  }

  // True for arithmetic numeric types (INT4, INT8, FLOAT8).
  [[nodiscard]] constexpr bool IsNumeric() const noexcept {
    return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::FLOAT8;
  }

  constexpr bool operator==(const LogicalType& other) const noexcept = default;
};

// Computes the narrowest implicit supertype shared by two operand types in
// binary operations (comparisons, arithmetic, CASE branches):
//   - SQL_NULL + T -> T  (untyped NULL adopts its peer's concrete type)
//   - INT4 + INT8  -> INT8
//   - INT* + FLOAT8 -> FLOAT8
//   - Incompatible pairs (e.g. BOOLEAN + INT4, TEXT + INT4) -> INVALID.
[[nodiscard]] constexpr LogicalType CommonSuperType(LogicalType a,
                                                    LogicalType b) noexcept {
  if (a.id == TypeId::INVALID || b.id == TypeId::INVALID) {
    return LogicalType{TypeId::INVALID};
  }

  if (a.id == b.id) {
    return a;
  }

  if (a.id == TypeId::SQL_NULL) {
    return b;
  }
  if (b.id == TypeId::SQL_NULL) {
    return a;
  }

  // Widening numeric promotion lattice: INT4 -> INT8 -> FLOAT8.
  if (a.IsNumeric() && b.IsNumeric()) {
    if (a.id == TypeId::FLOAT8 || b.id == TypeId::FLOAT8) {
      return LogicalType{TypeId::FLOAT8};
    }
    if (a.id == TypeId::INT8 || b.id == TypeId::INT8) {
      return LogicalType{TypeId::INT8};
    }
    return LogicalType{TypeId::INT4};
  }

  return LogicalType{TypeId::INVALID};
}

}  // namespace rocksql
