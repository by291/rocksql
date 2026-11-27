#pragma once

// =============================================================================
// common/type.hpp — Logical SQL Type System & PostgreSQL OID Mappings
// =============================================================================
//
// Separates the compact TypeId tag (used in variant dispatch, key encoding, and
// vector storage layouts) from LogicalType, which carries fixed-point
// precision/scale modifiers for NUMERIC(p, s) while preserving M1/M2 aggregate
// initialization syntax (`LogicalType{TypeId::INT4}`, `{TypeId::TEXT}`).
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

namespace rocksql {

// Ruling M3-1: Wrap GCC/Clang 128-bit integer extensions with `__extension__`
// so `-Wpedantic` under ISO C++20 emits zero diagnostics across Apple Clang
// and GCC. All engine modules MUST use `Int128` / `UInt128` rather than bare
// `__int128`.
__extension__ using Int128 = __int128;
__extension__ using UInt128 = unsigned __int128;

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
  TEXT,
  NUMERIC,
  DATE,
  TIMESTAMP
};

// Relational join kinds shared across Parser AST, Binder IR, Logical/Physical
// plans, and Execution operators (`SEMI` and `ANTI` emit left-only schemas).
enum class JoinType {
  INNER,
  LEFT,
  RIGHT,
  FULL,
  CROSS,
  SEMI,
  ANTI
};

// Represents a SQL column or expression type together with PostgreSQL metadata
// and optional fixed-point modifiers (`precision`, `scale` for `NUMERIC`).
// Aggregate initialization `LogicalType{TypeId::INT4}` and `{TypeId::INT4}` is
// intentionally preserved by keeping no user-declared constructors and
// defaulting `precision` / `scale` after `id`.
struct LogicalType {
  static constexpr uint8_t kMaxNumericPrecision = 38;
  static constexpr uint8_t kDefaultNumericPrecision = 18;
  static constexpr uint8_t kDefaultNumericScale = 6;

  TypeId id = TypeId::INVALID;
  uint8_t precision = 0;
  uint8_t scale = 0;

  // Factory for parameterized fixed-point `NUMERIC(p, s)`. Bare `NUMERIC` in
  // SQL defaults to `(18, 6)` per RockSQL specification §6.1.
  [[nodiscard]] static constexpr LogicalType Numeric(
      uint8_t p = kDefaultNumericPrecision,
      uint8_t s = kDefaultNumericScale) noexcept {
    return LogicalType{TypeId::NUMERIC, p, s};
  }

  // Validates fixed-point bounds: `1 <= p <= 38` (all values < 10^38 fit inside
  // signed 128-bit integers since 2^127 - 1 ≈ 1.70e38) and `0 <= s <= p`.
  [[nodiscard]] static constexpr bool IsValidNumericSpec(uint8_t p,
                                                         uint8_t s) noexcept {
    return p >= 1 && p <= kMaxNumericPrecision && s <= p;
  }

  // Returns the PostgreSQL `pg_type.oid` sent in RowDescription ('T') messages
  // so clients (`psql`, `libpq`) interpret text-encoded DataRow payloads cleanly.
  //   BOOL=16, INT8=20, INT4=23, TEXT=25, FLOAT8=701, UNKNOWN=705,
  //   DATE=1082, TIMESTAMP=1114, NUMERIC=1700.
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
      case TypeId::DATE:
        return 1082;
      case TypeId::TIMESTAMP:
        return 1114;
      case TypeId::NUMERIC:
        return 1700;
      case TypeId::INVALID:
        return 0;  // PG InvalidOid
    }
    return 0;
  }

  // Inverse mapping from PostgreSQL `pg_type.oid` (received in Extended Query
  // `Parse` parameter type hints) to RockSQL `LogicalType`.
  //   - `0` -> `SQL_NULL` (unspecified parameter type hint; inferred by Binder)
  //   - `20`, `26` (`oid`) -> `INT8` (Ruling M4-1: unsigned 32-bit PG OIDs fit
  //     losslessly in signed 64-bit `INT8`)
  //   - `21` (`int2`), `23` (`int4`) -> `INT4`
  //   - `18` (`char`), `19` (`name`), `25` (`text`), `1042` (`bpchar`),
  //     `1043` (`varchar`) -> `TEXT`
  //   - `700` (`float4`), `701` (`float8`) -> `FLOAT8`
  //   - `1082` -> `DATE`, `1114` -> `TIMESTAMP`, `1700` -> `NUMERIC(18, 6)`
  //   - Any unsupported OID -> `INVALID`
  [[nodiscard]] static constexpr LogicalType FromPgOid(uint32_t oid) noexcept {
    switch (oid) {
      case 0:
        return LogicalType{TypeId::SQL_NULL};
      case 16:
        return LogicalType{TypeId::BOOLEAN};
      case 20:
      case 26:
        return LogicalType{TypeId::INT8};
      case 21:
      case 23:
        return LogicalType{TypeId::INT4};
      case 18:
      case 19:
      case 25:
      case 1042:
      case 1043:
        return LogicalType{TypeId::TEXT};
      case 700:
      case 701:
        return LogicalType{TypeId::FLOAT8};
      case 1082:
        return LogicalType{TypeId::DATE};
      case 1114:
        return LogicalType{TypeId::TIMESTAMP};
      case 1700:
        return Numeric();
      default:
        return LogicalType{TypeId::INVALID};
    }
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
      case TypeId::NUMERIC:
        if (precision == 0) {
          return "NUMERIC";
        }
        return "NUMERIC(" + std::to_string(precision) + "," +
               std::to_string(scale) + ")";
      case TypeId::DATE:
        return "DATE";
      case TypeId::TIMESTAMP:
        return "TIMESTAMP";
    }
    return "INVALID";
  }

  // True for arithmetic numeric types (INT4, INT8, NUMERIC, FLOAT8).
  [[nodiscard]] constexpr bool IsNumeric() const noexcept {
    return id == TypeId::INT4 || id == TypeId::INT8 ||
           id == TypeId::NUMERIC || id == TypeId::FLOAT8;
  }

  constexpr bool operator==(const LogicalType& other) const noexcept = default;
};

// Computes the narrowest implicit supertype shared by two operand types in
// binary operations (comparisons, arithmetic, CASE branches):
//   - SQL_NULL + T -> T  (untyped NULL adopts its peer's concrete type)
//   - Numeric lattice: INT4 -> INT8 -> NUMERIC(p,s) -> FLOAT8
//       * INT4 promotes as NUMERIC(10, 0) when combined with NUMERIC(p, s)
//       * INT8 promotes as NUMERIC(19, 0) when combined with NUMERIC(p, s)
//       * NUMERIC(p1, s1) + NUMERIC(p2, s2) ->
//           NUMERIC(min(38, max(p1 - s1, p2 - s2) + max(s1, s2)), max(s1, s2))
//   - Temporal promotion: DATE + TIMESTAMP -> TIMESTAMP
//   - Incompatible pairs (e.g. BOOLEAN + INT4, DATE + INT4) -> INVALID.
[[nodiscard]] constexpr LogicalType CommonSuperType(LogicalType a,
                                                    LogicalType b) noexcept {
  if (a.id == TypeId::INVALID || b.id == TypeId::INVALID) {
    return LogicalType{TypeId::INVALID};
  }

  if (a.id == TypeId::SQL_NULL) {
    return b;
  }
  if (b.id == TypeId::SQL_NULL) {
    return a;
  }

  if (a.id == b.id) {
    if (a.id != TypeId::NUMERIC || a == b) {
      return a;
    }
  }

  // Temporal promotion: DATE widens implicitly to TIMESTAMP at 00:00:00.
  if ((a.id == TypeId::DATE && b.id == TypeId::TIMESTAMP) ||
      (a.id == TypeId::TIMESTAMP && b.id == TypeId::DATE)) {
    return LogicalType{TypeId::TIMESTAMP};
  }

  // Widening numeric promotion lattice: INT4 -> INT8 -> NUMERIC -> FLOAT8.
  if (a.IsNumeric() && b.IsNumeric()) {
    if (a.id == TypeId::FLOAT8 || b.id == TypeId::FLOAT8) {
      return LogicalType{TypeId::FLOAT8};
    }

    if (a.id == TypeId::NUMERIC || b.id == TypeId::NUMERIC) {
      auto effective_ps = [](LogicalType t) noexcept -> std::pair<uint8_t, uint8_t> {
        if (t.id == TypeId::INT4) {
          return {10, 0};
        }
        if (t.id == TypeId::INT8) {
          return {19, 0};
        }
        if (t.precision == 0) {
          return {LogicalType::kDefaultNumericPrecision,
                  LogicalType::kDefaultNumericScale};
        }
        return {t.precision, t.scale};
      };

      const auto [p1, s1] = effective_ps(a);
      const auto [p2, s2] = effective_ps(b);
      const uint8_t int1 = (p1 >= s1) ? static_cast<uint8_t>(p1 - s1) : 0;
      const uint8_t int2 = (p2 >= s2) ? static_cast<uint8_t>(p2 - s2) : 0;
      const uint8_t out_s = std::max(s1, s2);
      const int raw_p = static_cast<int>(std::max(int1, int2)) + out_s;
      const uint8_t out_p = static_cast<uint8_t>(
          std::min<int>(raw_p, LogicalType::kMaxNumericPrecision));
      return LogicalType::Numeric(out_p, out_s);
    }

    if (a.id == TypeId::INT8 || b.id == TypeId::INT8) {
      return LogicalType{TypeId::INT8};
    }
    return LogicalType{TypeId::INT4};
  }

  return LogicalType{TypeId::INVALID};
}

}  // namespace rocksql
