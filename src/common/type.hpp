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
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

namespace rocksql {

// Ruling M3-1: Wrap GCC/Clang 128-bit integer extensions with `__extension__`
// so `-Wpedantic` under ISO C++20 emits zero diagnostics across Apple Clang
// and GCC. All engine modules MUST use `Int128` / `UInt128` rather than bare
// `__int128`.
__extension__ using Int128 = __int128;
__extension__ using UInt128 = unsigned __int128;

// PostgreSQL 16-byte `INTERVAL` physical representation:
//   - `months`: calendar months (years * 12 + months)
//   - `days`:   calendar days (DST-aware when added to `TIMESTAMPTZ`)
//   - `usecs`:  exact microsecond time-of-day offset
// Note: structural `operator==` tests exact field identity; SQL semantic
// comparison (`=`, `<`, `ORDER BY`, `GROUP BY`, `KeyCodec`) MUST compare via
// `IntervalTotalUsecs()` where `1 day == 24 hours` and `1 mon == 30 days`.
struct PgInterval {
  int32_t months = 0;
  int32_t days = 0;
  int64_t usecs = 0;

  constexpr bool operator==(const PgInterval&) const noexcept = default;
};

// Computes PostgreSQL's canonical 128-bit total-microsecond comparison value
// for an `INTERVAL` (`months * 30 days + days * 24 hours + usecs`), avoiding
// 64-bit overflow across extreme month/day ranges.
[[nodiscard]] constexpr Int128 IntervalTotalUsecs(
    const PgInterval& iv) noexcept {
  constexpr Int128 kUsecsPerDay = static_cast<Int128>(86'400'000'000LL);
  constexpr Int128 kUsecsPerMonth = kUsecsPerDay * static_cast<Int128>(30);
  return static_cast<Int128>(iv.months) * kUsecsPerMonth +
         static_cast<Int128>(iv.days) * kUsecsPerDay +
         static_cast<Int128>(iv.usecs);
}

// Compares two `PgInterval` values using PostgreSQL `interval_cmp_internal`
// semantics (`-1`, `0`, or `+1`).
[[nodiscard]] constexpr int ComparePgInterval(const PgInterval& a,
                                              const PgInterval& b) noexcept {
  const Int128 ta = IntervalTotalUsecs(a);
  const Int128 tb = IntervalTotalUsecs(b);
  return (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
}

// PostgreSQL 16-byte RFC 4122 `UUID` stored in canonical big-endian byte order.
// Unsigned lexicographical byte comparison matches PostgreSQL `uuid_cmp`.
struct PgUuid {
  std::array<uint8_t, 16> bytes{};

  constexpr bool operator==(const PgUuid&) const noexcept = default;
};

// Compares two `PgUuid` values in unsigned big-endian byte order (`-1`/`0`/`1`).
[[nodiscard]] inline int ComparePgUuid(const PgUuid& a,
                                       const PgUuid& b) noexcept {
  const int cmp = std::memcmp(a.bytes.data(), b.bytes.data(), 16);
  return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
}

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
  TIMESTAMP,
  TIMESTAMPTZ,
  INTERVAL,
  UUID,
  BYTEA,
  JSONB
};

// Relational join kinds shared across Parser AST, Binder IR, Logical/Physical
// plans, and Execution operators (`SEMI` and `ANTI` emit left-only schemas;
// `MARK` emits `left || mark:BOOLEAN`; `SINGLE` emits `left || right` with a
// SQLSTATE `21000` check when any left row matches `> 1` right row).
enum class JoinType {
  INNER,
  LEFT,
  RIGHT,
  FULL,
  CROSS,
  SEMI,
  ANTI,
  MARK,
  SINGLE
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
  // so clients (`psql`, `libpq`, `psycopg`) interpret text-encoded DataRow
  // payloads cleanly:
  //   BOOL=16, BYTEA=17, INT8=20, INT4=23, TEXT=25, FLOAT8=701, UNKNOWN=705,
  //   DATE=1082, TIMESTAMP=1114, TIMESTAMPTZ=1184, INTERVAL=1186, NUMERIC=1700,
  //   UUID=2950, JSONB=3802.
  [[nodiscard]] constexpr uint32_t PgOid() const noexcept {
    switch (id) {
      case TypeId::BOOLEAN:
        return 16;
      case TypeId::BYTEA:
        return 17;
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
      case TypeId::TIMESTAMPTZ:
        return 1184;
      case TypeId::INTERVAL:
        return 1186;
      case TypeId::NUMERIC:
        return 1700;
      case TypeId::UUID:
        return 2950;
      case TypeId::JSONB:
        return 3802;
      case TypeId::INVALID:
        return 0;  // PG InvalidOid
    }
    return 0;
  }

  // Inverse mapping from PostgreSQL `pg_type.oid` (received in Extended Query
  // `Parse` parameter type hints) to RockSQL `LogicalType`.
  //   - `0` -> `SQL_NULL` (unspecified parameter type hint; inferred by Binder)
  //   - `17` -> `BYTEA`
  //   - `20`, `26` (`oid`) -> `INT8` (Ruling M4-1: unsigned 32-bit PG OIDs fit
  //     losslessly in signed 64-bit `INT8`)
  //   - `21` (`int2`), `23` (`int4`) -> `INT4`
  //   - `18` (`char`), `19` (`name`), `25` (`text`), `1042` (`bpchar`),
  //     `1043` (`varchar`) -> `TEXT`
  //   - `700` (`float4`), `701` (`float8`) -> `FLOAT8`
  //   - `1082` -> `DATE`, `1114` -> `TIMESTAMP`, `1184` -> `TIMESTAMPTZ`,
  //     `1186` -> `INTERVAL`, `1700` -> `NUMERIC(18, 6)`, `2950` -> `UUID`,
  //     `114` (`json`) / `3802` (`jsonb`) -> `JSONB`
  //   - Any unsupported OID -> `INVALID`
  [[nodiscard]] static constexpr LogicalType FromPgOid(uint32_t oid) noexcept {
    switch (oid) {
      case 0:
        return LogicalType{TypeId::SQL_NULL};
      case 16:
        return LogicalType{TypeId::BOOLEAN};
      case 17:
        return LogicalType{TypeId::BYTEA};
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
      case 114:
      case 3802:
        return LogicalType{TypeId::JSONB};
      case 700:
      case 701:
        return LogicalType{TypeId::FLOAT8};
      case 1082:
        return LogicalType{TypeId::DATE};
      case 1114:
        return LogicalType{TypeId::TIMESTAMP};
      case 1184:
        return LogicalType{TypeId::TIMESTAMPTZ};
      case 1186:
        return LogicalType{TypeId::INTERVAL};
      case 1700:
        return Numeric();
      case 2950:
        return LogicalType{TypeId::UUID};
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
      case TypeId::TIMESTAMPTZ:
        return "TIMESTAMPTZ";
      case TypeId::INTERVAL:
        return "INTERVAL";
      case TypeId::UUID:
        return "UUID";
      case TypeId::BYTEA:
        return "BYTEA";
      case TypeId::JSONB:
        return "JSONB";
    }
    return "INVALID";
  }

  // True for arithmetic numeric types (INT4, INT8, NUMERIC, FLOAT8).
  [[nodiscard]] constexpr bool IsNumeric() const noexcept {
    return id == TypeId::INT4 || id == TypeId::INT8 ||
           id == TypeId::NUMERIC || id == TypeId::FLOAT8;
  }

  // True for variable-length string/binary/JSONB types backed by `StringHeap`.
  [[nodiscard]] constexpr bool IsVarLenBytes() const noexcept {
    return id == TypeId::TEXT || id == TypeId::BYTEA || id == TypeId::JSONB;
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
//   - Temporal promotion:
//       * DATE + TIMESTAMP -> TIMESTAMP
//       * DATE + TIMESTAMPTZ -> TIMESTAMPTZ
//       * TIMESTAMP + TIMESTAMPTZ -> TIMESTAMPTZ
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

  // Temporal promotion lattice: DATE -> TIMESTAMP -> TIMESTAMPTZ.
  if ((a.id == TypeId::TIMESTAMPTZ &&
       (b.id == TypeId::DATE || b.id == TypeId::TIMESTAMP)) ||
      (b.id == TypeId::TIMESTAMPTZ &&
       (a.id == TypeId::DATE || a.id == TypeId::TIMESTAMP))) {
    return LogicalType{TypeId::TIMESTAMPTZ};
  }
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
