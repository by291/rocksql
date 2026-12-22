#pragma once

// =============================================================================
// common/types/type.hpp — Logical SQL Type System, ExtraTypeInfo & PG OID Mappings
// =============================================================================
//
// Separates the compact `TypeId` tag (used in variant dispatch, key encoding,
// and vector storage layouts) from `LogicalType`, which carries:
//   - Fixed-point `precision`/`scale` modifiers for `NUMERIC(p, s)`
//   - Recursive `std::shared_ptr<const ExtraTypeInfo> extra_info` for
//     first-class composite types (`ARRAY<T>` and `STRUCT<f1: T1, ...>`)
// while preserving aggregate initialization syntax
// (`LogicalType{TypeId::INT4}`, `{TypeId::TEXT}`, `LogicalType{TypeId::NUMERIC, p, s}`).
//
// Storage-Class Distinction (CRITICAL):
//   - `IsVarLenBytes()` is STRICTLY `TEXT | BYTEA | JSONB | VECTOR | JSONPATH |
//     GEOMETRY` (backed by `VectorBuffer`'s `StringHeap` and
//     `std::vector<std::string_view>`).
//   - `UsesCompactSlot()` is `IsVarLenBytes() || ARRAY || STRUCT` (stored in
//     16-byte `CompactStringSlot` inside `RowLayout` / `TupleDataCollection`).
// =============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common/types/geometry_types.hpp"

namespace rocksql {

// Wrap GCC/Clang 128-bit integer extensions with `__extension__`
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
// - INVALID:  sentinel for unresolved expressions or incompatible type pairs.
// - SQL_NULL: untyped SQL `NULL` literal before contextual coercion in Binder.
// - ARRAY:    first-class recursive `ARRAY<T>` backed by `ArrayTypeInfo`.
// - STRUCT:   first-class `STRUCT<f1: T1, ...>` (`RECORD` / composite) backed
//             by `StructTypeInfo`.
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
  JSONB,
  ARRAY,
  STRUCT,
  VECTOR,
  JSONPATH,
  GEOMETRY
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

// Discriminator for immutable recursive metadata attached to `LogicalType`.
enum class ExtraTypeInfoKind : uint8_t { ARRAY = 1, STRUCT = 2, GEOMETRY = 3 };

// Base class for immutable recursive metadata attached to composite
// `LogicalType` instances via `std::shared_ptr<const ExtraTypeInfo>`.
struct ExtraTypeInfo {
  ExtraTypeInfoKind kind;

  explicit ExtraTypeInfo(ExtraTypeInfoKind k) noexcept : kind(k) {}
  virtual ~ExtraTypeInfo() = default;

  [[nodiscard]] virtual bool Equals(
      const ExtraTypeInfo& other) const noexcept = 0;
};

struct ArrayTypeInfo;
struct StructField;
struct StructTypeInfo;
struct GeometryTypeInfo;

// Represents a SQL column or expression type together with PostgreSQL metadata,
// optional fixed-point modifiers (`precision`, `scale` for `NUMERIC`), and
// optional recursive `ExtraTypeInfo` for `ARRAY` / `STRUCT`.
//
// Aggregate initialization `LogicalType{TypeId::INT4}` and `{TypeId::INT4}` is
// intentionally preserved by keeping no user-declared constructors and
// defaulting `precision`, `scale`, and `extra_info` after `id`.
struct LogicalType {
  static constexpr uint8_t kMaxNumericPrecision = 38;
  static constexpr uint8_t kDefaultNumericPrecision = 18;
  static constexpr uint8_t kDefaultNumericScale = 6;
  static constexpr uint8_t kMaxNestingDepth = 16;
  static constexpr uint16_t kMaxVectorDim = 16000;
  static constexpr uint32_t kVectorPgOid = 6000;
  static constexpr uint32_t kVectorArrayPgOid = 6001;
  static constexpr uint32_t kJsonPathPgOid = 4072;
  static constexpr uint32_t kJsonPathArrayPgOid = 4073;
  static constexpr uint32_t kGeometryPgOid = 6010;
  static constexpr uint32_t kGeometryArrayPgOid = 6011;

  TypeId id = TypeId::INVALID;
  uint8_t precision = 0;
  uint8_t scale = 0;
  // Dimension modifier for `TypeId::VECTOR` (`0` = unconstrained `vector`,
  // `1..kMaxVectorDim` = fixed-dimension `vector(dim)`). Packed inside
  // existing struct padding so `sizeof(LogicalType)` remains 24 bytes.
  uint16_t vector_dim = 0;
  std::shared_ptr<const ExtraTypeInfo> extra_info = nullptr;

  // Factory for parameterized fixed-point `NUMERIC(p, s)`. Bare `NUMERIC` in
  // SQL defaults to `(18, 6)` per RockSQL specification §6.1.
  [[nodiscard]] static LogicalType Numeric(
      uint8_t p = kDefaultNumericPrecision,
      uint8_t s = kDefaultNumericScale) noexcept {
    return LogicalType{TypeId::NUMERIC, p, s, 0, nullptr};
  }

  // Factory for `VECTOR` (`dim == 0`) or fixed-dimension `VECTOR(dim)`.
  [[nodiscard]] static LogicalType Vector(uint16_t dim = 0) noexcept {
    return LogicalType{TypeId::VECTOR, 0, 0, dim, nullptr};
  }

  // Validates fixed vector dimension bounds: `1 <= dim <= kMaxVectorDim`.
  [[nodiscard]] static constexpr bool IsValidVectorDim(uint32_t dim) noexcept {
    return dim >= 1 && dim <= kMaxVectorDim;
  }

  // Factory for `GEOMETRY` (unconstrained when `subtype == ANY && srid == 0`,
  // keeping `extra_info == nullptr` for zero allocation; otherwise attaches
  // `GeometryTypeInfo`).
  [[nodiscard]] static LogicalType Geometry(
      GeometrySubtype subtype = GeometrySubtype::ANY, int32_t srid = 0);

  // Factory for first-class recursive `ARRAY<elem_type>`.
  [[nodiscard]] static LogicalType Array(LogicalType elem_type);

  // Factory for first-class `STRUCT` (`RECORD` when `type_oid == 0`, or a
  // named catalog composite type when `type_oid != 0`).
  [[nodiscard]] static LogicalType Struct(std::vector<StructField> fields,
                                          std::string type_name = {},
                                          uint32_t type_oid = 0);

  // Validates fixed-point bounds: `1 <= p <= 38` (all values < 10^38 fit inside
  // signed 128-bit integers since 2^127 - 1 ≈ 1.70e38) and `0 <= s <= p`.
  [[nodiscard]] static constexpr bool IsValidNumericSpec(uint8_t p,
                                                         uint8_t s) noexcept {
    return p >= 1 && p <= kMaxNumericPrecision && s <= p;
  }

  // Composite and geometry metadata accessors.
  [[nodiscard]] const LogicalType& ArrayElemType() const;
  [[nodiscard]] const std::vector<StructField>& StructFields() const;
  [[nodiscard]] const StructTypeInfo* GetStructInfo() const noexcept;
  [[nodiscard]] GeometrySubtype GeomSubtype() const noexcept;
  [[nodiscard]] int32_t GeomSrid() const noexcept;

  // Returns composite nesting depth (`0` for scalar types, `1` for 1D array or
  // flat struct, `1 + max(child)` recursively).
  [[nodiscard]] uint8_t NestingDepth() const noexcept;

  // Returns the PostgreSQL `pg_type.oid` sent in RowDescription ('T') messages:
  //   - Scalars: BOOL=16, BYTEA=17, INT8=20, INT4=23, TEXT=25, FLOAT8=701,
  //     UNKNOWN=705, DATE=1082, TIMESTAMP=1114, TIMESTAMPTZ=1184,
  //     INTERVAL=1186, NUMERIC=1700, UUID=2950, JSONB=3802.
  //   - Built-in arrays: _bool=1000, _bytea=1001, _int4=1007, _text=1009,
  //     _int8=1016, _float8=1022, _timestamp=1115, _date=1182,
  //     _timestamptz=1185, _interval=1187, _numeric=1231, _uuid=2951,
  //     _jsonb=3807, _record=2287, anyarray=2277.
  //     Nested `T[][]` returns the innermost element type's PG array OID.
  //   - Structs: `type_oid` for named composite types, `2249` (`record`) for
  //     anonymous structs.
  [[nodiscard]] uint32_t PgOid() const noexcept;

  // Inverse mapping from built-in PostgreSQL `pg_type.oid` (scalar and array
  // OIDs) to RockSQL `LogicalType`. Returns `INVALID` for unknown or user
  // composite OIDs (resolve user composite OIDs via `Catalog`).
  [[nodiscard]] static LogicalType FromPgOid(uint32_t oid);

  // Canonical human-readable type name for diagnostics, EXPLAIN, and logs.
  [[nodiscard]] std::string Name() const;

  // True for arithmetic numeric types (INT4, INT8, NUMERIC, FLOAT8).
  [[nodiscard]] bool IsNumeric() const noexcept {
    return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::NUMERIC ||
           id == TypeId::FLOAT8;
  }

  // True strictly for `StringHeap`-backed variable-length byte/text types
  // (`TEXT`, `BYTEA`, `JSONB`, `VECTOR`, `JSONPATH`, `GEOMETRY`). NEVER includes
  // `ARRAY` or `STRUCT`.
  [[nodiscard]] bool IsVarLenBytes() const noexcept {
    return id == TypeId::TEXT || id == TypeId::BYTEA || id == TypeId::JSONB ||
           id == TypeId::VECTOR || id == TypeId::JSONPATH ||
           id == TypeId::GEOMETRY;
  }

  // True iff the type defines a total ordering (B-Tree opclass, `<`, `<=`,
  // `>`, `>=`, `ORDER BY`, `MIN`/`MAX`, range ZoneMaps). `JSONPATH` — and any
  // `ARRAY` or `STRUCT` recursively containing `JSONPATH` — has no ordering
  // operator class in PostgreSQL.
  [[nodiscard]] bool IsOrderable() const noexcept;

  // True iff the type defines equality and hash semantics (`=`, `<>`,
  // `IS [NOT] DISTINCT FROM`, `GROUP BY`, `DISTINCT`, `UNION`/`INTERSECT`/
  // `EXCEPT`, hash join, PK/UNIQUE). `JSONPATH` — and any `ARRAY` or `STRUCT`
  // recursively containing `JSONPATH` — has neither equality nor hash opclass
  // in PostgreSQL.
  [[nodiscard]] bool IsHashable() const noexcept;

  // True for recursive composite types (`ARRAY` or `STRUCT`).
  [[nodiscard]] bool IsComposite() const noexcept {
    return id == TypeId::ARRAY || id == TypeId::STRUCT;
  }

  // True for types stored inside 16-byte `CompactStringSlot` entries in
  // `RowLayout` / `TupleDataCollection` (`TEXT`, `BYTEA`, `JSONB`, `ARRAY`,
  // `STRUCT`).
  [[nodiscard]] bool UsesCompactSlot() const noexcept {
    return IsVarLenBytes() || IsComposite();
  }

  // Returns true iff this type (or any recursively nested element/field type)
  // has `id == target` (e.g., `TypeContains(TypeId::TIMESTAMPTZ)` for
  // timezone-sensitive constant-folding guards).
  [[nodiscard]] bool TypeContains(TypeId target) const noexcept;

  // Deep structural equality (compares `id`, `precision`, `scale`, and
  // recursive `extra_info->Equals(*other.extra_info)`).
  [[nodiscard]] bool operator==(const LogicalType& other) const noexcept;
};

  // Concrete `ExtraTypeInfo` payload for `TypeId::GEOMETRY` typmod constraints.
struct GeometryTypeInfo final : ExtraTypeInfo {
  GeometrySubtype subtype = GeometrySubtype::ANY;
  int32_t srid = 0;

  GeometryTypeInfo(GeometrySubtype sub, int32_t s) noexcept
      : ExtraTypeInfo(ExtraTypeInfoKind::GEOMETRY), subtype(sub), srid(s) {}

  [[nodiscard]] bool Equals(const ExtraTypeInfo& other) const noexcept override;
};

static_assert(sizeof(LogicalType) == 24,
              "LogicalType must remain 24 bytes");

// Concrete `ExtraTypeInfo` payload for `TypeId::ARRAY`.
struct ArrayTypeInfo final : ExtraTypeInfo {
  LogicalType elem_type;

  explicit ArrayTypeInfo(LogicalType elem) noexcept
      : ExtraTypeInfo(ExtraTypeInfoKind::ARRAY), elem_type(std::move(elem)) {}

  [[nodiscard]] bool Equals(const ExtraTypeInfo& other) const noexcept override;
};

// Single named field inside a `StructTypeInfo`.
struct StructField {
  std::string name;
  LogicalType type;

  [[nodiscard]] bool operator==(const StructField& other) const noexcept {
    return name == other.name && type == other.type;
  }
};

// Concrete `ExtraTypeInfo` payload for `TypeId::STRUCT` (`RECORD` / named
// composite type).
struct StructTypeInfo final : ExtraTypeInfo {
  std::string type_name;
  uint32_t type_oid = 0;
  std::vector<StructField> fields;

  StructTypeInfo(std::vector<StructField> field_list, std::string name = {},
                 uint32_t oid = 0) noexcept
      : ExtraTypeInfo(ExtraTypeInfoKind::STRUCT),
        type_name(std::move(name)),
        type_oid(oid),
        fields(std::move(field_list)) {}

  [[nodiscard]] bool Equals(const ExtraTypeInfo& other) const noexcept override;
};

// Computes the strictly commutative narrowest implicit supertype shared by two
// operand types in binary operations, `CASE`, `COALESCE`, `UNION`, and
// `ARRAY[...]` element unification:
//   - `SQL_NULL + T -> T`
//   - Numeric lattice: `INT4 -> INT8 -> NUMERIC(p, s) -> FLOAT8`
//   - Temporal lattice: `DATE -> TIMESTAMP -> TIMESTAMPTZ`
//   - `ARRAY<A> + ARRAY<B> -> ARRAY<CommonSuperType(A, B)>`
//   - `STRUCT + STRUCT` (equal arity):
//       * Two distinct named OIDs -> `INVALID` (explicit cast required)
//       * Same named OID -> that named type
//       * One named + one anonymous -> adopts named type iff every field
//         unifies cleanly into the named field type; otherwise anonymous
//         `STRUCT` with widened field types and canonical `"f1".."fk"` names
//       * Two anonymous -> preserves shared field names if identical, else
//         canonical `"f1".."fk"` names
//   - Incompatible pairs -> `INVALID`.
[[nodiscard]] LogicalType CommonSuperType(LogicalType a, LogicalType b);

// Checks whether a value of type `src` can be implicitly assigned into a
// column, struct field, or target slot of type `dst` (matching PostgreSQL
// assignment coercion rules and rejecting distinct named composite OIDs unless
// explicitly cast).
[[nodiscard]] bool IsAssignmentCoercible(const LogicalType& src,
                                         const LogicalType& dst) noexcept;

// Returns the default non-NULL byte width estimate for `type` when column
// statistics are absent or `ColumnStats::avg_width <= 0`. Lives in `common/`
// so both `execution/stats/` and `optimizer/` share one canonical table without
// creating an `execution -> optimizer` dependency.
[[nodiscard]] inline int32_t DefaultTypeWidthBytes(
    const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return 8;
    case TypeId::UUID:
    case TypeId::INTERVAL:
    case TypeId::NUMERIC:
      return 16;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
      return 32;
    case TypeId::VECTOR:
      return (type.vector_dim > 0) ? static_cast<int32_t>(type.vector_dim) * 4
                                   : 512;
    case TypeId::GEOMETRY:
      return 64;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return 64;
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 8;
  }
  return 8;
}

}  // namespace rocksql
