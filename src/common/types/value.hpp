#pragma once

// =============================================================================
// common/types/value.hpp — Scalar SQL Value Container, PG Text I/O & Checked Casts
// =============================================================================
//
// `Value` represents a single typed scalar SQL value (or a typed SQL NULL).
// It is used for constant AST/Bound literals, RowCodec serialization, KeyCodec
// primary/index key encoding, and fallback scalar operations. Vectorized query
// execution operates directly over flat columnar `Vector` buffers and delegates
// scalar casting/parsing semantics here so rules stay consistent everywhere.
// =============================================================================

#include <cassert>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"

namespace rocksql {

class TimeZoneSpec;

// Tagged scalar SQL value combining a `LogicalType` with a `std::variant`
// payload. Typed NULLs store `std::monostate` while retaining their target
// `LogicalType` (e.g. `Value::Null(LogicalType::Numeric(10, 2))`).
//
// Physical storage inside `Variant`:
//   - NUMERIC:     `Int128` (`__int128` scaled by `10^type_.scale`)
//   - DATE:        `int32_t` (days since PostgreSQL epoch `2000-01-01`)
//   - TIMESTAMP:   `int64_t` (microseconds since `2000-01-01 00:00:00`)
//   - TIMESTAMPTZ: `int64_t` (UTC microseconds since `2000-01-01 00:00:00Z`)
//   - INTERVAL:    `PgInterval` (`{months, days, usecs}`, 16 bytes)
//   - UUID:        `PgUuid` (16 big-endian bytes)
//   - BYTEA:       `std::string` (arbitrary binary bytes)
//   - JSONB:       `std::string` (self-contained Binary JSONB bytes)
//   (Shared C++ storage types are strictly disambiguated via `type_.id` in
//   `Expect<T>`.)
class Value {
 public:
  using Int128 = rocksql::Int128;

  // Indirect immutable container for recursive `ARRAY` elements and `STRUCT`
  // fields, keeping `sizeof(Value)` compact while providing deep structural
  // equality (`operator==`).
  struct CompositeValues {
    std::shared_ptr<const std::vector<Value>> elements;

    [[nodiscard]] bool operator==(const CompositeValues& other) const noexcept;
  };

  using Variant =
      std::variant<std::monostate, bool, int32_t, int64_t, double, std::string,
                   Int128, PgInterval, PgUuid, CompositeValues>;

  // Default Value is an untyped SQL_NULL.
  Value() = default;

  // --- Factories -------------------------------------------------------------

  [[nodiscard]] static Value Null(TypeId type_id = TypeId::SQL_NULL) {
    return Value(LogicalType{type_id}, std::monostate{});
  }

  [[nodiscard]] static Value Null(LogicalType type) {
    return Value(std::move(type), std::monostate{});
  }

  [[nodiscard]] static Value MakeBool(bool val) {
    return Value(LogicalType{TypeId::BOOLEAN}, val);
  }

  [[nodiscard]] static Value MakeInt4(int32_t val) {
    return Value(LogicalType{TypeId::INT4}, val);
  }

  [[nodiscard]] static Value MakeInt8(int64_t val) {
    return Value(LogicalType{TypeId::INT8}, val);
  }

  [[nodiscard]] static Value MakeFloat8(double val) {
    return Value(LogicalType{TypeId::FLOAT8}, val);
  }

  [[nodiscard]] static Value MakeText(std::string val) {
    return Value(LogicalType{TypeId::TEXT}, std::move(val));
  }

  [[nodiscard]] static Value MakeNumeric(Int128 scaled, uint8_t precision,
                                         uint8_t scale) {
    assert(precision >= 1 && precision <= LogicalType::kMaxNumericPrecision &&
           scale <= precision && "Invalid NUMERIC(precision, scale)");
    return Value(LogicalType::Numeric(precision, scale), scaled);
  }

  [[nodiscard]] static Value MakeDate(int32_t pg_days) {
    return Value(LogicalType{TypeId::DATE}, pg_days);
  }

  [[nodiscard]] static Value MakeTimestamp(int64_t pg_usecs) {
    return Value(LogicalType{TypeId::TIMESTAMP}, pg_usecs);
  }

  [[nodiscard]] static Value MakeTimestampTz(int64_t utc_pg_usecs) {
    return Value(LogicalType{TypeId::TIMESTAMPTZ}, utc_pg_usecs);
  }

  [[nodiscard]] static Value MakeInterval(PgInterval iv) {
    return Value(LogicalType{TypeId::INTERVAL}, iv);
  }

  [[nodiscard]] static Value MakeUuid(PgUuid uuid) {
    return Value(LogicalType{TypeId::UUID}, uuid);
  }

  [[nodiscard]] static Value MakeBytea(std::string bytes) {
    return Value(LogicalType{TypeId::BYTEA}, std::move(bytes));
  }

  // Constructs a non-null `JSONB` value from pre-encoded self-contained Binary
  // JSONB bytes (produced by `jsonb::ParseTextToBinary` / `EncodeNodeToBinary`).
  [[nodiscard]] static Value MakeJsonb(std::string binary_jsonb) {
    return Value(LogicalType{TypeId::JSONB}, std::move(binary_jsonb));
  }

  // Constructs a non-null `JSONPATH` value from canonical PostgreSQL JSONPath
  // text (produced by `jsonpath::ParseAndCanonicalizeJsonPath`).
  [[nodiscard]] static Value MakeJsonpath(std::string canonical_jsonpath) {
    return Value(LogicalType{TypeId::JSONPATH}, std::move(canonical_jsonpath));
  }

  // Constructs a non-null `VECTOR(dim)` value from packed little-endian
  // `float32` bytes (`4 * dim` bytes). When `dim == 0`, preserves the
  // unconstrained `VECTOR` type.
  [[nodiscard]] static Value MakeVector(std::string packed_f32_bytes,
                                        uint16_t dim = 0) {
    return Value(LogicalType::Vector(dim), std::move(packed_f32_bytes));
  }

  // Constructs a non-null `GEOMETRY` value from canonical `RSG1` bytes.
  [[nodiscard]] static Value MakeGeometry(
      std::string rsg1_bytes, GeometrySubtype subtype = GeometrySubtype::ANY,
      int32_t srid = 0) {
    return Value(LogicalType::Geometry(subtype, srid), std::move(rsg1_bytes));
  }

  // Constructs a non-null `ARRAY<T>` value, normalizing untyped `SQL_NULL`
  // elements to typed `Value::Null(array_type.ArrayElemType())`.
  [[nodiscard]] static Value MakeArray(LogicalType array_type,
                                       std::vector<Value> elems);

  // Constructs a non-null `STRUCT` value, normalizing untyped `SQL_NULL`
  // fields to typed `Value::Null(fields[i].type)`.
  [[nodiscard]] static Value MakeStruct(LogicalType struct_type,
                                        std::vector<Value> fields);

  // --- Inspection & Typed Accessors ------------------------------------------

  [[nodiscard]] bool IsNull() const noexcept {
    return std::holds_alternative<std::monostate>(data_);
  }

  [[nodiscard]] LogicalType Type() const noexcept { return type_; }

  [[nodiscard]] bool GetBool() const { return Expect<bool>(TypeId::BOOLEAN); }

  [[nodiscard]] int32_t GetInt4() const {
    return Expect<int32_t>(TypeId::INT4);
  }

  [[nodiscard]] int64_t GetInt8() const {
    return Expect<int64_t>(TypeId::INT8);
  }

  [[nodiscard]] double GetFloat8() const {
    return Expect<double>(TypeId::FLOAT8);
  }

  [[nodiscard]] const std::string& GetText() const {
    return Expect<std::string>(TypeId::TEXT);
  }

  [[nodiscard]] Int128 GetNumeric() const {
    return Expect<Int128>(TypeId::NUMERIC);
  }

  [[nodiscard]] int32_t GetDate() const {
    return Expect<int32_t>(TypeId::DATE);
  }

  [[nodiscard]] int64_t GetTimestamp() const {
    return Expect<int64_t>(TypeId::TIMESTAMP);
  }

  [[nodiscard]] int64_t GetTimestampTz() const {
    return Expect<int64_t>(TypeId::TIMESTAMPTZ);
  }

  [[nodiscard]] PgInterval GetInterval() const {
    return Expect<PgInterval>(TypeId::INTERVAL);
  }

  [[nodiscard]] PgUuid GetUuid() const { return Expect<PgUuid>(TypeId::UUID); }

  [[nodiscard]] const std::string& GetBytea() const {
    return Expect<std::string>(TypeId::BYTEA);
  }

  [[nodiscard]] const std::string& GetJsonb() const {
    return Expect<std::string>(TypeId::JSONB);
  }

  [[nodiscard]] const std::string& GetJsonpath() const {
    return Expect<std::string>(TypeId::JSONPATH);
  }

  [[nodiscard]] const std::string& GetVectorBytes() const {
    return Expect<std::string>(TypeId::VECTOR);
  }

  [[nodiscard]] const std::string& GetGeometryBytes() const {
    return Expect<std::string>(TypeId::GEOMETRY);
  }

  [[nodiscard]] const std::vector<Value>& GetArray() const;
  [[nodiscard]] const std::vector<Value>& GetStruct() const;

  // --- PostgreSQL Text Formatting, Parsing & Checked Casting -----------------

  // Formats the value in PostgreSQL wire text format (`"t"` / `"f"` for
  // BOOLEAN, `"NaN"` / `"Infinity"` / `"-Infinity"` for special FLOAT8s,
  // fixed-scale decimal for NUMERIC, ISO `YYYY-MM-DD` for DATE,
  // `YYYY-MM-DD HH:MM:SS[.ffffff]` for TIMESTAMP, ISO + offset for TIMESTAMPTZ,
  // PG `postgres` style for INTERVAL, canonical lowercase hyphenated UUID,
  // `\x...` hex for BYTEA, and canonical PG JSONB text).
  //
  // When `tz != nullptr`, `TIMESTAMPTZ` values format in `*tz`; when `tz ==
  // nullptr`, UTC (`UtcTimeZone().get()`) is used.
  [[nodiscard]] std::string ToPgText(const TimeZoneSpec* tz = nullptr) const;

  // Parses a PostgreSQL text literal into the requested concrete type.
  // `ParseFromText(TypeId::NUMERIC, text)` defaults to `NUMERIC(18, 6)`.
  // When `tz == nullptr`, timezone-less `TIMESTAMPTZ` literals default to UTC.
  // Returns `22P02` (INVALID_TEXT_REPRESENTATION) on malformed syntax,
  // `22007` (INVALID_DATETIME_FORMAT) on invalid DATE/TIMESTAMP syntax or
  // calendar dates, or `22003` (NUMERIC_OUT_OF_RANGE) on numeric overflow.
  [[nodiscard]] static Result<Value> ParseFromText(
      const LogicalType& type, std::string_view text,
      const TimeZoneSpec* tz = nullptr);

  [[nodiscard]] static Result<Value> ParseFromText(
      TypeId type_id, std::string_view text, const TimeZoneSpec* tz = nullptr) {
    const LogicalType target =
        (type_id == TypeId::NUMERIC)
            ? LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                   LogicalType::kDefaultNumericScale)
            : LogicalType{type_id};
    return ParseFromText(target, text, tz);
  }

  // Converts this Value to `target`, preserving NULLs (including target
  // precision/scale) and enforcing checked numeric range bounds (`22003` on
  // overflow or NaN/Inf). Timezone-sensitive conversions (`DATE`/`TIMESTAMP`/
  // `TEXT` <-> `TIMESTAMPTZ`) use `*tz` (defaulting to UTC when `nullptr`).
  [[nodiscard]] Result<Value> CastTo(LogicalType target,
                                     const TimeZoneSpec* tz = nullptr) const;

  // C++ structural equality (not SQL three-valued `=` semantics, which live in
  // ExpressionExecutor).
  bool operator==(const Value& other) const = default;

 private:
  Value(LogicalType type, Variant data)
      : type_(std::move(type)), data_(std::move(data)) {}

  template <typename T>
  const T& Expect(TypeId expected_type) const {
    if (IsNull() || type_.id != expected_type ||
        !std::holds_alternative<T>(data_)) {
      assert(false && "Value accessor called on NULL or mismatched TypeId");
      std::abort();
    }
    return std::get<T>(data_);
  }

  LogicalType type_{TypeId::SQL_NULL};
  Variant data_{std::monostate{}};
};

// -----------------------------------------------------------------------------
// Shared Civil-Calendar & Temporal Arithmetic Helpers
// -----------------------------------------------------------------------------
namespace datetime_utils {

// Returns days since PostgreSQL epoch `2000-01-01` for valid civil `(y, m, d)`.
[[nodiscard]] int64_t PgDaysFromCivil(int64_t year, unsigned month,
                                      unsigned day) noexcept;

// Converts PostgreSQL days since `2000-01-01` to civil `(year, month, day)`.
void CivilFromPgDays(int64_t pg_days, int64_t* year, unsigned* month,
                     unsigned* day) noexcept;

// Returns the number of days in `(year, month)` (`month` in `1..12`).
[[nodiscard]] unsigned DaysInMonth(int64_t year, unsigned month) noexcept;

// Splits signed PG microseconds into `(pg_days, time_of_day_usecs)` where
// `time_of_day_usecs` is always in `[0, kUsecsPerDay)`.
[[nodiscard]] std::pair<int64_t, int64_t> FloorDivTimestamp(
    int64_t pg_usecs) noexcept;

// Formats PostgreSQL days as ISO `YYYY-MM-DD` (or `YYYY-MM-DD BC` for <= 0).
[[nodiscard]] std::string FormatIsoDate(int64_t pg_days);

// Returns current system wall-clock time in UTC PG microseconds.
[[nodiscard]] int64_t CurrentUtcPgUsecs() noexcept;

// Checked calendar-aware temporal arithmetic (`22003` on overflow):
[[nodiscard]] Result<int64_t> AddIntervalToTimestamp(int64_t ts_usecs,
                                                     const PgInterval& iv);
[[nodiscard]] Result<int64_t> AddIntervalToTimestampTz(
    int64_t tz_usecs, const PgInterval& iv, const TimeZoneSpec* tz = nullptr);
[[nodiscard]] Result<PgInterval> SubTimestampsToInterval(int64_t a_usecs,
                                                         int64_t b_usecs);
[[nodiscard]] Result<PgInterval> NegateInterval(const PgInterval& iv);
[[nodiscard]] Result<PgInterval> AddIntervals(const PgInterval& a,
                                              const PgInterval& b);
[[nodiscard]] Result<PgInterval> SubIntervals(const PgInterval& a,
                                              const PgInterval& b);
[[nodiscard]] Result<PgInterval> ScaleInterval(const PgInterval& iv,
                                               double factor);
[[nodiscard]] Result<PgInterval> DivideInterval(const PgInterval& iv,
                                                double divisor);

}  // namespace datetime_utils

// -----------------------------------------------------------------------------
// Unboxed Scalar Casting, Parsing & Formatting Helpers (`scalar_cast`)
// -----------------------------------------------------------------------------
//
// Single source of truth for PostgreSQL scalar text parsing, wire text
// formatting, checked floating-point-to-integer rounding, and fixed-point
// `NUMERIC` rescaling. Shared directly by `Value::CastTo`, `Value::ParseFromText`,
// `Value::ToPgText`, and the vectorized unboxed cast engine (`vector_cast.cpp`)
// so scalar and batch execution paths cannot drift on edge cases.
namespace scalar_cast {

// --- Fixed-Point NUMERIC Rescaling & Conversions -----------------------------

// Rescales an exact fixed-point `Int128` from `src_scale` to `target`
// (normalizing unparameterized `NUMERIC(0, 0)` to `NUMERIC(18, 6)`), rounding
// half away from zero when decreasing scale and enforcing `22003` overflow.
[[nodiscard]] Result<Int128> RescaleNumericRaw(Int128 scaled, uint8_t src_scale,
                                               LogicalType target);

// Rounds fixed-point `NUMERIC` (half away from zero) into checked `INT4`/`INT8`.
[[nodiscard]] Result<int32_t> NumericToInt4(Int128 raw, uint8_t scale);
[[nodiscard]] Result<int64_t> NumericToInt8(Int128 raw, uint8_t scale);

// Converts exact fixed-point `NUMERIC` to IEEE-754 `double` within 0.5 ULP.
[[nodiscard]] Result<double> NumericToFloat8(Int128 raw, uint8_t scale);

// Checked `FLOAT8` -> `INT4`/`INT8`/`NUMERIC` conversions (enforcing `22003`
// on `NaN`, `±Inf`, and out-of-range rounded bounds).
[[nodiscard]] Result<int32_t> Float8ToInt4(double d);
[[nodiscard]] Result<int64_t> Float8ToInt8(double d);
[[nodiscard]] Result<Int128> Float8ToNumericRaw(double d, LogicalType target);

// --- Unboxed PostgreSQL Text Parsing -----------------------------------------

[[nodiscard]] Result<bool> ParseBoolRaw(std::string_view text);
[[nodiscard]] Result<int32_t> ParseInt4Raw(std::string_view text);
[[nodiscard]] Result<int64_t> ParseInt8Raw(std::string_view text);
[[nodiscard]] Result<double> ParseFloat8Raw(std::string_view text);
[[nodiscard]] Result<Int128> ParseNumericRaw(LogicalType target,
                                             std::string_view raw);
[[nodiscard]] Result<int32_t> ParseDateRaw(std::string_view raw);
[[nodiscard]] Result<int64_t> ParseTimestampRaw(std::string_view raw);

// Parses `TIMESTAMPTZ` text using `tz` when no inline offset suffix is present
// (falling back to UTC when `tz == nullptr`).
[[nodiscard]] Result<int64_t> ParseTimestampTzRaw(
    std::string_view raw, const TimeZoneSpec* tz = nullptr);

// --- Unboxed PostgreSQL Wire Text Formatting ---------------------------------

// Formats `int32_t` / `int64_t` directly into caller-owned stack storage with
// zero heap allocation. The returned `std::string_view` aliases `buf`.
[[nodiscard]] inline std::string_view FormatInt4ToBuf(
    int32_t v, char (&buf)[16]) noexcept {
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  assert(ec == std::errc{});
  (void)ec;
  return std::string_view(buf, static_cast<size_t>(ptr - buf));
}

[[nodiscard]] inline std::string_view FormatInt8ToBuf(
    int64_t v, char (&buf)[32]) noexcept {
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  assert(ec == std::errc{});
  (void)ec;
  return std::string_view(buf, static_cast<size_t>(ptr - buf));
}

// Formats `FLOAT8` (`"NaN"`, `"Infinity"`, `"-Infinity"`, or shortest
// round-trip `std::to_chars`) into `buf` with zero heap allocation.
[[nodiscard]] std::string_view FormatFloat8ToBuf(double d,
                                                 char (&buf)[64]) noexcept;
[[nodiscard]] std::string FormatFloat8Raw(double d);

// Formats fixed-point `NUMERIC` into `buf` with zero heap allocation.
[[nodiscard]] std::string_view FormatNumericToBuf(Int128 raw, uint8_t scale,
                                                  char (&buf)[64]) noexcept;
[[nodiscard]] std::string FormatNumericRaw(Int128 raw, uint8_t scale);

[[nodiscard]] std::string FormatTimestampRaw(int64_t pg_usecs);
[[nodiscard]] std::string FormatTimestampTzRaw(
    int64_t utc_pg_usecs, const TimeZoneSpec* tz = nullptr);

}  // namespace scalar_cast

}  // namespace rocksql
