#pragma once

// =============================================================================
// common/value.hpp — Scalar SQL Value Container, PG Text I/O & Checked Casts
// =============================================================================
//
// `Value` represents a single typed scalar SQL value (or a typed SQL NULL).
// It is used for constant AST/Bound literals, RowCodec serialization, KeyCodec
// primary/index key encoding, and fallback scalar operations. Vectorized query
// execution operates directly over flat columnar `Vector` buffers and delegates
// scalar casting/parsing semantics here so rules stay consistent everywhere.
// =============================================================================

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/status.hpp"
#include "common/type.hpp"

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
//   - JSONB:       `std::string` (canonical PG-sorted UTF-8 JSONB text)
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
    return Value(type, std::monostate{});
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

  [[nodiscard]] static Value MakeJsonb(std::string canonical_json) {
    return Value(LogicalType{TypeId::JSONB}, std::move(canonical_json));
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

  [[nodiscard]] bool GetBool() const {
    return Expect<bool>(TypeId::BOOLEAN);
  }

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

  [[nodiscard]] PgUuid GetUuid() const {
    return Expect<PgUuid>(TypeId::UUID);
  }

  [[nodiscard]] const std::string& GetBytea() const {
    return Expect<std::string>(TypeId::BYTEA);
  }

  [[nodiscard]] const std::string& GetJsonb() const {
    return Expect<std::string>(TypeId::JSONB);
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
  // nullptr`, `CurrentTimeZone()` is used. Callers on shared Asio `io_context`
  // threads MUST pass the session's `TimeZoneSpec*` explicitly.
  [[nodiscard]] std::string ToPgText(const TimeZoneSpec* tz = nullptr) const;

  // Parses a PostgreSQL text literal into the requested concrete type.
  // `ParseFromText(TypeId::NUMERIC, text)` defaults to `NUMERIC(18, 6)`.
  // Returns `22P02` (INVALID_TEXT_REPRESENTATION) on malformed syntax,
  // `22007` (INVALID_DATETIME_FORMAT) on invalid DATE/TIMESTAMP syntax or
  // calendar dates, or `22003` (NUMERIC_OUT_OF_RANGE) on numeric overflow.
  [[nodiscard]] static Result<Value> ParseFromText(LogicalType type,
                                                   std::string_view text);

  [[nodiscard]] static Result<Value> ParseFromText(TypeId type_id,
                                                   std::string_view text) {
    const LogicalType target =
        (type_id == TypeId::NUMERIC)
            ? LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                   LogicalType::kDefaultNumericScale)
            : LogicalType{type_id};
    return ParseFromText(target, text);
  }

  // Converts this Value to `target`, preserving NULLs (including target
  // precision/scale) and enforcing checked numeric range bounds (`22003` on
  // overflow or NaN/Inf).
  [[nodiscard]] Result<Value> CastTo(LogicalType target) const;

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

}  // namespace rocksql
