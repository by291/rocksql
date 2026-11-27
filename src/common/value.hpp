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
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "common/status.hpp"
#include "common/type.hpp"

namespace rocksql {

// Tagged scalar SQL value combining a `LogicalType` with a `std::variant`
// payload. Typed NULLs store `std::monostate` while retaining their target
// `LogicalType` (e.g. `Value::Null(LogicalType::Numeric(10, 2))`).
//
// Physical storage inside `Variant`:
//   - NUMERIC:   `Int128` (`__int128` scaled by `10^type_.scale`)
//   - DATE:      `int32_t` (days since PostgreSQL epoch `2000-01-01`)
//   - TIMESTAMP: `int64_t` (microseconds since `2000-01-01 00:00:00`)
//   (DATE and TIMESTAMP share C++ integer types with INT4/INT8 and are strictly
//   disambiguated via `type_.id` in `Expect<T>`.)
class Value {
 public:
  using Int128 = rocksql::Int128;
  using Variant = std::variant<std::monostate, bool, int32_t, int64_t, double,
                               std::string, Int128>;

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

  // --- PostgreSQL Text Formatting, Parsing & Checked Casting -----------------

  // Formats the value in PostgreSQL wire text format (`"t"` / `"f"` for
  // BOOLEAN, `"NaN"` / `"Infinity"` / `"-Infinity"` for special FLOAT8s,
  // fixed-scale decimal for NUMERIC, ISO `YYYY-MM-DD` for DATE, and
  // `YYYY-MM-DD HH:MM:SS[.ffffff]` with trailing fractional zeros trimmed for
  // TIMESTAMP). Callers emitting wire DataRows check `IsNull()` first.
  [[nodiscard]] std::string ToPgText() const;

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
      : type_(type), data_(std::move(data)) {}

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

}  // namespace rocksql
