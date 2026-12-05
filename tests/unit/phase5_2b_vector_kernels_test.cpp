// =============================================================================
// tests/unit/phase5_2b_vector_kernels_test.cpp — Phase 5.2b Vector Kernel Tests
// =============================================================================
//
// Verifies Phase 5.2b deliverables in isolation:
//   - Task 1: Shared unboxed `rocksql::scalar_cast` helpers and vectorized
//     unboxed `CAST` (`expr_detail::EvalCastVectorized`) parity against
//     `Value::CastTo`, boundary errors (`22003`, `22P02`, `22007`),
//     `NUMERIC(0, 0)` normalization on `FLAT` outputs, timezone hoisting,
//     oversized batches, and cold/composite fallbacks.
//   - Task 2+: SIMD-friendly templated unary/binary/distinct/NUMERIC kernels,
//     hoisted `ExpressionExecutor` integration, and fused `SelectNode`.
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "common/status.hpp"
#include "common/timezone.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/expr/expr_internal.hpp"
#include "execution/vector.hpp"

namespace rocksql {
namespace {

// Builds a `FLAT` Vector populated from a list of Values.
Vector MakeFlatVector(LogicalType type, const std::vector<Value>& values) {
  Vector vec(type, values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    vec.SetValue(i, values[i]);
  }
  return vec;
}

// Builds a `DICTIONARY` Vector by slicing a `FLAT` base Vector with `indices`.
Vector MakeDictVector(LogicalType type, const std::vector<Value>& base_values,
                      const std::vector<uint32_t>& indices) {
  Vector vec = MakeFlatVector(type, base_values);
  SelectionVector sel;
  sel.indices = indices;
  vec.Slice(sel, indices.size());
  return vec;
}

// Compares two scalar `Value` instances with IEEE-754 NaN equality for FLOAT8
// (since `std::numeric_limits<double>::quiet_NaN() == quiet_NaN()` is false in
// C++ `Value::operator==`, whereas PG treats NaN == NaN).
bool ValuesEqualPg(const Value& a, const Value& b) {
  if (a.IsNull() != b.IsNull()) {
    return false;
  }
  if (!(a.Type() == b.Type())) {
    return false;
  }
  if (a.IsNull()) {
    return true;
  }
  if (a.Type().id == TypeId::FLOAT8) {
    const double da = a.GetFloat8();
    const double db = b.GetFloat8();
    if (std::isnan(da) && std::isnan(db)) {
      return true;
    }
    return da == db;
  }
  return a == b;
}

// Verifies `expr_detail::EvalCastVectorized` produces row-for-row identical
// output to `Value::CastTo` across `FLAT` and `DICTIONARY` layouts.
void ExpectCastParity(const Vector& src, size_t count, LogicalType target) {
  UnifiedVectorFormat fmt;
  Vector out(target, count);

  Status st = expr_detail::EvalCastVectorized(src, target, count, &fmt, &out);
  ASSERT_TRUE(st.ok()) << "EvalCastVectorized failed for " << src.type().Name()
                       << " -> " << target.Name() << ": " << st.message();

  for (size_t i = 0; i < count; ++i) {
    auto expected = src.GetValue(i).CastTo(target);
    ASSERT_TRUE(expected.ok())
        << "Scalar CastTo unexpectedly failed at row " << i << ": "
        << expected.status().message();
    const Value actual = out.GetValue(i);
    EXPECT_TRUE(ValuesEqualPg(actual, expected.value()))
        << "Mismatch at row " << i << " for " << src.type().Name() << " -> "
        << target.Name() << ": actual=" << actual.ToPgText()
        << " expected=" << expected.value().ToPgText();
  }
}

// Verifies `expr_detail::EvalCastVectorized` fails with the expected SQLSTATE.
void ExpectCastError(const Vector& src, size_t count, LogicalType target,
                     SqlState expected_state) {
  UnifiedVectorFormat fmt;
  Vector out(target, count);

  Status st = expr_detail::EvalCastVectorized(src, target, count, &fmt, &out);
  ASSERT_FALSE(st.ok()) << "Expected error for " << src.type().Name() << " -> "
                        << target.Name();
  EXPECT_EQ(st.sql_state(), expected_state) << st.message();
}

// =============================================================================
// Task 1: Shared Unboxed `scalar_cast` & Vectorized Unboxed `CAST`
// =============================================================================

TEST(Phase52bTest, VectorizedCastParityBoundariesTimezoneAndFallback) {
  // ---------------------------------------------------------------------------
  // 1. Direct `scalar_cast` smoke check
  // ---------------------------------------------------------------------------
  {
    char buf32[16];
    EXPECT_EQ(scalar_cast::FormatInt4ToBuf(-2147483648, buf32), "-2147483648");

    char buf64[32];
    EXPECT_EQ(scalar_cast::FormatInt8ToBuf(std::numeric_limits<int64_t>::min(),
                                           buf64),
              "-9223372036854775808");

    auto p_i4 = scalar_cast::ParseInt4Raw("  -42  ");
    ASSERT_TRUE(p_i4.ok());
    EXPECT_EQ(p_i4.value(), -42);
  }

  // ---------------------------------------------------------------------------
  // 2. Numeric & Boolean casts across FLAT (all_valid), FLAT (nullable),
  //    DICTIONARY (sliced), CONSTANT (non-null & NULL), and oversized (1500)
  // ---------------------------------------------------------------------------
  const std::vector<Value> i4_valid = {
      Value::MakeInt4(0), Value::MakeInt4(1), Value::MakeInt4(-1),
      Value::MakeInt4(std::numeric_limits<int32_t>::min()),
      Value::MakeInt4(std::numeric_limits<int32_t>::max())};
  const std::vector<Value> i4_nullable = {
      Value::MakeInt4(0), Value::Null(TypeId::INT4), Value::MakeInt4(42),
      Value::Null(TypeId::INT4), Value::MakeInt4(-99)};

  for (const auto& target :
       std::vector<LogicalType>{LogicalType{TypeId::INT8},
                                LogicalType{TypeId::FLOAT8},
                                LogicalType{TypeId::BOOLEAN},
                                LogicalType::Numeric(18, 4),
                                LogicalType{TypeId::TEXT}}) {
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT4}, i4_valid),
                     i4_valid.size(), target);
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT4}, i4_nullable),
                     i4_nullable.size(), target);
    ExpectCastParity(
        MakeDictVector(LogicalType{TypeId::INT4}, i4_nullable, {4, 1, 2, 0, 2}),
        5, target);

    Vector c_val(LogicalType{TypeId::INT4}, 4);
    c_val.SetConstant(Value::MakeInt4(-123));
    ExpectCastParity(c_val, 4, target);

    Vector c_null(LogicalType{TypeId::INT4}, 4);
    c_null.SetConstant(Value::Null(TypeId::INT4));
    ExpectCastParity(c_null, 4, target);
  }

  // INT8 -> INT4 (valid + overflow 22003 + NULL-before-overflow).
  const std::vector<Value> i8_in_range = {
      Value::MakeInt8(0),
      Value::MakeInt8(std::numeric_limits<int32_t>::min()),
      Value::MakeInt8(std::numeric_limits<int32_t>::max()),
      Value::Null(TypeId::INT8)};
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT8}, i8_in_range),
                   i8_in_range.size(), LogicalType{TypeId::INT4});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT8}, i8_in_range),
                   i8_in_range.size(), LogicalType{TypeId::FLOAT8});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT8}, i8_in_range),
                   i8_in_range.size(), LogicalType{TypeId::BOOLEAN});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT8}, i8_in_range),
                   i8_in_range.size(), LogicalType::Numeric(22, 2));
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::INT8}, i8_in_range),
                   i8_in_range.size(), LogicalType{TypeId::TEXT});

  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::INT8},
                     {Value::MakeInt8(10),
                      Value::MakeInt8(
                          static_cast<int64_t>(
                              std::numeric_limits<int32_t>::max()) +
                          1LL)}),
      2, LogicalType{TypeId::INT4}, SqlState::NUMERIC_OUT_OF_RANGE);

  // BOOLEAN -> INT4, INT8, TEXT.
  const std::vector<Value> bool_vals = {Value::MakeBool(true),
                                        Value::MakeBool(false),
                                        Value::Null(TypeId::BOOLEAN)};
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::BOOLEAN}, bool_vals),
                   bool_vals.size(), LogicalType{TypeId::INT4});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::BOOLEAN}, bool_vals),
                   bool_vals.size(), LogicalType{TypeId::INT8});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::BOOLEAN}, bool_vals),
                   bool_vals.size(), LogicalType{TypeId::TEXT});

  // FLOAT8 -> INT4 / INT8 rounding, boundaries, NaN/Inf 22003, NUMERIC, TEXT.
  const std::vector<Value> f8_round = {
      Value::MakeFloat8(0.0), Value::MakeFloat8(-0.0), Value::MakeFloat8(1.5),
      Value::MakeFloat8(-1.5), Value::MakeFloat8(2.49),
      Value::MakeFloat8(-2.51), Value::Null(TypeId::FLOAT8)};
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::FLOAT8}, f8_round),
                   f8_round.size(), LogicalType{TypeId::INT4});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::FLOAT8}, f8_round),
                   f8_round.size(), LogicalType{TypeId::INT8});
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::FLOAT8}, f8_round),
                   f8_round.size(), LogicalType::Numeric(12, 3));

  const std::vector<Value> f8_specials = {
      Value::MakeFloat8(0.0),
      Value::MakeFloat8(-3.1415926535),
      Value::MakeFloat8(std::numeric_limits<double>::infinity()),
      Value::MakeFloat8(-std::numeric_limits<double>::infinity()),
      Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()),
      Value::Null(TypeId::FLOAT8)};
  ExpectCastParity(MakeFlatVector(LogicalType{TypeId::FLOAT8}, f8_specials),
                   f8_specials.size(), LogicalType{TypeId::TEXT});

  // FLOAT8 -> INT8 exact boundary: -2^63 is valid, +2^63 overflows.
  const double two_pow_63 = std::ldexp(1.0, 63);
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::FLOAT8},
                     {Value::MakeFloat8(-two_pow_63)}),
      1, LogicalType{TypeId::INT8});
  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::FLOAT8},
                     {Value::MakeFloat8(two_pow_63)}),
      1, LogicalType{TypeId::INT8}, SqlState::NUMERIC_OUT_OF_RANGE);
  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::FLOAT8},
                     {Value::MakeFloat8(
                         std::numeric_limits<double>::quiet_NaN())}),
      1, LogicalType{TypeId::INT4}, SqlState::NUMERIC_OUT_OF_RANGE);
  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::FLOAT8},
                     {Value::MakeFloat8(
                         std::numeric_limits<double>::infinity())}),
      1, LogicalType::Numeric(18, 6), SqlState::NUMERIC_OUT_OF_RANGE);

  // ---------------------------------------------------------------------------
  // 3. NUMERIC rescaling, rounding, and `NUMERIC(0, 0)` normalization on FLAT
  // ---------------------------------------------------------------------------
  const LogicalType num_10_4 = LogicalType::Numeric(10, 4);
  const std::vector<Value> num_vals = {
      Value::MakeNumeric(123456, 10, 4),   // 12.3456
      Value::MakeNumeric(-125000, 10, 4),  // -12.5000
      Value::MakeNumeric(0, 10, 4),
      Value::Null(num_10_4)};

  ExpectCastParity(MakeFlatVector(num_10_4, num_vals), num_vals.size(),
                   LogicalType::Numeric(12, 2));
  ExpectCastParity(MakeFlatVector(num_10_4, num_vals), num_vals.size(),
                   LogicalType::Numeric(18, 6));
  ExpectCastParity(MakeFlatVector(num_10_4, num_vals), num_vals.size(),
                   LogicalType{TypeId::INT4});
  ExpectCastParity(MakeFlatVector(num_10_4, num_vals), num_vals.size(),
                   LogicalType{TypeId::INT8});
  ExpectCastParity(MakeFlatVector(num_10_4, num_vals), num_vals.size(),
                   LogicalType{TypeId::FLOAT8});
  ExpectCastParity(MakeFlatVector(num_10_4, num_vals), num_vals.size(),
                   LogicalType{TypeId::TEXT});

  // Critical Builder Check #2: casting a FLAT INT4/TEXT/NUMERIC into
  // unparameterized `LogicalType{TypeId::NUMERIC}` (precision=0, scale=0) must
  // normalize `out->type_` to `NUMERIC(18, 6)` so `out.GetValue(i)` never
  // triggers `Value::MakeNumeric` precision/scale assertions!
  {
    const LogicalType unparam_numeric{TypeId::NUMERIC};
    UnifiedVectorFormat fmt;
    Vector src = MakeFlatVector(LogicalType{TypeId::INT4}, i4_nullable);
    Vector out(unparam_numeric, i4_nullable.size());

    Status st = expr_detail::EvalCastVectorized(src, unparam_numeric,
                                                i4_nullable.size(), &fmt, &out);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(out.type(), LogicalType::Numeric(18, 6));
    for (size_t i = 0; i < i4_nullable.size(); ++i) {
      auto expected = src.GetValue(i).CastTo(unparam_numeric);
      ASSERT_TRUE(expected.ok());
      EXPECT_EQ(out.GetValue(i), expected.value());
    }
  }

  // ---------------------------------------------------------------------------
  // 4. Temporal casts (`DATE <-> TIMESTAMP <-> TIMESTAMPTZ`) & timezone
  //    hoisting under non-UTC `ScopedTimeZone`
  // ---------------------------------------------------------------------------
  auto tz_plus8 = ResolveTimeZone("+08:00");
  ASSERT_TRUE(tz_plus8.ok()) << tz_plus8.status().message();
  {
    ScopedTimeZone tz_guard(tz_plus8.value());

    const std::vector<Value> dates = {
        Value::MakeDate(0), Value::MakeDate(9500), Value::MakeDate(-1),
        Value::Null(TypeId::DATE)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::DATE}, dates),
                     dates.size(), LogicalType{TypeId::TIMESTAMP});
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::DATE}, dates),
                     dates.size(), LogicalType{TypeId::TIMESTAMPTZ});
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::DATE}, dates),
                     dates.size(), LogicalType{TypeId::TEXT});

    const std::vector<Value> timestamps = {
        Value::MakeTimestamp(0), Value::MakeTimestamp(-1),
        Value::MakeTimestamp(86'400'000'000LL * 9500 + 45'123'456LL),
        Value::Null(TypeId::TIMESTAMP)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TIMESTAMP}, timestamps),
                     timestamps.size(), LogicalType{TypeId::DATE});
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TIMESTAMP}, timestamps),
                     timestamps.size(), LogicalType{TypeId::TIMESTAMPTZ});
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TIMESTAMP}, timestamps),
                     timestamps.size(), LogicalType{TypeId::TEXT});

    const std::vector<Value> timestamptzs = {
        Value::MakeTimestampTz(0), Value::MakeTimestampTz(-3600'000'000LL),
        Value::MakeTimestampTz(86'400'000'000LL * 9500 + 123'456LL),
        Value::Null(TypeId::TIMESTAMPTZ)};
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::TIMESTAMPTZ}, timestamptzs),
        timestamptzs.size(), LogicalType{TypeId::TIMESTAMP});
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::TIMESTAMPTZ}, timestamptzs),
        timestamptzs.size(), LogicalType{TypeId::DATE});
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::TIMESTAMPTZ}, timestamptzs),
        timestamptzs.size(), LogicalType{TypeId::TEXT});

    // TEXT -> TIMESTAMPTZ must respect active session timezone (+08:00).
    const std::vector<Value> tz_texts = {
        Value::MakeText("2026-06-01 12:00:00"),
        Value::MakeText("2026-06-01 12:00:00Z"),
        Value::MakeText("2026-06-01"),
        Value::Null(TypeId::TEXT)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TEXT}, tz_texts),
                     tz_texts.size(), LogicalType{TypeId::TIMESTAMPTZ});
  }

  // ---------------------------------------------------------------------------
  // 5. TEXT -> Scalar parsing, error SQLSTATEs & NULL-before-error
  // ---------------------------------------------------------------------------
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("true"), Value::MakeText("f"),
                      Value::MakeText(" 1 "), Value::MakeText("off"),
                      Value::Null(TypeId::TEXT)}),
      5, LogicalType{TypeId::BOOLEAN});
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("42"), Value::MakeText(" -2147483648 "),
                      Value::Null(TypeId::TEXT)}),
      3, LogicalType{TypeId::INT4});
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("9223372036854775807"),
                      Value::MakeText("-9223372036854775808"),
                      Value::Null(TypeId::TEXT)}),
      3, LogicalType{TypeId::INT8});
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("3.14"), Value::MakeText("NaN"),
                      Value::MakeText("-Infinity"), Value::Null(TypeId::TEXT)}),
      4, LogicalType{TypeId::FLOAT8});
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("123.4567"), Value::MakeText("-0.005"),
                      Value::Null(TypeId::TEXT)}),
      3, LogicalType::Numeric(10, 2));
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("2026-12-05"), Value::Null(TypeId::TEXT)}),
      2, LogicalType{TypeId::DATE});
  ExpectCastParity(
      MakeFlatVector(LogicalType{TypeId::TEXT},
                     {Value::MakeText("2026-12-05 14:30:00.125"),
                      Value::MakeText("2026-12-05"), Value::Null(TypeId::TEXT)}),
      3, LogicalType{TypeId::TIMESTAMP});

  // Malformed text error codes (`22P02`, `22007`, `22003`).
  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::TEXT}, {Value::MakeText("not_an_int")}),
      1, LogicalType{TypeId::INT4}, SqlState::INVALID_TEXT_REPRESENTATION);
  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::TEXT}, {Value::MakeText("9999999999")}),
      1, LogicalType{TypeId::INT4}, SqlState::NUMERIC_OUT_OF_RANGE);
  ExpectCastError(
      MakeFlatVector(LogicalType{TypeId::TEXT}, {Value::MakeText("2026-02-30")}),
      1, LogicalType{TypeId::DATE}, SqlState::INVALID_DATETIME_FORMAT);

  // ---------------------------------------------------------------------------
  // 6. Oversized (1500-row) batch exercising `UnifiedVectorFormat::owned_sel`
  // ---------------------------------------------------------------------------
  {
    constexpr size_t kOversized = 1500;
    std::vector<Value> big_vals;
    big_vals.reserve(kOversized);
    for (size_t i = 0; i < kOversized; ++i) {
      if (i % 17 == 0) {
        big_vals.push_back(Value::Null(TypeId::INT4));
      } else {
        big_vals.push_back(Value::MakeInt4(static_cast<int32_t>(i) - 700));
      }
    }
    Vector big_flat = MakeFlatVector(LogicalType{TypeId::INT4}, big_vals);
    ExpectCastParity(big_flat, kOversized, LogicalType{TypeId::INT8});
    ExpectCastParity(big_flat, kOversized, LogicalType{TypeId::TEXT});
    ExpectCastParity(big_flat, kOversized, LogicalType::Numeric(18, 4));
  }

  // ---------------------------------------------------------------------------
  // 7. Cold / composite fallback & SQL_NULL edge cases
  // ---------------------------------------------------------------------------
  {
    const LogicalType arr_i4 = LogicalType::Array(LogicalType{TypeId::INT4});
    const LogicalType arr_i8 = LogicalType::Array(LogicalType{TypeId::INT8});
    const std::vector<Value> arrays = {
        Value::MakeArray(arr_i4, {Value::MakeInt4(1), Value::Null(TypeId::INT4),
                                  Value::MakeInt4(3)}),
        Value::Null(arr_i4)};
    ExpectCastParity(MakeFlatVector(arr_i4, arrays), arrays.size(), arr_i8);

    const std::vector<Value> jsonbs = {Value::MakeJsonb("42"),
                                       Value::Null(TypeId::JSONB)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::JSONB}, jsonbs),
                     jsonbs.size(), LogicalType{TypeId::INT4});

    PgUuid u{};
    u.bytes[0] = 0x12;
    u.bytes[15] = 0xab;
    const std::vector<Value> uuids = {Value::MakeUuid(u),
                                      Value::Null(TypeId::UUID)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::UUID}, uuids),
                     uuids.size(), LogicalType{TypeId::TEXT});

    // Untyped FLAT SQL_NULL -> INT4 produces constant typed NULL.
    Vector sql_null_vec(LogicalType{TypeId::SQL_NULL}, 3);
    for (size_t i = 0; i < 3; ++i) {
      sql_null_vec.SetNull(i);
    }
    ExpectCastParity(sql_null_vec, 3, LogicalType{TypeId::INT4});

    // All-NULL INT4 -> SQL_NULL succeeds; non-null INT4 -> SQL_NULL fails.
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::INT4},
                       {Value::Null(TypeId::INT4), Value::Null(TypeId::INT4)}),
        2, LogicalType{TypeId::SQL_NULL});
    ExpectCastError(
        MakeFlatVector(LogicalType{TypeId::INT4}, {Value::MakeInt4(7)}), 1,
        LogicalType{TypeId::SQL_NULL}, SqlState::FEATURE_NOT_SUPPORTED);
  }
}

}  // namespace
}  // namespace rocksql
