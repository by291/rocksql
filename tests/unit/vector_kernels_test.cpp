// =============================================================================
// tests/unit/vector_kernels_test.cpp — Vector Kernel Tests
// =============================================================================
//
// Verifies SIMD vector kernels & fused selection in isolation:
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

#include "planner/physical_expr.hpp"
#include "common/status.hpp"
#include "common/timezone.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "runtime/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expr/expr_internal.hpp"
#include "execution/expr/vector_kernels.hpp"
#include "execution/expression_executor.hpp"
#include "runtime/vector.hpp"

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
void ExpectCastParity(const Vector& src, size_t count, LogicalType target,
                      const TimeZoneSpec* tz = nullptr) {
  UnifiedVectorFormat fmt;
  Vector out(target, count);

  Status st =
      expr_detail::EvalCastVectorized(src, target, count, &fmt, &out, tz);
  ASSERT_TRUE(st.ok()) << "EvalCastVectorized failed for " << src.type().Name()
                       << " -> " << target.Name() << ": " << st.message();

  for (size_t i = 0; i < count; ++i) {
    auto expected = src.GetValue(i).CastTo(target, tz);
    ASSERT_TRUE(expected.ok())
        << "Scalar CastTo unexpectedly failed at row " << i << ": "
        << expected.status().message();
    const Value actual = out.GetValue(i);
    EXPECT_TRUE(ValuesEqualPg(actual, expected.value()))
        << "Mismatch at row " << i << " for " << src.type().Name() << " -> "
        << target.Name() << ": actual=" << actual.ToPgText(tz)
        << " expected=" << expected.value().ToPgText(tz);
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

TEST(VectorKernelsTest, VectorizedCastParityBoundariesTimezoneAndFallback) {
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
  //    hoisting under non-UTC explicit `TimeZoneSpec*`
  // ---------------------------------------------------------------------------
  auto tz_plus8 = ResolveTimeZone("+08:00");
  ASSERT_TRUE(tz_plus8.ok()) << tz_plus8.status().message();
  {
    const TimeZoneSpec* tz = tz_plus8.value().get();

    const std::vector<Value> dates = {
        Value::MakeDate(0), Value::MakeDate(9500), Value::MakeDate(-1),
        Value::Null(TypeId::DATE)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::DATE}, dates),
                     dates.size(), LogicalType{TypeId::TIMESTAMP}, tz);
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::DATE}, dates),
                     dates.size(), LogicalType{TypeId::TIMESTAMPTZ}, tz);
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::DATE}, dates),
                     dates.size(), LogicalType{TypeId::TEXT}, tz);

    const std::vector<Value> timestamps = {
        Value::MakeTimestamp(0), Value::MakeTimestamp(-1),
        Value::MakeTimestamp(86'400'000'000LL * 9500 + 45'123'456LL),
        Value::Null(TypeId::TIMESTAMP)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TIMESTAMP}, timestamps),
                     timestamps.size(), LogicalType{TypeId::DATE}, tz);
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TIMESTAMP}, timestamps),
                     timestamps.size(), LogicalType{TypeId::TIMESTAMPTZ}, tz);
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TIMESTAMP}, timestamps),
                     timestamps.size(), LogicalType{TypeId::TEXT}, tz);

    const std::vector<Value> timestamptzs = {
        Value::MakeTimestampTz(0), Value::MakeTimestampTz(-3600'000'000LL),
        Value::MakeTimestampTz(86'400'000'000LL * 9500 + 123'456LL),
        Value::Null(TypeId::TIMESTAMPTZ)};
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::TIMESTAMPTZ}, timestamptzs),
        timestamptzs.size(), LogicalType{TypeId::TIMESTAMP}, tz);
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::TIMESTAMPTZ}, timestamptzs),
        timestamptzs.size(), LogicalType{TypeId::DATE}, tz);
    ExpectCastParity(
        MakeFlatVector(LogicalType{TypeId::TIMESTAMPTZ}, timestamptzs),
        timestamptzs.size(), LogicalType{TypeId::TEXT}, tz);

    // TEXT -> TIMESTAMPTZ must respect explicit session timezone (+08:00).
    const std::vector<Value> tz_texts = {
        Value::MakeText("2026-06-01 12:00:00"),
        Value::MakeText("2026-06-01 12:00:00Z"),
        Value::MakeText("2026-06-01"),
        Value::Null(TypeId::TEXT)};
    ExpectCastParity(MakeFlatVector(LogicalType{TypeId::TEXT}, tz_texts),
                     tz_texts.size(), LogicalType{TypeId::TIMESTAMPTZ}, tz);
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

    const std::vector<Value> jsonbs = {
        Value::ParseFromText(TypeId::JSONB, "42").value(),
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

// =============================================================================
// Task 2: SIMD-Friendly Templated Unary, Binary, Distinct & Batch NUMERIC
// =============================================================================

TEST(VectorKernelsTest, TemplatedUnaryBinaryArithmeticOverflowAndNullSafety) {
  UnifiedVectorFormat l_fmt;
  UnifiedVectorFormat r_fmt;

  // ---------------------------------------------------------------------------
  // 1. Unary PLUS (zero-copy) & MINUS across INT4, INT8, FLOAT8, NUMERIC
  // ---------------------------------------------------------------------------
  {
    Vector v_i4 = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(0), Value::MakeInt4(7), Value::MakeInt4(-42),
         Value::Null(TypeId::INT4)});
    Vector out(LogicalType{TypeId::INT4}, 4);
    bool handled = false;

    ASSERT_TRUE(expr_detail::TryEvalUnaryVectorized(
                    UnaryOp::PLUS, LogicalType{TypeId::INT4}, v_i4, 4, &l_fmt,
                    &out, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(out.GetValue(i), v_i4.GetValue(i));
    }

    ASSERT_TRUE(expr_detail::TryEvalUnaryVectorized(
                    UnaryOp::MINUS, LogicalType{TypeId::INT4}, v_i4, 4, &l_fmt,
                    &out, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out.GetValue(0), Value::MakeInt4(0));
    EXPECT_EQ(out.GetValue(1), Value::MakeInt4(-7));
    EXPECT_EQ(out.GetValue(2), Value::MakeInt4(42));
    EXPECT_TRUE(out.GetValue(3).IsNull());

    // INT32_MIN unary negation -> 22003; INT64_MIN unary negation -> 22003.
    Vector v_min4 = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(std::numeric_limits<int32_t>::min())});
    Status st4 = expr_detail::TryEvalUnaryVectorized(
        UnaryOp::MINUS, LogicalType{TypeId::INT4}, v_min4, 1, &l_fmt, &out,
        &handled);
    EXPECT_TRUE(handled);
    EXPECT_EQ(st4.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    Vector v_min8 = MakeFlatVector(
        LogicalType{TypeId::INT8},
        {Value::MakeInt8(std::numeric_limits<int64_t>::min())});
    Vector out8(LogicalType{TypeId::INT8}, 1);
    Status st8 = expr_detail::TryEvalUnaryVectorized(
        UnaryOp::MINUS, LogicalType{TypeId::INT8}, v_min8, 1, &l_fmt, &out8,
        &handled);
    EXPECT_TRUE(handled);
    EXPECT_EQ(st8.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // NUMERIC unary MINUS (canonicalizes -0 to 0).
    const LogicalType num_t = LogicalType::Numeric(10, 2);
    Vector v_num = MakeFlatVector(
        num_t, {Value::MakeNumeric(1250, 10, 2), Value::MakeNumeric(0, 10, 2),
                Value::Null(num_t)});
    Vector out_num(num_t, 3);
    ASSERT_TRUE(expr_detail::TryEvalUnaryVectorized(UnaryOp::MINUS, num_t,
                                                    v_num, 3, &l_fmt, &out_num,
                                                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_num.GetValue(0), Value::MakeNumeric(-1250, 10, 2));
    EXPECT_EQ(out_num.GetValue(1), Value::MakeNumeric(0, 10, 2));
    EXPECT_TRUE(out_num.GetValue(2).IsNull());

    // FLOAT8 unary MINUS.
    Vector v_f8 = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(3.5), Value::MakeFloat8(-2.25)});
    Vector out_f8(LogicalType{TypeId::FLOAT8}, 2);
    ASSERT_TRUE(expr_detail::TryEvalUnaryVectorized(
                    UnaryOp::MINUS, LogicalType{TypeId::FLOAT8}, v_f8, 2,
                    &l_fmt, &out_f8, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_f8.GetValue(0), Value::MakeFloat8(-3.5));
    EXPECT_EQ(out_f8.GetValue(1), Value::MakeFloat8(2.25));
  }

  // ---------------------------------------------------------------------------
  // 2. INT4 & INT8 arithmetic (`FLAT+FLAT`, `FLAT+CONST`, `CONST+FLAT`,
  //    `DICTIONARY`, nullable) + exact PG overflow & div/mod edge cases
  // ---------------------------------------------------------------------------
  {
    Vector flat_l = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(10), Value::MakeInt4(-20), Value::MakeInt4(35)});
    Vector flat_r = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(3), Value::MakeInt4(4), Value::MakeInt4(-5)});
    Vector const_r(LogicalType{TypeId::INT4}, 3);
    const_r.SetConstant(Value::MakeInt4(5));
    Vector const_l(LogicalType{TypeId::INT4}, 3);
    const_l.SetConstant(Value::MakeInt4(100));
    Vector out(LogicalType{TypeId::INT4}, 3);
    bool handled = false;

    // FLAT + FLAT ADD
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::ADD, flat_l, flat_r, 3, &l_fmt, &r_fmt, &out,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out.GetValue(0), Value::MakeInt4(13));
    EXPECT_EQ(out.GetValue(1), Value::MakeInt4(-16));
    EXPECT_EQ(out.GetValue(2), Value::MakeInt4(30));

    // FLAT + CONST MUL & DIV (hoisted constant divisor fast path)
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::MUL, flat_l, const_r, 3, &l_fmt, &r_fmt, &out,
                    &handled)
                    .ok());
    EXPECT_EQ(out.GetValue(0), Value::MakeInt4(50));
    EXPECT_EQ(out.GetValue(1), Value::MakeInt4(-100));
    EXPECT_EQ(out.GetValue(2), Value::MakeInt4(175));

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::DIV, flat_l, const_r, 3, &l_fmt, &r_fmt, &out,
                    &handled)
                    .ok());
    EXPECT_EQ(out.GetValue(0), Value::MakeInt4(2));
    EXPECT_EQ(out.GetValue(1), Value::MakeInt4(-4));
    EXPECT_EQ(out.GetValue(2), Value::MakeInt4(7));

    // CONST + FLAT SUB
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::SUB, const_l, flat_r, 3, &l_fmt, &r_fmt, &out,
                    &handled)
                    .ok());
    EXPECT_EQ(out.GetValue(0), Value::MakeInt4(97));
    EXPECT_EQ(out.GetValue(1), Value::MakeInt4(96));
    EXPECT_EQ(out.GetValue(2), Value::MakeInt4(105));

    // INT32_MIN / -1 -> 22003, INT32_MIN % -1 == 0 (both FLAT and CONST RHS).
    Vector v_min4 = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(std::numeric_limits<int32_t>::min())});
    Vector c_neg1(LogicalType{TypeId::INT4}, 1);
    c_neg1.SetConstant(Value::MakeInt4(-1));
    Vector out1(LogicalType{TypeId::INT4}, 1);

    Status st_div_min4 = expr_detail::TryEvalBinaryVectorized(
        BinaryOp::DIV, v_min4, c_neg1, 1, &l_fmt, &r_fmt, &out1, &handled);
    EXPECT_EQ(st_div_min4.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::MOD, v_min4, c_neg1, 1, &l_fmt, &r_fmt, &out1,
                    &handled)
                    .ok());
    EXPECT_EQ(out1.GetValue(0), Value::MakeInt4(0));

    // INT64_MIN / -1 -> 22003, INT64_MIN % -1 == 0.
    Vector v_min8 = MakeFlatVector(
        LogicalType{TypeId::INT8},
        {Value::MakeInt8(std::numeric_limits<int64_t>::min())});
    Vector c_neg1_8(LogicalType{TypeId::INT8}, 1);
    c_neg1_8.SetConstant(Value::MakeInt8(-1));
    Vector out1_8(LogicalType{TypeId::INT8}, 1);

    Status st_div_min8 = expr_detail::TryEvalBinaryVectorized(
        BinaryOp::DIV, v_min8, c_neg1_8, 1, &l_fmt, &r_fmt, &out1_8, &handled);
    EXPECT_EQ(st_div_min8.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::MOD, v_min8, c_neg1_8, 1, &l_fmt, &r_fmt, &out1_8,
                    &handled)
                    .ok());
    EXPECT_EQ(out1_8.GetValue(0), Value::MakeInt8(0));

    // NULL-before-error: FLAT all-NULL LHS divided by CONSTANT 0 -> all NULL
    // (MUST NOT trigger 22012!), and INT_MAX + NULL -> NULL (no 22003!).
    Vector all_null_i4 = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::Null(TypeId::INT4), Value::Null(TypeId::INT4)});
    Vector c_zero(LogicalType{TypeId::INT4}, 2);
    c_zero.SetConstant(Value::MakeInt4(0));
    Vector out2(LogicalType{TypeId::INT4}, 2);

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::DIV, all_null_i4, c_zero, 2, &l_fmt, &r_fmt,
                    &out2, &handled)
                    .ok());
    EXPECT_TRUE(out2.GetValue(0).IsNull());
    EXPECT_TRUE(out2.GetValue(1).IsNull());

    Vector max_and_ok = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(std::numeric_limits<int32_t>::max()),
         Value::MakeInt4(10)});
    Vector null_and_ok = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::Null(TypeId::INT4), Value::MakeInt4(5)});
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::ADD, max_and_ok, null_and_ok, 2, &l_fmt, &r_fmt,
                    &out2, &handled)
                    .ok());
    EXPECT_TRUE(out2.GetValue(0).IsNull());
    EXPECT_EQ(out2.GetValue(1), Value::MakeInt4(15));
  }

  // ---------------------------------------------------------------------------
  // 3. FLOAT8 arithmetic: finite overflow 22003, Inf+1==Inf, div-by-0 22012
  // ---------------------------------------------------------------------------
  {
    Vector out(LogicalType{TypeId::FLOAT8}, 2);
    bool handled = false;

    Vector big = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(1e308), Value::MakeFloat8(1e308)});
    Status st_ovf = expr_detail::TryEvalBinaryVectorized(
        BinaryOp::ADD, big, big, 2, &l_fmt, &r_fmt, &out, &handled);
    EXPECT_EQ(st_ovf.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // Inf + 1.0 == Inf, NaN + 1.0 == NaN (NOT 22003!).
    Vector inf_nan = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(std::numeric_limits<double>::infinity()),
         Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())});
    Vector c_one(LogicalType{TypeId::FLOAT8}, 2);
    c_one.SetConstant(Value::MakeFloat8(1.0));
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::ADD, inf_nan, c_one, 2, &l_fmt, &r_fmt, &out,
                    &handled)
                    .ok());
    EXPECT_TRUE(std::isinf(out.GetValue(0).GetFloat8()));
    EXPECT_TRUE(std::isnan(out.GetValue(1).GetFloat8()));

    // 1.0 / -0.0 and 0.0 / 0.0 -> 22012.
    Vector num_f = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(1.0), Value::MakeFloat8(0.0)});
    Vector neg_zero = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(-0.0), Value::MakeFloat8(0.0)});
    Status st_div0 = expr_detail::TryEvalBinaryVectorized(
        BinaryOp::DIV, num_f, neg_zero, 2, &l_fmt, &r_fmt, &out, &handled);
    EXPECT_EQ(st_div0.sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // ---------------------------------------------------------------------------
  // 4. DATE +/- INT4, DATE - DATE & Batch NUMERIC (incl. mismatched all-NULL)
  // ---------------------------------------------------------------------------
  {
    Vector dates = MakeFlatVector(LogicalType{TypeId::DATE},
                                  {Value::MakeDate(100), Value::MakeDate(200)});
    Vector deltas = MakeFlatVector(LogicalType{TypeId::INT4},
                                   {Value::MakeInt4(10), Value::MakeInt4(-5)});
    Vector out_d(LogicalType{TypeId::DATE}, 2);
    Vector out_i(LogicalType{TypeId::INT4}, 2);
    bool handled = false;

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::ADD, dates, deltas, 2, &l_fmt, &r_fmt, &out_d,
                    &handled)
                    .ok());
    EXPECT_EQ(out_d.GetValue(0), Value::MakeDate(110));
    EXPECT_EQ(out_d.GetValue(1), Value::MakeDate(195));

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::SUB, dates, deltas, 2, &l_fmt, &r_fmt, &out_d,
                    &handled)
                    .ok());
    EXPECT_EQ(out_d.GetValue(0), Value::MakeDate(90));
    EXPECT_EQ(out_d.GetValue(1), Value::MakeDate(205));

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::SUB, dates, dates, 2, &l_fmt, &r_fmt, &out_i,
                    &handled)
                    .ok());
    EXPECT_EQ(out_i.GetValue(0), Value::MakeInt4(0));
    EXPECT_EQ(out_i.GetValue(1), Value::MakeInt4(0));

    // Batch NUMERIC arithmetic + mismatched all-NULL safety.
    const LogicalType n10_2 = LogicalType::Numeric(10, 2);
    const LogicalType n10_4 = LogicalType::Numeric(10, 4);
    Vector nl = MakeFlatVector(
        n10_2, {Value::MakeNumeric(150, 10, 2), Value::MakeNumeric(-250, 10, 2)});
    Vector nr = MakeFlatVector(
        n10_2, {Value::MakeNumeric(50, 10, 2), Value::MakeNumeric(100, 10, 2)});
    Vector out_n(n10_2, 2);

    ASSERT_TRUE(expr_detail::EvalNumericBinaryBatch(BinaryOp::ADD, nl, nr, 2,
                                                    &l_fmt, &r_fmt, &out_n)
                    .ok());
    EXPECT_EQ(out_n.GetValue(0), Value::MakeNumeric(200, 10, 2));
    EXPECT_EQ(out_n.GetValue(1), Value::MakeNumeric(-150, 10, 2));

    // All-NULL mismatched NUMERIC specs must return NULL (not INTERNAL_ERROR).
    Vector nl_null = MakeFlatVector(n10_2, {Value::Null(n10_2), Value::Null(n10_2)});
    Vector nr_mis = MakeFlatVector(n10_4, {Value::MakeNumeric(100, 10, 4),
                                           Value::Null(n10_4)});
    ASSERT_TRUE(expr_detail::EvalNumericBinaryBatch(BinaryOp::ADD, nl_null,
                                                    nr_mis, 2, &l_fmt, &r_fmt,
                                                    &out_n)
                    .ok());
    EXPECT_TRUE(out_n.GetValue(0).IsNull());
    EXPECT_TRUE(out_n.GetValue(1).IsNull());

    // Non-NULL mismatched NUMERIC specs must return INTERNAL_ERROR.
    Status st_mis = expr_detail::EvalNumericBinaryBatch(
        BinaryOp::ADD, nl, nr_mis, 2, &l_fmt, &r_fmt, &out_n);
    EXPECT_EQ(st_mis.sql_state(), SqlState::INTERNAL_ERROR);
  }
}

TEST(VectorKernelsTest, TemplatedComparisonsFloat8NanDistinctConcatAndOversized) {
  UnifiedVectorFormat l_fmt;
  UnifiedVectorFormat r_fmt;
  bool handled = false;

  // ---------------------------------------------------------------------------
  // 1. FLOAT8 comparisons: pure IEEE fast path (no NaN) vs tail-NaN & CONST-NaN
  //    PG ordering (`-Inf < finite < +Inf < NaN`, `-0.0 == +0.0`, `NaN == NaN`)
  // ---------------------------------------------------------------------------
  {
    const double kNan = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();

    // Pure non-NaN batch (exercises SIMD IEEE path) including -0.0 == +0.0.
    Vector l_clean = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(-kInf), Value::MakeFloat8(-0.0),
         Value::MakeFloat8(3.5), Value::MakeFloat8(kInf)});
    Vector r_clean = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(-kInf), Value::MakeFloat8(0.0),
         Value::MakeFloat8(2.5), Value::MakeFloat8(kInf)});
    Vector out_b(LogicalType{TypeId::BOOLEAN}, 4);

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::EQ, l_clean, r_clean, 4, &l_fmt, &r_fmt, &out_b,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(true));  // -0.0 == +0.0
    EXPECT_EQ(out_b.GetValue(2), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(3), Value::MakeBool(true));

    // Tail NaN batch (triggers NaN scan fallback to PG total ordering).
    Vector l_nan = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(1.0), Value::MakeFloat8(kInf),
         Value::MakeFloat8(kNan), Value::MakeFloat8(kNan)});
    Vector r_nan = MakeFlatVector(
        LogicalType{TypeId::FLOAT8},
        {Value::MakeFloat8(2.0), Value::MakeFloat8(kNan),
         Value::MakeFloat8(kInf), Value::MakeFloat8(kNan)});

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::EQ, l_nan, r_nan, 4, &l_fmt, &r_fmt, &out_b,
                    &handled)
                    .ok());
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(2), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(3), Value::MakeBool(true));  // PG: NaN == NaN

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::GT, l_nan, r_nan, 4, &l_fmt, &r_fmt, &out_b,
                    &handled)
                    .ok());
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));  // +Inf < NaN
    EXPECT_EQ(out_b.GetValue(2), Value::MakeBool(true));   // NaN > +Inf
    EXPECT_EQ(out_b.GetValue(3), Value::MakeBool(false));

    // CONSTANT NaN RHS vs FLAT LHS.
    Vector c_nan(LogicalType{TypeId::FLOAT8}, 4);
    c_nan.SetConstant(Value::MakeFloat8(kNan));
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::EQ, l_nan, c_nan, 4, &l_fmt, &r_fmt, &out_b,
                    &handled)
                    .ok());
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(2), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(3), Value::MakeBool(true));
  }

  // ---------------------------------------------------------------------------
  // 2. TEXT / BYTEA CONCAT & UUID / INTERVAL comparisons
  // ---------------------------------------------------------------------------
  {
    Vector tl = MakeFlatVector(
        LogicalType{TypeId::TEXT},
        {Value::MakeText("rock"), Value::Null(TypeId::TEXT),
         Value::MakeText("")});
    Vector tr = MakeFlatVector(
        LogicalType{TypeId::TEXT},
        {Value::MakeText("sql"), Value::MakeText("x"), Value::MakeText("v2")});
    Vector out_t(LogicalType{TypeId::TEXT}, 3);

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::CONCAT, tl, tr, 3, &l_fmt, &r_fmt, &out_t,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_t.GetValue(0), Value::MakeText("rocksql"));
    EXPECT_TRUE(out_t.GetValue(1).IsNull());
    EXPECT_EQ(out_t.GetValue(2), Value::MakeText("v2"));

    // UUID & INTERVAL comparisons.
    PgUuid u1{};
    PgUuid u2{};
    u1.bytes[15] = 1;
    u2.bytes[15] = 2;
    Vector vu1 = MakeFlatVector(LogicalType{TypeId::UUID},
                                {Value::MakeUuid(u1), Value::MakeUuid(u2)});
    Vector vu2 = MakeFlatVector(LogicalType{TypeId::UUID},
                                {Value::MakeUuid(u2), Value::MakeUuid(u2)});
    Vector out_b(LogicalType{TypeId::BOOLEAN}, 2);
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::LT, vu1, vu2, 2, &l_fmt, &r_fmt, &out_b, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));

    Vector vi1 = MakeFlatVector(
        LogicalType{TypeId::INTERVAL},
        {Value::MakeInterval(PgInterval{0, 1, 0}),
         Value::MakeInterval(PgInterval{0, 2, 0})});
    Vector vi2 = MakeFlatVector(
        LogicalType{TypeId::INTERVAL},
        {Value::MakeInterval(PgInterval{0, 2, 0}),
         Value::MakeInterval(PgInterval{0, 1, 0})});
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::LT, vi1, vi2, 2, &l_fmt, &r_fmt, &out_b, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));
  }

  // ---------------------------------------------------------------------------
  // 3. IS [NOT] DISTINCT FROM (including FLAT SQL_NULL vs typed & SQL_NULL)
  // ---------------------------------------------------------------------------
  {
    Vector sql_null_flat(LogicalType{TypeId::SQL_NULL}, 3);
    for (size_t i = 0; i < 3; ++i) {
      sql_null_flat.SetNull(i);
    }
    Vector typed = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(1), Value::Null(TypeId::INT4), Value::MakeInt4(2)});
    Vector out_b(LogicalType{TypeId::BOOLEAN}, 3);

    ASSERT_TRUE(expr_detail::TryEvalDistinctVectorized(
                    /*want_distinct=*/true, sql_null_flat, typed, 3, &l_fmt,
                    &r_fmt, &out_b, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(2), Value::MakeBool(true));

    ASSERT_TRUE(expr_detail::TryEvalDistinctVectorized(
                    /*want_distinct=*/false, sql_null_flat, sql_null_flat, 3,
                    &l_fmt, &r_fmt, &out_b, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(out_b.GetValue(i), Value::MakeBool(true));
    }
  }

  // ---------------------------------------------------------------------------
  // 4. Oversized (1500-row) batch exercising `UnifiedVectorFormat::owned_sel`
  // ---------------------------------------------------------------------------
  {
    constexpr size_t kRows = 1500;
    std::vector<Value> lv;
    std::vector<Value> rv;
    lv.reserve(kRows);
    rv.reserve(kRows);
    for (size_t i = 0; i < kRows; ++i) {
      lv.push_back(Value::MakeInt8(static_cast<int64_t>(i)));
      rv.push_back(Value::MakeInt8(static_cast<int64_t>(i * 2)));
    }
    Vector vl = MakeFlatVector(LogicalType{TypeId::INT8}, lv);
    Vector vr = MakeFlatVector(LogicalType{TypeId::INT8}, rv);
    Vector out_sum(LogicalType{TypeId::INT8}, kRows);
    Vector out_lt(LogicalType{TypeId::BOOLEAN}, kRows);

    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::ADD, vl, vr, kRows, &l_fmt, &r_fmt, &out_sum,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::LT, vl, vr, kRows, &l_fmt, &r_fmt, &out_lt,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);

    for (size_t i = 0; i < kRows; ++i) {
      EXPECT_EQ(out_sum.GetValue(i), Value::MakeInt8(static_cast<int64_t>(i * 3)));
      EXPECT_EQ(out_lt.GetValue(i), Value::MakeBool(i > 0));
    }
  }
}

// =============================================================================
// Task 3: Wired `ExpressionExecutor` (`EvalUnary`, `EvalBinary`, `EvalCast`)
// =============================================================================

namespace {

// Builds a `CASE WHEN col0 > 0 THEN NULL ELSE NULL END` expression producing a
// non-`CONSTANT` `FLAT` vector of `TypeId::SQL_NULL` (`std::monostate` payload).
std::unique_ptr<PhysicalExpr> MakeFlatSqlNullCaseExpr() {
  auto cond = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}, "c0"),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)));

  std::vector<PhysicalCaseWhen> whens;
  whens.push_back(PhysicalCaseWhen{
      std::move(cond),
      std::make_unique<PhysicalConstantExpr>(Value::Null(TypeId::SQL_NULL))});

  return std::make_unique<PhysicalCaseExpr>(
      LogicalType{TypeId::SQL_NULL}, std::move(whens),
      std::make_unique<PhysicalConstantExpr>(Value::Null(TypeId::SQL_NULL)));
}

}  // namespace

TEST(VectorKernelsTest, ExpressionExecutorHoistedKernelsSqlNullAndZeroPinning) {
  const std::vector<LogicalType> schema = {LogicalType{TypeId::INT4},
                                           LogicalType{TypeId::TEXT},
                                           LogicalType{TypeId::JSONB}};
  DataChunk chunk;
  chunk.Initialize(schema, 4);
  chunk.SetCardinality(4);

  chunk.data(0).SetInt4(0, 10);
  chunk.data(0).SetInt4(1, -5);
  chunk.data(0).SetNull(2);
  chunk.data(0).SetInt4(3, 20);

  chunk.data(1).SetText(0, "100");
  chunk.data(1).SetText(1, "-50");
  chunk.data(1).SetNull(2);
  chunk.data(1).SetText(3, "25");

  chunk.data(2).SetJsonb(
      0, Value::ParseFromText(TypeId::JSONB, R"({"a":1})").value().GetJsonb());
  chunk.data(2).SetJsonb(
      1, Value::ParseFromText(TypeId::JSONB, R"({"a":2})").value().GetJsonb());
  chunk.data(2).SetNull(2);
  chunk.data(2).SetJsonb(
      3, Value::ParseFromText(TypeId::JSONB, R"({"a":3})").value().GetJsonb());

  // ---------------------------------------------------------------------------
  // 1. Non-`CONSTANT` `FLAT` `TypeId::SQL_NULL` feeding Unary, Binary,
  //    IS DISTINCT FROM, and CAST (Builder Check Resolution #1)
  // ---------------------------------------------------------------------------
  {
    // `- (CASE WHEN c0 > 0 THEN NULL ELSE NULL END)`
    auto neg_null = std::make_unique<PhysicalUnaryExpr>(
        UnaryOp::MINUS, LogicalType{TypeId::SQL_NULL},
        MakeFlatSqlNullCaseExpr());

    ExpressionExecutor exec;
    exec.AddExpression(*neg_null);
    Vector out(LogicalType{TypeId::SQL_NULL}, 4);
    ASSERT_TRUE(exec.EvaluateExpression(0, chunk, &out).ok());
    EXPECT_EQ(out.type().id, TypeId::SQL_NULL);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_TRUE(out.IsNull(i));
    }
    EXPECT_FALSE(chunk.data(0).HasSharedBuffer());

    // `c0 + (FLAT SQL_NULL)`
    auto add_null = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, LogicalType{TypeId::INT4},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                             "c0"),
        MakeFlatSqlNullCaseExpr());

    ExpressionExecutor exec_add;
    exec_add.AddExpression(*add_null);
    Vector out_i4(LogicalType{TypeId::INT4}, 4);
    ASSERT_TRUE(exec_add.EvaluateExpression(0, chunk, &out_i4).ok());
    EXPECT_EQ(out_i4.type().id, TypeId::INT4);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_TRUE(out_i4.IsNull(i));
    }
    EXPECT_FALSE(chunk.data(0).HasSharedBuffer());

    // `(FLAT SQL_NULL) IS DISTINCT FROM c0`
    auto dist_null = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::IS_DISTINCT_FROM, LogicalType{TypeId::BOOLEAN},
        MakeFlatSqlNullCaseExpr(),
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                             "c0"));

    ExpressionExecutor exec_dist;
    exec_dist.AddExpression(*dist_null);
    Vector out_b(LogicalType{TypeId::BOOLEAN}, 4);
    ASSERT_TRUE(exec_dist.EvaluateExpression(0, chunk, &out_b).ok());
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(2), Value::MakeBool(false));
    EXPECT_EQ(out_b.GetValue(3), Value::MakeBool(true));
    EXPECT_FALSE(chunk.data(0).HasSharedBuffer());

    // `(FLAT SQL_NULL)::INT4`
    auto cast_null = std::make_unique<PhysicalCastExpr>(
        MakeFlatSqlNullCaseExpr(), LogicalType{TypeId::INT4});

    ExpressionExecutor exec_cast;
    exec_cast.AddExpression(*cast_null);
    ASSERT_TRUE(exec_cast.EvaluateExpression(0, chunk, &out_i4).ok());
    EXPECT_EQ(out_i4.type().id, TypeId::INT4);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_TRUE(out_i4.IsNull(i));
    }
    EXPECT_FALSE(chunk.data(0).HasSharedBuffer());
  }

  // ---------------------------------------------------------------------------
  // 2. UnaryOp::PLUS zero-copy non-pinning & invalid TEXT error
  // ---------------------------------------------------------------------------
  {
    // `(+c0) + 1`: intermediate `+c0` uses zero-copy `Reference` into parent's
    // `child_vecs[0]`, which MUST be released before returning!
    auto plus_c0 = std::make_unique<PhysicalUnaryExpr>(
        UnaryOp::PLUS, LogicalType{TypeId::INT4},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                             "c0"));

    auto plus_and_one = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, LogicalType{TypeId::INT4}, std::move(plus_c0),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));

    ExpressionExecutor exec;
    exec.AddExpression(*plus_and_one);
    Vector out(LogicalType{TypeId::INT4}, 4);
    ASSERT_TRUE(exec.EvaluateExpression(0, chunk, &out).ok());
    EXPECT_EQ(out.GetValue(0), Value::MakeInt4(11));
    EXPECT_EQ(out.GetValue(1), Value::MakeInt4(-4));
    EXPECT_TRUE(out.GetValue(2).IsNull());
    EXPECT_EQ(out.GetValue(3), Value::MakeInt4(21));
    EXPECT_FALSE(chunk.data(0).HasSharedBuffer());

    // Invalid unary `+TEXT` must still return `UNDEFINED_FUNCTION`.
    auto plus_text = std::make_unique<PhysicalUnaryExpr>(
        UnaryOp::PLUS, LogicalType{TypeId::TEXT},
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT},
                                             "c1"));

    ExpressionExecutor exec_bad;
    exec_bad.AddExpression(*plus_text);
    Vector out_t(LogicalType{TypeId::TEXT}, 4);
    Status st_bad = exec_bad.EvaluateExpression(0, chunk, &out_t);
    EXPECT_EQ(st_bad.sql_state(), SqlState::UNDEFINED_FUNCTION);
    EXPECT_FALSE(chunk.data(1).HasSharedBuffer());
  }

  // ---------------------------------------------------------------------------
  // 3. Multi-chunk reuse across CAST + BINARY + cold JSONB fallback with zero
  //    upstream buffer pinning (`HasSharedBuffer() == false`)
  // ---------------------------------------------------------------------------
  {
    // `(c1::INT4) + c0`
    auto cast_c1 = std::make_unique<PhysicalCastExpr>(
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT},
                                             "c1"),
        LogicalType{TypeId::INT4});

    auto sum_expr = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ADD, LogicalType{TypeId::INT4}, std::move(cast_c1),
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                             "c0"));

    // Cold JSONB fallback: `c2 -> 'a'`
    auto json_expr = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::JSON_GET, LogicalType{TypeId::JSONB},
        std::make_unique<PhysicalColumnRefExpr>(2, LogicalType{TypeId::JSONB},
                                             "c2"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("a")));

    ExpressionExecutor exec;
    exec.AddExpression(*sum_expr);
    exec.AddExpression(*json_expr);

    Vector out_sum(LogicalType{TypeId::INT4}, 4);
    Vector out_json(LogicalType{TypeId::JSONB}, 4);

    for (int iter = 0; iter < 3; ++iter) {
      ASSERT_TRUE(exec.EvaluateExpression(0, chunk, &out_sum).ok());
      ASSERT_TRUE(exec.EvaluateExpression(1, chunk, &out_json).ok());

      EXPECT_EQ(out_sum.GetValue(0), Value::MakeInt4(110));
      EXPECT_EQ(out_sum.GetValue(1), Value::MakeInt4(-55));
      EXPECT_TRUE(out_sum.GetValue(2).IsNull());
      EXPECT_EQ(out_sum.GetValue(3), Value::MakeInt4(45));

      EXPECT_EQ(out_json.GetValue(0),
                Value::ParseFromText(TypeId::JSONB, "1").value());
      EXPECT_EQ(out_json.GetValue(1),
                Value::ParseFromText(TypeId::JSONB, "2").value());
      EXPECT_TRUE(out_json.GetValue(2).IsNull());
      EXPECT_EQ(out_json.GetValue(3),
                Value::ParseFromText(TypeId::JSONB, "3").value());

      EXPECT_FALSE(chunk.data(0).HasSharedBuffer());
      EXPECT_FALSE(chunk.data(1).HasSharedBuffer());
      EXPECT_FALSE(chunk.data(2).HasSharedBuffer());
    }
  }
}

// =============================================================================
// Task 4: Fused Predicate-to-`SelectionVector` & Conjunctive `AND` Short-Circuit
// =============================================================================

namespace {

// Asserts that stateful `ExpressionExecutor::Select()` produces identical row
// indices to materializing `ExpressionExecutor::Evaluate()` AND leaves zero
// upstream `VectorBuffer` references pinned (`HasSharedBuffer() == false`).
void ExpectSelectParityAndNoPinning(const PhysicalExpr& pred,
                                    const DataChunk& chunk,
                                    const ExecContext* ctx = nullptr) {
  ExpressionExecutor sel_exec(pred, ctx);
  SelectionVector sel;
  auto sel_res = sel_exec.Select(chunk, &sel);
  ASSERT_TRUE(sel_res.ok()) << sel_res.status().message();
  ASSERT_EQ(sel_res.value(), sel.size());

  // Critical Invariant C1: zero upstream buffer pinning after fused Select!
  for (size_t c = 0; c < chunk.column_count(); ++c) {
    EXPECT_FALSE(chunk.data(c).HasSharedBuffer())
        << "Upstream column " << c << " pinned after Select()";
  }

  // Reference: materialize BOOLEAN via Evaluate() and collect non-NULL TRUEs.
  ExpressionExecutor eval_exec(pred, ctx);
  Vector bool_out(LogicalType{TypeId::BOOLEAN}, chunk.size());
  ASSERT_TRUE(eval_exec.EvaluateExpression(0, chunk, &bool_out).ok());

  std::vector<uint32_t> expected;
  for (size_t i = 0; i < chunk.size(); ++i) {
    if (!bool_out.IsNull(i) && bool_out.GetBool(i)) {
      expected.push_back(static_cast<uint32_t>(i));
    }
  }
  EXPECT_EQ(sel.indices, expected);
}

}  // namespace

TEST(VectorKernelsTest,
     FusedSelectComparisonsNullTestLikeRe2AndShortCircuitNoPinning) {
  // ---------------------------------------------------------------------------
  // 1. Direct `TrySelectBinaryVectorized` & `TrySelectDistinctVectorized` smoke
  // ---------------------------------------------------------------------------
  {
    UnifiedVectorFormat l_fmt;
    UnifiedVectorFormat r_fmt;
    SelectionVector sel;
    bool handled = false;

    Vector vl = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(1), Value::MakeInt4(5), Value::Null(TypeId::INT4),
         Value::MakeInt4(10)});
    Vector vr(LogicalType{TypeId::INT4}, 4);
    vr.SetConstant(Value::MakeInt4(5));

    ASSERT_TRUE(expr_detail::TrySelectBinaryVectorized(
                    BinaryOp::GTE, vl, vr, 4, &l_fmt, &r_fmt, &sel, &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{1, 3}));

    ASSERT_TRUE(expr_detail::TrySelectDistinctVectorized(
                    /*want_distinct=*/true, vl, vr, 4, &l_fmt, &r_fmt, &sel,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{0, 2, 3}));
  }

  // ---------------------------------------------------------------------------
  // 2. Full parity across all fused scalar comparisons, FLOAT8 NaN/±Inf/-0.0,
  //    IS [NOT] DISTINCT FROM (with FLAT SQL_NULL), IS [NOT] NULL, LIKE/ILIKE,
  //    RE2 regex (with NULL ~ '[' safety & dynamic $1 rebinding), and cold
  //    JSONB @> / OR fallback
  // ---------------------------------------------------------------------------
  const double kNan = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  const LogicalType kNumType = LogicalType::Numeric(10, 2);

  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::INT4},      // 0: a
      LogicalType{TypeId::INT4},      // 1: b
      LogicalType{TypeId::INT4},      // 2: c (has 0 and NULL for div guard)
      LogicalType{TypeId::FLOAT8},    // 3: f (NaN, -0.0, +Inf, -Inf, NULL)
      LogicalType{TypeId::TEXT},      // 4: s
      kNumType,                       // 5: num
      LogicalType{TypeId::JSONB},     // 6: jb (cold binary predicate fallback)
      LogicalType{TypeId::DATE},      // 7: d
      LogicalType{TypeId::TIMESTAMP}, // 8: ts
      LogicalType{TypeId::UUID},      // 9: u
      LogicalType{TypeId::INTERVAL},  // 10: iv
      LogicalType{TypeId::BOOLEAN}    // 11: flag
  };

  DataChunk chunk;
  chunk.Initialize(schema, 6);
  chunk.SetCardinality(6);

  // Row 0: a=10, b=20, c=5,    f=1.0,  s="Alpha_1", num=10.50
  // Row 1: a=-1, b=20, c=0,    f=-0.0, s="beta_2",  num=20.00
  // Row 2: a=10, b=50, c=0,    f=kInf, s="ALPHA_3", num=NULL
  // Row 3: a=10, b=5,  c=NULL, f=kNan, s=NULL,      num=10.50
  // Row 4: a=5,  b=15, c=25,   f=-kInf,s="gamma",   num=-5.00
  // Row 5: a=NULL,b=5, c=0,    f=NULL, s="alpha",   num=10.50
  chunk.data(0).SetInt4(0, 10);
  chunk.data(0).SetInt4(1, -1);
  chunk.data(0).SetInt4(2, 10);
  chunk.data(0).SetInt4(3, 10);
  chunk.data(0).SetInt4(4, 5);
  chunk.data(0).SetNull(5);

  chunk.data(1).SetInt4(0, 20);
  chunk.data(1).SetInt4(1, 20);
  chunk.data(1).SetInt4(2, 50);
  chunk.data(1).SetInt4(3, 5);
  chunk.data(1).SetInt4(4, 15);
  chunk.data(1).SetInt4(5, 5);

  chunk.data(2).SetInt4(0, 5);
  chunk.data(2).SetInt4(1, 0);
  chunk.data(2).SetInt4(2, 0);
  chunk.data(2).SetNull(3);
  chunk.data(2).SetInt4(4, 25);
  chunk.data(2).SetInt4(5, 0);

  chunk.data(3).SetFloat8(0, 1.0);
  chunk.data(3).SetFloat8(1, -0.0);
  chunk.data(3).SetFloat8(2, kInf);
  chunk.data(3).SetFloat8(3, kNan);
  chunk.data(3).SetFloat8(4, -kInf);
  chunk.data(3).SetNull(5);

  chunk.data(4).SetText(0, "Alpha_1");
  chunk.data(4).SetText(1, "beta_2");
  chunk.data(4).SetText(2, "ALPHA_3");
  chunk.data(4).SetNull(3);
  chunk.data(4).SetText(4, "gamma");
  chunk.data(4).SetText(5, "alpha");

  chunk.data(5).SetNumeric(0, 1050);
  chunk.data(5).SetNumeric(1, 2000);
  chunk.data(5).SetNull(2);
  chunk.data(5).SetNumeric(3, 1050);
  chunk.data(5).SetNumeric(4, -500);
  chunk.data(5).SetNumeric(5, 1050);

  const std::string jb_k1 =
      Value::ParseFromText(TypeId::JSONB, R"({"k":1})").value().GetJsonb();
  const std::string jb_k2 =
      Value::ParseFromText(TypeId::JSONB, R"({"k":2})").value().GetJsonb();
  for (size_t i = 0; i < 6; ++i) {
    chunk.data(6).SetJsonb(i, (i % 2 == 0) ? jb_k1 : jb_k2);
    chunk.data(7).SetDate(i, static_cast<int32_t>(100 + i));
    chunk.data(8).SetTimestamp(i, static_cast<int64_t>(i) * 1000LL);
    PgUuid u{};
    u.bytes[15] = static_cast<uint8_t>(i);
    chunk.data(9).SetUuid(i, u);
    chunk.data(10).SetInterval(i, PgInterval{0, static_cast<int32_t>(i), 0});
    chunk.data(11).SetBool(i, i % 2 == 0);
  }

  // Comparisons across types & all 6 comparison ops.
  for (BinaryOp op : {BinaryOp::EQ, BinaryOp::NEQ, BinaryOp::LT, BinaryOp::LTE,
                      BinaryOp::GT, BinaryOp::GTE}) {
    auto cmp_i4 = std::make_unique<PhysicalBinaryExpr>(
        op, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}, "a"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(10)));
    ExpectSelectParityAndNoPinning(*cmp_i4, chunk);

    auto cmp_f8_zero = std::make_unique<PhysicalBinaryExpr>(
        op, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(3, LogicalType{TypeId::FLOAT8},
                                             "f"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(0.0)));
    ExpectSelectParityAndNoPinning(*cmp_f8_zero, chunk);

    auto cmp_f8_nan = std::make_unique<PhysicalBinaryExpr>(
        op, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(3, LogicalType{TypeId::FLOAT8},
                                             "f"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(kNan)));
    ExpectSelectParityAndNoPinning(*cmp_f8_nan, chunk);

    auto cmp_num = std::make_unique<PhysicalBinaryExpr>(
        op, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(5, kNumType, "num"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeNumeric(1050, 10, 2)));
    ExpectSelectParityAndNoPinning(*cmp_num, chunk);
  }

  // DATE, TIMESTAMP, UUID, INTERVAL, BOOLEAN, TEXT comparisons.
  {
    auto cmp_date = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(7, LogicalType{TypeId::DATE}, "d"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeDate(103)));
    ExpectSelectParityAndNoPinning(*cmp_date, chunk);

    auto cmp_ts = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(8, LogicalType{TypeId::TIMESTAMP},
                                             "ts"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeTimestamp(3000)));
    ExpectSelectParityAndNoPinning(*cmp_ts, chunk);

    PgUuid u2{};
    u2.bytes[15] = 2;
    auto cmp_uuid = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(9, LogicalType{TypeId::UUID}, "u"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeUuid(u2)));
    ExpectSelectParityAndNoPinning(*cmp_uuid, chunk);

    auto cmp_iv = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::LTE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(10, LogicalType{TypeId::INTERVAL},
                                             "iv"),
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeInterval(PgInterval{0, 2, 0})));
    ExpectSelectParityAndNoPinning(*cmp_iv, chunk);

    auto cmp_bool = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(11, LogicalType{TypeId::BOOLEAN},
                                             "flag"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeBool(true)));
    ExpectSelectParityAndNoPinning(*cmp_bool, chunk);
  }

  // IS [NOT] DISTINCT FROM (including FLAT SQL_NULL) & IS [NOT] NULL.
  {
    auto dist_sql_null = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::IS_DISTINCT_FROM, LogicalType{TypeId::BOOLEAN},
        MakeFlatSqlNullCaseExpr(),
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                             "a"));
    ExpectSelectParityAndNoPinning(*dist_sql_null, chunk);

    auto not_dist_f8 = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::IS_NOT_DISTINCT_FROM, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(3, LogicalType{TypeId::FLOAT8},
                                             "f"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(kNan)));
    ExpectSelectParityAndNoPinning(*not_dist_f8, chunk);

    auto is_null = std::make_unique<PhysicalNullTestExpr>(
        NullTestOp::IS_NULL,
        std::make_unique<PhysicalColumnRefExpr>(2, LogicalType{TypeId::INT4},
                                             "c"));
    ExpectSelectParityAndNoPinning(*is_null, chunk);

    auto is_not_null = std::make_unique<PhysicalNullTestExpr>(
        NullTestOp::IS_NOT_NULL,
        std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::INT4},
                                             "b"));
    ExpectSelectParityAndNoPinning(*is_not_null, chunk);
  }

  // LIKE / ILIKE and RE2 regex + NULL ~ '[' safety + dynamic $1 rebinding.
  {
    auto ilike = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::ILIKE, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(4, LogicalType{TypeId::TEXT}, "s"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("alpha%")));
    ExpectSelectParityAndNoPinning(*ilike, chunk);

    auto regex_p = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_IMATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(4, LogicalType{TypeId::TEXT}, "s"),
        std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::TEXT}));

    ExpressionExecutor re_exec(*regex_p);
    std::vector<Value> params = {Value::MakeText("^alpha_[0-9]+$")};
    ExecContext ctx;
    ctx.config.params = &params;
    re_exec.SetContext(&ctx);
    SelectionVector sel;
    ASSERT_TRUE(re_exec.Select(chunk, &sel).ok());
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{0, 2}));
    EXPECT_FALSE(chunk.data(4).HasSharedBuffer());

    // Rebind $1 to a second pattern on the same stateful executor.
    params[0] = Value::MakeText("^(beta|gamma)");
    ASSERT_TRUE(re_exec.Select(chunk, &sel).ok());
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{1, 4}));
    EXPECT_FALSE(chunk.data(4).HasSharedBuffer());

    // NULL ~ '[' MUST return 0 rows (NOT 2201B invalid regex error!).
    auto null_re_bad = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_MATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalConstantExpr>(Value::Null(TypeId::TEXT)),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("[")));
    ExpectSelectParityAndNoPinning(*null_re_bad, chunk);
  }

  // ---------------------------------------------------------------------------
  // 3. Nested recursive conjunctive AND chains (both pure error-free fused
  //    AND chains over pre-sliced DICTIONARY chunks, and strict 3VL error
  //    short-circuiting where `FALSE` short-circuits `100 / c` while `NULL`
  //    still evaluates `100 / c` and raises `22012` per PostgreSQL!)
  // ---------------------------------------------------------------------------
  {
    // 3a. Pure error-free nested AND: `(a > 0 AND b < 30) AND (c IS NOT NULL AND c > 0)`
    //     Runs 100% fused in `SelectNode` without boolean vector allocation!
    auto make_pure_nested_and = []() {
      auto a_gt_0 = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                               "a"),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)));
      auto b_lt_30 = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::LT, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::INT4},
                                               "b"),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(30)));
      auto left_and = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(a_gt_0), std::move(b_lt_30));

      auto c_not_null = std::make_unique<PhysicalNullTestExpr>(
          NullTestOp::IS_NOT_NULL,
          std::make_unique<PhysicalColumnRefExpr>(2, LogicalType{TypeId::INT4},
                                               "c"));
      auto c_gt_0 = std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(2, LogicalType{TypeId::INT4},
                                               "c"),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)));
      auto right_and = std::make_unique<PhysicalBoolExpr>(
          BoolOp::AND, std::move(c_not_null), std::move(c_gt_0));

      return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(left_and),
                                             std::move(right_and));
    };

    auto pure_and = make_pure_nested_and();
    ExpectSelectParityAndNoPinning(*pure_and, chunk);

    // Re-run on a pre-sliced DICTIONARY chunk `{5, 4, 3, 2, 1, 0}` to verify
    // chained dictionary slicing & recursive selection composition!
    ExpressionExecutor exec(*pure_and);
    SelectionVector sel;
    DataChunk sliced;
    sliced.Reference(chunk);
    SelectionVector pre_sel;
    pre_sel.indices = {5, 4, 3, 2, 1, 0};
    sliced.Slice(pre_sel, pre_sel.size());

    auto res_sliced = exec.Select(sliced, &sel);
    ASSERT_TRUE(res_sliced.ok()) << res_sliced.status().message();
    // Row 1 in sliced -> original 4; Row 5 in sliced -> original 0.
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{1, 5}));
    sliced.Clear();
    for (size_t c = 0; c < chunk.column_count(); ++c) {
      EXPECT_FALSE(chunk.data(c).HasSharedBuffer());
    }

    // 3b. Guarded division `((a IS NOT NULL AND a > 0) AND b < 30) AND
    //     ((c IS NOT NULL AND c <> 0) AND 100 / c > 1)`: every `c = 0` row has
    //     a `FALSE` guard before `100 / c`, so zero `22012` errors!
    auto guarded_div = std::make_unique<PhysicalBoolExpr>(
        BoolOp::AND,
        std::make_unique<PhysicalBoolExpr>(
            BoolOp::AND,
            std::make_unique<PhysicalNullTestExpr>(
                NullTestOp::IS_NOT_NULL,
                std::make_unique<PhysicalColumnRefExpr>(
                    0, LogicalType{TypeId::INT4}, "a")),
            std::make_unique<PhysicalBinaryExpr>(
                BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
                std::make_unique<PhysicalColumnRefExpr>(
                    0, LogicalType{TypeId::INT4}, "a"),
                std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)))),
        std::make_unique<PhysicalBoolExpr>(
            BoolOp::AND,
            std::make_unique<PhysicalBinaryExpr>(
                BinaryOp::NEQ, LogicalType{TypeId::BOOLEAN},
                std::make_unique<PhysicalColumnRefExpr>(
                    2, LogicalType{TypeId::INT4}, "c"),
                std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))),
            std::make_unique<PhysicalBinaryExpr>(
                BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
                std::make_unique<PhysicalBinaryExpr>(
                    BinaryOp::DIV, LogicalType{TypeId::INT4},
                    std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100)),
                    std::make_unique<PhysicalColumnRefExpr>(
                        2, LogicalType{TypeId::INT4}, "c")),
                std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)))));
    ExpectSelectParityAndNoPinning(*guarded_div, chunk);

    // 3c. Strict 3VL parity: `(a > 0) AND (100 / c > 1)` on Row 5 (`a = NULL,
    //     c = 0`) MUST NOT swallow `22012` because `NULL` does not short-circuit
    //     `AND` in PostgreSQL!
    auto null_does_not_swallow = std::make_unique<PhysicalBoolExpr>(
        BoolOp::AND,
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                                 "a"),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))),
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalBinaryExpr>(
                BinaryOp::DIV, LogicalType{TypeId::INT4},
                std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100)),
                std::make_unique<PhysicalColumnRefExpr>(
                    2, LogicalType{TypeId::INT4}, "c")),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1))));
    ExpressionExecutor err_exec(*null_does_not_swallow);
    auto err_res = err_exec.Select(chunk, &sel);
    ASSERT_FALSE(err_res.ok());
    EXPECT_EQ(err_res.status().sql_state(), SqlState::DIVISION_BY_ZERO);
    for (size_t c = 0; c < chunk.column_count(); ++c) {
      EXPECT_FALSE(chunk.data(c).HasSharedBuffer());
    }

    // Cold binary fallback (`JSONB @>`) + `OR` fallback.
    auto jb_contains = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::JSON_CONTAINS, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(6, LogicalType{TypeId::JSONB},
                                             "jb"),
        std::make_unique<PhysicalConstantExpr>(
            Value::ParseFromText(TypeId::JSONB, R"({"k":1})").value()));
    ExpectSelectParityAndNoPinning(*jb_contains, chunk);

    auto or_pred = std::make_unique<PhysicalBoolExpr>(
        BoolOp::OR,
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                                 "a"),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(5))),
        std::make_unique<PhysicalNullTestExpr>(
            NullTestOp::IS_NULL,
            std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                                 "a")));
    ExpectSelectParityAndNoPinning(*or_pred, chunk);
  }
}

// =============================================================================
// Hardening Pass Tests (Review Findings: Overflow, NULL-Before-Compile,
// Hoisted NUMERIC Scale-Up, Multi-Chunk `NUMERIC(0, 0)` & `AND` Edge Cases)
// =============================================================================

TEST(VectorKernelsTest,
     HardeningEdgeCasesOverflowNullBeforeCompileAndNumericSpecs) {
  UnifiedVectorFormat l_fmt;
  UnifiedVectorFormat r_fmt;
  bool handled = false;

  // ---------------------------------------------------------------------------
  // 1. Checked INT4/INT8 `ADD`/`SUB`/`MUL` overflow across `FLAT+FLAT`,
  //    `FLAT+CONST`, `CONST+FLAT`, `DIV` by `CONSTANT 0` on valid & mixed NULL,
  //    `FLOAT8` finite-to-Inf `DIV`, and `INT4 + DATE` / `DATE +/- INT4` bounds
  // ---------------------------------------------------------------------------
  {
    const int32_t kMax4 = std::numeric_limits<int32_t>::max();
    const int32_t kMin4 = std::numeric_limits<int32_t>::min();
    Vector out4(LogicalType{TypeId::INT4}, 3);

    // FLAT+FLAT ADD overflow (tail row triggers uint8_t bit accumulation).
    Vector l_add = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(1), Value::MakeInt4(2), Value::MakeInt4(kMax4)});
    Vector r_add = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(1), Value::MakeInt4(2), Value::MakeInt4(1)});
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::ADD, l_add, r_add, 3, &l_fmt, &r_fmt, &out4,
                  &handled)
                  .sql_state(),
              SqlState::NUMERIC_OUT_OF_RANGE);
    EXPECT_TRUE(handled);

    // FLAT+CONST SUB overflow & CONST+FLAT MUL overflow.
    Vector c_one(LogicalType{TypeId::INT4}, 3);
    c_one.SetConstant(Value::MakeInt4(1));
    Vector l_sub = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::MakeInt4(0), Value::MakeInt4(kMin4), Value::MakeInt4(5)});
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::SUB, l_sub, c_one, 3, &l_fmt, &r_fmt, &out4,
                  &handled)
                  .sql_state(),
              SqlState::NUMERIC_OUT_OF_RANGE);

    Vector c_two(LogicalType{TypeId::INT4}, 3);
    c_two.SetConstant(Value::MakeInt4(2));
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::MUL, c_two, l_add, 3, &l_fmt, &r_fmt, &out4,
                  &handled)
                  .sql_state(),
              SqlState::NUMERIC_OUT_OF_RANGE);

    // CONSTANT 0 RHS DIV on all-valid FLAT -> 22012; on [NULL, 10] -> 22012.
    Vector c_zero(LogicalType{TypeId::INT4}, 2);
    c_zero.SetConstant(Value::MakeInt4(0));
    Vector out2(LogicalType{TypeId::INT4}, 2);

    Vector valid_i4 = MakeFlatVector(
        LogicalType{TypeId::INT4}, {Value::MakeInt4(10), Value::MakeInt4(20)});
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::DIV, valid_i4, c_zero, 2, &l_fmt, &r_fmt, &out2,
                  &handled)
                  .sql_state(),
              SqlState::DIVISION_BY_ZERO);

    Vector mixed_i4 = MakeFlatVector(
        LogicalType{TypeId::INT4},
        {Value::Null(TypeId::INT4), Value::MakeInt4(10)});
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::DIV, mixed_i4, c_zero, 2, &l_fmt, &r_fmt, &out2,
                  &handled)
                  .sql_state(),
              SqlState::DIVISION_BY_ZERO);

    // FLOAT8 finite-to-Inf DIV (`1e308 / 1e-10` -> 22003).
    Vector f_big = MakeFlatVector(LogicalType{TypeId::FLOAT8},
                                  {Value::MakeFloat8(1e308)});
    Vector f_tiny(LogicalType{TypeId::FLOAT8}, 1);
    f_tiny.SetConstant(Value::MakeFloat8(1e-10));
    Vector out_f1(LogicalType{TypeId::FLOAT8}, 1);
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::DIV, f_big, f_tiny, 1, &l_fmt, &r_fmt, &out_f1,
                  &handled)
                  .sql_state(),
              SqlState::NUMERIC_OUT_OF_RANGE);

    // Commutative `INT4 + DATE` & `DATE + INT4` overflow (`22003`).
    Vector d_vec = MakeFlatVector(
        LogicalType{TypeId::DATE},
        {Value::MakeDate(100), Value::MakeDate(kMax4)});
    Vector i_vec = MakeFlatVector(
        LogicalType{TypeId::INT4}, {Value::MakeInt4(5), Value::MakeInt4(0)});
    Vector out_d2(LogicalType{TypeId::DATE}, 2);
    ASSERT_TRUE(expr_detail::TryEvalBinaryVectorized(
                    BinaryOp::ADD, i_vec, d_vec, 2, &l_fmt, &r_fmt, &out_d2,
                    &handled)
                    .ok());
    EXPECT_TRUE(handled);
    EXPECT_EQ(out_d2.GetValue(0), Value::MakeDate(105));
    EXPECT_EQ(out_d2.GetValue(1), Value::MakeDate(kMax4));

    Vector i_ovf = MakeFlatVector(
        LogicalType{TypeId::INT4}, {Value::MakeInt4(1), Value::MakeInt4(1)});
    EXPECT_EQ(expr_detail::TryEvalBinaryVectorized(
                  BinaryOp::ADD, d_vec, i_ovf, 2, &l_fmt, &r_fmt, &out_d2,
                  &handled)
                  .sql_state(),
              SqlState::NUMERIC_OUT_OF_RANGE);
  }

  // ---------------------------------------------------------------------------
  // 2. Per-row NULL-before-compile in `SelectTextRegexBinary`
  //    (`FLAT [NULL, NULL] ~ CONSTANT '['` -> 0 rows, NOT `2201B`!)
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> schema = {LogicalType{TypeId::TEXT},
                                             LogicalType{TypeId::INT4}};
    DataChunk chunk;
    chunk.Initialize(schema, 2);
    chunk.SetCardinality(2);
    chunk.data(0).SetNull(0);
    chunk.data(0).SetNull(1);
    chunk.data(1).SetInt4(0, 10);
    chunk.data(1).SetInt4(1, 20);

    auto flat_null_rx = std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::REGEX_MATCH, LogicalType{TypeId::BOOLEAN},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::TEXT}, "s"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeText("[")));
    ExpectSelectParityAndNoPinning(*flat_null_rx, chunk);

    // `SelectNode` `AND` when conjunct 0 passes ALL rows (`TRUE AND c1 > 15`)
    // and when conjunct 1 drops to 0 rows (`c1 > 0 AND c1 > 100`).
    auto all_true_and = std::make_unique<PhysicalBoolExpr>(
        BoolOp::AND,
        std::make_unique<PhysicalConstantExpr>(Value::MakeBool(true)),
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::INT4},
                                                 "c1"),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(15))));
    ExpectSelectParityAndNoPinning(*all_true_and, chunk);

    auto late_zero_and = std::make_unique<PhysicalBoolExpr>(
        BoolOp::AND,
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::INT4},
                                                 "c1"),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))),
        std::make_unique<PhysicalBinaryExpr>(
            BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
            std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::INT4},
                                                 "c1"),
            std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(100))));
    ExpectSelectParityAndNoPinning(*late_zero_and, chunk);
  }

  // ---------------------------------------------------------------------------
  // 3. Same-scale different-precision `NUMERIC` mismatches (`NUMERIC(10, 2)`
  //    vs `NUMERIC(12, 2)`) across `SelectNumericComparisonBatch`,
  //    `TryEvalDistinctVectorized`, and `TrySelectDistinctVectorized`
  // ---------------------------------------------------------------------------
  {
    const LogicalType n10_2 = LogicalType::Numeric(10, 2);
    const LogicalType n12_2 = LogicalType::Numeric(12, 2);
    SelectionVector sel;
    Vector out_b(LogicalType{TypeId::BOOLEAN}, 2);

    Vector l_null = MakeFlatVector(n10_2, {Value::Null(n10_2), Value::Null(n10_2)});
    Vector r_val = MakeFlatVector(
        n12_2, {Value::MakeNumeric(100, 12, 2), Value::Null(n12_2)});

    // All-NULL left -> 0 selected rows & no INTERNAL_ERROR.
    ASSERT_TRUE(expr_detail::SelectNumericComparisonBatch(
                    BinaryOp::EQ, l_null, r_val, 2, &l_fmt, &r_fmt, &sel)
                    .ok());
    EXPECT_TRUE(sel.empty());

    // Distinct with (NULL, non-NULL) and (NULL, NULL) resolves cleanly.
    ASSERT_TRUE(expr_detail::TryEvalDistinctVectorized(
                    /*want_distinct=*/true, l_null, r_val, 2, &l_fmt, &r_fmt,
                    &out_b, &handled)
                    .ok());
    EXPECT_EQ(out_b.GetValue(0), Value::MakeBool(true));
    EXPECT_EQ(out_b.GetValue(1), Value::MakeBool(false));

    ASSERT_TRUE(expr_detail::TrySelectDistinctVectorized(
                    /*want_distinct=*/true, l_null, r_val, 2, &l_fmt, &r_fmt,
                    &sel, &handled)
                    .ok());
    EXPECT_EQ(sel.indices, (std::vector<uint32_t>{0}));

    // Non-NULL mismatched pair -> INTERNAL_ERROR on all three entry points.
    Vector l_val = MakeFlatVector(
        n10_2, {Value::MakeNumeric(100, 10, 2), Value::Null(n10_2)});
    EXPECT_EQ(expr_detail::SelectNumericComparisonBatch(
                  BinaryOp::EQ, l_val, r_val, 2, &l_fmt, &r_fmt, &sel)
                  .sql_state(),
              SqlState::INTERNAL_ERROR);
    EXPECT_EQ(expr_detail::TryEvalDistinctVectorized(
                  /*want_distinct=*/true, l_val, r_val, 2, &l_fmt, &r_fmt,
                  &out_b, &handled)
                  .sql_state(),
              SqlState::INTERNAL_ERROR);
    EXPECT_EQ(expr_detail::TrySelectDistinctVectorized(
                  /*want_distinct=*/true, l_val, r_val, 2, &l_fmt, &r_fmt, &sel,
                  &handled)
                  .sql_state(),
              SqlState::INTERNAL_ERROR);
  }

  // ---------------------------------------------------------------------------
  // 4. Cast hardening: multi-chunk `PhysicalCastExpr` with `NUMERIC(0, 0)`,
  //    `NUMERIC(0, 0)` FLAT source, `DATE -> TIMESTAMP` overflow,
  //    `NUMERIC -> INT4/INT8` overflow, and `[NULL, "bad"]::INT4`
  // ---------------------------------------------------------------------------
  {
    const std::vector<LogicalType> schema = {LogicalType{TypeId::INT4}};
    DataChunk chunk;
    chunk.Initialize(schema, 2);
    chunk.SetCardinality(2);
    chunk.data(0).SetInt4(0, 12);
    chunk.data(0).SetInt4(1, -34);

    // Synthetic `PhysicalCastExpr` with unparameterized `NUMERIC(0, 0)` reused
    // across multiple chunks MUST NOT fail on chunk 2 after normalizing `out`.
    auto cast_unparam = std::make_unique<PhysicalCastExpr>(
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}, "c"),
        LogicalType{TypeId::NUMERIC});
    ExpressionExecutor exec(*cast_unparam);
    Vector out_n(LogicalType{TypeId::NUMERIC}, 2);
    for (int iter = 0; iter < 3; ++iter) {
      ASSERT_TRUE(exec.EvaluateExpression(0, chunk, &out_n).ok());
      EXPECT_EQ(out_n.type(), LogicalType::Numeric(18, 6));
      EXPECT_EQ(out_n.GetValue(0), Value::MakeNumeric(12'000'000, 18, 6));
      EXPECT_EQ(out_n.GetValue(1), Value::MakeNumeric(-34'000'000, 18, 6));
    }

    // Hoisted `INT4 -> NUMERIC` overflow (`10000` into `NUMERIC(4, 0)`).
    ExpectCastError(
        MakeFlatVector(LogicalType{TypeId::INT4}, {Value::MakeInt4(10000)}), 1,
        LogicalType::Numeric(4, 0), SqlState::NUMERIC_OUT_OF_RANGE);

    // `DATE -> TIMESTAMP` overflow (`INT32_MAX` days * 86.4B usecs).
    ExpectCastError(
        MakeFlatVector(LogicalType{TypeId::DATE},
                       {Value::MakeDate(std::numeric_limits<int32_t>::max())}),
        1, LogicalType{TypeId::TIMESTAMP}, SqlState::NUMERIC_OUT_OF_RANGE);

    // `NUMERIC -> INT4` overflow (`3000000000.00` into `INT4`).
    const LogicalType n12_2 = LogicalType::Numeric(12, 2);
    ExpectCastError(
        MakeFlatVector(n12_2,
                       {Value::MakeNumeric(Int128{300'000'000'000LL}, 12, 2)}),
        1, LogicalType{TypeId::INT4}, SqlState::NUMERIC_OUT_OF_RANGE);

    // `[NULL, "bad"]::INT4` skips row 0 NULL and fails row 1 with `22P02`.
    ExpectCastError(
        MakeFlatVector(LogicalType{TypeId::TEXT},
                       {Value::Null(TypeId::TEXT), Value::MakeText("bad")}),
        2, LogicalType{TypeId::INT4}, SqlState::INVALID_TEXT_REPRESENTATION);
  }
}

}  // namespace
}  // namespace rocksql
