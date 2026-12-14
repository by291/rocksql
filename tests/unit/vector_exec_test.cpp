// Unit tests for RockSQL vectorized data model (ValidityMask, Vector,
// DataChunk, SelectionVector) and ExpressionExecutor:
//   - SQL three-valued logic (AND, OR, NOT, n-ary ops, short-circuiting)
//   - Checked integer/float arithmetic overflow (22003) & div-by-zero (22012)
//   - NULL propagation (1 / NULL -> NULL) and IS NULL / IS NOT NULL
//   - FLAT, CONSTANT, and chained DICTIONARY Vector slicing & StringHeap arena
//   - Zero-column DataChunk support and PG float comparison semantics
//   - PhysicalCastExpr delegation to Value::CastTo (22P02 / 22003)

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/vector/chunk_utils.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/type_traits.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/scan_operators.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"

using namespace rocksql;

TEST(VectorExecTest, ThreeValuedLogicAndNullPropagation) {
  DataChunk chunk;
  chunk.Initialize(
      std::vector<LogicalType>{{TypeId::BOOLEAN}, {TypeId::BOOLEAN}}, 4);
  // Rows: (T, NULL), (F, NULL), (NULL, T), (NULL, F)
  chunk.data(0).SetValue(0, Value::MakeBool(true));
  chunk.data(1).SetValue(0, Value::Null(TypeId::BOOLEAN));
  chunk.data(0).SetValue(1, Value::MakeBool(false));
  chunk.data(1).SetValue(1, Value::Null(TypeId::BOOLEAN));
  chunk.data(0).SetValue(2, Value::Null(TypeId::BOOLEAN));
  chunk.data(1).SetValue(2, Value::MakeBool(true));
  chunk.data(0).SetValue(3, Value::Null(TypeId::BOOLEAN));
  chunk.data(1).SetValue(3, Value::MakeBool(false));
  chunk.SetCardinality(4);

  auto c0 =
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::BOOLEAN});
  auto c1 =
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::BOOLEAN});
  PhysicalBoolExpr and_expr(BoolOp::AND, std::move(c0), std::move(c1));

  Vector out({TypeId::BOOLEAN}, 4);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(and_expr, chunk, &out).ok());
  EXPECT_TRUE(out.GetValue(0).IsNull());        // T AND NULL = NULL
  EXPECT_EQ(out.GetValue(1).GetBool(), false);  // F AND NULL = FALSE
  EXPECT_TRUE(out.GetValue(2).IsNull());        // NULL AND T = NULL
  EXPECT_EQ(out.GetValue(3).GetBool(), false);  // NULL AND F = FALSE

  // Select excludes both FALSE and NULL
  PhysicalBoolExpr or_expr(
      BoolOp::OR,
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::BOOLEAN}),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::BOOLEAN}));
  SelectionVector sel;
  auto matched = ExpressionExecutor::Select(or_expr, chunk, &sel);
  ASSERT_TRUE(matched.ok());
  ASSERT_EQ(matched.value(), 2u);  // rows 0 (T OR NULL) and 2 (NULL OR T)
  EXPECT_EQ(sel.get_index(0), 0u);
  EXPECT_EQ(sel.get_index(1), 2u);
}

TEST(VectorExecTest, OverflowAndDivisionByZeroAndDictionarySlice) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{{TypeId::INT4}}, 2);
  chunk.data(0).SetValue(0, Value::MakeInt4(INT32_MAX));
  chunk.data(0).SetValue(1, Value::MakeInt4(10));
  chunk.SetCardinality(2);

  PhysicalBinaryExpr add_overflow(
      BinaryOp::ADD, {TypeId::INT4},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)));
  Vector out({TypeId::INT4}, 2);
  auto st = ExpressionExecutor::Evaluate(add_overflow, chunk, &out);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

  // Slice to row 1 only (10), then divide by 0 -> 22012
  SelectionVector sel{{1}};
  chunk.Slice(sel, 1);
  PhysicalBinaryExpr div_zero(
      BinaryOp::DIV, {TypeId::INT4},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)));
  st = ExpressionExecutor::Evaluate(div_zero, chunk, &out);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::DIVISION_BY_ZERO);
}

TEST(VectorExecTest, ValidityMaskBitsetAndReset) {
  EXPECT_EQ(kStandardVectorSize, 1024u);

  ValidityMask mask(kStandardVectorSize);
  EXPECT_TRUE(mask.AllValid());
  EXPECT_TRUE(mask.RowIsValid(0));
  EXPECT_TRUE(mask.RowIsValid(63));
  EXPECT_TRUE(mask.RowIsValid(64));
  EXPECT_TRUE(mask.RowIsValid(1023));

  mask.SetInvalid(0);
  mask.SetInvalid(63);
  mask.SetInvalid(64);
  mask.SetInvalid(1023);
  EXPECT_FALSE(mask.AllValid());
  EXPECT_FALSE(mask.RowIsValid(0));
  EXPECT_TRUE(mask.RowIsValid(1));
  EXPECT_FALSE(mask.RowIsValid(63));
  EXPECT_FALSE(mask.RowIsValid(64));
  EXPECT_TRUE(mask.RowIsValid(65));
  EXPECT_FALSE(mask.RowIsValid(1023));

  mask.SetValid(64);
  EXPECT_TRUE(mask.RowIsValid(64));
  EXPECT_FALSE(mask.RowIsValid(63));

  // Reset restores AllValid and clears prior stale bits on subsequent SetInvalid.
  mask.Reset();
  EXPECT_TRUE(mask.AllValid());
  EXPECT_TRUE(mask.RowIsValid(0));
  mask.SetInvalid(10);
  EXPECT_FALSE(mask.RowIsValid(10));
  EXPECT_TRUE(mask.RowIsValid(0));
  EXPECT_TRUE(mask.RowIsValid(63));
  EXPECT_TRUE(mask.RowIsValid(1023));
}

TEST(VectorExecTest, VectorTypesStringHeapAndChainedSliceOwnership) {
  using namespace std::string_literals;

  // FLAT vector with StringHeap, embedded NUL bytes, and long strings > 4KB.
  std::string long_str(5000, 'x');
  std::string embedded_nul = "a\0b\0c"s;

  Vector text_vec(LogicalType{TypeId::TEXT}, 4);
  EXPECT_EQ(text_vec.vector_type(), VectorType::FLAT);
  text_vec.SetValue(0, Value::MakeText(embedded_nul));
  text_vec.SetValue(1, Value::Null(TypeId::TEXT));
  text_vec.SetValue(2, Value::MakeText(long_str));
  text_vec.SetValue(3, Value::MakeText("tail"));

  // Copy vector, slice twice in sequence, then reset the original vector.
  // Shared storage ownership ensures the sliced copy never dangles.
  Vector sliced = text_vec;
  SelectionVector sel1{{0, 2, 3}};
  sliced.Slice(sel1, 3);
  EXPECT_EQ(sliced.vector_type(), VectorType::DICTIONARY);

  SelectionVector sel2{{1, 0}};
  sliced.Slice(sel2, 2);
  EXPECT_EQ(sliced.vector_type(), VectorType::DICTIONARY);

  text_vec.Reset();
  text_vec.SetValue(0, Value::MakeText("overwritten"));

  EXPECT_EQ(sliced.GetValue(0).GetText(), long_str);
  EXPECT_EQ(sliced.GetValue(1).GetText(), embedded_nul);

  // Flatten materializes DICTIONARY into a contiguous FLAT vector.
  sliced.Flatten(2);
  EXPECT_EQ(sliced.vector_type(), VectorType::FLAT);
  EXPECT_EQ(sliced.GetValue(0).GetText(), long_str);
  EXPECT_EQ(sliced.GetValue(1).GetText(), embedded_nul);

  // CONSTANT vector remains CONSTANT across Slice and maps all rows to index 0.
  Vector const_vec(Value::MakeInt8(99));
  EXPECT_EQ(const_vec.vector_type(), VectorType::CONSTANT);
  SelectionVector sel_const{{2, 5}};
  const_vec.Slice(sel_const, 2);
  EXPECT_EQ(const_vec.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(const_vec.GetValue(0).GetInt8(), 99);
  EXPECT_EQ(const_vec.GetValue(1).GetInt8(), 99);

  Vector const_null(Value::Null(TypeId::SQL_NULL));
  EXPECT_EQ(const_null.vector_type(), VectorType::CONSTANT);
  EXPECT_TRUE(const_null.GetValue(7).IsNull());
}

TEST(VectorExecTest, ZeroColumnDataChunkAndConstantEvaluation) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{}, kStandardVectorSize);
  EXPECT_EQ(chunk.column_count(), 0u);
  chunk.SetCardinality(5);
  EXPECT_EQ(chunk.size(), 5u);

  SelectionVector sel{{0, 2, 4}};
  chunk.Slice(sel, 3);
  EXPECT_EQ(chunk.size(), 3u);

  PhysicalConstantExpr lit(Value::MakeInt4(42));
  Vector out({TypeId::INT4}, 3);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(lit, chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetInt4(), 42);
  EXPECT_EQ(out.GetValue(2).GetInt4(), 42);

  chunk.Reset();
  EXPECT_EQ(chunk.size(), 0u);

  // Empty chunk evaluation does not trigger division by zero.
  PhysicalBinaryExpr div_zero(
      BinaryOp::DIV, {TypeId::INT4},
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0)));
  EXPECT_TRUE(ExpressionExecutor::Evaluate(div_zero, chunk, &out).ok());

  SelectionVector empty_sel;
  PhysicalConstantExpr true_pred(Value::MakeBool(true));
  auto empty_match = ExpressionExecutor::Select(true_pred, chunk, &empty_sel);
  ASSERT_TRUE(empty_match.ok());
  EXPECT_EQ(empty_match.value(), 0u);
}

TEST(VectorExecTest, CheckedArithmeticEdgeCasesAndFloatRules) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{{TypeId::INT4}}, 1);
  chunk.SetCardinality(1);

  // INT32_MIN negation -> 22003
  {
    chunk.data(0).SetInt4(0, std::numeric_limits<int32_t>::min());
    PhysicalUnaryExpr neg(
        UnaryOp::MINUS, {TypeId::INT4},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}));
    Vector out({TypeId::INT4}, 1);
    Status st = ExpressionExecutor::Evaluate(neg, chunk, &out);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);
  }

  // INT32_MIN / -1 -> 22003, while INT32_MIN % -1 -> 0
  {
    chunk.data(0).SetInt4(0, std::numeric_limits<int32_t>::min());
    PhysicalBinaryExpr div_min(
        BinaryOp::DIV, {TypeId::INT4},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(-1)));
    Vector out({TypeId::INT4}, 1);
    Status st = ExpressionExecutor::Evaluate(div_min, chunk, &out);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    PhysicalBinaryExpr mod_min(
        BinaryOp::MOD, {TypeId::INT4},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(-1)));
    ASSERT_TRUE(ExpressionExecutor::Evaluate(mod_min, chunk, &out).ok());
    EXPECT_EQ(out.GetValue(0).GetInt4(), 0);
  }

  // INT8 overflow (ADD, SUB, MUL) and INT64_MIN / -1 -> 22003; MOD by 0 -> 22012
  {
    DataChunk i8_chunk;
    i8_chunk.Initialize(std::vector<LogicalType>{{TypeId::INT8}}, 1);
    i8_chunk.data(0).SetInt8(0, std::numeric_limits<int64_t>::max());
    i8_chunk.SetCardinality(1);
    Vector out({TypeId::INT8}, 1);

    PhysicalBinaryExpr mul_ov(
        BinaryOp::MUL, {TypeId::INT8},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT8}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(2)));
    Status st = ExpressionExecutor::Evaluate(mul_ov, i8_chunk, &out);
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    i8_chunk.data(0).SetInt8(0, std::numeric_limits<int64_t>::min());
    PhysicalBinaryExpr sub_ov(
        BinaryOp::SUB, {TypeId::INT8},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT8}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(1)));
    st = ExpressionExecutor::Evaluate(sub_ov, i8_chunk, &out);
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    PhysicalBinaryExpr mod_zero(
        BinaryOp::MOD, {TypeId::INT8},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT8}),
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt8(0)));
    st = ExpressionExecutor::Evaluate(mod_zero, i8_chunk, &out);
    EXPECT_EQ(st.sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 1 / NULL -> NULL without division by zero
  {
    DataChunk null_chunk;
    null_chunk.Initialize(std::vector<LogicalType>{{TypeId::INT4}}, 1);
    null_chunk.data(0).SetNull(0);
    null_chunk.SetCardinality(1);

    PhysicalBinaryExpr div_null(
        BinaryOp::DIV, {TypeId::INT4},
        std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1)),
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}));
    Vector out({TypeId::INT4}, 1);
    ASSERT_TRUE(ExpressionExecutor::Evaluate(div_null, null_chunk, &out).ok());
    EXPECT_TRUE(out.GetValue(0).IsNull());
  }

  // FLOAT8 division by 0.0 / -0.0 / 0.0/0.0 -> 22012, finite->Inf -> 22003
  {
    DataChunk f_chunk;
    f_chunk.Initialize(
        std::vector<LogicalType>{{TypeId::FLOAT8}, {TypeId::FLOAT8}}, 1);
    f_chunk.SetCardinality(1);
    Vector out({TypeId::FLOAT8}, 1);

    for (double num : {1.0, 0.0}) {
      for (double den : {0.0, -0.0}) {
        f_chunk.data(0).SetFloat8(0, num);
        f_chunk.data(1).SetFloat8(0, den);
        PhysicalBinaryExpr fdiv(BinaryOp::DIV, {TypeId::FLOAT8},
                                std::make_unique<PhysicalColumnRefExpr>(
                                    0, LogicalType{TypeId::FLOAT8}),
                                std::make_unique<PhysicalColumnRefExpr>(
                                    1, LogicalType{TypeId::FLOAT8}));
        Status st = ExpressionExecutor::Evaluate(fdiv, f_chunk, &out);
        EXPECT_FALSE(st.ok());
        EXPECT_EQ(st.sql_state(), SqlState::DIVISION_BY_ZERO);
      }
    }

    f_chunk.data(0).SetFloat8(0, 1e308);
    f_chunk.data(1).SetFloat8(0, 10.0);
    PhysicalBinaryExpr fmul(
        BinaryOp::MUL, {TypeId::FLOAT8},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::FLOAT8}),
        std::make_unique<PhysicalColumnRefExpr>(1,
                                                LogicalType{TypeId::FLOAT8}));
    Status st = ExpressionExecutor::Evaluate(fmul, f_chunk, &out);
    EXPECT_FALSE(st.ok());
    EXPECT_EQ(st.sql_state(), SqlState::NUMERIC_OUT_OF_RANGE);

    // Non-finite operand (Inf + 1.0) remains Inf without raising 22003.
    f_chunk.data(0).SetFloat8(0, std::numeric_limits<double>::infinity());
    f_chunk.data(1).SetFloat8(0, 1.0);
    PhysicalBinaryExpr fadd(
        BinaryOp::ADD, {TypeId::FLOAT8},
        std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::FLOAT8}),
        std::make_unique<PhysicalColumnRefExpr>(1,
                                                LogicalType{TypeId::FLOAT8}));
    ASSERT_TRUE(ExpressionExecutor::Evaluate(fadd, f_chunk, &out).ok());
    EXPECT_TRUE(std::isinf(out.GetValue(0).GetFloat8()));
  }
}

TEST(VectorExecTest, NaryBoolNotShortCircuitAndNullTest) {
  DataChunk chunk;
  chunk.Initialize(std::vector<LogicalType>{{TypeId::INT4}}, 3);
  chunk.data(0).SetInt4(0, 0);
  chunk.data(0).SetInt4(1, 5);
  chunk.data(0).SetNull(2);
  chunk.SetCardinality(3);

  // (col0 != 0) AND ((10 / col0) > 1): row 0 short-circuits FALSE without div0!
  std::vector<std::unique_ptr<PhysicalExpr>> args;
  args.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::NEQ, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))));
  args.push_back(std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::DIV, LogicalType{TypeId::INT4},
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(10)),
          std::make_unique<PhysicalColumnRefExpr>(0,
                                                  LogicalType{TypeId::INT4})),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(1))));
  args.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeBool(true)));
  PhysicalBoolExpr nary_and(BoolOp::AND, std::move(args));

  Vector out({TypeId::BOOLEAN}, 3);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(nary_and, chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetBool(), false);
  EXPECT_EQ(out.GetValue(1).GetBool(), true);
  EXPECT_TRUE(out.GetValue(2).IsNull());

  // NOT over (F, T, NULL) -> (T, F, NULL)
  PhysicalBoolExpr not_expr(
      BoolOp::NOT,
      std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::NEQ, LogicalType{TypeId::BOOLEAN},
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(0))));
  ASSERT_TRUE(ExpressionExecutor::Evaluate(not_expr, chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetBool(), true);
  EXPECT_EQ(out.GetValue(1).GetBool(), false);
  EXPECT_TRUE(out.GetValue(2).IsNull());

  // IS NULL / IS NOT NULL always produce non-NULL BOOLEAN
  PhysicalNullTestExpr is_null(
      NullTestOp::IS_NULL,
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}));
  ASSERT_TRUE(ExpressionExecutor::Evaluate(is_null, chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetBool(), false);
  EXPECT_EQ(out.GetValue(1).GetBool(), false);
  EXPECT_EQ(out.GetValue(2).GetBool(), true);

  PhysicalNullTestExpr is_not_null(
      NullTestOp::IS_NOT_NULL,
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4}));
  ASSERT_TRUE(ExpressionExecutor::Evaluate(is_not_null, chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetBool(), true);
  EXPECT_EQ(out.GetValue(1).GetBool(), true);
  EXPECT_EQ(out.GetValue(2).GetBool(), false);

  // Select on SQL_NULL predicate excludes all rows cleanly
  PhysicalConstantExpr sql_null_pred(Value::Null(TypeId::SQL_NULL));
  SelectionVector sel;
  auto matched = ExpressionExecutor::Select(sql_null_pred, chunk, &sel);
  ASSERT_TRUE(matched.ok());
  EXPECT_EQ(matched.value(), 0u);
}

TEST(VectorExecTest, PgFloatComparisonsTextComparisonsAndCasts) {
  // PG FLOAT8 total ordering: -Inf < finite < +Inf < NaN, -0.0 == +0.0, NaN == NaN
  DataChunk f_chunk;
  f_chunk.Initialize(
      std::vector<LogicalType>{{TypeId::FLOAT8}, {TypeId::FLOAT8}}, 4);
  f_chunk.data(0).SetFloat8(0, -0.0);
  f_chunk.data(1).SetFloat8(0, 0.0);
  f_chunk.data(0).SetFloat8(1, std::numeric_limits<double>::quiet_NaN());
  f_chunk.data(1).SetFloat8(1, std::numeric_limits<double>::quiet_NaN());
  f_chunk.data(0).SetFloat8(2, std::numeric_limits<double>::quiet_NaN());
  f_chunk.data(1).SetFloat8(2, std::numeric_limits<double>::infinity());
  f_chunk.data(0).SetNull(3);
  f_chunk.data(1).SetNull(3);
  f_chunk.SetCardinality(4);

  PhysicalBinaryExpr eq_expr(
      BinaryOp::EQ, {TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::FLOAT8}),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::FLOAT8}));
  Vector out({TypeId::BOOLEAN}, 4);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(eq_expr, f_chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetBool(), true);   // -0.0 == +0.0
  EXPECT_EQ(out.GetValue(1).GetBool(), true);   // NaN == NaN in PG
  EXPECT_EQ(out.GetValue(2).GetBool(), false);  // NaN != +Inf
  EXPECT_TRUE(out.GetValue(3).IsNull());        // NULL = NULL -> NULL

  PhysicalBinaryExpr gt_expr(
      BinaryOp::GT, {TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::FLOAT8}),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::FLOAT8}));
  ASSERT_TRUE(ExpressionExecutor::Evaluate(gt_expr, f_chunk, &out).ok());
  EXPECT_EQ(out.GetValue(2).GetBool(), true);  // NaN > +Inf in PG

  // TEXT binary UTF-8 comparison with embedded NUL
  using namespace std::string_literals;
  DataChunk t_chunk;
  t_chunk.Initialize(std::vector<LogicalType>{{TypeId::TEXT}, {TypeId::TEXT}},
                     2);
  t_chunk.data(0).SetText(0, "a\0b"s);
  t_chunk.data(1).SetText(0, "a\0c"s);
  t_chunk.data(0).SetText(1, "42");
  t_chunk.data(1).SetText(1, "bad");
  t_chunk.SetCardinality(2);

  PhysicalBinaryExpr text_lt(
      BinaryOp::LT, {TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::TEXT}),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT}));
  ASSERT_TRUE(ExpressionExecutor::Evaluate(text_lt, t_chunk, &out).ok());
  EXPECT_EQ(out.GetValue(0).GetBool(), true);
  EXPECT_EQ(out.GetValue(1).GetBool(), true);  // '4' (0x34) < 'b' (0x62)

  // PhysicalCastExpr delegates to Value::CastTo (22P02 on invalid text)
  PhysicalCastExpr cast_i4(
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::TEXT}),
      LogicalType{TypeId::INT4});
  Vector i4_out({TypeId::INT4}, 2);
  Status st = ExpressionExecutor::Evaluate(cast_i4, t_chunk, &i4_out);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INVALID_TEXT_REPRESENTATION);
}

TEST(VectorExecTest, ValidityCopyOnWriteDetachOnReferencedVector) {
  Vector src(LogicalType{TypeId::INT4}, 3);
  src.SetInt4(0, 10);
  src.SetInt4(1, 20);
  src.SetInt4(2, 30);

  Vector copy(LogicalType{TypeId::INT4}, 3);
  copy.Reference(src);

  // Mutating the referenced vector's validity mask must detach via CoW and
  // leave the source vector's validity mask and values untouched.
  copy.validity().SetInvalid(1);
  EXPECT_TRUE(copy.IsNull(1));
  EXPECT_EQ(copy.GetValue(0).GetInt4(), 10);
  EXPECT_EQ(copy.GetValue(2).GetInt4(), 30);

  const Vector& const_src = src;
  EXPECT_TRUE(const_src.validity().AllValid());
  EXPECT_FALSE(src.IsNull(1));
  EXPECT_EQ(src.GetValue(1).GetInt4(), 20);

  // Subsequent mutation on src stays isolated from copy as well.
  src.validity().SetInvalid(0);
  EXPECT_TRUE(src.IsNull(0));
  EXPECT_FALSE(copy.IsNull(0));
}

TEST(VectorExecTest, TextVectorResetAndSetConstantCoWSafety) {
  const std::string large_0(5000, 'a');
  const std::string large_1(5200, 'b');
  const std::string large_2(5400, 'c');
  const std::string large_3(5600, 'd');

  // 1. Reset() after >4KB StringHeap allocations, partial slot write, Reference,
  //    and DetachForWrite() via SetValue().
  {
    Vector vec(LogicalType{TypeId::TEXT}, 4);
    vec.SetValue(0, Value::MakeText(large_0));
    vec.SetValue(1, Value::MakeText(large_1));
    vec.SetValue(2, Value::MakeText(large_2));
    vec.SetValue(3, Value::MakeText(large_3));

    vec.Reset();
    vec.SetValue(0, Value::MakeText("slot0_after_reset"));

    Vector ref(LogicalType{TypeId::TEXT}, 4);
    ref.Reference(vec);

    // Triggers DetachForWrite() across [0..capacity); cleared slots [1..3]
    // must not dereference freed StringHeap large_blocks_.
    ref.SetValue(0, Value::MakeText("detached_slot0"));

    EXPECT_EQ(vec.GetValue(0).GetText(), "slot0_after_reset");
    EXPECT_EQ(ref.GetValue(0).GetText(), "detached_slot0");
    for (size_t i = 1; i < 4; ++i) {
      EXPECT_FALSE(vec.IsNull(i));
      EXPECT_EQ(vec.GetValue(i).GetText(), "");
      EXPECT_FALSE(ref.IsNull(i));
      EXPECT_EQ(ref.GetValue(i).GetText(), "");
    }
  }

  // 2. Reset() after >4KB allocations, partial slot write, Reference, and
  //    DetachForWrite() via mutable validity().
  {
    Vector vec(LogicalType{TypeId::TEXT}, 4);
    vec.SetText(0, large_0);
    vec.SetText(1, large_1);
    vec.SetText(2, large_2);
    vec.SetText(3, large_3);

    vec.Reset();
    vec.SetText(0, large_0);

    Vector ref(LogicalType{TypeId::TEXT}, 4);
    ref.Reference(vec);

    ref.validity().SetInvalid(1);
    EXPECT_TRUE(ref.IsNull(1));
    EXPECT_FALSE(vec.IsNull(1));
    EXPECT_EQ(ref.GetValue(0).GetText(), large_0);
    EXPECT_EQ(vec.GetValue(0).GetText(), large_0);
  }

  // 3. Reused multi-slot TEXT vector -> SetConstant() -> Reference ->
  //    DetachForWrite() (both multi-slot transition and 1-slot CONSTANT reuse).
  {
    Vector vec(LogicalType{TypeId::TEXT}, 4);
    vec.SetText(0, large_0);
    vec.SetText(1, large_1);
    vec.SetText(2, large_2);
    vec.SetText(3, large_3);

    const std::string large_const(5800, 'k');
    vec.SetConstant(Value::MakeText(large_const));
    EXPECT_EQ(vec.vector_type(), VectorType::CONSTANT);
    EXPECT_EQ(vec.capacity(), 1u);

    Vector ref(LogicalType{TypeId::TEXT}, 1);
    ref.Reference(vec);
    ref.SetValue(0, Value::MakeText("mutated_const"));
    EXPECT_EQ(ref.GetValue(0).GetText(), "mutated_const");
    EXPECT_EQ(vec.GetValue(0).GetText(), large_const);
    EXPECT_EQ(vec.GetValue(3).GetText(), large_const);

    // Reusing the 1-slot CONSTANT TEXT vector must also reset slot 0 cleanly.
    vec.SetConstant(Value::MakeText("reused_const"));
    Vector ref2(LogicalType{TypeId::TEXT}, 1);
    ref2.Reference(vec);
    ref2.validity().SetInvalid(0);
    EXPECT_TRUE(ref2.IsNull(0));
    EXPECT_FALSE(vec.IsNull(0));
    EXPECT_EQ(vec.GetValue(0).GetText(), "reused_const");
  }
}

TEST(VectorExecTest,
     DataChunkDetachSharedBuffersAllLayoutsAndNestedComposites) {
  const LogicalType arr_text = LogicalType::Array(LogicalType{TypeId::TEXT});
  const LogicalType struct_t = LogicalType::Struct(
      {{"k", LogicalType{TypeId::INT4}}, {"v", LogicalType{TypeId::TEXT}}},
      "detach_pair", 20002);

  const std::vector<LogicalType> types = {
      LogicalType{TypeId::INT4},  // FLAT
      LogicalType{TypeId::TEXT},  // CONSTANT non-null
      LogicalType{TypeId::INT4},  // CONSTANT typed NULL
      LogicalType{TypeId::TEXT},  // DICTIONARY
      arr_text,                   // ARRAY<TEXT>
      struct_t,                   // STRUCT
  };

  DataChunk src;
  src.Initialize(types, 4);
  for (size_t r = 0; r < 4; ++r) {
    src.data(0).SetValue(r, Value::MakeInt4(static_cast<int32_t>(r * 10)));
    src.data(3).SetValue(r, Value::MakeText("dict_row_" + std::to_string(r)));
    src.data(4).SetValue(
        r, Value::MakeArray(arr_text,
                            {Value::MakeText("elem_a_" + std::to_string(r)),
                             Value::MakeText("elem_b_" + std::to_string(r))}));
    src.data(5).SetValue(
        r, Value::MakeStruct(struct_t,
                             {Value::MakeInt4(static_cast<int32_t>(r)),
                              Value::MakeText("sv_" + std::to_string(r))}));
  }
  src.data(1).SetConstant(Value::MakeText("const_payload"));
  // Build a typed CONSTANT NULL (`type = INT4`, `IsNull(0) == true`).
  src.data(2).SetConstant(Value::MakeInt4(0));
  src.data(2).SetNull(0);
  src.SetCardinality(4);

  // Build `dst` referencing all columns of `src`, plus slicing col 3 as DICT.
  DataChunk dst;
  dst.Reference(src);
  SelectionVector rev_sel(std::vector<uint32_t>{3, 2, 1, 0});
  dst.data(3).Slice(rev_sel, 4);

  for (size_t c = 0; c < types.size(); ++c) {
    EXPECT_TRUE(dst.data(c).HasSharedBuffer()) << "col=" << c;
  }

  dst.DetachSharedBuffers();

  for (size_t c = 0; c < types.size(); ++c) {
    EXPECT_FALSE(dst.data(c).HasSharedBuffer()) << "col=" << c;
  }
  // CONSTANT columns must stay CONSTANT and preserve exact type (even NULL!).
  EXPECT_EQ(dst.data(1).vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(dst.data(1).GetValue(0).GetText(), "const_payload");
  EXPECT_EQ(dst.data(2).vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(dst.data(2).type().id, TypeId::INT4);
  EXPECT_TRUE(dst.data(2).IsNull(0));

  // Mutating `src` after detach must leave `dst` completely unaffected.
  src.Reset();
  EXPECT_EQ(dst.data(0).GetValue(2).GetInt4(), 20);
  EXPECT_EQ(dst.data(3).GetValue(0).GetText(), "dict_row_3");
  EXPECT_EQ(dst.data(3).GetValue(3).GetText(), "dict_row_0");
  EXPECT_EQ(dst.data(4).GetValue(1).GetArray()[1].GetText(), "elem_b_1");
  EXPECT_EQ(dst.data(5).GetValue(3).GetStruct()[1].GetText(), "sv_3");
}

TEST(VectorExecTest, PhysicalValuesMemoryLimitAndLazyEval) {
  std::vector<LogicalType> types = {LogicalType{TypeId::INT4},
                                    LogicalType{TypeId::TEXT}};

  // Build 400 rows each carrying a 256-byte TEXT constant (~100 KiB payload)
  // plus one non-constant arithmetic expression on row 0.
  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> rows;
  rows.reserve(400);
  const std::string payload(256, 'v');
  for (int32_t i = 0; i < 400; ++i) {
    std::vector<std::unique_ptr<PhysicalExpr>> row;
    if (i == 0) {
      row.push_back(std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::ADD, LogicalType{TypeId::INT4},
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(10)),
          std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(5))));
    } else {
      row.push_back(std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(i)));
    }
    row.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeText(payload)));
    rows.push_back(std::move(row));
  }

  // 1. Tight global memory limit (`32 KiB`) rejects oversized `VALUES` payload
  //    cleanly with `53200 OUT_OF_MEMORY` and leaves `QueryCurrentBytes() == 0`.
  {
    RootMemoryPool tight_mgr(/*max_query_memory_bytes=*/32 * 1024);
    ExecContext ctx;
    ctx.services.memory_pool = &tight_mgr;

    PhysicalValues vals(types, &rows, &ctx);
    DataChunk out;
    out.Initialize(types, kStandardVectorSize);

    auto res = vals.GetData(&out);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(tight_mgr.QueryCurrentBytes(), 0u);
  }

  // 2. Sufficient memory limit evaluates both non-constant and constant cells
  //    and releases all tracked bytes cleanly upon EOF / `Close()`.
  {
    RootMemoryPool ample_mgr(/*max_query_memory_bytes=*/4 * 1024 * 1024);
    ExecContext ctx;
    ctx.services.memory_pool = &ample_mgr;

    PhysicalValues vals(types, &rows, &ctx);
    DataChunk out;
    out.Initialize(types, 128);

    size_t total_rows = 0;
    while (true) {
      auto res = vals.GetData(&out);
      ASSERT_TRUE(res.ok()) << res.status().message();
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      if (total_rows == 0) {
        EXPECT_EQ(out.data(0).GetValue(0).GetInt4(), 15);
      }
      total_rows += out.size();
    }
    EXPECT_EQ(total_rows, 400u);
    EXPECT_EQ(ample_mgr.QueryCurrentBytes(), 0u);
  }
}

TEST(VectorExecTest, TypeTraitsVisitAndCopySlotFrom) {
  // Compile-time verification that `TypeTraits` faithfully distinguishes
  // physical `VectorStorageType` vs boxed `ValueType` across scalar, varlen,
  // composite, and sentinel types.
  static_assert(
      std::is_same_v<TypeTraits<TypeId::BOOLEAN>::VectorStorageType, uint8_t>);
  static_assert(std::is_same_v<TypeTraits<TypeId::BOOLEAN>::ValueType, bool>);
  static_assert(TypeTraits<TypeId::BOOLEAN>::kIsFixedWidth);
  static_assert(TypeTraits<TypeId::BOOLEAN>::kFixedByteSize == 1);

  static_assert(
      std::is_same_v<TypeTraits<TypeId::INT4>::VectorStorageType, int32_t>);
  static_assert(
      std::is_same_v<TypeTraits<TypeId::INT8>::VectorStorageType, int64_t>);
  static_assert(
      std::is_same_v<TypeTraits<TypeId::FLOAT8>::VectorStorageType, double>);
  static_assert(
      std::is_same_v<TypeTraits<TypeId::NUMERIC>::VectorStorageType, Int128>);
  static_assert(std::is_same_v<TypeTraits<TypeId::TEXT>::VectorStorageType,
                               std::string_view>);
  static_assert(
      std::is_same_v<TypeTraits<TypeId::TEXT>::ValueType, std::string>);
  static_assert(TypeTraits<TypeId::TEXT>::kIsVarLenBytes);
  static_assert(!TypeTraits<TypeId::TEXT>::kIsFixedWidth);
  static_assert(TypeTraits<TypeId::ARRAY>::kIsComposite);
  static_assert(TypeTraits<TypeId::STRUCT>::kIsComposite);
  static_assert(TypeTraits<TypeId::SQL_NULL>::kIsNullOrInvalid);
  static_assert(TypeTraits<TypeId::INVALID>::kIsNullOrInvalid);

  // Verify `VisitType` and `VisitFixedType` across all 17 `TypeId`s.
  constexpr TypeId kAllTypes[] = {
      TypeId::BOOLEAN,     TypeId::INT4,     TypeId::INT8,   TypeId::FLOAT8,
      TypeId::TEXT,        TypeId::NUMERIC,  TypeId::DATE,   TypeId::TIMESTAMP,
      TypeId::TIMESTAMPTZ, TypeId::INTERVAL, TypeId::UUID,   TypeId::BYTEA,
      TypeId::JSONB,       TypeId::ARRAY,    TypeId::STRUCT, TypeId::SQL_NULL,
      TypeId::INVALID,
  };
  size_t fixed_count = 0;
  for (TypeId tid : kAllTypes) {
    const TypeId visited =
        VisitType(tid, []<TypeId T>(TypeTag<T>) noexcept { return T; });
    EXPECT_EQ(visited, tid);

    TypeId fixed_visited = TypeId::INVALID;
    const bool is_fixed = VisitFixedType(
        tid,
        [&fixed_visited]<TypeId T>(TypeTag<T>) noexcept { fixed_visited = T; });
    if (is_fixed) {
      EXPECT_EQ(fixed_visited, tid);
      ++fixed_count;
    }
  }
  EXPECT_EQ(fixed_count, 10u);

  // Verify unboxed `CopyChunkRowToChunk` & `Vector::CopySlotFrom` across
  // scalar, varlen, composite, and `SQL_NULL -> typed` slots.
  const LogicalType arr_type = LogicalType::Array(LogicalType{TypeId::INT4});
  const LogicalType struct_type =
      LogicalType::Struct({StructField{"a", LogicalType{TypeId::INT4}},
                           StructField{"b", LogicalType{TypeId::TEXT}}});
  const std::vector<LogicalType> schema = {
      LogicalType{TypeId::BOOLEAN},
      LogicalType{TypeId::INT8},
      LogicalType::Numeric(10, 2),
      LogicalType{TypeId::TEXT},
      arr_type,
      struct_type,
  };

  DataChunk src;
  src.Initialize(schema, 2);
  src.data(0).SetBool(0, true);
  src.data(1).SetInt8(0, -42);
  src.data(2).SetNumeric(0, Int128{12345});
  src.data(3).SetText(0, "hello-runtime");
  src.data(4).SetArray(0, {Value::MakeInt4(7), Value::Null(TypeId::INT4)});
  src.data(5).SetStruct(0, {Value::MakeInt4(99), Value::MakeText("struct-ok")});
  src.SetCardinality(1);

  DataChunk dst;
  dst.Initialize(schema, 2);
  CopyChunkRowToChunk(src, 0, &dst, 1, 0);
  dst.SetCardinality(2);

  EXPECT_TRUE(dst.data(0).GetBool(1));
  EXPECT_EQ(dst.data(1).GetInt8(1), -42);
  EXPECT_EQ(dst.data(2).GetNumeric(1), Int128{12345});
  EXPECT_EQ(dst.data(3).GetText(1), "hello-runtime");
  EXPECT_EQ(dst.data(4).GetValue(1).ToPgText(), "{7,NULL}");
  EXPECT_EQ(dst.data(5).GetValue(1).ToPgText(), "(99,struct-ok)");

  // Copying from an untyped `SQL_NULL` vector into a typed destination sets
  // NULL cleanly without tripping type assertions.
  Vector null_vec(Value::Null(TypeId::SQL_NULL));
  dst.data(1).CopySlotFrom(1, null_vec, 0);
  EXPECT_TRUE(dst.data(1).IsNull(1));
}

TEST(VectorExecTest, StringHeapGeometricGrowthRetentionAndBulkAllocate) {
  static_assert(StringHeap::kMaxBlockSize == 65536u);
  static_assert(StringHeap::kMaxRetainedBlockBytes == 256u * 1024u);
  EXPECT_EQ(StringHeap::kMaxBlockSize, 65536u);
  EXPECT_EQ(StringHeap::kMaxRetainedBlockBytes, 256u * 1024u);

  // 1. Insert 4,096 x 32B strings (128 KiB), verify pointer stability and
  //    geometric block growth (<= 8 blocks, 128 KiB <= bytes <= 256 KiB).
  StringHeap heap;
  std::vector<std::string> expected_first;
  std::vector<std::string_view> views_first;
  expected_first.reserve(4096);
  views_first.reserve(4096);
  for (size_t i = 0; i < 4096; ++i) {
    std::string s(32, static_cast<char>('a' + (i % 26)));
    s[0] = static_cast<char>('0' + (i % 10));
    s[31] = static_cast<char>('A' + ((i / 10) % 26));
    views_first.push_back(heap.AddString(s));
    expected_first.push_back(std::move(s));
  }
  for (size_t i = 0; i < 4096; ++i) {
    EXPECT_EQ(views_first[i], expected_first[i]);
  }
  const size_t steady_bytes = heap.AllocatedBlockBytes();
  EXPECT_GE(steady_bytes, 128u * 1024u);
  EXPECT_LE(steady_bytes, 256u * 1024u);
  EXPECT_LE(heap.BlockCount(), 8u);

  // 2. Reset() retains blocks (not shrunk back to 4 KiB) so steady-state reuse
  //    incurs zero new block allocations.
  heap.Reset();
  EXPECT_EQ(heap.AllocatedBlockBytes(), steady_bytes);
  EXPECT_GT(heap.AllocatedBlockBytes(), StringHeap::kDefaultBlockSize);

  std::vector<std::string> expected_second;
  std::vector<std::string_view> views_second;
  expected_second.reserve(4096);
  views_second.reserve(4096);
  for (size_t i = 0; i < 4096; ++i) {
    std::string s(32, static_cast<char>('z' - (i % 26)));
    s[0] = static_cast<char>('A' + (i % 26));
    s[31] = static_cast<char>('0' + ((i / 26) % 10));
    views_second.push_back(heap.AddString(s));
    expected_second.push_back(std::move(s));
  }
  for (size_t i = 0; i < 4096; ++i) {
    EXPECT_EQ(views_second[i], expected_second[i]);
  }
  EXPECT_EQ(heap.AllocatedBlockBytes(), steady_bytes);

  // 3. Burst > 512 KiB standard strings + 100 KiB large string (> kMaxBlockSize)
  //    then Reset() caps retained bytes at kMaxRetainedBlockBytes and frees
  //    large_blocks_.
  for (size_t i = 0; i < 10; ++i) {
    std::string chunk_60k(60u * 1024u, static_cast<char>('k' + (i % 10)));
    EXPECT_EQ(heap.AddString(chunk_60k).size(), chunk_60k.size());
  }
  const std::string large_100k(100u * 1024u, 'L');
  EXPECT_EQ(heap.AddString(large_100k), large_100k);
  EXPECT_GT(heap.AllocatedBlockBytes(), StringHeap::kMaxRetainedBlockBytes);
  EXPECT_EQ(heap.LargeBlockCount(), 1u);

  heap.Reset();
  EXPECT_LE(heap.AllocatedBlockBytes(), StringHeap::kMaxRetainedBlockBytes);
  EXPECT_EQ(heap.LargeBlockCount(), 0u);

  // Post-burst reuse after cap trim still works cleanly.
  EXPECT_EQ(heap.AddString("post_reset_ok"), "post_reset_ok");

  // 4. AllocateBytes(0) -> nullptr, binary AllocateBytes(len) with embedded
  //    '\0', and Vector::GetStringHeapMutable() after GetData<std::string_view>().
  EXPECT_EQ(heap.AllocateBytes(0), nullptr);

  const char raw_bytes[] = {'x', '\0', 'y', '\0', '\x7F', 'z'};
  char* dst = heap.AllocateBytes(sizeof(raw_bytes));
  ASSERT_NE(dst, nullptr);
  std::memcpy(dst, raw_bytes, sizeof(raw_bytes));
  EXPECT_EQ(std::memcmp(dst, raw_bytes, sizeof(raw_bytes)), 0);

  Vector vec(LogicalType{TypeId::TEXT}, 4);
  vec.SetText(0, "initial");
  Vector shared_ref(LogicalType{TypeId::TEXT}, 4);
  shared_ref.Reference(vec);

  std::string_view* vec_data = vec.GetData<std::string_view>();
  StringHeap& vec_heap = vec.GetStringHeapMutable();
  char* slot0_buf = vec_heap.AllocateBytes(sizeof(raw_bytes));
  ASSERT_NE(slot0_buf, nullptr);
  std::memcpy(slot0_buf, raw_bytes, sizeof(raw_bytes));
  vec_data[0] = std::string_view(slot0_buf, sizeof(raw_bytes));

  const std::string_view slot1_str = "bulk_heap_ok";
  char* slot1_buf = vec_heap.AllocateBytes(slot1_str.size());
  ASSERT_NE(slot1_buf, nullptr);
  std::memcpy(slot1_buf, slot1_str.data(), slot1_str.size());
  vec_data[1] = std::string_view(slot1_buf, slot1_str.size());

  EXPECT_EQ(vec.GetText(0), std::string_view(raw_bytes, sizeof(raw_bytes)));
  EXPECT_EQ(vec.GetText(1), slot1_str);
  EXPECT_EQ(shared_ref.GetText(0), "initial");
}
