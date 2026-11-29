// =============================================================================
// tests/unit/column_binding_test.cpp — ColumnBinding IR, Binder & Lowering Tests
// =============================================================================
//
// Verifies the P1.1 (R1) stable `ColumnBinding` architecture across:
//   - `ColumnBinding` primitive, `AllocateTableIndex()`, and `std::hash`
//   - Fail-fast `kInvalidSlot` guard when un-lowered logical column refs hit
//     `ExpressionExecutor`
//   - Scoped `TableIndexEnv` alpha-equivalence in `BoundExprEquals` /
//     `BoundSelectEquals`
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <unordered_set>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "execution/data_chunk.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"

namespace rocksql {
namespace {

TEST(ColumnBindingTest, AllocatorAndHash) {
  const uint64_t t1 = AllocateTableIndex();
  const uint64_t t2 = AllocateTableIndex();

  EXPECT_GE(t1, 1u);
  EXPECT_GT(t2, t1);

  const ColumnBinding invalid{};
  EXPECT_FALSE(invalid.IsValid());

  const ColumnBinding b1{t1, 0};
  const ColumnBinding b2{t1, 1};
  const ColumnBinding b3{t2, 0};

  EXPECT_TRUE(b1.IsValid());
  EXPECT_EQ(b1, (ColumnBinding{t1, 0}));
  EXPECT_NE(b1, b2);
  EXPECT_LT(b1, b2);
  EXPECT_LT(b2, b3);

  std::unordered_set<ColumnBinding> seen;
  EXPECT_TRUE(seen.insert(b1).second);
  EXPECT_FALSE(seen.insert(ColumnBinding{t1, 0}).second);
  EXPECT_TRUE(seen.insert(b2).second);
  EXPECT_TRUE(seen.insert(b3).second);
  EXPECT_EQ(seen.size(), 3u);
}

TEST(ColumnBindingTest, LogicalRefFailsFastInExpressionExecutor) {
  // Construct a purely logical column reference with valid `ColumnBinding` and
  // no physical slot resolved yet (`kInvalidSlot`).
  const BoundColumnRefExpr logical_ref(
      ColumnBinding{10, 0}, LogicalType{TypeId::INT4}, "a");

  EXPECT_TRUE(logical_ref.binding.IsValid());
  EXPECT_EQ(logical_ref.col_idx, BoundColumnRefExpr::kInvalidSlot);

  // Build a valid 1-column DataChunk so only the sentinel slot guard can reject
  // evaluation (never silently reading physical slot 0).
  DataChunk chunk;
  const std::vector<LogicalType> types{LogicalType{TypeId::INT4}};
  chunk.Initialize(types, /*capacity=*/1);
  chunk.data(0).SetInt4(0, 42);
  chunk.SetCardinality(1);

  Vector out(LogicalType{TypeId::INT4}, 1);
  const Status st = ExpressionExecutor::Evaluate(logical_ref, chunk, &out);

  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::INTERNAL_ERROR);
}

TEST(ColumnBindingTest, BoundExprEqualsBindingAndAlphaEquivalence) {
  const LogicalType int4{TypeId::INT4};

  const BoundColumnRefExpr ref_a(ColumnBinding{10, 0}, int4, "a");
  const BoundColumnRefExpr ref_a_same(ColumnBinding{10, 0}, int4, "alias_a");
  const BoundColumnRefExpr ref_b(ColumnBinding{11, 0}, int4, "b");
  const BoundColumnRefExpr phys_zero(uint32_t{0}, int4, "a");

  // Free logical bindings must compare strictly by `(table_index, column_index)`.
  EXPECT_TRUE(BoundExprEquals(ref_a, ref_a_same));
  EXPECT_FALSE(BoundExprEquals(ref_a, ref_b));
  EXPECT_FALSE(BoundExprEquals(ref_a, phys_zero));

  // Physical-only refs continue to compare by `col_idx`.
  const BoundColumnRefExpr phys_zero_2(uint32_t{0}, int4, "x");
  const BoundColumnRefExpr phys_one(uint32_t{1}, int4, "y");
  EXPECT_TRUE(BoundExprEquals(phys_zero, phys_zero_2));
  EXPECT_FALSE(BoundExprEquals(phys_zero, phys_one));

  // Outer column refs compare both `outer_depth` and `binding`.
  const BoundOuterColRefExpr outer_1(1, ColumnBinding{10, 2}, int4, "c");
  const BoundOuterColRefExpr outer_1_same(1, ColumnBinding{10, 2}, int4, "c2");
  const BoundOuterColRefExpr outer_2(2, ColumnBinding{10, 2}, int4, "c");
  const BoundOuterColRefExpr outer_diff(1, ColumnBinding{11, 2}, int4, "c");

  EXPECT_TRUE(BoundExprEquals(outer_1, outer_1_same));
  EXPECT_FALSE(BoundExprEquals(outer_1, outer_2));
  EXPECT_FALSE(BoundExprEquals(outer_1, outer_diff));

  // Lowered constructors and `Clone()` preserve both logical binding and
  // resolved physical slot metadata.
  const BoundColumnRefExpr lowered_ref(ColumnBinding{10, 2}, uint32_t{1}, int4,
                                       "c");
  auto cloned_ref_base = lowered_ref.Clone();
  const auto& cloned_ref =
      static_cast<const BoundColumnRefExpr&>(*cloned_ref_base);
  EXPECT_EQ(cloned_ref.binding, (ColumnBinding{10, 2}));
  EXPECT_EQ(cloned_ref.col_idx, 1u);

  const BoundOuterColRefExpr lowered_outer(2, ColumnBinding{10, 3}, uint32_t{0},
                                           int4, "d");
  auto cloned_outer_base = lowered_outer.Clone();
  const auto& cloned_outer =
      static_cast<const BoundOuterColRefExpr&>(*cloned_outer_base);
  EXPECT_EQ(cloned_outer.outer_depth, 2u);
  EXPECT_EQ(cloned_outer.binding, (ColumnBinding{10, 3}));
  EXPECT_EQ(cloned_outer.outer_col_idx, 0u);
}

}  // namespace
}  // namespace rocksql
