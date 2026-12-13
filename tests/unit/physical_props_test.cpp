// =============================================================================
// tests/unit/physical_props_test.cpp — PhysicalProperties & OrderSatisfies
// =============================================================================
//
// Unit tests verifying (`PhysicalProperties`, `OrderSpec`,
// `OrderSatisfies`, and bottom-up/top-down propagation across `SeqScan`,
// `IndexScan`, `Filter`, `Projection`, `Subquery`, and `INLJ`).
// =============================================================================

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "optimizer/analysis/physical_properties.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql {
namespace {

std::shared_ptr<TableCatalogEntry> MakeTestTable() {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 100;
  tbl->table_name = "items";
  tbl->has_hidden_rowid = false;
  tbl->pk_col_indices = {0};

  ColumnDef id_col;
  id_col.name = "id";
  id_col.type = LogicalType{TypeId::INT4};
  id_col.nullable = false;

  ColumnDef a_col;
  a_col.name = "a";
  a_col.type = LogicalType{TypeId::INT4};
  a_col.nullable = true;

  ColumnDef b_col;
  b_col.name = "b";
  b_col.type = LogicalType{TypeId::INT4};
  b_col.nullable = true;

  ColumnDef nn_col;
  nn_col.name = "nn";
  nn_col.type = LogicalType{TypeId::INT4};
  nn_col.nullable = false;

  tbl->columns = {id_col, a_col, b_col, nn_col};
  return tbl;
}

TEST(PhysicalPropsUnitTest, OrderSatisfiesTruthTable) {
  const ColumnBinding b_a{1, 0};
  const ColumnBinding b_b{1, 1};
  const ColumnBinding b_c{1, 2};
  const ColumnBinding b_d{1, 3};

  PhysicalProperties provided;
  provided.order.keys = {
      OrderKey{b_a, /*is_desc=*/false, /*nulls_first=*/false},
      OrderKey{b_b, /*is_desc=*/true, /*nulls_first=*/true},
  };
  provided.constant_bindings.insert(b_c);
  provided.non_null_bindings.insert(b_a);
  provided.eq_classes.AddColumnEquality(b_a, LogicalType{TypeId::INT4}, "a",
                                        b_d, LogicalType{TypeId::INT4}, "d");

  // 1. Empty required order is always satisfied.
  EXPECT_TRUE(OrderSatisfies(provided, OrderSpec{}));

  // 2. Exact prefix match & NOT NULL ignores NULLS FIRST vs NULLS LAST.
  EXPECT_TRUE(
      OrderSatisfies(provided, OrderSpec{{OrderKey{b_a, false, false}}}));
  EXPECT_TRUE(
      OrderSatisfies(provided, OrderSpec{{OrderKey{b_a, false, true}}}));

  // 3. Direction mismatch must be rejected.
  EXPECT_FALSE(
      OrderSatisfies(provided, OrderSpec{{OrderKey{b_a, true, true}}}));

  // 4. Nullable column (`b_b`) must strictly match NULLS FIRST vs NULLS LAST.
  EXPECT_TRUE(OrderSatisfies(provided, OrderSpec{{OrderKey{b_a, false, false},
                                                  OrderKey{b_b, true, true}}}));
  EXPECT_FALSE(OrderSatisfies(
      provided,
      OrderSpec{{OrderKey{b_a, false, false}, OrderKey{b_b, true, false}}}));

  // 5. Constant column (`b_c`) skipped anywhere in `required`.
  EXPECT_TRUE(OrderSatisfies(
      provided,
      OrderSpec{{OrderKey{b_c, true, false}, OrderKey{b_a, false, false},
                 OrderKey{b_c, false, true}, OrderKey{b_b, true, true}}}));

  // 6. Equivalence class match (`b_d == b_a`) plus duplicate trailing key.
  EXPECT_TRUE(OrderSatisfies(provided, OrderSpec{{OrderKey{b_d, false, true},
                                                  OrderKey{b_a, true, false},
                                                  OrderKey{b_b, true, true}}}));

  // 7. Constant leading column in `provided` is skipped cleanly.
  PhysicalProperties const_leading;
  const_leading.order.keys = {
      OrderKey{b_c, false, false},
      OrderKey{b_b, false, false},
  };
  const_leading.constant_bindings.insert(b_c);
  EXPECT_TRUE(
      OrderSatisfies(const_leading, OrderSpec{{OrderKey{b_b, false, false}}}));
}

TEST(PhysicalPropsUnitTest,
     DeriveSeqScanAndIndexScanPropertiesIncludingUniquePartitions) {
  auto tbl = MakeTestTable();
  const std::vector<uint32_t> all_cols = {0, 1, 2, 3};
  const std::vector<ColumnBinding> all_bindings = {
      {10, 0}, {10, 1}, {10, 2}, {10, 3}};
  const std::vector<ColumnSchema> schema = {
      {"id", LogicalType{TypeId::INT4}},
      {"a", LogicalType{TypeId::INT4}},
      {"b", LogicalType{TypeId::INT4}},
      {"nn", LogicalType{TypeId::INT4}},
  };

  // 1. SeqScan on explicit-PK table exposes PK ASC NULLS LAST + NOT NULLs.
  LogicalGet get(tbl, all_cols, schema, /*table_index=*/10);
  const PhysicalProperties seq_props = DeriveSeqScanProperties(get);
  ASSERT_EQ(seq_props.order.Size(), 1u);
  EXPECT_EQ(seq_props.order.keys[0].binding, (ColumnBinding{10, 0}));
  EXPECT_FALSE(seq_props.order.keys[0].is_desc);
  EXPECT_TRUE(seq_props.non_null_bindings.contains(ColumnBinding{10, 0}));
  EXPECT_TRUE(seq_props.non_null_bindings.contains(ColumnBinding{10, 3}));
  EXPECT_FALSE(seq_props.non_null_bindings.contains(ColumnBinding{10, 1}));

  // 2. Non-unique composite index `(a ASC, b DESC)` in BACKWARD mode exposes
  //    `(a DESC NULLS FIRST, b ASC NULLS LAST, id DESC NULLS FIRST)`.
  IndexCatalogEntry non_unique;
  non_unique.index_id = 1;
  non_unique.index_name = "idx_ab";
  non_unique.is_unique = false;
  non_unique.key_columns = {IndexColumnDef{1, false}, IndexColumnDef{2, true}};

  IndexScanSpec back_spec;
  back_spec.index = non_unique;
  back_spec.ranges.push_back(IndexScanRange{});
  back_spec.scan_direction = ScanDirection::BACKWARD;

  const PhysicalProperties idx_props =
      DeriveIndexScanProperties(*tbl, back_spec, all_cols, all_bindings);
  ASSERT_EQ(idx_props.order.Size(), 3u);
  EXPECT_EQ(idx_props.order.keys[0].binding, (ColumnBinding{10, 1}));
  EXPECT_TRUE(idx_props.order.keys[0].is_desc);
  EXPECT_TRUE(idx_props.order.keys[0].nulls_first);
  EXPECT_EQ(idx_props.order.keys[1].binding, (ColumnBinding{10, 2}));
  EXPECT_FALSE(idx_props.order.keys[1].is_desc);
  EXPECT_FALSE(idx_props.order.keys[1].nulls_first);
  EXPECT_EQ(idx_props.order.keys[2].binding, (ColumnBinding{10, 0}));
  EXPECT_TRUE(idx_props.order.keys[2].is_desc);

  // 3. Pruned constant leading prefix column (`WHERE a = 5 ORDER BY b`):
  //    even when `a` is pruned from `projected_col_indices`, `b` stays ordered!
  IndexScanSpec pruned_spec;
  pruned_spec.index = non_unique;
  IndexScanRange eq_a_rng;
  eq_a_rng.eq_prefix_exprs.push_back(
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(5)));
  pruned_spec.ranges.push_back(std::move(eq_a_rng));
  pruned_spec.scan_direction = ScanDirection::FORWARD;

  const PhysicalProperties pruned_props = DeriveIndexScanProperties(
      *tbl, pruned_spec, /*projected=*/{2, 0}, {{10, 2}, {10, 0}});
  ASSERT_EQ(pruned_props.order.Size(), 2u);
  EXPECT_EQ(pruned_props.order.keys[0].binding, (ColumnBinding{10, 2}));
  EXPECT_TRUE(pruned_props.order.keys[0].is_desc);

  // 4. Single-column unique index honors explicit `unique_nulls_first`.
  IndexCatalogEntry uniq_a;
  uniq_a.index_id = 2;
  uniq_a.index_name = "uniq_a";
  uniq_a.is_unique = true;
  uniq_a.key_columns = {IndexColumnDef{1, false}};

  IndexScanSpec uniq_spec;
  uniq_spec.index = uniq_a;
  uniq_spec.ranges.push_back(IndexScanRange{});
  uniq_spec.scan_direction = ScanDirection::FORWARD;
  uniq_spec.unique_nulls_first = true;

  const PhysicalProperties uniq_props =
      DeriveIndexScanProperties(*tbl, uniq_spec, all_cols, all_bindings);
  ASSERT_EQ(uniq_props.order.Size(), 1u);
  EXPECT_FALSE(uniq_props.order.keys[0].is_desc);
  EXPECT_TRUE(uniq_props.order.keys[0].nulls_first);

  // 5. Multi-column nullable unique index conservatively reports empty `order`
  //    when `0x00` partition may be scanned, but reports order when all columns
  //    are catalog `NOT NULL`.
  IndexCatalogEntry uniq_ab;
  uniq_ab.index_id = 3;
  uniq_ab.index_name = "uniq_ab";
  uniq_ab.is_unique = true;
  uniq_ab.key_columns = {IndexColumnDef{1, false}, IndexColumnDef{2, false}};

  IndexScanSpec multi_null_spec;
  multi_null_spec.index = uniq_ab;
  multi_null_spec.ranges.push_back(IndexScanRange{});
  const PhysicalProperties multi_null_props =
      DeriveIndexScanProperties(*tbl, multi_null_spec, all_cols, all_bindings);
  EXPECT_TRUE(multi_null_props.order.Empty());

  IndexCatalogEntry uniq_id_nn;
  uniq_id_nn.index_id = 4;
  uniq_id_nn.index_name = "uniq_id_nn";
  uniq_id_nn.is_unique = true;
  uniq_id_nn.key_columns = {IndexColumnDef{0, false}, IndexColumnDef{3, false}};

  IndexScanSpec multi_nn_spec;
  multi_nn_spec.index = uniq_id_nn;
  multi_nn_spec.ranges.push_back(IndexScanRange{});
  const PhysicalProperties multi_nn_props =
      DeriveIndexScanProperties(*tbl, multi_nn_spec, all_cols, all_bindings);
  ASSERT_EQ(multi_nn_props.order.Size(), 2u);
  EXPECT_EQ(multi_nn_props.order.keys[0].binding, (ColumnBinding{10, 0}));
  EXPECT_EQ(multi_nn_props.order.keys[1].binding, (ColumnBinding{10, 3}));
}

TEST(PhysicalPropsUnitTest, PropagatesThroughFilterProjectionSubqueryAndInlj) {
  auto tbl = MakeTestTable();
  const std::vector<ColumnSchema> base_schema = {
      {"id", LogicalType{TypeId::INT4}},
      {"a", LogicalType{TypeId::INT4}},
      {"b", LogicalType{TypeId::INT4}},
  };
  auto get = std::make_unique<LogicalGet>(tbl, std::vector<uint32_t>{0, 1, 2},
                                          base_schema, /*table_index=*/1);

  PhysicalProperties base_props = DeriveSeqScanProperties(*get);

  // Filter: `a = 42 AND b IS NOT NULL` -> `a` constant+non-null, `b` non-null.
  auto eq_const = std::make_unique<BoundBinaryExpr>(
      BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, 1},
                                           LogicalType{TypeId::INT4}, "a"),
      std::make_unique<BoundConstantExpr>(Value::MakeInt4(42)));
  auto nn_b = std::make_unique<BoundNullTestExpr>(
      NullTestOp::IS_NOT_NULL,
      std::make_unique<BoundColumnRefExpr>(ColumnBinding{1, 2},
                                           LogicalType{TypeId::INT4}, "b"));
  std::vector<std::unique_ptr<BoundExpr>> args;
  args.push_back(std::move(eq_const));
  args.push_back(std::move(nn_b));
  auto pred = std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(args));

  const PhysicalProperties filt_props =
      PropagateFilterProperties(base_props, pred.get());
  EXPECT_TRUE(IsBindingConstantInProps(filt_props, ColumnBinding{1, 1}));
  EXPECT_TRUE(IsBindingNonNullInProps(filt_props, ColumnBinding{1, 1}));
  EXPECT_TRUE(IsBindingNonNullInProps(filt_props, ColumnBinding{1, 2}));
  EXPECT_EQ(filt_props.order.Size(), 1u);

  // Projection duplicating `id AS x, id AS y, a AS ca, b AS nb`:
  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{1, 0}, LogicalType{TypeId::INT4}, "id"));
  proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{1, 0}, LogicalType{TypeId::INT4}, "id"));
  proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{1, 1}, LogicalType{TypeId::INT4}, "a"));
  proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      ColumnBinding{1, 2}, LogicalType{TypeId::INT4}, "b"));
  const std::vector<ColumnSchema> proj_schema = {
      {"x", LogicalType{TypeId::INT4}},
      {"y", LogicalType{TypeId::INT4}},
      {"ca", LogicalType{TypeId::INT4}},
      {"nb", LogicalType{TypeId::INT4}},
  };
  auto proj = std::make_unique<LogicalProjection>(
      std::move(proj_exprs), proj_schema, std::move(get), /*table_index=*/2);

  const PhysicalProperties proj_props =
      PropagateProjectionProperties(filt_props, *proj);
  // Ordering on either `x` (2,0) or `y` (2,1) is satisfied via EC equivalence!
  EXPECT_TRUE(
      OrderSatisfies(proj_props, OrderSpec{{OrderKey{{2, 0}, false, true}}}));
  EXPECT_TRUE(
      OrderSatisfies(proj_props, OrderSpec{{OrderKey{{2, 1}, false, true}}}));
  EXPECT_TRUE(IsBindingConstantInProps(proj_props, ColumnBinding{2, 2}));
  EXPECT_TRUE(IsBindingNonNullInProps(proj_props, ColumnBinding{2, 3}));

  // Subquery positional remapping `(2, i) -> (3, i)`:
  LogicalSubquery sub("dt", proj_schema, std::move(proj), /*table_index=*/3);
  const PhysicalProperties sub_props =
      PropagateSubqueryProperties(proj_props, sub);
  EXPECT_TRUE(
      OrderSatisfies(sub_props, OrderSpec{{OrderKey{{3, 1}, false, true}}}));
  EXPECT_TRUE(IsBindingConstantInProps(sub_props, ColumnBinding{3, 2}));
  EXPECT_TRUE(IsBindingNonNullInProps(sub_props, ColumnBinding{3, 3}));

  // Backward mapping through Subquery -> `(2, 1)`:
  const OrderSpec mapped_sub = MapRequiredOrderThroughSubquery(
      sub, OrderSpec{{OrderKey{{3, 1}, true, true}}});
  ASSERT_EQ(mapped_sub.Size(), 1u);
  EXPECT_EQ(mapped_sub.keys[0].binding, (ColumnBinding{2, 1}));
  EXPECT_TRUE(mapped_sub.keys[0].is_desc);

  // LEFT INLJ preserves outer ordering and never leaks inner non-nullness.
  const PhysicalProperties inlj_props =
      PropagateInljProperties(sub_props, JoinType::LEFT);
  EXPECT_TRUE(
      OrderSatisfies(inlj_props, OrderSpec{{OrderKey{{3, 0}, false, false}}}));
  EXPECT_FALSE(IsBindingNonNullInProps(inlj_props, ColumnBinding{99, 0}));
}

}  // namespace
}  // namespace rocksql
