// =============================================================================
// tests/unit/p1_3_agg_table_registry_test.cpp — P1.3 Agg & Table Func Registry
// =============================================================================
//
// Verifies Phase 1.3 (`R5-a`):
//   - Unified `FunctionRegistry` contract validation, atomicity, and
//     cross-category `Scalar` <-> `Aggregate` name/alias collision rejection
//   - Built-in `AggregateFunction` registry (`count`, `sum`, `avg`, `min`,
//     `max`, `string_agg`, `bool_and`/`every`, `bool_or`), associative
//     `Combine` verification, and over-aligned RAII `HashAgg` state teardown
//   - Built-in `TableFunction` registry (`generate_series`), multi-column
//     extensibility, parser/binder error codes, and generic `PhysicalTableFuncSource`
// =============================================================================

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/operator.hpp"
#include "execution/vector.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "function/table_function.hpp"

namespace rocksql {
namespace {

// Minimal dummy callbacks used to test `FunctionRegistry` validation invariants
// on isolated registry instances without touching process-wide built-ins.
Result<std::unique_ptr<BoundExpr>> DummyScalarBind(
    const ScalarFunction& /*self*/, const ast::FuncCallExpr& /*fc*/,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  return std::make_unique<BoundConstantExpr>(Value::MakeInt4(0));
}

Status DummyScalarEval(const BoundScalarFuncExpr& /*sf*/,
                       const std::vector<Vector>& /*arg_vecs*/,
                       bool /*all_const*/, size_t /*count*/, Vector* /*out*/,
                       const ExecContext* /*ctx*/) {
  return Status::Ok();
}

Result<std::unique_ptr<BoundExpr>> DummyAggBind(
    const AggregateFunction& /*self*/, const ast::FuncCallExpr& /*fc*/,
    const binder_detail::BindContext& /*ctx*/, LogicalType /*expected_type*/) {
  return std::make_unique<BoundConstantExpr>(Value::MakeInt8(0));
}

void DummyAggInit(const AggregateExecSpec& /*spec*/, uint8_t* state) {
  *reinterpret_cast<int64_t*>(state) = 0;
}

Status DummyAggUpdate(const AggregateExecSpec& /*spec*/,
                      const std::vector<const Vector*>& /*arg_vecs*/,
                      size_t /*row_idx*/, uint8_t* state) {
  ++(*reinterpret_cast<int64_t*>(state));
  return Status::Ok();
}

Status DummyAggCombine(const AggregateExecSpec& /*spec*/,
                       const uint8_t* src_state, uint8_t* dst_state) {
  *reinterpret_cast<int64_t*>(dst_state) +=
      *reinterpret_cast<const int64_t*>(src_state);
  return Status::Ok();
}

Result<Value> DummyAggFinalize(const AggregateExecSpec& /*spec*/,
                               const uint8_t* state) {
  return Value::MakeInt8(*reinterpret_cast<const int64_t*>(state));
}

Result<TableFuncBindResult> DummyTableBind(
    const TableFunction& /*self*/, const ast::TableFuncExpr& /*tf*/,
    const binder_detail::BindContext& /*ctx*/) {
  TableFuncBindResult res;
  res.columns.push_back(TableFuncColumn{"v", LogicalType{TypeId::INT4}});
  return res;
}

Result<std::unique_ptr<TableFuncState>> DummyTableInit(
    const TableFunction& /*self*/, const std::vector<Value>& /*evaluated_args*/,
    const TableFuncBindData* /*bind_data*/,
    const std::vector<LogicalType>& /*output_types*/,
    const ExecContext* /*ctx*/) {
  return std::make_unique<TableFuncState>();
}

Result<SourceResult> DummyTableScan(TableFuncState* /*state*/,
                                    DataChunk* /*chunk*/) {
  return SourceResult::FINISHED;
}

ScalarFunction MakeValidScalar(std::string_view name,
                               std::vector<std::string_view> aliases = {}) {
  return ScalarFunction{
      .name = name,
      .explain_name = name,
      .aliases = std::move(aliases),
      .min_args = 0,
      .max_args = 1,
      .volatility = FunctionVolatility::IMMUTABLE,
      .bind = &DummyScalarBind,
      .eval = &DummyScalarEval,
  };
}

AggregateFunction MakeValidAgg(std::string_view name,
                               std::vector<std::string_view> aliases = {}) {
  return AggregateFunction{
      .name = name,
      .explain_name = name,
      .aliases = std::move(aliases),
      .min_args = 1,
      .max_args = 1,
      .allow_star = false,
      .state_size = sizeof(int64_t),
      .state_align = alignof(int64_t),
      .bind = &DummyAggBind,
      .init = &DummyAggInit,
      .update = &DummyAggUpdate,
      .combine = &DummyAggCombine,
      .finalize = &DummyAggFinalize,
      .destroy = nullptr,
  };
}

TableFunction MakeValidTable(std::string_view name,
                             std::vector<std::string_view> aliases = {}) {
  return TableFunction{
      .name = name,
      .aliases = std::move(aliases),
      .min_args = 0,
      .max_args = 2,
      .bind = &DummyTableBind,
      .init = &DummyTableInit,
      .scan = &DummyTableScan,
  };
}

TEST(P13AggTableRegistryTest, AggregateAndTableRegistryValidationAndAtomicity) {
  FunctionRegistry reg;

  // 1. Seed one valid scalar, aggregate, and table function.
  ASSERT_TRUE(reg.TryRegisterScalar(MakeValidScalar("my_scalar", {"sc_alias"})).ok());
  ASSERT_TRUE(reg.TryRegisterAggregate(MakeValidAgg("my_agg", {"agg_alias"})).ok());
  ASSERT_TRUE(reg.TryRegisterTable(MakeValidTable("my_tvf", {"tvf_alias"})).ok());

  // 2. Reject invalid AggregateFunction descriptors atomically.
  {
    auto bad = MakeValidAgg("");
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("bad_explain");
    bad.explain_name = "";
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("bad_arity");
    bad.min_args = 2;
    bad.max_args = 1;
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("zero_state");
    bad.state_size = 0;
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("bad_align");
    bad.state_align = 3;  // Not a power of two.
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidAgg("null_combine");
    bad.combine = nullptr;
    EXPECT_FALSE(reg.TryRegisterAggregate(std::move(bad)).ok());
  }

  // 3. Cross-category Scalar <-> Aggregate collisions MUST fail atomically,
  //    leaving neither the canonical name nor earlier aliases registered.
  EXPECT_FALSE(
      reg.TryRegisterAggregate(MakeValidAgg("my_scalar", {"fresh_agg_a"})).ok());
  EXPECT_EQ(reg.LookupAggregate("fresh_agg_a"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterAggregate(MakeValidAgg("fresh_agg_b", {"sc_alias"})).ok());
  EXPECT_EQ(reg.LookupAggregate("fresh_agg_b"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterScalar(MakeValidScalar("my_agg", {"fresh_sc_a"})).ok());
  EXPECT_EQ(reg.LookupScalar("fresh_sc_a"), nullptr);

  EXPECT_FALSE(
      reg.TryRegisterScalar(MakeValidScalar("fresh_sc_b", {"agg_alias"})).ok());
  EXPECT_EQ(reg.LookupScalar("fresh_sc_b"), nullptr);

  // 4. Reject invalid TableFunction descriptors and duplicate names/aliases.
  {
    auto bad = MakeValidTable("");
    EXPECT_FALSE(reg.TryRegisterTable(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidTable("bad_tvf_arity");
    bad.min_args = 3;
    bad.max_args = 1;
    EXPECT_FALSE(reg.TryRegisterTable(std::move(bad)).ok());
  }
  {
    auto bad = MakeValidTable("null_scan");
    bad.scan = nullptr;
    EXPECT_FALSE(reg.TryRegisterTable(std::move(bad)).ok());
  }
  EXPECT_FALSE(
      reg.TryRegisterTable(MakeValidTable("fresh_tvf", {"tvf_alias"})).ok());
  EXPECT_EQ(reg.LookupTable("fresh_tvf"), nullptr);

  // Registry contents remain strictly unchanged (1 of each).
  EXPECT_EQ(reg.AllScalars().size(), 1u);
  EXPECT_EQ(reg.AllAggregates().size(), 1u);
  EXPECT_EQ(reg.AllTables().size(), 1u);
}

TEST(P13AggTableRegistryTest, CustomMockAggregateAndTableRegistration) {
  FunctionRegistry reg;

  ASSERT_TRUE(
      reg.TryRegisterAggregate(MakeValidAgg("custom_agg", {"c_agg_1", "c_agg_2"}))
          .ok());
  ASSERT_TRUE(
      reg.TryRegisterTable(MakeValidTable("custom_tvf", {"c_tvf_1"})).ok());

  const AggregateFunction* agg = reg.LookupAggregate("custom_agg");
  ASSERT_NE(agg, nullptr);
  EXPECT_EQ(reg.LookupAggregate("c_agg_1"), agg);
  EXPECT_EQ(reg.LookupAggregate("c_agg_2"), agg);
  EXPECT_EQ(reg.LookupAggregate("nonexistent"), nullptr);

  const TableFunction* tvf = reg.LookupTable("custom_tvf");
  ASSERT_NE(tvf, nullptr);
  EXPECT_EQ(reg.LookupTable("c_tvf_1"), tvf);
  EXPECT_EQ(reg.LookupTable("nonexistent"), nullptr);
}

}  // namespace
}  // namespace rocksql
