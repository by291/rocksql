// =============================================================================
// tests/unit/function_registry_test.cpp — Scalar Function Registry Unit Tests
// =============================================================================
//
// Verifies the self-contained `ScalarFunction` descriptor contract, central
// `FunctionRegistry` singleton invariants, alias pointer identity, volatility
// classification for RBO constant folding, `BoundExprEquals` semantics, and
// defensive null-pointer / empty-chunk guards in `ExpressionExecutor`.
// =============================================================================

#include <gtest/gtest.h>

#include <memory>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "execution/data_chunk.hpp"
#include "execution/expression_executor.hpp"
#include "execution/vector.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"

using namespace rocksql;

namespace {

std::unique_ptr<BoundScalarFuncExpr> MakeCall(
    const ScalarFunction* fn, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args = {}) {
  return std::make_unique<BoundScalarFuncExpr>(fn, ret_type, std::move(args));
}

}  // namespace

TEST(FunctionRegistryTest, AllBuiltinsRegisteredAndValid) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();
  const auto& all = registry.AllScalars();

  // All 21 built-in scalar functions must be registered with valid metadata
  // and non-null bind/eval callbacks.
  EXPECT_EQ(all.size(), 21u);

  std::unordered_set<std::string_view> seen_names;
  for (const auto& fn : all) {
    ASSERT_NE(fn, nullptr);
    EXPECT_FALSE(fn->name.empty());
    EXPECT_FALSE(fn->explain_name.empty());
    EXPECT_LE(fn->min_args, fn->max_args);
    EXPECT_NE(fn->bind, nullptr) << fn->name;
    EXPECT_NE(fn->eval, nullptr) << fn->name;

    // Canonical name and every alias must resolve back to this exact object.
    EXPECT_TRUE(seen_names.insert(fn->name).second) << fn->name;
    EXPECT_EQ(registry.LookupScalar(fn->name), fn.get()) << fn->name;

    for (std::string_view alias : fn->aliases) {
      EXPECT_FALSE(alias.empty()) << fn->name;
      EXPECT_TRUE(seen_names.insert(alias).second) << alias;
      EXPECT_EQ(registry.LookupScalar(alias), fn.get()) << alias;
    }
  }
}

TEST(FunctionRegistryTest, AliasPointerIdentity) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();

  const ScalarFunction* len_fn = registry.LookupScalar("length");
  const ScalarFunction* char_len_fn = registry.LookupScalar("char_length");
  const ScalarFunction* character_len_fn =
      registry.LookupScalar("character_length");

  ASSERT_NE(len_fn, nullptr);
  EXPECT_EQ(char_len_fn, len_fn);
  EXPECT_EQ(character_len_fn, len_fn);
  EXPECT_EQ(len_fn->explain_name, "LENGTH");
}

TEST(FunctionRegistryTest, VolatilityClassification) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();

  // Catalog-dependent pg_catalog helpers must NOT be folded in stateless RBO.
  for (std::string_view name :
       {"pg_get_indexdef", "pg_relation_is_publishable"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::CATALOG_DEPENDENT) << name;
    EXPECT_FALSE(IsConstantFoldable(fn->volatility)) << name;
  }

  // Pure built-ins and constant session metadata functions remain foldable.
  for (std::string_view name :
       {"abs", "lower", "upper", "length", "array_upper", "array_to_string",
        "__array_subscript", "__array_op_any", "__array_op_all",
        "current_schema", "current_database", "version", "pg_get_userbyid",
        "pg_table_is_visible", "format_type", "pg_get_expr",
        "pg_get_constraintdef", "pg_partition_ancestors",
        "pg_get_statisticsobjdef_columns"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::IMMUTABLE) << name;
    EXPECT_TRUE(IsConstantFoldable(fn->volatility)) << name;
  }

  EXPECT_FALSE(IsConstantFoldable(FunctionVolatility::VOLATILE));
}

TEST(FunctionRegistryTest, UnknownLookupReturnsNull) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();

  EXPECT_EQ(registry.LookupScalar("nonexistent_fn"), nullptr);
  EXPECT_EQ(registry.LookupScalar(""), nullptr);

  // `nullif` (CASE desugaring) and aggregate functions live outside the scalar
  // function registry so every registered `ScalarFunction` has `eval != null`.
  EXPECT_EQ(registry.LookupScalar("nullif"), nullptr);
  EXPECT_EQ(registry.LookupScalar("count"), nullptr);
  EXPECT_EQ(registry.LookupScalar("sum"), nullptr);
}

TEST(FunctionRegistryTest, BoundExprEqualsAndNullSafety) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();
  const ScalarFunction* len_fn = registry.LookupScalar("length");
  const ScalarFunction* char_len_fn = registry.LookupScalar("char_length");
  const ScalarFunction* lower_fn = registry.LookupScalar("lower");
  const ScalarFunction* version_fn = registry.LookupScalar("version");
  ASSERT_NE(len_fn, nullptr);
  ASSERT_NE(lower_fn, nullptr);
  ASSERT_NE(version_fn, nullptr);

  auto mk_lit = []() {
    return std::make_unique<BoundConstantExpr>(Value::MakeText("abc"));
  };

  // Same descriptor (including lookup via alias) compares equal.
  std::vector<std::unique_ptr<BoundExpr>> args1;
  args1.push_back(mk_lit());
  auto call_len = MakeCall(len_fn, LogicalType{TypeId::INT4}, std::move(args1));

  std::vector<std::unique_ptr<BoundExpr>> args2;
  args2.push_back(mk_lit());
  auto call_char_len =
      MakeCall(char_len_fn, LogicalType{TypeId::INT4}, std::move(args2));

  std::vector<std::unique_ptr<BoundExpr>> args3;
  args3.push_back(mk_lit());
  auto call_lower =
      MakeCall(lower_fn, LogicalType{TypeId::TEXT}, std::move(args3));

  EXPECT_TRUE(BoundExprEquals(*call_len, *call_char_len));
  EXPECT_FALSE(BoundExprEquals(*call_len, *call_lower));

  // Defensive null-descriptor safety in BoundExprEquals and ExpressionExecutor.
  auto null_call_a = MakeCall(nullptr, LogicalType{TypeId::TEXT});
  auto null_call_b = MakeCall(nullptr, LogicalType{TypeId::TEXT});
  EXPECT_FALSE(BoundExprEquals(*null_call_a, *call_len));
  EXPECT_TRUE(BoundExprEquals(*null_call_a, *null_call_b));

  const std::vector<LogicalType> dummy_schema = {LogicalType{TypeId::INT4}};

  DataChunk single_row;
  single_row.Initialize(dummy_schema);
  single_row.SetCardinality(1);
  Vector out_null(LogicalType{TypeId::TEXT}, 1);
  Status null_st = ExpressionExecutor::Evaluate(*null_call_a, single_row,
                                                &out_null, nullptr);
  EXPECT_FALSE(null_st.ok());
  EXPECT_EQ(null_st.sql_state(), SqlState::INTERNAL_ERROR);

  // Zero-arg constant function preserves VectorType::CONSTANT and handles empty
  // chunks safely.
  auto version_call = MakeCall(version_fn, LogicalType{TypeId::TEXT});
  Vector out_const(LogicalType{TypeId::TEXT}, 1);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(*version_call, single_row,
                                           &out_const, nullptr)
                  .ok());
  EXPECT_EQ(out_const.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(out_const.GetText(0), "PostgreSQL 16.0 (RockSQL)");

  DataChunk empty_chunk;
  empty_chunk.Initialize(dummy_schema);
  empty_chunk.SetCardinality(0);
  Vector out_empty(LogicalType{TypeId::TEXT}, 1);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(*version_call, empty_chunk,
                                           &out_empty, nullptr)
                  .ok());
  EXPECT_EQ(out_empty.vector_type(), VectorType::FLAT);
}
