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

#include <filesystem>
#include <memory>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "binder/functions/builtin_binders.hpp"
#include "catalog/catalog.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "execution/functions/builtin_kernels.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/optimizer.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/const_eval.hpp"
#include "storage/rocks_engine.hpp"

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

  // All 121 built-in scalar functions must be registered with valid metadata
  // and non-null bind/eval callbacks.
  EXPECT_EQ(all.size(), 121u);

  std::unordered_set<std::string_view> seen_names;
  for (const auto& fn : all) {
    ASSERT_NE(fn, nullptr);
    EXPECT_FALSE(fn->name.empty());
    EXPECT_FALSE(fn->explain_name.empty());
    EXPECT_LE(fn->min_args, fn->max_args);
    EXPECT_TRUE(fn->bind != nullptr || fn->resolve != nullptr) << fn->name;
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
       {"pg_get_indexdef", "pg_relation_is_publishable",
        "pg_get_constraintdef", "pg_get_serial_sequence",
        "pg_get_viewdef", "current_schema", "current_schemas",
        "pg_table_is_visible", "format_type"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::CATALOG_DEPENDENT) << name;
    EXPECT_FALSE(IsConstantFoldable(fn->volatility)) << name;
  }

  // Pure built-ins and constant session metadata functions remain foldable.
  for (std::string_view name :
       {"abs", "lower", "upper", "length", "array_upper", "array_to_string",
        "__array_subscript", "__array_op_any", "__array_op_all",
        "current_database", "version", "pg_get_userbyid",
        "pg_get_expr",
        "pg_partition_ancestors", "pg_get_statisticsobjdef_columns"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::IMMUTABLE) << name;
    EXPECT_TRUE(IsConstantFoldable(fn->volatility)) << name;
  }

  // Volatile session, sequence & backend control functions must NEVER be
  // constant-folded.
  for (std::string_view name :
       {"pg_backend_pid", "pg_cancel_backend", "pg_terminate_backend",
        "pg_sleep", "rocksql_dump_diagnostics", "nextval", "currval", "setval",
        "lastval"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::VOLATILE) << name;
    EXPECT_FALSE(IsConstantFoldable(fn->volatility)) << name;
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
  PhysicalScalarFuncExpr phys_null_call(nullptr, LogicalType{TypeId::TEXT}, {});
  Status null_st = ExpressionExecutor::Evaluate(phys_null_call, single_row,
                                                &out_null, nullptr);
  EXPECT_FALSE(null_st.ok());
  EXPECT_EQ(null_st.sql_state(), SqlState::INTERNAL_ERROR);

  // Zero-arg constant function preserves VectorType::CONSTANT and handles empty
  // chunks safely.
  PhysicalScalarFuncExpr version_call(version_fn, LogicalType{TypeId::TEXT}, {});
  Vector out_const(LogicalType{TypeId::TEXT}, 1);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(version_call, single_row, &out_const,
                                           nullptr)
                  .ok());
  EXPECT_EQ(out_const.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(out_const.GetText(0), "PostgreSQL 16.0 (RockSQL)");

  DataChunk empty_chunk;
  empty_chunk.Initialize(dummy_schema);
  empty_chunk.SetCardinality(0);
  Vector out_empty(LogicalType{TypeId::TEXT}, 1);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(version_call, empty_chunk,
                                           &out_empty, nullptr)
                  .ok());
  EXPECT_EQ(out_empty.vector_type(), VectorType::FLAT);
}

TEST(FunctionRegistryTest, RejectsInvalidAndDuplicateRegistrationsAtomically) {
  const FunctionRegistry& builtins = FunctionRegistry::Instance();
  const ScalarFunction* abs_fn = builtins.LookupScalar("abs");
  ASSERT_NE(abs_fn, nullptr);

  // Local empty registry exercises always-active TryRegisterScalar validation
  // (active even in -DNDEBUG / RelWithDebInfo builds).
  FunctionRegistry reg;

  auto make_valid = [abs_fn](std::string_view name,
                             std::vector<std::string_view> aliases = {}) {
    ScalarFunction fn;
    fn.name = name;
    fn.explain_name = name;
    fn.aliases = std::move(aliases);
    fn.min_args = 1;
    fn.max_args = 1;
    fn.resolve = abs_fn->resolve;
    fn.eval = abs_fn->eval;
    return fn;
  };

  // Missing required metadata or callbacks must fail without mutating registry.
  ScalarFunction empty_name = make_valid("");
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(empty_name)).ok());

  ScalarFunction empty_explain = make_valid("f1");
  empty_explain.explain_name = "";
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(empty_explain)).ok());

  ScalarFunction bad_arity = make_valid("f2");
  bad_arity.min_args = 3;
  bad_arity.max_args = 1;
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(bad_arity)).ok());

  ScalarFunction null_bind = make_valid("f3");
  null_bind.resolve = nullptr;
  null_bind.bind = nullptr;
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(null_bind)).ok());

  ScalarFunction null_eval = make_valid("f4");
  null_eval.eval = nullptr;
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(null_eval)).ok());

  ScalarFunction empty_alias = make_valid("f5", {""});
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(empty_alias)).ok());

  ScalarFunction self_alias = make_valid("f6", {"f6"});
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(self_alias)).ok());

  ScalarFunction dup_in_self = make_valid("f7", {"a1", "a1"});
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(dup_in_self)).ok());

  EXPECT_TRUE(reg.AllScalars().empty());

  // Valid registration succeeds; subsequent canonical or alias collision must
  // fail atomically without leaving a dangling canonical entry behind.
  ASSERT_TRUE(reg.TryRegisterScalar(make_valid("alpha", {"alpha_alias"})).ok());
  EXPECT_EQ(reg.AllScalars().size(), 1u);

  EXPECT_FALSE(reg.TryRegisterScalar(make_valid("alpha")).ok());
  EXPECT_FALSE(reg.TryRegisterScalar(make_valid("beta", {"alpha_alias"})).ok());
  EXPECT_EQ(reg.AllScalars().size(), 1u);
  EXPECT_EQ(reg.LookupScalar("beta"), nullptr);
}

TEST(FunctionRegistryTest, BinderConsultsFunctionRegistryAndBlocksInternalOps) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();

  auto tmp = std::filesystem::temp_directory_path() /
             "rocksql_fn_reg_binder_internal_ops_test";
  std::filesystem::remove_all(tmp);
  auto eng_res = RocksEngine::Open(tmp.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto cat_res = Catalog::Load(eng_res.value().get(), /*sync_wal=*/false);
  ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
  CatalogView catalog(cat_res.value().get());

  // Parser is purely syntactic (`is_internal_op == false` for user-written SQL
  // function calls); Binder MUST reject every internal operator helper (both
  // registered internal functions AND pre-BindFuncCall intercept names like
  // `__struct_star` and `__row_expr` comparisons) with `42883 UNDEFINED_FUNCTION`.
  for (std::string_view internal_name :
       {"__array_subscript", "__array_slice", "__array_op_any",
        "__array_op_all", "__make_array", "__row_expr", "__make_struct",
        "__struct_field_by_name", "__struct_field"}) {
    const ScalarFunction* fn = registry.LookupScalar(internal_name);
    ASSERT_NE(fn, nullptr) << internal_name;
    EXPECT_TRUE(fn->is_internal) << internal_name;

    auto parse_res =
        Parser::Parse("SELECT " + std::string(internal_name) + "(1)");
    ASSERT_TRUE(parse_res.ok()) << internal_name;
    ASSERT_EQ(parse_res.value().size(), 1u) << internal_name;

    // `FormatExpr` must NOT deparse user-written `__*` calls (`is_internal_op
    // == false`) into internal SQL syntax (`ARRAY[...]`, `ROW(...)`, etc.).
    const auto& sel =
        static_cast<const ast::SelectStmt&>(*parse_res.value()[0]);
    ASSERT_EQ(sel.targets.size(), 1u);
    ASSERT_EQ(sel.targets[0].expr->kind, ast::ExprKind::FUNC_CALL);
    const auto& fc =
        static_cast<const ast::FuncCallExpr&>(*sel.targets[0].expr);
    EXPECT_FALSE(fc.is_internal_op) << internal_name;
    EXPECT_EQ(ast::FormatExpr(fc), std::string(internal_name) + "(1)")
        << internal_name;

    auto bind_res = Binder::Bind(*parse_res.value()[0], catalog);
    EXPECT_FALSE(bind_res.ok()) << internal_name;
    EXPECT_EQ(bind_res.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
        << internal_name;
  }

  // Explicitly verify pre-`BindFuncCall` intercept guards (`__struct_star`,
  // `__row_expr` comparison, `__array_subscript` comparison, `__make_array`
  // cast) cannot be triggered by user-written SQL.
  for (const char* spoofed_sql : {
           "SELECT __struct_star(1)",
           "SELECT __row_expr(1) = __row_expr(1)",
           "SELECT __array_subscript(1, 1) = 1",
           "SELECT __make_array(1)::INT4[]",
       }) {
    auto parse_res = Parser::Parse(spoofed_sql);
    ASSERT_TRUE(parse_res.ok()) << spoofed_sql;
    ASSERT_EQ(parse_res.value().size(), 1u) << spoofed_sql;
    auto bind_res = Binder::Bind(*parse_res.value()[0], catalog);
    EXPECT_FALSE(bind_res.ok()) << spoofed_sql;
    EXPECT_EQ(bind_res.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
        << spoofed_sql << " -> " << bind_res.status().message();
  }

  // Every user-facing registered scalar function (and alias) must be marked
  // non-internal and accepted by the SQL parser. SQL-standard keyword syntax
  // functions (`GREATEST`, `LEAST`, `TRIM`, `POSITION`, `EXTRACT`,
  // `CURRENT_DATE`, `CURRENT_TIMESTAMP`, `LOCALTIMESTAMP`) use their standard
  // grammar shapes.
  size_t user_facing_count = 0;
  for (const auto& fn : registry.AllScalars()) {
    if (fn->is_internal) {
      continue;
    }
    ++user_facing_count;

    auto check_parse = [](std::string_view sql_name) {
      std::string sql;
      if (sql_name == "greatest" || sql_name == "least") {
        sql = "SELECT " + std::string(sql_name) + "(1, 2)";
      } else if (sql_name == "trim") {
        sql = "SELECT trim(' a ')";
      } else if (sql_name == "position") {
        sql = "SELECT position('a' IN 'abc')";
      } else if (sql_name == "extract") {
        sql = "SELECT extract(year FROM DATE '2026-01-01')";
      } else if (sql_name == "current_date" ||
                 sql_name == "current_timestamp" ||
                 sql_name == "localtimestamp") {
        sql = "SELECT " + std::string(sql_name);
      } else {
        sql = "SELECT " + std::string(sql_name) + "()";
      }
      auto res = Parser::Parse(sql);
      EXPECT_TRUE(res.ok()) << sql_name << ": " << res.status().message();
    };
    check_parse(fn->name);
    for (std::string_view alias : fn->aliases) {
      check_parse(alias);
    }
  }
  EXPECT_EQ(user_facing_count, 112u);

  // Unknown functions parse syntactically and fail bind cleanly with 42883.
  auto unknown = Parser::Parse("SELECT stddev(1)");
  ASSERT_TRUE(unknown.ok());
  ASSERT_EQ(unknown.value().size(), 1u);
  auto unknown_bind = Binder::Bind(*unknown.value()[0], catalog);
  EXPECT_FALSE(unknown_bind.ok());
  EXPECT_EQ(unknown_bind.status().sql_state(), SqlState::UNDEFINED_FUNCTION);

  cat_res.value().reset();
  eng_res.value().reset();
  std::filesystem::remove_all(tmp);
}

TEST(FunctionRegistryTest, SplitMetadataAttachmentAndConcurrentBootstrap) {
  // 1. Isolated registry validates metadata registration + single-shot split
  //    attachment (rejecting null callbacks, unknown names, alias names, and
  //    double attachment).
  FunctionRegistry isolated;
  const FunctionRegistry& builtins = FunctionRegistry::Instance();
  const ScalarFunction* abs_fn = builtins.LookupScalar("abs");
  ASSERT_NE(abs_fn, nullptr);
  const ScalarFuncBindFn dummy_bind =
      [](const ScalarFunction&, const ast::FuncCallExpr&,
         const binder_detail::BindContext&,
         LogicalType) -> Result<std::unique_ptr<BoundExpr>> {
    return Status::Error(SqlState::INTERNAL_ERROR, "dummy bind");
  };

  ASSERT_TRUE(isolated
                  .TryRegisterScalarMetadata(ScalarFunction{
                      .name = "custom_fn",
                      .explain_name = "CUSTOM_FN",
                      .aliases = {"custom_alias"},
                      .min_args = 1,
                      .max_args = 1,
                  })
                  .ok());

  EXPECT_FALSE(isolated.TryAttachScalarBinder("custom_fn", nullptr).ok());
  EXPECT_FALSE(isolated.TryAttachScalarBinder("missing_fn", dummy_bind).ok());
  EXPECT_FALSE(
      isolated.TryAttachScalarBinder("custom_alias", dummy_bind).ok());
  ASSERT_TRUE(isolated.TryAttachScalarBinder("custom_fn", dummy_bind).ok());
  EXPECT_FALSE(isolated.TryAttachScalarBinder("custom_fn", dummy_bind).ok());

  EXPECT_FALSE(isolated.TryAttachScalarKernel("custom_fn", nullptr).ok());
  EXPECT_FALSE(
      isolated.TryAttachScalarKernel("custom_alias", abs_fn->eval).ok());
  ASSERT_TRUE(isolated.TryAttachScalarKernel("custom_fn", abs_fn->eval).ok());
  EXPECT_FALSE(isolated.TryAttachScalarKernel("custom_fn", abs_fn->eval).ok());

  // 2. Cold concurrent split-attachment on an isolated registry verifies under
  //    TSan that attaching `.bind` (Thread A) and attaching `.eval` (Thread B)
  //    on disjoint fields of the same frozen metadata descriptor is race-free.
  {
    FunctionRegistry cold_reg;
    ASSERT_TRUE(cold_reg
                    .TryRegisterScalarMetadata(ScalarFunction{
                        .name = "cold_fn",
                        .explain_name = "COLD_FN",
                        .aliases = {},
                        .min_args = 1,
                        .max_args = 1,
                    })
                    .ok());
    std::thread binder_th([&]() {
      EXPECT_TRUE(cold_reg.TryAttachScalarBinder("cold_fn", dummy_bind).ok());
      cold_reg.VerifyAllBindersAttached();
      EXPECT_EQ(cold_reg.LookupScalar("cold_fn")->bind, dummy_bind);
    });
    std::thread kernel_th([&]() {
      EXPECT_TRUE(cold_reg.TryAttachScalarKernel("cold_fn", abs_fn->eval).ok());
      cold_reg.VerifyAllKernelsAttached();
      EXPECT_EQ(cold_reg.LookupScalar("cold_fn")->eval, abs_fn->eval);
    });
    binder_th.join();
    kernel_th.join();
    EXPECT_EQ(cold_reg.LookupScalar("cold_fn")->bind, dummy_bind);
    EXPECT_EQ(cold_reg.LookupScalar("cold_fn")->eval, abs_fn->eval);
  }

  // 3. Multi-threaded process-wide bootstrap + disjoint-half lookup stress
  //    (each thread synchronizes on its own `once_flag` and reads only its
  //    corresponding half + immutable metadata).
  std::vector<std::thread> threads;
  threads.reserve(8);
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([t]() {
      for (int i = 0; i < 64; ++i) {
        const auto& reg = FunctionRegistry::Instance();
        if ((t & 1) == 0) {
          binder::EnsureBuiltinFunctionBindersRegistered();
          EXPECT_NE(reg.LookupScalar("abs")->resolve, nullptr);
          EXPECT_NE(reg.LookupAggregate("sum")->resolve, nullptr);
          EXPECT_TRUE(reg.LookupTable("generate_series")->bind != nullptr ||
                      reg.LookupTable("generate_series")->resolve != nullptr);
        } else {
          execution::EnsureBuiltinFunctionKernelsRegistered();
          EXPECT_NE(reg.LookupScalar("abs")->eval, nullptr);
          EXPECT_NE(reg.LookupAggregate("sum")->init, nullptr);
          EXPECT_NE(reg.LookupTable("generate_series")->scan, nullptr);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_NE(builtins.LookupScalar("abs")->resolve, nullptr);
  EXPECT_NE(builtins.LookupScalar("abs")->eval, nullptr);
}

TEST(FunctionRegistryTest, ConstantFoldingDegradesGracefullyWithoutConstEvalFn) {
  const ConstEvalFn saved = DefaultConstEvalFn();
  ASSERT_NE(saved, nullptr);

  struct ScopedRestore {
    ConstEvalFn fn;
    ~ScopedRestore() { SetDefaultConstEvalFn(fn); }
  } restore{saved};

  const ScalarFunction* lower_fn =
      FunctionRegistry::Instance().LookupScalar("lower");
  ASSERT_NE(lower_fn, nullptr);

  // With `DefaultConstEvalFn() == nullptr`, `FoldConstantExpr` must NOT crash
  // and must safely leave scalar function expressions unfolded for runtime.
  SetDefaultConstEvalFn(nullptr);
  {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeText("ABC")));
    auto call = MakeCall(lower_fn, LogicalType{TypeId::TEXT}, std::move(args));
    auto folded = FoldConstantExpr(std::move(call));
    ASSERT_NE(folded, nullptr);
    EXPECT_EQ(folded->kind, BoundExprKind::SCALAR_FUNC);
  }

  // Restoring `ConstEvalFn` resumes full compile-time scalar folding.
  SetDefaultConstEvalFn(saved);
  {
    std::vector<std::unique_ptr<BoundExpr>> args;
    args.push_back(std::make_unique<BoundConstantExpr>(Value::MakeText("ABC")));
    auto call = MakeCall(lower_fn, LogicalType{TypeId::TEXT}, std::move(args));
    auto folded = FoldConstantExpr(std::move(call));
    ASSERT_NE(folded, nullptr);
    ASSERT_EQ(folded->kind, BoundExprKind::CONSTANT);
    EXPECT_EQ(static_cast<const BoundConstantExpr&>(*folded).value.GetText(),
              "abc");
  }
}
