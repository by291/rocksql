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

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/expression_executor.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/optimizer.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/const_eval.hpp"
#include "storage/rocks_engine.hpp"

using namespace rocksql;

namespace {

constexpr std::array<std::string_view, 239> kExpectedScalarBuiltins = {
    // array_funcs.cpp
    "array_length",
    "array_upper",
    "array_lower",
    "cardinality",
    "array_ndims",
    "array_dims",
    "array_to_string",
    "string_to_array",
    "array_append",
    "array_prepend",
    "array_cat",
    "array_position",
    "array_positions",
    "array_remove",
    "array_replace",
    "array_fill",
    "trim_array",
    // array_ops.cpp
    "__make_array",
    "__array_subscript",
    "__array_slice",
    "__array_op_any",
    "__array_op_all",
    "array_contains",
    "array_contained_by",
    "array_overlap",
    // bytea_uuid.cpp
    "regexp_replace",
    "get_byte",
    "set_byte",
    "encode",
    "decode",
    "gen_random_uuid",
    // datetime.cpp
    "now",
    "statement_timestamp",
    "clock_timestamp",
    "current_date",
    "localtimestamp",
    "timezone",
    "extract",
    "date_trunc",
    "age",
    "date_bin",
    "time_bucket",
    // datetime_construct.cpp
    "make_date",
    "make_timestamp",
    "make_timestamptz",
    "make_interval",
    "to_char",
    // fulltext.cpp
    "bm25_match",
    "__bm25_match_tok",
    "bm25_score",
    "__bm25_score_tok",
    "bm25_snippet",
    "rrf_score",
    "rrf_score_weighted",
    "similarity",
    "show_trgm",
    // geometry.cpp
    "st_geomfromtext",
    "st_geomfromewkt",
    "st_geomfromwkb",
    "st_geomfromgeojson",
    "st_astext",
    "st_asewkt",
    "st_asbinary",
    "st_asgeojson",
    "st_point",
    "st_makepoint",
    "st_makeenvelope",
    "st_srid",
    "st_setsrid",
    "st_geometrytype",
    "st_isempty",
    "st_isvalid",
    "st_x",
    "st_y",
    "st_xmin",
    "st_ymin",
    "st_xmax",
    "st_ymax",
    "st_envelope",
    "st_npoints",
    // geometry_ops.cpp
    "st_bbox_overlaps",
    "st_intersects",
    "st_contains",
    "st_within",
    "st_covers",
    "st_coveredby",
    "st_touches",
    "st_crosses",
    "st_overlaps",
    "st_equals",
    "st_disjoint",
    "st_distance",
    "st_dwithin",
    "st_distancesphere",
    "st_dwithinsphere",
    "st_area",
    "st_length",
    "st_perimeter",
    "st_centroid",
    // graph.cpp
    "graph_degree",
    "graph_reachable",
    "graph_jaccard",
    // jsonb.cpp
    "jsonb_typeof",
    "jsonb_array_length",
    "jsonb_build_object",
    "jsonb_build_array",
    "to_jsonb",
    "jsonb_pretty",
    "jsonb_extract_path",
    "jsonb_extract_path_text",
    "jsonb_set",
    "jsonb_set_lax",
    "jsonb_insert",
    "jsonb_concat",
    "jsonb_delete",
    "jsonb_delete_path",
    "jsonb_populate_record",
    "__jsonb_subscript",
    "__jsonb_subscript_assign_batch",
    "__is_json",
    "jsonb_object",
    "jsonb_strip_nulls",
    // jsonpath.cpp
    "jsonb_path_exists",
    "jsonb_path_exists_tz",
    "jsonb_path_match",
    "jsonb_path_match_tz",
    "jsonb_path_query_array",
    "jsonb_path_query_array_tz",
    "jsonb_path_query_first",
    "jsonb_path_query_first_tz",
    // kv.cpp
    "rocksql_kv_get",
    "rocksql_kv_get_bytes",
    "rocksql_kv_put",
    "rocksql_kv_put_bytes",
    "rocksql_kv_del",
    "rocksql_kv_del_prefix",
    "rocksql_kv_exists",
    "rocksql_kv_ttl",
    "rocksql_kv_expire",
    "rocksql_kv_incr",
    "rocksql_kv_cas",
    "rocksql_kv_cas_bytes",
    "rocksql_kv_mget",
    "rocksql_kv_mget_bytes",
    "rocksql_kv_mput",
    "rocksql_kv_mput_bytes",
    "rocksql_kv_compact",
    // math.cpp
    "abs",
    "round",
    "trunc",
    "ceil",
    "floor",
    "sign",
    "mod",
    "power",
    "sqrt",
    "exp",
    "ln",
    "log10",
    "log",
    "greatest",
    "least",
    "random",
    // pg_catalog.cpp
    "current_schema",
    "current_schemas",
    "current_database",
    "version",
    "pg_get_userbyid",
    "pg_table_is_visible",
    "format_type",
    "pg_get_expr",
    "pg_get_constraintdef",
    "pg_get_viewdef",
    "pg_partition_ancestors",
    "pg_get_partkeydef",
    "pg_get_partition_constraintdef",
    "pg_get_statisticsobjdef_columns",
    "pg_get_indexdef",
    "pg_relation_is_publishable",
    "pg_backend_pid",
    "pg_cancel_backend",
    "pg_terminate_backend",
    "pg_sleep",
    "pg_notify",
    "col_description",
    "obj_description",
    "shobj_description",
    "pg_table_size",
    "pg_relation_size",
    "pg_total_relation_size",
    "pg_indexes_size",
    "pg_size_pretty",
    "rocksql_dump_diagnostics",
    "rocksql_refresh_continuous_aggregate",
    // sequence.cpp
    "nextval",
    "currval",
    "setval",
    "lastval",
    "pg_get_serial_sequence",
    // sql_json.cpp
    "__sql_json_object",
    "__sql_json_array",
    "__sql_json_parse",
    "__sql_json_scalar",
    "__sql_json_serialize",
    // string.cpp
    "lower",
    "upper",
    "initcap",
    "length",
    "octet_length",
    "substr",
    "substring",
    "btrim",
    "ltrim",
    "rtrim",
    "replace",
    "split_part",
    "left",
    "right",
    "lpad",
    "rpad",
    "repeat",
    "reverse",
    "strpos",
    "concat",
    "concat_ws",
    "quote_ident",
    // struct.cpp
    "__row_expr",
    "__make_struct",
    "struct_pack",
    "__struct_field_by_name",
    "__struct_field",
    // vector.cpp
    "l2_distance",
    "cosine_distance",
    "inner_product",
    "neg_inner_product",
    "vector_dims",
    "vector_norm",
    "l2_normalize",
    "subvector",
};

constexpr std::array<std::string_view, 19> kExpectedInternalScalars = {
    "__make_array",     "__array_subscript", "__array_slice",
    "__array_op_any",   "__array_op_all",    "__bm25_match_tok",
    "__bm25_score_tok", "__jsonb_subscript", "__jsonb_subscript_assign_batch",
    "__is_json",        "__sql_json_object", "__sql_json_array",
    "__sql_json_parse", "__sql_json_scalar", "__sql_json_serialize",
    "__row_expr",       "__make_struct",     "__struct_field_by_name",
    "__struct_field",
};

std::string JoinMissing(const std::vector<std::string_view>& missing) {
  std::string out;
  for (size_t i = 0; i < missing.size(); ++i) {
    if (i > 0) {
      out.append(", ");
    }
    out.append(missing[i]);
  }
  return out;
}

std::unique_ptr<BoundScalarFuncExpr> MakeCall(
    const ScalarFunction* fn, LogicalType ret_type,
    std::vector<std::unique_ptr<BoundExpr>> args = {}) {
  return std::make_unique<BoundScalarFuncExpr>(fn, ret_type, std::move(args));
}

}  // namespace

TEST(FunctionRegistryTest, AllBuiltinsRegisteredAndValid) {
  const FunctionRegistry& registry = FunctionRegistry::Instance();
  const auto& all = registry.AllScalars();

  // Every expected built-in scalar function must be registered with valid
  // metadata and non-null bind/eval callbacks (allowing future additions
  // without breaking on a brittle magic total count).
  EXPECT_GE(all.size(), kExpectedScalarBuiltins.size());

  std::unordered_set<std::string_view> seen_canonical;
  std::unordered_set<std::string_view> seen_names;
  for (const auto& fn : all) {
    ASSERT_NE(fn, nullptr);
    EXPECT_FALSE(fn->name.empty());
    EXPECT_FALSE(fn->explain_name.empty());
    EXPECT_LE(fn->min_args, fn->max_args);
    EXPECT_NE(fn->resolve, nullptr) << fn->name;
    EXPECT_NE(fn->eval, nullptr) << fn->name;

    // Canonical name and every alias must resolve back to this exact object.
    EXPECT_TRUE(seen_canonical.insert(fn->name).second) << fn->name;
    EXPECT_TRUE(seen_names.insert(fn->name).second) << fn->name;
    EXPECT_EQ(registry.LookupScalar(fn->name), fn.get()) << fn->name;

    for (std::string_view alias : fn->aliases) {
      EXPECT_FALSE(alias.empty()) << fn->name;
      EXPECT_TRUE(seen_names.insert(alias).second) << alias;
      EXPECT_EQ(registry.LookupScalar(alias), fn.get()) << alias;
    }
  }

  std::vector<std::string_view> missing_builtins;
  for (std::string_view expected : kExpectedScalarBuiltins) {
    if (!seen_canonical.contains(expected)) {
      missing_builtins.push_back(expected);
    }
  }
  EXPECT_TRUE(missing_builtins.empty())
      << "Missing built-in scalar functions: " << JoinMissing(missing_builtins);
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
       {"pg_get_indexdef", "pg_relation_is_publishable", "pg_get_constraintdef",
        "pg_get_serial_sequence", "pg_get_viewdef", "pg_partition_ancestors",
        "pg_get_partkeydef", "pg_get_partition_constraintdef", "current_schema",
        "current_schemas", "pg_table_is_visible", "format_type"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::CATALOG_DEPENDENT) << name;
    EXPECT_FALSE(IsConstantFoldable(fn->volatility)) << name;
  }

  // Pure built-ins and constant session metadata functions remain foldable.
  for (std::string_view name :
       {"abs", "lower", "upper", "length", "array_upper", "array_to_string",
        "__array_subscript", "__array_op_any", "__array_op_all",
        "current_database", "version", "pg_get_userbyid", "pg_get_expr",
        "pg_get_statisticsobjdef_columns"}) {
    const ScalarFunction* fn = registry.LookupScalar(name);
    ASSERT_NE(fn, nullptr) << name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::IMMUTABLE) << name;
    EXPECT_TRUE(IsConstantFoldable(fn->volatility)) << name;
  }

  // Volatile session, sequence & backend control functions must NEVER be
  // constant-folded.
  for (std::string_view name :
       {"pg_backend_pid", "pg_cancel_backend", "pg_terminate_backend",
        "pg_sleep", "pg_notify", "rocksql_dump_diagnostics", "nextval",
        "currval", "setval", "lastval"}) {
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
  PhysicalScalarFuncExpr version_call(version_fn, LogicalType{TypeId::TEXT},
                                      {});
  Vector out_const(LogicalType{TypeId::TEXT}, 1);
  ASSERT_TRUE(ExpressionExecutor::Evaluate(version_call, single_row, &out_const,
                                           nullptr)
                  .ok());
  EXPECT_EQ(out_const.vector_type(), VectorType::CONSTANT);
  EXPECT_EQ(out_const.GetText(0), "PostgreSQL 16.0 (RockSQL 0.2.0)");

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

  ScalarFunction null_resolve = make_valid("f3");
  null_resolve.resolve = nullptr;
  EXPECT_FALSE(reg.TryRegisterScalar(std::move(null_resolve)).ok());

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
  std::unordered_set<std::string_view> expected_internal(
      kExpectedInternalScalars.begin(), kExpectedInternalScalars.end());
  std::unordered_set<std::string_view> seen_user_facing;
  std::unordered_set<std::string_view> seen_internal;
  size_t user_facing_count = 0;
  for (const auto& fn : registry.AllScalars()) {
    if (fn->is_internal) {
      seen_internal.insert(fn->name);
      continue;
    }
    ++user_facing_count;
    seen_user_facing.insert(fn->name);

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
  const size_t expected_user_facing_count =
      kExpectedScalarBuiltins.size() - kExpectedInternalScalars.size();
  EXPECT_GE(user_facing_count, expected_user_facing_count);

  std::vector<std::string_view> missing_user_facing;
  std::vector<std::string_view> missing_internal;
  for (std::string_view expected : kExpectedScalarBuiltins) {
    if (expected_internal.contains(expected)) {
      if (!seen_internal.contains(expected)) {
        missing_internal.push_back(expected);
      }
    } else if (!seen_user_facing.contains(expected)) {
      missing_user_facing.push_back(expected);
    }
  }
  EXPECT_TRUE(missing_user_facing.empty())
      << "Missing user-facing scalar functions: "
      << JoinMissing(missing_user_facing);
  EXPECT_TRUE(missing_internal.empty())
      << "Missing internal scalar functions: " << JoinMissing(missing_internal);

  // Internal tokenizer-pinned BM25 helpers must NOT be callable directly from
  // user SQL.
  for (std::string_view sql : {
           "SELECT __bm25_match_tok('hello', 'hello', 1)",
           "SELECT __bm25_score_tok('hello', 'hello', 3)",
       }) {
    auto internal_bm25 = Parser::Parse(sql);
    ASSERT_TRUE(internal_bm25.ok());
    ASSERT_EQ(internal_bm25.value().size(), 1u);
    auto internal_bm25_bind = Binder::Bind(*internal_bm25.value()[0], catalog);
    EXPECT_FALSE(internal_bm25_bind.ok());
    EXPECT_EQ(internal_bm25_bind.status().sql_state(),
              SqlState::UNDEFINED_FUNCTION);
  }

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

TEST(FunctionRegistryTest, ImmutableSingleShotBootstrapAndConcurrentLookup) {
  // Every built-in scalar, aggregate, and table function is completely
  // populated and frozen in a single pass by `FunctionRegistry::Instance()`
  // with zero separate binder or kernel registration calls required.
  const FunctionRegistry& builtins = FunctionRegistry::Instance();
  ASSERT_NE(builtins.LookupScalar("abs"), nullptr);
  ASSERT_NE(builtins.LookupAggregate("sum"), nullptr);
  ASSERT_NE(builtins.LookupTable("generate_series"), nullptr);
  ASSERT_NE(builtins.LookupTable("pg_listening_channels"), nullptr);

  // Multi-threaded concurrent read stress across all three namespaces verifies
  // lock-free read-only stability under ThreadSanitizer.
  std::vector<std::thread> threads;
  threads.reserve(8);
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([]() {
      for (int i = 0; i < 64; ++i) {
        const auto& reg = FunctionRegistry::Instance();
        EXPECT_NE(reg.LookupScalar("abs")->resolve, nullptr);
        EXPECT_NE(reg.LookupScalar("abs")->eval, nullptr);
        EXPECT_NE(reg.LookupAggregate("sum")->resolve, nullptr);
        EXPECT_NE(reg.LookupAggregate("sum")->init, nullptr);
        EXPECT_NE(reg.LookupTable("generate_series")->resolve, nullptr);
        EXPECT_NE(reg.LookupTable("generate_series")->scan, nullptr);
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_NE(builtins.LookupScalar("abs")->resolve, nullptr);
  EXPECT_NE(builtins.LookupScalar("abs")->eval, nullptr);
}

TEST(FunctionRegistryTest,
     ConstantFoldingDegradesGracefullyWithoutConstEvalFn) {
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

TEST(FunctionRegistryTest, CatalogBindInputAndReferencedTableIdsContract) {
  FunctionBindInput input;
  EXPECT_EQ(input.catalog, nullptr);

  FunctionBindResult scalar_res;
  EXPECT_TRUE(scalar_res.referenced_table_ids.empty());
  scalar_res.referenced_table_ids = {7u, 11u};
  EXPECT_EQ(scalar_res.referenced_table_ids.size(), 2u);

  TableFuncResolveResult tvf_res;
  EXPECT_TRUE(tvf_res.referenced_table_ids.empty());
  tvf_res.referenced_table_ids = {19u};
  EXPECT_EQ(tvf_res.referenced_table_ids[0], 19u);

  // Verify `CollectBoundFunctionTableIds` collects and deduplicates table IDs
  // from both `BoundTableFuncRef` and `BoundScalarFuncExpr`.
  const ScalarFunction* lower_fn =
      FunctionRegistry::Instance().LookupScalar("lower");
  const TableFunction* gs_fn =
      FunctionRegistry::Instance().LookupTable("generate_series");
  ASSERT_NE(lower_fn, nullptr);
  ASSERT_NE(gs_fn, nullptr);

  BoundSelect sel;
  sel.from_ref = std::make_unique<BoundTableFuncRef>(
      gs_fn, std::vector<std::unique_ptr<BoundExpr>>{}, nullptr, "g",
      std::vector<TableFuncColumn>{}, /*tbl_idx=*/1u, /*lateral=*/false,
      std::vector<ColumnBinding>{}, std::vector<uint32_t>{42u, 10u});
  std::vector<std::unique_ptr<BoundExpr>> sargs;
  sargs.push_back(std::make_unique<BoundConstantExpr>(Value::MakeText("a")));
  sel.select_list.push_back(BoundSelectItem{
      "v",
      std::make_unique<BoundScalarFuncExpr>(lower_fn, LogicalType{TypeId::TEXT},
                                            std::move(sargs),
                                            std::vector<uint32_t>{10u, 7u}),
  });

  const std::vector<uint32_t> tids = CollectBoundFunctionTableIds(sel);
  EXPECT_EQ(tids, (std::vector<uint32_t>{7u, 10u, 42u}));

  // Verify `PruneColumnsInPlan` populates `LogicalTableFunc::projected_columns`
  // when a query projects a strict subset of a multi-column TVF's outputs.
  auto tf_node = std::make_unique<LogicalTableFunc>(
      gs_fn, std::vector<std::unique_ptr<BoundExpr>>{}, nullptr,
      std::vector<ColumnSchema>{
          ColumnSchema{"key", LogicalType{TypeId::TEXT}},
          ColumnSchema{"value", LogicalType{TypeId::INT8}},
      });
  const ColumnBinding key_binding = tf_node->bindings[0];
  std::vector<std::unique_ptr<BoundExpr>> proj_exprs;
  proj_exprs.push_back(std::make_unique<BoundColumnRefExpr>(
      key_binding, LogicalType{TypeId::TEXT}, "key"));
  LogicalProjection root_proj(
      std::move(proj_exprs),
      std::vector<ColumnSchema>{ColumnSchema{"key", LogicalType{TypeId::TEXT}}},
      std::move(tf_node));

  PruneColumnsInPlan(&root_proj);
  ASSERT_EQ(root_proj.children.size(), 1u);
  const auto& pruned_tf =
      static_cast<const LogicalTableFunc&>(*root_proj.children[0]);
  EXPECT_EQ(pruned_tf.projected_columns, (std::vector<uint8_t>{1u, 0u}));
}

TEST(FunctionRegistryTest,
     GraphBuiltinsVolatilityStrictnessAndTableDescriptors) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();

  // Scalar traversal functions must be STABLE (never constant-folded in RBO)
  // and non-strict (`label = NULL` matches all edges instead of yielding NULL).
  const ScalarFunction* deg = reg.LookupScalar("graph_degree");
  ASSERT_NE(deg, nullptr);
  EXPECT_EQ(deg->volatility, FunctionVolatility::STABLE);
  EXPECT_FALSE(deg->is_strict);
  EXPECT_EQ(deg->min_args, 2u);
  EXPECT_EQ(deg->max_args, 4u);

  const ScalarFunction* reach = reg.LookupScalar("graph_reachable");
  ASSERT_NE(reach, nullptr);
  EXPECT_EQ(reach->volatility, FunctionVolatility::STABLE);
  EXPECT_FALSE(reach->is_strict);
  EXPECT_EQ(reach->min_args, 3u);
  EXPECT_EQ(reach->max_args, 6u);

  const ScalarFunction* jacc = reg.LookupScalar("graph_jaccard");
  ASSERT_NE(jacc, nullptr);
  EXPECT_EQ(jacc->volatility, FunctionVolatility::STABLE);
  EXPECT_FALSE(jacc->is_strict);
  EXPECT_EQ(jacc->min_args, 3u);
  EXPECT_EQ(jacc->max_args, 5u);

  // All 7 graph TVFs (4 traversal + 3 analytics) registered with exact arity.
  const TableFunction* nb = reg.LookupTable("graph_neighbors");
  ASSERT_NE(nb, nullptr);
  EXPECT_EQ(nb->min_args, 2u);
  EXPECT_EQ(nb->max_args, 4u);

  const TableFunction* bfs = reg.LookupTable("graph_bfs");
  ASSERT_NE(bfs, nullptr);
  EXPECT_EQ(bfs->min_args, 3u);
  EXPECT_EQ(bfs->max_args, 5u);

  const TableFunction* sp = reg.LookupTable("graph_shortest_path");
  ASSERT_NE(sp, nullptr);
  EXPECT_EQ(sp->min_args, 3u);
  EXPECT_EQ(sp->max_args, 6u);

  const TableFunction* dijk = reg.LookupTable("graph_dijkstra");
  ASSERT_NE(dijk, nullptr);
  EXPECT_EQ(dijk->min_args, 3u);
  EXPECT_EQ(dijk->max_args, 6u);

  const TableFunction* pr = reg.LookupTable("graph_pagerank");
  ASSERT_NE(pr, nullptr);
  EXPECT_EQ(pr->min_args, 1u);
  EXPECT_EQ(pr->max_args, 5u);

  const TableFunction* wcc = reg.LookupTable("graph_wcc");
  ASSERT_NE(wcc, nullptr);
  EXPECT_EQ(wcc->min_args, 1u);
  EXPECT_EQ(wcc->max_args, 1u);

  const TableFunction* cn = reg.LookupTable("graph_common_neighbors");
  ASSERT_NE(cn, nullptr);
  EXPECT_EQ(cn->min_args, 3u);
  EXPECT_EQ(cn->max_args, 5u);
}
