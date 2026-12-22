// =============================================================================
// tests/unit/geometry_ops_functions_test.cpp — Stage 1B Spatial Ops Unit Tests
// =============================================================================
//
// Verifies all 19 Stage 1B scalar spatial functions (`src/function/builtins/
// geometry_ops.cpp`), the `st_extent` aggregate (`src/function/builtins/
// agg_geometry.cpp`), and `ExpressionState::prepared_geom_cache` ->
// `FunctionContext::prepared_geom_cache` wiring:
//   1. Registry metadata, `IMMUTABLE` volatility, `is_strict = true`,
//      `st_bbox_overlaps` `explain_name == "&&"`, overload rejection (`42883`),
//      string literal coercion, `$n` param inference, and numeric distance
//      coercion (`INT4`/`INT8`/`NUMERIC`/`FLOAT8`).
//   2. End-to-end SQL evaluation of all 11 spatial predicates and 4 distance
//      functions (including `EMPTY` and mixed-SRID `22023` checks).
//   3. Review Focus #3: SQL evaluation of `ST_Area`, `ST_Length`, `ST_Perimeter`,
//      and `ST_Centroid` on `Point`, `LineString`, `Polygon` with hole,
//      `GeometryCollection`, and `EMPTY`.
//   4. Stateful `ExpressionExecutor` vectorized evaluation across `FLAT`,
//      `CONSTANT`, and `DICTIONARY` sliced chunks, verifying
//      `PreparedGeometryCache` population and cross-chunk handle reuse for
//      `ST_Contains(const_poly, col)` and `ST_Within(col, const_poly)`.
//   5. Review Focus #4: `ST_Extent` direct lifecycle (`Init`/`Update`/
//      `UpdateBatch`/`Combine`/`CombineBatch`/`Serialize`/`Deserialize`/
//      `Finalize`) and SQL `GROUP BY` / `FILTER` evaluation.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "function/aggregate_function.hpp"
#include "function/function_context.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

struct GeomOpsTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit GeomOpsTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~GeomOpsTestEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  Result<std::vector<std::vector<Value>>> RunSql(
      std::string_view sql, const std::vector<LogicalType>& hints = {},
      const std::vector<Value>& params = {},
      std::vector<LogicalType>* out_param_types = nullptr) {
    auto stmts = Parser::Parse(sql);
    if (!stmts.ok()) {
      return stmts.status();
    }
    if (stmts.value().size() != 1u) {
      return Status::Error(SqlState::INTERNAL_ERROR, "expected 1 statement");
    }

    const ast::Statement& stmt = *stmts.value()[0];
    if (stmt.kind == ast::StmtKind::CREATE_TABLE) {
      auto bound = Binder::Bind(stmt, catalog->View());
      if (!bound.ok()) {
        return bound.status();
      }
      const auto& ct = static_cast<const BoundCreateTable&>(*bound.value());
      auto created = test_helpers::TestCreateTable(catalog.get(), txn_mgr.get(),
                                                   ct.request);
      if (!created.ok()) {
        return created.status();
      }
      return std::vector<std::vector<Value>>{};
    }

    std::vector<LogicalType> inferred;
    auto bound =
        Binder::BindWithParams(stmt, catalog->View(), hints, &inferred);
    if (!bound.ok()) {
      return bound.status();
    }
    if (out_param_types != nullptr) {
      *out_param_types = inferred;
    }

    auto logical = Planner::CreateLogicalPlan(*bound.value());
    if (!logical.ok()) {
      return logical.status();
    }
    OptimizerContext opt_ctx;
    opt_ctx.catalog = catalog->View();
    auto opt =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    if (!phys.ok()) {
      return phys.status();
    }

    auto txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
    ExecContext ctx;
    ctx.config.params = &params;

    auto exec_res =
        PipelineBuilder::BuildExecutor(*phys.value(), txn.get(), catalog.get(),
                                       /*collect_telemetry=*/false, &ctx);
    if (!exec_res.ok()) {
      txn->RollbackStatement();
      return exec_res.status();
    }

    Status st = exec_res.value()->Execute();
    if (!st.ok()) {
      txn->RollbackStatement();
      return st;
    }

    if (Status stmt_st = txn->CommitStatement(); !stmt_st.ok()) {
      txn->RollbackStatement();
      return stmt_st;
    }
    if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
      return commit_st;
    }
    return exec_res.value()->TakeResultRows();
  }

  Result<Value> EvalScalar(std::string_view expr_sql) {
    auto res = RunSql("SELECT " + std::string(expr_sql));
    if (!res.ok()) {
      return res.status();
    }
    if (res.value().size() != 1u || res.value()[0].size() != 1u) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "expected 1x1 scalar result");
    }
    return res.value()[0][0];
  }

  Result<std::string> ExplainSql(std::string_view sql) {
    auto stmts = Parser::Parse(sql);
    if (!stmts.ok()) {
      return stmts.status();
    }
    auto bound = Binder::Bind(*stmts.value()[0], catalog->View());
    if (!bound.ok()) {
      return bound.status();
    }
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    if (!logical.ok()) {
      return logical.status();
    }
    OptimizerContext opt_ctx;
    opt_ctx.catalog = catalog->View();
    auto opt =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), opt_ctx);
    auto phys = Planner::CreatePhysicalPlan(*opt, opt_ctx);
    if (!phys.ok()) {
      return phys.status();
    }
    return FormatExplainTree(*phys.value());
  }
};

struct ScopedStExtentState {
  AggregateExecSpec spec;
  uint8_t* mem = nullptr;
  size_t align = 8;

  explicit ScopedStExtentState(const AggregateFunction* fn)
      : spec{fn, false, {LogicalType::Geometry()}, LogicalType::Geometry(), 0},
        align(std::max(fn->state_align, alignof(std::max_align_t))) {
    mem = static_cast<uint8_t*>(
        ::operator new(fn->state_size, std::align_val_t{align}));
    fn->init(spec, mem);
  }

  ~ScopedStExtentState() {
    if (mem != nullptr) {
      if (spec.func != nullptr && spec.func->destroy != nullptr) {
        spec.func->destroy(spec, mem);
      }
      ::operator delete(mem, std::align_val_t{align});
    }
  }

  ScopedStExtentState(const ScopedStExtentState&) = delete;
  ScopedStExtentState& operator=(const ScopedStExtentState&) = delete;
};

std::string MustGeom(std::string_view wkt_or_ewkt) {
  auto res = geometry_codec::ParseText(wkt_or_ewkt);
  EXPECT_TRUE(res.ok()) << wkt_or_ewkt << ": " << res.status().message();
  return res.ok() ? std::move(res).value() : std::string{};
}

// =============================================================================
// 1. Registry Metadata, Strictness, Overloads, Parameters & Coercion
// =============================================================================

TEST(GeometryOpsFunctionsTest, RegistryMetadataStrictnessOverloadsAndParams) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();

  struct ExpectedScalarSpec {
    std::string_view name;
    std::string_view explain_name;
    size_t min_args;
    size_t max_args;
  };
  const ExpectedScalarSpec specs[] = {
      {"st_bbox_overlaps", "&&", 2, 2},
      {"st_intersects", "st_intersects", 2, 2},
      {"st_contains", "st_contains", 2, 2},
      {"st_within", "st_within", 2, 2},
      {"st_covers", "st_covers", 2, 2},
      {"st_coveredby", "st_coveredby", 2, 2},
      {"st_touches", "st_touches", 2, 2},
      {"st_crosses", "st_crosses", 2, 2},
      {"st_overlaps", "st_overlaps", 2, 2},
      {"st_equals", "st_equals", 2, 2},
      {"st_disjoint", "st_disjoint", 2, 2},
      {"st_distance", "st_distance", 2, 2},
      {"st_dwithin", "st_dwithin", 3, 3},
      {"st_distancesphere", "st_distancesphere", 2, 2},
      {"st_dwithinsphere", "st_dwithinsphere", 3, 3},
      {"st_area", "st_area", 1, 1},
      {"st_length", "st_length", 1, 1},
      {"st_perimeter", "st_perimeter", 1, 1},
      {"st_centroid", "st_centroid", 1, 1},
  };

  for (const ExpectedScalarSpec& s : specs) {
    const ScalarFunction* fn = reg.LookupScalar(s.name);
    ASSERT_NE(fn, nullptr) << s.name;
    EXPECT_EQ(fn->explain_name, s.explain_name) << s.name;
    EXPECT_EQ(fn->min_args, s.min_args) << s.name;
    EXPECT_EQ(fn->max_args, s.max_args) << s.name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::IMMUTABLE) << s.name;
    EXPECT_TRUE(IsConstantFoldable(fn->volatility)) << s.name;
    EXPECT_TRUE(fn->is_strict) << s.name;
    EXPECT_FALSE(fn->is_internal) << s.name;
  }

  const AggregateFunction* extent_fn = reg.LookupAggregate("st_extent");
  ASSERT_NE(extent_fn, nullptr);
  EXPECT_EQ(extent_fn->explain_name, "ST_EXTENT");
  EXPECT_EQ(extent_fn->min_args, 1u);
  EXPECT_EQ(extent_fn->max_args, 1u);
  EXPECT_FALSE(extent_fn->allow_star);
  EXPECT_FALSE(extent_fn->is_internal);
  EXPECT_EQ(extent_fn->state_size, 48u);
  EXPECT_EQ(extent_fn->state_align, 8u);
  EXPECT_EQ(extent_fn->dynamic_growth, AggDynamicGrowthKind::NONE);
  EXPECT_EQ(extent_fn->destroy, nullptr);
  EXPECT_EQ(extent_fn->dynamic_bytes, nullptr);
  EXPECT_NE(extent_fn->serialize, nullptr);
  EXPECT_NE(extent_fn->deserialize, nullptr);
  EXPECT_NE(extent_fn->update_batch, nullptr);
  EXPECT_NE(extent_fn->combine_batch, nullptr);

  GeomOpsTestEnv env("rocksql_geom_ops_meta_test");

  // Strict NULL propagation across all 19 scalar functions and ST_Extent.
  for (const char* null_expr : {
           "ST_BBox_Overlaps(NULL, 'POINT(0 0)')",
           "ST_BBox_Overlaps('POINT(0 0)', NULL)",
           "ST_Intersects(NULL, 'POINT(0 0)')",
           "ST_Intersects('POINT(0 0)', NULL)",
           "ST_Contains(NULL, 'POINT(0 0)')",
           "ST_Contains('POINT(0 0)', NULL)",
           "ST_Within(NULL, 'POINT(0 0)')",
           "ST_Within('POINT(0 0)', NULL)",
           "ST_Covers(NULL, 'POINT(0 0)')",
           "ST_Covers('POINT(0 0)', NULL)",
           "ST_CoveredBy(NULL, 'POINT(0 0)')",
           "ST_CoveredBy('POINT(0 0)', NULL)",
           "ST_Touches(NULL, 'POINT(0 0)')",
           "ST_Touches('POINT(0 0)', NULL)",
           "ST_Crosses(NULL, 'POINT(0 0)')",
           "ST_Crosses('POINT(0 0)', NULL)",
           "ST_Overlaps(NULL, 'POINT(0 0)')",
           "ST_Overlaps('POINT(0 0)', NULL)",
           "ST_Equals(NULL, 'POINT(0 0)')",
           "ST_Equals('POINT(0 0)', NULL)",
           "ST_Disjoint(NULL, 'POINT(0 0)')",
           "ST_Disjoint('POINT(0 0)', NULL)",
           "ST_Distance(NULL, 'POINT(0 0)')",
           "ST_Distance('POINT(0 0)', NULL)",
           "ST_DWithin(NULL, 'POINT(0 0)', 1.0)",
           "ST_DWithin('POINT(0 0)', NULL, 1.0)",
           "ST_DWithin('POINT(0 0)', 'POINT(0 0)', NULL)",
           "ST_DistanceSphere(NULL, 'POINT(0 0)')",
           "ST_DistanceSphere('POINT(0 0)', NULL)",
           "ST_DWithinSphere(NULL, 'POINT(0 0)', 100.0)",
           "ST_DWithinSphere('POINT(0 0)', NULL, 100.0)",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(0 0)', NULL)",
           "ST_Area(NULL)",
           "ST_Length(NULL)",
           "ST_Perimeter(NULL)",
           "ST_Centroid(NULL)",
           "ST_Extent(NULL)",
       }) {
    auto r = env.EvalScalar(null_expr);
    ASSERT_TRUE(r.ok()) << null_expr << ": " << r.status().message();
    EXPECT_TRUE(r.value().IsNull()) << null_expr;
  }

  // Create table to verify plain TEXT columns fail with 42883 while literals
  // and GEOMETRY columns bind cleanly.
  ASSERT_TRUE(
      env.RunSql("CREATE TABLE ops_tbl ("
                 "  id INT PRIMARY KEY,"
                 "  txt TEXT,"
                 "  flag BOOLEAN,"
                 "  g GEOMETRY,"
                 "  c GEOMETRY GENERATED ALWAYS AS (ST_Centroid(g)) STORED"
                 ")")
          .ok());

  for (const char* bad_bind_sql : {
           "SELECT ST_BBox_Overlaps(txt, g) FROM ops_tbl",
           "SELECT ST_BBox_Overlaps(g, txt) FROM ops_tbl",
           "SELECT ST_Intersects(txt, g) FROM ops_tbl",
           "SELECT ST_Contains(g, txt) FROM ops_tbl",
           "SELECT ST_Within(txt, g) FROM ops_tbl",
           "SELECT ST_Covers(g, txt) FROM ops_tbl",
           "SELECT ST_CoveredBy(txt, g) FROM ops_tbl",
           "SELECT ST_Touches(g, txt) FROM ops_tbl",
           "SELECT ST_Crosses(txt, g) FROM ops_tbl",
           "SELECT ST_Overlaps(g, txt) FROM ops_tbl",
           "SELECT ST_Equals(txt, g) FROM ops_tbl",
           "SELECT ST_Disjoint(g, txt) FROM ops_tbl",
           "SELECT ST_Distance(txt, g) FROM ops_tbl",
           "SELECT ST_DWithin(txt, g, 1.0) FROM ops_tbl",
           "SELECT ST_DWithin(g, txt, 1.0) FROM ops_tbl",
           "SELECT ST_DWithin(g, g, txt) FROM ops_tbl",
           "SELECT ST_DWithin(g, g, flag) FROM ops_tbl",
           "SELECT ST_DistanceSphere(txt, g) FROM ops_tbl",
           "SELECT ST_DWithinSphere(txt, g, 10.0) FROM ops_tbl",
           "SELECT ST_DWithinSphere(g, g, txt) FROM ops_tbl",
           "SELECT ST_Area(txt) FROM ops_tbl",
           "SELECT ST_Length(txt) FROM ops_tbl",
           "SELECT ST_Perimeter(txt) FROM ops_tbl",
           "SELECT ST_Centroid(txt) FROM ops_tbl",
           "SELECT ST_Extent(txt) FROM ops_tbl",
           "SELECT ST_Extent(*) FROM ops_tbl",
           "SELECT ST_Intersects(g) FROM ops_tbl",
           "SELECT ST_DWithin(g, g) FROM ops_tbl",
           "SELECT ST_Area()",
       }) {
    auto stmts = Parser::Parse(bad_bind_sql).value();
    auto b = Binder::Bind(*stmts[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << bad_bind_sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
        << bad_bind_sql;
  }

  // `explain_name = "&&"` and `ST_EXTENT` surface in EXPLAIN on table column
  // (non-constant) invocations.
  {
    auto exp_bbox =
        env.ExplainSql("SELECT ST_BBox_Overlaps(g, 'POINT(1 2)') FROM ops_tbl");
    ASSERT_TRUE(exp_bbox.ok()) << exp_bbox.status().message();
    EXPECT_NE(exp_bbox.value().find("&&("), std::string::npos)
        << exp_bbox.value();

    auto exp_ext = env.ExplainSql("SELECT ST_Extent(g) FROM ops_tbl");
    ASSERT_TRUE(exp_ext.ok()) << exp_ext.status().message();
    EXPECT_NE(exp_ext.value().find("ST_EXTENT("), std::string::npos)
        << exp_ext.value();
  }

  // Numeric distance coercion (INT4, INT8, NUMERIC, FLOAT8, numeric literal)
  // for ST_DWithin and ST_DWithinSphere.
  for (const char* expr : {
           "ST_DWithin('POINT(0 0)', 'POINT(3 4)', 5::int4)",
           "ST_DWithin('POINT(0 0)', 'POINT(3 4)', 5::int8)",
           "ST_DWithin('POINT(0 0)', 'POINT(3 4)', 5.0::numeric(10, 2))",
           "ST_DWithin('POINT(0 0)', 'POINT(3 4)', 5.0::float8)",
           "ST_DWithin('POINT(0 0)', 'POINT(3 4)', '5.0')",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(0.001 0)', 200::int4)",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(0.001 0)', 200::int8)",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(0.001 0)', 200.5::numeric)",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(0.001 0)', 200.5::float8)",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(0.001 0)', '200.5')",
       }) {
    auto r = env.EvalScalar(expr);
    ASSERT_TRUE(r.ok()) << expr << ": " << r.status().message();
    EXPECT_TRUE(r.value().GetBool()) << expr;
  }

  // `$n` parameter type inference across binary, ternary, unary, and extent.
  const std::string p_a = MustGeom("POINT(0 0)");
  const std::string p_b = MustGeom("POINT(3 4)");
  const std::string poly = MustGeom("POLYGON((0 0, 5 0, 5 5, 0 5, 0 0))");
  {
    std::vector<LogicalType> inferred;
    auto r = env.RunSql("SELECT ST_Contains($1, $2), ST_Distance($1, $2)", {},
                        {Value::MakeGeometry(poly), Value::MakeGeometry(p_b)},
                        &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 2u);
    EXPECT_EQ(inferred[0], LogicalType::Geometry());
    EXPECT_EQ(inferred[1], LogicalType::Geometry());
    EXPECT_TRUE(r.value()[0][0].GetBool());
    EXPECT_DOUBLE_EQ(r.value()[0][1].GetFloat8(), 0.0);
  }
  {
    std::vector<LogicalType> inferred;
    auto r = env.RunSql(
        "SELECT ST_DWithin($1, $2, $3), ST_DWithinSphere($1, $2, $4)", {},
        {Value::MakeGeometry(p_a), Value::MakeGeometry(p_b),
         Value::MakeFloat8(5.0), Value::MakeFloat8(600000.0)},
        &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 4u);
    EXPECT_EQ(inferred[0], LogicalType::Geometry());
    EXPECT_EQ(inferred[1], LogicalType::Geometry());
    EXPECT_EQ(inferred[2], LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(inferred[3], LogicalType{TypeId::FLOAT8});
    EXPECT_TRUE(r.value()[0][0].GetBool());
    EXPECT_TRUE(r.value()[0][1].GetBool());
  }
  {
    std::vector<LogicalType> inferred;
    auto r = env.RunSql(
        "SELECT ST_Area($1), ST_AsText(ST_Centroid($1)), "
        "ST_AsText(ST_Extent($1))",
        {}, {Value::MakeGeometry(poly)}, &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 1u);
    EXPECT_EQ(inferred[0], LogicalType::Geometry());
    EXPECT_DOUBLE_EQ(r.value()[0][0].GetFloat8(), 25.0);
    EXPECT_EQ(r.value()[0][1].GetText(), "POINT (2.5 2.5)");
    EXPECT_EQ(r.value()[0][2].GetText(), "POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0))");
  }
}

// =============================================================================
// 2. End-to-End SQL Predicates, Distance, Spherical & Error Semantics
// =============================================================================

TEST(GeometryOpsFunctionsTest, SqlPredicatesDistanceAndSphericalEvaluation) {
  GeomOpsTestEnv env("rocksql_geom_ops_sql_test");

  // All 11 binary predicates on concrete geometries + bare string literals.
  EXPECT_TRUE(
      env.EvalScalar("ST_BBox_Overlaps('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))', "
                     "'POLYGON((2 2, 6 2, 6 6, 2 6, 2 2))')")
          .value()
          .GetBool());
  EXPECT_FALSE(
      env.EvalScalar("ST_BBox_Overlaps('POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))', "
                     "'POINT EMPTY')")
          .value()
          .GetBool());

  EXPECT_TRUE(
      env.EvalScalar("ST_Intersects('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))', "
                     "'POINT(2 2)')")
          .value()
          .GetBool());
  EXPECT_TRUE(
      env.EvalScalar("ST_Contains('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))', "
                     "'POINT(2 2)')")
          .value()
          .GetBool());
  EXPECT_FALSE(
      env.EvalScalar("ST_Contains('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))', "
                     "'POINT(0 2)')")
          .value()
          .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_Covers('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))', "
                             "'POINT(0 2)')")
                  .value()
                  .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_Within('POINT(2 2)', "
                             "'POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))')")
                  .value()
                  .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_CoveredBy('POINT(0 2)', "
                             "'POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))')")
                  .value()
                  .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_Touches('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))', "
                             "'POINT(0 2)')")
                  .value()
                  .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_Crosses('LINESTRING(0 0, 2 2)', "
                             "'LINESTRING(0 2, 2 0)')")
                  .value()
                  .GetBool());
  EXPECT_TRUE(
      env.EvalScalar("ST_Overlaps('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))', "
                     "'POLYGON((1 1, 3 1, 3 3, 1 3, 1 1))')")
          .value()
          .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_Equals('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))', "
                             "'POLYGON((2 2, 0 2, 0 0, 2 0, 2 2))')")
                  .value()
                  .GetBool());
  EXPECT_TRUE(env.EvalScalar("ST_Disjoint('POINT(10 10)', "
                             "'POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))')")
                  .value()
                  .GetBool());

  // Euclidean distance & proximity (including EMPTY -> NULL / false).
  EXPECT_DOUBLE_EQ(env.EvalScalar("ST_Distance('POINT(0 0)', 'POINT(3 4)')")
                       .value()
                       .GetFloat8(),
                   5.0);
  EXPECT_TRUE(env.EvalScalar("ST_Distance('POINT EMPTY', 'POINT(3 4)')")
                  .value()
                  .IsNull());
  EXPECT_TRUE(env.EvalScalar("ST_DWithin('POINT(0 0)', 'POINT(3 4)', 5.0)")
                  .value()
                  .GetBool());
  EXPECT_FALSE(env.EvalScalar("ST_DWithin('POINT(0 0)', 'POINT(3 4)', 4.99)")
                   .value()
                   .GetBool());
  EXPECT_FALSE(env.EvalScalar("ST_DWithin('POINT(0 0)', 'POINT(0 0)', -1.0)")
                   .value()
                   .GetBool());
  EXPECT_FALSE(env.EvalScalar("ST_DWithin('POINT EMPTY', 'POINT(0 0)', 100.0)")
                   .value()
                   .GetBool());

  // Spherical WGS84 distance & proximity (Beijing -> Shanghai ~1067 km).
  auto sph_dist = env.EvalScalar(
      "ST_DistanceSphere('SRID=4326;POINT(116.4074 39.9042)', "
      "'SRID=4326;POINT(121.4737 31.2304)')");
  ASSERT_TRUE(sph_dist.ok()) << sph_dist.status().message();
  EXPECT_NEAR(sph_dist.value().GetFloat8(), 1067000.0, 5000.0);

  EXPECT_TRUE(env.EvalScalar("ST_DistanceSphere('SRID=4326;POINT EMPTY', "
                             "'SRID=4326;POINT(116.4 39.9)')")
                  .value()
                  .IsNull());
  EXPECT_TRUE(
      env.EvalScalar("ST_DWithinSphere('SRID=4326;POINT(116.4074 39.9042)', "
                     "'SRID=4326;POINT(121.4737 31.2304)', 1100000)")
          .value()
          .GetBool());
  EXPECT_FALSE(
      env.EvalScalar("ST_DWithinSphere('SRID=4326;POINT(116.4074 39.9042)', "
                     "'SRID=4326;POINT(121.4737 31.2304)', 1000000)")
          .value()
          .GetBool());

  // Mixed SRID, NaN distance, non-geographic SRID, and out-of-range coords -> 22023.
  for (const char* err_expr : {
           "ST_Intersects('SRID=4326;POINT(0 0)', 'SRID=3857;POINT(0 0)')",
           "ST_BBox_Overlaps('SRID=4326;POINT(0 0)', 'SRID=3857;POINT EMPTY')",
           "ST_Distance('SRID=4326;POINT(0 0)', 'SRID=3857;POINT(0 0)')",
           "ST_DWithin('POINT(0 0)', 'POINT(1 1)', 'NaN'::float8)",
           "ST_DistanceSphere('SRID=3857;POINT(0 0)', 'SRID=3857;POINT(1 1)')",
           "ST_DistanceSphere('POINT(181 0)', 'POINT(0 0)')",
           "ST_DWithinSphere('POINT(0 91)', 'POINT(0 0)', 1000.0)",
           "ST_DWithinSphere('POINT(0 0)', 'POINT(1 1)', 'NaN'::float8)",
       }) {
    auto err = env.EvalScalar(err_expr);
    ASSERT_FALSE(err.ok()) << err_expr;
    EXPECT_EQ(err.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << err_expr;
  }
}

// =============================================================================
// 3. Review Focus #3: ST_Area, ST_Length, ST_Perimeter, ST_Centroid SQL Matrix
// =============================================================================

TEST(GeometryOpsFunctionsTest, ReviewFocus3MeasurementsAndCentroidSql) {
  GeomOpsTestEnv env("rocksql_geom_ops_focus3_test");

  ASSERT_TRUE(env.RunSql("CREATE TABLE shapes ("
                         "  id INT PRIMARY KEY,"
                         "  label TEXT,"
                         "  g GEOMETRY"
                         ")")
                  .ok());

  ASSERT_TRUE(
      env.RunSql(
             "INSERT INTO shapes VALUES "
             "(1, 'point', 'SRID=4326;POINT(3 4)'), "
             "(2, 'line', 'SRID=4326;LINESTRING(0 0, 3 4)'), "
             "(3, 'poly_hole', 'SRID=4326;POLYGON((0 0, 10 0, 10 10, 0 10, 0 "
             "0), "
             "  (2 2, 2 4, 4 4, 4 2, 2 2))'), "
             "(4, 'collection', 'SRID=3857;GEOMETRYCOLLECTION(POINT(1 1), "
             "  LINESTRING(0 0, 0 5), POLYGON((0 0, 4 0, 4 3, 0 3, 0 0)))'), "
             "(5, 'empty_pt', 'SRID=4326;POINT EMPTY'), "
             "(6, 'empty_poly', 'SRID=4326;POLYGON EMPTY'), "
             "(7, 'empty_gc', 'GEOMETRYCOLLECTION EMPTY')")
          .ok());

  auto rows = env.RunSql(
      "SELECT id, ST_Area(g), ST_Length(g), ST_Perimeter(g), "
      "       ST_AsEWKT(ST_Centroid(g)), ST_X(ST_Centroid(g)), "
      "       ST_Y(ST_Centroid(g)), ST_SRID(ST_Centroid(g)), "
      "       ST_IsEmpty(ST_Centroid(g)) "
      "FROM shapes ORDER BY id");
  ASSERT_TRUE(rows.ok()) << rows.status().message();
  ASSERT_EQ(rows.value().size(), 7u);

  // 1. Point
  EXPECT_DOUBLE_EQ(rows.value()[0][1].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(rows.value()[0][2].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(rows.value()[0][3].GetFloat8(), 0.0);
  EXPECT_EQ(rows.value()[0][4].GetText(), "SRID=4326;POINT (3 4)");
  EXPECT_DOUBLE_EQ(rows.value()[0][5].GetFloat8(), 3.0);
  EXPECT_DOUBLE_EQ(rows.value()[0][6].GetFloat8(), 4.0);
  EXPECT_EQ(rows.value()[0][7].GetInt4(), 4326);
  EXPECT_FALSE(rows.value()[0][8].GetBool());

  // 2. LineString(0 0, 3 4)
  EXPECT_DOUBLE_EQ(rows.value()[1][1].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(rows.value()[1][2].GetFloat8(), 5.0);
  EXPECT_DOUBLE_EQ(rows.value()[1][3].GetFloat8(), 0.0);
  EXPECT_EQ(rows.value()[1][4].GetText(), "SRID=4326;POINT (1.5 2)");
  EXPECT_DOUBLE_EQ(rows.value()[1][5].GetFloat8(), 1.5);
  EXPECT_DOUBLE_EQ(rows.value()[1][6].GetFloat8(), 2.0);
  EXPECT_EQ(rows.value()[1][7].GetInt4(), 4326);
  EXPECT_FALSE(rows.value()[1][8].GetBool());

  // 3. Polygon with hole: area = 100 - 4 = 96, perimeter = 40 + 8 = 48,
  //    centroid = ((500 - 12)/96, (500 - 12)/96) = (61/12, 61/12).
  EXPECT_DOUBLE_EQ(rows.value()[2][1].GetFloat8(), 96.0);
  EXPECT_DOUBLE_EQ(rows.value()[2][2].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(rows.value()[2][3].GetFloat8(), 48.0);
  EXPECT_NEAR(rows.value()[2][5].GetFloat8(), 61.0 / 12.0, 1e-12);
  EXPECT_NEAR(rows.value()[2][6].GetFloat8(), 61.0 / 12.0, 1e-12);
  EXPECT_EQ(rows.value()[2][7].GetInt4(), 4326);
  EXPECT_FALSE(rows.value()[2][8].GetBool());

  // 4. GeometryCollection(Point(1 1), Line(0 0, 0 5), Polygon 4x3)
  EXPECT_DOUBLE_EQ(rows.value()[3][1].GetFloat8(), 12.0);
  EXPECT_DOUBLE_EQ(rows.value()[3][2].GetFloat8(), 5.0);
  EXPECT_DOUBLE_EQ(rows.value()[3][3].GetFloat8(), 14.0);
  EXPECT_EQ(rows.value()[3][4].GetText(), "SRID=3857;POINT (2 1.5)");
  EXPECT_EQ(rows.value()[3][7].GetInt4(), 3857);
  EXPECT_FALSE(rows.value()[3][8].GetBool());

  // 5..7. EMPTY inputs across Point, Polygon, and GeometryCollection
  for (size_t idx : {4u, 5u, 6u}) {
    EXPECT_DOUBLE_EQ(rows.value()[idx][1].GetFloat8(), 0.0) << idx;
    EXPECT_DOUBLE_EQ(rows.value()[idx][2].GetFloat8(), 0.0) << idx;
    EXPECT_DOUBLE_EQ(rows.value()[idx][3].GetFloat8(), 0.0) << idx;
    EXPECT_TRUE(rows.value()[idx][8].GetBool()) << idx;
  }
  EXPECT_EQ(rows.value()[4][4].GetText(), "SRID=4326;POINT EMPTY");
  EXPECT_EQ(rows.value()[5][4].GetText(), "SRID=4326;POINT EMPTY");
  EXPECT_EQ(rows.value()[6][4].GetText(), "POINT EMPTY");
}

// =============================================================================
// 4. Vectorized Evaluation (FLAT/CONSTANT/DICTIONARY) & PreparedGeometryCache
// =============================================================================

TEST(GeometryOpsFunctionsTest, StatefulExecutorPreparedCacheAndVectorLayouts) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();
  const ScalarFunction* st_contains = reg.LookupScalar("st_contains");
  const ScalarFunction* st_within = reg.LookupScalar("st_within");
  const ScalarFunction* st_dwithin = reg.LookupScalar("st_dwithin");
  const ScalarFunction* st_area = reg.LookupScalar("st_area");
  ASSERT_NE(st_contains, nullptr);
  ASSERT_NE(st_within, nullptr);
  ASSERT_NE(st_dwithin, nullptr);
  ASSERT_NE(st_area, nullptr);

  const LogicalType geom_t = LogicalType::Geometry();
  const LogicalType bool_t{TypeId::BOOLEAN};
  const LogicalType f8_t{TypeId::FLOAT8};

  const std::string poly_a = MustGeom(
      "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 4, 4 4, 4 2, 2 2))");
  const std::string poly_b = MustGeom("POLYGON((0 0, 5 0, 5 5, 0 5, 0 0))");
  const std::string pt_inside = MustGeom("POINT(6 6)");
  const std::string pt_hole = MustGeom("POINT(3 3)");
  const std::string pt_outside = MustGeom("POINT(12 12)");
  const std::string pt_empty = MustGeom("POINT EMPTY");

  // 1. Spy wrapper on ExpressionExecutor::EvaluateExpression verifies
  //    ExpressionState::prepared_geom_cache is wired via FunctionContext,
  //    populated on constant complex polygon argument (slot 0 for ST_Contains,
  //    slot 1 for ST_Within), skipped for POINT/EMPTY, and reused across chunks.
  struct SpyCapture {
    const ScalarFunction* target = nullptr;
    const geometry_geos::PreparedGeometryCache* cache_ptr = nullptr;
    const void* slot0_handle = nullptr;
    const void* slot1_handle = nullptr;
    uint32_t slot0_hits = 0;
    uint32_t slot1_hits = 0;
  };
  static SpyCapture* g_active_spy = nullptr;

  auto spy_eval = [](const LogicalType& ret, const std::vector<Vector>& args,
                     bool all_const, size_t count, Vector* out,
                     const FunctionContext* ctx) -> Status {
    Status st =
        g_active_spy->target->eval(ret, args, all_const, count, out, ctx);
    g_active_spy->cache_ptr = ctx ? ctx->prepared_geom_cache : nullptr;
    if (g_active_spy->cache_ptr != nullptr) {
      g_active_spy->slot0_handle =
          g_active_spy->cache_ptr->slots[0].prepared.get();
      g_active_spy->slot1_handle =
          g_active_spy->cache_ptr->slots[1].prepared.get();
      g_active_spy->slot0_hits =
          g_active_spy->cache_ptr->slots[0].consecutive_hits;
      g_active_spy->slot1_hits =
          g_active_spy->cache_ptr->slots[1].consecutive_hits;
    }
    return st;
  };

  // 1A. ST_Contains(const_poly, col) across Chunk 1 (FLAT) & Chunk 2 (DICTIONARY).
  {
    SpyCapture spy;
    spy.target = st_contains;
    g_active_spy = &spy;

    ScalarFunction spy_fn = *st_contains;
    spy_fn.eval = spy_eval;

    std::vector<std::unique_ptr<PhysicalExpr>> args;
    args.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeGeometry(poly_a)));
    args.push_back(std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "pt"));
    PhysicalScalarFuncExpr call(&spy_fn, bool_t, std::move(args));

    ExpressionExecutor exec(call);
    const std::vector<LogicalType> schema = {geom_t};

    // Chunk 1: FLAT column with inside, hole, outside, NULL, EMPTY.
    DataChunk chunk1;
    chunk1.Initialize(schema, 5);
    chunk1.data(0).SetGeometryBytes(0, pt_inside);
    chunk1.data(0).SetGeometryBytes(1, pt_hole);
    chunk1.data(0).SetGeometryBytes(2, pt_outside);
    chunk1.data(0).SetNull(3);
    chunk1.data(0).SetGeometryBytes(4, pt_empty);
    chunk1.SetCardinality(5);

    Vector out1(bool_t, 5);
    ASSERT_TRUE(exec.EvaluateExpression(chunk1, &out1).ok());
    ASSERT_NE(spy.cache_ptr, nullptr);
    ASSERT_NE(spy.slot0_handle, nullptr);
    EXPECT_EQ(spy.slot0_hits, 1u);
    EXPECT_EQ(spy.slot1_handle, nullptr);  // POINT / EMPTY skipped!

    EXPECT_TRUE(out1.GetBool(0));
    EXPECT_FALSE(out1.GetBool(1));
    EXPECT_FALSE(out1.GetBool(2));
    EXPECT_TRUE(out1.IsNull(3));
    EXPECT_FALSE(out1.GetBool(4));

    const void* first_handle = spy.slot0_handle;

    // Chunk 2: DICTIONARY sliced chunk reuses exact same PreparedGeometryHandle!
    DataChunk chunk2;
    chunk2.Initialize(schema, 4);
    chunk2.data(0).SetGeometryBytes(0, pt_outside);
    chunk2.data(0).SetGeometryBytes(1, pt_inside);
    chunk2.data(0).SetNull(2);
    chunk2.data(0).SetGeometryBytes(3, pt_hole);
    const SelectionVector sel{{1, 2, 0, 3}};
    chunk2.Slice(sel, 4);
    ASSERT_EQ(chunk2.data(0).vector_type(), VectorType::DICTIONARY);

    Vector out2(bool_t, 4);
    ASSERT_TRUE(exec.EvaluateExpression(chunk2, &out2).ok());
    EXPECT_EQ(spy.slot0_handle, first_handle);
    EXPECT_EQ(spy.slot0_hits, 2u);
    EXPECT_EQ(spy.slot1_handle, nullptr);

    EXPECT_TRUE(out2.GetBool(0));
    EXPECT_TRUE(out2.IsNull(1));
    EXPECT_FALSE(out2.GetBool(2));
    EXPECT_FALSE(out2.GetBool(3));
    g_active_spy = nullptr;
  }

  // 1B. ST_Within(col, const_poly) populates slot 1 across multiple chunks.
  {
    SpyCapture spy;
    spy.target = st_within;
    g_active_spy = &spy;

    ScalarFunction spy_fn = *st_within;
    spy_fn.eval = spy_eval;

    std::vector<std::unique_ptr<PhysicalExpr>> args;
    args.push_back(std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "pt"));
    args.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeGeometry(poly_a)));
    PhysicalScalarFuncExpr call(&spy_fn, bool_t, std::move(args));

    ExpressionExecutor exec(call);
    const std::vector<LogicalType> schema = {geom_t};

    DataChunk chunk1;
    chunk1.Initialize(schema, 3);
    chunk1.data(0).SetGeometryBytes(0, pt_inside);
    chunk1.data(0).SetGeometryBytes(1, pt_hole);
    chunk1.data(0).SetNull(2);
    chunk1.SetCardinality(3);

    Vector out1(bool_t, 3);
    ASSERT_TRUE(exec.EvaluateExpression(chunk1, &out1).ok());
    ASSERT_NE(spy.slot1_handle, nullptr);
    EXPECT_EQ(spy.slot0_handle, nullptr);
    EXPECT_EQ(spy.slot1_hits, 1u);
    EXPECT_TRUE(out1.GetBool(0));
    EXPECT_FALSE(out1.GetBool(1));
    EXPECT_TRUE(out1.IsNull(2));

    const void* first_handle = spy.slot1_handle;

    DataChunk chunk2;
    chunk2.Initialize(schema, 2);
    chunk2.data(0).SetGeometryBytes(0, pt_outside);
    chunk2.data(0).SetGeometryBytes(1, pt_inside);
    chunk2.SetCardinality(2);

    Vector out2(bool_t, 2);
    ASSERT_TRUE(exec.EvaluateExpression(chunk2, &out2).ok());
    EXPECT_EQ(spy.slot1_handle, first_handle);
    EXPECT_EQ(spy.slot1_hits, 2u);
    EXPECT_FALSE(out2.GetBool(0));
    EXPECT_TRUE(out2.GetBool(1));
    g_active_spy = nullptr;
  }

  // 1C. Non-constant repeating complex polygons prepare on 2nd consecutive hit,
  //     while constant POINT / EMPTY never populate PreparedGeometryCache.
  {
    SpyCapture spy;
    spy.target = st_contains;
    g_active_spy = &spy;

    ScalarFunction spy_fn = *st_contains;
    spy_fn.eval = spy_eval;

    std::vector<std::unique_ptr<PhysicalExpr>> args_flat;
    args_flat.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "poly_col"));
    args_flat.push_back(
        std::make_unique<PhysicalColumnRefExpr>(1, geom_t, "pt_col"));
    PhysicalScalarFuncExpr call_flat(&spy_fn, bool_t, std::move(args_flat));

    ExpressionExecutor exec_flat(call_flat);
    const std::vector<LogicalType> pair_schema = {geom_t, geom_t};
    DataChunk flat_chunk;
    flat_chunk.Initialize(pair_schema, 3);
    flat_chunk.data(0).SetGeometryBytes(0, poly_a);
    flat_chunk.data(0).SetGeometryBytes(1, poly_a);
    flat_chunk.data(0).SetGeometryBytes(2, poly_b);
    flat_chunk.data(1).SetGeometryBytes(0, pt_inside);
    flat_chunk.data(1).SetGeometryBytes(1, pt_hole);
    flat_chunk.data(1).SetGeometryBytes(2, pt_inside);
    flat_chunk.SetCardinality(3);

    Vector out(bool_t, 3);
    ASSERT_TRUE(exec_flat.EvaluateExpression(flat_chunk, &out).ok());
    EXPECT_TRUE(out.GetBool(0));
    EXPECT_FALSE(out.GetBool(1));
    EXPECT_FALSE(out.GetBool(2));
    // Row 2 switched to poly_b -> consecutive_hits reset to 1, handle dropped.
    EXPECT_EQ(spy.slot0_handle, nullptr);
    EXPECT_EQ(spy.slot0_hits, 1u);

    // Repeating poly_b once more in a second chunk triggers preparation!
    DataChunk flat_chunk2;
    flat_chunk2.Initialize(pair_schema, 1);
    flat_chunk2.data(0).SetGeometryBytes(0, poly_b);
    flat_chunk2.data(1).SetGeometryBytes(0, pt_hole);
    flat_chunk2.SetCardinality(1);
    Vector out2(bool_t, 1);
    ASSERT_TRUE(exec_flat.EvaluateExpression(flat_chunk2, &out2).ok());
    EXPECT_TRUE(out2.GetBool(0));
    EXPECT_NE(spy.slot0_handle, nullptr);
    EXPECT_EQ(spy.slot0_hits, 2u);

    // Constant POINT and constant EMPTY operands skip preparation completely.
    std::vector<std::unique_ptr<PhysicalExpr>> args_pt;
    args_pt.push_back(
        std::make_unique<PhysicalConstantExpr>(Value::MakeGeometry(pt_inside)));
    args_pt.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "pt_col"));
    PhysicalScalarFuncExpr call_pt(&spy_fn, bool_t, std::move(args_pt));
    ExpressionExecutor exec_pt(call_pt);
    const std::vector<LogicalType> single_schema = {geom_t};
    DataChunk pt_chunk;
    pt_chunk.Initialize(single_schema, 2);
    pt_chunk.data(0).SetGeometryBytes(0, pt_inside);
    pt_chunk.data(0).SetGeometryBytes(1, pt_empty);
    pt_chunk.SetCardinality(2);
    Vector out_pt(bool_t, 2);
    ASSERT_TRUE(exec_pt.EvaluateExpression(pt_chunk, &out_pt).ok());
    EXPECT_EQ(spy.slot0_handle, nullptr);
    EXPECT_EQ(spy.slot1_handle, nullptr);
    EXPECT_TRUE(out_pt.GetBool(0));
    EXPECT_FALSE(out_pt.GetBool(1));
    g_active_spy = nullptr;
  }

  // 2. all_const == true emits VectorType::CONSTANT across unary, binary,
  //    ternary functions (non-NULL, NULL, and EMPTY).
  {
    const std::vector<LogicalType> const_schema = {geom_t, geom_t, f8_t};
    DataChunk const_chunk;
    const_chunk.Initialize(const_schema, 4);
    const_chunk.data(0).SetConstant(Value::MakeGeometry(poly_a));
    const_chunk.data(1).SetConstant(Value::MakeGeometry(pt_inside));
    const_chunk.data(2).SetConstant(Value::MakeFloat8(1.0));
    const_chunk.SetCardinality(4);

    std::vector<std::unique_ptr<PhysicalExpr>> c_args;
    c_args.push_back(std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "a"));
    c_args.push_back(std::make_unique<PhysicalColumnRefExpr>(1, geom_t, "b"));
    PhysicalScalarFuncExpr c_call(st_contains, bool_t, std::move(c_args));
    Vector out_const(bool_t, 4);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(c_call, const_chunk, &out_const).ok());
    EXPECT_EQ(out_const.vector_type(), VectorType::CONSTANT);
    EXPECT_TRUE(out_const.GetBool(0));
    EXPECT_TRUE(out_const.GetBool(3));

    std::vector<std::unique_ptr<PhysicalExpr>> dw_args;
    dw_args.push_back(std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "a"));
    dw_args.push_back(std::make_unique<PhysicalColumnRefExpr>(1, geom_t, "b"));
    dw_args.push_back(std::make_unique<PhysicalColumnRefExpr>(2, f8_t, "d"));
    PhysicalScalarFuncExpr dw_call(st_dwithin, bool_t, std::move(dw_args));
    Vector out_dw(bool_t, 4);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(dw_call, const_chunk, &out_dw).ok());
    EXPECT_EQ(out_dw.vector_type(), VectorType::CONSTANT);
    EXPECT_TRUE(out_dw.GetBool(0));

    std::vector<std::unique_ptr<PhysicalExpr>> area_args;
    area_args.push_back(
        std::make_unique<PhysicalColumnRefExpr>(0, geom_t, "a"));
    PhysicalScalarFuncExpr area_call(st_area, f8_t, std::move(area_args));
    Vector out_area(f8_t, 4);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(area_call, const_chunk, &out_area).ok());
    EXPECT_EQ(out_area.vector_type(), VectorType::CONSTANT);
    EXPECT_DOUBLE_EQ(out_area.GetFloat8(0), 96.0);

    const_chunk.data(1).SetConstant(Value::Null(geom_t));
    Vector out_null(bool_t, 4);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(c_call, const_chunk, &out_null).ok());
    EXPECT_EQ(out_null.vector_type(), VectorType::CONSTANT);
    EXPECT_TRUE(out_null.IsNull(0));
  }
}

// =============================================================================
// 5. Review Focus #4: ST_Extent Direct Aggregate Lifecycle & SQL Evaluation
// =============================================================================

TEST(GeometryOpsFunctionsTest, ReviewFocus4StExtentLifecycleAndBatchParity) {
  const AggregateFunction* extent_fn =
      FunctionRegistry::Instance().LookupAggregate("st_extent");
  ASSERT_NE(extent_fn, nullptr);
  const LogicalType geom_t = LogicalType::Geometry();

  // 1. All-NULL & empty state -> NULL.
  {
    ScopedStExtentState st(extent_fn);
    EXPECT_TRUE(extent_fn->finalize(st.spec, st.mem).value().IsNull());

    Vector nulls(geom_t, 3);
    nulls.SetNull(0);
    nulls.SetNull(1);
    nulls.SetNull(2);
    for (size_t i = 0; i < 3; ++i) {
      ASSERT_TRUE(extent_fn->update(st.spec, {&nulls}, i, st.mem).ok());
    }
    EXPECT_TRUE(extent_fn->finalize(st.spec, st.mem).value().IsNull());
  }

  // 2. All-EMPTY geometries -> NULL, yet still records non-zero SRID and
  //    rejects mixed non-zero SRIDs (22023)!
  {
    ScopedStExtentState st(extent_fn);
    Vector empties(geom_t, 2);
    empties.SetGeometryBytes(0, MustGeom("SRID=4326;POINT EMPTY"));
    empties.SetGeometryBytes(1, MustGeom("POLYGON EMPTY"));
    ASSERT_TRUE(extent_fn->update(st.spec, {&empties}, 0, st.mem).ok());
    ASSERT_TRUE(extent_fn->update(st.spec, {&empties}, 1, st.mem).ok());
    EXPECT_TRUE(extent_fn->finalize(st.spec, st.mem).value().IsNull());

    Vector other_srid(geom_t, 1);
    other_srid.SetGeometryBytes(0, MustGeom("SRID=3857;POINT(1 2)"));
    Status mixed = extent_fn->update(st.spec, {&other_srid}, 0, st.mem);
    ASSERT_FALSE(mixed.ok());
    EXPECT_EQ(mixed.sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 3. Mixed non-zero SRID where second row is EMPTY -> 22023!
  {
    ScopedStExtentState st(extent_fn);
    Vector vec(geom_t, 2);
    vec.SetGeometryBytes(0, MustGeom("SRID=4326;POINT(1 2)"));
    vec.SetGeometryBytes(1, MustGeom("SRID=3857;POINT EMPTY"));
    ASSERT_TRUE(extent_fn->update(st.spec, {&vec}, 0, st.mem).ok());
    Status mixed = extent_fn->update(st.spec, {&vec}, 1, st.mem);
    ASSERT_FALSE(mixed.ok());
    EXPECT_EQ(mixed.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    ScopedStExtentState st_batch(extent_fn);
    Status batch_mixed =
        extent_fn->update_batch(st_batch.spec, {&vec}, 2, nullptr, 2, nullptr,
                                st_batch.mem, 0, nullptr);
    ASSERT_FALSE(batch_mixed.ok());
    EXPECT_EQ(batch_mixed.sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 4. Single-point degenerate extent (POINT), plus NULL & EMPTY -> POINT.
  {
    ScopedStExtentState st(extent_fn);
    Vector vec(geom_t, 4);
    vec.SetNull(0);
    vec.SetGeometryBytes(1, MustGeom("SRID=4326;POINT EMPTY"));
    vec.SetGeometryBytes(2, MustGeom("POINT(7 9)"));
    vec.SetGeometryBytes(3, MustGeom("POINT(7 9)"));
    ASSERT_TRUE(extent_fn
                    ->update_batch(st.spec, {&vec}, 4, nullptr, 4, nullptr,
                                   st.mem, 0, nullptr)
                    .ok());

    auto fin = extent_fn->finalize(st.spec, st.mem);
    ASSERT_TRUE(fin.ok()) << fin.status().message();
    ASSERT_FALSE(fin.value().IsNull());
    EXPECT_EQ(
        geometry_codec::FormatEwkt(fin.value().GetGeometryBytes()).value(),
        "SRID=4326;POINT (7 9)");
  }

  // 4B. Collinear 1D degenerate extent -> LINESTRING.
  {
    ScopedStExtentState st(extent_fn);
    Vector vec(geom_t, 2);
    vec.SetGeometryBytes(0, MustGeom("POINT(1 2)"));
    vec.SetGeometryBytes(1, MustGeom("POINT(5 2)"));
    ASSERT_TRUE(extent_fn
                    ->update_batch(st.spec, {&vec}, 2, nullptr, 2, nullptr,
                                   st.mem, 0, nullptr)
                    .ok());
    auto fin = extent_fn->finalize(st.spec, st.mem);
    ASSERT_TRUE(fin.ok()) << fin.status().message();
    EXPECT_EQ(geometry_codec::FormatWkt(fin.value().GetGeometryBytes()).value(),
              "LINESTRING (1 2, 5 2)");
  }

  // 5. Normal points/polygons + Serialize (37B LE) / Deserialize / Combine.
  {
    ScopedStExtentState part_a(extent_fn);
    ScopedStExtentState part_b(extent_fn);
    ScopedStExtentState part_empty_srid(extent_fn);

    Vector va(geom_t, 2);
    va.SetGeometryBytes(0, MustGeom("POINT(-3 0)"));
    va.SetGeometryBytes(1, MustGeom("SRID=4326;POINT(1 2)"));
    ASSERT_TRUE(extent_fn->update(part_a.spec, {&va}, 0, part_a.mem).ok());
    ASSERT_TRUE(extent_fn->update(part_a.spec, {&va}, 1, part_a.mem).ok());

    Vector vb(geom_t, 2);
    vb.SetGeometryBytes(0,
                        MustGeom("POLYGON((10 5, 12 5, 12 20, 10 20, 10 5))"));
    vb.SetNull(1);
    ASSERT_TRUE(extent_fn->update(part_b.spec, {&vb}, 0, part_b.mem).ok());
    ASSERT_TRUE(extent_fn->update(part_b.spec, {&vb}, 1, part_b.mem).ok());

    Vector ve(geom_t, 1);
    ve.SetGeometryBytes(0, MustGeom("SRID=3857;POINT EMPTY"));
    ASSERT_TRUE(
        extent_fn->update(part_empty_srid.spec, {&ve}, 0, part_empty_srid.mem)
            .ok());

    std::string ser_a;
    std::string ser_b;
    std::string ser_empty_srid;
    ASSERT_TRUE(extent_fn->serialize(part_a.spec, part_a.mem, &ser_a).ok());
    ASSERT_TRUE(extent_fn->serialize(part_b.spec, part_b.mem, &ser_b).ok());
    ASSERT_TRUE(extent_fn
                    ->serialize(part_empty_srid.spec, part_empty_srid.mem,
                                &ser_empty_srid)
                    .ok());
    EXPECT_EQ(ser_a.size(), 37u);
    EXPECT_EQ(ser_b.size(), 37u);
    EXPECT_EQ(ser_empty_srid.size(), 37u);

    ScopedStExtentState dec_a(extent_fn);
    ScopedStExtentState dec_b(extent_fn);
    ScopedStExtentState dec_empty_srid(extent_fn);
    ASSERT_TRUE(extent_fn->deserialize(dec_a.spec, ser_a, dec_a.mem).ok());
    ASSERT_TRUE(extent_fn->deserialize(dec_b.spec, ser_b, dec_b.mem).ok());
    ASSERT_TRUE(extent_fn
                    ->deserialize(dec_empty_srid.spec, ser_empty_srid,
                                  dec_empty_srid.mem)
                    .ok());

    // Truncated / malformed payloads must fail cleanly.
    EXPECT_FALSE(
        extent_fn->deserialize(dec_a.spec, ser_a.substr(0, 36), dec_a.mem)
            .ok());
    EXPECT_FALSE(
        extent_fn->deserialize(dec_a.spec, ser_a + "x", dec_a.mem).ok());

    // Combining SRID=3857 EMPTY state into SRID=4326 non-empty fails (22023).
    Status comb_err =
        extent_fn->combine(dec_a.spec, dec_empty_srid.mem, dec_a.mem);
    ASSERT_FALSE(comb_err.ok());
    EXPECT_EQ(comb_err.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    // Valid combine yields SRID=4326;POLYGON ((-3 0, 12 0, 12 20, -3 20, -3 0)).
    ASSERT_TRUE(extent_fn->combine(dec_a.spec, dec_b.mem, dec_a.mem).ok());
    auto fin = extent_fn->finalize(dec_a.spec, dec_a.mem);
    ASSERT_TRUE(fin.ok()) << fin.status().message();
    EXPECT_EQ(
        geometry_codec::FormatEwkt(fin.value().GetGeometryBytes()).value(),
        "SRID=4326;POLYGON ((-3 0, 12 0, 12 20, -3 20, -3 0))");
  }

  // 6. Multi-group scatter UpdateBatch + CombineBatch with non-zero state_offset
  //    and DICTIONARY selection.
  {
    constexpr size_t kGroups = 3;
    constexpr size_t kOffset = 32;
    const size_t align = std::max<size_t>(
        {extent_fn->state_align, alignof(std::max_align_t), 32});
    const size_t slot_bytes =
        ((kOffset + extent_fn->state_size + align - 1) / align) * align;

    AggregateExecSpec spec{extent_fn, false, {geom_t}, geom_t, kOffset};
    std::vector<uint8_t*> src_bufs(kGroups);
    std::vector<uint8_t*> dst_bufs(kGroups);
    for (size_t g = 0; g < kGroups; ++g) {
      src_bufs[g] = static_cast<uint8_t*>(
          ::operator new(slot_bytes, std::align_val_t{align}));
      dst_bufs[g] = static_cast<uint8_t*>(
          ::operator new(slot_bytes, std::align_val_t{align}));
      std::memset(src_bufs[g], 0, slot_bytes);
      std::memset(dst_bufs[g], 0, slot_bytes);
      extent_fn->init(spec, src_bufs[g] + kOffset);
      extent_fn->init(spec, dst_bufs[g] + kOffset);
    }

    Vector vec(geom_t, 5);
    vec.SetGeometryBytes(0, MustGeom("POINT(0 0)"));
    vec.SetGeometryBytes(1, MustGeom("POINT(4 6)"));
    vec.SetGeometryBytes(2, MustGeom("POINT(10 10)"));
    vec.SetGeometryBytes(3, MustGeom("POINT EMPTY"));
    vec.SetNull(4);

    // Dictionary order: [1, 0, 2, 3, 4]
    SelectionVector dict_sel{{1, 0, 2, 3, 4}};
    vec.Slice(dict_sel, 5);

    const uint32_t row_indices[4] = {0, 1, 2, 3};
    uint8_t* row_groups[4] = {src_bufs[0], src_bufs[0], src_bufs[1],
                              src_bufs[2]};

    ASSERT_TRUE(extent_fn
                    ->update_batch(spec, {&vec}, 5, row_indices, 4, row_groups,
                                   nullptr, kOffset, nullptr)
                    .ok());

    // Zero-count safety.
    ASSERT_TRUE(extent_fn
                    ->update_batch(spec, {&vec}, 5, nullptr, 0, nullptr,
                                   dst_bufs[0], kOffset, nullptr)
                    .ok());
    ASSERT_TRUE(
        extent_fn->combine_batch(spec, nullptr, nullptr, 0, kOffset, nullptr)
            .ok());

    // Combine all 3 groups into dst_bufs.
    const uint8_t* src_ptrs[3] = {src_bufs[0], src_bufs[1], src_bufs[2]};
    uint8_t* dst_ptrs[3] = {dst_bufs[0], dst_bufs[1], dst_bufs[2]};
    ASSERT_TRUE(
        extent_fn->combine_batch(spec, src_ptrs, dst_ptrs, 3, kOffset, nullptr)
            .ok());

    auto g0 = extent_fn->finalize(spec, dst_bufs[0] + kOffset);
    auto g1 = extent_fn->finalize(spec, dst_bufs[1] + kOffset);
    auto g2 = extent_fn->finalize(spec, dst_bufs[2] + kOffset);
    ASSERT_TRUE(g0.ok() && g1.ok() && g2.ok());
    EXPECT_EQ(geometry_codec::FormatWkt(g0.value().GetGeometryBytes()).value(),
              "POLYGON ((0 0, 4 0, 4 6, 0 6, 0 0))");
    EXPECT_EQ(geometry_codec::FormatWkt(g1.value().GetGeometryBytes()).value(),
              "POINT (10 10)");
    EXPECT_TRUE(g2.value().IsNull());

    for (size_t g = 0; g < kGroups; ++g) {
      ::operator delete(src_bufs[g], std::align_val_t{align});
      ::operator delete(dst_bufs[g], std::align_val_t{align});
    }
  }
}

TEST(GeometryOpsFunctionsTest, StExtentSqlGroupByFilterAndErrors) {
  GeomOpsTestEnv env("rocksql_geom_ops_extent_sql_test");

  ASSERT_TRUE(env.RunSql("CREATE TABLE parcels ("
                         "  grp INT,"
                         "  id INT,"
                         "  g GEOMETRY,"
                         "  PRIMARY KEY (grp, id)"
                         ")")
                  .ok());

  ASSERT_TRUE(
      env.RunSql("INSERT INTO parcels VALUES "
                 "(1, 1, 'SRID=4326;POINT(0 0)'), "
                 "(1, 2, 'SRID=4326;POLYGON((2 1, 5 1, 5 4, 2 4, 2 1))'), "
                 "(1, 3, NULL), "
                 "(2, 1, 'SRID=4326;POINT(9 9)'), "
                 "(2, 2, 'SRID=4326;POINT EMPTY'), "
                 "(3, 1, 'POINT EMPTY'), "
                 "(3, 2, NULL), "
                 "(4, 1, NULL)")
          .ok());

  auto grouped = env.RunSql(
      "SELECT grp, ST_AsEWKT(ST_Extent(g)) "
      "FROM parcels GROUP BY grp ORDER BY grp");
  ASSERT_TRUE(grouped.ok()) << grouped.status().message();
  ASSERT_EQ(grouped.value().size(), 4u);

  EXPECT_EQ(grouped.value()[0][0].GetInt4(), 1);
  EXPECT_EQ(grouped.value()[0][1].GetText(),
            "SRID=4326;POLYGON ((0 0, 5 0, 5 4, 0 4, 0 0))");

  EXPECT_EQ(grouped.value()[1][0].GetInt4(), 2);
  EXPECT_EQ(grouped.value()[1][1].GetText(), "SRID=4326;POINT (9 9)");

  EXPECT_EQ(grouped.value()[2][0].GetInt4(), 3);
  EXPECT_TRUE(grouped.value()[2][1].IsNull());

  EXPECT_EQ(grouped.value()[3][0].GetInt4(), 4);
  EXPECT_TRUE(grouped.value()[3][1].IsNull());

  // Ungrouped ST_Extent and FILTER (including empty FILTER group -> NULL).
  {
    auto all_ext = env.RunSql(
        "SELECT ST_AsEWKT(ST_Extent(g)), "
        "       ST_AsEWKT(ST_Extent(g) FILTER (WHERE grp = 2)), "
        "       ST_Extent(g) FILTER (WHERE grp = 999) "
        "FROM parcels WHERE grp <= 4");
    ASSERT_TRUE(all_ext.ok()) << all_ext.status().message();
    ASSERT_EQ(all_ext.value().size(), 1u);
    EXPECT_EQ(all_ext.value()[0][0].GetText(),
              "SRID=4326;POLYGON ((0 0, 9 0, 9 9, 0 9, 0 0))");
    EXPECT_EQ(all_ext.value()[0][1].GetText(), "SRID=4326;POINT (9 9)");
    EXPECT_TRUE(all_ext.value()[0][2].IsNull());
  }

  // Mixed non-zero SRID with EMPTY row in SQL fails with 22023.
  ASSERT_TRUE(
      env.RunSql("INSERT INTO parcels VALUES (5, 1, 'SRID=4326;POINT(1 2)'), "
                 "(5, 2, 'SRID=3857;POINT EMPTY')")
          .ok());
  auto mixed_sql = env.RunSql("SELECT ST_Extent(g) FROM parcels WHERE grp = 5");
  ASSERT_FALSE(mixed_sql.ok());
  EXPECT_EQ(mixed_sql.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

}  // namespace
}  // namespace rocksql
