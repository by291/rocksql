// =============================================================================
// tests/unit/geometry_functions_test.cpp — Stage 1A Spatial Functions Tests
// =============================================================================
//
// Verifies all 24 Stage 1A built-in scalar spatial functions (`src/function/
// builtins/geometry.cpp`) end-to-end through Parser -> Binder -> Optimizer ->
// Planner -> ExpressionExecutor / PipelineBuilder:
//   1. Registry metadata, `IMMUTABLE` volatility (`GENERATED ALWAYS AS ...
//      STORED`), `is_strict = true`, and parameter type inference.
//   2. Constructors & I/O formatters (`ST_GeomFromText`, `ST_GeomFromEWKT`,
//      `ST_GeomFromWKB`, `ST_GeomFromGeoJSON` on both `TEXT` and `JSONB`,
//      `ST_AsText`, `ST_AsEWKT`, `ST_AsBinary`, `ST_AsGeoJSON`, `ST_Point`,
//      `ST_MakePoint`, `ST_MakeEnvelope`).
//   3. Metadata & coordinate accessors (`ST_SRID`, `ST_SetSRID`,
//      `ST_GeometryType`, `ST_IsEmpty`, `ST_IsValid`, `ST_X`, `ST_Y`,
//      `ST_XMin`, `ST_YMin`, `ST_XMax`, `ST_YMax`, `ST_Envelope`, `ST_NPoints`).
//   4. Review Focus #2 (`EMPTY` semantics), Review Focus #4 (`ST_X`/`ST_Y`
//      non-Point `22023`, `ST_MakeEnvelope` inverted/degenerate bounds), NULL
//      strictness, overload errors (`42883`), and multi-row vectorized batches.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "binder/expr_immutability.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "function/function_registry.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

struct GeomFuncTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit GeomFuncTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~GeomFuncTestEnv() {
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
};

// =============================================================================
// 1. Registry Metadata, IMMUTABLE Volatility, Strictness & GENERATED STORED
// =============================================================================

TEST(GeometryFunctionsTest, RegistryMetadataVolatilityAndGeneratedStored) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();

  struct ExpectedFnSpec {
    std::string_view name;
    size_t min_args;
    size_t max_args;
  };
  const ExpectedFnSpec specs[] = {
      {"st_geomfromtext", 1, 2},
      {"st_geomfromewkt", 1, 1},
      {"st_geomfromwkb", 1, 2},
      {"st_geomfromgeojson", 1, 1},
      {"st_astext", 1, 1},
      {"st_asewkt", 1, 1},
      {"st_asbinary", 1, 1},
      {"st_asgeojson", 1, 1},
      {"st_point", 2, 3},
      {"st_makepoint", 2, 2},
      {"st_makeenvelope", 4, 5},
      {"st_srid", 1, 1},
      {"st_setsrid", 2, 2},
      {"st_geometrytype", 1, 1},
      {"st_isempty", 1, 1},
      {"st_isvalid", 1, 1},
      {"st_x", 1, 1},
      {"st_y", 1, 1},
      {"st_xmin", 1, 1},
      {"st_ymin", 1, 1},
      {"st_xmax", 1, 1},
      {"st_ymax", 1, 1},
      {"st_envelope", 1, 1},
      {"st_npoints", 1, 1},
  };

  for (const ExpectedFnSpec& s : specs) {
    const ScalarFunction* fn = reg.LookupScalar(s.name);
    ASSERT_NE(fn, nullptr) << s.name;
    EXPECT_EQ(fn->min_args, s.min_args) << s.name;
    EXPECT_EQ(fn->max_args, s.max_args) << s.name;
    EXPECT_EQ(fn->volatility, FunctionVolatility::IMMUTABLE) << s.name;
    EXPECT_TRUE(IsConstantFoldable(fn->volatility)) << s.name;
    EXPECT_TRUE(fn->is_strict) << s.name;
    EXPECT_FALSE(fn->is_internal) << s.name;
  }

  // `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` must bind,
  // validate immutability, store points, and propagate NULLs via strictness.
  GeomFuncTestEnv env("rocksql_geom_fn_gen_stored_test");
  ASSERT_TRUE(env.RunSql("CREATE TABLE places ("
                         "  id INT PRIMARY KEY,"
                         "  lon FLOAT8,"
                         "  lat FLOAT8,"
                         "  geom GEOMETRY(Point, 4326) GENERATED ALWAYS AS "
                         "    (ST_Point(lon, lat, 4326)) STORED"
                         ")")
                  .ok());

  ASSERT_TRUE(env.RunSql("INSERT INTO places (id, lon, lat) VALUES "
                         "(1, 116.4, 39.9), "
                         "(2, NULL, 39.9)")
                  .ok());

  auto rows = env.RunSql(
      "SELECT id, ST_AsEWKT(geom), ST_X(geom), ST_Y(geom), ST_SRID(geom) "
      "FROM places ORDER BY id");
  ASSERT_TRUE(rows.ok()) << rows.status().message();
  ASSERT_EQ(rows.value().size(), 2u);

  EXPECT_EQ(rows.value()[0][0].GetInt4(), 1);
  EXPECT_EQ(rows.value()[0][1].GetText(), "SRID=4326;POINT (116.4 39.9)");
  EXPECT_DOUBLE_EQ(rows.value()[0][2].GetFloat8(), 116.4);
  EXPECT_DOUBLE_EQ(rows.value()[0][3].GetFloat8(), 39.9);
  EXPECT_EQ(rows.value()[0][4].GetInt4(), 4326);

  EXPECT_EQ(rows.value()[1][0].GetInt4(), 2);
  EXPECT_TRUE(rows.value()[1][1].IsNull());
  EXPECT_TRUE(rows.value()[1][2].IsNull());
  EXPECT_TRUE(rows.value()[1][3].IsNull());
  EXPECT_TRUE(rows.value()[1][4].IsNull());
}

// =============================================================================
// 2. Constructors & I/O Formatters (WKT, EWKT, WKB, GeoJSON, Point, Envelope)
// =============================================================================

TEST(GeometryFunctionsTest, ConstructorsAndIoFormatters) {
  GeomFuncTestEnv env("rocksql_geom_fn_io_test");

  // ST_GeomFromText (1-arg WKT, 1-arg EWKT, 2-arg override, invalid SRID).
  {
    auto g0 = env.EvalScalar("ST_AsEWKT(ST_GeomFromText('POINT(1 2)'))");
    ASSERT_TRUE(g0.ok()) << g0.status().message();
    EXPECT_EQ(g0.value().GetText(), "POINT (1 2)");

    auto g_ewkt =
        env.EvalScalar("ST_AsEWKT(ST_GeomFromText('SRID=4326;POINT(1 2)'))");
    ASSERT_TRUE(g_ewkt.ok()) << g_ewkt.status().message();
    EXPECT_EQ(g_ewkt.value().GetText(), "SRID=4326;POINT (1 2)");

    auto g_srid =
        env.EvalScalar("ST_AsEWKT(ST_GeomFromText('POINT(1 2)', 4326))");
    ASSERT_TRUE(g_srid.ok()) << g_srid.status().message();
    EXPECT_EQ(g_srid.value().GetText(), "SRID=4326;POINT (1 2)");

    auto g_override = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromText('SRID=4326;POINT(1 2)', 3857))");
    ASSERT_TRUE(g_override.ok()) << g_override.status().message();
    EXPECT_EQ(g_override.value().GetText(), "SRID=3857;POINT (1 2)");

    for (const char* bad_sql : {
             "ST_GeomFromText('POINT(1 2)', -1)",
             "ST_GeomFromText('POINT(1 2)', 1000000)",
             "ST_GeomFromText('NOT A GEOMETRY')",
             "ST_GeomFromText('POINT(NaN 1)')",
         }) {
      auto bad = env.EvalScalar(bad_sql);
      EXPECT_FALSE(bad.ok()) << bad_sql;
      EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
          << bad_sql;
    }
  }

  // ST_GeomFromEWKT & ST_AsText / ST_AsEWKT.
  {
    auto wkt = env.EvalScalar(
        "ST_AsText(ST_GeomFromEWKT('SRID=4326;LINESTRING(0 0, 3 4)'))");
    ASSERT_TRUE(wkt.ok()) << wkt.status().message();
    EXPECT_EQ(wkt.value().GetText(), "LINESTRING (0 0, 3 4)");

    auto ewkt = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromEWKT('SRID=4326;LINESTRING(0 0, 3 4)'))");
    ASSERT_TRUE(ewkt.ok()) << ewkt.status().message();
    EXPECT_EQ(ewkt.value().GetText(), "SRID=4326;LINESTRING (0 0, 3 4)");
  }

  // ST_AsBinary & ST_GeomFromWKB (1-arg preserves EWKB SRID or 0; 2-arg
  // overrides SRID and validates [0, 999999]).
  {
    auto rt_wkb = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromWKB(ST_AsBinary("
        "  ST_GeomFromText('SRID=4326;POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))')"
        ")))");
    ASSERT_TRUE(rt_wkb.ok()) << rt_wkb.status().message();
    EXPECT_EQ(rt_wkb.value().GetText(),
              "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))");

    auto rt_srid = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromWKB(ST_AsBinary("
        "  ST_GeomFromText('POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))')"
        "), 4326))");
    ASSERT_TRUE(rt_srid.ok()) << rt_srid.status().message();
    EXPECT_EQ(rt_srid.value().GetText(),
              "SRID=4326;POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))");

    // Big-endian XDR EWKB with SRID=4326 for POINT(1 2) (00 20000001 000010E6
    // 3FF0000000000000 4000000000000000).
    auto ewkb_1arg = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromWKB("
        "  '\\x0020000001000010e63ff00000000000004000000000000000'::bytea))");
    ASSERT_TRUE(ewkb_1arg.ok()) << ewkb_1arg.status().message();
    EXPECT_EQ(ewkb_1arg.value().GetText(), "SRID=4326;POINT (1 2)");

    auto ewkb_override = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromWKB("
        "  '\\x0020000001000010e63ff00000000000004000000000000000'::bytea, "
        "  3857))");
    ASSERT_TRUE(ewkb_override.ok()) << ewkb_override.status().message();
    EXPECT_EQ(ewkb_override.value().GetText(), "SRID=3857;POINT (1 2)");

    // Bare string literal WKB cast to BYTEA.
    auto lit_wkb = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromWKB("
        "  '\\x0101000000000000000000f03f0000000000000040'))");
    ASSERT_TRUE(lit_wkb.ok()) << lit_wkb.status().message();
    EXPECT_EQ(lit_wkb.value().GetText(), "POINT (1 2)");

    for (const char* bad_wkb_srid : {
             "ST_GeomFromWKB('\\x0101000000000000000000f03f0000000000000040'::"
             "bytea, -1)",
             "ST_GeomFromWKB('\\x0101000000000000000000f03f0000000000000040'::"
             "bytea, 1000000)",
         }) {
      auto bad = env.EvalScalar(bad_wkb_srid);
      EXPECT_FALSE(bad.ok()) << bad_wkb_srid;
      EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
          << bad_wkb_srid;
    }
  }

  // ST_GeomFromGeoJSON (both TEXT and JSONB) & ST_AsGeoJSON round-trip.
  {
    auto gj_text = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromGeoJSON("
        "  '{\"type\":\"Point\",\"coordinates\":[116.4,39.9]}'))");
    ASSERT_TRUE(gj_text.ok()) << gj_text.status().message();
    EXPECT_EQ(gj_text.value().GetText(), "POINT (116.4 39.9)");

    auto gj_jsonb = env.EvalScalar(
        "ST_AsEWKT(ST_GeomFromGeoJSON("
        "  '{\"type\":\"Point\",\"coordinates\":[116.4,39.9]}'::jsonb))");
    ASSERT_TRUE(gj_jsonb.ok()) << gj_jsonb.status().message();
    EXPECT_EQ(gj_jsonb.value().GetText(), "POINT (116.4 39.9)");

    auto gj_rt = env.EvalScalar(
        "ST_AsText(ST_GeomFromGeoJSON(ST_AsGeoJSON("
        "  ST_GeomFromText('SRID=4326;POLYGON((0 0, 10 0, 10 10, 0 10, 0 0),"
        "    (2 2, 2 4, 4 4, 4 2, 2 2))'))))");
    ASSERT_TRUE(gj_rt.ok()) << gj_rt.status().message();
    EXPECT_EQ(gj_rt.value().GetText(),
              "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), "
              "(2 2, 2 4, 4 4, 4 2, 2 2))");

    // Verify 3D GeoJSON raises 0A000 and malformed GeoJSON raises 22023.
    auto gj_3d = env.EvalScalar(
        "ST_GeomFromGeoJSON('{\"type\":\"Point\",\"coordinates\":[1,2,3]}'::"
        "jsonb)");
    ASSERT_FALSE(gj_3d.ok());
    EXPECT_EQ(gj_3d.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);

    auto gj_bad = env.EvalScalar("ST_GeomFromGeoJSON('{\"type\":\"Point\"}')");
    ASSERT_FALSE(gj_bad.ok());
    EXPECT_EQ(gj_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // ST_Point (2-arg & 3-arg, numeric coercion) & ST_MakePoint.
  {
    auto p2 = env.EvalScalar("ST_AsEWKT(ST_Point(1, 2))");
    ASSERT_TRUE(p2.ok()) << p2.status().message();
    EXPECT_EQ(p2.value().GetText(), "POINT (1 2)");

    auto p3 = env.EvalScalar("ST_AsEWKT(ST_Point(116.4, 39.9, 4326))");
    ASSERT_TRUE(p3.ok()) << p3.status().message();
    EXPECT_EQ(p3.value().GetText(), "SRID=4326;POINT (116.4 39.9)");

    auto mp = env.EvalScalar("ST_AsEWKT(ST_MakePoint(1::int8, 2.5::numeric))");
    ASSERT_TRUE(mp.ok()) << mp.status().message();
    EXPECT_EQ(mp.value().GetText(), "POINT (1 2.5)");

    auto p_str = env.EvalScalar("ST_AsEWKT(ST_Point('1.5', '2.5'))");
    ASSERT_TRUE(p_str.ok()) << p_str.status().message();
    EXPECT_EQ(p_str.value().GetText(), "POINT (1.5 2.5)");

    // Return type of ST_Point is unconstrained `GEOMETRY` with header SRID set.
    auto stmts = Parser::Parse("SELECT ST_Point(1, 2, 4326)").value();
    auto bound = Binder::Bind(*stmts[0], env.catalog->View()).value();
    const auto& sel = static_cast<const BoundSelect&>(*bound);
    EXPECT_EQ(sel.select_list[0].expr->return_type, LogicalType::Geometry());

    for (const char* bad_pt : {
             "ST_Point(1, 2, -1)",
             "ST_Point(1, 2, 1000000)",
             "ST_Point('NaN'::float8, 2)",
             "ST_MakePoint('Infinity'::float8, 2)",
         }) {
      auto bad = env.EvalScalar(bad_pt);
      EXPECT_FALSE(bad.ok()) << bad_pt;
      EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
          << bad_pt;
    }
  }

  // Review Focus #4: ST_MakeEnvelope (inverted, non-finite, point, line, poly).
  {
    auto inv_x = env.EvalScalar("ST_MakeEnvelope(10, 0, 5, 5)");
    ASSERT_FALSE(inv_x.ok());
    EXPECT_EQ(inv_x.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto inv_y = env.EvalScalar("ST_MakeEnvelope(0, 10, 5, 5)");
    ASSERT_FALSE(inv_y.ok());
    EXPECT_EQ(inv_y.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto nan_b = env.EvalScalar("ST_MakeEnvelope('NaN'::float8, 0, 5, 5)");
    ASSERT_FALSE(nan_b.ok());
    EXPECT_EQ(nan_b.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto bad_srid = env.EvalScalar("ST_MakeEnvelope(0, 0, 5, 5, -1)");
    ASSERT_FALSE(bad_srid.ok());
    EXPECT_EQ(bad_srid.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto deg_pt = env.EvalScalar("ST_AsEWKT(ST_MakeEnvelope(1, 2, 1, 2))");
    ASSERT_TRUE(deg_pt.ok()) << deg_pt.status().message();
    EXPECT_EQ(deg_pt.value().GetText(), "POINT (1 2)");

    auto deg_line = env.EvalScalar("ST_AsEWKT(ST_MakeEnvelope(1, 2, 3, 2))");
    ASSERT_TRUE(deg_line.ok()) << deg_line.status().message();
    EXPECT_EQ(deg_line.value().GetText(), "LINESTRING (1 2, 3 2)");

    auto env_poly = env.EvalScalar(
        "ST_AsEWKT(ST_MakeEnvelope(0::int4, 0::int8, 10::numeric, 20.0, "
        "4326))");
    ASSERT_TRUE(env_poly.ok()) << env_poly.status().message();
    EXPECT_EQ(env_poly.value().GetText(),
              "SRID=4326;POLYGON ((0 0, 10 0, 10 20, 0 20, 0 0))");

    auto env_npts =
        env.EvalScalar("ST_NPoints(ST_MakeEnvelope(0, 0, 10, 20, 4326))");
    ASSERT_TRUE(env_npts.ok()) << env_npts.status().message();
    EXPECT_EQ(env_npts.value().GetInt8(), 5);
  }
}

// =============================================================================
// 3. Metadata, Empty Semantics (Focus #2), Validity & Coordinate Accessors (#4)
// =============================================================================

TEST(GeometryFunctionsTest, MetadataAccessorsEmptyAndValidation) {
  GeomFuncTestEnv env("rocksql_geom_fn_meta_test");

  // Review Focus #2: EMPTY geometry semantics across all accessors.
  {
    auto is_empty_pt = env.EvalScalar("ST_IsEmpty('POINT EMPTY'::geometry)");
    ASSERT_TRUE(is_empty_pt.ok()) << is_empty_pt.status().message();
    EXPECT_TRUE(is_empty_pt.value().GetBool());

    auto is_empty_poly =
        env.EvalScalar("ST_IsEmpty('POLYGON EMPTY'::geometry)");
    ASSERT_TRUE(is_empty_poly.ok()) << is_empty_poly.status().message();
    EXPECT_TRUE(is_empty_poly.value().GetBool());

    auto not_empty = env.EvalScalar("ST_IsEmpty('POINT(1 2)'::geometry)");
    ASSERT_TRUE(not_empty.ok()) << not_empty.status().message();
    EXPECT_FALSE(not_empty.value().GetBool());

    auto empty_x = env.EvalScalar("ST_X('POINT EMPTY'::geometry)");
    ASSERT_TRUE(empty_x.ok()) << empty_x.status().message();
    EXPECT_TRUE(empty_x.value().IsNull());

    auto empty_y = env.EvalScalar("ST_Y('POINT EMPTY'::geometry)");
    ASSERT_TRUE(empty_y.ok()) << empty_y.status().message();
    EXPECT_TRUE(empty_y.value().IsNull());

    for (const char* bbox_expr : {
             "ST_XMin('POLYGON EMPTY'::geometry)",
             "ST_YMin('POLYGON EMPTY'::geometry)",
             "ST_XMax('LINESTRING EMPTY'::geometry)",
             "ST_YMax('GEOMETRYCOLLECTION EMPTY'::geometry)",
         }) {
      auto r = env.EvalScalar(bbox_expr);
      ASSERT_TRUE(r.ok()) << bbox_expr << ": " << r.status().message();
      EXPECT_TRUE(r.value().IsNull()) << bbox_expr;
    }

    auto empty_npts =
        env.EvalScalar("ST_NPoints('GEOMETRYCOLLECTION EMPTY'::geometry)");
    ASSERT_TRUE(empty_npts.ok()) << empty_npts.status().message();
    EXPECT_EQ(empty_npts.value().GetInt8(), 0);

    auto empty_pt_npts = env.EvalScalar("ST_NPoints('POINT EMPTY'::geometry)");
    ASSERT_TRUE(empty_pt_npts.ok()) << empty_pt_npts.status().message();
    EXPECT_EQ(empty_pt_npts.value().GetInt8(), 0);

    auto empty_type =
        env.EvalScalar("ST_GeometryType('POINT EMPTY'::geometry)");
    ASSERT_TRUE(empty_type.ok()) << empty_type.status().message();
    EXPECT_EQ(empty_type.value().GetText(), "ST_Point");

    auto empty_env = env.EvalScalar(
        "ST_AsEWKT(ST_Envelope('SRID=4326;POLYGON EMPTY'::geometry))");
    ASSERT_TRUE(empty_env.ok()) << empty_env.status().message();
    EXPECT_EQ(empty_env.value().GetText(), "SRID=4326;POLYGON EMPTY");
  }

  // Review Focus #4: ST_X / ST_Y reject non-Point geometries with 22023 and
  // PostGIS-compatible diagnostic messages.
  struct NonPointCase {
    const char* expr;
    const char* expected_msg;
  };
  for (const NonPointCase& tc : {
           NonPointCase{"ST_X(ST_GeomFromText('LINESTRING(0 0, 1 1)'))",
                        "Argument to ST_X() must be a Point"},
           NonPointCase{
               "ST_Y(ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 0))'))",
               "Argument to ST_Y() must be a Point"},
           NonPointCase{"ST_X('MULTIPOINT((1 2))'::geometry)",
                        "Argument to ST_X() must be a Point"},
           NonPointCase{"ST_Y('MULTIPOINT EMPTY'::geometry)",
                        "Argument to ST_Y() must be a Point"},
           NonPointCase{"ST_X('GEOMETRYCOLLECTION(POINT(1 2))'::geometry)",
                        "Argument to ST_X() must be a Point"},
       }) {
    auto res = env.EvalScalar(tc.expr);
    ASSERT_FALSE(res.ok()) << tc.expr;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << tc.expr;
    EXPECT_EQ(res.status().message(), tc.expected_msg) << tc.expr;
  }

  // ST_GeometryType across all 7 OGC 2D subtypes.
  const std::pair<const char*, const char*> subtype_cases[] = {
      {"POINT(1 2)", "ST_Point"},
      {"LINESTRING(0 0, 1 1)", "ST_LineString"},
      {"POLYGON((0 0, 1 0, 1 1, 0 0))", "ST_Polygon"},
      {"MULTIPOINT((0 0), (1 1))", "ST_MultiPoint"},
      {"MULTILINESTRING((0 0, 1 1))", "ST_MultiLineString"},
      {"MULTIPOLYGON(((0 0, 1 0, 1 1, 0 0)))", "ST_MultiPolygon"},
      {"GEOMETRYCOLLECTION(POINT(1 2))", "ST_GeometryCollection"},
  };
  for (const auto& [wkt, expected] : subtype_cases) {
    auto r = env.EvalScalar("ST_GeometryType(ST_GeomFromText('" +
                            std::string(wkt) + "'))");
    ASSERT_TRUE(r.ok()) << wkt << ": " << r.status().message();
    EXPECT_EQ(r.value().GetText(), expected) << wkt;
  }

  // ST_SRID & ST_SetSRID.
  {
    auto srid0 = env.EvalScalar("ST_SRID('POINT(1 2)'::geometry)");
    ASSERT_TRUE(srid0.ok());
    EXPECT_EQ(srid0.value().GetInt4(), 0);

    auto srid_set =
        env.EvalScalar("ST_SRID(ST_SetSRID('POINT(1 2)'::geometry, 4326))");
    ASSERT_TRUE(srid_set.ok());
    EXPECT_EQ(srid_set.value().GetInt4(), 4326);

    auto srid_zero = env.EvalScalar(
        "ST_SRID(ST_SetSRID('SRID=4326;POINT(1 2)'::geometry, 0))");
    ASSERT_TRUE(srid_zero.ok());
    EXPECT_EQ(srid_zero.value().GetInt4(), 0);

    auto bad_neg = env.EvalScalar("ST_SetSRID('POINT(1 2)'::geometry, -1)");
    EXPECT_FALSE(bad_neg.ok());
    EXPECT_EQ(bad_neg.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto bad_hi = env.EvalScalar("ST_SetSRID('POINT(1 2)'::geometry, 1000000)");
    EXPECT_FALSE(bad_hi.ok());
    EXPECT_EQ(bad_hi.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // ST_XMin / ST_YMin / ST_XMax / ST_YMax / ST_Envelope / ST_NPoints.
  {
    auto row = env.RunSql(
        "SELECT ST_XMin(g), ST_YMin(g), ST_XMax(g), ST_YMax(g), "
        "       ST_AsEWKT(ST_Envelope(g)), ST_NPoints(g) "
        "FROM (VALUES (ST_GeomFromText('SRID=3857;LINESTRING(-5 2, 10 -3, 4 "
        "7)'))) "
        "AS t(g)");
    ASSERT_TRUE(row.ok()) << row.status().message();
    ASSERT_EQ(row.value().size(), 1u);
    EXPECT_DOUBLE_EQ(row.value()[0][0].GetFloat8(), -5.0);
    EXPECT_DOUBLE_EQ(row.value()[0][1].GetFloat8(), -3.0);
    EXPECT_DOUBLE_EQ(row.value()[0][2].GetFloat8(), 10.0);
    EXPECT_DOUBLE_EQ(row.value()[0][3].GetFloat8(), 7.0);
    EXPECT_EQ(row.value()[0][4].GetText(),
              "SRID=3857;POLYGON ((-5 -3, 10 -3, 10 7, -5 7, -5 -3))");
    EXPECT_EQ(row.value()[0][5].GetInt8(), 3);
  }

  // ST_IsValid on valid polygon vs bowtie self-intersection.
  {
    auto v_ok = env.EvalScalar(
        "ST_IsValid(ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'))");
    ASSERT_TRUE(v_ok.ok()) << v_ok.status().message();
    EXPECT_TRUE(v_ok.value().GetBool());

    auto v_bowtie = env.EvalScalar(
        "ST_IsValid(ST_GeomFromText('POLYGON((0 0, 2 2, 2 0, 0 2, 0 0))'))");
    ASSERT_TRUE(v_bowtie.ok()) << v_bowtie.status().message();
    EXPECT_FALSE(v_bowtie.value().GetBool());

    auto v_empty = env.EvalScalar("ST_IsValid('POINT EMPTY'::geometry)");
    ASSERT_TRUE(v_empty.ok()) << v_empty.status().message();
    EXPECT_TRUE(v_empty.value().GetBool());
  }
}

// =============================================================================
// 4. NULL Strictness, Overloads, Parameter Inference & Multi-Row Vector Batches
// =============================================================================

TEST(GeometryFunctionsTest, StrictnessOverloadsParamsAndVectorBatches) {
  GeomFuncTestEnv env("rocksql_geom_fn_batch_test");

  // NULL strictness across every function & optional parameter.
  for (const char* null_expr : {
           "ST_GeomFromText(NULL)",
           "ST_GeomFromText('POINT(1 2)', NULL)",
           "ST_GeomFromText('INVALID', NULL)",
           "ST_GeomFromText(NULL, 4326)",
           "ST_GeomFromEWKT(NULL)",
           "ST_GeomFromWKB(NULL)",
           "ST_GeomFromWKB('\\x010100000000000000000000000000000000000000'::"
           "bytea, NULL)",
           "ST_GeomFromGeoJSON(NULL)",
           "ST_GeomFromGeoJSON(NULL::jsonb)",
           "ST_AsText(NULL)",
           "ST_AsEWKT(NULL)",
           "ST_AsBinary(NULL)",
           "ST_AsGeoJSON(NULL)",
           "ST_Point(NULL, 1)",
           "ST_Point(1, NULL)",
           "ST_Point(1, 2, NULL)",
           "ST_MakePoint(NULL, 1)",
           "ST_MakeEnvelope(NULL, 0, 1, 1)",
           "ST_MakeEnvelope(0, 0, 1, 1, NULL)",
           "ST_SRID(NULL)",
           "ST_SetSRID(NULL, 4326)",
           "ST_SetSRID('POINT(1 2)'::geometry, NULL)",
           "ST_GeometryType(NULL)",
           "ST_IsEmpty(NULL)",
           "ST_IsValid(NULL)",
           "ST_X(NULL)",
           "ST_Y(NULL)",
           "ST_XMin(NULL)",
           "ST_YMin(NULL)",
           "ST_XMax(NULL)",
           "ST_YMax(NULL)",
           "ST_Envelope(NULL)",
           "ST_NPoints(NULL)",
       }) {
    auto r = env.EvalScalar(null_expr);
    ASSERT_TRUE(r.ok()) << null_expr << ": " << r.status().message();
    EXPECT_TRUE(r.value().IsNull()) << null_expr;
  }

  // Create table with typed columns to test overload rejection, JSONB/TEXT
  // GeoJSON table evaluation, and multi-row non-constant vectorized loops.
  ASSERT_TRUE(env.RunSql("CREATE TABLE shapes ("
                         "  id INT PRIMARY KEY,"
                         "  txt TEXT,"
                         "  gj_doc JSONB,"
                         "  g GEOMETRY"
                         ")")
                  .ok());

  // Wrong argument types and arities fail with 42883 UNDEFINED_FUNCTION.
  for (const char* bad_bind_sql : {
           "SELECT ST_AsText(txt) FROM shapes",
           "SELECT ST_GeomFromWKB(txt) FROM shapes",
           "SELECT ST_X(123)",
           "SELECT ST_Point(1, 2, 3.5)",
           "SELECT ST_GeomFromGeoJSON(123)",
           "SELECT ST_AsText()",
           "SELECT ST_Point(1)",
       }) {
    auto stmts = Parser::Parse(bad_bind_sql).value();
    auto b = Binder::Bind(*stmts[0], env.catalog->View());
    EXPECT_FALSE(b.ok()) << bad_bind_sql;
    EXPECT_EQ(b.status().sql_state(), SqlState::UNDEFINED_FUNCTION)
        << bad_bind_sql;
  }

  // Implicit bare string literal coercion into geometry accessors.
  {
    auto x_lit = env.EvalScalar("ST_X('POINT(3 4)')");
    ASSERT_TRUE(x_lit.ok()) << x_lit.status().message();
    EXPECT_DOUBLE_EQ(x_lit.value().GetFloat8(), 3.0);
  }

  // Positional parameter inference (`$1..$n`) without explicit type hints.
  {
    std::vector<LogicalType> inferred;
    auto r = env.RunSql("SELECT ST_AsEWKT(ST_Point($1, $2, $3))", {},
                        {Value::MakeFloat8(12.5), Value::MakeFloat8(-4.25),
                         Value::MakeInt4(4326)},
                        &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 3u);
    EXPECT_EQ(inferred[0], LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(inferred[1], LogicalType{TypeId::FLOAT8});
    EXPECT_EQ(inferred[2], LogicalType{TypeId::INT4});
    EXPECT_EQ(r.value()[0][0].GetText(), "SRID=4326;POINT (12.5 -4.25)");
  }
  {
    std::vector<LogicalType> inferred;
    auto pt = geometry_codec::EncodePoint(7.0, 8.0, 4326).value();
    auto r = env.RunSql("SELECT ST_X($1), ST_SRID($1)", {},
                        {Value::MakeGeometry(pt)}, &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 1u);
    EXPECT_EQ(inferred[0], LogicalType::Geometry());
    EXPECT_DOUBLE_EQ(r.value()[0][0].GetFloat8(), 7.0);
    EXPECT_EQ(r.value()[0][1].GetInt4(), 4326);
  }
  {
    std::vector<LogicalType> inferred;
    auto r =
        env.RunSql("SELECT ST_AsText(ST_GeomFromGeoJSON($1))", {},
                   {Value::MakeText(R"({"type":"Point","coordinates":[5,6]})")},
                   &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 1u);
    EXPECT_EQ(inferred[0], LogicalType{TypeId::TEXT});
    EXPECT_EQ(r.value()[0][0].GetText(), "POINT (5 6)");
  }
  {
    std::vector<LogicalType> inferred;
    auto jb = Value::ParseFromText(TypeId::JSONB,
                                   R"({"type":"Point","coordinates":[9,10]})")
                  .value();
    auto r = env.RunSql("SELECT ST_AsText(ST_GeomFromGeoJSON($1))",
                        {LogicalType{TypeId::JSONB}}, {jb}, &inferred);
    ASSERT_TRUE(r.ok()) << r.status().message();
    ASSERT_EQ(inferred.size(), 1u);
    EXPECT_EQ(inferred[0], LogicalType{TypeId::JSONB});
    EXPECT_EQ(r.value()[0][0].GetText(), "POINT (9 10)");
  }

  // Multi-row table batch evaluation (FLAT + DICTIONARY filtered vectors).
  ASSERT_TRUE(
      env.RunSql(
             "INSERT INTO shapes (id, txt, gj_doc, g) VALUES "
             "(1, '{\"type\":\"Point\",\"coordinates\":[1,2]}', "
             "    '{\"type\":\"Point\",\"coordinates\":[10,20]}'::jsonb, "
             "    'SRID=4326;POINT(1 2)'), "
             "(2, '{\"type\":\"LineString\",\"coordinates\":[[0,0],[3,4]]}', "
             "    NULL, "
             "    'SRID=4326;POINT EMPTY'), "
             "(3, NULL, "
             "    "
             "'{\"type\":\"Polygon\",\"coordinates\":[[[0,0],[2,0],[2,2],[0,2],"
             "[0,0]]]}'::jsonb, "
             "    NULL), "
             "(4, '{\"type\":\"Point\",\"coordinates\":[5,6]}', "
             "    '{\"type\":\"Point\",\"coordinates\":[7,8]}'::jsonb, "
             "    'POLYGON((0 0, 2 2, 2 0, 0 2, 0 0))')")
          .ok());

  auto batch = env.RunSql(
      "SELECT id, "
      "       ST_AsText(ST_GeomFromGeoJSON(txt)), "
      "       ST_AsText(ST_GeomFromGeoJSON(gj_doc)), "
      "       ST_IsEmpty(g), "
      "       ST_IsValid(g), "
      "       ST_NPoints(g), "
      "       ST_XMin(g) "
      "FROM shapes "
      "WHERE id <> 2 OR ST_IsEmpty(g) "
      "ORDER BY id");
  ASSERT_TRUE(batch.ok()) << batch.status().message();
  ASSERT_EQ(batch.value().size(), 4u);

  // Row 1: non-empty point.
  EXPECT_EQ(batch.value()[0][1].GetText(), "POINT (1 2)");
  EXPECT_EQ(batch.value()[0][2].GetText(), "POINT (10 20)");
  EXPECT_FALSE(batch.value()[0][3].GetBool());
  EXPECT_TRUE(batch.value()[0][4].GetBool());
  EXPECT_EQ(batch.value()[0][5].GetInt8(), 1);
  EXPECT_DOUBLE_EQ(batch.value()[0][6].GetFloat8(), 1.0);

  // Row 2: POINT EMPTY, NULL jsonb.
  EXPECT_EQ(batch.value()[1][1].GetText(), "LINESTRING (0 0, 3 4)");
  EXPECT_TRUE(batch.value()[1][2].IsNull());
  EXPECT_TRUE(batch.value()[1][3].GetBool());
  EXPECT_TRUE(batch.value()[1][4].GetBool());
  EXPECT_EQ(batch.value()[1][5].GetInt8(), 0);
  EXPECT_TRUE(batch.value()[1][6].IsNull());

  // Row 3: NULL text, valid jsonb polygon, NULL geometry.
  EXPECT_TRUE(batch.value()[2][1].IsNull());
  EXPECT_EQ(batch.value()[2][2].GetText(),
            "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))");
  EXPECT_TRUE(batch.value()[2][3].IsNull());
  EXPECT_TRUE(batch.value()[2][4].IsNull());
  EXPECT_TRUE(batch.value()[2][5].IsNull());
  EXPECT_TRUE(batch.value()[2][6].IsNull());

  // Row 4: invalid bowtie polygon.
  EXPECT_EQ(batch.value()[3][1].GetText(), "POINT (5 6)");
  EXPECT_EQ(batch.value()[3][2].GetText(), "POINT (7 8)");
  EXPECT_FALSE(batch.value()[3][3].GetBool());
  EXPECT_FALSE(batch.value()[3][4].GetBool());
  EXPECT_EQ(batch.value()[3][5].GetInt8(), 5);
  EXPECT_DOUBLE_EQ(batch.value()[3][6].GetFloat8(), 0.0);
}

TEST(GeometryFunctionsTest, VectorConstantAndDictionaryEvaluation) {
  const FunctionRegistry& reg = FunctionRegistry::Instance();
  const ScalarFunction* st_x = reg.LookupScalar("st_x");
  const ScalarFunction* st_srid = reg.LookupScalar("st_srid");
  const ScalarFunction* st_astext = reg.LookupScalar("st_astext");
  ASSERT_NE(st_x, nullptr);
  ASSERT_NE(st_srid, nullptr);
  ASSERT_NE(st_astext, nullptr);

  const LogicalType geom_type = LogicalType::Geometry();
  const std::vector<LogicalType> schema = {geom_type};
  const std::string g0 =
      geometry_codec::ParseText("SRID=4326;POINT(1 2)").value();
  const std::string g1 =
      geometry_codec::ParseText("SRID=3857;POINT(10 20)").value();
  const std::string g3 =
      geometry_codec::ParseText("SRID=4326;POINT(30 40)").value();

  auto make_unary_call = [&](const ScalarFunction* fn, LogicalType ret_type) {
    std::vector<std::unique_ptr<PhysicalExpr>> args;
    args.push_back(std::make_unique<PhysicalColumnRefExpr>(0, geom_type, "g"));
    return std::make_unique<PhysicalScalarFuncExpr>(fn, std::move(ret_type),
                                                    std::move(args));
  };

  const auto call_x = make_unary_call(st_x, LogicalType{TypeId::FLOAT8});
  const auto call_srid = make_unary_call(st_srid, LogicalType{TypeId::INT4});
  const auto call_astext =
      make_unary_call(st_astext, LogicalType{TypeId::TEXT});

  // 1. CONSTANT input vector (non-null and NULL) preserves VectorType::CONSTANT.
  {
    DataChunk const_chunk;
    const_chunk.Initialize(schema, 3);
    const_chunk.data(0).SetConstant(Value::MakeGeometry(g3));
    const_chunk.SetCardinality(3);
    ASSERT_EQ(const_chunk.data(0).vector_type(), VectorType::CONSTANT);

    Vector out_x(LogicalType{TypeId::FLOAT8}, 3);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(*call_x, const_chunk, &out_x).ok());
    EXPECT_EQ(out_x.vector_type(), VectorType::CONSTANT);
    EXPECT_DOUBLE_EQ(out_x.GetFloat8(0), 30.0);
    EXPECT_DOUBLE_EQ(out_x.GetFloat8(2), 30.0);

    Vector out_srid(LogicalType{TypeId::INT4}, 3);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(*call_srid, const_chunk, &out_srid).ok());
    EXPECT_EQ(out_srid.vector_type(), VectorType::CONSTANT);
    EXPECT_EQ(out_srid.GetInt4(1), 4326);

    Vector out_txt(LogicalType{TypeId::TEXT}, 3);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(*call_astext, const_chunk, &out_txt).ok());
    EXPECT_EQ(out_txt.vector_type(), VectorType::CONSTANT);
    EXPECT_EQ(out_txt.GetText(2), "POINT (30 40)");

    DataChunk const_null_chunk;
    const_null_chunk.Initialize(schema, 2);
    const_null_chunk.data(0).SetConstant(Value::Null(geom_type));
    const_null_chunk.SetCardinality(2);
    Vector out_null(LogicalType{TypeId::FLOAT8}, 2);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(*call_x, const_null_chunk, &out_null)
            .ok());
    EXPECT_EQ(out_null.vector_type(), VectorType::CONSTANT);
    EXPECT_TRUE(out_null.IsNull(0));
    EXPECT_TRUE(out_null.IsNull(1));
  }

  // 2. DICTIONARY sliced input vector maps logical indices cleanly, including NULLs.
  {
    DataChunk dict_chunk;
    dict_chunk.Initialize(schema, 4);
    dict_chunk.data(0).SetGeometryBytes(0, g0);
    dict_chunk.data(0).SetGeometryBytes(1, g1);
    dict_chunk.data(0).SetNull(2);
    dict_chunk.data(0).SetGeometryBytes(3, g3);

    const SelectionVector sel{{3, 2, 1, 0}};
    dict_chunk.Slice(sel, 4);
    ASSERT_EQ(dict_chunk.data(0).vector_type(), VectorType::DICTIONARY);

    Vector out_x(LogicalType{TypeId::FLOAT8}, 4);
    ASSERT_TRUE(ExpressionExecutor::Evaluate(*call_x, dict_chunk, &out_x).ok());
    EXPECT_DOUBLE_EQ(out_x.GetFloat8(0), 30.0);
    EXPECT_TRUE(out_x.IsNull(1));
    EXPECT_DOUBLE_EQ(out_x.GetFloat8(2), 10.0);
    EXPECT_DOUBLE_EQ(out_x.GetFloat8(3), 1.0);

    Vector out_srid(LogicalType{TypeId::INT4}, 4);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(*call_srid, dict_chunk, &out_srid).ok());
    EXPECT_EQ(out_srid.GetInt4(0), 4326);
    EXPECT_TRUE(out_srid.IsNull(1));
    EXPECT_EQ(out_srid.GetInt4(2), 3857);
    EXPECT_EQ(out_srid.GetInt4(3), 4326);

    Vector out_txt(LogicalType{TypeId::TEXT}, 4);
    ASSERT_TRUE(
        ExpressionExecutor::Evaluate(*call_astext, dict_chunk, &out_txt).ok());
    EXPECT_EQ(out_txt.GetText(0), "POINT (30 40)");
    EXPECT_TRUE(out_txt.IsNull(1));
    EXPECT_EQ(out_txt.GetText(2), "POINT (10 20)");
    EXPECT_EQ(out_txt.GetText(3), "POINT (1 2)");
  }
}

}  // namespace
}  // namespace rocksql
