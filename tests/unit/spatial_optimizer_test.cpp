// =============================================================================
// tests/unit/spatial_optimizer_test.cpp — Native GiST/R-Tree CBO Tests
// =============================================================================
//
// Verifies physical plan selection, predicate normalization, DNF construction,
// projection shrinking, NULLS FIRST / EMPTY guards, and GUC/MVCC gates for
// `PhysicalSpatialIndexScanNode`:
//   - All 12 spatial predicates select `SpatialIndexScan (mode=filter)` with
//     argument flip normalization (`ST_Contains(q, col)` -> `WITHIN`, etc.),
//     `AND` narrowing, bounded `OR` DNF (`pred=dnf(k)`), and `ST_Disjoint`
//     declining pushdown.
//   - Pure `&&` zero-column `COUNT(*)` sets `index_path_exact_bbox_only = true`
//     and shrinks `projected_col_indices` / `schema` to empty while retaining
//     complete `residual_filter`.
//   - Euclidean (`<->` / `ST_Distance`) and Spherical (`ST_DistanceSphere`) KNN
//     select `SpatialIndexScan (mode=knn)` with `emit_distance_col` reuse,
//     `LIMIT`/`OFFSET`, and conjunctive window absorption (`knn_window_atoms`).
//   - `NULLS FIRST` & `ST_Equals` guard: rejects KNN under `NULLS FIRST` on
//     nullable/unfiltered columns, `ST_Equals(col, $1)`, and
//     `ST_Equals(col, 'POINT EMPTY')`, while accepting `ST_Intersects(...)` or
//     static non-empty `ST_Equals(col, 'POINT(1 2)')`.
//   - `enable_spatial_indexscan = false`, `enable_indexscan = false`,
//     `snapshot_read_ts < created_commit_ts`, `DESC` KNN, and tiny tables
//     cleanly select `SeqScan` / `TopN`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/type.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/cbo/join_hypergraph.hpp"
#include "optimizer/cbo/selectivity_estimator.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
#include "tests/common/catalog_test_helpers.hpp"
#include "txn/txn_manager.hpp"

using namespace rocksql;

namespace {

const PhysicalPlanNode* FindNodeOfKind(const PhysicalPlanNode* root,
                                       PhysicalPlanKind target) {
  if (root == nullptr) {
    return nullptr;
  }
  if (root->kind == target) {
    return root;
  }
  for (const auto& child : root->children) {
    if (const PhysicalPlanNode* hit = FindNodeOfKind(child.get(), target);
        hit != nullptr) {
      return hit;
    }
  }
  return nullptr;
}

bool PlanContainsScalarFuncName(const PhysicalPlanNode* root,
                                std::string_view func_name) {
  if (root == nullptr) {
    return false;
  }
  bool found = false;
  ForEachPhysicalNodeExpr(
      *root,
      [&](const PhysicalExpr& root_expr) {
        VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& e) {
          if (e.kind == PhysicalExprKind::SCALAR_FUNC) {
            const auto& fn = static_cast<const PhysicalScalarFuncExpr&>(e);
            if (fn.func != nullptr && fn.func->name == func_name) {
              found = true;
            }
          }
        });
      },
      /*include_epq_predicates=*/false);
  if (found) {
    return true;
  }
  for (const auto& c : root->children) {
    if (PlanContainsScalarFuncName(c.get(), func_name)) {
      return true;
    }
  }
  return false;
}

ColumnDef MakeCol(std::string name, LogicalType type, bool nullable) {
  ColumnDef c;
  c.name = std::move(name);
  c.type = std::move(type);
  c.nullable = nullable;
  return c;
}

struct SpatialOptTestEnv {
  std::filesystem::path dir;
  std::unique_ptr<RocksEngine> engine;
  std::unique_ptr<TxnManager> txn_mgr;
  std::unique_ptr<Catalog> catalog;

  explicit SpatialOptTestEnv(const std::string& name)
      : dir(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(dir);
    engine = RocksEngine::Open(dir.string()).value();
    txn_mgr = std::make_unique<TxnManager>(engine.get(), /*sync_wal=*/false);
    catalog = Catalog::Load(engine.get(), /*sync_wal=*/false).value();
  }

  ~SpatialOptTestEnv() {
    catalog.reset();
    txn_mgr.reset();
    engine.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }

  struct CreatedTable {
    std::shared_ptr<const TableCatalogEntry> table;
    uint64_t gist_created_commit_ts = 0;
  };

  CreatedTable CreatePlacesTable(const std::string& table_name,
                                 bool geom_nullable = true,
                                 bool add_second_geom = false) {
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = table_name;
    req.columns = {
        MakeCol("id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("tenant_id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("cat", LogicalType{TypeId::TEXT}, /*nullable=*/false),
        MakeCol("geom", LogicalType::Geometry(), geom_nullable),
    };
    if (add_second_geom) {
      req.columns.push_back(
          MakeCol("geom2", LogicalType::Geometry(), geom_nullable));
    }
    req.pk_column_names = {"id"};

    auto tbl_res =
        test_helpers::TestCreateTable(catalog.get(), txn_mgr.get(), req);
    EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();

    // B-Tree index on `tenant_id` for 3-way CBO competition.
    CreateIndexRequest btree_req;
    btree_req.schema_name = "public";
    btree_req.table_name = table_name;
    btree_req.index_name = table_name + "_tenant_idx";
    btree_req.key_columns = {IndexColumnDef{1, /*is_desc=*/false}};
    btree_req.access_method = IndexAccessMethod::BTREE;
    auto btree_res =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), btree_req);
    EXPECT_TRUE(btree_res.ok()) << btree_res.status().message();

    // Primary GiST spatial index on `geom`.
    CreateIndexRequest gist_req;
    gist_req.schema_name = "public";
    gist_req.table_name = table_name;
    gist_req.index_name = table_name + "_geom_gist";
    gist_req.key_columns = {IndexColumnDef{3, /*is_desc=*/false}};
    gist_req.access_method = IndexAccessMethod::GIST;
    gist_req.sidecar_artifact_id = 1;
    gist_req.am_spec = std::make_shared<SpatialIndexSpec>(
        SpatialOpClassKind::GIST_GEOMETRY_OPS_2D, kDefaultSpatialNodeCapacity);
    auto gist_res =
        test_helpers::TestCreateIndex(catalog.get(), txn_mgr.get(), gist_req);
    EXPECT_TRUE(gist_res.ok()) << gist_res.status().message();

    if (add_second_geom) {
      CreateIndexRequest gist2_req;
      gist2_req.schema_name = "public";
      gist2_req.table_name = table_name;
      gist2_req.index_name = table_name + "_geom2_gist";
      gist2_req.key_columns = {IndexColumnDef{4, /*is_desc=*/false}};
      gist2_req.access_method = IndexAccessMethod::GIST;
      gist2_req.sidecar_artifact_id = 2;
      gist2_req.am_spec = std::make_shared<SpatialIndexSpec>(
          SpatialOpClassKind::GIST_GEOMETRY_OPS_2D,
          kDefaultSpatialNodeCapacity);
      auto gist2_res = test_helpers::TestCreateIndex(catalog.get(),
                                                     txn_mgr.get(), gist2_req);
      EXPECT_TRUE(gist2_res.ok()) << gist2_res.status().message();
    }

    auto refreshed = catalog->GetTableById(tbl_res.value()->table_id).value();
    uint64_t created_ts = 0;
    for (const auto& idx : refreshed->indexes) {
      if (idx.IsGist() && idx.key_columns.size() == 1u &&
          idx.key_columns[0].col_idx == 3u) {
        created_ts = idx.created_commit_ts;
      }
    }
    return CreatedTable{std::move(refreshed), created_ts};
  }

  void SeedStats(const TableCatalogEntry& tbl, uint64_t row_count,
                 uint64_t tenant_ndv, uint64_t cat_ndv) {
    TableStats stats;
    stats.table_id = tbl.table_id;
    stats.row_count = row_count;

    ColumnStats id_cs;
    id_cs.col_id = tbl.columns[0].col_id;
    id_cs.ndv = row_count;
    id_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(id_cs));

    ColumnStats tenant_cs;
    tenant_cs.col_id = tbl.columns[1].col_id;
    tenant_cs.ndv = tenant_ndv;
    tenant_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(tenant_cs));

    ColumnStats cat_cs;
    cat_cs.col_id = tbl.columns[2].col_id;
    cat_cs.ndv = cat_ndv;
    cat_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(cat_cs));

    ASSERT_TRUE(catalog->UpdateTableStats(stats).ok());
  }

  std::unique_ptr<PhysicalPlanNode> PlanSql(
      const std::string& sql, const OptimizerConfig& opt_cfg = {},
      uint64_t snapshot_read_ts = 100000,
      const std::vector<LogicalType>& param_hints = {}) const {
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    std::vector<LogicalType> out_param_types;
    auto bound =
        param_hints.empty()
            ? Binder::Bind(*stmts.value()[0], catalog->View())
            : Binder::BindWithParams(*stmts.value()[0], catalog->View(),
                                     param_hints, &out_param_types);
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();

    OptimizerContext octx;
    octx.catalog = catalog->View();
    octx.config = opt_cfg;
    octx.snapshot_read_ts = snapshot_read_ts;

    auto optimized =
        Planner::OptimizeLogicalPlan(std::move(logical).value(), octx);
    auto physical = Planner::CreatePhysicalPlan(*optimized, octx);
    EXPECT_TRUE(physical.ok()) << sql << ": " << physical.status().message();
    return std::move(physical).value();
  }
};

TEST(SpatialOptimizerTest, TwelvePredicatesSymmetryDnfAndDisjointExclusion) {
  SpatialOptTestEnv env("rocksql_spatial_opt_preds");
  auto created = env.CreatePlacesTable("places", /*geom_nullable=*/true,
                                       /*add_second_geom=*/true);
  env.SeedStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  struct PredCase {
    std::string where_sql;
    SpatialPredKind expected_kind;
  };
  const std::vector<PredCase> kCases = {
      {"geom && 'POINT(1 2)'::geometry", SpatialPredKind::BBOX_OVERLAPS},
      {"ST_Intersects(geom, 'POINT(1 2)'::geometry)",
       SpatialPredKind::INTERSECTS},
      {"ST_Contains(geom, 'POINT(1 2)'::geometry)", SpatialPredKind::CONTAINS},
      {"ST_Within(geom, 'POLYGON((0 0,2 0,2 2,0 2,0 0))'::geometry)",
       SpatialPredKind::WITHIN},
      {"ST_Covers(geom, 'POINT(1 2)'::geometry)", SpatialPredKind::COVERS},
      {"ST_CoveredBy(geom, 'POLYGON((0 0,2 0,2 2,0 2,0 0))'::geometry)",
       SpatialPredKind::COVERED_BY},
      {"ST_Touches(geom, 'POINT(1 2)'::geometry)", SpatialPredKind::TOUCHES},
      {"ST_Crosses(geom, 'LINESTRING(0 0,2 2)'::geometry)",
       SpatialPredKind::CROSSES},
      {"ST_Overlaps(geom, 'POLYGON((0 0,2 0,2 2,0 2,0 0))'::geometry)",
       SpatialPredKind::OVERLAPS},
      {"ST_Equals(geom, 'POINT(1 2)'::geometry)", SpatialPredKind::EQUALS},
      {"ST_DWithin(geom, 'POINT(1 2)'::geometry, 100.0)",
       SpatialPredKind::DWITHIN},
      {"ST_DWithinSphere(geom, 'SRID=4326;POINT(1 2)'::geometry, 5000.0)",
       SpatialPredKind::DWITHIN_SPHERE},
      // Argument symmetry & directional flip normalization:
      {"'POINT(1 2)'::geometry && geom", SpatialPredKind::BBOX_OVERLAPS},
      {"ST_Intersects('POINT(1 2)'::geometry, geom)",
       SpatialPredKind::INTERSECTS},
      {"ST_Contains('POLYGON((0 0,2 0,2 2,0 2,0 0))'::geometry, geom)",
       SpatialPredKind::WITHIN},
      {"ST_Within('POINT(1 2)'::geometry, geom)", SpatialPredKind::CONTAINS},
      {"ST_Covers('POLYGON((0 0,2 0,2 2,0 2,0 0))'::geometry, geom)",
       SpatialPredKind::COVERED_BY},
      {"ST_CoveredBy('POINT(1 2)'::geometry, geom)", SpatialPredKind::COVERS},
      {"ST_DWithin('POINT(1 2)'::geometry, geom, 100.0)",
       SpatialPredKind::DWITHIN},
      {"ST_DWithinSphere('SRID=4326;POINT(1 2)'::geometry, geom, 5000.0)",
       SpatialPredKind::DWITHIN_SPHERE},
  };

  for (const PredCase& tc : kCases) {
    auto plan = env.PlanSql("SELECT id FROM places WHERE " + tc.where_sql);
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << tc.where_sql << "\n"
                             << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::PREDICATE_FILTER) << tc.where_sql;
    EXPECT_EQ(scan->indexed_col_idx, 3u) << tc.where_sql;
    ASSERT_EQ(scan->predicate_dnf.size(), 1u) << tc.where_sql;
    ASSERT_EQ(scan->predicate_dnf[0].size(), 1u) << tc.where_sql;
    EXPECT_EQ(scan->predicate_dnf[0][0].kind, tc.expected_kind) << tc.where_sql;
    EXPECT_NE(scan->residual_filter, nullptr) << tc.where_sql;
  }

  // AND multi-atom narrowing combines both conjuncts on `geom`.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places WHERE geom && 'POLYGON((0 0,10 0,10 10,0 10,0 "
        "0))'::geometry AND ST_Intersects(geom, 'POINT(1 2)'::geometry)");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    ASSERT_EQ(scan->predicate_dnf.size(), 1u);
    ASSERT_EQ(scan->predicate_dnf[0].size(), 2u);
    EXPECT_FALSE(scan->index_path_exact_bbox_only);
    EXPECT_NE(scan->residual_filter, nullptr);
  }

  // OR DNF multi-branch (`pred=dnf(2)` in EXPLAIN).
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places WHERE ST_Intersects(geom, 'POINT(1 "
        "2)'::geometry) "
        "OR ST_DWithin(geom, 'POINT(5 5)'::geometry, 10)");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    ASSERT_EQ(scan->predicate_dnf.size(), 2u);
    EXPECT_EQ(scan->predicate_dnf[0][0].kind, SpatialPredKind::INTERSECTS);
    EXPECT_EQ(scan->predicate_dnf[1][0].kind, SpatialPredKind::DWITHIN);
    const std::string explain = FormatExplainTree(*plan);
    EXPECT_NE(explain.find("mode=filter, pred=dnf(2)"), std::string::npos)
        << explain;
  }

  // OR with mixed non-spatial disjunct `cat = 'a'` cannot use spatial index.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places WHERE geom && 'POINT(1 2)'::geometry "
        "OR cat = 'a'");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // ST_Disjoint is anti-selective and must stay on SeqScan.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places WHERE ST_Disjoint(geom, 'POINT(1 "
        "2)'::geometry)");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::SEQ_SCAN), nullptr)
        << FormatExplainTree(*plan);
  }

  // Ultra-selective B-Tree (`tenant_id = 42`, 0.1%) beats SpatialIndexScan (5%).
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places WHERE tenant_id = 42 "
        "AND ST_Intersects(geom, 'POINT(1 2)'::geometry)");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::INDEX_SCAN), nullptr)
        << FormatExplainTree(*plan);
  }

  // Multi-column GiST competition: `geom2` has 2 AND atoms (tighter), beats
  // `geom` (1 AND atom).
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places WHERE geom && 'POINT(1 2)'::geometry "
        "AND geom2 && 'POINT(2 3)'::geometry "
        "AND ST_Intersects(geom2, 'POINT(2 3)'::geometry)");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(scan->indexed_col_idx, 4u);
    ASSERT_EQ(scan->predicate_dnf.size(), 1u);
    EXPECT_EQ(scan->predicate_dnf[0].size(), 2u);
  }
}

TEST(SpatialOptimizerTest, PureBboxZeroColumnCountFastPathAndGuards) {
  SpatialOptTestEnv env("rocksql_spatial_opt_count");
  auto created = env.CreatePlacesTable("places");
  env.SeedStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  // 1. Pure single `&&` under COUNT(*) -> exact bbox fast path + empty cols.
  {
    auto plan = env.PlanSql(
        "SELECT COUNT(*) FROM places WHERE geom && 'POINT(1 2)'::geometry");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->index_path_exact_bbox_only);
    EXPECT_TRUE(scan->projected_col_indices.empty());
    EXPECT_TRUE(scan->schema.empty());
    EXPECT_NE(scan->residual_filter, nullptr);
  }

  // 2. Pure `AND` / `OR` of `&&` under COUNT(*) -> exact bbox fast path.
  {
    auto plan = env.PlanSql(
        "SELECT COUNT(*) FROM places WHERE "
        "(geom && 'POINT(1 2)'::geometry AND geom && 'POINT(1 2)'::geometry) "
        "OR geom && 'POINT(3 4)'::geometry");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->index_path_exact_bbox_only);
    EXPECT_TRUE(scan->projected_col_indices.empty());
    EXPECT_NE(scan->residual_filter, nullptr);
  }

  // 3. Topological `ST_Intersects` under COUNT(*) must NOT set exact bbox only.
  {
    auto plan = env.PlanSql(
        "SELECT COUNT(*) FROM places "
        "WHERE ST_Intersects(geom, 'POINT(1 2)'::geometry)");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_FALSE(scan->index_path_exact_bbox_only);
    EXPECT_FALSE(scan->projected_col_indices.empty());
  }

  // 4. Pure `&&` plus extra non-spatial conjunct under COUNT(*) -> false!
  {
    auto plan = env.PlanSql(
        "SELECT COUNT(*) FROM places "
        "WHERE geom && 'POINT(1 2)'::geometry AND cat = 'a'");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_FALSE(scan->index_path_exact_bbox_only);
    EXPECT_FALSE(scan->projected_col_indices.empty());
  }

  // 5. `OR`-arm containing unpushed sub-conjunct under COUNT(*) -> false!
  {
    auto plan = env.PlanSql(
        "SELECT COUNT(*) FROM places WHERE "
        "(geom && 'POINT(1 2)'::geometry AND cat = 'a') "
        "OR geom && 'POINT(3 4)'::geometry");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_FALSE(scan->index_path_exact_bbox_only);
    EXPECT_FALSE(scan->projected_col_indices.empty());
  }
}

TEST(SpatialOptimizerTest, EuclideanAndSphericalKnnWithDistanceEmitAndWindow) {
  SpatialOptTestEnv env("rocksql_spatial_opt_knn");
  auto created = env.CreatePlacesTable("places");
  env.SeedStats(*created.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  // 1. Basic Euclidean `<->` KNN without distance in SELECT.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places ORDER BY geom <-> 'POINT(1 2)'::geometry ASC "
        "LIMIT 10");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->kind, PhysicalPlanKind::SPATIAL_INDEX_SCAN)
        << FormatExplainTree(*plan);
    const auto& scan = static_cast<const PhysicalSpatialIndexScanNode&>(*plan);
    EXPECT_EQ(scan.mode, SpatialScanMode::KNN_TOPK);
    EXPECT_EQ(scan.knn_metric, SpatialKnnMetric::EUCLIDEAN);
    EXPECT_EQ(scan.limit, 10u);
    EXPECT_EQ(scan.offset, 0u);
    EXPECT_FALSE(scan.emit_distance_col);
    const std::string explain = FormatExplainTree(*plan);
    EXPECT_NE(explain.find("(mode=knn, metric=euclidean, limit=10"),
              std::string::npos)
        << explain;
  }

  // 2. Symmetric `ST_Distance(q, geom)` with LIMIT + OFFSET.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places "
        "ORDER BY ST_Distance('POINT(1 2)'::geometry, geom) ASC "
        "LIMIT 10 OFFSET 5");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::KNN_TOPK);
    EXPECT_EQ(scan->knn_metric, SpatialKnnMetric::EUCLIDEAN);
    EXPECT_EQ(scan->limit, 10u);
    EXPECT_EQ(scan->offset, 5u);
    EXPECT_FALSE(scan->emit_distance_col);
  }

  // 3. Spherical KNN via `ST_DistanceSphere`.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places "
        "ORDER BY ST_DistanceSphere(geom, 'SRID=4326;POINT(1 2)'::geometry) "
        "ASC LIMIT 10");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::KNN_TOPK);
    EXPECT_EQ(scan->knn_metric, SpatialKnnMetric::SPHERICAL);
    const std::string explain = FormatExplainTree(*plan);
    EXPECT_NE(explain.find("metric=spherical"), std::string::npos) << explain;
  }

  // 4. Direct `emit_distance_col = true` when SELECT projects `geom <-> q AS d`.
  {
    auto plan = env.PlanSql(
        "SELECT id, geom <-> 'POINT(1 2)'::geometry AS d FROM places "
        "ORDER BY d LIMIT 10");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->kind, PhysicalPlanKind::SPATIAL_INDEX_SCAN)
        << FormatExplainTree(*plan);
    const auto& scan = static_cast<const PhysicalSpatialIndexScanNode&>(*plan);
    EXPECT_TRUE(scan.emit_distance_col);
    const std::string explain = FormatExplainTree(*plan);
    EXPECT_NE(explain.find("emit_dist=true"), std::string::npos) << explain;
  }

  // 5. Reordered / compound SELECT wraps with `PhysicalProjectionNode` while
  //    reusing `emit_distance_col = true` (zero redundant distance evaluation).
  {
    auto plan = env.PlanSql(
        "SELECT id, "
        "ROUND((ST_DistanceSphere(geom, 'SRID=4326;POINT(1 2)'::geometry) / "
        "1000.0)::numeric, 2) AS km "
        "FROM places "
        "ORDER BY ST_DistanceSphere(geom, 'SRID=4326;POINT(1 2)'::geometry) "
        "LIMIT 5");
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->kind, PhysicalPlanKind::PROJECTION)
        << FormatExplainTree(*plan);
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->emit_distance_col);
    EXPECT_EQ(scan->knn_metric, SpatialKnnMetric::SPHERICAL);
    EXPECT_FALSE(PlanContainsScalarFuncName(plan.get(), "st_distancesphere"))
        << FormatExplainTree(*plan);
  }

  // 6. Window absorption + `filter_excludes_empty == true` + `col_is_not_null`.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places "
        "WHERE ST_DWithin(geom, 'POINT(1 2)'::geometry, 500) AND cat = 'a' "
        "ORDER BY geom <-> 'POINT(1 2)'::geometry LIMIT 10");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::KNN_TOPK);
    ASSERT_EQ(scan->knn_window_atoms.size(), 1u);
    EXPECT_EQ(scan->knn_window_atoms[0].kind, SpatialPredKind::DWITHIN);
    EXPECT_TRUE(scan->filter_excludes_empty);
    EXPECT_TRUE(scan->col_is_not_null);
    EXPECT_NE(scan->residual_filter, nullptr);
  }
}

TEST(SpatialOptimizerTest, NullsFirstAndStEqualsEmptyGuards) {
  SpatialOptTestEnv env("rocksql_spatial_opt_nulls_empty");
  auto nullable_tbl =
      env.CreatePlacesTable("places_null", /*geom_nullable=*/true);
  env.SeedStats(*nullable_tbl.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  auto nonnull_tbl =
      env.CreatePlacesTable("places_nn", /*geom_nullable=*/false);
  env.SeedStats(*nonnull_tbl.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  const std::string q = "'POINT(1 2)'::geometry";

  // 1. Nullable column without filter under `NULLS FIRST` -> rejected.
  {
    auto plan = env.PlanSql("SELECT id FROM places_null ORDER BY geom <-> " +
                            q + " ASC NULLS FIRST LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::TOP_N), nullptr);
  }

  // 2. NOT NULL column without filter under `NULLS FIRST` -> STILL rejected
  //    because `EMPTY` geometry rows produce `NULL` distance!
  {
    auto plan = env.PlanSql("SELECT id FROM places_nn ORDER BY geom <-> " + q +
                            " ASC NULLS FIRST LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::TOP_N), nullptr);
  }

  // 3. `WHERE geom IS NOT NULL` under `NULLS FIRST` -> rejected (EMPTY allowed).
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_null WHERE geom IS NOT NULL "
        "ORDER BY geom <-> " +
        q + " ASC NULLS FIRST LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // 4. `WHERE ST_Equals(geom, $1)` under `NULLS FIRST` -> KNN rejected (`TopN`
  //    retained; underlying filter scan may accelerate `ST_Equals`, never KNN).
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_nn WHERE ST_Equals(geom, $1) "
        "ORDER BY geom <-> " +
            q + " ASC NULLS FIRST LIMIT 10",
        {}, 100000, {LogicalType::Geometry()});
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::TOP_N), nullptr)
        << FormatExplainTree(*plan);
    if (const auto* s = static_cast<const PhysicalSpatialIndexScanNode*>(
            FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
        s != nullptr) {
      EXPECT_NE(s->mode, SpatialScanMode::KNN_TOPK) << FormatExplainTree(*plan);
    }
  }

  // 5. `WHERE ST_Equals(geom, 'POINT EMPTY'::geometry)` under `NULLS FIRST` ->
  //    KNN rejected (`TopN` retained)!
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_nn "
        "WHERE ST_Equals(geom, 'POINT EMPTY'::geometry) "
        "ORDER BY geom <-> " +
        q + " ASC NULLS FIRST LIMIT 10");
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::TOP_N), nullptr)
        << FormatExplainTree(*plan);
    if (const auto* s = static_cast<const PhysicalSpatialIndexScanNode*>(
            FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
        s != nullptr) {
      EXPECT_NE(s->mode, SpatialScanMode::KNN_TOPK) << FormatExplainTree(*plan);
    }
  }

  // 6. `WHERE ST_Equals(geom, $1)` WITHOUT `NULLS FIRST`:
  //    - `ST_Equals` is absorbed into `knn_window_atoms`, so its `0.005`
  //      heuristic selectivity bounds STR-Tree traversal (`window = 500` rows,
  //      unindexed residual `filter_selectivity = 1.0`) rather than inflating
  //      KNN expansion to `10 / 0.005 * 1.5 = 3000` rows. `KNN_TOPK` therefore
  //      legitimately beats `PREDICATE_FILTER + TopN` over 500 rows while
  //      setting `filter_excludes_empty == false`.
  //    - Combined with `OR ST_Intersects(geom, q)` (unabsorbed `OR` arm, still
  //      allowing `EMPTY` through the `ST_Equals(geom, $1)` arm), `KNN_TOPK` is
  //      chosen with `col_is_not_null == true && filter_excludes_empty == false`.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_nn WHERE ST_Equals(geom, $1) "
        "ORDER BY geom <-> " +
            q + " LIMIT 10",
        {}, 100000, {LogicalType::Geometry()});
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::KNN_TOPK);
    EXPECT_TRUE(scan->col_is_not_null);
    EXPECT_FALSE(scan->filter_excludes_empty);
    EXPECT_NEAR(scan->spatial_selectivity, 0.005, 1e-4);
    EXPECT_DOUBLE_EQ(scan->filter_selectivity, 1.0);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::TOP_N), nullptr);

    auto knn_plan = env.PlanSql(
        "SELECT id FROM places_nn WHERE ST_Equals(geom, $1) OR "
        "ST_Intersects(geom, " +
            q + ") ORDER BY geom <-> " + q + " LIMIT 10",
        {}, 100000, {LogicalType::Geometry()});
    const auto* knn_scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(knn_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(knn_scan, nullptr) << FormatExplainTree(*knn_plan);
    EXPECT_EQ(knn_scan->mode, SpatialScanMode::KNN_TOPK);
    EXPECT_TRUE(knn_scan->col_is_not_null);
    EXPECT_FALSE(knn_scan->filter_excludes_empty);
  }

  // 7. Nullable column + `WHERE ST_Intersects(geom, q)` under `NULLS FIRST` ->
  //    accepted (`RejectsNulls == true` and `filter_excludes_empty == true`)!
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_null WHERE ST_Intersects(geom, " + q +
        ") ORDER BY geom <-> " + q + " ASC NULLS FIRST LIMIT 10");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->col_is_not_null);
    EXPECT_TRUE(scan->filter_excludes_empty);
  }

  // 8. Static non-empty `WHERE ST_Equals(geom, 'POINT(1 2)')` under
  //    `NULLS FIRST` -> accepted! Seed a degenerate single-point cluster at
  //    `(1, 2)` (`sel = 0.25`) so `KNN_TOPK` legitimately beats `filter + TopN`
  //    and exercises `col_is_not_null && filter_excludes_empty`.
  {
    TableStats dense_stats;
    dense_stats.table_id = nullable_tbl.table->table_id;
    dense_stats.row_count = 10000;
    ColumnStats geom_cs;
    geom_cs.col_id = nullable_tbl.table->columns[3].col_id;
    geom_cs.ndv = 1;
    geom_cs.null_frac = 0.0;
    SpatialColumnStats ss;
    ss.sampled_non_empty = 10000;
    ss.sampled_empty = 0;
    ss.grid_extent = BBox2D{1.0, 2.0, 1.0, 2.0};
    ss.observed_extent = BBox2D{1.0, 2.0, 1.0, 2.0};
    ss.grid_nx = 1;
    ss.grid_ny = 1;
    ss.cell_counts = {10000.0f};
    geom_cs.spatial_stats = std::move(ss);
    dense_stats.column_stats.push_back(std::move(geom_cs));
    ASSERT_TRUE(env.catalog->UpdateTableStats(dense_stats).ok());

    auto plan =
        env.PlanSql("SELECT id FROM places_null WHERE ST_Equals(geom, " + q +
                    ") ORDER BY geom <-> " + q + " ASC NULLS FIRST LIMIT 10");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::KNN_TOPK);
    EXPECT_TRUE(scan->col_is_not_null);
    EXPECT_TRUE(scan->filter_excludes_empty);
  }
}

TEST(SpatialOptimizerTest, GucMvccDescWideOrAndTwoColGuards) {
  SpatialOptTestEnv env("rocksql_spatial_opt_gates");
  auto big = env.CreatePlacesTable("places_big", /*geom_nullable=*/false,
                                   /*add_second_geom=*/true);
  env.SeedStats(*big.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);
  ASSERT_GT(big.gist_created_commit_ts, 0u);

  const std::string q = "'POINT(1 2)'::geometry";

  // 1. `enable_spatial_indexscan = false` disables BOTH filter and KNN.
  {
    OptimizerConfig cfg;
    cfg.toggles.enable_spatial_indexscan = false;

    auto f_plan = env.PlanSql(
        "SELECT id FROM places_big WHERE ST_Intersects(geom, " + q + ")", cfg);
    EXPECT_EQ(
        FindNodeOfKind(f_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
        nullptr)
        << FormatExplainTree(*f_plan);

    auto k_plan = env.PlanSql(
        "SELECT id FROM places_big ORDER BY geom <-> " + q + " LIMIT 10", cfg);
    EXPECT_EQ(
        FindNodeOfKind(k_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
        nullptr)
        << FormatExplainTree(*k_plan);
  }

  // 2. `enable_indexscan = false` disables BOTH filter and KNN.
  {
    OptimizerConfig cfg;
    cfg.toggles.enable_indexscan = false;

    auto f_plan =
        env.PlanSql("SELECT id FROM places_big WHERE geom && " + q, cfg);
    EXPECT_EQ(
        FindNodeOfKind(f_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
        nullptr);

    auto k_plan = env.PlanSql(
        "SELECT id FROM places_big ORDER BY geom <-> " + q + " LIMIT 10", cfg);
    EXPECT_EQ(
        FindNodeOfKind(k_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
        nullptr);
  }

  // 3. MVCC snapshot visibility (`created_commit_ts > snapshot_read_ts`).
  {
    auto old_f = env.PlanSql(
        "SELECT id FROM places_big WHERE ST_Intersects(geom, " + q + ")", {},
        big.gist_created_commit_ts - 1u);
    EXPECT_EQ(FindNodeOfKind(old_f.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);

    auto old_k = env.PlanSql(
        "SELECT id FROM places_big ORDER BY geom <-> " + q + " LIMIT 10", {},
        big.gist_created_commit_ts - 1u);
    EXPECT_EQ(FindNodeOfKind(old_k.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);

    auto cur_k = env.PlanSql(
        "SELECT id FROM places_big ORDER BY geom <-> " + q + " LIMIT 10", {},
        big.gist_created_commit_ts);
    EXPECT_NE(FindNodeOfKind(cur_k.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);
  }

  // 4. `DESC` KNN stays on `TopN`.
  {
    auto d1 = env.PlanSql("SELECT id FROM places_big ORDER BY geom <-> " + q +
                          " DESC LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(d1.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);
    EXPECT_NE(FindNodeOfKind(d1.get(), PhysicalPlanKind::TOP_N), nullptr);

    auto d2 = env.PlanSql(
        "SELECT id FROM places_big ORDER BY ST_DistanceSphere(geom, "
        "'SRID=4326;POINT(1 2)'::geometry) DESC LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(d2.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);
  }

  // 5. Over-wide `OR` (> kMaxSpatialDnfBranches = 16) declines DNF pushdown
  //    and falls back cleanly to `SeqScan`.
  {
    std::string wide_or;
    for (int i = 0; i < 17; ++i) {
      if (i > 0) {
        wide_or += " OR ";
      }
      wide_or += "geom && 'POINT(" + std::to_string(i) + " 0)'::geometry";
    }
    auto wide_plan = env.PlanSql("SELECT id FROM places_big WHERE " + wide_or);
    EXPECT_EQ(
        FindNodeOfKind(wide_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
        nullptr)
        << FormatExplainTree(*wide_plan);
    EXPECT_NE(FindNodeOfKind(wide_plan.get(), PhysicalPlanKind::SEQ_SCAN),
              nullptr)
        << FormatExplainTree(*wide_plan);
  }

  // 6. Two-column predicate/distance (`ST_Intersects(geom, geom2)` /
  //    `ST_Distance(geom, geom2)`) declines index pushdown.
  {
    auto f2 = env.PlanSql(
        "SELECT id FROM places_big WHERE ST_Intersects(geom, geom2)");
    EXPECT_EQ(FindNodeOfKind(f2.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);

    auto k2 = env.PlanSql(
        "SELECT id FROM places_big ORDER BY ST_Distance(geom, geom2) LIMIT 10");
    EXPECT_EQ(FindNodeOfKind(k2.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr);
  }
}

TEST(SpatialOptimizerTest,
     SpatialGridSelectivityEstimatorAccuracyAndEdgeCases) {
  SpatialOptTestEnv env("rocksql_spatial_opt_grid_sel");
  auto created = env.CreatePlacesTable("places");
  const TableCatalogEntry& tbl = *created.table;

  auto estimate_where = [&](const std::string& where_sql,
                            const std::vector<LogicalType>& param_hints = {},
                            const std::vector<Value>* sample_params =
                                nullptr) -> double {
    const std::string sql = "SELECT id FROM places WHERE " + where_sql;
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    std::vector<LogicalType> out_param_types;
    auto bound =
        param_hints.empty()
            ? Binder::Bind(*stmts.value()[0], env.catalog->View())
            : Binder::BindWithParams(*stmts.value()[0], env.catalog->View(),
                                     param_hints, &out_param_types);
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();

    const LogicalPlanNode* cur = logical.value().get();
    while (cur != nullptr && cur->kind != LogicalPlanKind::FILTER) {
      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    EXPECT_NE(cur, nullptr) << sql;
    if (cur == nullptr || cur->children.empty()) {
      return -1.0;
    }
    const auto* flt = static_cast<const LogicalFilter*>(cur);

    OptimizerContext octx;
    octx.catalog = env.catalog->View();
    octx.snapshot_read_ts = 100000;
    octx.psp_sample_params = sample_params;

    const auto col_map =
        CostModel::ResolveLogicalColumnStatMap(*cur->children[0], octx);
    return CostModel::EstimateLogicalSelectivity(flt->predicate.get(), col_map,
                                                 SelectivityConfigFrom(octx));
  };

  auto seed_spatial_stats = [&](uint64_t row_count, double null_frac,
                                const SpatialColumnStats& ss) {
    TableStats stats;
    stats.table_id = tbl.table_id;
    stats.row_count = row_count;

    ColumnStats geom_cs;
    geom_cs.col_id = tbl.columns[3].col_id;
    geom_cs.null_frac = null_frac;
    geom_cs.ndv = row_count;
    geom_cs.spatial_stats = ss;
    stats.column_stats.push_back(std::move(geom_cs));

    ASSERT_TRUE(env.catalog->UpdateTableStats(stats).ok());
  };

  // 1. Hotspot vs sparse vs disjoint + topological factors on a 16x16 grid
  //    spanning [0, 160] x [0, 160] (cell size 10 x 10).
  {
    SpatialColumnStats ss;
    ss.sampled_non_empty = 10000;
    ss.sampled_empty = 0;
    ss.grid_extent = BBox2D{0.0, 0.0, 160.0, 160.0};
    ss.observed_extent = BBox2D{0.0, 0.0, 160.0, 160.0};
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.cell_counts.assign(256u, 0.0f);
    // Cell (2, 2) = [20, 30] x [20, 30] holds 5000 rows; (14, 14) = 50 rows.
    ss.cell_counts[2u * 16u + 2u] = 5000.0f;
    ss.cell_counts[14u * 16u + 14u] = 50.0f;
    const float rem = 4950.0f / 254.0f;
    for (size_t i = 0; i < ss.cell_counts.size(); ++i) {
      if (i != 2u * 16u + 2u && i != 14u * 16u + 14u) {
        ss.cell_counts[i] = rem;
      }
    }
    seed_spatial_stats(/*row_count=*/10000, /*null_frac=*/0.0, ss);

    const double floor_sel = 1.0 / 10000.0;
    const double disjoint_sel = estimate_where(
        "ST_Intersects(geom, "
        "'POLYGON((500 500,510 500,510 510,500 510,500 500))'::geometry)");
    EXPECT_NEAR(disjoint_sel, floor_sel, 1e-6);

    const double hotspot_sel = estimate_where(
        "geom && 'POLYGON((20 20,30 20,30 30,20 30,20 20))'::geometry");
    const double sparse_sel = estimate_where(
        "geom && 'POLYGON((140 140,150 140,150 150,140 150,140 "
        "140))'::geometry");
    EXPECT_NEAR(hotspot_sel, 0.50, 1e-3);
    EXPECT_NEAR(sparse_sel, 0.005, 1e-4);
    EXPECT_GT(hotspot_sel, sparse_sel * 50.0);

    // Topological refinement factors on the same hotspot cell.
    const double contains_sel = estimate_where(
        "ST_Contains(geom, "
        "'POLYGON((20 20,30 20,30 30,20 30,20 20))'::geometry)");
    const double touches_sel = estimate_where(
        "ST_Touches(geom, "
        "'POLYGON((20 20,30 20,30 30,20 30,20 20))'::geometry)");
    const double equals_sel = estimate_where(
        "ST_Equals(geom, "
        "'POLYGON((20 20,30 20,30 30,20 30,20 20))'::geometry)");
    EXPECT_NEAR(contains_sel, 0.50 * 0.75, 1e-3);
    EXPECT_NEAR(touches_sel, 0.50 * 0.50, 1e-3);
    EXPECT_NEAR(equals_sel, 0.50 * 0.25, 1e-3);

    // Euclidean ST_DWithin expands [25,25] by 5 -> covers cell [20,30]x[20,30].
    const double dwithin_sel =
        estimate_where("ST_DWithin(geom, 'POINT(25 25)'::geometry, 5.0)");
    EXPECT_NEAR(dwithin_sel, 0.50, 1e-3);

    // NULL query, NULL radius, and negative radius return exact floor 1/N.
    EXPECT_NEAR(estimate_where("ST_Intersects(geom, NULL::geometry)"),
                floor_sel, 1e-6);
    EXPECT_NEAR(estimate_where(
                    "ST_DWithin(geom, 'POINT(25 25)'::geometry, NULL::float8)"),
                floor_sel, 1e-6);
    EXPECT_NEAR(
        estimate_where("ST_DWithin(geom, 'POINT(25 25)'::geometry, -10.0)"),
        floor_sel, 1e-6);

    // NaN radius -> 0.05 heuristic; +Inf radius -> 1.0 - null_frac; EMPTY query
    // with +Inf radius still returns floor 1/N.
    EXPECT_NEAR(
        estimate_where(
            "ST_DWithin(geom, 'POINT(25 25)'::geometry, 'NaN'::float8)"),
        0.05, 1e-6);
    EXPECT_NEAR(
        estimate_where(
            "ST_DWithin(geom, 'POINT(25 25)'::geometry, 'Infinity'::float8)"),
        1.0, 1e-6);
    EXPECT_NEAR(
        estimate_where(
            "ST_DWithin(geom, 'POINT EMPTY'::geometry, 'Infinity'::float8)"),
        floor_sel, 1e-6);

    // Unresolvable generic $1 params fall back to predicate-class heuristics,
    // while sample_params resolve accurately to floor on disjoint query.
    EXPECT_NEAR(
        estimate_where("ST_Intersects(geom, $1)", {LogicalType::Geometry()}),
        0.05, 1e-6);
    EXPECT_NEAR(
        estimate_where("ST_Contains(geom, $1)", {LogicalType::Geometry()}),
        0.02, 1e-6);
    EXPECT_NEAR(
        estimate_where("ST_Equals(geom, $1)", {LogicalType::Geometry()}), 0.005,
        1e-6);

    const std::string far_rsg1 =
        geometry_codec::EncodePoint(999.0, 999.0, 0).value();
    const std::vector<Value> sample_far = {Value::MakeGeometry(far_rsg1)};
    EXPECT_NEAR(estimate_where("ST_Intersects(geom, $1)",
                               {LogicalType::Geometry()}, &sample_far),
                floor_sel, 1e-6);
  }

  // 2. Minkowski-sum expansion for point query over wide polygons (Review Focus
  //    #4), plus non-expansion on ST_Within / flipped ST_Contains / ST_Equals.
  {
    SpatialColumnStats ss;
    ss.sampled_non_empty = 10000;
    ss.sampled_empty = 0;
    ss.grid_extent = BBox2D{0.0, 0.0, 100.0, 100.0};
    ss.observed_extent = BBox2D{0.0, 0.0, 100.0, 100.0};
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.cell_counts.assign(256u, 10000.0f / 256.0f);
    ss.avg_bbox_width = 20.0;
    ss.avg_bbox_height = 20.0;
    seed_spatial_stats(/*row_count=*/10000, /*null_frac=*/0.0, ss);

    const double floor_sel = 1.0 / 10000.0;
    // Expanded point [50,50] -> [40,60] x [40,60] = 400 / 10000 = 0.04.
    const double pt_intersects_sel =
        estimate_where("ST_Intersects(geom, 'POINT(50 50)'::geometry)");
    EXPECT_NEAR(pt_intersects_sel, 0.04, 1e-3);
    EXPECT_GT(pt_intersects_sel, floor_sel * 100.0);

    const double pt_contains_sel =
        estimate_where("ST_Contains(geom, 'POINT(50 50)'::geometry)");
    EXPECT_NEAR(pt_contains_sel, 0.04 * 0.75, 1e-3);

    // Flipped ST_Contains('POINT(50 50)', geom) normalizes to WITHIN (col <= Q)
    // and must NOT Minkowski-expand, yielding floor selectivity.
    const double flipped_contains_sel =
        estimate_where("ST_Contains('POINT(50 50)'::geometry, geom)");
    EXPECT_NEAR(flipped_contains_sel, floor_sel, 1e-6);
    EXPECT_NEAR(estimate_where("ST_Within(geom, 'POINT(50 50)'::geometry)"),
                floor_sel, 1e-6);
    EXPECT_NEAR(estimate_where("ST_Equals(geom, 'POINT(50 50)'::geometry)"),
                floor_sel, 1e-6);
  }

  // 3. Antimeridian ST_DWithinSphere splits across +/-180 without double
  //    counting, ST_Equals(EMPTY) uses sampled_empty ratio, and null_frac
  //    scales selectivities cleanly.
  {
    SpatialColumnStats ss;
    ss.sampled_non_empty = 900;
    ss.sampled_empty = 100;
    ss.grid_extent = BBox2D{-180.0, -90.0, 180.0, 90.0};
    ss.observed_extent = BBox2D{-180.0, -90.0, 180.0, 90.0};
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.cell_counts.assign(256u, 900.0f / 256.0f);
    ss.uniform_srid = 4326;
    seed_spatial_stats(/*row_count=*/10000, /*null_frac=*/0.2, ss);

    const double eq_empty_sel =
        estimate_where("ST_Equals(geom, 'POINT EMPTY'::geometry)");
    EXPECT_NEAR(eq_empty_sel, (100.0 / 1000.0) * 0.8, 1e-6);

    const double inter_empty_sel =
        estimate_where("ST_Intersects(geom, 'POINT EMPTY'::geometry)");
    EXPECT_NEAR(inter_empty_sel, 1.0 / 10000.0, 1e-6);

    const double am_sel = estimate_where(
        "ST_DWithinSphere(geom, 'SRID=4326;POINT(179.5 0)'::geometry, "
        "200000.0)");
    const double mid_sel = estimate_where(
        "ST_DWithinSphere(geom, 'SRID=4326;POINT(0 0)'::geometry, 200000.0)");
    EXPECT_GT(am_sel, 1.0 / 10000.0);
    EXPECT_LE(am_sel, 0.8);
    EXPECT_NEAR(am_sel, mid_sel, 1e-3);

    // Out-of-range geographic query falls back cleanly to heuristic * non_null.
    const double bad_geo_sel = estimate_where(
        "ST_DWithinSphere(geom, 'SRID=4326;POINT(200 0)'::geometry, 1000.0)");
    EXPECT_NEAR(bad_geo_sel, 0.05 * 0.8, 1e-6);

    // +Inf radius caps cleanly at 1.0 - null_frac = 0.8.
    EXPECT_NEAR(
        estimate_where("ST_DWithinSphere(geom, "
                       "'SRID=4326;POINT(0 0)'::geometry, 'Infinity'::float8)"),
        0.8, 1e-6);

    // All-EMPTY column with +Inf radius returns clamped floor 1/N.
    SpatialColumnStats empty_ss;
    empty_ss.sampled_non_empty = 0;
    empty_ss.sampled_empty = 500;
    seed_spatial_stats(/*row_count=*/10000, /*null_frac=*/0.0, empty_ss);
    EXPECT_NEAR(estimate_where("ST_DWithin(geom, 'POINT(0 0)'::geometry, "
                               "'Infinity'::float8)"),
                1.0 / 10000.0, 1e-6);

    // 100% NULL column clamps all floor paths cleanly to 0.0.
    seed_spatial_stats(/*row_count=*/10000, /*null_frac=*/1.0, ss);
    EXPECT_DOUBLE_EQ(estimate_where("ST_Intersects(geom, NULL::geometry)"),
                     0.0);
    EXPECT_DOUBLE_EQ(
        estimate_where("ST_DWithin(geom, 'POINT(0 0)'::geometry, -1.0)"), 0.0);
    EXPECT_DOUBLE_EQ(
        estimate_where("ST_Intersects(geom, 'POINT EMPTY'::geometry)"), 0.0);
    EXPECT_DOUBLE_EQ(estimate_where("ST_DWithin(geom, 'POINT(0 0)'::geometry, "
                                    "'Infinity'::float8)"),
                     0.0);
  }
}

TEST(SpatialOptimizerTest,
     UnifiedHtapThreeWayCboCrossoverAndPaxZoneMapEstimate) {
  SpatialOptTestEnv env("rocksql_spatial_opt_htap_crossover");

  auto attach_ready_pax = [&](uint32_t table_id, uint32_t rg_rows) {
    const uint64_t rid = env.catalog->AllocateSidecarArtifactId().value();
    auto ddl_txn = env.txn_mgr->Begin(IsolationLevel::READ_COMMITTED);
    auto cur = env.catalog->GetTableById(table_id, {ddl_txn.get()}).value();
    auto updated = std::make_shared<TableCatalogEntry>(*cur);
    updated->columnar_mode = ColumnarStorageMode::REPLICA;
    updated->columnar_options = ColumnarStorageOptions{
        .row_group_target_rows = rg_rows,
    };
    updated->columnar_replica = ColumnarReplicaRuntime{
        .replica_id = rid,
        .state = ColumnarReplicaState::READY,
    };
    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    ASSERT_TRUE(
        env.catalog->StageTableMutationInTxn(ddl_txn.get(), updated, flags)
            .ok());
    ASSERT_TRUE(env.txn_mgr->Commit(ddl_txn.get(), env.catalog.get()).ok());
  };

  auto seed_uniform_50k = [&](const TableCatalogEntry& tbl) {
    TableStats stats;
    stats.table_id = tbl.table_id;
    stats.row_count = 50000;

    ColumnStats id_cs;
    id_cs.col_id = tbl.columns[0].col_id;
    id_cs.ndv = 50000;
    id_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(id_cs));

    ColumnStats cat_cs;
    cat_cs.col_id = tbl.columns[2].col_id;
    cat_cs.ndv = 100;
    cat_cs.null_frac = 0.0;
    stats.column_stats.push_back(std::move(cat_cs));

    ColumnStats geom_cs;
    geom_cs.col_id = tbl.columns[3].col_id;
    geom_cs.ndv = 50000;
    geom_cs.null_frac = 0.0;
    SpatialColumnStats ss;
    ss.sampled_non_empty = 8192;
    ss.sampled_empty = 0;
    ss.grid_extent = BBox2D{0.0, 0.0, 100.0, 100.0};
    ss.observed_extent = BBox2D{0.0, 0.0, 100.0, 100.0};
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.cell_counts.assign(256u, 8192.0f / 256.0f);
    geom_cs.spatial_stats = std::move(ss);
    stats.column_stats.push_back(std::move(geom_cs));

    ASSERT_TRUE(env.catalog->UpdateTableStats(stats).ok());
  };

  // Table A: BOTH READY columnar replica (rg=16384) AND GiST spatial index.
  auto htap = env.CreatePlacesTable("places_htap");
  attach_ready_pax(htap.table->table_id, /*rg_rows=*/16384);
  seed_uniform_50k(*htap.table);

  // 1. Tight selective viewport (sel ~ 0.0049) chooses SpatialIndexScan.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_htap WHERE ST_Intersects(geom, "
        "'POLYGON((10 10,17 10,17 17,10 17,10 10))'::geometry)");
    const auto* sscan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(sscan, nullptr) << FormatExplainTree(*plan);
    EXPECT_NEAR(sscan->spatial_selectivity, 0.0049, 1e-3);
  }

  // 2. Broad continent-wide query (sel ~ 0.7225) chooses SeqScan (columnar).
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_htap WHERE ST_Intersects(geom, "
        "'POLYGON((5 5,90 5,90 90,5 90,5 5))'::geometry)");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
              nullptr)
        << FormatExplainTree(*plan);
    const auto* seq = static_cast<const PhysicalSeqScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SEQ_SCAN));
    ASSERT_NE(seq, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(seq->scan_format, StorageFormat::COLUMNAR_PAX)
        << FormatExplainTree(*plan);
  }

  // 2b. Mixed spatial + selective non-spatial OR arms must NOT fold `cat`
  //     selectivity into `spatial_selectivity`: on broad boxes it stays on
  //     `SeqScan (columnar)`, and when forced to `SpatialIndexScan` retains
  //     high `spatial_selectivity` while pushing `cat`'s remainder into
  //     `filter_selectivity`.
  {
    const std::string mixed_or_sql =
        "SELECT id FROM places_htap WHERE "
        "(ST_Intersects(geom, 'POLYGON((0 0,60 0,60 60,0 60,0 0))'::geometry) "
        "AND cat = 'a') OR "
        "(ST_Intersects(geom, "
        "'POLYGON((40 40,100 40,100 100,40 100,40 40))'::geometry) "
        "AND cat = 'b')";
    auto auto_plan = env.PlanSql(mixed_or_sql);
    EXPECT_EQ(
        FindNodeOfKind(auto_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN),
        nullptr)
        << FormatExplainTree(*auto_plan);
    const auto* seq = static_cast<const PhysicalSeqScanNode*>(
        FindNodeOfKind(auto_plan.get(), PhysicalPlanKind::SEQ_SCAN));
    ASSERT_NE(seq, nullptr) << FormatExplainTree(*auto_plan);
    EXPECT_EQ(seq->scan_format, StorageFormat::COLUMNAR_PAX)
        << FormatExplainTree(*auto_plan);

    OptimizerConfig force_spatial_cfg;
    force_spatial_cfg.toggles.enable_columnar_scan = false;
    force_spatial_cfg.toggles.enable_seqscan = false;
    auto forced_plan = env.PlanSql(mixed_or_sql, force_spatial_cfg);
    const auto* sscan =
        static_cast<const PhysicalSpatialIndexScanNode*>(FindNodeOfKind(
            forced_plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(sscan, nullptr) << FormatExplainTree(*forced_plan);
    EXPECT_GT(sscan->spatial_selectivity, 0.50);
    EXPECT_LT(sscan->filter_selectivity, 0.10);
  }

  // Table B: PAX-only table (NO GiST index) for ZoneMap skip ratio estimate.
  CreateTableRequest req;
  req.schema_name = "public";
  req.table_name = "places_pax_only";
  req.columns = {
      MakeCol("id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol("tenant_id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol("cat", LogicalType{TypeId::TEXT}, /*nullable=*/false),
      MakeCol("geom", LogicalType::Geometry(), /*nullable=*/true),
  };
  req.pk_column_names = {"id"};
  auto pax_tbl_res =
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), req);
  ASSERT_TRUE(pax_tbl_res.ok()) << pax_tbl_res.status().message();
  attach_ready_pax(pax_tbl_res.value()->table_id, /*rg_rows=*/16384);
  seed_uniform_50k(*pax_tbl_res.value());

  // 3. Medium-selectivity spatial predicate stamps estimated_zonemap_skip_ratio > 0.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_pax_only WHERE ST_Intersects(geom, "
        "'POLYGON((10 10,55 10,55 55,10 55,10 10))'::geometry)");
    const auto* seq = static_cast<const PhysicalSeqScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SEQ_SCAN));
    ASSERT_NE(seq, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(seq->scan_format, StorageFormat::COLUMNAR_PAX)
        << FormatExplainTree(*plan);
    EXPECT_GT(seq->estimated_zonemap_skip_ratio, 0.0);
  }

  // 4. Non-pushable ST_Disjoint must NOT stamp spatial ZoneMap skip ratio.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_pax_only WHERE ST_Disjoint(geom, "
        "'POLYGON((10 10,55 10,55 55,10 55,10 10))'::geometry)");
    const auto* seq = static_cast<const PhysicalSeqScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SEQ_SCAN));
    ASSERT_NE(seq, nullptr) << FormatExplainTree(*plan);
    EXPECT_DOUBLE_EQ(seq->estimated_zonemap_skip_ratio, 0.0);
  }
}

TEST(SpatialOptimizerTest, SpatialJoin2dGridSelectivityAccuracy) {
  SpatialOptTestEnv env("rocksql_spatial_opt_join_grid_sel");

  auto create_join_tbl =
      [&](const std::string& name) -> std::shared_ptr<const TableCatalogEntry> {
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = name;
    req.columns = {
        MakeCol("id", LogicalType{TypeId::INT4}, /*nullable=*/false),
        MakeCol("rad", LogicalType{TypeId::FLOAT8}, /*nullable=*/false),
        MakeCol("geom", LogicalType::Geometry(), /*nullable=*/true),
    };
    req.pk_column_names = {"id"};
    auto res = test_helpers::TestCreateTable(env.catalog.get(),
                                             env.txn_mgr.get(), req);
    EXPECT_TRUE(res.ok()) << res.status().message();
    return res.value();
  };

  auto tbl_a = create_join_tbl("sj_a");
  auto tbl_b = create_join_tbl("sj_b");

  auto seed_grid = [&](const TableCatalogEntry& tbl, uint64_t row_count,
                       double null_frac,
                       const std::optional<SpatialColumnStats>& ss) {
    TableStats stats;
    stats.table_id = tbl.table_id;
    stats.row_count = row_count;
    ColumnStats geom_cs;
    geom_cs.col_id = tbl.columns[2].col_id;
    geom_cs.null_frac = null_frac;
    geom_cs.ndv = row_count;
    geom_cs.spatial_stats = ss;
    stats.column_stats.push_back(std::move(geom_cs));
    ASSERT_TRUE(env.catalog->UpdateTableStats(stats).ok());
  };

  auto make_uniform_grid = [](const BBox2D& ext, uint64_t non_empty,
                              uint64_t empty, double avg_w = 0.0,
                              double avg_h = 0.0,
                              int32_t srid = 0) -> SpatialColumnStats {
    SpatialColumnStats ss;
    ss.sampled_non_empty = non_empty;
    ss.sampled_empty = empty;
    ss.grid_extent = ext;
    ss.observed_extent = ext;
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.avg_bbox_width = avg_w;
    ss.avg_bbox_height = avg_h;
    ss.uniform_srid = srid;
    ss.cell_counts.assign(256u, static_cast<float>(non_empty) / 256.0f);
    return ss;
  };

  auto make_quadrant_grid = [](const BBox2D& ext, bool lower_left,
                               uint64_t non_empty) -> SpatialColumnStats {
    SpatialColumnStats ss;
    ss.sampled_non_empty = non_empty;
    ss.sampled_empty = 0;
    ss.grid_extent = ext;
    ss.observed_extent = ext;
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.cell_counts.assign(256u, 0.0f);
    const uint32_t y_lo = lower_left ? 0u : 8u;
    const uint32_t y_hi = lower_left ? 8u : 16u;
    const uint32_t x_lo = lower_left ? 0u : 8u;
    const uint32_t x_hi = lower_left ? 8u : 16u;
    const float per_cell = static_cast<float>(non_empty) / 64.0f;
    for (uint32_t iy = y_lo; iy < y_hi; ++iy) {
      for (uint32_t ix = x_lo; ix < x_hi; ++ix) {
        ss.cell_counts[iy * 16u + ix] = per_cell;
      }
    }
    return ss;
  };

  auto estimate_join_on = [&](const std::string& on_sql) -> double {
    const std::string sql = "SELECT a.id FROM sj_a a JOIN sj_b b ON " + on_sql;
    auto stmts = Parser::Parse(sql);
    EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
    auto bound = Binder::Bind(*stmts.value()[0], env.catalog->View());
    EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();

    const LogicalPlanNode* cur = logical.value().get();
    while (cur != nullptr && cur->kind != LogicalPlanKind::JOIN) {
      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    EXPECT_NE(cur, nullptr) << sql;
    if (cur == nullptr || cur->children.size() < 2) {
      return -1.0;
    }
    const auto* join = static_cast<const LogicalJoin*>(cur);
    EXPECT_NE(join->condition, nullptr) << sql;

    OptimizerContext octx;
    octx.catalog = env.catalog->View();
    octx.snapshot_read_ts = 100000;

    auto combined =
        CostModel::ResolveLogicalColumnStatMap(*join->children[0], octx);
    auto r_map =
        CostModel::ResolveLogicalColumnStatMap(*join->children[1], octx);
    combined.insert(r_map.begin(), r_map.end());
    return CostModel::EstimateLogicalSelectivity(
        join->condition.get(), combined, SelectivityConfigFrom(octx));
  };

  // 1. Disjoint observed extents -> near-zero floor (<= 1e-5).
  seed_grid(*tbl_a, 10000, 0.0,
            make_uniform_grid(BBox2D{0.0, 0.0, 10.0, 10.0}, 10000, 0));
  seed_grid(*tbl_b, 10000, 0.0,
            make_uniform_grid(BBox2D{100.0, 100.0, 110.0, 110.0}, 10000, 0));
  {
    const double disjoint_sel =
        estimate_join_on("ST_Intersects(a.geom, b.geom)");
    EXPECT_LE(disjoint_sel, 1e-5);
    EXPECT_GT(disjoint_sel, 0.0);

    // Verify `EstimateJoinStepLogical` (`selectivity_join_index.cpp`) picks up
    // the 2D Grid x 2D Grid selectivity automatically.
    const std::string sql =
        "SELECT a.id FROM sj_a a JOIN sj_b b ON ST_Intersects(a.geom, b.geom)";
    auto stmts = Parser::Parse(sql);
    ASSERT_TRUE(stmts.ok());
    auto bound = Binder::Bind(*stmts.value()[0], env.catalog->View());
    ASSERT_TRUE(bound.ok());
    auto logical = Planner::CreateLogicalPlan(*bound.value());
    ASSERT_TRUE(logical.ok());
    const LogicalPlanNode* cur = logical.value().get();
    while (cur != nullptr && cur->kind != LogicalPlanKind::JOIN) {
      cur = cur->children.empty() ? nullptr : cur->children[0].get();
    }
    ASSERT_NE(cur, nullptr);
    const auto* join = static_cast<const LogicalJoin*>(cur);
    OptimizerContext octx;
    octx.catalog = env.catalog->View();
    octx.snapshot_read_ts = 100000;
    auto combined =
        CostModel::ResolveLogicalColumnStatMap(*join->children[0], octx);
    auto r_map =
        CostModel::ResolveLogicalColumnStatMap(*join->children[1], octx);
    combined.insert(r_map.begin(), r_map.end());
    const CostEstimate step_est = optimizer_detail::EstimateJoinStepLogical(
        JoinType::INNER, CostEstimate{10000.0, 10000.0, 0.0},
        CostEstimate{10000.0, 10000.0, 0.0}, join->condition.get(), combined,
        /*is_hash_join=*/false, kDefaultCostParameters,
        SelectivityConfigFrom(octx));
    EXPECT_NEAR(step_est.rows, 10000.0 * 10000.0 * disjoint_sel, 1.0);
  }

  // 2. Identical uniform point grids with ST_DWithin(a.geom, b.geom, r) scales
  //    monotonically with r (neg r -> floor, small r << large r < +Inf).
  seed_grid(*tbl_a, 10000, 0.0,
            make_uniform_grid(BBox2D{0.0, 0.0, 100.0, 100.0}, 10000, 0));
  seed_grid(*tbl_b, 10000, 0.0,
            make_uniform_grid(BBox2D{0.0, 0.0, 100.0, 100.0}, 10000, 0));
  {
    const double neg_r = estimate_join_on("ST_DWithin(a.geom, b.geom, -5.0)");
    const double zero_r = estimate_join_on("ST_DWithin(a.geom, b.geom, 0.0)");
    const double small_r = estimate_join_on("ST_DWithin(a.geom, b.geom, 1.0)");
    const double large_r = estimate_join_on("ST_DWithin(a.geom, b.geom, 20.0)");
    const double inf_r =
        estimate_join_on("ST_DWithin(a.geom, b.geom, 'Infinity'::float8)");
    EXPECT_LE(neg_r, 1e-5);
    EXPECT_LE(neg_r, zero_r);
    EXPECT_LT(zero_r, small_r);
    EXPECT_LT(small_r * 10.0, large_r);
    EXPECT_LT(large_r, inf_r);
    EXPECT_NEAR(inf_r, 1.0, 1e-6);
  }

  // 3. Point-vs-polygon ST_Intersects reflects polygon avg_bbox_width/height
  //    Minkowski area (~(20/100)^2 = 0.04 on [0,100]^2).
  seed_grid(*tbl_a, 10000, 0.0,
            make_uniform_grid(BBox2D{0.0, 0.0, 100.0, 100.0}, 10000, 0,
                              /*avg_w=*/0.0, /*avg_h=*/0.0));
  seed_grid(*tbl_b, 10000, 0.0,
            make_uniform_grid(BBox2D{0.0, 0.0, 100.0, 100.0}, 10000, 0,
                              /*avg_w=*/20.0, /*avg_h=*/20.0));
  {
    const double pip_sel = estimate_join_on("ST_Intersects(a.geom, b.geom)");
    EXPECT_GT(pip_sel, 0.01);
    EXPECT_LT(pip_sel, 0.15);
    EXPECT_NEAR(pip_sel, 0.04, 0.02);
  }

  // 4. Skewed/clustered grids in the same quadrant yield much higher
  //    selectivity than opposite quadrants.
  seed_grid(*tbl_a, 10000, 0.0,
            make_quadrant_grid(BBox2D{0.0, 0.0, 100.0, 100.0},
                               /*lower_left=*/true, 10000));
  seed_grid(*tbl_b, 10000, 0.0,
            make_quadrant_grid(BBox2D{0.0, 0.0, 100.0, 100.0},
                               /*lower_left=*/true, 10000));
  const double same_quad_sel =
      estimate_join_on("ST_DWithin(a.geom, b.geom, 2.0)");
  seed_grid(*tbl_b, 10000, 0.0,
            make_quadrant_grid(BBox2D{0.0, 0.0, 100.0, 100.0},
                               /*lower_left=*/false, 10000));
  const double opp_quad_sel =
      estimate_join_on("ST_DWithin(a.geom, b.geom, 2.0)");
  EXPECT_GT(same_quad_sel, opp_quad_sel * 20.0);

  // 5. Antimeridian ST_DWithinSphere across +/-179.9 detects wrap-around.
  seed_grid(*tbl_a, 10000, 0.0,
            make_uniform_grid(BBox2D{179.85, -0.05, 179.95, 0.05}, 10000, 0,
                              0.0, 0.0, 4326));
  seed_grid(*tbl_b, 10000, 0.0,
            make_uniform_grid(BBox2D{-179.95, -0.05, -179.85, 0.05}, 10000, 0,
                              0.0, 0.0, 4326));
  {
    const double wrap_hit =
        estimate_join_on("ST_DWithinSphere(a.geom, b.geom, 50000.0)");
    const double wrap_miss =
        estimate_join_on("ST_DWithinSphere(a.geom, b.geom, 1000.0)");
    EXPECT_GT(wrap_hit, 0.5);
    EXPECT_LE(wrap_miss, 1e-5);
  }

  // 6. ST_Equals on empty-only grids reflects empty_frac_a * empty_frac_b;
  //    100% NULL side yields 0.0.
  {
    SpatialColumnStats empty_a;
    empty_a.sampled_non_empty = 0;
    empty_a.sampled_empty = 500;
    SpatialColumnStats empty_b;
    empty_b.sampled_non_empty = 0;
    empty_b.sampled_empty = 500;
    seed_grid(*tbl_a, 10000, 0.2, empty_a);
    seed_grid(*tbl_b, 10000, 0.5, empty_b);
    EXPECT_NEAR(estimate_join_on("ST_Equals(a.geom, b.geom)"), 0.8 * 0.5, 1e-6);
    EXPECT_LE(estimate_join_on("ST_Intersects(a.geom, b.geom)"), 1e-5);

    seed_grid(*tbl_a, 10000, 1.0, empty_a);
    EXPECT_DOUBLE_EQ(estimate_join_on("ST_Equals(a.geom, b.geom)"), 0.0);
    EXPECT_DOUBLE_EQ(estimate_join_on("ST_Intersects(a.geom, b.geom)"), 0.0);
  }

  // 7. Missing SpatialColumnStats or non-constant column radius falls back
  //    cleanly to SpatialPredicateHeuristic(kind) * non_null.
  seed_grid(*tbl_a, 10000, 0.2, std::nullopt);
  seed_grid(*tbl_b, 10000, 0.0,
            make_uniform_grid(BBox2D{0.0, 0.0, 100.0, 100.0}, 10000, 0));
  EXPECT_NEAR(estimate_join_on("ST_Intersects(a.geom, b.geom)"), 0.05 * 0.8,
              1e-6);
  EXPECT_NEAR(estimate_join_on("ST_Contains(a.geom, b.geom)"), 0.02 * 0.8,
              1e-6);
  EXPECT_NEAR(estimate_join_on("ST_Equals(a.geom, b.geom)"), 0.005 * 0.8, 1e-6);

  seed_grid(*tbl_a, 10000, 0.2,
            make_uniform_grid(BBox2D{0.0, 0.0, 100.0, 100.0}, 10000, 0));
  EXPECT_NEAR(estimate_join_on("ST_DWithin(a.geom, b.geom, b.rad)"), 0.05 * 0.8,
              1e-6);

  // 8. Overflow safety on extreme finite extents `[-1e308, 1e308]`.
  seed_grid(*tbl_a, 10000, 0.0,
            make_uniform_grid(BBox2D{-1e308, -1e308, 1e308, 1e308}, 10000, 0,
                              1e308, 1e308));
  seed_grid(*tbl_b, 10000, 0.0,
            make_uniform_grid(BBox2D{-1e308, -1e308, 1e308, 1e308}, 10000, 0,
                              1e308, 1e308));
  {
    const double extreme_sel =
        estimate_join_on("ST_Intersects(a.geom, b.geom)");
    EXPECT_TRUE(std::isfinite(extreme_sel));
    EXPECT_GE(extreme_sel, 0.0);
    EXPECT_LE(extreme_sel, 1.0);
  }
}

TEST(SpatialOptimizerTest, EstimateSpatialJoinCostScalingAndSpill) {
  const CostParameters params = kDefaultCostParameters;

  // 1. Selective medium/large spatial join beats NLJ decisively; tiny 2x2 stays
  //    cheaper on NLJ.
  {
    const CostEstimate b_tiny{2.0, 2.0, 0.0};
    const CostEstimate p_tiny{2.0, 2.0, 0.0};
    const double nlj_tiny =
        b_tiny.cost + p_tiny.cost + 2.0 * 2.0 * params.nlj_pair_cost;
    const CostEstimate sj_tiny = CostModel::EstimateSpatialJoinCost(
        /*build_outer=*/false, SpatialPredKind::INTERSECTS, b_tiny, p_tiny,
        /*out_rows=*/0.2, params, 64.0, 64.0, kDefaultWorkMemBytes, 1, false);
    EXPECT_GT(sj_tiny.cost, nlj_tiny);

    const CostEstimate b_med{2000.0, 2000.0, 0.0};
    const CostEstimate p_med{20000.0, 20000.0, 0.0};
    const double nlj_med =
        b_med.cost + p_med.cost + 2000.0 * 20000.0 * params.nlj_pair_cost;
    const CostEstimate sj_med = CostModel::EstimateSpatialJoinCost(
        /*build_outer=*/false, SpatialPredKind::INTERSECTS, b_med, p_med,
        /*out_rows=*/20000.0, params, 64.0, 64.0, 64ULL * 1024ULL * 1024ULL, 1,
        false);
    EXPECT_LT(sj_med.cost * 50.0, nlj_med);
  }

  // 2. Spill threshold (`est_build_bytes > 1.5 * block_budget`) reports
  //    `*out_spilled = true` and adds spill I/O cost.
  {
    constexpr uint64_t kWorkMem = 64ULL * 1024ULL;
    const double block_budget = static_cast<double>(kWorkMem / 4);
    const double row_bytes = 64.0 + 96.0;
    const double fit_rows = std::floor((1.5 * block_budget) / row_bytes);
    const double spill_rows = fit_rows + 1.0;

    bool fit_spilled = true;
    const CostEstimate fit_est = CostModel::EstimateSpatialJoinCost(
        false, SpatialPredKind::INTERSECTS,
        CostEstimate{fit_rows, fit_rows, 0.0},
        CostEstimate{1000.0, 1000.0, 0.0}, 1000.0, params, 64.0, 64.0, kWorkMem,
        1, false, &fit_spilled);
    EXPECT_FALSE(fit_spilled);

    bool did_spill = false;
    const CostEstimate spill_est = CostModel::EstimateSpatialJoinCost(
        false, SpatialPredKind::INTERSECTS,
        CostEstimate{spill_rows, spill_rows, 0.0},
        CostEstimate{1000.0, 1000.0, 0.0}, 1000.0, params, 64.0, 64.0, kWorkMem,
        1, false, &did_spill);
    EXPECT_TRUE(did_spill);
    EXPECT_GT(spill_est.cost, fit_est.cost);
  }

  // 3. Parallel probe speedup engages strictly when
  //    `!build_outer && !spilled && probe_parallel_eligible && workers > 1`.
  {
    const CostEstimate b_est{2000.0, 2000.0, 0.0};
    const CostEstimate p_est{20000.0, 20000.0, 0.0};
    const CostEstimate serial_est = CostModel::EstimateSpatialJoinCost(
        /*build_outer=*/false, SpatialPredKind::INTERSECTS, b_est, p_est,
        20000.0, params, 128.0, 64.0, 64ULL * 1024ULL * 1024ULL, 1, true);
    const CostEstimate par_est = CostModel::EstimateSpatialJoinCost(
        /*build_outer=*/false, SpatialPredKind::INTERSECTS, b_est, p_est,
        20000.0, params, 128.0, 64.0, 64ULL * 1024ULL * 1024ULL, 4, true);
    EXPECT_LT(par_est.cost, serial_est.cost);

    const CostEstimate build_outer_serial = CostModel::EstimateSpatialJoinCost(
        /*build_outer=*/true, SpatialPredKind::INTERSECTS, b_est, p_est,
        20000.0, params, 128.0, 64.0, 64ULL * 1024ULL * 1024ULL, 1, true);
    const CostEstimate build_outer_par = CostModel::EstimateSpatialJoinCost(
        /*build_outer=*/true, SpatialPredKind::INTERSECTS, b_est, p_est,
        20000.0, params, 128.0, 64.0, 64ULL * 1024ULL * 1024ULL, 4, true);
    EXPECT_DOUBLE_EQ(build_outer_serial.cost,
                     serial_est.cost + 2000.0 * params.join_output_row_cost);
    EXPECT_DOUBLE_EQ(build_outer_par.cost, build_outer_serial.cost);

    bool spilled = false;
    const CostEstimate spill_serial = CostModel::EstimateSpatialJoinCost(
        false, SpatialPredKind::INTERSECTS, b_est, p_est, 20000.0, params,
        128.0, 64.0, 64ULL * 1024ULL, 1, true, &spilled);
    ASSERT_TRUE(spilled);
    const CostEstimate spill_par = CostModel::EstimateSpatialJoinCost(
        false, SpatialPredKind::INTERSECTS, b_est, p_est, 20000.0, params,
        128.0, 64.0, 64ULL * 1024ULL, 4, true);
    EXPECT_DOUBLE_EQ(spill_par.cost, spill_serial.cost);
  }

  // 4. `EstimatePhysicalNode(SPATIAL_JOIN)` matches `EstimateSpatialJoinCost`
  //    identically across flipped `LEFT` (`build_outer = true`) and `RIGHT`
  //    (`build_outer = false`) orientations, and `PhysicalSubtreeHasParallelSource`
  //    honors `build_outer` and spill limits.
  {
    OptimizerContext octx;
    octx.config.max_parallel_workers = 4;
    octx.config.work_mem_bytes = 64ULL * 1024ULL * 1024ULL;

    for (JoinType jt : {JoinType::LEFT, JoinType::RIGHT}) {
      auto build = std::make_unique<PhysicalSeqScanNode>(
          nullptr, std::vector<uint32_t>{},
          std::vector<ColumnSchema>{{"g_b", LogicalType::Geometry()}});
      build->estimated_rows = 2000.0;
      build->estimated_cost = 2000.0;
      build->estimated_startup_cost = 0.0;
      build->estimated_row_width_bytes = 128.0;

      auto probe = std::make_unique<PhysicalSeqScanNode>(
          nullptr, std::vector<uint32_t>{},
          std::vector<ColumnSchema>{{"g_p", LogicalType::Geometry()}});
      probe->estimated_rows = 20000.0;
      probe->estimated_cost = 20000.0;
      probe->estimated_startup_cost = 0.0;
      probe->estimated_row_width_bytes = 64.0;

      const CostEstimate b_est{build->estimated_rows, build->estimated_cost,
                               build->estimated_startup_cost};
      const CostEstimate p_est{probe->estimated_rows, probe->estimated_cost,
                               probe->estimated_startup_cost};

      auto sj = std::make_unique<PhysicalSpatialJoinNode>(
          jt, SpatialPredKind::INTERSECTS,
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType::Geometry(),
                                                  "g_b"),
          std::make_unique<PhysicalColumnRefExpr>(0, LogicalType::Geometry(),
                                                  "g_p"),
          nullptr, nullptr, /*output_build_first=*/true,
          std::vector<ColumnSchema>{{"g_b", LogicalType::Geometry()},
                                    {"g_p", LogicalType::Geometry()}},
          std::move(build), std::move(probe));

      const CostEstimate phys_est = CostModel::EstimatePhysicalNode(*sj, octx);
      bool spilled = true;
      const bool build_outer = (jt == JoinType::LEFT);
      const CostEstimate direct_est = CostModel::EstimateSpatialJoinCost(
          build_outer, SpatialPredKind::INTERSECTS, b_est, p_est, phys_est.rows,
          params, 128.0, 64.0, octx.config.work_mem_bytes,
          octx.config.max_parallel_workers, /*probe_parallel_eligible=*/true,
          &spilled);
      EXPECT_FALSE(spilled);
      EXPECT_DOUBLE_EQ(phys_est.cost, direct_est.cost);
      EXPECT_DOUBLE_EQ(phys_est.startup_cost, direct_est.startup_cost);
      EXPECT_EQ(CostModel::PhysicalSubtreeHasParallelSource(*sj, &octx),
                !build_outer);

      OptimizerContext tight_ctx = octx;
      tight_ctx.config.work_mem_bytes = 64ULL * 1024ULL;
      EXPECT_FALSE(
          CostModel::PhysicalSubtreeHasParallelSource(*sj, &tight_ctx));
    }
  }
}

namespace {

struct SpatialJoinTableInfo {
  std::shared_ptr<const TableCatalogEntry> table;
};

SpatialJoinTableInfo CreateSpatialJoinTable(SpatialOptTestEnv& env,
                                            const std::string& table_name,
                                            GeometrySubtype subtype,
                                            int32_t srid, uint64_t row_count,
                                            uint64_t region_ndv,
                                            bool seed_spatial_grid = false) {
  CreateTableRequest req;
  req.schema_name = "public";
  req.table_name = table_name;
  req.columns = {
      MakeCol("id", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol("region", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol("hi_key", LogicalType{TypeId::INT4}, /*nullable=*/false),
      MakeCol("r", LogicalType{TypeId::FLOAT8}, /*nullable=*/true),
      MakeCol("g", LogicalType::Geometry(subtype, srid), /*nullable=*/true),
  };
  req.pk_column_names = {"id"};

  auto tbl_res =
      test_helpers::TestCreateTable(env.catalog.get(), env.txn_mgr.get(), req);
  EXPECT_TRUE(tbl_res.ok()) << tbl_res.status().message();
  auto tbl = env.catalog->GetTableById(tbl_res.value()->table_id).value();

  TableStats stats;
  stats.table_id = tbl->table_id;
  stats.row_count = row_count;

  ColumnStats id_cs;
  id_cs.col_id = tbl->columns[0].col_id;
  id_cs.ndv = row_count;
  id_cs.null_frac = 0.0;
  stats.column_stats.push_back(std::move(id_cs));

  ColumnStats region_cs;
  region_cs.col_id = tbl->columns[1].col_id;
  region_cs.ndv = region_ndv;
  region_cs.null_frac = 0.0;
  stats.column_stats.push_back(std::move(region_cs));

  ColumnStats hi_key_cs;
  hi_key_cs.col_id = tbl->columns[2].col_id;
  hi_key_cs.ndv = row_count;
  hi_key_cs.null_frac = 0.0;
  stats.column_stats.push_back(std::move(hi_key_cs));

  ColumnStats r_cs;
  r_cs.col_id = tbl->columns[3].col_id;
  r_cs.ndv = std::max<uint64_t>(1, row_count / 10);
  r_cs.null_frac = 0.0;
  stats.column_stats.push_back(std::move(r_cs));

  ColumnStats g_cs;
  g_cs.col_id = tbl->columns[4].col_id;
  g_cs.ndv = row_count;
  g_cs.null_frac = 0.0;
  g_cs.avg_width = 64;
  if (seed_spatial_grid) {
    SpatialColumnStats ss;
    ss.grid_nx = 16;
    ss.grid_ny = 16;
    ss.observed_extent = BBox2D{0.0, 0.0, 100.0, 100.0};
    ss.grid_extent = BBox2D{0.0, 0.0, 100.0, 100.0};
    ss.avg_bbox_width = 0.5;
    ss.avg_bbox_height = 0.5;
    ss.sampled_non_empty = 16 * 16;
    ss.sampled_empty = 0;
    ss.uniform_srid = srid;
    ss.cell_counts.assign(16 * 16, 1u);
    g_cs.spatial_stats = std::move(ss);
  }
  stats.column_stats.push_back(std::move(g_cs));

  EXPECT_TRUE(env.catalog->UpdateTableStats(stats).ok());
  return SpatialJoinTableInfo{std::move(tbl)};
}

std::string ScanTableName(const PhysicalPlanNode* node) {
  if (node == nullptr) {
    return "";
  }
  if (node->kind == PhysicalPlanKind::SEQ_SCAN) {
    const auto& scan = static_cast<const PhysicalSeqScanNode&>(*node);
    return scan.table != nullptr ? scan.table->table_name : "";
  }
  for (const auto& ch : node->children) {
    const std::string name = ScanTableName(ch.get());
    if (!name.empty()) {
      return name;
    }
  }
  return "";
}

bool ExprContainsBinaryOp(const PhysicalExpr* expr, BinaryOp target) {
  if (expr == nullptr) {
    return false;
  }
  bool found = false;
  VisitPhysicalExpr(*expr, [&](const PhysicalExpr& e) {
    if (e.kind == PhysicalExprKind::BINARY &&
        static_cast<const PhysicalBinaryExpr&>(e).op == target) {
      found = true;
    }
  });
  return found;
}

std::unique_ptr<LogicalPlanNode> BindLogicalSql(const SpatialOptTestEnv& env,
                                                const std::string& sql) {
  auto stmts = Parser::Parse(sql);
  EXPECT_TRUE(stmts.ok()) << sql << ": " << stmts.status().message();
  auto bound = Binder::Bind(*stmts.value()[0], env.catalog->View());
  EXPECT_TRUE(bound.ok()) << sql << ": " << bound.status().message();
  auto logical = Planner::CreateLogicalPlan(*bound.value());
  EXPECT_TRUE(logical.ok()) << sql << ": " << logical.status().message();
  return std::move(logical).value();
}

void CollectLeafNames(const PhysicalPlanNode* node,
                      std::vector<std::string>* out) {
  if (node == nullptr) {
    return;
  }
  if (node->kind == PhysicalPlanKind::SEQ_SCAN) {
    const auto& scan = static_cast<const PhysicalSeqScanNode&>(*node);
    if (scan.table != nullptr) {
      out->push_back(scan.table->table_name);
    }
    return;
  }
  for (const auto& ch : node->children) {
    CollectLeafNames(ch.get(), out);
  }
}

}  // namespace

TEST(SpatialOptimizerTest, SpatialJoinLoweringAllJoinTypesAndOrientations) {
  SpatialOptTestEnv env("rocksql_spatial_join_lowering_all_types");
  CreateSpatialJoinTable(env, "big_t", GeometrySubtype::POINT, 4326,
                         /*row_count=*/1000, /*region_ndv=*/10);
  CreateSpatialJoinTable(env, "small_t", GeometrySubtype::POLYGON, 4326,
                         /*row_count=*/200, /*region_ndv=*/10);

  struct JoinCase {
    std::string label;
    std::string sql;
    JoinType expected_phys_jt;
    bool expected_build_first;
    std::string expected_build_table;
    std::string expected_probe_table;
    SpatialPredKind expected_pred;
  };

  // All SQL calls use `ST_Within(big_t.g, small_t.g)`: whenever `small_t` is
  // Build and `big_t` is Probe, `pred_kind` MUST flip to `CONTAINS`.
  const std::vector<JoinCase> kCases = {
      {"big INNER small",
       "SELECT big_t.id, small_t.id FROM big_t INNER JOIN small_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::INNER, false, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"small INNER big",
       "SELECT small_t.id, big_t.id FROM small_t INNER JOIN big_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::INNER, true, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"big LEFT small",
       "SELECT big_t.id, small_t.id FROM big_t LEFT JOIN small_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::RIGHT, false, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"small LEFT big",
       "SELECT small_t.id, big_t.id FROM small_t LEFT JOIN big_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::LEFT, true, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"big RIGHT small",
       "SELECT big_t.id, small_t.id FROM big_t RIGHT JOIN small_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::LEFT, false, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"small RIGHT big",
       "SELECT small_t.id, big_t.id FROM small_t RIGHT JOIN big_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::RIGHT, true, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"big FULL small",
       "SELECT big_t.id, small_t.id FROM big_t FULL JOIN small_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::FULL, false, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"small FULL big",
       "SELECT small_t.id, big_t.id FROM small_t FULL JOIN big_t "
       "ON ST_Within(big_t.g, small_t.g)",
       JoinType::FULL, true, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"big SEMI small",
       "SELECT big_t.id FROM big_t WHERE EXISTS "
       "(SELECT 1 FROM small_t WHERE ST_Within(big_t.g, small_t.g))",
       JoinType::SEMI, false, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"small SEMI big (pinned right build)",
       "SELECT small_t.id FROM small_t WHERE EXISTS "
       "(SELECT 1 FROM big_t WHERE ST_Within(big_t.g, small_t.g))",
       JoinType::SEMI, false, "big_t", "small_t", SpatialPredKind::WITHIN},
      {"big ANTI small",
       "SELECT big_t.id FROM big_t WHERE NOT EXISTS "
       "(SELECT 1 FROM small_t WHERE ST_Within(big_t.g, small_t.g))",
       JoinType::ANTI, false, "small_t", "big_t", SpatialPredKind::CONTAINS},
      {"small ANTI big (pinned right build)",
       "SELECT small_t.id FROM small_t WHERE NOT EXISTS "
       "(SELECT 1 FROM big_t WHERE ST_Within(big_t.g, small_t.g))",
       JoinType::ANTI, false, "big_t", "small_t", SpatialPredKind::WITHIN},
  };

  for (const JoinCase& tc : kCases) {
    auto plan = env.PlanSql(tc.sql);
    const auto* sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(sj, nullptr) << tc.label << "\n" << FormatExplainTree(*plan);
    EXPECT_EQ(sj->join_type, tc.expected_phys_jt) << tc.label;
    if (tc.label != "big INNER small") {
      EXPECT_EQ(sj->output_build_first, tc.expected_build_first) << tc.label;
    }
    EXPECT_EQ(ScanTableName(sj->children[0].get()), tc.expected_build_table)
        << tc.label;
    EXPECT_EQ(ScanTableName(sj->children[1].get()), tc.expected_probe_table)
        << tc.label;
    EXPECT_EQ(sj->pred_kind, tc.expected_pred) << tc.label;
    EXPECT_EQ(sj->probe_radius_expr, nullptr) << tc.label;
  }

  // Direct physical lowering (bypassing DPhyp commutation) confirms
  // `physical_join_lowering.cpp` flips `big INNER small` to
  // `output_build_first == false` with `small_t` as Build.
  {
    auto logical = BindLogicalSql(
        env,
        "SELECT big_t.id, small_t.id FROM big_t INNER JOIN small_t "
        "ON ST_Within(big_t.g, small_t.g)");
    OptimizerContext octx;
    octx.catalog = env.catalog->View();
    auto plan = Planner::CreatePhysicalPlan(*logical, octx);
    ASSERT_TRUE(plan.ok()) << plan.status().message();
    const auto* sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.value().get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(sj, nullptr) << FormatExplainTree(*plan.value());
    EXPECT_EQ(sj->join_type, JoinType::INNER);
    EXPECT_FALSE(sj->output_build_first);
    EXPECT_EQ(ScanTableName(sj->children[0].get()), "small_t");
    EXPECT_EQ(ScanTableName(sj->children[1].get()), "big_t");
    EXPECT_EQ(sj->pred_kind, SpatialPredKind::CONTAINS);
  }

  // Probe-column radius `ST_DWithin(small_t.g, big_t.g, small_t.r)` pins
  // `small_t` as Probe (right `big_t` as Build) despite `small_t` being smaller
  // (DPhyp may commute the INNER join itself, so verify physical lowering
  // directly for `output_build_first == false` and full pipeline for roles).
  {
    auto plan = env.PlanSql(
        "SELECT small_t.id, big_t.id FROM small_t INNER JOIN big_t "
        "ON ST_DWithin(small_t.g, big_t.g, small_t.r)");
    const auto* sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(sj, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(ScanTableName(sj->children[0].get()), "big_t");
    EXPECT_EQ(ScanTableName(sj->children[1].get()), "small_t");
    EXPECT_EQ(sj->pred_kind, SpatialPredKind::DWITHIN);
    EXPECT_NE(sj->probe_radius_expr, nullptr);

    auto logical = BindLogicalSql(
        env,
        "SELECT small_t.id, big_t.id FROM small_t INNER JOIN big_t "
        "ON ST_DWithin(small_t.g, big_t.g, small_t.r)");
    OptimizerContext octx;
    octx.catalog = env.catalog->View();
    auto raw_plan = Planner::CreatePhysicalPlan(*logical, octx);
    ASSERT_TRUE(raw_plan.ok()) << raw_plan.status().message();
    const auto* raw_sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(raw_plan.value().get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(raw_sj, nullptr) << FormatExplainTree(*raw_plan.value());
    EXPECT_FALSE(raw_sj->output_build_first);
    EXPECT_EQ(ScanTableName(raw_sj->children[0].get()), "big_t");
    EXPECT_EQ(ScanTableName(raw_sj->children[1].get()), "small_t");
    EXPECT_NE(raw_sj->probe_radius_expr, nullptr);
  }

  // `SEMI` with right-side radius MUST reject SpatialJoin and fall back to NLJ.
  {
    auto plan = env.PlanSql(
        "SELECT big_t.id FROM big_t WHERE EXISTS "
        "(SELECT 1 FROM small_t WHERE ST_DWithin(big_t.g, small_t.g, "
        "small_t.r))");
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::NESTED_LOOP_JOIN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // `SEMI` with left-side radius stays eligible because left is already Probe.
  {
    auto plan = env.PlanSql(
        "SELECT big_t.id FROM big_t WHERE EXISTS "
        "(SELECT 1 FROM small_t WHERE ST_DWithin(big_t.g, small_t.g, "
        "big_t.r))");
    const auto* sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(sj, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(sj->join_type, JoinType::SEMI);
    EXPECT_FALSE(sj->output_build_first);
    EXPECT_NE(sj->probe_radius_expr, nullptr);
  }

  // `spatial.enable_join = off` falls back to `NESTED_LOOP_JOIN`.
  {
    OptimizerConfig disabled_cfg;
    disabled_cfg.toggles.enable_spatial_join = false;
    auto plan = env.PlanSql(
        "SELECT big_t.id, small_t.id FROM big_t INNER JOIN small_t "
        "ON ST_Intersects(big_t.g, small_t.g)",
        disabled_cfg);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN),
              nullptr)
        << FormatExplainTree(*plan);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::NESTED_LOOP_JOIN),
              nullptr)
        << FormatExplainTree(*plan);
  }
}

TEST(SpatialOptimizerTest, SpatialJoinSixWayMixedEquiCompetition) {
  SpatialOptTestEnv env("rocksql_spatial_join_six_way_mixed_equi");
  CreateSpatialJoinTable(env, "tbl_a", GeometrySubtype::POLYGON, 4326,
                         /*row_count=*/10000, /*region_ndv=*/5,
                         /*seed_spatial_grid=*/true);
  CreateSpatialJoinTable(env, "tbl_b", GeometrySubtype::POLYGON, 4326,
                         /*row_count=*/10000, /*region_ndv=*/5,
                         /*seed_spatial_grid=*/true);

  // High-NDV non-PK equi-key (`hi_key = hi_key`, ~1 entry per hash bucket):
  // HASH_JOIN wins over SPATIAL_JOIN (using non-PK column so pre-sorted PK
  // MergeJoin does not mask the HashJoin vs SpatialJoin competition).
  {
    auto plan = env.PlanSql(
        "SELECT tbl_a.id, tbl_b.id FROM tbl_a INNER JOIN tbl_b "
        "ON tbl_a.hi_key = tbl_b.hi_key AND ST_Intersects(tbl_a.g, tbl_b.g)");
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::HASH_JOIN), nullptr)
        << FormatExplainTree(*plan);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN),
              nullptr)
        << FormatExplainTree(*plan);
  }

  // Low-NDV equi-key (`region = region`, NDV=5 -> 2000-row bucket chains) +
  // selective 2D spatial grid: SPATIAL_JOIN wins with `region = region` in
  // `residual_condition`.
  {
    auto plan = env.PlanSql(
        "SELECT tbl_a.id, tbl_b.id FROM tbl_a INNER JOIN tbl_b "
        "ON tbl_a.region = tbl_b.region AND ST_Intersects(tbl_a.g, tbl_b.g)");
    const auto* sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(sj, nullptr) << FormatExplainTree(*plan);
    EXPECT_EQ(sj->pred_kind, SpatialPredKind::INTERSECTS);
    ASSERT_NE(sj->residual_condition, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(
        ExprContainsBinaryOp(sj->residual_condition.get(), BinaryOp::EQ))
        << FormatExplainTree(*plan);
  }

  // Disabling `spatial.enable_join` falls back to `HASH_JOIN`.
  {
    OptimizerConfig disabled_cfg;
    disabled_cfg.toggles.enable_spatial_join = false;
    auto plan = env.PlanSql(
        "SELECT tbl_a.id, tbl_b.id FROM tbl_a INNER JOIN tbl_b "
        "ON tbl_a.region = tbl_b.region AND ST_Intersects(tbl_a.g, tbl_b.g)",
        disabled_cfg);
    EXPECT_NE(FindNodeOfKind(plan.get(), PhysicalPlanKind::HASH_JOIN), nullptr)
        << FormatExplainTree(*plan);
    EXPECT_EQ(FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN),
              nullptr)
        << FormatExplainTree(*plan);
  }
}

TEST(SpatialOptimizerTest, SpatialJoinHypergraphTypmodSafeReorderingVsPinning) {
  using optimizer_detail::JoinHypergraph;

  SpatialOptTestEnv env("rocksql_spatial_join_hypergraph_typmod");
  // Matching non-zero typmod SRID 4326 tables.
  CreateSpatialJoinTable(env, "big_4326", GeometrySubtype::POINT, 4326,
                         /*row_count=*/10000, /*region_ndv=*/100);
  CreateSpatialJoinTable(env, "med_4326", GeometrySubtype::POLYGON, 4326,
                         /*row_count=*/500, /*region_ndv=*/100);
  CreateSpatialJoinTable(env, "tiny_4326", GeometrySubtype::POLYGON, 4326,
                         /*row_count=*/20, /*region_ndv=*/100);
  // Bare untyped GEOMETRY (srid = 0) tables.
  CreateSpatialJoinTable(env, "big_bare", GeometrySubtype::ANY, 0,
                         /*row_count=*/10000, /*region_ndv=*/100);
  CreateSpatialJoinTable(env, "med_bare", GeometrySubtype::ANY, 0,
                         /*row_count=*/500, /*region_ndv=*/100);
  CreateSpatialJoinTable(env, "tiny_bare", GeometrySubtype::ANY, 0,
                         /*row_count=*/20, /*region_ndv=*/100);
  // Mismatched SRID 3857 table.
  CreateSpatialJoinTable(env, "med_3857", GeometrySubtype::POLYGON, 3857,
                         /*row_count=*/500, /*region_ndv=*/100);

  OptimizerContext octx;
  octx.catalog = env.catalog->View();

  auto build_hg = [&](const std::string& sql) -> JoinHypergraph {
    auto logical = BindLogicalSql(env, sql);
    // Run constant folding just as `OptimizeLogicalPlan` does prior to
    // `ReorderJoinsInPlan` so literals like `NULL::float8` and `'NaN'::float8`
    // arrive as `BoundConstantExpr`.
    logical = FoldConstantsAndSimplifyPlan(std::move(logical));
    // Extract the `LogicalJoin` subtree directly under the top projection.
    std::unique_ptr<LogicalPlanNode> join_root;
    if (logical->kind == LogicalPlanKind::JOIN) {
      join_root = std::move(logical);
    } else if (!logical->children.empty() &&
               logical->children[0]->kind == LogicalPlanKind::JOIN) {
      join_root = std::move(logical->children[0]);
    }
    EXPECT_NE(join_root, nullptr) << sql;
    return JoinHypergraph::Build(std::move(join_root), nullptr, octx);
  };

  // 1. Matching non-zero typmod SRID 4326: hypergraph leaves edges unpinned
  //    AND DPhyp reorders `(big_4326 JOIN med_4326) JOIN tiny_4326` so
  //    `med_4326` and `tiny_4326` join first (child of the top SPATIAL_JOIN).
  {
    const std::string sql =
        "SELECT big_4326.id, med_4326.id, tiny_4326.id "
        "FROM big_4326 INNER JOIN med_4326 "
        "ON ST_Intersects(big_4326.g, med_4326.g) "
        "INNER JOIN tiny_4326 ON ST_Intersects(med_4326.g, tiny_4326.g)";
    JoinHypergraph hg = build_hg(sql);
    ASSERT_FALSE(hg.edges.empty());
    for (const auto& edge : hg.edges) {
      EXPECT_FALSE(edge.has_unsafe_expr) << sql;
    }

    auto plan = env.PlanSql(sql);
    const auto* top_sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(top_sj, nullptr) << FormatExplainTree(*plan);

    const PhysicalSpatialJoinNode* inner_sj = nullptr;
    for (const auto& ch : top_sj->children) {
      if (const auto* hit = static_cast<const PhysicalSpatialJoinNode*>(
              FindNodeOfKind(ch.get(), PhysicalPlanKind::SPATIAL_JOIN));
          hit != nullptr) {
        inner_sj = hit;
      }
    }
    ASSERT_NE(inner_sj, nullptr) << FormatExplainTree(*plan);
    std::vector<std::string> inner_leaves;
    CollectLeafNames(inner_sj, &inner_leaves);
    std::sort(inner_leaves.begin(), inner_leaves.end());
    EXPECT_EQ(inner_leaves, (std::vector<std::string>{"med_4326", "tiny_4326"}))
        << FormatExplainTree(*plan);
  }

  // 2. Const `ST_DWithin` (finite & NULL) on matching SRID 4326 is unpinned.
  for (const char* radius_sql : {"10.0", "NULL::float8"}) {
    const std::string sql =
        "SELECT big_4326.id, med_4326.id FROM big_4326 INNER JOIN med_4326 "
        "ON ST_DWithin(big_4326.g, med_4326.g, " +
        std::string(radius_sql) + ")";
    JoinHypergraph hg = build_hg(sql);
    ASSERT_FALSE(hg.edges.empty()) << sql;
    for (const auto& edge : hg.edges) {
      EXPECT_FALSE(edge.has_unsafe_expr) << radius_sql;
    }
  }

  // 3. Bare `GEOMETRY` (srid = 0): pinned atomic (`has_unsafe_expr == true`),
  //    preserving syntactic `(big_bare JOIN med_bare) JOIN tiny_bare` order.
  {
    const std::string sql =
        "SELECT big_bare.id, med_bare.id, tiny_bare.id "
        "FROM big_bare INNER JOIN med_bare "
        "ON ST_Intersects(big_bare.g, med_bare.g) "
        "INNER JOIN tiny_bare ON ST_Intersects(med_bare.g, tiny_bare.g)";
    JoinHypergraph hg = build_hg(sql);
    ASSERT_EQ(hg.edges.size(), 2u);
    for (const auto& edge : hg.edges) {
      EXPECT_TRUE(edge.has_unsafe_expr);
      EXPECT_EQ(edge.tes, edge.left_subtree | edge.right_subtree);
    }

    auto plan = env.PlanSql(sql);
    const auto* top_sj = static_cast<const PhysicalSpatialJoinNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_JOIN));
    ASSERT_NE(top_sj, nullptr) << FormatExplainTree(*plan);
    const PhysicalSpatialJoinNode* inner_sj = nullptr;
    for (const auto& ch : top_sj->children) {
      if (const auto* hit = static_cast<const PhysicalSpatialJoinNode*>(
              FindNodeOfKind(ch.get(), PhysicalPlanKind::SPATIAL_JOIN));
          hit != nullptr) {
        inner_sj = hit;
      }
    }
    ASSERT_NE(inner_sj, nullptr) << FormatExplainTree(*plan);
    std::vector<std::string> inner_leaves;
    CollectLeafNames(inner_sj, &inner_leaves);
    std::sort(inner_leaves.begin(), inner_leaves.end());
    EXPECT_EQ(inner_leaves, (std::vector<std::string>{"big_bare", "med_bare"}))
        << FormatExplainTree(*plan);
  }

  // 4. `ST_DWithinSphere`, non-const `ST_DWithin`, mismatched SRIDs, NaN
  //    radius, and `LEFT JOIN` MUST all remain pinned (`has_unsafe_expr`).
  const std::vector<std::pair<std::string, std::string>> kPinnedCases = {
      {"ST_DWithinSphere on 4326",
       "SELECT big_4326.id, med_4326.id, tiny_4326.id "
       "FROM big_4326 INNER JOIN med_4326 "
       "ON ST_DWithinSphere(big_4326.g, med_4326.g, 100.0) "
       "INNER JOIN tiny_4326 "
       "ON ST_DWithinSphere(med_4326.g, tiny_4326.g, 100.0)"},
      {"non-const ST_DWithin on 4326",
       "SELECT big_4326.id, med_4326.id, tiny_4326.id "
       "FROM big_4326 INNER JOIN med_4326 "
       "ON ST_DWithin(big_4326.g, med_4326.g, big_4326.r) "
       "INNER JOIN tiny_4326 "
       "ON ST_DWithin(med_4326.g, tiny_4326.g, med_4326.r)"},
      {"mismatched SRIDs 4326 vs 3857",
       "SELECT big_4326.id, med_3857.id FROM big_4326 INNER JOIN med_3857 "
       "ON ST_Intersects(big_4326.g, med_3857.g)"},
      {"NaN const ST_DWithin on 4326",
       "SELECT big_4326.id, med_4326.id FROM big_4326 INNER JOIN med_4326 "
       "ON ST_DWithin(big_4326.g, med_4326.g, 'NaN'::float8)"},
      {"LEFT JOIN on 4326",
       "SELECT big_4326.id, med_4326.id FROM big_4326 LEFT JOIN med_4326 "
       "ON ST_Intersects(big_4326.g, med_4326.g)"},
  };
  for (const auto& [label, sql] : kPinnedCases) {
    JoinHypergraph hg = build_hg(sql);
    ASSERT_FALSE(hg.edges.empty()) << label;
    for (const auto& edge : hg.edges) {
      EXPECT_TRUE(edge.has_unsafe_expr) << label;
      EXPECT_EQ(edge.tes, edge.left_subtree | edge.right_subtree) << label;
    }
  }
}

}  // namespace
