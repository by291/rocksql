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

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "catalog_test_helpers.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "parser/parser.hpp"
#include "plan/explain.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"
#include "storage/rocks_engine.hpp"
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

TEST(SpatialOptimizerTest,
     TwelvePredicatesSymmetryDnfAndDisjointExclusion) {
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
    ASSERT_NE(scan, nullptr) << tc.where_sql << "\n" << FormatExplainTree(*plan);
    EXPECT_EQ(scan->mode, SpatialScanMode::PREDICATE_FILTER) << tc.where_sql;
    EXPECT_EQ(scan->indexed_col_idx, 3u) << tc.where_sql;
    ASSERT_EQ(scan->predicate_dnf.size(), 1u) << tc.where_sql;
    ASSERT_EQ(scan->predicate_dnf[0].size(), 1u) << tc.where_sql;
    EXPECT_EQ(scan->predicate_dnf[0][0].kind, tc.expected_kind)
        << tc.where_sql;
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
        "SELECT id FROM places WHERE ST_Intersects(geom, 'POINT(1 2)'::geometry) "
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
        "SELECT id FROM places WHERE ST_Disjoint(geom, 'POINT(1 2)'::geometry)");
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
  auto nullable_tbl = env.CreatePlacesTable("places_null", /*geom_nullable=*/true);
  env.SeedStats(*nullable_tbl.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  auto nonnull_tbl = env.CreatePlacesTable("places_nn", /*geom_nullable=*/false);
  env.SeedStats(*nonnull_tbl.table, /*row_count=*/10000, /*tenant_ndv=*/1000,
                /*cat_ndv=*/5);

  const std::string q = "'POINT(1 2)'::geometry";

  // 1. Nullable column without filter under `NULLS FIRST` -> rejected.
  {
    auto plan = env.PlanSql("SELECT id FROM places_null ORDER BY geom <-> " + q +
                            " ASC NULLS FIRST LIMIT 10");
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
      EXPECT_NE(s->mode, SpatialScanMode::KNN_TOPK)
          << FormatExplainTree(*plan);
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
      EXPECT_NE(s->mode, SpatialScanMode::KNN_TOPK)
          << FormatExplainTree(*plan);
    }
  }

  // 6. `WHERE ST_Equals(geom, $1)` WITHOUT `NULLS FIRST` -> allowed, with
  //    `filter_excludes_empty == false`.
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_nn WHERE ST_Equals(geom, $1) "
        "ORDER BY geom <-> " +
            q + " LIMIT 10",
        {}, 100000, {LogicalType::Geometry()});
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
    EXPECT_TRUE(scan->col_is_not_null);
    EXPECT_FALSE(scan->filter_excludes_empty);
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
  //    `NULLS FIRST` -> accepted!
  {
    auto plan = env.PlanSql(
        "SELECT id FROM places_null WHERE ST_Equals(geom, " + q +
        ") ORDER BY geom <-> " + q + " ASC NULLS FIRST LIMIT 10");
    const auto* scan = static_cast<const PhysicalSpatialIndexScanNode*>(
        FindNodeOfKind(plan.get(), PhysicalPlanKind::SPATIAL_INDEX_SCAN));
    ASSERT_NE(scan, nullptr) << FormatExplainTree(*plan);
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

    auto f_plan = env.PlanSql(
        "SELECT id FROM places_big WHERE geom && " + q, cfg);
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

}  // namespace
