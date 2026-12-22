// =============================================================================
// Unit tests for Spatial Stage 2B Plan IR, Telemetry, EXPLAIN & Cost Model:
//   - `PhysicalSpatialIndexScanNode` construction, `SpatialPredicateAtom::Clone`,
//     and `ForEachPhysicalNodeExpr` expression visitor coverage
//   - `FormatExplainTree` rendering for `PREDICATE_FILTER` and `KNN_TOPK`
//     (Euclidean/Spherical, LIMIT/OFFSET, `emit_dist=true`, `filter=...`)
//   - `PipelineTelemetryTable::AddSpatialIndexStats` and `EXPLAIN (ANALYZE,
//     BUFFERS)` `(spatial: ...)` + `(storage: ...)` formatting
//   - `CostModel::EstimateSpatialIndexScanCost`, `EstimatePhysicalNode`,
//     `ResolvePhysicalColumnSources`, and `PhysicalSubtreeHasParallelSource`
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/optimizer_context.hpp"
#include "plan/explain.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_expr_visitor.hpp"
#include "plan/physical_plan.hpp"

namespace rocksql {
namespace {

std::shared_ptr<TableCatalogEntry> MakePlacesTable() {
  auto tbl = std::make_shared<TableCatalogEntry>();
  tbl->table_id = 101;
  tbl->schema_name = "public";
  tbl->table_name = "places";
  tbl->schema_version = 1;
  tbl->columns = {
      ColumnDef{0, "id", LogicalType{TypeId::INT4}, /*is_nullable=*/false},
      ColumnDef{1, "name", LogicalType{TypeId::TEXT}, /*is_nullable=*/true},
      ColumnDef{2, "geom", LogicalType{TypeId::GEOMETRY}, /*is_nullable=*/true},
  };
  tbl->pk_col_indices = {0};
  return tbl;
}

IndexCatalogEntry MakeSpatialIndex(uint32_t table_id) {
  IndexCatalogEntry idx(
      /*iid=*/201, table_id, "public", "idx_places_geom", /*unique=*/false,
      {IndexColumnDef{2, /*desc=*/false}}, /*created_ts=*/50,
      /*constraint=*/false, IndexAccessMethod::GIST, /*artifact_id=*/99,
      std::make_shared<SpatialIndexSpec>(
          SpatialOpClassKind::GIST_GEOMETRY_OPS_2D, 16));
  return idx;
}

std::unique_ptr<PhysicalExpr> MakeIdGtFiveFilter() {
  return std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                              "id"),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(5)));
}

TEST(SpatialPlanExplainTest, NodeConstructionCloneAndExprTraversal) {
  EXPECT_EQ(kMaxSpatialDnfBranches, 16u);

  auto tbl = MakePlacesTable();
  IndexCatalogEntry idx = MakeSpatialIndex(tbl->table_id);

  // 1. Test `SpatialPredicateAtom::Clone()` for 2-arg and 3-arg atoms.
  SpatialPredicateAtom two_arg;
  two_arg.kind = SpatialPredKind::INTERSECTS;
  two_arg.query_geom_expr =
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::GEOMETRY});
  SpatialPredicateAtom two_arg_clone = two_arg.Clone();
  EXPECT_EQ(two_arg_clone.kind, SpatialPredKind::INTERSECTS);
  ASSERT_NE(two_arg_clone.query_geom_expr, nullptr);
  EXPECT_NE(two_arg_clone.query_geom_expr.get(), two_arg.query_geom_expr.get());
  EXPECT_EQ(two_arg_clone.radius_expr, nullptr);

  SpatialPredicateAtom three_arg;
  three_arg.kind = SpatialPredKind::DWITHIN_SPHERE;
  three_arg.query_geom_expr =
      std::make_unique<PhysicalParamExpr>(2, LogicalType{TypeId::GEOMETRY});
  three_arg.radius_expr =
      std::make_unique<PhysicalParamExpr>(3, LogicalType{TypeId::FLOAT8});
  SpatialPredicateAtom three_arg_clone = three_arg.Clone();
  EXPECT_EQ(three_arg_clone.kind, SpatialPredKind::DWITHIN_SPHERE);
  ASSERT_NE(three_arg_clone.query_geom_expr, nullptr);
  ASSERT_NE(three_arg_clone.radius_expr, nullptr);
  EXPECT_NE(three_arg_clone.query_geom_expr.get(),
            three_arg.query_geom_expr.get());
  EXPECT_NE(three_arg_clone.radius_expr.get(), three_arg.radius_expr.get());

  // 2. Test `ForEachPhysicalNodeExpr` across `predicate_dnf`, `knn_window_atoms`,
  //    `knn_query_expr`, and `residual_filter`.
  std::vector<ColumnSchema> schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"geom", LogicalType{TypeId::GEOMETRY}},
  };
  auto residual = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                              "id"),
      std::make_unique<PhysicalParamExpr>(10, LogicalType{TypeId::INT4}));

  PhysicalSpatialIndexScanNode node(
      tbl, idx, /*col_idx=*/2, SpatialScanMode::PREDICATE_FILTER,
      std::vector<uint32_t>{0, 2}, schema, std::move(residual),
      /*spatial_sel=*/0.05, /*filt_sel=*/0.5);

  std::vector<SpatialPredicateAtom> branch0;
  {
    SpatialPredicateAtom a;
    a.kind = SpatialPredKind::BBOX_OVERLAPS;
    a.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::GEOMETRY});
    branch0.push_back(std::move(a));
  }
  {
    SpatialPredicateAtom a;
    a.kind = SpatialPredKind::DWITHIN;
    a.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(2, LogicalType{TypeId::GEOMETRY});
    a.radius_expr =
        std::make_unique<PhysicalParamExpr>(3, LogicalType{TypeId::FLOAT8});
    branch0.push_back(std::move(a));
  }
  std::vector<SpatialPredicateAtom> branch1;
  {
    SpatialPredicateAtom a;
    a.kind = SpatialPredKind::DWITHIN_SPHERE;
    a.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(4, LogicalType{TypeId::GEOMETRY});
    a.radius_expr =
        std::make_unique<PhysicalParamExpr>(5, LogicalType{TypeId::FLOAT8});
    branch1.push_back(std::move(a));
  }
  node.predicate_dnf.push_back(std::move(branch0));
  node.predicate_dnf.push_back(std::move(branch1));

  node.knn_query_expr =
      std::make_unique<PhysicalParamExpr>(6, LogicalType{TypeId::GEOMETRY});

  {
    SpatialPredicateAtom w0;
    w0.kind = SpatialPredKind::CONTAINS;
    w0.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(7, LogicalType{TypeId::GEOMETRY});
    node.knn_window_atoms.push_back(std::move(w0));
  }
  {
    SpatialPredicateAtom w1;
    w1.kind = SpatialPredKind::DWITHIN;
    w1.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(8, LogicalType{TypeId::GEOMETRY});
    w1.radius_expr =
        std::make_unique<PhysicalParamExpr>(9, LogicalType{TypeId::FLOAT8});
    node.knn_window_atoms.push_back(std::move(w1));
  }

  std::set<uint32_t> visited_params;
  ForEachPhysicalNodeExpr(
      node,
      [&](const PhysicalExpr& root_expr) {
        VisitPhysicalExpr(root_expr, [&](const PhysicalExpr& e) {
          if (e.kind == PhysicalExprKind::PARAM) {
            visited_params.insert(
                static_cast<const PhysicalParamExpr&>(e).param_idx);
          }
        });
      },
      /*include_epq_predicates=*/false);

  const std::set<uint32_t> expected_params{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  EXPECT_EQ(visited_params, expected_params);
}

TEST(SpatialPlanExplainTest, ExplainFormattingAndBuffersTelemetry) {
  auto tbl = MakePlacesTable();
  IndexCatalogEntry idx = MakeSpatialIndex(tbl->table_id);

  // 1. PREDICATE_FILTER single predicate with residual filter.
  std::vector<ColumnSchema> filter_schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"geom", LogicalType{TypeId::GEOMETRY}},
  };
  auto pred_node = std::make_unique<PhysicalSpatialIndexScanNode>(
      tbl, idx, /*col_idx=*/2, SpatialScanMode::PREDICATE_FILTER,
      std::vector<uint32_t>{0, 2}, filter_schema, MakeIdGtFiveFilter());
  {
    SpatialPredicateAtom atom;
    atom.kind = SpatialPredKind::INTERSECTS;
    atom.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::GEOMETRY});
    std::vector<SpatialPredicateAtom> branch;
    branch.push_back(std::move(atom));
    pred_node->predicate_dnf.push_back(std::move(branch));
  }
  pred_node->estimated_rows = 50.0;
  pred_node->estimated_cost = 123.45;

  const std::string pred_explain = FormatExplainTree(*pred_node);
  EXPECT_NE(
      pred_explain.find("SpatialIndexScan on places using idx_places_geom "
                        "(mode=filter, pred=intersects, cols=[id, geom], "
                        "filter=id > 5)"),
      std::string::npos)
      << pred_explain;

  // 2. PREDICATE_FILTER DNF(2) summary without residual filter.
  auto dnf_node = std::make_unique<PhysicalSpatialIndexScanNode>(
      tbl, idx, /*col_idx=*/2, SpatialScanMode::PREDICATE_FILTER,
      std::vector<uint32_t>{0},
      std::vector<ColumnSchema>{ColumnSchema{"id", LogicalType{TypeId::INT4}}});
  for (uint32_t p = 1; p <= 2; ++p) {
    SpatialPredicateAtom atom;
    atom.kind = SpatialPredKind::DWITHIN_SPHERE;
    atom.query_geom_expr =
        std::make_unique<PhysicalParamExpr>(p, LogicalType{TypeId::GEOMETRY});
    atom.radius_expr =
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(1000.0));
    std::vector<SpatialPredicateAtom> branch;
    branch.push_back(std::move(atom));
    dnf_node->predicate_dnf.push_back(std::move(branch));
  }
  const std::string dnf_explain = FormatExplainTree(*dnf_node);
  EXPECT_NE(dnf_explain.find("SpatialIndexScan on places using idx_places_geom "
                             "(mode=filter, pred=dnf(2), cols=[id])"),
            std::string::npos)
      << dnf_explain;

  // 3. KNN_TOPK Euclidean (without offset, emit_dist, or filter).
  auto knn_euc = std::make_unique<PhysicalSpatialIndexScanNode>(
      tbl, idx, /*col_idx=*/2, SpatialScanMode::KNN_TOPK,
      std::vector<uint32_t>{0, 2}, filter_schema);
  knn_euc->knn_metric = SpatialKnnMetric::EUCLIDEAN;
  knn_euc->limit = 10;
  knn_euc->knn_query_expr =
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::GEOMETRY});

  const std::string euc_explain = FormatExplainTree(*knn_euc);
  EXPECT_NE(euc_explain.find("SpatialIndexScan on places using idx_places_geom "
                             "(mode=knn, metric=euclidean, limit=10, cols=[id, "
                             "geom])"),
            std::string::npos)
      << euc_explain;

  // 4. KNN_TOPK Spherical with offset, emit_dist=true, and filter=...
  std::vector<ColumnSchema> knn_dist_schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"name", LogicalType{TypeId::TEXT}},
      ColumnSchema{"dist", LogicalType{TypeId::FLOAT8}},
  };
  auto knn_sph = std::make_unique<PhysicalSpatialIndexScanNode>(
      tbl, idx, /*col_idx=*/2, SpatialScanMode::KNN_TOPK,
      std::vector<uint32_t>{0, 1}, knn_dist_schema, MakeIdGtFiveFilter());
  knn_sph->knn_metric = SpatialKnnMetric::SPHERICAL;
  knn_sph->limit = 5;
  knn_sph->offset = 3;
  knn_sph->emit_distance_col = true;
  knn_sph->knn_query_expr =
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::GEOMETRY});

  const std::string sph_explain = FormatExplainTree(*knn_sph);
  EXPECT_NE(sph_explain.find("SpatialIndexScan on places using idx_places_geom "
                             "(mode=knn, metric=spherical, limit=5, offset=3, "
                             "cols=[id, name], emit_dist=true, filter=id > 5)"),
            std::string::npos)
      << sph_explain;

  // 5. EXPLAIN (ANALYZE, BUFFERS) telemetry via `PipelineTelemetryTable`.
  detail::PipelineTelemetryTable telemetry;
  telemetry.Register(pred_node.get());
  telemetry.IncrementLoops(pred_node.get());
  telemetry.AddStats(pred_node.get(), /*rows=*/100, /*elapsed_ms=*/1.50);
  telemetry.AddProfileStats(pred_node.get(), /*io_wait_ms=*/0.20,
                            /*lock_wait_ms=*/0.00, /*multiget_calls=*/2,
                            /*multiget_keys=*/120, /*block_cache_hits=*/15,
                            /*block_cache_misses=*/3,
                            /*storage_bytes_read=*/4096);
  telemetry.AddToastStats(pred_node.get(), /*toast_fetches=*/1,
                          /*toast_bytes_read=*/2048);
  telemetry.AddSpatialIndexStats(
      pred_node.get(), /*rtree_nodes_visited=*/7, /*bbox_candidates=*/120,
      /*delta_scanned=*/4, /*mvcc_filtered=*/2, /*refine_rejected=*/18,
      /*fallback_exact=*/false);

  const std::string analyze_out = FormatExplainTree(
      *pred_node, &telemetry.records, /*total_elapsed_ms=*/1.80,
      /*show_buffers=*/true);
  EXPECT_NE(analyze_out.find("(storage: cache_hit=15 cache_miss=3 read=4kB "
                             "multiget=2/120 toast_fetches=1 toast_bytes=2kB)"),
            std::string::npos)
      << analyze_out;
  EXPECT_NE(
      analyze_out.find("(spatial: rtree_nodes=7 bbox_candidates=120 "
                       "delta_scanned=4 mvcc_filtered=2 refine_rejected=18)"),
      std::string::npos)
      << analyze_out;
  EXPECT_EQ(analyze_out.find("fallback=exact"), std::string::npos)
      << analyze_out;

  // Verify `fallback=exact` merges cleanly on subsequent AddSpatialIndexStats.
  telemetry.AddSpatialIndexStats(
      pred_node.get(), /*rtree_nodes_visited=*/0, /*bbox_candidates=*/0,
      /*delta_scanned=*/0, /*mvcc_filtered=*/0, /*refine_rejected=*/3,
      /*fallback_exact=*/true);
  const std::string fallback_out = FormatExplainTree(
      *pred_node, &telemetry.records, /*total_elapsed_ms=*/2.10,
      /*show_buffers=*/true);
  EXPECT_NE(
      fallback_out.find("(spatial: rtree_nodes=7 bbox_candidates=120 "
                        "delta_scanned=4 mvcc_filtered=2 refine_rejected=21 "
                        "fallback=exact)"),
      std::string::npos)
      << fallback_out;
}

TEST(SpatialPlanExplainTest, CostModelAndPhysicalWiring) {
  constexpr double kTableRows = 10000.0;
  constexpr uint16_t kNodeCap = 16;

  // 1. Selective PREDICATE_FILTER (sel = 0.05) beats SeqScan (serial and
  //    parallel), and exact_bbox_only costs less than GEOS Refine.
  const double seq_serial = CostModel::EstimateSeqScanCost(kTableRows);
  const double seq_parallel =
      CostModel::EstimateSeqScanCost(kTableRows, kDefaultCostParameters, 64.0,
                                     kDefaultMaxParallelWorkersPerGather);

  const CostEstimate pred_bbox = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::PREDICATE_FILTER, /*k=*/0, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/1.0,
      /*exact_bbox_only=*/true);
  const CostEstimate pred_geos = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::PREDICATE_FILTER, /*k=*/0, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/1.0,
      /*exact_bbox_only=*/false);

  EXPECT_LT(pred_bbox.cost, pred_geos.cost);
  EXPECT_LT(pred_geos.cost, seq_serial);
  EXPECT_LT(pred_geos.cost, seq_parallel);
  EXPECT_NEAR(pred_geos.rows, 500.0, 1e-6);

  // 2. KNN_TOPK (k = 10 on 10,000 rows) beats SeqScan + TopN, scales
  //    monotonically with k, and scales inversely with filter_selectivity.
  const CostEstimate seq_topn = CostModel::EstimateTopNHeapCost(
      CostEstimate{kTableRows, seq_parallel, 0.0}, /*fetch_rows=*/10.0);

  const CostEstimate knn_k5 = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::KNN_TOPK, /*k=*/5, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/1.0,
      /*exact_bbox_only=*/false);
  const CostEstimate knn_k10 = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::KNN_TOPK, /*k=*/10, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/1.0,
      /*exact_bbox_only=*/false);
  const CostEstimate knn_k50 = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::KNN_TOPK, /*k=*/50, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/1.0,
      /*exact_bbox_only=*/false);
  const CostEstimate knn_k200 = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::KNN_TOPK, /*k=*/200, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/1.0,
      /*exact_bbox_only=*/false);

  EXPECT_LT(knn_k10.cost, seq_topn.cost);
  EXPECT_NEAR(knn_k10.rows, 10.0, 1e-6);
  EXPECT_LT(knn_k5.cost, knn_k10.cost);
  EXPECT_LT(knn_k10.cost, knn_k50.cost);
  EXPECT_LT(knn_k50.cost, knn_k200.cost);

  const CostEstimate knn_f025 = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::KNN_TOPK, /*k=*/10, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/0.25,
      /*exact_bbox_only=*/false);
  const CostEstimate knn_f005 = CostModel::EstimateSpatialIndexScanCost(
      kTableRows, SpatialScanMode::KNN_TOPK, /*k=*/10, kNodeCap,
      /*spatial_selectivity=*/0.05, /*filter_selectivity=*/0.05,
      /*exact_bbox_only=*/false);

  EXPECT_LT(knn_k10.cost, knn_f025.cost);
  EXPECT_LT(knn_f025.cost, knn_f005.cost);

  // 3. Verify `EstimatePhysicalNode`, `ResolvePhysicalColumnSources`, and
  //    `PhysicalSubtreeHasParallelSource` on `PhysicalSpatialIndexScanNode`.
  auto tbl = MakePlacesTable();
  IndexCatalogEntry idx = MakeSpatialIndex(tbl->table_id);
  std::vector<ColumnSchema> knn_schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"dist", LogicalType{TypeId::FLOAT8}},
  };
  PhysicalSpatialIndexScanNode phys_knn(
      tbl, idx, /*col_idx=*/2, SpatialScanMode::KNN_TOPK,
      std::vector<uint32_t>{0}, knn_schema, /*res_filter=*/nullptr,
      /*spatial_sel=*/0.05, /*filt_sel=*/1.0);
  phys_knn.limit = 5;
  phys_knn.offset = 3;
  phys_knn.emit_distance_col = true;
  phys_knn.knn_query_expr =
      std::make_unique<PhysicalParamExpr>(1, LogicalType{TypeId::GEOMETRY});

  OptimizerContext opt_ctx;
  const CostEstimate node_est =
      CostModel::EstimatePhysicalNode(phys_knn, opt_ctx);
  EXPECT_GT(node_est.cost, 0.0);
  EXPECT_LE(node_est.rows, 5.0);

  const auto col_sources =
      CostModel::ResolvePhysicalColumnSources(phys_knn, opt_ctx);
  EXPECT_EQ(col_sources.size(), knn_schema.size());
  EXPECT_GT(col_sources[0].scan_instance_id, 0u);
  EXPECT_EQ(col_sources[1].scan_instance_id, 0u);
  EXPECT_FALSE(CostModel::PhysicalSubtreeHasParallelSource(phys_knn, &opt_ctx));
}

TEST(SpatialPlanExplainTest, SpatialPredSpecSharedLookupAndFlip) {
  ASSERT_EQ(kSpatialPredTable.size(), 12u);

  struct ExpectedEntry {
    const char* lookup_name;
    size_t arity;
    SpatialPredKind fwd_kind;
    SpatialPredKind rev_kind;
    const char* sql_name;
  };

  constexpr ExpectedEntry kExpected[12] = {
      {"st_bbox_overlaps", 2, SpatialPredKind::BBOX_OVERLAPS,
       SpatialPredKind::BBOX_OVERLAPS, "&&"},
      {"ST_Intersects", 2, SpatialPredKind::INTERSECTS,
       SpatialPredKind::INTERSECTS, "ST_Intersects"},
      {"st_contains", 2, SpatialPredKind::CONTAINS, SpatialPredKind::WITHIN,
       "ST_Contains"},
      {"ST_WITHIN", 2, SpatialPredKind::WITHIN, SpatialPredKind::CONTAINS,
       "ST_Within"},
      {"st_covers", 2, SpatialPredKind::COVERS, SpatialPredKind::COVERED_BY,
       "ST_Covers"},
      {"st_coveredby", 2, SpatialPredKind::COVERED_BY, SpatialPredKind::COVERS,
       "ST_CoveredBy"},
      {"st_touches", 2, SpatialPredKind::TOUCHES, SpatialPredKind::TOUCHES,
       "ST_Touches"},
      {"st_crosses", 2, SpatialPredKind::CROSSES, SpatialPredKind::CROSSES,
       "ST_Crosses"},
      {"st_overlaps", 2, SpatialPredKind::OVERLAPS, SpatialPredKind::OVERLAPS,
       "ST_Overlaps"},
      {"st_equals", 2, SpatialPredKind::EQUALS, SpatialPredKind::EQUALS,
       "ST_Equals"},
      {"st_dwithin", 3, SpatialPredKind::DWITHIN, SpatialPredKind::DWITHIN,
       "ST_DWithin"},
      {"ST_DWithinSphere", 3, SpatialPredKind::DWITHIN_SPHERE,
       SpatialPredKind::DWITHIN_SPHERE, "ST_DWithinSphere"},
  };

  for (const auto& entry : kExpected) {
    const SpatialPredSpec* spec =
        LookupSpatialPredSpec(entry.lookup_name, entry.arity);
    ASSERT_NE(spec, nullptr) << entry.lookup_name;
    EXPECT_EQ(spec->arity, entry.arity) << entry.lookup_name;
    EXPECT_EQ(spec->fwd_kind, entry.fwd_kind) << entry.lookup_name;
    EXPECT_EQ(spec->rev_kind, entry.rev_kind) << entry.lookup_name;
    EXPECT_EQ(FlipSpatialPredKind(spec->fwd_kind), spec->rev_kind)
        << entry.lookup_name;
    EXPECT_EQ(FlipSpatialPredKind(spec->rev_kind), spec->fwd_kind)
        << entry.lookup_name;
    EXPECT_EQ(SpatialPredSqlName(spec->fwd_kind), entry.sql_name)
        << entry.lookup_name;

    // Arity mismatch must fail lookup.
    EXPECT_EQ(LookupSpatialPredSpec(entry.lookup_name, entry.arity + 1u),
              nullptr)
        << entry.lookup_name;
  }

  EXPECT_EQ(LookupSpatialPredSpec("st_distance", 2u), nullptr);
  EXPECT_EQ(LookupSpatialPredSpec("", 2u), nullptr);
}

TEST(SpatialPlanExplainTest, SpatialJoinExplainAndTelemetryFormatting) {
  auto make_child = [](std::vector<ColumnSchema> schema) {
    return std::make_unique<PhysicalValuesNode>(
        std::move(schema),
        std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>{});
  };

  std::vector<ColumnSchema> build_schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"a_geom", LogicalType{TypeId::GEOMETRY}},
  };
  std::vector<ColumnSchema> probe_schema = {
      ColumnSchema{"pid", LogicalType{TypeId::INT4}},
      ColumnSchema{"b_geom", LogicalType{TypeId::GEOMETRY}},
  };
  std::vector<ColumnSchema> joined_schema = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"a_geom", LogicalType{TypeId::GEOMETRY}},
      ColumnSchema{"pid", LogicalType{TypeId::INT4}},
      ColumnSchema{"b_geom", LogicalType{TypeId::GEOMETRY}},
  };

  // 1. 2-arg INTERSECTS INNER join.
  PhysicalSpatialJoinNode intersects_node(
      JoinType::INNER, SpatialPredKind::INTERSECTS,
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "a_geom"),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "b_geom"),
      /*probe_radius=*/nullptr, /*residual=*/nullptr,
      /*output_build_first=*/true, joined_schema, make_child(build_schema),
      make_child(probe_schema));

  const std::string intersects_explain = FormatExplainTree(intersects_node);
  EXPECT_NE(intersects_explain.find("SpatialJoin [INNER]"), std::string::npos)
      << intersects_explain;
  EXPECT_NE(intersects_explain.find("ST_Intersects(a_geom, b_geom)"),
            std::string::npos)
      << intersects_explain;

  // 2. 2-arg BBOX_OVERLAPS INNER join.
  PhysicalSpatialJoinNode bbox_node(
      JoinType::INNER, SpatialPredKind::BBOX_OVERLAPS,
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "a_geom"),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "b_geom"),
      /*probe_radius=*/nullptr, /*residual=*/nullptr,
      /*output_build_first=*/true, joined_schema, make_child(build_schema),
      make_child(probe_schema));

  const std::string bbox_explain = FormatExplainTree(bbox_node);
  EXPECT_NE(bbox_explain.find("SpatialJoin [INNER]"), std::string::npos)
      << bbox_explain;
  EXPECT_NE(bbox_explain.find("&&"), std::string::npos) << bbox_explain;

  // 3. 3-arg DWITHIN LEFT join with residual condition + telemetry.
  auto residual = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                              "id"),
      std::make_unique<PhysicalColumnRefExpr>(2, LogicalType{TypeId::INT4},
                                              "pid"));
  PhysicalSpatialJoinNode dwithin_node(
      JoinType::LEFT, SpatialPredKind::DWITHIN,
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "a_geom"),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "b_geom"),
      std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(100.0)),
      std::move(residual), /*output_build_first=*/true, joined_schema,
      make_child(build_schema), make_child(probe_schema));

  const std::string dwithin_explain = FormatExplainTree(dwithin_node);
  EXPECT_NE(dwithin_explain.find("SpatialJoin [LEFT]"), std::string::npos)
      << dwithin_explain;
  EXPECT_NE(dwithin_explain.find("ST_DWithin(a_geom, b_geom, 100"),
            std::string::npos)
      << dwithin_explain;
  EXPECT_NE(dwithin_explain.find("residual="), std::string::npos)
      << dwithin_explain;

  // Verify `ForEachPhysicalNodeExpr` visits all 4 child expressions.
  size_t visited_expr_count = 0;
  ForEachPhysicalNodeExpr(
      dwithin_node, [&](const PhysicalExpr&) { ++visited_expr_count; },
      /*include_epq_predicates=*/false);
  EXPECT_EQ(visited_expr_count, 4u);

  // Verify `AddSpatialJoinStats` and `prepared_hits=42` rendering.
  detail::PipelineTelemetryTable telemetry;
  telemetry.Register(&dwithin_node);
  telemetry.IncrementLoops(&dwithin_node);
  telemetry.AddStats(&dwithin_node, /*rows=*/50, /*elapsed_ms=*/2.50);
  telemetry.AddSpatialJoinStats(&dwithin_node, /*rtree_nodes=*/11,
                                /*bbox_candidates=*/250,
                                /*refine_rejected=*/90,
                                /*prepared_hits=*/42);

  const std::string analyze_out = FormatExplainTree(
      dwithin_node, &telemetry.records, /*total_elapsed_ms=*/3.00,
      /*show_buffers=*/true);
  EXPECT_NE(analyze_out.find("(spatial: rtree_nodes=11 bbox_candidates=250 "
                             "refine_rejected=90 prepared_hits=42)"),
            std::string::npos)
      << analyze_out;

  // 4. Flipped orientation (`output_build_first == false`): `residual` MUST
  //    resolve slots against logical `left || right` (`probe || build`).
  auto flipped_residual = std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::GT, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(0, LogicalType{TypeId::INT4},
                                              "pid"),
      std::make_unique<PhysicalColumnRefExpr>(2, LogicalType{TypeId::INT4},
                                              "id"));
  PhysicalSpatialJoinNode flipped_node(
      JoinType::RIGHT, SpatialPredKind::CONTAINS,
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "b_geom"),
      std::make_unique<PhysicalColumnRefExpr>(1, LogicalType{TypeId::GEOMETRY},
                                              "a_geom"),
      /*probe_radius=*/nullptr, std::move(flipped_residual),
      /*output_build_first=*/false, joined_schema, make_child(probe_schema),
      make_child(build_schema));
  const std::string flipped_explain = FormatExplainTree(flipped_node);
  EXPECT_NE(flipped_explain.find("SpatialJoin [RIGHT]"), std::string::npos)
      << flipped_explain;
  EXPECT_NE(flipped_explain.find("ST_Contains(b_geom, a_geom)"),
            std::string::npos)
      << flipped_explain;
  EXPECT_NE(flipped_explain.find("residual=pid > id"), std::string::npos)
      << flipped_explain;
}

}  // namespace
}  // namespace rocksql
