// =============================================================================
// tests/unit/spatial_index_scan_test.cpp — PhysicalSpatialIndexScan Unit Tests
// =============================================================================
//
// Directly verifies `PhysicalSpatialIndexScan` and `PipelineBuilder` wiring
// over real `RocksEngine` + `TxnManager` + `Catalog` + `SpatialIndexManager`:
//   1. `PREDICATE_FILTER`: single predicates (`&&`, `ST_Intersects`,
//      `ST_Contains`, `ST_Within`, `ST_Covers`, `ST_CoveredBy`, `ST_Equals`,
//      `ST_DWithin`, `ST_DWithinSphere`), multi-atom `AND` narrowing, `OR` DNF
//      deduplication, leaf `BBoxContains`/`BBoxEquals` filtering, antimeridian
//      2-box `ST_DWithinSphere`, pure-`&&` zero-column `COUNT(*)` fast path,
//      and disjoint mixed-SRID `22023` fallback.
//   2. `ST_Equals` on `EMPTY`: falls back cleanly when `has_empty_rows ||
//      ryow_has_empty` and returns 0 rows cleanly when no `EMPTY` rows exist.
//   3. No-eager-fault `22023` parity: `NaN` radius, out-of-range geographic
//      query (including negative radius), and `ST_DWithinSphere(geom,
//      'POINT(200 0)', NULL)` return 0 rows on empty / all-NULL tables (and on
//      populated tables for `NULL` radius) while raising `22023` when a
//      non-NULL row exists.
//   4. `KNN_TOPK`: Euclidean & Spherical Best-First exact KNN (including
//      antimeridian points, `LIMIT`/`OFFSET`, `emit_distance_col`,
//      `knn_window_atoms` clip + `max_dist_cap` early stop, non-point query
//      `PreparedGeometryHandle`, RYOW uncommitted INSERT/UPDATE/DELETE overlay,
//      and `NULL`/`EMPTY` `NULLS LAST` fallback when `!col_is_not_null` or
//      `has_empty_rows` vs `filter_excludes_empty`).
//   5. Fallback & telemetry: historical `TRUNCATE` generation fallback,
//      `spatial_catchup_timeout_ms = 0` / missing manager fallback, MVCC
//      snapshot filtering (`spatial_mvcc_filtered`), and
//      `PipelineTelemetryTable` counters (`spatial_rtree_nodes_visited`,
//      `spatial_bbox_candidates`, `spatial_delta_scanned`,
//      `spatial_mvcc_filtered`, `spatial_refine_rejected`,
//      `spatial_fallback_exact`, plus `multiget_calls`).
// =============================================================================

#include "execution/operators/spatial_index_scan.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "function/function_registry.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/memory_pool.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

[[nodiscard]] Value MakeGeomVal(std::string_view wkt, int32_t srid = 4326) {
  auto rsg1 = geometry_codec::ParseText(wkt, srid);
  EXPECT_TRUE(rsg1.ok()) << wkt << ": " << rsg1.status().message();
  auto hdr = geometry_codec::ReadHeader(rsg1.value());
  EXPECT_TRUE(hdr.ok());
  return Value::MakeGeometry(std::move(rsg1).value(), hdr.value().subtype,
                             hdr.value().srid);
}

[[nodiscard]] Value MakePointVal(double x, double y, int32_t srid = 4326) {
  auto rsg1 = geometry_codec::EncodePoint(x, y, srid);
  EXPECT_TRUE(rsg1.ok());
  return Value::MakeGeometry(std::move(rsg1).value(), GeometrySubtype::POINT,
                             srid);
}

[[nodiscard]] std::unique_ptr<PhysicalExpr> MakeGeomColRef(uint32_t col_idx) {
  return std::make_unique<PhysicalColumnRefExpr>(
      col_idx, LogicalType::Geometry(GeometrySubtype::ANY, 0), "geom");
}

[[nodiscard]] std::unique_ptr<PhysicalExpr> MakeSpatialPredExpr(
    std::string_view func_name, uint32_t col_idx, const Value& query_val,
    std::optional<Value> radius_val = std::nullopt) {
  const ScalarFunction* fn =
      FunctionRegistry::Instance().LookupScalar(func_name);
  EXPECT_NE(fn, nullptr) << func_name;
  std::vector<std::unique_ptr<PhysicalExpr>> args;
  args.push_back(MakeGeomColRef(col_idx));
  args.push_back(std::make_unique<PhysicalConstantExpr>(query_val));
  if (radius_val.has_value()) {
    args.push_back(std::make_unique<PhysicalConstantExpr>(*radius_val));
  }
  return std::make_unique<PhysicalScalarFuncExpr>(
      fn, LogicalType{TypeId::BOOLEAN}, std::move(args));
}

[[nodiscard]] std::unique_ptr<PhysicalExpr> MakeTagEqFilter(uint32_t tag_col,
                                                            int32_t tag_val) {
  return std::make_unique<PhysicalBinaryExpr>(
      BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
      std::make_unique<PhysicalColumnRefExpr>(tag_col,
                                              LogicalType{TypeId::INT4}, "tag"),
      std::make_unique<PhysicalConstantExpr>(Value::MakeInt4(tag_val)));
}

[[nodiscard]] std::unique_ptr<PhysicalExpr> MakeAndExpr(
    std::unique_ptr<PhysicalExpr> a, std::unique_ptr<PhysicalExpr> b) {
  return std::make_unique<PhysicalBoolExpr>(BoolOp::AND, std::move(a),
                                            std::move(b));
}

[[nodiscard]] std::unique_ptr<PhysicalExpr> MakeOrExpr(
    std::unique_ptr<PhysicalExpr> a, std::unique_ptr<PhysicalExpr> b) {
  return std::make_unique<PhysicalBoolExpr>(BoolOp::OR, std::move(a),
                                            std::move(b));
}

[[nodiscard]] SpatialPredicateAtom MakeSpatialAtom(
    SpatialPredKind kind, const Value& query_val,
    std::optional<Value> radius_val = std::nullopt) {
  SpatialPredicateAtom atom;
  atom.kind = kind;
  atom.query_geom_expr = std::make_unique<PhysicalConstantExpr>(query_val);
  if (radius_val.has_value()) {
    atom.radius_expr = std::make_unique<PhysicalConstantExpr>(*radius_val);
  }
  return atom;
}

template <typename... AtomT>
[[nodiscard]] std::vector<SpatialPredicateAtom> MakeBranch(AtomT&&... atoms) {
  std::vector<SpatialPredicateAtom> branch;
  branch.reserve(sizeof...(AtomT));
  (branch.push_back(std::forward<AtomT>(atoms)), ...);
  return branch;
}

template <typename... BranchT>
[[nodiscard]] std::vector<std::vector<SpatialPredicateAtom>> MakeDnf(
    BranchT&&... branches) {
  std::vector<std::vector<SpatialPredicateAtom>> dnf;
  dnf.reserve(sizeof...(BranchT));
  (dnf.push_back(std::forward<BranchT>(branches)), ...);
  return dnf;
}

[[nodiscard]] std::vector<std::vector<SpatialPredicateAtom>> MakeSingleAtomDnf(
    SpatialPredKind kind, const Value& query_val,
    std::optional<Value> radius_val = std::nullopt) {
  return MakeDnf(
      MakeBranch(MakeSpatialAtom(kind, query_val, std::move(radius_val))));
}

class SpatialIndexScanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_spatial_scan_test_" + std::string(info->name()) + "_" +
            std::to_string(nonce));
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
    std::filesystem::create_directories(dir_, ec);

    RocksEngineOptions opts;
    opts.sync_wal = false;
    auto eng_res = RocksEngine::Open(dir_.string(), opts);
    ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
    engine_ = std::move(eng_res).value();

    txn_mgr_ = std::make_unique<TxnManager>(engine_.get(), /*sync_wal=*/false);
    auto cat_res = Catalog::Load(engine_.get(), /*sync_wal=*/false);
    ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
    catalog_ = std::move(cat_res).value();

    pool_ =
        std::make_unique<RootMemoryPool>(/*max_query_memory_bytes=*/32ULL << 20,
                                         /*oltp_shield_bytes=*/4ULL << 20);
    mgr_ = std::make_unique<SpatialIndexManager>(engine_.get(), txn_mgr_.get(),
                                                 catalog_.get(), pool_.get(),
                                                 /*scheduler=*/nullptr);
    ASSERT_TRUE(mgr_->RecoverOnOpen().ok());

    CreatePlacesTableAndIndex(/*geom_nullable=*/true);
  }

  void TearDown() override {
    if (mgr_ != nullptr) {
      mgr_->Stop();
      mgr_.reset();
    }
    catalog_.reset();
    txn_mgr_.reset();
    engine_.reset();
    pool_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  void CreatePlacesTableAndIndex(bool geom_nullable) {
    CreateTableRequest req;
    req.table_name = "places";
    req.columns = {
        {0, "id", LogicalType{TypeId::INT4}, false},
        {1, "tag", LogicalType{TypeId::INT4}, true},
        {2, "geom", LogicalType::Geometry(GeometrySubtype::ANY, 0),
         geom_nullable},
    };
    req.pk_column_names = {"id"};
    auto txn =
        txn_mgr_->Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(txn, nullptr);
    auto tres = catalog_->CreateTableInTxn(req, txn.get());
    ASSERT_TRUE(tres.ok()) << tres.status().message();
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get(), catalog_.get()).ok());
    table_ = tres.value();

    CreateIndexRequest ireq;
    ireq.table_name = "places";
    ireq.index_name = "idx_places_geom";
    ireq.key_columns = {{2, false}};
    ireq.access_method = IndexAccessMethod::GIST;
    ireq.sidecar_artifact_id = catalog_->AllocateSidecarArtifactId().value();
    ireq.am_spec = std::make_shared<SpatialIndexSpec>(
        SpatialOpClassKind::GIST_GEOMETRY_OPS_2D, /*node_capacity=*/4);

    auto itxn =
        txn_mgr_->Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(itxn, nullptr);
    auto ires = catalog_->CreateIndexInTxn(ireq, itxn.get());
    ASSERT_TRUE(ires.ok()) << ires.status().message();
    ASSERT_TRUE(itxn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(itxn.get(), catalog_.get()).ok());

    table_ = catalog_->GetTable("public", "places").value();
    ASSERT_EQ(table_->indexes.size(), 1u);
    index_ = table_->indexes[0];

    const uint64_t snap_ts = txn_mgr_->CurrentTimestamp();
    ASSERT_TRUE(mgr_->PrebuildIndexSnapshotToDir(table_, index_, snap_ts).ok());
    auto sub = txn_mgr_->change_stream()->Subscribe({table_->table_id});
    ASSERT_TRUE(mgr_->ActivatePrebuiltIndex(table_, index_, std::move(sub),
                                            snap_ts, snap_ts)
                    .ok());
  }

  void UpsertRow(int32_t id, Value tag, Value geom,
                 WriteIntent intent = WriteIntent::INSERT) {
    auto txn =
        txn_mgr_->Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk);
    const std::vector<Value> row = {Value::MakeInt4(id), std::move(tag),
                                    std::move(geom)};
    const std::string val =
        RowCodec::EncodeLiveRow(table_->schema_version, row);
    ASSERT_TRUE(txn->BufferPut(key, val, intent).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
  }

  void DeleteRow(int32_t id) {
    auto txn =
        txn_mgr_->Begin(IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE);
    ASSERT_NE(txn, nullptr);
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk);
    ASSERT_TRUE(txn->BufferDelete(key).ok());
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr_->Commit(txn.get()).ok());
  }

  void SyncIndex() { ASSERT_TRUE(mgr_->SyncIndexNow(index_.index_id).ok()); }

  [[nodiscard]] ExecContext MakeExecCtx(bool with_mgr = true) const {
    ExecContext ctx;
    ctx.services.catalog = catalog_.get();
    ctx.services.memory_pool = pool_.get();
    ctx.services.spatial_index_manager = with_mgr ? mgr_.get() : nullptr;
    ctx.config.spatial_catchup_timeout_ms = 200;
    ctx.config.spatial_knn_batch_size = 4;
    return ctx;
  }

  [[nodiscard]] Result<std::vector<std::vector<Value>>> DrainDirectScan(
      PhysicalSpatialIndexScan* op) {
    std::vector<std::vector<Value>> rows;
    DataChunk chunk;
    for (;;) {
      auto res = op->GetData(&chunk);
      if (!res.ok()) {
        op->Close();
        return res.status();
      }
      if (res.value() == SourceResult::FINISHED) {
        break;
      }
      for (size_t r = 0; r < chunk.size(); ++r) {
        std::vector<Value> row;
        row.reserve(chunk.column_count());
        for (size_t c = 0; c < chunk.column_count(); ++c) {
          row.push_back(chunk.data(c).GetValue(r));
        }
        rows.push_back(std::move(row));
      }
    }
    op->Close();
    return rows;
  }

  [[nodiscard]] std::unique_ptr<PhysicalSpatialIndexScanNode>
  MakeFilterPlanNode(std::vector<std::vector<SpatialPredicateAtom>> dnf,
                     std::unique_ptr<PhysicalExpr> residual_filter,
                     std::vector<uint32_t> proj_cols = {0},
                     bool index_path_exact_bbox_only = false) const {
    std::vector<ColumnSchema> schema;
    for (uint32_t c : proj_cols) {
      schema.push_back(
          ColumnSchema{table_->columns[c].name, table_->columns[c].type});
    }
    auto node = std::make_unique<PhysicalSpatialIndexScanNode>(
        table_, index_, /*col_idx=*/2u, SpatialScanMode::PREDICATE_FILTER,
        std::move(proj_cols), std::move(schema), std::move(residual_filter));
    node->predicate_dnf = std::move(dnf);
    node->index_path_exact_bbox_only = index_path_exact_bbox_only;
    return node;
  }

  [[nodiscard]] std::unique_ptr<PhysicalSpatialIndexScanNode> MakeKnnPlanNode(
      SpatialKnnMetric metric, Value query_val, uint64_t limit, uint64_t offset,
      bool emit_distance_col, bool col_is_not_null, bool filter_excludes_empty,
      std::vector<SpatialPredicateAtom> window_atoms = {},
      std::unique_ptr<PhysicalExpr> residual_filter = nullptr,
      std::vector<uint32_t> proj_cols = {0}) const {
    std::vector<ColumnSchema> schema;
    for (uint32_t c : proj_cols) {
      schema.push_back(
          ColumnSchema{table_->columns[c].name, table_->columns[c].type});
    }
    if (emit_distance_col) {
      schema.push_back(ColumnSchema{"dist", LogicalType{TypeId::FLOAT8}});
    }
    auto node = std::make_unique<PhysicalSpatialIndexScanNode>(
        table_, index_, /*col_idx=*/2u, SpatialScanMode::KNN_TOPK,
        std::move(proj_cols), std::move(schema), std::move(residual_filter));
    node->knn_metric = metric;
    node->knn_query_expr =
        std::make_unique<PhysicalConstantExpr>(std::move(query_val));
    node->knn_window_atoms = std::move(window_atoms);
    node->limit = limit;
    node->offset = offset;
    node->emit_distance_col = emit_distance_col;
    node->col_is_not_null = col_is_not_null;
    node->filter_excludes_empty = filter_excludes_empty;
    return node;
  }

  std::filesystem::path dir_;
  std::unique_ptr<RocksEngine> engine_;
  std::unique_ptr<TxnManager> txn_mgr_;
  std::unique_ptr<Catalog> catalog_;
  std::unique_ptr<RootMemoryPool> pool_;
  std::unique_ptr<SpatialIndexManager> mgr_;
  std::shared_ptr<const TableCatalogEntry> table_;
  IndexCatalogEntry index_;
};

TEST_F(SpatialIndexScanTest, PredicateFilterPredicatesAndDnfAndCountStar) {
  // Seed polygons, lines, and points, then compact + add delta & MVCC deletes.
  UpsertRow(1, Value::MakeInt4(1),
            MakeGeomVal("POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))"));
  UpsertRow(2, Value::MakeInt4(1),
            MakeGeomVal("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))"));
  UpsertRow(3, Value::MakeInt4(2), MakePointVal(1.5, 1.5));
  UpsertRow(4, Value::MakeInt4(1), MakeGeomVal("LINESTRING(0 2, 5 2)"));
  UpsertRow(5, Value::MakeInt4(1), MakePointVal(10.0, 10.0));
  UpsertRow(6, Value::MakeInt4(1), MakePointVal(1.5, 1.5));
  DeleteRow(6);

  SyncIndex();
  ASSERT_TRUE(mgr_->CompactIndex(index_.index_id, 0, /*force=*/true).ok());

  // Post-checkpoint delta mutation + MVCC visibility check.
  UpsertRow(7, Value::MakeInt4(1), MakePointVal(20.0, 20.0));
  SyncIndex();

  auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  ExecContext ctx = MakeExecCtx();

  // 0. Fold id=99 committed at T1 > T0 into `SpatialSegment` via non-forced
  //    `CompactAndCheckpoint(..., advance_min_visible_snapshot=false)` while
  //    `old_txn` stays open at T0: `SpatialSegment` emits `id=99` on the index
  //    fast path, which then fails MVCC visibility at `old_txn->read_ts()`,
  //    exercising `spatial_mvcc_filtered == 1`.
  {
    auto old_txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    UpsertRow(99, Value::MakeInt4(1), MakePointVal(50.0, 50.0));
    SyncIndex();
    auto sidx = mgr_->GetIndex(index_.index_id);
    ASSERT_NE(sidx, nullptr);
    const uint64_t vis_99 = sidx->visible_ts();
    ASSERT_TRUE(sidx->CompactAndCheckpoint(
                        vis_99, /*advance_min_visible_snapshot=*/false)
                    .ok());

    const Value q99 = MakePointVal(50.0, 50.0);
    detail::PipelineTelemetryTable tel;
    auto node =
        MakeFilterPlanNode({}, MakeSpatialPredExpr("st_intersects", 2u, q99));
    tel.Register(node.get());
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::INTERSECTS, q99), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_intersects", 2u, q99), old_txn.get(), &ctx,
        &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok());
    EXPECT_TRUE(res.value().empty());
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
    EXPECT_EQ(tel.records[0].spatial_mvcc_filtered, 1u);

    DeleteRow(99);
    SyncIndex();
    ASSERT_TRUE(mgr_->CompactIndex(index_.index_id, 0, /*force=*/true).ok());
    // Re-insert id=7 as a post-compaction delta entry while keeping `old_txn`
    // open so `SyncIndex()` keeps `id=7` inside `SpatialDeltaStore`
    // (because `OldestActiveReadTs() <= old_txn->read_ts() == applied_ts_`).
    UpsertRow(10, Value::MakeInt4(1), MakePointVal(30.0, 30.0));
    SyncIndex();
    txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  }

  // 1. Single predicate `ST_Intersects` + `PipelineBuilder::BuildExecutor`.
  {
    const Value q =
        MakeGeomVal("POLYGON((0.5 0.5, 3 0.5, 3 3, 0.5 3, 0.5 0.5))");
    auto node =
        MakeFilterPlanNode(MakeSingleAtomDnf(SpatialPredKind::INTERSECTS, q),
                           MakeSpatialPredExpr("st_intersects", 2u, q));

    auto exec_res = PipelineBuilder::BuildExecutor(
        *node, txn.get(), catalog_.get(), /*collect_telemetry=*/true, &ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    auto exec = std::move(exec_res).value();
    ASSERT_FALSE(exec->stage_meta().empty());
    EXPECT_TRUE(exec->stage_meta().back().must_run_serial);
    ASSERT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    std::vector<int32_t> ids;
    for (const auto& r : rows) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 2, 3, 4}));

    ASSERT_EQ(exec->telemetry().size(), 1u);
    const OperatorTelemetry& tel = exec->telemetry()[0];
    EXPECT_FALSE(tel.spatial_fallback_exact);
    EXPECT_GT(tel.spatial_rtree_nodes_visited, 0u);
    EXPECT_EQ(tel.spatial_bbox_candidates, 4u);
    EXPECT_GE(tel.spatial_delta_scanned, 1u);
    EXPECT_GT(tel.multiget_calls, 0u);
  }

  // 2. Leaf tightness checks: `CONTAINS`, `WITHIN`, `COVERS`, `COVERED_BY`,
  //    `EQUALS` plus `spatial_refine_rejected` verification.
  {
    const Value inner =
        MakeGeomVal("POLYGON((0.5 0.5, 3 0.5, 3 3, 0.5 3, 0.5 0.5))");
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::CONTAINS, inner), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_contains", 2u, inner), txn.get(), &ctx);
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok()) << rows_res.status().message();
    ASSERT_EQ(rows_res.value().size(), 1u);
    EXPECT_EQ(rows_res.value()[0][0].GetInt4(), 1);
  }
  {
    const Value outer =
        MakeGeomVal("POLYGON((0.5 0.5, 3 0.5, 3 3, 0.5 3, 0.5 0.5))");
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::WITHIN, outer), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_within", 2u, outer), txn.get(), &ctx);
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok());
    std::vector<int32_t> ids;
    for (const auto& r : rows_res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{2, 3}));
  }
  {
    const Value pt_on_edge = MakePointVal(0.0, 2.0);
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::COVERS, pt_on_edge), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_covers", 2u, pt_on_edge), txn.get(), &ctx);
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok());
    std::vector<int32_t> ids;
    for (const auto& r : rows_res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 4}));
  }
  {
    const Value outer =
        MakeGeomVal("POLYGON((0.5 0.5, 3 0.5, 3 3, 0.5 3, 0.5 0.5))");
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::COVERED_BY, outer), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_coveredby", 2u, outer), txn.get(), &ctx);
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok());
    std::vector<int32_t> ids;
    for (const auto& r : rows_res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{2, 3}));
  }
  {
    const Value eq_box = MakeGeomVal("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))");
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::EQUALS, eq_box), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_equals", 2u, eq_box), txn.get(), &ctx);
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok());
    ASSERT_EQ(rows_res.value().size(), 1u);
    EXPECT_EQ(rows_res.value()[0][0].GetInt4(), 2);
  }
  {
    // Verify `spatial_refine_rejected > 0` when BBox overlaps id=1, 2, 3 but
    // residual `tag = 1` rejects id=3.
    const Value q_pt = MakePointVal(1.5, 1.5);
    detail::PipelineTelemetryTable tel;
    auto node = MakeFilterPlanNode(
        {}, MakeAndExpr(MakeSpatialPredExpr("st_intersects", 2u, q_pt),
                        MakeTagEqFilter(1u, 1)));
    tel.Register(node.get());
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::INTERSECTS, q_pt), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0},
        MakeAndExpr(MakeSpatialPredExpr("st_intersects", 2u, q_pt),
                    MakeTagEqFilter(1u, 1)),
        txn.get(), &ctx, &tel, node.get());
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok());
    std::vector<int32_t> ids;
    for (const auto& r : rows_res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 2}));
    EXPECT_EQ(tel.records[0].spatial_refine_rejected, 1u);
  }

  // 3. Multi-atom `AND` narrowing + `OR` DNF deduplication.
  {
    const Value q1 = MakePointVal(1.5, 1.5);
    const Value q2 = MakePointVal(10.0, 10.0);
    const Value q3 = MakePointVal(20.0, 20.0);
    auto dnf =
        MakeDnf(MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN, q1,
                                           Value::MakeFloat8(0.1)),
                           MakeSpatialAtom(SpatialPredKind::INTERSECTS, q1)),
                MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN, q2,
                                           Value::MakeFloat8(0.5))),
                MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN, q3,
                                           Value::MakeFloat8(0.5))),
                MakeBranch(MakeSpatialAtom(SpatialPredKind::INTERSECTS, q1)));
    auto pred = MakeOrExpr(
        MakeOrExpr(
            MakeAndExpr(MakeSpatialPredExpr("st_dwithin", 2u, q1,
                                            Value::MakeFloat8(0.1)),
                        MakeSpatialPredExpr("st_intersects", 2u, q1)),
            MakeSpatialPredExpr("st_dwithin", 2u, q2, Value::MakeFloat8(0.5))),
        MakeOrExpr(
            MakeSpatialPredExpr("st_dwithin", 2u, q3, Value::MakeFloat8(0.5)),
            MakeSpatialPredExpr("st_intersects", 2u, q1)));
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER, std::move(dnf),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0}, std::move(pred), txn.get(), &ctx);
    auto rows_res = DrainDirectScan(&scan);
    ASSERT_TRUE(rows_res.ok());
    std::vector<int32_t> ids;
    for (const auto& r : rows_res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 2, 3, 5, 7}));
  }

  // 4. Pure-`&&` zero-column `COUNT(*)` fast path (`index_path_exact_bbox_only`).
  {
    const Value q =
        MakeGeomVal("POLYGON((0.5 0.5, 3 0.5, 3 3, 0.5 3, 0.5 0.5))");
    auto node = MakeFilterPlanNode(
        MakeSingleAtomDnf(SpatialPredKind::BBOX_OVERLAPS, q),
        MakeSpatialPredExpr("st_bbox_overlaps", 2u, q),
        /*proj_cols=*/{}, /*index_path_exact_bbox_only=*/true);

    auto exec_res = PipelineBuilder::BuildExecutor(
        *node, txn.get(), catalog_.get(), /*collect_telemetry=*/true, &ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    auto exec = std::move(exec_res).value();
    ASSERT_TRUE(exec->Execute().ok());
    EXPECT_EQ(exec->result_row_count(), 4u);
    ASSERT_EQ(exec->telemetry().size(), 1u);
    EXPECT_FALSE(exec->telemetry()[0].spatial_fallback_exact);
    EXPECT_EQ(exec->telemetry()[0].spatial_refine_rejected, 0u);
  }

  // 5. Disjoint mixed-SRID `22023` fallback even for pure `&&` `COUNT(*)`!
  UpsertRow(8, Value::MakeInt4(1), MakePointVal(99.0, 99.0, /*srid=*/3857));
  SyncIndex();
  {
    auto txn2 = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    const Value q = MakeGeomVal("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))", 4326);
    detail::PipelineTelemetryTable tel;
    auto node = MakeFilterPlanNode(
        {}, MakeSpatialPredExpr("st_bbox_overlaps", 2u, q),
        /*proj_cols=*/{}, /*index_path_exact_bbox_only=*/true);
    tel.Register(node.get());
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::BBOX_OVERLAPS, q),
        /*index_path_exact_bbox_only=*/true, SpatialKnnMetric::EUCLIDEAN,
        nullptr, {}, 0, 0, false, false, false, {},
        MakeSpatialPredExpr("st_bbox_overlaps", 2u, q), txn2.get(), &ctx, &tel,
        node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_TRUE(tel.records[0].spatial_fallback_exact);
  }
}

TEST_F(SpatialIndexScanTest, AntimeridianDWithinSphereTwoBoxSplit) {
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(179.95, 0.0, 4326));
  UpsertRow(2, Value::MakeInt4(1), MakePointVal(-179.95, 0.0, 4326));
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(0.0, 0.0, 4326));
  SyncIndex();

  auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
  ExecContext ctx = MakeExecCtx();
  const Value q = MakePointVal(179.99, 0.0, 4326);
  const Value meters = Value::MakeFloat8(25000.0);

  detail::PipelineTelemetryTable tel;
  auto node = MakeFilterPlanNode(
      {}, MakeSpatialPredExpr("st_dwithinsphere", 2u, q, meters));
  tel.Register(node.get());

  PhysicalSpatialIndexScan scan(
      table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
      MakeSingleAtomDnf(SpatialPredKind::DWITHIN_SPHERE, q, meters), false,
      SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false, {0},
      MakeSpatialPredExpr("st_dwithinsphere", 2u, q, meters), txn.get(), &ctx,
      &tel, node.get());
  auto res = DrainDirectScan(&scan);
  ASSERT_TRUE(res.ok()) << res.status().message();
  std::vector<int32_t> ids;
  for (const auto& r : res.value()) {
    ids.push_back(r[0].GetInt4());
  }
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(ids, (std::vector<int32_t>{1, 2}));
  EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
}

TEST_F(SpatialIndexScanTest, StEqualsEmptyParityWithAndWithoutEmptyRows) {
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326));
  SyncIndex();

  const Value empty_q = MakeGeomVal("POINT EMPTY", 4326);
  ExecContext ctx = MakeExecCtx();

  // 1. No EMPTY rows in table -> returns 0 rows cleanly on index path.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    detail::PipelineTelemetryTable tel;
    auto node =
        MakeFilterPlanNode({}, MakeSpatialPredExpr("st_equals", 2u, empty_q));
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::EQUALS, empty_q), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_equals", 2u, empty_q), txn.get(), &ctx,
        &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().empty());
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
  }

  // 2. Uncommitted RYOW EMPTY row -> falls back cleanly and returns that row.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ,
                               AccessMode::READ_WRITE);
    const Value pk[1] = {Value::MakeInt4(2)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk);
    const std::vector<Value> row = {Value::MakeInt4(2), Value::MakeInt4(1),
                                    MakeGeomVal("POLYGON EMPTY", 4326)};
    ASSERT_TRUE(
        txn->BufferPut(key,
                       RowCodec::EncodeLiveRow(table_->schema_version, row),
                       WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    detail::PipelineTelemetryTable tel;
    auto node =
        MakeFilterPlanNode({}, MakeSpatialPredExpr("st_equals", 2u, empty_q));
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::EQUALS, empty_q), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_equals", 2u, empty_q), txn.get(), &ctx,
        &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 2);
    EXPECT_TRUE(tel.records[0].spatial_fallback_exact);
  }

  // 3. Committed EMPTY row (`snapshot.has_empty_rows == true`) -> returns row.
  UpsertRow(3, Value::MakeInt4(1), MakeGeomVal("LINESTRING EMPTY", 4326));
  SyncIndex();
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::EQUALS, empty_q), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_equals", 2u, empty_q), txn.get(), &ctx);
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 1u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 3);
  }
}

TEST_F(SpatialIndexScanTest, NoEagerFault22023Parity) {
  ExecContext ctx = MakeExecCtx();
  const Value valid_pt = MakePointVal(0.0, 0.0, 4326);
  const Value oob_pt = MakePointVal(200.0, 0.0, 4326);
  const double nan_val = std::numeric_limits<double>::quiet_NaN();

  auto check_filter = [&](SpatialPredKind kind, std::string_view fn,
                          const Value& q, const Value& r) {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(kind, q, r), false, SpatialKnnMetric::EUCLIDEAN,
        nullptr, {}, 0, 0, false, false, false, {0},
        MakeSpatialPredExpr(fn, 2u, q, r), txn.get(), &ctx);
    return DrainDirectScan(&scan);
  };

  // 1. Empty table -> 0 rows, NO 22023 for NaN radius, OOB coord, or NULL radius.
  EXPECT_TRUE(check_filter(SpatialPredKind::DWITHIN, "st_dwithin", valid_pt,
                           Value::MakeFloat8(nan_val))
                  .ok());
  EXPECT_TRUE(check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                           oob_pt, Value::MakeFloat8(100.0))
                  .ok());
  EXPECT_TRUE(check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                           oob_pt, Value::MakeFloat8(-5.0))
                  .ok());
  EXPECT_TRUE(check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                           oob_pt, Value::Null(TypeId::FLOAT8))
                  .ok());

  // 2. Table with ONLY NULL geom rows -> still 0 rows, NO 22023.
  UpsertRow(1, Value::MakeInt4(1), Value::Null(LogicalType::Geometry()));
  SyncIndex();
  {
    auto r1 = check_filter(SpatialPredKind::DWITHIN, "st_dwithin", valid_pt,
                           Value::MakeFloat8(nan_val));
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    EXPECT_TRUE(r1.value().empty());

    auto r2 = check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                           oob_pt, Value::MakeFloat8(100.0));
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    EXPECT_TRUE(r2.value().empty());

    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    PhysicalSpatialIndexScan knn_oob(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::SPHERICAL,
        std::make_unique<PhysicalConstantExpr>(oob_pt), {}, 5, 0, true, false,
        false, {0}, nullptr, txn.get(), &ctx);
    auto r_knn = DrainDirectScan(&knn_oob);
    ASSERT_TRUE(r_knn.ok()) << r_knn.status().message();
    EXPECT_EQ(r_knn.value().size(), 1u);
    EXPECT_TRUE(r_knn.value()[0][1].IsNull());
  }

  // 3. Insert one non-NULL row -> NULL radius still returns 0 rows cleanly
  //    without 22023, while NaN radius and OOB non-NULL radius raise 22023!
  UpsertRow(2, Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326));
  SyncIndex();
  {
    auto r_null_rad =
        check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                     oob_pt, Value::Null(TypeId::FLOAT8));
    ASSERT_TRUE(r_null_rad.ok()) << r_null_rad.status().message();
    EXPECT_TRUE(r_null_rad.value().empty());

    auto r_nan = check_filter(SpatialPredKind::DWITHIN, "st_dwithin", valid_pt,
                              Value::MakeFloat8(nan_val));
    ASSERT_FALSE(r_nan.ok());
    EXPECT_EQ(r_nan.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto r_oob =
        check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                     oob_pt, Value::MakeFloat8(100.0));
    ASSERT_FALSE(r_oob.ok());
    EXPECT_EQ(r_oob.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto r_oob_neg =
        check_filter(SpatialPredKind::DWITHIN_SPHERE, "st_dwithinsphere",
                     oob_pt, Value::MakeFloat8(-5.0));
    ASSERT_FALSE(r_oob_neg.ok());
    EXPECT_EQ(r_oob_neg.status().sql_state(),
              SqlState::INVALID_PARAMETER_VALUE);

    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    PhysicalSpatialIndexScan knn_oob(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::SPHERICAL,
        std::make_unique<PhysicalConstantExpr>(oob_pt), {}, 5, 0, true, false,
        false, {0}, nullptr, txn.get(), &ctx);
    auto r_knn = DrainDirectScan(&knn_oob);
    ASSERT_FALSE(r_knn.ok());
    EXPECT_EQ(r_knn.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }
}

TEST_F(SpatialIndexScanTest, KnnTopKEuclideanSphericalClipRyowAndNullsLast) {
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(1.0, 0.0, 4326));
  UpsertRow(2, Value::MakeInt4(1), MakePointVal(3.0, 0.0, 4326));
  UpsertRow(3, Value::MakeInt4(2), MakePointVal(2.0, 0.0, 4326));
  UpsertRow(4, Value::MakeInt4(1), MakePointVal(5.0, 0.0, 4326));
  UpsertRow(5, Value::MakeInt4(1), MakePointVal(179.95, 0.0, 4326));
  UpsertRow(6, Value::MakeInt4(1), MakePointVal(-179.95, 0.0, 4326));
  UpsertRow(7, Value::MakeInt4(1), MakeGeomVal("POINT EMPTY", 4326));
  UpsertRow(8, Value::MakeInt4(1), Value::Null(LogicalType::Geometry()));
  UpsertRow(9, Value::MakeInt4(1), MakePointVal(0.5, 0.0, 4326));
  DeleteRow(9);
  SyncIndex();

  ExecContext ctx = MakeExecCtx();

  // 1. Euclidean KNN with tag=1 residual filter, OFFSET 1 LIMIT 2, emit_dist=true,
  //    plus RYOW uncommitted INSERT(10 @ 0.2), UPDATE(4 -> 1.5), DELETE(1).
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ,
                               AccessMode::READ_WRITE);
    auto put_ryow = [&](int32_t id, int32_t tag, Value geom,
                        WriteIntent intent) {
      const Value pk[1] = {Value::MakeInt4(id)};
      const std::string key =
          KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk);
      const std::vector<Value> row = {Value::MakeInt4(id), Value::MakeInt4(tag),
                                      std::move(geom)};
      ASSERT_TRUE(
          txn->BufferPut(key,
                         RowCodec::EncodeLiveRow(table_->schema_version, row),
                         intent)
              .ok());
    };
    put_ryow(10, 1, MakePointVal(0.2, 0.0, 4326), WriteIntent::INSERT);
    put_ryow(4, 1, MakePointVal(1.5, 0.0, 4326), WriteIntent::UPDATE_OR_DELETE);
    {
      const Value pk[1] = {Value::MakeInt4(1)};
      const std::string key =
          KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk);
      ASSERT_TRUE(txn->BufferDelete(key).ok());
    }
    ASSERT_TRUE(txn->CommitStatement().ok());

    const Value q = MakePointVal(0.0, 0.0, 4326);
    detail::PipelineTelemetryTable tel;
    auto node = MakeKnnPlanNode(SpatialKnnMetric::EUCLIDEAN, q, /*limit=*/2,
                                /*offset=*/1, /*emit_distance_col=*/true,
                                /*col_is_not_null=*/false,
                                /*filter_excludes_empty=*/false, {},
                                MakeTagEqFilter(1u, 1));
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::EUCLIDEAN, std::make_unique<PhysicalConstantExpr>(q),
        {}, 2, 1, true, false, false, {0}, MakeTagEqFilter(1u, 1), txn.get(),
        &ctx, &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 2u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 4);
    EXPECT_NEAR(res.value()[0][1].GetFloat8(), 1.5, 1e-9);
    EXPECT_EQ(res.value()[1][0].GetInt4(), 2);
    EXPECT_NEAR(res.value()[1][1].GetFloat8(), 3.0, 1e-9);
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
    EXPECT_GT(tel.records[0].spatial_refine_rejected, 0u);
  }

  // 2. Spherical Best-First KNN near antimeridian + window clip + max_dist_cap
  //    + `PipelineBuilder::BuildExecutor`.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    const Value q_anti = MakePointVal(179.99, 0.0, 4326);
    std::vector<SpatialPredicateAtom> win = MakeBranch(MakeSpatialAtom(
        SpatialPredKind::DWITHIN_SPHERE, q_anti, Value::MakeFloat8(15000.0)));
    auto res_filt = MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                        Value::MakeFloat8(15000.0));
    auto node = MakeKnnPlanNode(
        SpatialKnnMetric::SPHERICAL, q_anti, /*limit=*/5, /*offset=*/0,
        /*emit_distance_col=*/true, /*col_is_not_null=*/true,
        /*filter_excludes_empty=*/true, std::move(win), std::move(res_filt));

    auto exec_res = PipelineBuilder::BuildExecutor(
        *node, txn.get(), catalog_.get(), /*collect_telemetry=*/true, &ctx);
    ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
    auto exec = std::move(exec_res).value();
    ASSERT_TRUE(exec->Execute().ok());
    auto rows = exec->TakeResultRows();
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0][0].GetInt4(), 5);
    EXPECT_EQ(rows[1][0].GetInt4(), 6);
    EXPECT_LT(rows[0][1].GetFloat8(), rows[1][1].GetFloat8());
    EXPECT_FALSE(exec->telemetry()[0].spatial_fallback_exact);
  }

  // 2b. Euclidean KNN with `ST_Within` window tightness constraint
  //     (`MultiClipStrTreeCursor` leaf-tightness path).
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    const Value poly =
        MakeGeomVal("POLYGON((0.5 -1, 3.5 -1, 3.5 1, 0.5 1, 0.5 -1))", 4326);
    const Value q_pt = MakePointVal(0.0, 0.0, 4326);
    std::vector<SpatialPredicateAtom> win =
        MakeBranch(MakeSpatialAtom(SpatialPredKind::WITHIN, poly));
    auto res_filt = MakeSpatialPredExpr("st_within", 2u, poly);
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::EUCLIDEAN,
        std::make_unique<PhysicalConstantExpr>(q_pt), std::move(win), 5, 0,
        true, /*col_is_not_null=*/true, /*filter_excludes_empty=*/true, {0},
        std::move(res_filt), txn.get(), &ctx);
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    // Inside [0.5, 3.5]x[-1, 1]: id=1 (1,0), id=3 (2,0), id=2 (3,0).
    ASSERT_EQ(res.value().size(), 3u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 1);
    EXPECT_EQ(res.value()[1][0].GetInt4(), 3);
    EXPECT_EQ(res.value()[2][0].GetInt4(), 2);
  }

  // 3. Non-point polygon query (`PreparedGeometryHandle` reuse) + `NULLS LAST`
  //    fallback when `accepted.size() < target` and `!col_is_not_null`.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    const Value poly_q = MakeGeomVal(
        "POLYGON((0.8 -0.2, 1.2 -0.2, 1.2 0.2, 0.8 0.2, 0.8 -0.2))", 4326);
    detail::PipelineTelemetryTable tel;
    auto node = MakeKnnPlanNode(SpatialKnnMetric::EUCLIDEAN, poly_q,
                                /*limit=*/20, /*offset=*/0,
                                /*emit_distance_col=*/true,
                                /*col_is_not_null=*/false,
                                /*filter_excludes_empty=*/false);
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::EUCLIDEAN,
        std::make_unique<PhysicalConstantExpr>(poly_q), {}, 20, 0, true, false,
        false, {0}, nullptr, txn.get(), &ctx, &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 8u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 1);
    EXPECT_NEAR(res.value()[0][1].GetFloat8(), 0.0, 1e-9);
    EXPECT_TRUE(res.value()[6][1].IsNull());
    EXPECT_TRUE(res.value()[7][1].IsNull());
    EXPECT_TRUE(tel.records[0].spatial_fallback_exact);
  }
}

TEST_F(SpatialIndexScanTest,
       HistoricalTruncateTimeoutAndMissingManagerFallback) {
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326));
  UpsertRow(2, Value::MakeInt4(1), MakePointVal(5.0, 5.0, 4326));
  SyncIndex();

  const Value q = MakePointVal(1.0, 1.0, 4326);

  // 1. Missing `SpatialIndexManager` -> fallback exact scan succeeds.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    ExecContext ctx = MakeExecCtx(/*with_mgr=*/false);
    detail::PipelineTelemetryTable tel;
    auto node =
        MakeFilterPlanNode({}, MakeSpatialPredExpr("st_intersects", 2u, q));
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::INTERSECTS, q), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_intersects", 2u, q), txn.get(), &ctx, &tel,
        node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().size(), 1u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 1);
    EXPECT_TRUE(tel.records[0].spatial_fallback_exact);
  }

  // 2. Unsynced new write + `spatial_catchup_timeout_ms = 0` -> fallback.
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326));
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    ExecContext ctx = MakeExecCtx(/*with_mgr=*/true);
    ctx.config.spatial_catchup_timeout_ms = 0;
    detail::PipelineTelemetryTable tel;
    auto node =
        MakeFilterPlanNode({}, MakeSpatialPredExpr("st_intersects", 2u, q));
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::INTERSECTS, q), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_intersects", 2u, q), txn.get(), &ctx, &tel,
        node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().size(), 2u);
    EXPECT_TRUE(tel.records[0].spatial_fallback_exact);
  }

  // 3. Historical `TRUNCATE` generation -> fallback reads pre-truncate rows.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    auto tbl_copy = std::make_shared<TableCatalogEntry>(*table_);
    const uint32_t orig_sid = tbl_copy->effective_storage_id();
    tbl_copy->storage_id = orig_sid + 500u;
    tbl_copy->storage_history.push_back(StorageGenerationEntry{
        .storage_id = orig_sid, .replaced_commit_ts = txn->read_ts() + 100});

    ExecContext ctx = MakeExecCtx(/*with_mgr=*/true);
    detail::PipelineTelemetryTable tel;
    auto node =
        MakeFilterPlanNode({}, MakeSpatialPredExpr("st_intersects", 2u, q));
    tel.Register(node.get());

    PhysicalSpatialIndexScan scan(
        tbl_copy, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::INTERSECTS, q), false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, MakeSpatialPredExpr("st_intersects", 2u, q), txn.get(), &ctx, &tel,
        node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().size(), 2u);
    EXPECT_TRUE(tel.records[0].spatial_fallback_exact);
  }
}

TEST_F(SpatialIndexScanTest, DisjointAndAtomsNonPointAndWithinUnsat) {
  // Segment rows: two large polygons covering both POINT(1 1) and POINT(9 9),
  // plus distracting partial-match geometries that match only one atom.
  UpsertRow(1, Value::MakeInt4(1),
            MakeGeomVal("POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))"));
  UpsertRow(2, Value::MakeInt4(1), MakeGeomVal("LINESTRING(1 0, 1 10)"));
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(1.0, 1.0));
  UpsertRow(4, Value::MakeInt4(1), MakePointVal(9.0, 9.0));
  UpsertRow(5, Value::MakeInt4(1),
            MakeGeomVal("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))"));
  UpsertRow(
      6, Value::MakeInt4(1),
      MakeGeomVal("POLYGON((0.5 0.5, 9.5 0.5, 9.5 9.5, 0.5 9.5, 0.5 0.5))"));
  SyncIndex();
  ASSERT_TRUE(mgr_->CompactIndex(index_.index_id, 0, /*force=*/true).ok());

  const Value p1 = MakePointVal(1.0, 1.0);
  const Value p9 = MakePointVal(9.0, 9.0);
  ExecContext ctx = MakeExecCtx();

  // 1. Disjoint `&&` atoms in `PREDICATE_FILTER` (full projection and
  //    `COUNT(*)` zero-col fast path) must NOT mark `unsat = true`!
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    // Uncommitted RYOW polygon spanning both points too.
    const Value pk7[1] = {Value::MakeInt4(7)};
    const std::string key7 =
        KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk7);
    const std::vector<Value> row7 = {
        Value::MakeInt4(7), Value::MakeInt4(1),
        MakeGeomVal("POLYGON((0.2 0.2, 9.8 0.2, 9.8 9.8, 0.2 9.8, 0.2 0.2))")};
    ASSERT_TRUE(
        txn->BufferPut(key7,
                       RowCodec::EncodeLiveRow(table_->schema_version, row7),
                       WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    auto dnf = MakeDnf(
        MakeBranch(MakeSpatialAtom(SpatialPredKind::BBOX_OVERLAPS, p1),
                   MakeSpatialAtom(SpatialPredKind::BBOX_OVERLAPS, p9)));
    auto filt = MakeAndExpr(MakeSpatialPredExpr("st_bbox_overlaps", 2u, p1),
                            MakeSpatialPredExpr("st_bbox_overlaps", 2u, p9));
    detail::PipelineTelemetryTable tel;
    auto node = MakeFilterPlanNode({}, nullptr);
    tel.Register(node.get());

    {
      auto zero_node =
          MakeFilterPlanNode(std::move(dnf), nullptr, /*proj_cols=*/{},
                             /*index_path_exact_bbox_only=*/true);
      auto exec_res =
          PipelineBuilder::BuildExecutor(*zero_node, txn.get(), catalog_.get(),
                                         /*collect_telemetry=*/true, &ctx);
      ASSERT_TRUE(exec_res.ok()) << exec_res.status().message();
      auto exec = std::move(exec_res).value();
      ASSERT_TRUE(exec->Execute().ok());
      EXPECT_EQ(exec->result_row_count(), 3u);
      EXPECT_FALSE(exec->telemetry()[0].spatial_fallback_exact);
    }

    auto dnf_proj = MakeDnf(
        MakeBranch(MakeSpatialAtom(SpatialPredKind::BBOX_OVERLAPS, p1),
                   MakeSpatialAtom(SpatialPredKind::BBOX_OVERLAPS, p9)));
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        std::move(dnf_proj), /*index_path_exact_bbox_only=*/false,
        SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false, false,
        {0}, std::move(filt), txn.get(), &ctx, &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
    std::vector<int32_t> ids;
    for (const auto& r : res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 6, 7}));
  }

  // 2. Disjoint `ST_Intersects` AND `ST_Contains` in `PREDICATE_FILTER`.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    for (const auto& [kind, fn] :
         {std::pair{SpatialPredKind::INTERSECTS, "st_intersects"},
          std::pair{SpatialPredKind::CONTAINS, "st_contains"}}) {
      auto dnf = MakeDnf(
          MakeBranch(MakeSpatialAtom(kind, p1), MakeSpatialAtom(kind, p9)));
      auto filt = MakeAndExpr(MakeSpatialPredExpr(fn, 2u, p1),
                              MakeSpatialPredExpr(fn, 2u, p9));
      detail::PipelineTelemetryTable tel;
      auto node = MakeFilterPlanNode({}, nullptr);
      tel.Register(node.get());
      PhysicalSpatialIndexScan scan(
          table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER, std::move(dnf),
          false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
          false, {0}, std::move(filt), txn.get(), &ctx, &tel, node.get());
      auto res = DrainDirectScan(&scan);
      ASSERT_TRUE(res.ok()) << fn << ": " << res.status().message();
      EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
      std::vector<int32_t> ids;
      for (const auto& r : res.value()) {
        ids.push_back(r[0].GetInt4());
      }
      std::sort(ids.begin(), ids.end());
      EXPECT_EQ(ids, (std::vector<int32_t>{1, 6})) << fn;
    }
  }

  // 3. Disjoint `ST_Intersects` AND `&&` in `KNN_TOPK` (`knn_window_atoms`).
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    const Value knn_q = MakePointVal(20.0, 0.0);
    std::vector<SpatialPredicateAtom> win =
        MakeBranch(MakeSpatialAtom(SpatialPredKind::INTERSECTS, p1),
                   MakeSpatialAtom(SpatialPredKind::BBOX_OVERLAPS, p9));
    auto filt = MakeAndExpr(MakeSpatialPredExpr("st_intersects", 2u, p1),
                            MakeSpatialPredExpr("st_bbox_overlaps", 2u, p9));
    detail::PipelineTelemetryTable tel;
    auto node = MakeKnnPlanNode(SpatialKnnMetric::EUCLIDEAN, knn_q, 5, 0, true,
                                true, true, {}, nullptr);
    tel.Register(node.get());
    PhysicalSpatialIndexScan scan(table_, index_, 2u, SpatialScanMode::KNN_TOPK,
                                  {}, false, SpatialKnnMetric::EUCLIDEAN,
                                  std::make_unique<PhysicalConstantExpr>(knn_q),
                                  std::move(win), 5, 0, true, true, true, {0},
                                  std::move(filt), txn.get(), &ctx, &tel,
                                  node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
    // id=1 ([0..10, 0..10]) is distance 10.0 to (20,0); id=6 ([0.5..9.5,
    // 0.5..9.5]) nearest point is (9.5, 0.5), distance hypot(10.5, 0.5).
    ASSERT_EQ(res.value().size(), 2u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 1);
    EXPECT_NEAR(res.value()[0][1].GetFloat8(), 10.0, 1e-9);
    EXPECT_EQ(res.value()[1][0].GetInt4(), 6);
    EXPECT_NEAR(res.value()[1][1].GetFloat8(), std::hypot(10.5, 0.5), 1e-9);
  }

  // 4. Disjoint `ST_Within` + `ST_Within` is genuinely unsatisfiable -> 0 rows
  //    cleanly without fallback.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    const Value w1 = MakeGeomVal("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))");
    const Value w2 = MakeGeomVal("POLYGON((8 8, 10 8, 10 10, 8 10, 8 8))");
    auto dnf =
        MakeDnf(MakeBranch(MakeSpatialAtom(SpatialPredKind::WITHIN, w1),
                           MakeSpatialAtom(SpatialPredKind::WITHIN, w2)));
    auto filt = MakeAndExpr(MakeSpatialPredExpr("st_within", 2u, w1),
                            MakeSpatialPredExpr("st_within", 2u, w2));
    detail::PipelineTelemetryTable tel;
    auto node = MakeFilterPlanNode({}, nullptr);
    tel.Register(node.get());
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER, std::move(dnf),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0}, std::move(filt), txn.get(), &ctx, &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(res.value().empty());
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
  }
}

TEST_F(SpatialIndexScanTest, AntimeridianTwoBoxAndSecondOverlappingAtom) {
  // Cross-box linestring reaching from (10, 2.5) to (179.85, 0) (~15.5km from
  // (179.99, 0)), cross-antimeridian-arm linestring (-179.92 -0.5, 179.90 0.0)
  // (~10km from (179.99, 0)), plus points matching only one side.
  UpsertRow(1, Value::MakeInt4(1), MakeGeomVal("LINESTRING(10 2.5, 179.85 0)"));
  UpsertRow(2, Value::MakeInt4(1),
            MakeGeomVal("LINESTRING(-179.92 -0.5, 179.90 0.0)"));
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(10.0, 2.5));
  UpsertRow(4, Value::MakeInt4(1), MakePointVal(-179.90, 0.0));
  SyncIndex();
  ASSERT_TRUE(mgr_->CompactIndex(index_.index_id, 0, /*force=*/true).ok());

  ExecContext ctx = MakeExecCtx();
  ExecContext no_mgr_ctx = MakeExecCtx(/*with_mgr=*/false);
  const Value q_anti = MakePointVal(179.99, 0.0);
  auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);

  // Case A: Antimeridian 2-box `DWITHIN_SPHERE` AND `ST_Intersects(box)` where
  // `box` `[5..15, 2..3]` is disjoint from BOTH antimeridian arms, yet id=1
  // `LINESTRING(10 2.5, 179.85 0)` satisfies both (matching exact parity)!
  {
    const Value box2 = MakeGeomVal("POLYGON((5 2, 15 2, 15 3, 5 3, 5 2))");
    auto dnf =
        MakeDnf(MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN_SPHERE,
                                           q_anti, Value::MakeFloat8(25000.0)),
                           MakeSpatialAtom(SpatialPredKind::INTERSECTS, box2)));
    auto filt = MakeAndExpr(MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                                Value::MakeFloat8(25000.0)),
                            MakeSpatialPredExpr("st_intersects", 2u, box2));
    detail::PipelineTelemetryTable tel;
    auto node = MakeFilterPlanNode({}, nullptr);
    tel.Register(node.get());
    PhysicalSpatialIndexScan scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER, std::move(dnf),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0}, std::move(filt), txn.get(), &ctx, &tel, node.get());
    auto res = DrainDirectScan(&scan);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);
    ASSERT_EQ(res.value().size(), 1u);
    EXPECT_EQ(res.value()[0][0].GetInt4(), 1);

    PhysicalSpatialIndexScan exact_scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeDnf(MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN_SPHERE,
                                           q_anti, Value::MakeFloat8(25000.0)),
                           MakeSpatialAtom(SpatialPredKind::INTERSECTS, box2))),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0},
        MakeAndExpr(MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                        Value::MakeFloat8(25000.0)),
                    MakeSpatialPredExpr("st_intersects", 2u, box2)),
        txn.get(), &no_mgr_ctx);
    auto exact_res = DrainDirectScan(&exact_scan);
    ASSERT_TRUE(exact_res.ok());
    ASSERT_EQ(exact_res.value().size(), 1u);
    EXPECT_EQ(exact_res.value()[0][0].GetInt4(), 1);
  }

  // Case B: Antimeridian 2-box `DWITHIN_SPHERE` AND `ST_Intersects` at
  // `[-179.95, -0.6, -179.88, -0.4]` (disjoint in Y from both spherical boxes),
  // matching id=2 `LINESTRING(-179.92 -0.5, 179.90 0.0)` in both `PREDICATE`
  // and `KNN_TOPK`.
  {
    const Value west_y_box = MakeGeomVal(
        "POLYGON((-179.95 -0.6, -179.88 -0.6, -179.88 -0.4, -179.95 -0.4, "
        "-179.95 -0.6))");
    auto dnf = MakeDnf(
        MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN_SPHERE, q_anti,
                                   Value::MakeFloat8(25000.0)),
                   MakeSpatialAtom(SpatialPredKind::INTERSECTS, west_y_box)));
    auto filt =
        MakeAndExpr(MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                        Value::MakeFloat8(25000.0)),
                    MakeSpatialPredExpr("st_intersects", 2u, west_y_box));
    PhysicalSpatialIndexScan pred_scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER, std::move(dnf),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0}, std::move(filt), txn.get(), &ctx);
    auto pred_res = DrainDirectScan(&pred_scan);
    ASSERT_TRUE(pred_res.ok());
    ASSERT_EQ(pred_res.value().size(), 1u);
    EXPECT_EQ(pred_res.value()[0][0].GetInt4(), 2);

    std::vector<SpatialPredicateAtom> win =
        MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN_SPHERE, q_anti,
                                   Value::MakeFloat8(25000.0)),
                   MakeSpatialAtom(SpatialPredKind::INTERSECTS, west_y_box));
    auto knn_filt =
        MakeAndExpr(MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                        Value::MakeFloat8(25000.0)),
                    MakeSpatialPredExpr("st_intersects", 2u, west_y_box));
    PhysicalSpatialIndexScan knn_scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::SPHERICAL,
        std::make_unique<PhysicalConstantExpr>(q_anti), std::move(win), 5, 0,
        true, true, true, {0}, std::move(knn_filt), txn.get(), &ctx);
    auto knn_res = DrainDirectScan(&knn_scan);
    ASSERT_TRUE(knn_res.ok());
    ASSERT_EQ(knn_res.value().size(), 1u);
    EXPECT_EQ(knn_res.value()[0][0].GetInt4(), 2);
  }

  // Case C: Antimeridian 2-box `DWITHIN_SPHERE` AND `ST_Intersects(east_box)`
  // overlapping ONLY the +180° arm: matches cross-box linestrings id=1, id=2
  // (overlapping east_box & spherical window) while excluding id=4 on -180°
  // arm in both `PREDICATE_FILTER` and `KNN_TOPK`.
  {
    const Value east_box = MakeGeomVal(
        "POLYGON((179.80 -0.1, 179.95 -0.1, 179.95 0.1, 179.80 0.1, "
        "179.80 -0.1))");
    auto dnf = MakeDnf(
        MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN_SPHERE, q_anti,
                                   Value::MakeFloat8(25000.0)),
                   MakeSpatialAtom(SpatialPredKind::INTERSECTS, east_box)));
    auto filt = MakeAndExpr(MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                                Value::MakeFloat8(25000.0)),
                            MakeSpatialPredExpr("st_intersects", 2u, east_box));
    PhysicalSpatialIndexScan pred_scan(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER, std::move(dnf),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0}, std::move(filt), txn.get(), &ctx);
    auto pred_res = DrainDirectScan(&pred_scan);
    ASSERT_TRUE(pred_res.ok());
    std::vector<int32_t> ids;
    for (const auto& r : pred_res.value()) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<int32_t>{1, 2}));

    std::vector<SpatialPredicateAtom> win =
        MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN_SPHERE, q_anti,
                                   Value::MakeFloat8(25000.0)),
                   MakeSpatialAtom(SpatialPredKind::INTERSECTS, east_box));
    auto knn_filt =
        MakeAndExpr(MakeSpatialPredExpr("st_dwithinsphere", 2u, q_anti,
                                        Value::MakeFloat8(25000.0)),
                    MakeSpatialPredExpr("st_intersects", 2u, east_box));
    PhysicalSpatialIndexScan knn_scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::SPHERICAL,
        std::make_unique<PhysicalConstantExpr>(q_anti), std::move(win), 5, 0,
        true, true, true, {0}, std::move(knn_filt), txn.get(), &ctx);
    auto knn_res = DrainDirectScan(&knn_scan);
    ASSERT_TRUE(knn_res.ok());
    ASSERT_EQ(knn_res.value().size(), 2u);
    EXPECT_EQ(knn_res.value()[0][0].GetInt4(), 2);
    EXPECT_EQ(knn_res.value()[1][0].GetInt4(), 1);
  }
}

TEST_F(SpatialIndexScanTest, NearPolarSphericalDWithinAndKnnParity) {
  // Points near North (+89.5) and South (-89.5) poles across widely separated
  // longitudes, plus a lower-latitude same-longitude point at +88.0 that is
  // spherically farther (~166.8km) than (+180, +89.5) (~111.2km).
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(0.0, 88.0));
  UpsertRow(2, Value::MakeInt4(1), MakePointVal(180.0, 89.5));
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(-90.0, 89.5));
  UpsertRow(4, Value::MakeInt4(1), MakePointVal(180.0, -89.5));
  UpsertRow(5, Value::MakeInt4(1), MakePointVal(-90.0, -89.5));
  UpsertRow(6, Value::MakeInt4(1), MakePointVal(0.0, -88.0));
  SyncIndex();
  ASSERT_TRUE(mgr_->CompactIndex(index_.index_id, 0, /*force=*/true).ok());

  ExecContext ctx = MakeExecCtx();
  ExecContext no_mgr_ctx = MakeExecCtx(/*with_mgr=*/false);
  auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);

  for (const Value& pole_q :
       {MakePointVal(0.0, 89.5), MakePointVal(0.0, -89.5)}) {
    // 1. Spherical DWithin (120km) around ±89.5° matches opposite-longitude
    //    polar points despite 180° X separation and excludes ±88.0°.
    {
      detail::PipelineTelemetryTable tel;
      auto node = MakeFilterPlanNode({}, nullptr);
      tel.Register(node.get());
      PhysicalSpatialIndexScan idx_scan(
          table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
          MakeSingleAtomDnf(SpatialPredKind::DWITHIN_SPHERE, pole_q,
                            Value::MakeFloat8(120000.0)),
          false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
          false, {0},
          MakeSpatialPredExpr("st_dwithinsphere", 2u, pole_q,
                              Value::MakeFloat8(120000.0)),
          txn.get(), &ctx, &tel, node.get());
      auto idx_res = DrainDirectScan(&idx_scan);
      ASSERT_TRUE(idx_res.ok());
      EXPECT_FALSE(tel.records[0].spatial_fallback_exact);

      PhysicalSpatialIndexScan exact_scan(
          table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
          MakeSingleAtomDnf(SpatialPredKind::DWITHIN_SPHERE, pole_q,
                            Value::MakeFloat8(120000.0)),
          false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
          false, {0},
          MakeSpatialPredExpr("st_dwithinsphere", 2u, pole_q,
                              Value::MakeFloat8(120000.0)),
          txn.get(), &no_mgr_ctx);
      auto exact_res = DrainDirectScan(&exact_scan);
      ASSERT_TRUE(exact_res.ok());

      auto collect_ids = [](const auto& rows) {
        std::vector<int32_t> out;
        for (const auto& r : rows) {
          out.push_back(r[0].GetInt4());
        }
        std::sort(out.begin(), out.end());
        return out;
      };
      EXPECT_EQ(collect_ids(idx_res.value()), collect_ids(exact_res.value()));
      EXPECT_EQ(idx_res.value().size(), 2u);
    }

    // 2. SPHERICAL KNN around ±89.5° matches exact SeqScan+TopN order & dists.
    {
      detail::PipelineTelemetryTable tel;
      auto node = MakeKnnPlanNode(SpatialKnnMetric::SPHERICAL, pole_q, 3, 0,
                                  true, true, true);
      tel.Register(node.get());
      PhysicalSpatialIndexScan idx_scan(
          table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
          SpatialKnnMetric::SPHERICAL,
          std::make_unique<PhysicalConstantExpr>(pole_q), {}, 3, 0, true, true,
          true, {0}, nullptr, txn.get(), &ctx, &tel, node.get());
      auto idx_res = DrainDirectScan(&idx_scan);
      ASSERT_TRUE(idx_res.ok());
      EXPECT_FALSE(tel.records[0].spatial_fallback_exact);

      PhysicalSpatialIndexScan exact_scan(
          table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
          SpatialKnnMetric::SPHERICAL,
          std::make_unique<PhysicalConstantExpr>(pole_q), {}, 3, 0, true, true,
          true, {0}, nullptr, txn.get(), &no_mgr_ctx);
      auto exact_res = DrainDirectScan(&exact_scan);
      ASSERT_TRUE(exact_res.ok());

      ASSERT_EQ(idx_res.value().size(), 3u);
      ASSERT_EQ(exact_res.value().size(), 3u);
      for (size_t i = 0; i < 3u; ++i) {
        EXPECT_EQ(idx_res.value()[i][0].GetInt4(),
                  exact_res.value()[i][0].GetInt4());
        EXPECT_NEAR(idx_res.value()[i][1].GetFloat8(),
                    exact_res.value()[i][1].GetFloat8(), 1e-6);
      }
    }
  }
}

TEST_F(SpatialIndexScanTest, OutOfRangeTableRowRaises22023ViaCheckBFallback) {
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(0.0, 0.0));
  SyncIndex();

  ExecContext ctx = MakeExecCtx();
  const Value valid_q = MakePointVal(0.0, 0.0);

  // 1. Uncommitted RYOW out-of-range row triggers Check B -> 22023 fallback in
  //    both `DWITHIN_SPHERE` and `SPHERICAL` KNN.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ,
                               AccessMode::READ_WRITE);
    const Value pk2[1] = {Value::MakeInt4(2)};
    const std::string key2 =
        KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk2);
    const std::vector<Value> row2 = {Value::MakeInt4(2), Value::MakeInt4(1),
                                     MakePointVal(200.0, 0.0)};
    ASSERT_TRUE(
        txn->BufferPut(key2,
                       RowCodec::EncodeLiveRow(table_->schema_version, row2),
                       WriteIntent::INSERT)
            .ok());
    ASSERT_TRUE(txn->CommitStatement().ok());

    detail::PipelineTelemetryTable tel1;
    auto node1 = MakeFilterPlanNode({}, nullptr);
    tel1.Register(node1.get());
    PhysicalSpatialIndexScan pred_ryow(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::DWITHIN_SPHERE, valid_q,
                          Value::MakeFloat8(1000.0)),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0},
        MakeSpatialPredExpr("st_dwithinsphere", 2u, valid_q,
                            Value::MakeFloat8(1000.0)),
        txn.get(), &ctx, &tel1, node1.get());
    auto pred_res = DrainDirectScan(&pred_ryow);
    ASSERT_FALSE(pred_res.ok());
    EXPECT_EQ(pred_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_TRUE(tel1.records[0].spatial_fallback_exact);

    detail::PipelineTelemetryTable tel2;
    auto node2 = MakeKnnPlanNode(SpatialKnnMetric::SPHERICAL, valid_q, 1, 0,
                                 true, true, true);
    tel2.Register(node2.get());
    PhysicalSpatialIndexScan knn_ryow(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::SPHERICAL,
        std::make_unique<PhysicalConstantExpr>(valid_q), {}, 1, 0, true, true,
        true, {0}, nullptr, txn.get(), &ctx, &tel2, node2.get());
    auto knn_res = DrainDirectScan(&knn_ryow);
    ASSERT_FALSE(knn_res.ok());
    EXPECT_EQ(knn_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_TRUE(tel2.records[0].spatial_fallback_exact);
  }

  // 2. Committed out-of-range row triggers Check B -> 22023 fallback in both
  //    `DWITHIN_SPHERE` and `SPHERICAL` KNN.
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(200.0, 0.0));
  SyncIndex();
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);

    detail::PipelineTelemetryTable tel1;
    auto node1 = MakeFilterPlanNode({}, nullptr);
    tel1.Register(node1.get());
    PhysicalSpatialIndexScan pred_committed(
        table_, index_, 2u, SpatialScanMode::PREDICATE_FILTER,
        MakeSingleAtomDnf(SpatialPredKind::DWITHIN_SPHERE, valid_q,
                          Value::MakeFloat8(1000.0)),
        false, SpatialKnnMetric::EUCLIDEAN, nullptr, {}, 0, 0, false, false,
        false, {0},
        MakeSpatialPredExpr("st_dwithinsphere", 2u, valid_q,
                            Value::MakeFloat8(1000.0)),
        txn.get(), &ctx, &tel1, node1.get());
    auto pred_res = DrainDirectScan(&pred_committed);
    ASSERT_FALSE(pred_res.ok());
    EXPECT_EQ(pred_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_TRUE(tel1.records[0].spatial_fallback_exact);

    detail::PipelineTelemetryTable tel2;
    auto node2 = MakeKnnPlanNode(SpatialKnnMetric::SPHERICAL, valid_q, 1, 0,
                                 true, true, true);
    tel2.Register(node2.get());
    PhysicalSpatialIndexScan knn_committed(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::SPHERICAL,
        std::make_unique<PhysicalConstantExpr>(valid_q), {}, 1, 0, true, true,
        true, {0}, nullptr, txn.get(), &ctx, &tel2, node2.get());
    auto knn_res = DrainDirectScan(&knn_committed);
    ASSERT_FALSE(knn_res.ok());
    EXPECT_EQ(knn_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    EXPECT_TRUE(tel2.records[0].spatial_fallback_exact);
  }
}

TEST_F(SpatialIndexScanTest, KnnTopKLargePlanarCoordsAboveSquaredOverflow) {
  // Planar SRID=0 coordinates at ±1e155: `BBoxMinDistSq` overflows to `+Inf`
  // above ~1.34e154 while exact `EvalDistance` (`std::hypot`) remains finite.
  // Leaf 0 holds 4 farther points at distances 3.0e155..3.3e155 around `q`
  // (`node_capacity = 4`) so the cursor emits all 4 before expanding Leaf 1
  // containing `id=5` at `(1e155, 0)` (distance `2e155`).
  UpsertRow(1, Value::MakeInt4(1), MakePointVal(-4.2e155, 0.0, 0));
  UpsertRow(2, Value::MakeInt4(1), MakePointVal(-4.0e155, 0.0, 0));
  UpsertRow(3, Value::MakeInt4(1), MakePointVal(-1.0e155, -3.1e155, 0));
  UpsertRow(4, Value::MakeInt4(1), MakePointVal(-1.0e155, 3.3e155, 0));
  UpsertRow(5, Value::MakeInt4(1), MakePointVal(1.0e155, 0.0, 0));
  UpsertRow(6, Value::MakeInt4(1), MakePointVal(5.0e155, 0.0, 0));
  SyncIndex();
  ASSERT_TRUE(mgr_->CompactIndex(index_.index_id, 0, /*force=*/true).ok());

  ExecContext ctx = MakeExecCtx();
  ctx.config.spatial_knn_batch_size = 1;
  ExecContext no_mgr_ctx = MakeExecCtx(/*with_mgr=*/false);
  const Value q = MakePointVal(-1.0e155, 0.0, 0);

  auto verify_matches_exact = [&](uint64_t limit, bool with_dwithin,
                                  Transaction* txn,
                                  std::vector<std::vector<Value>>* out_rows) {
    out_rows->clear();
    std::vector<SpatialPredicateAtom> win;
    std::unique_ptr<PhysicalExpr> res_filt;
    std::unique_ptr<PhysicalExpr> exact_filt;
    if (with_dwithin) {
      const Value rad = Value::MakeFloat8(5.0e155);
      win = MakeBranch(MakeSpatialAtom(SpatialPredKind::DWITHIN, q, rad));
      res_filt = MakeSpatialPredExpr("st_dwithin", 2u, q, rad);
      exact_filt = MakeSpatialPredExpr("st_dwithin", 2u, q, rad);
    }

    detail::PipelineTelemetryTable tel;
    auto node = MakeKnnPlanNode(SpatialKnnMetric::EUCLIDEAN, q, limit,
                                /*offset=*/0, /*emit_distance_col=*/true,
                                /*col_is_not_null=*/true,
                                /*filter_excludes_empty=*/true);
    tel.Register(node.get());
    PhysicalSpatialIndexScan idx_scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::EUCLIDEAN, std::make_unique<PhysicalConstantExpr>(q),
        std::move(win), limit, 0, true, true, true, {0}, std::move(res_filt),
        txn, &ctx, &tel, node.get());
    auto idx_res = DrainDirectScan(&idx_scan);
    ASSERT_TRUE(idx_res.ok()) << idx_res.status().message();
    EXPECT_FALSE(tel.records[0].spatial_fallback_exact);

    PhysicalSpatialIndexScan exact_scan(
        table_, index_, 2u, SpatialScanMode::KNN_TOPK, {}, false,
        SpatialKnnMetric::EUCLIDEAN, std::make_unique<PhysicalConstantExpr>(q),
        {}, limit, 0, true, true, true, {0}, std::move(exact_filt), txn,
        &no_mgr_ctx);
    auto exact_res = DrainDirectScan(&exact_scan);
    ASSERT_TRUE(exact_res.ok()) << exact_res.status().message();

    ASSERT_EQ(idx_res.value().size(), exact_res.value().size());
    for (size_t i = 0; i < exact_res.value().size(); ++i) {
      EXPECT_EQ(idx_res.value()[i][0].GetInt4(),
                exact_res.value()[i][0].GetInt4());
      EXPECT_DOUBLE_EQ(idx_res.value()[i][1].GetFloat8(),
                       exact_res.value()[i][1].GetFloat8());
    }
    *out_rows = std::move(idx_res).value();
  };

  auto put_ryow = [&](Transaction* txn, int32_t id, Value geom) {
    const Value pk[1] = {Value::MakeInt4(id)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(table_->effective_storage_id(), pk);
    const std::vector<Value> row = {Value::MakeInt4(id), Value::MakeInt4(1),
                                    std::move(geom)};
    ASSERT_TRUE(
        txn->BufferPut(key,
                       RowCodec::EncodeLiveRow(table_->schema_version, row),
                       WriteIntent::INSERT)
            .ok());
  };

  // 1. Plain `ORDER BY geom <-> q LIMIT k` on compacted segment only.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    std::vector<std::vector<Value>> top1;
    verify_matches_exact(/*limit=*/1, /*with_dwithin=*/false, txn.get(), &top1);
    ASSERT_EQ(top1.size(), 1u);
    EXPECT_EQ(top1[0][0].GetInt4(), 5);
    EXPECT_DOUBLE_EQ(top1[0][1].GetFloat8(), 2.0e155);

    std::vector<std::vector<Value>> top2;
    verify_matches_exact(/*limit=*/2, /*with_dwithin=*/false, txn.get(), &top2);
    ASSERT_EQ(top2.size(), 2u);
    EXPECT_EQ(top2[0][0].GetInt4(), 5);
    EXPECT_EQ(top2[1][0].GetInt4(), 2);
    EXPECT_DOUBLE_EQ(top2[1][1].GetFloat8(), 3.0e155);
  }

  // 2. `WHERE ST_DWithin(geom, q, 5e155) ORDER BY geom <-> q LIMIT k`.
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ);
    std::vector<std::vector<Value>> top2_win;
    verify_matches_exact(/*limit=*/2, /*with_dwithin=*/true, txn.get(),
                         &top2_win);
    ASSERT_EQ(top2_win.size(), 2u);
    EXPECT_EQ(top2_win[0][0].GetInt4(), 5);
    EXPECT_EQ(top2_win[1][0].GetInt4(), 2);

    std::vector<std::vector<Value>> all_win;
    verify_matches_exact(/*limit=*/10, /*with_dwithin=*/true, txn.get(),
                         &all_win);
    ASSERT_EQ(all_win.size(), 5u);
    EXPECT_EQ(all_win[0][0].GetInt4(), 5);
    EXPECT_EQ(all_win[1][0].GetInt4(), 2);
    EXPECT_EQ(all_win[2][0].GetInt4(), 3);
    EXPECT_EQ(all_win[3][0].GetInt4(), 1);
    EXPECT_EQ(all_win[4][0].GetInt4(), 4);
  }

  // 3. Delta + RYOW overlay entries at `±1e155` exercising `compute_mbr_lb`'s
  //    `std::hypot` fallback and ensuring an out-of-radius overlay entry inside
  //    the expanded bbox (`(3.5e155, 3.5e155)`, dist ~5.70e155 > 5e155) does
  //    not halt before draining closer segment items (`id=5` at `2e155`).
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ,
                               AccessMode::READ_WRITE);
    put_ryow(txn.get(), 8, MakePointVal(3.5e155, 3.5e155, 0));
    ASSERT_TRUE(txn->CommitStatement().ok());

    std::vector<std::vector<Value>> top1_ryow_oob;
    verify_matches_exact(/*limit=*/1, /*with_dwithin=*/true, txn.get(),
                         &top1_ryow_oob);
    ASSERT_EQ(top1_ryow_oob.size(), 1u);
    EXPECT_EQ(top1_ryow_oob[0][0].GetInt4(), 5);
    EXPECT_DOUBLE_EQ(top1_ryow_oob[0][1].GetFloat8(), 2.0e155);
  }

  UpsertRow(7, Value::MakeInt4(1), MakePointVal(-1.0e155, 2.5e155, 0));
  SyncIndex();
  {
    auto txn = txn_mgr_->Begin(IsolationLevel::REPEATABLE_READ,
                               AccessMode::READ_WRITE);
    put_ryow(txn.get(), 8, MakePointVal(3.5e155, 3.5e155, 0));
    ASSERT_TRUE(txn->CommitStatement().ok());

    std::vector<std::vector<Value>> top2_overlay;
    verify_matches_exact(/*limit=*/2, /*with_dwithin=*/true, txn.get(),
                         &top2_overlay);
    ASSERT_EQ(top2_overlay.size(), 2u);
    EXPECT_EQ(top2_overlay[0][0].GetInt4(), 5);
    EXPECT_DOUBLE_EQ(top2_overlay[0][1].GetFloat8(), 2.0e155);
    EXPECT_EQ(top2_overlay[1][0].GetInt4(), 7);
    EXPECT_DOUBLE_EQ(top2_overlay[1][1].GetFloat8(), 2.5e155);

    put_ryow(txn.get(), 9, MakePointVal(-1.0e155, 1.5e155, 0));
    ASSERT_TRUE(txn->CommitStatement().ok());
    std::vector<std::vector<Value>> top3_ryow;
    verify_matches_exact(/*limit=*/3, /*with_dwithin=*/false, txn.get(),
                         &top3_ryow);
    ASSERT_EQ(top3_ryow.size(), 3u);
    EXPECT_EQ(top3_ryow[0][0].GetInt4(), 9);
    EXPECT_DOUBLE_EQ(top3_ryow[0][1].GetFloat8(), 1.5e155);
    EXPECT_EQ(top3_ryow[1][0].GetInt4(), 5);
    EXPECT_EQ(top3_ryow[2][0].GetInt4(), 7);
  }
}

}  // namespace
}  // namespace rocksql
