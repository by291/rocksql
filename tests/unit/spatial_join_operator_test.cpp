// =============================================================================
// tests/unit/spatial_join_operator_test.cpp — SpatialJoin Operator Unit Tests
// =============================================================================
//
// Directly verifies `SpatialJoinState`, `SpatialJoinBuildSink`,
// `SpatialJoinProbeOp`, and `PipelineBuilder` lowering for
// `PhysicalPlanKind::SPATIAL_JOIN`:
//   1. `AllTwelvePredicatesAndSixJoinTypesParity`: all 12 `SpatialPredKind`s
//      across `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`, both
//      `output_build_first` orientations, residual filtering, and empty/all-NULL
//      build short-circuits.
//   2. `ParallelProbeAndPreparedGeometryCacheHits`: `SupportsParallel()`,
//      `NeedsParallelDrain()`, multi-worker `CloneForWorker()` execution over
//      20-vertex polygons, and telemetry (`spatial_prepared_hits`,
//      `spatial_rtree_nodes_visited`, `spatial_bbox_candidates`, `workers_used`).
//   3. `OutOfCoreBlockSpillAllSixJoinTypesAndZeroLeak`: forced block-spill under
//      `work_mem = 64 KiB` across all 6 join types (including `SEMI` emit-once
//      and `ANTI` suppress across blocks), zero `RootMemoryPool` leak, and zero
//      surviving `.spill` files.
//   4. `FaultParitySridGeoEmptySpecialRadiiAndMultiTenantResidual`: mixed SRID
//      `22023`, SRID-0 compatibility, multi-tenant residual Branch B parity,
//      `DWITHIN_SPHERE` invalid coords/SRID `22023`, `NaN`/`<0`/`+Inf`/`NULL` and
//      `FLOAT8`/`INT4`/`INT8`/`NUMERIC` probe-column radii,
//      `ST_Equals(EMPTY, EMPTY)` (in-memory & spilled), antimeridian 2-box
//      dedup, and corrupt `RSG1` rejection.
// =============================================================================

#include "execution/operators/spatial_join.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/expr_enums.hpp"
#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/pipeline.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Geometry & Plan Construction Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] Value MakeGeomVal(std::string_view wkt, int32_t srid = 0) {
  auto rsg1 = geometry_codec::ParseText(wkt, srid);
  EXPECT_TRUE(rsg1.ok()) << wkt << ": " << rsg1.status().message();
  auto hdr = geometry_codec::ReadHeader(rsg1.value());
  EXPECT_TRUE(hdr.ok());
  return Value::MakeGeometry(std::move(rsg1).value(), hdr.value().subtype,
                             hdr.value().srid);
}

[[nodiscard]] Value MakePointVal(double x, double y, int32_t srid = 0) {
  auto rsg1 = geometry_codec::EncodePoint(x, y, srid);
  EXPECT_TRUE(rsg1.ok());
  return Value::MakeGeometry(std::move(rsg1).value(), GeometrySubtype::POINT,
                             srid);
}

// Builds a closed regular `vertex_count`-gon WKT centered at `(cx, cy)`.
// For `vertex_count >= 16`, canonical 2D LE WKB exceeds 280 bytes (> 128B).
[[nodiscard]] Value MakeRegularPolygonVal(double cx, double cy, double radius,
                                          size_t vertex_count,
                                          int32_t srid = 0) {
  std::ostringstream oss;
  oss.precision(12);
  oss << "POLYGON((";
  for (size_t i = 0; i <= vertex_count; ++i) {
    if (i > 0) {
      oss << ", ";
    }
    const double angle =
        (2.0 * std::numbers::pi * static_cast<double>(i % vertex_count)) /
        static_cast<double>(vertex_count);
    oss << (cx + radius * std::cos(angle)) << " "
        << (cy + radius * std::sin(angle));
  }
  oss << "))";
  return MakeGeomVal(oss.str(), srid);
}

[[nodiscard]] std::unique_ptr<PhysicalExpr> MakeColRef(uint32_t col_idx,
                                                       LogicalType type,
                                                       std::string name) {
  return std::make_unique<PhysicalColumnRefExpr>(col_idx, std::move(type),
                                                 std::move(name));
}

[[nodiscard]] std::vector<ColumnSchema> MakeSchema(
    std::initializer_list<std::pair<std::string, LogicalType>> cols) {
  std::vector<ColumnSchema> schema;
  schema.reserve(cols.size());
  for (const auto& [name, type] : cols) {
    schema.push_back(ColumnSchema{name, type});
  }
  return schema;
}

[[nodiscard]] std::unique_ptr<PhysicalValuesNode> MakeValuesNode(
    std::vector<ColumnSchema> schema,
    const std::vector<std::vector<Value>>& rows) {
  std::vector<std::vector<std::unique_ptr<PhysicalExpr>>> expr_rows;
  expr_rows.reserve(rows.size());
  for (const auto& row : rows) {
    std::vector<std::unique_ptr<PhysicalExpr>> erow;
    erow.reserve(row.size());
    for (const Value& v : row) {
      erow.push_back(std::make_unique<PhysicalConstantExpr>(v));
    }
    expr_rows.push_back(std::move(erow));
  }
  return std::make_unique<PhysicalValuesNode>(std::move(schema),
                                              std::move(expr_rows));
}

[[nodiscard]] std::vector<ColumnSchema> MakeJoinOutputSchema(
    JoinType jt, bool output_build_first,
    const std::vector<ColumnSchema>& build_schema,
    const std::vector<ColumnSchema>& probe_schema) {
  if (jt == JoinType::SEMI || jt == JoinType::ANTI) {
    return probe_schema;
  }
  std::vector<ColumnSchema> out;
  if (output_build_first) {
    out.insert(out.end(), build_schema.begin(), build_schema.end());
    out.insert(out.end(), probe_schema.begin(), probe_schema.end());
  } else {
    out.insert(out.end(), probe_schema.begin(), probe_schema.end());
    out.insert(out.end(), build_schema.begin(), build_schema.end());
  }
  return out;
}

// Unique temporary directory RAII helper for spill tests.
class TempSpillDir {
 public:
  explicit TempSpillDir(std::string_view prefix) {
    const auto now =
        std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + std::to_string(now));
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }

  ~TempSpillDir() noexcept {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

  [[nodiscard]] size_t CountSpillFiles() const {
    size_t count = 0;
    std::error_code ec;
    if (!std::filesystem::exists(path_, ec)) {
      return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(path_, ec)) {
      if (entry.path().extension() == ".spill") {
        ++count;
      }
    }
    return count;
  }

 private:
  std::filesystem::path path_;
};

// Direct reference spatial predicate evaluator (zero STR-Tree) for parity
// oracle checks in unit tests.
[[nodiscard]] Result<bool> EvalOracleSpatialPred(SpatialPredKind pred,
                                                 const Value& build_g,
                                                 const Value& probe_g,
                                                 const Value& radius_val) {
  const bool needs_radius = (pred == SpatialPredKind::DWITHIN ||
                             pred == SpatialPredKind::DWITHIN_SPHERE);
  if (build_g.IsNull() || probe_g.IsNull() ||
      (needs_radius && radius_val.IsNull())) {
    return false;
  }
  const std::string_view a = build_g.GetGeometryBytes();
  const std::string_view b = probe_g.GetGeometryBytes();

  double r = 0.0;
  if (needs_radius) {
    switch (radius_val.Type().id) {
      case TypeId::FLOAT8:
        r = radius_val.GetFloat8();
        break;
      case TypeId::INT4:
        r = static_cast<double>(radius_val.GetInt4());
        break;
      case TypeId::INT8:
        r = static_cast<double>(radius_val.GetInt8());
        break;
      case TypeId::NUMERIC:
        r = static_cast<double>(radius_val.GetNumeric()) /
            std::pow(10.0, static_cast<int>(radius_val.Type().scale));
        break;
      default:
        return Status::Error(SqlState::DATATYPE_MISMATCH, "bad radius type");
    }
  }

  switch (pred) {
    case SpatialPredKind::BBOX_OVERLAPS:
      return geometry_ops::EvalBBoxOverlaps(a, b);
    case SpatialPredKind::INTERSECTS:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::INTERSECTS, a, b);
    case SpatialPredKind::CONTAINS:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::CONTAINS, a, b);
    case SpatialPredKind::WITHIN:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::WITHIN, a, b);
    case SpatialPredKind::COVERS:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::COVERS, a, b);
    case SpatialPredKind::COVERED_BY:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::COVERED_BY, a, b);
    case SpatialPredKind::TOUCHES:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::TOUCHES, a, b);
    case SpatialPredKind::CROSSES:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::CROSSES, a, b);
    case SpatialPredKind::OVERLAPS:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::OVERLAPS, a, b);
    case SpatialPredKind::EQUALS:
      return geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::EQUALS, a, b);
    case SpatialPredKind::DWITHIN:
      return geometry_ops::EvalDWithin(a, b, r);
    case SpatialPredKind::DWITHIN_SPHERE:
      return geometry_ops::EvalDWithinSphere(a, b, r);
  }
  return false;
}

using PairMultiset = std::vector<std::pair<int32_t, int32_t>>;

[[nodiscard]] Result<PairMultiset> RunSpatialJoinPlan(
    const PhysicalSpatialJoinNode& plan, const ExecContext* ctx) {
  auto exec_res =
      PipelineBuilder::BuildExecutor(plan, /*txn=*/nullptr, /*catalog=*/nullptr,
                                     /*collect_telemetry=*/true, ctx);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();
  if (Status st = exec->Execute(); !st.ok()) {
    return st;
  }

  const auto rows = exec->TakeResultRows();
  PairMultiset out;
  out.reserve(rows.size());
  const bool is_semi_or_anti =
      (plan.join_type == JoinType::SEMI || plan.join_type == JoinType::ANTI);
  for (const auto& row : rows) {
    if (is_semi_or_anti) {
      out.emplace_back(-1, row[0].IsNull() ? -1 : row[0].GetInt4());
    } else if (plan.output_build_first) {
      const int32_t bid = row[0].IsNull() ? -1 : row[0].GetInt4();
      const int32_t pid = row[3].IsNull() ? -1 : row[3].GetInt4();
      out.emplace_back(bid, pid);
    } else {
      const int32_t pid = row[0].IsNull() ? -1 : row[0].GetInt4();
      const int32_t bid = row[3].IsNull() ? -1 : row[3].GetInt4();
      out.emplace_back(bid, pid);
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

// Computes expected sorted `(build_id, probe_id)` pairs (with `-1` for NULL
// outer padding, and `(-1, probe_id)` for `SEMI`/`ANTI`) for rows laid out as
// `[id:INT4, tag:INT4, geom:GEOMETRY]` on both sides.
[[nodiscard]] PairMultiset ComputeOraclePairs(
    JoinType jt, SpatialPredKind pred,
    const std::vector<std::vector<Value>>& build_rows,
    const std::vector<std::vector<Value>>& probe_rows, double const_radius,
    bool use_residual_tag_eq) {
  const bool build_outer = (jt == JoinType::LEFT || jt == JoinType::FULL);
  const bool probe_outer = (jt == JoinType::RIGHT || jt == JoinType::FULL);
  std::vector<bool> b_matched(build_rows.size(), false);
  PairMultiset out;
  const Value rad_val = Value::MakeFloat8(const_radius);

  for (size_t p = 0; p < probe_rows.size(); ++p) {
    bool p_matched = false;
    const int32_t pid = probe_rows[p][0].GetInt4();
    for (size_t b = 0; b < build_rows.size(); ++b) {
      const int32_t bid = build_rows[b][0].GetInt4();
      if (use_residual_tag_eq &&
          (build_rows[b][1].IsNull() || probe_rows[p][1].IsNull() ||
           build_rows[b][1].GetInt4() != probe_rows[p][1].GetInt4())) {
        continue;
      }
      auto m = EvalOracleSpatialPred(pred, build_rows[b][2], probe_rows[p][2],
                                     rad_val);
      EXPECT_TRUE(m.ok()) << m.status().message();
      if (m.ok() && m.value()) {
        p_matched = true;
        b_matched[b] = true;
        if (jt == JoinType::SEMI) {
          out.emplace_back(-1, pid);
          break;
        }
        if (jt == JoinType::ANTI) {
          break;
        }
        out.emplace_back(bid, pid);
      }
    }
    if (!p_matched && (probe_outer || jt == JoinType::ANTI)) {
      out.emplace_back(-1, pid);
    }
  }
  if (build_outer) {
    for (size_t b = 0; b < build_rows.size(); ++b) {
      if (!b_matched[b]) {
        out.emplace_back(build_rows[b][0].GetInt4(), -1);
      }
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

// -----------------------------------------------------------------------------
// Parallel Morsel Source & Collecting Sink for Parallel Probe Testing
// -----------------------------------------------------------------------------

struct PointBatchGlobalState final : GlobalSourceState {
  std::vector<Value> points;
  std::vector<int32_t> ids;
  std::atomic<size_t> cursor{0};
  uint32_t eff_workers = 4;

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    return std::min(requested, eff_workers);
  }
};

class ParallelPointSource final : public PhysicalSource {
 public:
  ParallelPointSource(std::shared_ptr<PointBatchGlobalState> global,
                      std::vector<LogicalType> types)
      : global_(std::move(global)), types_(std::move(types)) {}

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return types_;
  }

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] std::optional<uint64_t> ActualMaterializedRows()
      const noexcept override {
    return static_cast<uint64_t>(global_->points.size());
  }

  [[nodiscard]] Result<std::shared_ptr<GlobalSourceState>>
  CreateGlobalSourceState(const ParallelSourceRequest& /*req*/) override {
    return std::static_pointer_cast<GlobalSourceState>(global_);
  }

  [[nodiscard]] std::unique_ptr<PhysicalSource> CreateWorkerSource(
      std::shared_ptr<GlobalSourceState> gstate,
      uint32_t /*worker_id*/) const override {
    return std::make_unique<ParallelPointSource>(
        std::static_pointer_cast<PointBatchGlobalState>(std::move(gstate)),
        types_);
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    chunk->Reset();
    const size_t start =
        global_->cursor.fetch_add(128, std::memory_order_acq_rel);
    if (start >= global_->points.size()) {
      chunk->SetCardinality(0);
      return SourceResult::FINISHED;
    }
    const size_t take = std::min<size_t>(128, global_->points.size() - start);
    for (size_t i = 0; i < take; ++i) {
      chunk->data(0).SetInt4(i, global_->ids[start + i]);
      chunk->data(1).SetValue(i, global_->points[start + i]);
    }
    chunk->SetCardinality(take);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<PointBatchGlobalState> global_;
  std::vector<LogicalType> types_;
};

class CollectingParallelSink final : public PhysicalSink {
 public:
  explicit CollectingParallelSink(
      std::shared_ptr<std::mutex> mu = std::make_shared<std::mutex>(),
      std::shared_ptr<PairMultiset> out = std::make_shared<PairMultiset>())
      : mu_(std::move(mu)), out_(std::move(out)) {}

  [[nodiscard]] bool SupportsParallel() const noexcept override { return true; }

  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink()
      const override {
    return std::make_unique<CollectingParallelSink>(mu_, out_);
  }

  [[nodiscard]] Status CombineWorkerSinks(
      std::vector<std::unique_ptr<PhysicalSink>>* /*worker_sinks*/) override {
    return Status::Ok();
  }

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override {
    std::lock_guard<std::mutex> lk(*mu_);
    for (size_t r = 0; r < chunk.size(); ++r) {
      const int32_t bid =
          chunk.data(0).IsNull(r) ? -1 : chunk.data(0).GetInt4(r);
      const int32_t pid =
          chunk.data(2).IsNull(r) ? -1 : chunk.data(2).GetInt4(r);
      out_->emplace_back(bid, pid);
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  [[nodiscard]] Status Finalize() override { return Status::Ok(); }

  [[nodiscard]] PairMultiset SortedPairs() const {
    std::lock_guard<std::mutex> lk(*mu_);
    PairMultiset copy = *out_;
    std::sort(copy.begin(), copy.end());
    return copy;
  }

 private:
  std::shared_ptr<std::mutex> mu_;
  std::shared_ptr<PairMultiset> out_;
};

// =============================================================================
// Test 1: All 12 Predicates x All 6 Join Types x Both Orientations + Residual
// =============================================================================

TEST(SpatialJoinOperatorTest, AllTwelvePredicatesAndSixJoinTypesParity) {
  const LogicalType geom_t = LogicalType::Geometry(GeometrySubtype::ANY, 0);
  const auto build_schema = MakeSchema({{"bid", LogicalType{TypeId::INT4}},
                                        {"btag", LogicalType{TypeId::INT4}},
                                        {"bgeom", geom_t}});
  const auto probe_schema = MakeSchema({{"pid", LogicalType{TypeId::INT4}},
                                        {"ptag", LogicalType{TypeId::INT4}},
                                        {"pgeom", geom_t}});

  const std::vector<std::vector<Value>> build_rows = {
      {Value::MakeInt4(1), Value::MakeInt4(10),
       MakeGeomVal("POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))", 4326)},
      {Value::MakeInt4(2), Value::MakeInt4(20),
       MakeGeomVal("POLYGON((10 0, 20 0, 20 10, 10 10, 10 0))", 4326)},
      {Value::MakeInt4(3), Value::MakeInt4(10),
       MakeGeomVal("POLYGON((5 5, 15 5, 15 15, 5 15, 5 5))", 4326)},
      {Value::MakeInt4(4), Value::MakeInt4(20),
       MakeGeomVal("LINESTRING(0 5, 20 5)", 4326)},
      {Value::MakeInt4(5), Value::MakeInt4(10), MakePointVal(5.0, 5.0, 4326)},
      {Value::MakeInt4(6), Value::MakeInt4(30),
       MakeGeomVal("POINT EMPTY", 4326)},
      {Value::MakeInt4(7), Value::MakeInt4(10), Value::Null(geom_t)},
  };

  const std::vector<std::vector<Value>> probe_rows = {
      {Value::MakeInt4(101), Value::MakeInt4(10), MakePointVal(5.0, 5.0, 4326)},
      {Value::MakeInt4(102), Value::MakeInt4(20),
       MakePointVal(10.0, 5.0, 4326)},
      {Value::MakeInt4(103), Value::MakeInt4(10),
       MakeGeomVal("POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))", 4326)},
      {Value::MakeInt4(104), Value::MakeInt4(20),
       MakeGeomVal("LINESTRING(10 0, 10 12)", 4326)},
      {Value::MakeInt4(105), Value::MakeInt4(10),
       MakeGeomVal("POLYGON((2 2, 12 2, 12 8, 2 8, 2 2))", 4326)},
      {Value::MakeInt4(106), Value::MakeInt4(30),
       MakeGeomVal("POINT EMPTY", 4326)},
      {Value::MakeInt4(107), Value::MakeInt4(10), Value::Null(geom_t)},
      {Value::MakeInt4(108), Value::MakeInt4(99),
       MakePointVal(50.0, 50.0, 4326)},
  };

  const std::array<SpatialPredKind, 12> all_preds = {
      SpatialPredKind::BBOX_OVERLAPS, SpatialPredKind::INTERSECTS,
      SpatialPredKind::CONTAINS,      SpatialPredKind::WITHIN,
      SpatialPredKind::COVERS,        SpatialPredKind::COVERED_BY,
      SpatialPredKind::TOUCHES,       SpatialPredKind::CROSSES,
      SpatialPredKind::OVERLAPS,      SpatialPredKind::EQUALS,
      SpatialPredKind::DWITHIN,       SpatialPredKind::DWITHIN_SPHERE,
  };
  const std::array<JoinType, 6> all_joins = {
      JoinType::INNER, JoinType::LEFT, JoinType::RIGHT,
      JoinType::FULL,  JoinType::SEMI, JoinType::ANTI,
  };

  ExecContext ctx;
  for (SpatialPredKind pred : all_preds) {
    const double rad =
        (pred == SpatialPredKind::DWITHIN_SPHERE) ? 150000.0 : 1.0;
    const bool needs_radius = (pred == SpatialPredKind::DWITHIN ||
                               pred == SpatialPredKind::DWITHIN_SPHERE);

    for (JoinType jt : all_joins) {
      const bool is_semi_anti = (jt == JoinType::SEMI || jt == JoinType::ANTI);
      const std::vector<bool> orientations =
          is_semi_anti ? std::vector<bool>{false}
                       : std::vector<bool>{true, false};
      for (bool build_first : orientations) {
        for (bool with_residual : {false, true}) {
          std::unique_ptr<PhysicalExpr> rad_expr =
              needs_radius ? std::make_unique<PhysicalConstantExpr>(
                                 Value::MakeFloat8(rad))
                           : nullptr;
          // Residual evaluates in logical `left || right` order:
          // `build || probe` if `build_first`, else `probe || build`.
          // Both layouts put tag at slot 1 and slot 4.
          std::unique_ptr<PhysicalExpr> res_expr = nullptr;
          if (with_residual) {
            res_expr = std::make_unique<PhysicalBinaryExpr>(
                BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
                MakeColRef(1, LogicalType{TypeId::INT4}, "t1"),
                MakeColRef(4, LogicalType{TypeId::INT4}, "t2"));
          }

          PhysicalSpatialJoinNode node(
              jt, pred, MakeColRef(2, geom_t, "bgeom"),
              MakeColRef(2, geom_t, "pgeom"), std::move(rad_expr),
              std::move(res_expr), build_first,
              MakeJoinOutputSchema(jt, build_first, build_schema, probe_schema),
              MakeValuesNode(build_schema, build_rows),
              MakeValuesNode(probe_schema, probe_rows));

          auto actual = RunSpatialJoinPlan(node, &ctx);
          ASSERT_TRUE(actual.ok())
              << "pred=" << SpatialPredSqlName(pred)
              << " jt=" << static_cast<int>(jt) << " bf=" << build_first
              << " res=" << with_residual
              << " err=" << actual.status().message();

          const PairMultiset expected = ComputeOraclePairs(
              jt, pred, build_rows, probe_rows, rad, with_residual);
          EXPECT_EQ(actual.value(), expected)
              << "pred=" << SpatialPredSqlName(pred)
              << " jt=" << static_cast<int>(jt) << " bf=" << build_first
              << " res=" << with_residual;
        }
      }
    }
  }

  // Empty and all-NULL build short-circuits across all 6 join types.
  const std::vector<std::vector<Value>> empty_build;
  const std::vector<std::vector<Value>> null_build = {
      {Value::MakeInt4(9), Value::MakeInt4(10), Value::Null(geom_t)},
  };
  for (const auto& b_rows : {empty_build, null_build}) {
    for (JoinType jt : all_joins) {
      const bool build_first = (jt != JoinType::SEMI && jt != JoinType::ANTI);
      PhysicalSpatialJoinNode node(
          jt, SpatialPredKind::INTERSECTS, MakeColRef(2, geom_t, "bgeom"),
          MakeColRef(2, geom_t, "pgeom"), /*probe_radius=*/nullptr,
          /*residual=*/nullptr, build_first,
          MakeJoinOutputSchema(jt, build_first, build_schema, probe_schema),
          MakeValuesNode(build_schema, b_rows),
          MakeValuesNode(probe_schema, probe_rows));
      auto actual = RunSpatialJoinPlan(node, &ctx);
      ASSERT_TRUE(actual.ok()) << actual.status().message();
      EXPECT_EQ(actual.value(),
                ComputeOraclePairs(jt, SpatialPredKind::INTERSECTS, b_rows,
                                   probe_rows, 0.0, false));
    }
  }
}

// =============================================================================
// Test 2: Parallel Probe & PreparedGeometry LRU Cache Hits
// =============================================================================

TEST(SpatialJoinOperatorTest, ParallelProbeAndPreparedGeometryCacheHits) {
  RootMemoryPool root_pool(/*max_query_memory_bytes=*/64ULL << 20);
  CooperativeScheduler scheduler(CooperativeSchedulerConfig{
      .compute_cores = 4, .olap_max_cores = 4, .lazy_start = false});

  ExecContext ctx;
  ctx.services.memory_pool = &root_pool;
  ctx.services.scheduler = &scheduler;
  ctx.config.max_parallel_workers = 4;
  ctx.config.min_parallel_rows = 128.0;

  const LogicalType geom_t = LogicalType::Geometry(GeometrySubtype::ANY, 0);
  const std::vector<LogicalType> build_types{LogicalType{TypeId::INT4}, geom_t};
  const std::vector<LogicalType> probe_types{LogicalType{TypeId::INT4}, geom_t};
  const std::vector<LogicalType> out_types{LogicalType{TypeId::INT4}, geom_t,
                                           LogicalType{TypeId::INT4}, geom_t};

  // 16 regular 20-vertex polygons (each canonical WKB > 340 bytes > 128B).
  DataChunk build_chunk;
  build_chunk.Initialize(build_types, 16);
  std::vector<Value> build_polys;
  build_polys.reserve(16);
  for (int32_t i = 0; i < 16; ++i) {
    const double cx = static_cast<double>(i % 4) * 10.0;
    const double cy = static_cast<double>(i / 4) * 10.0;
    Value poly = MakeRegularPolygonVal(cx, cy, 4.0, /*vertex_count=*/20, 4326);
    build_polys.push_back(poly);
    build_chunk.data(0).SetInt4(static_cast<size_t>(i), i);
    build_chunk.data(1).SetValue(static_cast<size_t>(i), poly);
  }
  build_chunk.SetCardinality(16);

  // 2,048 probe points spread across the 4x4 polygon grid.
  auto global_points = std::make_shared<PointBatchGlobalState>();
  global_points->eff_workers = 4;
  global_points->ids.reserve(2048);
  global_points->points.reserve(2048);
  for (int32_t i = 0; i < 2048; ++i) {
    const double x = static_cast<double>(i % 64) * 0.6;
    const double y = static_cast<double>(i / 64) * 1.2;
    global_points->ids.push_back(i);
    global_points->points.push_back(MakePointVal(x, y, 4326));
  }

  // Reference exact result computed directly via `geometry_ops`.
  PairMultiset expected_inner;
  std::vector<bool> b_hit(16, false);
  for (size_t p = 0; p < global_points->points.size(); ++p) {
    for (size_t b = 0; b < build_polys.size(); ++b) {
      auto m = geometry_ops::EvalSpatialPredicate(
          geometry_geos::SpatialRelOp::CONTAINS,
          build_polys[b].GetGeometryBytes(),
          global_points->points[p].GetGeometryBytes());
      ASSERT_TRUE(m.ok());
      if (m.value()) {
        expected_inner.emplace_back(static_cast<int32_t>(b),
                                    global_points->ids[p]);
        b_hit[b] = true;
      }
    }
  }
  PairMultiset expected_left = expected_inner;
  for (size_t b = 0; b < 16; ++b) {
    if (!b_hit[b]) {
      expected_left.emplace_back(static_cast<int32_t>(b), -1);
    }
  }
  std::sort(expected_inner.begin(), expected_inner.end());
  std::sort(expected_left.begin(), expected_left.end());

  for (JoinType jt : {JoinType::INNER, JoinType::LEFT}) {
    detail::PipelineTelemetryTable telemetry;
    PhysicalValuesNode dummy_node(
        MakeSchema({{"id", LogicalType{TypeId::INT4}}}), {});
    {
      auto state =
          std::make_shared<SpatialJoinState>(&ctx, &telemetry, &dummy_node);
      state->join_type = jt;
      state->pred_kind = SpatialPredKind::CONTAINS;
      state->build_outer = (jt == JoinType::LEFT);
      state->probe_outer = false;
      state->output_build_first = true;
      state->build_types = build_types;
      state->probe_types = probe_types;
      state->output_types = out_types;

      SpatialJoinBuildSink sink(state, MakeColRef(1, geom_t, "bgeom"), &ctx);
      ASSERT_TRUE(sink.Consume(build_chunk).ok());
      ASSERT_TRUE(sink.Finalize().ok());
      ASSERT_FALSE(state->spilled);

      auto probe_op = std::make_unique<SpatialJoinProbeOp>(
          state, MakeColRef(1, geom_t, "pgeom"), /*probe_radius_expr=*/nullptr,
          /*residual_condition=*/nullptr, &ctx);
      EXPECT_TRUE(probe_op->SupportsParallel());
      EXPECT_EQ(probe_op->NeedsParallelDrain(), jt == JoinType::LEFT);

      global_points->cursor.store(0, std::memory_order_relaxed);
      auto src =
          std::make_unique<ParallelPointSource>(global_points, probe_types);
      auto sink_out = std::make_unique<CollectingParallelSink>();
      CollectingParallelSink* sink_raw = sink_out.get();

      std::vector<std::unique_ptr<PhysicalOperator>> ops;
      ops.push_back(std::move(probe_op));
      std::vector<const PhysicalPlanNode*> op_nodes{&dummy_node};

      Pipeline pipe(std::move(src), std::move(ops), std::move(sink_out),
                    &dummy_node, std::move(op_nodes), &dummy_node, &telemetry,
                    &ctx);
      ASSERT_TRUE(pipe.Execute().ok());

      const PairMultiset actual = sink_raw->SortedPairs();
      EXPECT_EQ(actual, jt == JoinType::INNER ? expected_inner : expected_left);
    }

    std::lock_guard<std::mutex> lk(telemetry.mu);
    ASSERT_FALSE(telemetry.records.empty());
    EXPECT_GT(telemetry.records[0].spatial_rtree_nodes_visited, 0u);
    EXPECT_GT(telemetry.records[0].spatial_bbox_candidates, 0u);
    EXPECT_GT(telemetry.records[0].spatial_prepared_hits, 0u);
    EXPECT_GE(telemetry.records[0].workers_used, 2u);
  }

  EXPECT_EQ(root_pool.TotalTrackedBytes(), 0u);
}

// =============================================================================
// Test 3: Out-of-Core Block Spill (All 6 Join Types, Zero Leak, Clean Unlink)
// =============================================================================

TEST(SpatialJoinOperatorTest, OutOfCoreBlockSpillAllSixJoinTypesAndZeroLeak) {
  TempSpillDir spill_dir("rocksql_ut_spatial_join_spill");
  RootMemoryPool root_pool(/*max_query_memory_bytes=*/64ULL << 20);
  SpillEngine spill_engine(spill_dir.path().string());

  const LogicalType geom_t = LogicalType::Geometry(GeometrySubtype::ANY, 0);
  const std::vector<LogicalType> build_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::TEXT}, geom_t};
  const std::vector<LogicalType> probe_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::TEXT}, geom_t};

  // 240 wide 20-vertex polygon rows (~600B each -> ~144 KiB total >> 16 KiB
  // block budget under `work_mem = 64 KiB`, producing multiple build blocks).
  const std::string pad(200, 'P');
  std::vector<std::vector<Value>> build_rows;
  build_rows.reserve(240);
  for (int32_t i = 0; i < 240; ++i) {
    const double cx = static_cast<double>(i % 20) * 5.0;
    const double cy = static_cast<double>(i / 20) * 5.0;
    Value g = (i == 238)   ? MakeGeomVal("POINT EMPTY", 4326)
              : (i == 239) ? Value::Null(geom_t)
                           : MakeRegularPolygonVal(cx, cy, 3.0, 20, 4326);
    build_rows.push_back({Value::MakeInt4(i), Value::MakeText(pad), g});
  }

  // Probe points hitting 0, 1, or multiple build polygons across blocks.
  std::vector<std::vector<Value>> probe_rows;
  probe_rows.reserve(120);
  for (int32_t i = 0; i < 116; ++i) {
    const double x = static_cast<double>(i % 15) * 6.0;
    const double y = static_cast<double>(i / 15) * 7.0;
    probe_rows.push_back({Value::MakeInt4(1000 + i), Value::MakeText("q"),
                          MakePointVal(x, y, 4326)});
  }
  // Unmatched far-away point, EMPTY point, and NULL point.
  probe_rows.push_back({Value::MakeInt4(2001), Value::MakeText("q"),
                        MakePointVal(500.0, 500.0, 4326)});
  probe_rows.push_back({Value::MakeInt4(2002), Value::MakeText("q"),
                        MakeGeomVal("POINT EMPTY", 4326)});
  probe_rows.push_back(
      {Value::MakeInt4(2003), Value::MakeText("q"), Value::Null(geom_t)});
  // Point guaranteed to overlap multiple polygons across distinct blocks.
  probe_rows.push_back({Value::MakeInt4(2004), Value::MakeText("q"),
                        MakePointVal(10.0, 10.0, 4326)});

  DataChunk build_chunk;
  build_chunk.Initialize(build_types, build_rows.size());
  for (size_t r = 0; r < build_rows.size(); ++r) {
    for (size_t c = 0; c < build_types.size(); ++c) {
      build_chunk.data(c).SetValue(r, build_rows[r][c]);
    }
  }
  build_chunk.SetCardinality(build_rows.size());

  DataChunk probe_chunk;
  probe_chunk.Initialize(probe_types, probe_rows.size());
  for (size_t r = 0; r < probe_rows.size(); ++r) {
    for (size_t c = 0; c < probe_types.size(); ++c) {
      probe_chunk.data(c).SetValue(r, probe_rows[r][c]);
    }
  }
  probe_chunk.SetCardinality(probe_rows.size());

  const std::array<JoinType, 6> all_joins = {
      JoinType::INNER, JoinType::LEFT, JoinType::RIGHT,
      JoinType::FULL,  JoinType::SEMI, JoinType::ANTI,
  };

  for (JoinType jt : all_joins) {
    ExecContext ctx;
    ctx.services.memory_pool = &root_pool;
    ctx.services.spill_engine = &spill_engine;
    ctx.config.spill_dir = spill_dir.path().string();
    ctx.config.work_mem_bytes = kMinWorkMemBytes;  // 64 KiB -> 16 KiB blocks

    const bool is_semi_anti = (jt == JoinType::SEMI || jt == JoinType::ANTI);
    const bool build_first = !is_semi_anti;
    const std::vector<LogicalType> out_types =
        is_semi_anti
            ? probe_types
            : std::vector<LogicalType>{
                  LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}, geom_t,
                  LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}, geom_t};

    {
      auto state = std::make_shared<SpatialJoinState>(&ctx);
      state->join_type = jt;
      state->pred_kind = SpatialPredKind::INTERSECTS;
      state->build_outer = (jt == JoinType::LEFT || jt == JoinType::FULL);
      state->probe_outer = (jt == JoinType::RIGHT || jt == JoinType::FULL);
      state->output_build_first = build_first;
      state->build_types = build_types;
      state->probe_types = probe_types;
      state->output_types = out_types;

      SpatialJoinBuildSink sink(state, MakeColRef(2, geom_t, "bgeom"), &ctx);
      ASSERT_TRUE(sink.Consume(build_chunk).ok());
      ASSERT_TRUE(sink.Finalize().ok());
      ASSERT_TRUE(state->spilled) << "jt=" << static_cast<int>(jt);
      ASSERT_GE(state->build_blocks.size(), 2u)
          << "expected multiple spilled build blocks";
      EXPECT_LT(state->build_blocks.size(), build_rows.size() / 2u)
          << "1-row-per-block spill degeneration detected";

      SpatialJoinProbeOp probe_op(state, MakeColRef(2, geom_t, "pgeom"),
                                  /*probe_radius_expr=*/nullptr,
                                  /*residual_condition=*/nullptr, &ctx);
      EXPECT_FALSE(probe_op.SupportsParallel());

      PairMultiset actual;
      DataChunk out_chunk;
      out_chunk.Initialize(out_types, kStandardVectorSize);
      auto collect = [&](const DataChunk& ch) {
        for (size_t r = 0; r < ch.size(); ++r) {
          if (is_semi_anti) {
            actual.emplace_back(-1, ch.data(0).GetInt4(r));
          } else {
            const int32_t bid =
                ch.data(0).IsNull(r) ? -1 : ch.data(0).GetInt4(r);
            const int32_t pid =
                ch.data(3).IsNull(r) ? -1 : ch.data(3).GetInt4(r);
            actual.emplace_back(bid, pid);
          }
        }
      };

      while (true) {
        auto res = probe_op.Execute(probe_chunk, &out_chunk);
        ASSERT_TRUE(res.ok()) << res.status().message();
        collect(out_chunk);
        if (res.value() == OperatorResult::NEED_MORE_INPUT) {
          break;
        }
      }
      while (true) {
        auto res = probe_op.Drain(&out_chunk);
        ASSERT_TRUE(res.ok()) << res.status().message();
        collect(out_chunk);
        if (res.value() == OperatorResult::FINISHED) {
          break;
        }
      }
      probe_op.Close();

      std::sort(actual.begin(), actual.end());
      const PairMultiset expected = ComputeOraclePairs(
          jt, SpatialPredKind::INTERSECTS, build_rows, probe_rows, 0.0, false);
      EXPECT_EQ(actual, expected)
          << "spill mismatch for jt=" << static_cast<int>(jt);
    }

    EXPECT_EQ(spill_engine.GetStats().active_stream_files, 0u);
    EXPECT_EQ(spill_dir.CountSpillFiles(), 0u);
    EXPECT_EQ(root_pool.TotalTrackedBytes(), 0u);
  }
}

// =============================================================================
// Test 4: Fault Parity (SRID/Geo/EMPTY/Radii/Multi-Tenant Residual/Antimeridian)
// =============================================================================

TEST(SpatialJoinOperatorTest,
     FaultParitySridGeoEmptySpecialRadiiAndMultiTenantResidual) {
  TempSpillDir spill_dir("rocksql_ut_spatial_join_faults");
  RootMemoryPool root_pool(/*max_query_memory_bytes=*/64ULL << 20);
  SpillEngine spill_engine(spill_dir.path().string());

  const LogicalType geom_t = LogicalType::Geometry(GeometrySubtype::ANY, 0);
  const auto build_schema = MakeSchema({{"bid", LogicalType{TypeId::INT4}},
                                        {"tenant", LogicalType{TypeId::INT4}},
                                        {"bgeom", geom_t}});
  const auto probe_schema = MakeSchema({{"pid", LogicalType{TypeId::INT4}},
                                        {"tenant", LogicalType{TypeId::INT4}},
                                        {"pgeom", geom_t}});

  auto make_tenant_eq = []() {
    return std::make_unique<PhysicalBinaryExpr>(
        BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
        MakeColRef(1, LogicalType{TypeId::INT4}, "bt"),
        MakeColRef(4, LogicalType{TypeId::INT4}, "pt"));
  };

  ExecContext ctx;
  ctx.services.memory_pool = &root_pool;
  ctx.services.spill_engine = &spill_engine;
  ctx.config.spill_dir = spill_dir.path().string();

  // 1. Mixed SRID without residual -> SQLSTATE 22023 (in-memory & spilled).
  {
    const std::vector<std::vector<Value>> b_rows = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 4326)},
    };
    const std::vector<std::vector<Value>> p_rows = {
        {Value::MakeInt4(10), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 3857)},
    };
    PhysicalSpatialJoinNode node(
        JoinType::INNER, SpatialPredKind::INTERSECTS,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"), nullptr,
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto res = RunSpatialJoinPlan(node, &ctx);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 2. Spilled SEMI with matching block 0 (SRID 4326) and conflicting block 1
  //    (SRID 3857) must still raise 22023 via global_summary!
  {
    ExecContext spill_ctx = ctx;
    spill_ctx.config.work_mem_bytes = kMinWorkMemBytes;
    const std::vector<LogicalType> b_types{LogicalType{TypeId::INT4},
                                           LogicalType{TypeId::TEXT}, geom_t};
    const std::string pad(300, 'S');

    auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
    state->join_type = JoinType::SEMI;
    state->pred_kind = SpatialPredKind::INTERSECTS;
    state->output_build_first = false;
    state->build_types = b_types;
    state->probe_types = b_types;
    state->output_types = b_types;

    SpatialJoinBuildSink sink(state, MakeColRef(2, geom_t, "bg"), &spill_ctx);
    DataChunk bc;
    bc.Initialize(b_types, 80);
    for (size_t r = 0; r < 80; ++r) {
      bc.data(0).SetInt4(r, static_cast<int32_t>(r));
      bc.data(1).SetText(r, pad);
      // Block 0 rows are SRID 4326 matching (0,0); final row is SRID 3857.
      const int32_t srid = (r == 79) ? 3857 : 4326;
      bc.data(2).SetValue(r, MakePointVal(0.0, 0.0, srid));
    }
    bc.SetCardinality(80);
    ASSERT_TRUE(sink.Consume(bc).ok());
    ASSERT_TRUE(sink.Finalize().ok());
    ASSERT_TRUE(state->spilled);

    SpatialJoinProbeOp probe_op(state, MakeColRef(2, geom_t, "pg"), nullptr,
                                nullptr, &spill_ctx);
    DataChunk pc;
    pc.Initialize(b_types, 1);
    pc.data(0).SetInt4(0, 999);
    pc.data(1).SetText(0, "p");
    pc.data(2).SetValue(0, MakePointVal(0.0, 0.0, 4326));
    pc.SetCardinality(1);
    DataChunk out;
    out.Initialize(b_types, kStandardVectorSize);
    auto r1 = probe_op.Execute(pc, &out);
    Status final_st = r1.ok() ? Status::Ok() : r1.status();
    if (final_st.ok()) {
      auto r2 = probe_op.Drain(&out);
      if (!r2.ok()) {
        final_st = r2.status();
      }
    }
    probe_op.Close();
    ASSERT_FALSE(final_st.ok());
    EXPECT_EQ(final_st.sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 3. Mixed build SRIDs {4326, 3857} with probe SRID 0 -> compatible, no error.
  {
    const std::vector<std::vector<Value>> b_rows = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326)},
        {Value::MakeInt4(2), Value::MakeInt4(1), MakePointVal(2.0, 2.0, 3857)},
    };
    const std::vector<std::vector<Value>> p_rows = {
        {Value::MakeInt4(10), Value::MakeInt4(1), MakePointVal(1.0, 1.0, 0)},
    };
    PhysicalSpatialJoinNode node(
        JoinType::INNER, SpatialPredKind::INTERSECTS,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"), nullptr,
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto res = RunSpatialJoinPlan(node, &ctx);
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value(), (PairMultiset{{1, 10}}));
  }

  // 4. Multi-tenant residual avoids false 22023 when tenants differ, and still
  //    throws 22023 when tenant matches a conflicting SRID row.
  {
    const std::vector<std::vector<Value>> b_rows = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326)},
        {Value::MakeInt4(2), Value::MakeInt4(2), MakePointVal(2.0, 2.0, 3857)},
    };
    const std::vector<std::vector<Value>> p_ok = {
        {Value::MakeInt4(10), Value::MakeInt4(1), MakePointVal(1.0, 1.0, 4326)},
        {Value::MakeInt4(20), Value::MakeInt4(2), MakePointVal(2.0, 2.0, 3857)},
    };
    PhysicalSpatialJoinNode ok_node(
        JoinType::INNER, SpatialPredKind::INTERSECTS,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"), nullptr,
        make_tenant_eq(), true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_ok));
    auto ok_res = RunSpatialJoinPlan(ok_node, &ctx);
    ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
    EXPECT_EQ(ok_res.value(), (PairMultiset{{1, 10}, {2, 20}}));

    const std::vector<std::vector<Value>> p_bad = {
        {Value::MakeInt4(30), Value::MakeInt4(1), MakePointVal(1.0, 1.0, 3857)},
    };
    PhysicalSpatialJoinNode bad_node(
        JoinType::INNER, SpatialPredKind::INTERSECTS,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"), nullptr,
        make_tenant_eq(), true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_bad));
    auto bad_res = RunSpatialJoinPlan(bad_node, &ctx);
    ASSERT_FALSE(bad_res.ok());
    EXPECT_EQ(bad_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 5. DWITHIN_SPHERE invalid coords & non-geo SRID (even when radius < 0) ->
  //    22023; NULL radius -> 0 matches and no error; multi-tenant residual
  //    suppresses false 22023 on unmatched tenant.
  {
    const std::vector<std::vector<Value>> b_geo = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 4326)},
    };
    const std::vector<std::vector<Value>> p_oob = {
        {Value::MakeInt4(10), Value::MakeInt4(2),
         MakePointVal(200.0, 0.0, 4326)},
    };

    PhysicalSpatialJoinNode oob_neg_node(
        JoinType::INNER, SpatialPredKind::DWITHIN_SPHERE,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(-1.0)),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_geo),
        MakeValuesNode(probe_schema, p_oob));
    auto oob_res = RunSpatialJoinPlan(oob_neg_node, &ctx);
    ASSERT_FALSE(oob_res.ok());
    EXPECT_EQ(oob_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    PhysicalSpatialJoinNode oob_null_rad_node(
        JoinType::INNER, SpatialPredKind::DWITHIN_SPHERE,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(
            Value::Null(LogicalType{TypeId::FLOAT8})),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_geo),
        MakeValuesNode(probe_schema, p_oob));
    auto null_rad_res = RunSpatialJoinPlan(oob_null_rad_node, &ctx);
    ASSERT_TRUE(null_rad_res.ok()) << null_rad_res.status().message();
    EXPECT_TRUE(null_rad_res.value().empty());

    // Different tenant with out-of-range coord -> filtered out before Refine!
    PhysicalSpatialJoinNode oob_diff_tenant(
        JoinType::INNER, SpatialPredKind::DWITHIN_SPHERE,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(1000.0)),
        make_tenant_eq(), true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_geo),
        MakeValuesNode(probe_schema, p_oob));
    auto dt_res = RunSpatialJoinPlan(oob_diff_tenant, &ctx);
    ASSERT_TRUE(dt_res.ok()) << dt_res.status().message();
    EXPECT_TRUE(dt_res.value().empty());

    // Non-geographic SRID 3857 -> 22023.
    const std::vector<std::vector<Value>> b_3857 = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 3857)},
    };
    const std::vector<std::vector<Value>> p_3857 = {
        {Value::MakeInt4(10), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 3857)},
    };
    PhysicalSpatialJoinNode srid_geo_node(
        JoinType::INNER, SpatialPredKind::DWITHIN_SPHERE,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(100.0)),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_3857),
        MakeValuesNode(probe_schema, p_3857));
    auto sg_res = RunSpatialJoinPlan(srid_geo_node, &ctx);
    ASSERT_FALSE(sg_res.ok());
    EXPECT_EQ(sg_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 6. Special radii: NaN -> 22023 (unless all-NULL build or residual skips),
  //    < 0 -> empty, +Inf -> all non-empty pairs, and probe-column radii across
  //    FLOAT8 / INT4 / INT8 / NUMERIC.
  {
    const std::vector<std::vector<Value>> b_rows = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 0)},
        {Value::MakeInt4(2), Value::MakeInt4(1), MakePointVal(10.0, 0.0, 0)},
        {Value::MakeInt4(3), Value::MakeInt4(1), MakeGeomVal("POINT EMPTY", 0)},
        {Value::MakeInt4(4), Value::MakeInt4(1), Value::Null(geom_t)},
    };
    const std::vector<std::vector<Value>> p_rows = {
        {Value::MakeInt4(10), Value::MakeInt4(2), MakePointVal(0.0, 0.0, 0)},
    };

    // NaN radius without residual -> 22023.
    PhysicalSpatialJoinNode nan_node(
        JoinType::INNER, SpatialPredKind::DWITHIN, MakeColRef(2, geom_t, "bg"),
        MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto nan_res = RunSpatialJoinPlan(nan_node, &ctx);
    ASSERT_FALSE(nan_res.ok());
    EXPECT_EQ(nan_res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    // NaN radius with unmatched tenant residual -> 0 matches, no false 22023!
    PhysicalSpatialJoinNode nan_res_node(
        JoinType::INNER, SpatialPredKind::DWITHIN, MakeColRef(2, geom_t, "bg"),
        MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN())),
        make_tenant_eq(), true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto nan_mt_res = RunSpatialJoinPlan(nan_res_node, &ctx);
    ASSERT_TRUE(nan_mt_res.ok()) << nan_mt_res.status().message();
    EXPECT_TRUE(nan_mt_res.value().empty());

    // Negative radius -> 0 matches.
    PhysicalSpatialJoinNode neg_node(
        JoinType::INNER, SpatialPredKind::DWITHIN, MakeColRef(2, geom_t, "bg"),
        MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(-0.5)),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto neg_res = RunSpatialJoinPlan(neg_node, &ctx);
    ASSERT_TRUE(neg_res.ok()) << neg_res.status().message();
    EXPECT_TRUE(neg_res.value().empty());

    // +Inf radius -> matches non-empty rows {1, 2}, skips EMPTY (3) & NULL (4).
    PhysicalSpatialJoinNode inf_node(
        JoinType::INNER, SpatialPredKind::DWITHIN, MakeColRef(2, geom_t, "bg"),
        MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(
            Value::MakeFloat8(std::numeric_limits<double>::infinity())),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto inf_res = RunSpatialJoinPlan(inf_node, &ctx);
    ASSERT_TRUE(inf_res.ok()) << inf_res.status().message();
    EXPECT_EQ(inf_res.value(), (PairMultiset{{1, 10}, {2, 10}}));

    // Probe-column radius across FLOAT8, INT4, INT8, NUMERIC(10, 2).
    const std::vector<LogicalType> rad_types = {
        LogicalType{TypeId::FLOAT8},
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT8},
        LogicalType::Numeric(10, 2),
    };
    const std::vector<Value> rad_vals = {
        Value::MakeFloat8(5.0),
        Value::MakeInt4(5),
        Value::MakeInt8(5),
        Value::MakeNumeric(500, 10, 2),  // 5.00
    };
    for (size_t i = 0; i < rad_types.size(); ++i) {
      const auto p_rad_schema =
          MakeSchema({{"pid", LogicalType{TypeId::INT4}},
                      {"tenant", LogicalType{TypeId::INT4}},
                      {"pgeom", geom_t},
                      {"rad", rad_types[i]}});
      const std::vector<std::vector<Value>> p_rad_rows = {
          {Value::MakeInt4(10), Value::MakeInt4(1), MakePointVal(6.0, 0.0, 0),
           rad_vals[i]},
          {Value::MakeInt4(20), Value::MakeInt4(1), MakePointVal(6.0, 0.0, 0),
           Value::Null(rad_types[i])},
      };
      PhysicalSpatialJoinNode col_rad_node(
          JoinType::INNER, SpatialPredKind::DWITHIN,
          MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"),
          MakeColRef(3, rad_types[i], "rad"), nullptr, true,
          MakeJoinOutputSchema(JoinType::INNER, true, build_schema,
                               p_rad_schema),
          MakeValuesNode(build_schema, b_rows),
          MakeValuesNode(p_rad_schema, p_rad_rows));
      auto cr_res = RunSpatialJoinPlan(col_rad_node, &ctx);
      ASSERT_TRUE(cr_res.ok()) << cr_res.status().message();
      // Point (6,0) is within 5.0 of (10,0) [bid=2] only; NULL radius -> none.
      EXPECT_EQ(cr_res.value(), (PairMultiset{{2, 10}}));
    }
  }

  // 7. ST_Equals(EMPTY, EMPTY) matches in BOTH in-memory and spilled modes.
  {
    ExecContext spill_ctx = ctx;
    spill_ctx.config.work_mem_bytes = kMinWorkMemBytes;
    const std::vector<LogicalType> b_types{LogicalType{TypeId::INT4},
                                           LogicalType{TypeId::TEXT}, geom_t};
    const std::string pad(300, 'E');

    auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
    state->join_type = JoinType::INNER;
    state->pred_kind = SpatialPredKind::EQUALS;
    state->output_build_first = true;
    state->build_types = b_types;
    state->probe_types = b_types;
    state->output_types = {
        LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}, geom_t,
        LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT}, geom_t};

    SpatialJoinBuildSink sink(state, MakeColRef(2, geom_t, "bg"), &spill_ctx);
    DataChunk bc;
    bc.Initialize(b_types, 80);
    for (size_t r = 0; r < 80; ++r) {
      bc.data(0).SetInt4(r, static_cast<int32_t>(r));
      bc.data(1).SetText(r, pad);
      bc.data(2).SetValue(
          r, (r == 5 || r == 75)
                 ? MakeGeomVal("POINT EMPTY", 4326)
                 : MakePointVal(static_cast<double>(r), 0.0, 4326));
    }
    bc.SetCardinality(80);
    ASSERT_TRUE(sink.Consume(bc).ok());
    ASSERT_TRUE(sink.Finalize().ok());
    ASSERT_TRUE(state->spilled);

    SpatialJoinProbeOp probe_op(state, MakeColRef(2, geom_t, "pg"), nullptr,
                                nullptr, &spill_ctx);
    DataChunk pc;
    pc.Initialize(b_types, 2);
    pc.data(0).SetInt4(0, 100);
    pc.data(1).SetText(0, "p");
    pc.data(2).SetValue(0, MakeGeomVal("POLYGON EMPTY", 4326));
    pc.data(0).SetInt4(1, 101);
    pc.data(1).SetText(1, "p");
    pc.data(2).SetValue(1, MakePointVal(1.0, 0.0, 4326));
    pc.SetCardinality(2);

    DataChunk out;
    out.Initialize(state->output_types, kStandardVectorSize);
    PairMultiset actual;
    auto collect = [&](const DataChunk& ch) {
      for (size_t r = 0; r < ch.size(); ++r) {
        actual.emplace_back(ch.data(0).GetInt4(r), ch.data(3).GetInt4(r));
      }
    };
    while (true) {
      auto r1 = probe_op.Execute(pc, &out);
      ASSERT_TRUE(r1.ok()) << r1.status().message();
      collect(out);
      if (r1.value() == OperatorResult::NEED_MORE_INPUT) {
        break;
      }
    }
    while (true) {
      auto r2 = probe_op.Drain(&out);
      ASSERT_TRUE(r2.ok()) << r2.status().message();
      collect(out);
      if (r2.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    probe_op.Close();
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, (PairMultiset{{1, 101}, {5, 100}, {75, 100}}));
  }

  // 8. Antimeridian ST_DWithinSphere 2-box dedup (emits each pair once,
  //    including geometries whose BBox overlaps BOTH split query boxes).
  {
    const std::vector<std::vector<Value>> b_rows = {
        {Value::MakeInt4(1), Value::MakeInt4(1),
         MakePointVal(179.9, 0.0, 4326)},
        {Value::MakeInt4(2), Value::MakeInt4(1),
         MakePointVal(-179.9, 0.0, 4326)},
        {Value::MakeInt4(3), Value::MakeInt4(1),
         MakePointVal(170.0, 0.0, 4326)},
        {Value::MakeInt4(4), Value::MakeInt4(1),
         MakeGeomVal("MULTIPOINT((-179.9 0), (179.9 0))", 4326)},
        {Value::MakeInt4(5), Value::MakeInt4(1),
         MakeGeomVal("LINESTRING(-179.9 0, 179.9 0)", 4326)},
    };
    const std::vector<std::vector<Value>> p_rows = {
        {Value::MakeInt4(10), Value::MakeInt4(1),
         MakePointVal(-179.9, 0.0, 4326)},
    };
    PhysicalSpatialJoinNode node(
        JoinType::INNER, SpatialPredKind::DWITHIN_SPHERE,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"),
        std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(50000.0)),
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_rows),
        MakeValuesNode(probe_schema, p_rows));
    auto res = RunSpatialJoinPlan(node, &ctx);
    ASSERT_TRUE(res.ok()) << res.status().message();
    // 0.2 deg at equator is ~22.2 km < 50 km -> matches {1, 2, 4, 5} exactly
    // ONCE each (removing 2-box sort+unique emits 4 and 5 twice!).
    EXPECT_EQ(res.value(), (PairMultiset{{1, 10}, {2, 10}, {4, 10}, {5, 10}}));
  }

  // 9. Corrupt RSG1 header on build or probe -> 22023.
  {
    const Value corrupt =
        Value::MakeGeometry(std::string("BAD_RSG1"), GeometrySubtype::ANY, 0);
    const std::vector<std::vector<Value>> b_bad = {
        {Value::MakeInt4(1), Value::MakeInt4(1), corrupt},
    };
    const std::vector<std::vector<Value>> p_ok = {
        {Value::MakeInt4(10), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 4326)},
    };
    PhysicalSpatialJoinNode bad_b(
        JoinType::INNER, SpatialPredKind::INTERSECTS,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"), nullptr,
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_bad),
        MakeValuesNode(probe_schema, p_ok));
    auto res_b = RunSpatialJoinPlan(bad_b, &ctx);
    ASSERT_FALSE(res_b.ok());
    EXPECT_EQ(res_b.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    const std::vector<std::vector<Value>> b_ok = {
        {Value::MakeInt4(1), Value::MakeInt4(1), MakePointVal(0.0, 0.0, 4326)},
    };
    const std::vector<std::vector<Value>> p_bad = {
        {Value::MakeInt4(10), Value::MakeInt4(1), corrupt},
    };
    PhysicalSpatialJoinNode bad_p(
        JoinType::INNER, SpatialPredKind::INTERSECTS,
        MakeColRef(2, geom_t, "bg"), MakeColRef(2, geom_t, "pg"), nullptr,
        nullptr, true,
        MakeJoinOutputSchema(JoinType::INNER, true, build_schema, probe_schema),
        MakeValuesNode(build_schema, b_ok),
        MakeValuesNode(probe_schema, p_bad));
    auto res_p = RunSpatialJoinPlan(bad_p, &ctx);
    ASSERT_FALSE(res_p.ok());
    EXPECT_EQ(res_p.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  EXPECT_EQ(spill_engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(spill_dir.CountSpillFiles(), 0u);
  EXPECT_EQ(root_pool.TotalTrackedBytes(), 0u);
}

// =============================================================================
// Test 5: Spilled Radius, Multi-Tenant Residual, Flipped Orientation,
//         Multi-Batch Probe Flush & Post-Build Budget Guard
// =============================================================================

TEST(SpatialJoinOperatorTest,
     SpilledRadiusResidualOrientationMultiBatchAndPostBuildGuard) {
  TempSpillDir spill_dir("rocksql_ut_spatial_join_edges");
  RootMemoryPool root_pool(/*max_query_memory_bytes=*/64ULL << 20);
  SpillEngine spill_engine(spill_dir.path().string());

  ExecContext spill_ctx;
  spill_ctx.services.memory_pool = &root_pool;
  spill_ctx.services.spill_engine = &spill_engine;
  spill_ctx.config.spill_dir = spill_dir.path().string();
  spill_ctx.config.work_mem_bytes =
      kMinWorkMemBytes;  // 64 KiB -> 16 KiB blocks

  const LogicalType geom_t = LogicalType::Geometry(GeometrySubtype::ANY, 0);
  const std::string pad(280, 'W');

  auto pump_probe_and_drain =
      [](SpatialJoinProbeOp& op, const std::vector<DataChunk>& probe_chunks,
         const std::vector<LogicalType>& out_types, bool output_build_first,
         size_t build_col_count, PairMultiset* out_pairs,
         size_t* emitted_during_execute) -> Status {
    DataChunk out;
    out.Initialize(out_types, kStandardVectorSize);
    auto collect = [&](const DataChunk& ch, bool from_exec) {
      if (from_exec && emitted_during_execute != nullptr) {
        *emitted_during_execute += ch.size();
      }
      for (size_t r = 0; r < ch.size(); ++r) {
        if (output_build_first) {
          const int32_t bid = ch.data(0).IsNull(r) ? -1 : ch.data(0).GetInt4(r);
          const int32_t pid = ch.data(build_col_count).IsNull(r)
                                  ? -1
                                  : ch.data(build_col_count).GetInt4(r);
          out_pairs->emplace_back(bid, pid);
        } else {
          const size_t probe_col_count = out_types.size() - build_col_count;
          const int32_t pid = ch.data(0).IsNull(r) ? -1 : ch.data(0).GetInt4(r);
          const int32_t bid = ch.data(probe_col_count).IsNull(r)
                                  ? -1
                                  : ch.data(probe_col_count).GetInt4(r);
          out_pairs->emplace_back(bid, pid);
        }
      }
    };

    for (const DataChunk& pc : probe_chunks) {
      while (true) {
        auto res = op.Execute(pc, &out);
        if (!res.ok()) {
          return res.status();
        }
        collect(out, /*from_exec=*/true);
        if (res.value() == OperatorResult::NEED_MORE_INPUT) {
          break;
        }
      }
    }
    while (true) {
      auto res = op.Drain(&out);
      if (!res.ok()) {
        return res.status();
      }
      collect(out, /*from_exec=*/false);
      if (res.value() == OperatorResult::FINISHED) {
        break;
      }
    }
    std::sort(out_pairs->begin(), out_pairs->end());
    return Status::Ok();
  };

  // 1. Spilled `has_radius == true` (`ST_DWithin` across FLOAT8/INT4/INT8/
  //    NUMERIC + NULL/-1/+Inf, and `ST_DWithinSphere` with antimeridian
  //    MULTIPOINT dedup).
  {
    const std::vector<LogicalType> b_types{LogicalType{TypeId::INT4},
                                           LogicalType{TypeId::TEXT}, geom_t};
    const size_t n_build = 100;
    DataChunk bc;
    bc.Initialize(b_types, n_build);
    for (size_t r = 0; r < n_build; ++r) {
      bc.data(0).SetInt4(r, static_cast<int32_t>(r));
      bc.data(1).SetText(r, pad);
      bc.data(2).SetValue(r, MakePointVal(static_cast<double>(r), 0.0, 0));
    }
    bc.SetCardinality(n_build);

    const std::vector<LogicalType> rad_types = {
        LogicalType{TypeId::FLOAT8},
        LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT8},
        LogicalType::Numeric(10, 2),
    };
    const std::vector<Value> rad_vals = {
        Value::MakeFloat8(1.5),
        Value::MakeInt4(1),
        Value::MakeInt8(1),
        Value::MakeNumeric(150, 10, 2),  // 1.50
    };

    for (size_t i = 0; i < rad_types.size(); ++i) {
      const std::vector<LogicalType> p_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::TEXT}, geom_t,
                                             rad_types[i]};
      std::vector<LogicalType> out_types = b_types;
      out_types.insert(out_types.end(), p_types.begin(), p_types.end());

      auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
      state->join_type = JoinType::INNER;
      state->pred_kind = SpatialPredKind::DWITHIN;
      state->has_radius = true;
      state->output_build_first = true;
      state->build_types = b_types;
      state->probe_types = p_types;
      state->output_types = out_types;

      SpatialJoinBuildSink sink(state, MakeColRef(2, geom_t, "bg"), &spill_ctx);
      ASSERT_TRUE(sink.Consume(bc).ok());
      ASSERT_TRUE(sink.Finalize().ok());
      ASSERT_TRUE(state->spilled);
      ASSERT_GE(state->build_blocks.size(), 2u);
      EXPECT_LT(state->build_blocks.size(), n_build / 2u);

      DataChunk pc;
      pc.Initialize(p_types, 4);
      pc.data(0).SetInt4(0, 10);
      pc.data(1).SetText(0, "q");
      pc.data(2).SetValue(0, MakePointVal(10.0, 0.0, 0));
      pc.data(3).SetValue(0, rad_vals[i]);

      pc.data(0).SetInt4(1, 11);
      pc.data(1).SetText(1, "q");
      pc.data(2).SetValue(1, MakePointVal(10.0, 0.0, 0));
      pc.data(3).SetNull(1);

      pc.data(0).SetInt4(2, 12);
      pc.data(1).SetText(2, "q");
      pc.data(2).SetValue(2, MakePointVal(10.0, 0.0, 0));
      pc.data(3).SetValue(
          2, (rad_types[i].id == TypeId::FLOAT8)
                 ? Value::MakeFloat8(-1.0)
                 : ((rad_types[i].id == TypeId::INT4)
                        ? Value::MakeInt4(-1)
                        : ((rad_types[i].id == TypeId::INT8)
                               ? Value::MakeInt8(-1)
                               : Value::MakeNumeric(-100, 10, 2))));

      pc.data(0).SetInt4(3, 13);
      pc.data(1).SetText(3, "q");
      pc.data(2).SetValue(3, MakePointVal(95.0, 0.0, 0));
      pc.data(3).SetValue(3, rad_vals[i]);
      pc.SetCardinality(4);

      SpatialJoinProbeOp probe_op(state, MakeColRef(2, geom_t, "pg"),
                                  MakeColRef(3, rad_types[i], "rad"), nullptr,
                                  &spill_ctx);
      PairMultiset actual;
      ASSERT_TRUE(pump_probe_and_drain(probe_op, {pc}, out_types, true,
                                       b_types.size(), &actual, nullptr)
                      .ok());
      probe_op.Close();

      const PairMultiset expected{{9, 10},  {10, 10}, {11, 10},
                                  {94, 13}, {95, 13}, {96, 13}};
      EXPECT_EQ(actual, expected) << "spilled DWITHIN rad_type idx=" << i;
    }

    // Spilled ST_DWithinSphere with antimeridian MULTIPOINT overlapping both
    // split boxes.
    {
      DataChunk bgeo;
      bgeo.Initialize(b_types, n_build);
      for (size_t r = 0; r < n_build; ++r) {
        bgeo.data(0).SetInt4(r, static_cast<int32_t>(r));
        bgeo.data(1).SetText(r, pad);
        Value g = (r == 90)
                      ? MakeGeomVal("MULTIPOINT((-179.9 0), (179.9 0))", 4326)
                      : MakePointVal(static_cast<double>(r) - 50.0, 0.0, 4326);
        bgeo.data(2).SetValue(r, g);
      }
      bgeo.SetCardinality(n_build);

      std::vector<LogicalType> out_types = b_types;
      out_types.insert(out_types.end(), b_types.begin(), b_types.end());
      auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
      state->join_type = JoinType::INNER;
      state->pred_kind = SpatialPredKind::DWITHIN_SPHERE;
      state->has_radius = true;
      state->output_build_first = true;
      state->build_types = b_types;
      state->probe_types = b_types;
      state->output_types = out_types;

      SpatialJoinBuildSink sink(state, MakeColRef(2, geom_t, "bg"), &spill_ctx);
      ASSERT_TRUE(sink.Consume(bgeo).ok());
      ASSERT_TRUE(sink.Finalize().ok());
      ASSERT_TRUE(state->spilled);
      ASSERT_GE(state->build_blocks.size(), 2u);
      EXPECT_LT(state->build_blocks.size(), n_build / 2u);

      DataChunk pc;
      pc.Initialize(b_types, 1);
      pc.data(0).SetInt4(0, 777);
      pc.data(1).SetText(0, "p");
      pc.data(2).SetValue(0, MakePointVal(-179.9, 0.0, 4326));
      pc.SetCardinality(1);

      SpatialJoinProbeOp probe_op(
          state, MakeColRef(2, geom_t, "pg"),
          std::make_unique<PhysicalConstantExpr>(Value::MakeFloat8(50000.0)),
          nullptr, &spill_ctx);
      PairMultiset actual;
      ASSERT_TRUE(pump_probe_and_drain(probe_op, {pc}, out_types, true,
                                       b_types.size(), &actual, nullptr)
                      .ok());
      probe_op.Close();
      EXPECT_EQ(actual, (PairMultiset{{90, 777}}));
    }
  }

  // 2. Spilled multi-tenant `residual_condition_ != nullptr` (Branch B uses
  //    per-block `resident_summary` under spill).
  {
    const std::vector<LogicalType> row_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::TEXT}, geom_t};
    std::vector<LogicalType> out_types = row_types;
    out_types.insert(out_types.end(), row_types.begin(), row_types.end());

    const size_t n_build = 100;
    DataChunk bc;
    bc.Initialize(row_types, n_build);
    for (size_t r = 0; r < n_build; ++r) {
      const bool first_half = (r < 50);
      bc.data(0).SetInt4(r, static_cast<int32_t>(r));
      bc.data(1).SetInt4(r, first_half ? 1 : 2);
      bc.data(2).SetText(r, pad);
      bc.data(3).SetValue(r, MakePointVal(static_cast<double>(r), 0.0,
                                          first_half ? 4326 : 3857));
    }
    bc.SetCardinality(n_build);

    auto make_tenant_eq = []() {
      return std::make_unique<PhysicalBinaryExpr>(
          BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
          MakeColRef(1, LogicalType{TypeId::INT4}, "bt"),
          MakeColRef(5, LogicalType{TypeId::INT4}, "pt"));
    };

    auto run_spilled_residual = [&](int32_t pt, int32_t psrid,
                                    double px) -> Result<PairMultiset> {
      auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
      state->join_type = JoinType::INNER;
      state->pred_kind = SpatialPredKind::INTERSECTS;
      state->output_build_first = true;
      state->build_types = row_types;
      state->probe_types = row_types;
      state->output_types = out_types;

      SpatialJoinBuildSink sink(state, MakeColRef(3, geom_t, "bg"), &spill_ctx);
      if (Status st = sink.Consume(bc).status(); !st.ok()) {
        return st;
      }
      if (Status st = sink.Finalize(); !st.ok()) {
        return st;
      }
      EXPECT_TRUE(state->spilled);
      EXPECT_GE(state->build_blocks.size(), 2u);
      EXPECT_LT(state->build_blocks.size(), n_build / 2u);

      DataChunk pc;
      pc.Initialize(row_types, 1);
      pc.data(0).SetInt4(0, 500);
      pc.data(1).SetInt4(0, pt);
      pc.data(2).SetText(0, "p");
      pc.data(3).SetValue(0, MakePointVal(px, 0.0, psrid));
      pc.SetCardinality(1);

      SpatialJoinProbeOp probe_op(state, MakeColRef(3, geom_t, "pg"), nullptr,
                                  make_tenant_eq(), &spill_ctx);
      PairMultiset out;
      Status st = pump_probe_and_drain(probe_op, {pc}, out_types, true,
                                       row_types.size(), &out, nullptr);
      probe_op.Close();
      if (!st.ok()) {
        return st;
      }
      return out;
    };

    auto ok1 = run_spilled_residual(/*pt=*/1, /*psrid=*/4326, /*px=*/10.0);
    ASSERT_TRUE(ok1.ok()) << ok1.status().message();
    EXPECT_EQ(ok1.value(), (PairMultiset{{10, 500}}));

    auto ok2 = run_spilled_residual(/*pt=*/2, /*psrid=*/3857, /*px=*/75.0);
    ASSERT_TRUE(ok2.ok()) << ok2.status().message();
    EXPECT_EQ(ok2.value(), (PairMultiset{{75, 500}}));

    auto bad = run_spilled_residual(/*pt=*/1, /*psrid=*/3857, /*px=*/10.0);
    ASSERT_FALSE(bad.ok());
    EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // 3. Spilled `output_build_first == false` for INNER/LEFT/RIGHT/FULL
  //    (exercises `else` branches in compact match/unmatched emitters) AND
  //    multi-batch probe flush inside `Execute()` before `Drain()`.
  {
    const std::vector<LogicalType> row_types{LogicalType{TypeId::INT4},
                                             LogicalType{TypeId::TEXT}, geom_t};
    std::vector<LogicalType> out_types = row_types;
    out_types.insert(out_types.end(), row_types.begin(), row_types.end());

    const size_t n_build = 100;
    std::vector<std::vector<Value>> b_rows;
    b_rows.reserve(n_build);
    DataChunk bc;
    bc.Initialize(row_types, n_build);
    for (size_t r = 0; r < n_build; ++r) {
      Value g = MakePointVal(static_cast<double>(r), 0.0, 4326);
      b_rows.push_back(
          {Value::MakeInt4(static_cast<int32_t>(r)), Value::MakeText(pad), g});
      bc.data(0).SetInt4(r, static_cast<int32_t>(r));
      bc.data(1).SetText(r, pad);
      bc.data(2).SetValue(r, g);
    }
    bc.SetCardinality(n_build);

    // 100 wide probe rows (~38 KiB payload >> 16 KiB block budget) split across
    // 2 chunks so `Execute()` flushes `probe_buf_` mid-stream before `Drain()`.
    const size_t n_probe = 100;
    std::vector<std::vector<Value>> p_rows;
    p_rows.reserve(n_probe);
    std::vector<DataChunk> p_chunks(2);
    for (size_t ci = 0; ci < 2; ++ci) {
      p_chunks[ci].Initialize(row_types, 50);
      for (size_t k = 0; k < 50; ++k) {
        const size_t idx = ci * 50 + k;
        // First 60 match build [0..59]; remaining 40 are unmatched.
        const double px = (idx < 60) ? static_cast<double>(idx)
                                     : static_cast<double>(idx + 500);
        Value g = MakePointVal(px, 0.0, 4326);
        p_rows.push_back({Value::MakeInt4(static_cast<int32_t>(1000 + idx)),
                          Value::MakeText(pad), g});
        p_chunks[ci].data(0).SetInt4(k, static_cast<int32_t>(1000 + idx));
        p_chunks[ci].data(1).SetText(k, pad);
        p_chunks[ci].data(2).SetValue(k, g);
      }
      p_chunks[ci].SetCardinality(50);
    }

    for (JoinType jt :
         {JoinType::INNER, JoinType::LEFT, JoinType::RIGHT, JoinType::FULL}) {
      auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
      state->join_type = jt;
      state->pred_kind = SpatialPredKind::INTERSECTS;
      state->build_outer = (jt == JoinType::LEFT || jt == JoinType::FULL);
      state->probe_outer = (jt == JoinType::RIGHT || jt == JoinType::FULL);
      state->output_build_first = false;
      state->build_types = row_types;
      state->probe_types = row_types;
      state->output_types = out_types;

      SpatialJoinBuildSink sink(state, MakeColRef(2, geom_t, "bg"), &spill_ctx);
      ASSERT_TRUE(sink.Consume(bc).ok());
      ASSERT_TRUE(sink.Finalize().ok());
      ASSERT_TRUE(state->spilled);
      ASSERT_GE(state->build_blocks.size(), 2u);
      EXPECT_LT(state->build_blocks.size(), n_build / 2u);

      SpatialJoinProbeOp probe_op(state, MakeColRef(2, geom_t, "pg"), nullptr,
                                  nullptr, &spill_ctx);
      PairMultiset actual;
      size_t emitted_in_exec = 0;
      ASSERT_TRUE(pump_probe_and_drain(probe_op, p_chunks, out_types,
                                       /*output_build_first=*/false,
                                       row_types.size(), &actual,
                                       &emitted_in_exec)
                      .ok());
      probe_op.Close();

      EXPECT_GT(emitted_in_exec, 0u)
          << "expected probe_buf_ flush inside Execute() for jt="
          << static_cast<int>(jt);
      const PairMultiset expected = ComputeOraclePairs(
          jt, SpatialPredKind::INTERSECTS, b_rows, p_rows, 0.0, false);
      EXPECT_EQ(actual, expected)
          << "spilled output_build_first=false mismatch for jt="
          << static_cast<int>(jt);
    }
  }

  // 4. Post-build budget guard `SpillResidentTuplesSplitByBudget()` triggered
  //    inside `Finalize()` when `StrTree` pushes `tracker.UsedBytes() > eff_wm`.
  {
    const std::vector<LogicalType> row_types{LogicalType{TypeId::INT4}, geom_t};
    std::vector<LogicalType> out_types = row_types;
    out_types.insert(out_types.end(), row_types.begin(), row_types.end());

    // 80 small rows: ~80 * (~40B slot + 2*61B geom) = ~13 KiB logical payload
    // (< 16 KiB block budget so `Consume()` stays strictly in memory), while
    // serialized + 96B overhead is ~80 * 230B = ~18.4 KiB (> 16 KiB split).
    const size_t n_build = 80;
    std::vector<std::vector<Value>> b_rows;
    b_rows.reserve(n_build);
    DataChunk bc;
    bc.Initialize(row_types, n_build);
    for (size_t r = 0; r < n_build; ++r) {
      Value g = MakePointVal(static_cast<double>(r), 0.0, 4326);
      b_rows.push_back({Value::MakeInt4(static_cast<int32_t>(r)), g});
      bc.data(0).SetInt4(r, static_cast<int32_t>(r));
      bc.data(1).SetValue(r, g);
    }
    bc.SetCardinality(n_build);

    auto state = std::make_shared<SpatialJoinState>(&spill_ctx);
    state->join_type = JoinType::LEFT;
    state->pred_kind = SpatialPredKind::INTERSECTS;
    state->build_outer = true;
    state->output_build_first = true;
    state->build_types = row_types;
    state->probe_types = row_types;
    state->output_types = out_types;

    SpatialJoinBuildSink sink(state, MakeColRef(1, geom_t, "bg"), &spill_ctx);
    ASSERT_TRUE(sink.Consume(bc).ok());
    ASSERT_FALSE(state->spilled);

    // Simulate memory usage right at `eff_wm` (64 KiB) so building `StrTree`
    // pushes `tracker.UsedBytes()` past `eff_wm` and triggers post-build split.
    const uint64_t used_before_finalize = state->tracker.UsedBytes();
    ASSERT_LE(used_before_finalize, kMinWorkMemBytes);
    const uint64_t extra_reserve = kMinWorkMemBytes - used_before_finalize;
    state->tracker.Reserve(extra_reserve);
    ASSERT_TRUE(sink.Finalize().ok());
    state->tracker.Release(extra_reserve);

    ASSERT_TRUE(state->spilled);
    EXPECT_GE(state->build_blocks.size(), 2u);
    EXPECT_LT(state->build_blocks.size(), n_build / 2u);

    DataChunk pc;
    pc.Initialize(row_types, 3);
    pc.data(0).SetInt4(0, 900);
    pc.data(1).SetValue(0, MakePointVal(5.0, 0.0, 4326));
    pc.data(0).SetInt4(1, 901);
    pc.data(1).SetValue(1, MakePointVal(75.0, 0.0, 4326));
    pc.data(0).SetInt4(2, 902);
    pc.data(1).SetValue(2, MakePointVal(999.0, 0.0, 4326));
    pc.SetCardinality(3);

    SpatialJoinProbeOp probe_op(state, MakeColRef(1, geom_t, "pg"), nullptr,
                                nullptr, &spill_ctx);
    PairMultiset actual;
    ASSERT_TRUE(pump_probe_and_drain(probe_op, {pc}, out_types, true,
                                     row_types.size(), &actual, nullptr)
                    .ok());
    probe_op.Close();

    PairMultiset expected;
    for (int32_t b = 0; b < static_cast<int32_t>(n_build); ++b) {
      if (b == 5) {
        expected.emplace_back(5, 900);
      } else if (b == 75) {
        expected.emplace_back(75, 901);
      } else {
        expected.emplace_back(b, -1);
      }
    }
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(actual, expected);
  }

  EXPECT_EQ(spill_engine.GetStats().active_stream_files, 0u);
  EXPECT_EQ(spill_dir.CountSpillFiles(), 0u);
  EXPECT_EQ(root_pool.TotalTrackedBytes(), 0u);
}

}  // namespace
}  // namespace rocksql
