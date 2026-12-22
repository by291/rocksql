// =============================================================================
// execution/operators/spatial_join.cpp — Parallel & Spillable STR-Tree Join
// =============================================================================
//
// Implements `PhysicalSpatialJoin` (`SpatialJoinState`, `SpatialJoinBuildSink`,
// and `SpatialJoinProbeOp`) across all 12 `SpatialPredKind`s and all 6
// relational join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`):
//
//   1. Build Phase (`SpatialJoinBuildSink`):
//      Packs `[build_geom (col 0), payload_cols...]` into a tracked
//      `TupleDataCollection`, validating every non-NULL `RSG1` header once and
//      accumulating global + per-block `SpatialBuildSummary`. When resident
//      bytes exceed `block_budget_bytes` (or global arbitration requests spill),
//      flushes frame-aligned blocks to `SpillStream`. On `Finalize()`, packs a
//      flat-array `StrTree` (`node_capacity = 16`), charges exact footprint
//      bytes to `OperatorMemoryPool`, and enforces the post-build budget guard
//      so `StrTree` overhead itself cannot trigger OOM.
//
//   2. Probe Phase (`SpatialJoinProbeOp`):
//      Runs the exact 6-step per-probe-row pipeline:
//        (1) NULL geometry / NULL radius short-circuit
//        (2) `ReadHeader` (`22023` on corrupt `RSG1`) + empty-build check
//        (3) O(1) fault-parity gate (Branch A immediate `22023` without
//            residual; Branch B residual-first block scan with residual so
//            filtered-out tenants never raise false `22023`)
//        (4) `< 0` radius / `EMPTY` / `+Inf` radius fast paths
//        (5) `StrTree::QueryBBox` + antimeridian 2-box dedup + leaf BBox
//            sub-filter + worker-local `PreparedGeometryLruCache(256)` +
//            `geometry_ops::Eval*` + `residual_condition_`
//        (6) Match tracking (`build_matched` atomics or per-block bitsets) and
//            outer / `SEMI` / `ANTI` emission.
// =============================================================================

#include "execution/operators/spatial_join.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/value.hpp"
#include "execution/pipeline.hpp"
#include "execution/spill_partition_set.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;
constexpr uint64_t kSpillRowOverheadEstimateBytes = 96;
// Floor preventing initial 16-64 KiB `TupleDataCollection` data+heap slab
// allocations from causing 1-row-per-block spill thrashing when `work_mem` is
// `<= 512 KiB` (every non-NULL `RSG1` is >= 40B > 12B inline slot limit).
constexpr uint64_t kSlabOverflowHardFloorBytes = 256ULL * 1024ULL;

// Computes the logical byte footprint of one compact row (fixed slot width +
// out-of-line variable-length bytes) so spill block sizing tracks real data
// rather than initial slab capacity.
[[nodiscard]] uint64_t EstimateCompactRowPayloadBytes(
    const RowLayout& layout, const uint8_t* row) noexcept {
  uint64_t bytes = layout.row_width();
  const auto& types = layout.types();
  for (size_t c = 0; c < types.size(); ++c) {
    if (RowLayout::IsNull(row, c)) {
      continue;
    }
    const TypeId id = types[c].id;
    if (id == TypeId::TEXT || id == TypeId::BYTEA || id == TypeId::JSONB ||
        id == TypeId::JSONPATH || id == TypeId::VECTOR ||
        id == TypeId::GEOMETRY || id == TypeId::ARRAY || id == TypeId::STRUCT) {
      const size_t len = layout.GetStringView(row, c).size();
      if (len > CompactStringSlot::kInlineMaxBytes) {
        bytes += static_cast<uint64_t>(len);
      }
    }
  }
  return bytes;
}

// Writes `col_count` NULL cells into `dst` columns `[dst_col_offset .. +count)`
// at row `dst_row`.
void WriteNullColumns(DataChunk* dst, size_t dst_col_offset, size_t col_count,
                      size_t dst_row) {
  for (size_t c = 0; c < col_count; ++c) {
    dst->data(dst_col_offset + c).SetNull(dst_row);
  }
}

// Bitset helpers for persistent per-block `spilled_build_matched`.
inline void SetBit(std::vector<uint8_t>& bits, uint64_t idx) noexcept {
  bits[static_cast<size_t>(idx >> 3)] |= static_cast<uint8_t>(1U << (idx & 7U));
}

inline bool TestBit(const std::vector<uint8_t>& bits, uint64_t idx) noexcept {
  return (bits[static_cast<size_t>(idx >> 3)] &
          static_cast<uint8_t>(1U << (idx & 7U))) != 0;
}

[[nodiscard]] bool IsFiniteNonInvertedBBox(const BBox2D& b) noexcept {
  return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
         std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
         b.min_x <= b.max_x && b.min_y <= b.max_y;
}

// Converts one logical element of a `FLOAT8`/`INT4`/`INT8`/`NUMERIC` radius
// vector into `double` (or `std::nullopt` for SQL `NULL`).
[[nodiscard]] Status ExtractRadiusFromVector(const Vector& vec, size_t row_idx,
                                             std::optional<double>* out) {
  if (vec.IsNull(row_idx)) {
    *out = std::nullopt;
    return Status::Ok();
  }

  switch (vec.type().id) {
    case TypeId::FLOAT8:
      *out = vec.GetFloat8(row_idx);
      return Status::Ok();
    case TypeId::INT4:
      *out = static_cast<double>(vec.GetInt4(row_idx));
      return Status::Ok();
    case TypeId::INT8:
      *out = static_cast<double>(vec.GetInt8(row_idx));
      return Status::Ok();
    case TypeId::NUMERIC: {
      const double denom = std::pow(10.0, static_cast<int>(vec.type().scale));
      if (denom <= 0.0 || !std::isfinite(denom)) {
        return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                             "spatial distance radius numeric scale overflow");
      }
      *out = static_cast<double>(vec.GetNumeric(row_idx)) / denom;
      return Status::Ok();
    }
    default:
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "spatial distance radius must be numeric, got {}",
                            vec.type().Name());
  }
}

[[nodiscard]] bool PassesLeafBBoxFilter(SpatialPredKind pred,
                                        const BBox2D& build_bbox,
                                        const BBox2D& probe_bbox) noexcept {
  switch (pred) {
    case SpatialPredKind::CONTAINS:
    case SpatialPredKind::COVERS:
      return BBoxContains(build_bbox, probe_bbox);
    case SpatialPredKind::WITHIN:
    case SpatialPredKind::COVERED_BY:
      return BBoxContains(probe_bbox, build_bbox);
    case SpatialPredKind::EQUALS:
      return BBoxEquals(build_bbox, probe_bbox);
    default:
      return true;
  }
}

[[nodiscard]] std::optional<geometry_geos::SpatialRelOp> ToSpatialRelOp(
    SpatialPredKind pred) noexcept {
  using geometry_geos::SpatialRelOp;
  switch (pred) {
    case SpatialPredKind::INTERSECTS:
      return SpatialRelOp::INTERSECTS;
    case SpatialPredKind::CONTAINS:
      return SpatialRelOp::CONTAINS;
    case SpatialPredKind::WITHIN:
      return SpatialRelOp::WITHIN;
    case SpatialPredKind::COVERS:
      return SpatialRelOp::COVERS;
    case SpatialPredKind::COVERED_BY:
      return SpatialRelOp::COVERED_BY;
    case SpatialPredKind::TOUCHES:
      return SpatialRelOp::TOUCHES;
    case SpatialPredKind::CROSSES:
      return SpatialRelOp::CROSSES;
    case SpatialPredKind::OVERLAPS:
      return SpatialRelOp::OVERLAPS;
    case SpatialPredKind::EQUALS:
      return SpatialRelOp::EQUALS;
    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return std::nullopt;
  }
  return std::nullopt;
}

[[nodiscard]] Status MakeGeographicConflictError(
    const GeometryHeader& p_hdr, const SpatialBuildSummary& summary) {
  if (Status st = geometry_ops::CheckGeographicOperand(p_hdr); !st.ok()) {
    return st;
  }
  if (summary.has_non_geo_srid) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "ST_DistanceSphere requires geographic coordinates (SRID 0 or 4326)");
  }
  return Status::Error(
      SqlState::INVALID_PARAMETER_VALUE,
      "Geographic coordinate out of range: longitude must be in "
      "[-180, 180] and latitude in [-90, 90]");
}

[[nodiscard]] Result<bool> EvalExactSpatialPredicate(
    SpatialPredKind pred, std::string_view build_rsg1,
    std::string_view probe_rsg1, double radius,
    geometry_ops::PreparedPairView prep) {
  if (pred == SpatialPredKind::BBOX_OVERLAPS) {
    return geometry_ops::EvalBBoxOverlaps(build_rsg1, probe_rsg1);
  }
  if (pred == SpatialPredKind::DWITHIN) {
    return geometry_ops::EvalDWithin(build_rsg1, probe_rsg1, radius, prep);
  }
  if (pred == SpatialPredKind::DWITHIN_SPHERE) {
    return geometry_ops::EvalDWithinSphere(build_rsg1, probe_rsg1, radius,
                                           prep);
  }
  const auto rel_op = ToSpatialRelOp(pred);
  if (!rel_op.has_value()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpatialJoin: unrecognized SpatialPredKind");
  }
  return geometry_ops::EvalSpatialPredicate(*rel_op, build_rsg1, probe_rsg1,
                                            prep);
}

}  // namespace

// =============================================================================
// SpatialJoinState
// =============================================================================

SpatialJoinState::SpatialJoinState(const ExecContext* ctx,
                                   detail::PipelineTelemetryTable* tel,
                                   const PhysicalPlanNode* node)
    : tracker(MakeOperatorPool(
          ctx,
          (ctx != nullptr) ? ctx->config.work_mem_bytes : kDefaultWorkMemBytes,
          ((ctx != nullptr) ? ctx->config.work_mem_bytes
                            : kDefaultWorkMemBytes) > 0)),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr)
                    ? std::string(ctx->config.effective_spill_dir())
                    : std::string{}) {
  const uint64_t eff_wm =
      std::max<uint64_t>(kMinWorkMemBytes, tracker.WorkMemBytes());
  block_budget_bytes = std::max<uint64_t>(kMinWorkMemBytes / 4, eff_wm / 4);
}

SpatialJoinState::~SpatialJoinState() noexcept {
  Cleanup();
}

void SpatialJoinState::ClearIndex() noexcept {
  str_tree = StrTree{};
  std::vector<uint32_t>().swap(non_empty_row_ids);
  std::vector<uint32_t>().swap(empty_row_ids);
  if (tracked_index_bytes > 0) {
    tracker.Release(tracked_index_bytes);
    tracked_index_bytes = 0;
  }
}

Status SpatialJoinState::BuildIndexForResidentTuples() {
  ClearIndex();

  if (build_tuples == nullptr || build_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  const uint64_t total_rows = build_tuples->RowCount();
  if (total_rows > std::numeric_limits<uint32_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpatialJoinState: resident build block exceeds uint32_t row limit");
  }

  std::vector<StrTreeItem> items;
  items.reserve(static_cast<size_t>(total_rows));
  non_empty_row_ids.reserve(static_cast<size_t>(total_rows));

  for (uint64_t r = 0; r < total_rows; ++r) {
    if (exec_ctx != nullptr && (r % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const uint8_t* ptr = build_tuples->RowPtr(r);
    if (RowLayout::IsNull(ptr, kBuildGeomColIdx)) {
      continue;
    }

    const std::string_view rsg1 =
        build_row_layout.GetStringView(ptr, kBuildGeomColIdx);
    auto hdr_res = geometry_codec::ReadHeader(rsg1);
    if (!hdr_res.ok()) {
      return hdr_res.status();
    }
    const GeometryHeader& hdr = hdr_res.value();
    const uint32_t row_id = static_cast<uint32_t>(r);

    if (hdr.is_empty()) {
      empty_row_ids.push_back(row_id);
    } else if (IsFiniteNonInvertedBBox(hdr.bbox)) {
      items.push_back(StrTreeItem{hdr.bbox, static_cast<uint64_t>(row_id)});
      non_empty_row_ids.push_back(row_id);
    }
  }

  if (!items.empty()) {
    auto tree_res = StrTree::Build(std::move(items), kDefaultNodeCapacity);
    if (!tree_res.ok()) {
      return tree_res.status();
    }
    str_tree = std::move(tree_res).value();
  }

  tracked_index_bytes = str_tree.EstimatedMemoryBytes() +
                        non_empty_row_ids.capacity() * sizeof(uint32_t) +
                        empty_row_ids.capacity() * sizeof(uint32_t);
  if (tracked_index_bytes > 0) {
    tracker.Reserve(tracked_index_bytes);
  }
  return Status::Ok();
}

Status SpatialJoinState::FlushResidentBuildBlock() {
  if (build_tuples == nullptr || build_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  if (!spilled) {
    build_spill_file.Configure(
        spill_dir, "spatial_join_build", SpillCompressionForExec(exec_ctx),
        SpillEngineForExec(exec_ctx), &spill_scratch_pool);
    spilled = true;
  }

  const uint64_t start_off = build_spill_file.CurrentWriteOffset();
  const uint64_t row_count = build_tuples->RowCount();

  for (uint64_t r = 0; r < row_count; ++r) {
    if (exec_ctx != nullptr && (r % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = build_row_layout.SerializeRow(build_tuples->RowPtr(r),
                                                  &spill_rec_buf);
        !st.ok()) {
      return st;
    }
    if (Status st = build_spill_file.AppendRecord(spill_rec_buf); !st.ok()) {
      return st;
    }
  }

  if (Status st = build_spill_file.Flush(); !st.ok()) {
    return st;
  }

  const uint64_t end_off = build_spill_file.CurrentWriteOffset();
  build_blocks.push_back(
      BuildBlockDesc{start_off, end_off, row_count, resident_summary});
  build_tuples->Reset();
  resident_payload_bytes = 0;
  resident_summary = SpatialBuildSummary{};
  ClearIndex();
  return Status::Ok();
}

Status SpatialJoinState::SpillResidentTuplesSplitByBudget(
    uint64_t max_block_bytes) {
  ClearIndex();
  if (build_tuples == nullptr || build_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  if (!spilled) {
    build_spill_file.Configure(
        spill_dir, "spatial_join_build", SpillCompressionForExec(exec_ctx),
        SpillEngineForExec(exec_ctx), &spill_scratch_pool);
    spilled = true;
  }

  const uint64_t row_count = build_tuples->RowCount();
  uint64_t block_start = build_spill_file.CurrentWriteOffset();
  uint64_t block_rows = 0;
  uint64_t block_est_bytes = 0;
  SpatialBuildSummary block_summary{};

  for (uint64_t r = 0; r < row_count; ++r) {
    if (exec_ctx != nullptr && (r % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const uint8_t* ptr = build_tuples->RowPtr(r);
    if (Status st = build_row_layout.SerializeRow(ptr, &spill_rec_buf);
        !st.ok()) {
      return st;
    }
    const uint64_t row_est =
        spill_rec_buf.size() + kSpillRowOverheadEstimateBytes;

    // Guarantee at least one row per block so oversized single rows still make
    // forward progress.
    if (block_rows > 0 && block_est_bytes + row_est > max_block_bytes) {
      if (Status st = build_spill_file.Flush(); !st.ok()) {
        return st;
      }
      const uint64_t block_end = build_spill_file.CurrentWriteOffset();
      build_blocks.push_back(
          BuildBlockDesc{block_start, block_end, block_rows, block_summary});
      block_start = block_end;
      block_rows = 0;
      block_est_bytes = 0;
      block_summary = SpatialBuildSummary{};
    }

    if (!RowLayout::IsNull(ptr, kBuildGeomColIdx)) {
      auto hdr_res = geometry_codec::ReadHeader(
          build_row_layout.GetStringView(ptr, kBuildGeomColIdx));
      if (!hdr_res.ok()) {
        return hdr_res.status();
      }
      block_summary.MergeHeader(hdr_res.value());
    }

    if (Status st = build_spill_file.AppendRecord(spill_rec_buf); !st.ok()) {
      return st;
    }
    ++block_rows;
    block_est_bytes += row_est;
  }

  if (block_rows > 0) {
    if (Status st = build_spill_file.Flush(); !st.ok()) {
      return st;
    }
    const uint64_t block_end = build_spill_file.CurrentWriteOffset();
    build_blocks.push_back(
        BuildBlockDesc{block_start, block_end, block_rows, block_summary});
  }

  build_tuples->Reset();
  resident_payload_bytes = 0;
  resident_summary = SpatialBuildSummary{};
  return Status::Ok();
}

Status SpatialJoinState::LoadSpilledBuildBlock(size_t block_idx) {
  if (block_idx >= build_blocks.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpatialJoinState: build block index out of bounds");
  }

  ClearIndex();
  build_tuples->Reset();
  resident_payload_bytes = 0;

  const BuildBlockDesc& desc = build_blocks[block_idx];
  SpillStream::Reader reader =
      build_spill_file.NewRangeReader(desc.start_offset, desc.end_offset);

  uint64_t loaded = 0;
  while (reader.Valid()) {
    if (exec_ctx != nullptr && (loaded % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    auto row_res = build_tuples->AppendSerializedRow(reader.Payload());
    if (!row_res.ok()) {
      return row_res.status();
    }
    ++loaded;
    reader.Next();
  }
  if (!reader.status().ok()) {
    return reader.status();
  }

  resident_summary = desc.summary;
  return BuildIndexForResidentTuples();
}

void SpatialJoinState::ReportTelemetry() noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  const uint64_t total_disk = build_spill_file.TotalDiskBytes();
  const uint64_t total_uncomp = build_spill_file.TotalUncompressedBytes();
  const uint32_t total_runs = static_cast<uint32_t>(build_blocks.size());

  const uint64_t delta_disk = (total_disk > reported_spilled_bytes)
                                  ? (total_disk - reported_spilled_bytes)
                                  : 0u;
  const uint64_t delta_uncomp =
      (total_uncomp > reported_spilled_uncompressed_bytes)
          ? (total_uncomp - reported_spilled_uncompressed_bytes)
          : 0u;
  const uint32_t delta_runs = (total_runs > reported_spill_runs)
                                  ? (total_runs - reported_spill_runs)
                                  : 0u;

  if (tracker.PeakBytes() > 0 || delta_disk > 0 || delta_runs > 0 ||
      delta_uncomp > 0) {
    telemetry->RecordMemoryStats(plan_node, tracker.PeakBytes(), delta_disk,
                                 delta_runs, delta_uncomp);
    reported_spilled_bytes += delta_disk;
    reported_spilled_uncompressed_bytes += delta_uncomp;
    reported_spill_runs += delta_runs;
  }
}

void SpatialJoinState::Cleanup() noexcept {
  if (closed) {
    return;
  }

  ClearIndex();

  if (build_tuples != nullptr) {
    build_tuples->Reset();
  }
  resident_payload_bytes = 0;

  build_matched.reset();
  build_matched_count = 0;
  if (tracked_matched_bytes > 0) {
    tracker.Release(tracked_matched_bytes);
    tracked_matched_bytes = 0;
  }

  std::vector<std::vector<uint8_t>>().swap(spilled_build_matched);
  if (tracked_spilled_matched_bytes > 0) {
    tracker.Release(tracked_spilled_matched_bytes);
    tracked_spilled_matched_bytes = 0;
  }

  ReportTelemetry();
  build_spill_file.Reset();
  build_blocks.clear();
  std::string().swap(spill_rec_buf);
  closed = true;
}

// =============================================================================
// SpatialJoinBuildSink
// =============================================================================

SpatialJoinBuildSink::SpatialJoinBuildSink(
    std::shared_ptr<SpatialJoinState> state,
    std::unique_ptr<PhysicalExpr> build_geom_expr, const ExecContext* exec_ctx)
    : state_(std::move(state)),
      build_geom_expr_(std::move(build_geom_expr)),
      exec_ctx_(exec_ctx),
      geom_exec_(exec_ctx),
      geom_vec_(LogicalType::Geometry(GeometrySubtype::ANY, 0)) {
  if (state_ == nullptr) {
    return;
  }
  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }
  if (build_geom_expr_ != nullptr) {
    geom_vec_ = Vector(build_geom_expr_->return_type);
    geom_exec_.AddExpression(*build_geom_expr_);
  }

  // Build row layout: `[build_geom (col 0), payload_cols...]`.
  std::vector<LogicalType> row_types;
  row_types.reserve(1u + state_->build_types.size());
  row_types.push_back(build_geom_expr_ != nullptr
                          ? build_geom_expr_->return_type
                          : LogicalType::Geometry(GeometrySubtype::ANY, 0));
  for (const LogicalType& t : state_->build_types) {
    row_types.push_back(t);
  }

  combined_cols_.reserve(row_types.size());
  for (const LogicalType& t : row_types) {
    combined_cols_.emplace_back(t);
  }

  state_->build_row_layout = RowLayout(std::move(row_types));
  state_->build_tuples = std::make_unique<TupleDataCollection>(
      state_->build_row_layout, &state_->tracker);
}

Result<SinkResult> SpatialJoinBuildSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr || build_geom_expr_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpatialJoinBuildSink::Consume called with null state or expr");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  if (Status st = geom_exec_.EvaluateExpression(0, chunk, &geom_vec_);
      !st.ok()) {
    state_->Cleanup();
    return st;
  }

  auto release_refs = [&]() noexcept {
    for (Vector& v : combined_cols_) {
      v.ReleaseSharedRef();
    }
    geom_vec_.ReleaseSharedRef();
  };

  combined_cols_[0].Reference(geom_vec_);
  for (size_t c = 0; c < state_->build_types.size(); ++c) {
    combined_cols_[SpatialJoinState::kBuildPayloadOffset + c].Reference(
        chunk.data(c));
  }

  for (size_t r = 0; r < row_count; ++r) {
    if (exec_ctx_ != nullptr && (r % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        release_refs();
        state_->Cleanup();
        return st;
      }
    }

    if (!geom_vec_.IsNull(r)) {
      auto hdr_res = geometry_codec::ReadHeader(geom_vec_.GetGeometryBytes(r));
      if (!hdr_res.ok()) {
        release_refs();
        state_->Cleanup();
        return hdr_res.status();
      }
      state_->global_summary.MergeHeader(hdr_res.value());
      state_->resident_summary.MergeHeader(hdr_res.value());
    }

    (void)state_->build_tuples->AppendRowFromVectors(combined_cols_, r);
    const uint64_t appended_row = state_->build_tuples->RowCount() - 1u;
    state_->resident_payload_bytes += EstimateCompactRowPayloadBytes(
        state_->build_row_layout, state_->build_tuples->RowPtr(appended_row));

    const uint64_t dyn_wm = state_->tracker.EffectiveWorkMemBytes();
    const uint64_t dyn_block_budget =
        (dyn_wm > 0) ? std::min<uint64_t>(
                           state_->block_budget_bytes,
                           std::max<uint64_t>(kMinWorkMemBytes / 4, dyn_wm / 4))
                     : state_->block_budget_bytes;
    const bool over_payload =
        state_->resident_payload_bytes >= dyn_block_budget;
    const bool over_hard_mem =
        state_->tracker.UsedBytes() >
        std::max<uint64_t>(dyn_block_budget, kSlabOverflowHardFloorBytes);
    const bool pressure_spill =
        state_->tracker.ShouldSpill() &&
        state_->resident_payload_bytes >= (kMinWorkMemBytes / 4);
    if ((over_payload || over_hard_mem || pressure_spill) &&
        state_->build_tuples->RowCount() > 0) {
      if (Status st = state_->FlushResidentBuildBlock(); !st.ok()) {
        release_refs();
        state_->Cleanup();
        return st;
      }
    }
  }

  release_refs();
  return SinkResult::NEED_MORE_INPUT;
}

Status SpatialJoinBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpatialJoinBuildSink::Finalize called with null state");
  }

  const uint64_t dyn_wm = state_->tracker.EffectiveWorkMemBytes();
  const uint64_t eff_wm = std::max<uint64_t>(
      kMinWorkMemBytes, dyn_wm > 0 ? dyn_wm : state_->tracker.WorkMemBytes());

  if (!state_->spilled && state_->build_tuples != nullptr &&
      state_->build_tuples->RowCount() > 0) {
    if (Status st = state_->BuildIndexForResidentTuples(); !st.ok()) {
      state_->Cleanup();
      return st;
    }

    // Post-build budget guard: if `StrTree` overhead itself pushes tracked
    // memory past `eff_wm`, clear the index and spill into bounded blocks.
    if (state_->tracker.UsedBytes() > eff_wm &&
        state_->build_tuples->RowCount() > 1) {
      const uint64_t split_budget =
          std::max<uint64_t>(kMinWorkMemBytes / 4,
                             std::min(state_->block_budget_bytes, eff_wm / 4));
      if (Status st = state_->SpillResidentTuplesSplitByBudget(split_budget);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
  }

  if (state_->spilled) {
    if (state_->build_tuples != nullptr &&
        state_->build_tuples->RowCount() > 0) {
      if (Status st = state_->FlushResidentBuildBlock(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }

    if (state_->build_outer && !state_->build_blocks.empty()) {
      state_->spilled_build_matched.resize(state_->build_blocks.size());
      uint64_t total_bit_bytes = 0;
      for (size_t b = 0; b < state_->build_blocks.size(); ++b) {
        const size_t n_bytes =
            static_cast<size_t>((state_->build_blocks[b].row_count + 7u) / 8u);
        state_->spilled_build_matched[b].assign(n_bytes, 0u);
        total_bit_bytes += state_->spilled_build_matched[b].capacity();
      }
      state_->tracked_spilled_matched_bytes = total_bit_bytes;
      if (total_bit_bytes > 0) {
        state_->tracker.Reserve(total_bit_bytes);
      }
    }
  } else {
    if (state_->build_outer && state_->build_tuples != nullptr &&
        state_->build_tuples->RowCount() > 0) {
      const uint64_t n = state_->build_tuples->RowCount();
      state_->build_matched =
          std::make_unique<std::atomic<uint8_t>[]>(static_cast<size_t>(n));
      for (uint64_t i = 0; i < n; ++i) {
        state_->build_matched[static_cast<size_t>(i)].store(
            0u, std::memory_order_relaxed);
      }
      state_->build_matched_count = n;
      state_->tracked_matched_bytes = n * sizeof(std::atomic<uint8_t>);
      state_->tracker.Reserve(state_->tracked_matched_bytes);
    }
  }

  state_->build_finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

// =============================================================================
// SpatialJoinProbeOp
// =============================================================================

SpatialJoinProbeOp::SpatialJoinProbeOp(
    std::shared_ptr<SpatialJoinState> state,
    std::unique_ptr<PhysicalExpr> probe_geom_expr,
    std::unique_ptr<PhysicalExpr> probe_radius_expr,
    std::unique_ptr<PhysicalExpr> residual_condition,
    const ExecContext* exec_ctx, bool owns_shared_cleanup)
    : state_(std::move(state)),
      probe_geom_expr_(std::move(probe_geom_expr)),
      probe_radius_expr_(std::move(probe_radius_expr)),
      residual_condition_(std::move(residual_condition)),
      exec_ctx_(exec_ctx),
      owns_shared_cleanup_(owns_shared_cleanup),
      probe_exec_(exec_ctx),
      residual_exec_(exec_ctx),
      active_geom_vec_(LogicalType::Geometry(GeometrySubtype::ANY, 0)),
      active_radius_vec_(LogicalType{TypeId::FLOAT8}),
      probe_radius_f8_vec_(LogicalType{TypeId::FLOAT8}),
      eval_out_(LogicalType{TypeId::BOOLEAN}) {
  if (state_ == nullptr) {
    return;
  }

  if (probe_geom_expr_ != nullptr) {
    active_geom_vec_ = Vector(probe_geom_expr_->return_type);
    probe_exec_.AddExpression(*probe_geom_expr_);
  }
  if (probe_radius_expr_ != nullptr) {
    active_radius_vec_ = Vector(probe_radius_expr_->return_type);
    probe_exec_.AddExpression(*probe_radius_expr_);
  }
  if (residual_condition_ != nullptr) {
    residual_exec_.AddExpression(*residual_condition_);
  }

  // Spilled probe buffering layout: `[probe_geom, (probe_radius?), payload...]`.
  std::vector<LogicalType> pbuf_types;
  pbuf_types.reserve((state_->has_radius ? 2u : 1u) +
                     state_->probe_types.size());
  pbuf_types.push_back(probe_geom_expr_ != nullptr
                           ? probe_geom_expr_->return_type
                           : LogicalType::Geometry(GeometrySubtype::ANY, 0));
  if (state_->has_radius) {
    probe_buf_radius_col_ = 1;
    pbuf_types.push_back(LogicalType{TypeId::FLOAT8});
    probe_buf_payload_offset_ = 2;
  } else {
    probe_buf_radius_col_ = 0;
    probe_buf_payload_offset_ = 1;
  }
  for (const LogicalType& t : state_->probe_types) {
    pbuf_types.push_back(t);
  }
  probe_combined_cols_.reserve(pbuf_types.size());
  for (const LogicalType& t : pbuf_types) {
    probe_combined_cols_.emplace_back(t);
  }
  probe_buf_layout_ = RowLayout(std::move(pbuf_types));
}

SpatialJoinProbeOp::~SpatialJoinProbeOp() noexcept {
  Close();
}

std::unique_ptr<PhysicalOperator> SpatialJoinProbeOp::CloneForWorker() const {
  return std::make_unique<SpatialJoinProbeOp>(
      state_, probe_geom_expr_ ? probe_geom_expr_->Clone() : nullptr,
      probe_radius_expr_ ? probe_radius_expr_->Clone() : nullptr,
      residual_condition_ ? residual_condition_->Clone() : nullptr, exec_ctx_,
      /*owns_shared_cleanup=*/false);
}

void SpatialJoinProbeOp::ReleaseSpilledProbeBuffer() noexcept {
  if (probe_buf_ != nullptr) {
    probe_buf_->Reset();
  }
  probe_buf_payload_bytes_ = 0;
  std::vector<uint8_t>().swap(probe_buf_matched_);
  if (tracked_probe_matched_bytes_ > 0 && state_ != nullptr) {
    state_->tracker.Release(tracked_probe_matched_bytes_);
    tracked_probe_matched_bytes_ = 0;
  }
}

void SpatialJoinProbeOp::FlushTelemetry() noexcept {
  if (stats_flushed_ || state_ == nullptr || state_->telemetry == nullptr ||
      state_->plan_node == nullptr) {
    return;
  }
  if (local_nodes_visited_ > 0 || local_bbox_candidates_ > 0 ||
      local_refine_rejected_ > 0 || local_prepared_hits_ > 0) {
    state_->telemetry->AddSpatialJoinStats(
        state_->plan_node, local_nodes_visited_, local_bbox_candidates_,
        local_refine_rejected_, local_prepared_hits_);
  }
  stats_flushed_ = true;
}

void SpatialJoinProbeOp::Close() noexcept {
  active_geom_vec_.ReleaseSharedRef();
  active_radius_vec_.ReleaseSharedRef();
  probe_radius_f8_vec_.ReleaseSharedRef();
  for (Vector& v : probe_combined_cols_) {
    v.ReleaseSharedRef();
  }
  prep_cache_.Clear();
  ReleaseSpilledProbeBuffer();
  probe_buf_.reset();
  FlushTelemetry();
  if (owns_shared_cleanup_ && state_ != nullptr) {
    state_->Cleanup();
  }
}

Status SpatialJoinProbeOp::PrepareProbeCandidates(
    bool probe_is_null, std::string_view probe_rsg1,
    std::optional<double> radius_opt, const SpatialBuildSummary& summary,
    PreparedProbeState* out_state) {
  cand_build_rows_.clear();
  out_state->mode = CandMode::SKIP;
  out_state->rsg1 = probe_rsg1;
  out_state->hdr = GeometryHeader{};
  out_state->radius = 0.0;
  out_state->has_radius = state_->has_radius;

  // Step 1: NULL geometry or NULL radius -> strict SQL NULL (0 matches, no err).
  if (probe_is_null || (state_->has_radius && !radius_opt.has_value())) {
    return Status::Ok();
  }
  if (state_->has_radius) {
    out_state->radius = *radius_opt;
  }

  // Step 2: Validate 40B RSG1 header and short-circuit empty/all-NULL build.
  auto hdr_res = geometry_codec::ReadHeader(probe_rsg1);
  if (!hdr_res.ok()) {
    return hdr_res.status();
  }
  out_state->hdr = hdr_res.value();

  if (!summary.has_non_null_geom || state_->build_tuples == nullptr ||
      state_->build_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  // Step 3: O(1) spatial fault-parity gate.
  const bool srid_conflict =
      (summary.uniform_srid == -1 && out_state->hdr.srid != 0) ||
      (summary.uniform_srid > 0 && out_state->hdr.srid != 0 &&
       summary.uniform_srid != out_state->hdr.srid);
  const bool geo_conflict =
      (state_->pred_kind == SpatialPredKind::DWITHIN_SPHERE) &&
      (!geometry_ops::CheckGeographicOperand(out_state->hdr).ok() ||
       summary.has_non_geo_srid || summary.has_out_of_geo_bounds);
  const bool radius_nan = state_->has_radius && std::isnan(out_state->radius);

  if (srid_conflict || geo_conflict || radius_nan) {
    if (residual_condition_ == nullptr) {
      // Branch A: pure spatial join fails immediately with SQLSTATE 22023.
      if (srid_conflict) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             "Operation on mixed SRID geometries");
      }
      if (geo_conflict) {
        return MakeGeographicConflictError(out_state->hdr, summary);
      }
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "ST_DWithin distance cannot be NaN");
    }

    // Branch B: residual-aware fallback prevents filtered-out rows (e.g.
    // disjoint tenants) from falsely raising 22023 while still raising 22023 on
    // matching conflicting pairs.
    const uint64_t resident_rows = state_->build_tuples->RowCount();
    cand_build_rows_.reserve(static_cast<size_t>(resident_rows));
    for (uint64_t r = 0; r < resident_rows; ++r) {
      cand_build_rows_.push_back(static_cast<uint32_t>(r));
    }
    out_state->mode = CandMode::BRANCH_B_RESIDUAL_FIRST;
    return Status::Ok();
  }

  // Step 4: Fast paths (safe only after parity gate passes).
  if (state_->has_radius && out_state->radius < 0.0) {
    return Status::Ok();
  }
  if (out_state->hdr.is_empty()) {
    if (state_->pred_kind == SpatialPredKind::EQUALS &&
        !state_->empty_row_ids.empty()) {
      cand_build_rows_.assign(state_->empty_row_ids.begin(),
                              state_->empty_row_ids.end());
      out_state->mode = CandMode::EXACT_TRUE;
    }
    return Status::Ok();
  }
  if (state_->has_radius && std::isinf(out_state->radius) &&
      out_state->radius > 0.0) {
    if (!state_->non_empty_row_ids.empty()) {
      cand_build_rows_.assign(state_->non_empty_row_ids.begin(),
                              state_->non_empty_row_ids.end());
      out_state->mode = CandMode::EXACT_TRUE;
    }
    return Status::Ok();
  }

  if (state_->str_tree.empty()) {
    return Status::Ok();
  }

  // Step 5: Compute 1 or 2 query BBoxes and probe the resident STR-Tree.
  std::array<BBox2D, 2> qboxes{};
  size_t box_count = 0;
  bool fallback_all_non_empty = false;

  if (state_->pred_kind == SpatialPredKind::DWITHIN) {
    const std::optional<BBox2D> exp =
        ExpandBBoxEuclidean(out_state->hdr.bbox, out_state->radius);
    if (!exp.has_value()) {
      fallback_all_non_empty = true;
    } else {
      qboxes[0] = *exp;
      box_count = 1;
    }
  } else if (state_->pred_kind == SpatialPredKind::DWITHIN_SPHERE) {
    box_count =
        ExpandBBoxSpherical(out_state->hdr.bbox, out_state->radius, &qboxes);
    if (box_count == 0) {
      fallback_all_non_empty = true;
    }
  } else {
    qboxes[0] = out_state->hdr.bbox;
    box_count = 1;
  }

  if (fallback_all_non_empty) {
    cand_build_rows_.assign(state_->non_empty_row_ids.begin(),
                            state_->non_empty_row_ids.end());
    local_bbox_candidates_ += cand_build_rows_.size();
    out_state->mode = CandMode::STR_TREE_FILTERED;
    return Status::Ok();
  }

  for (size_t b = 0; b < box_count; ++b) {
    uint64_t nodes_this_box = 0;
    state_->str_tree.QueryBBox(
        qboxes[b],
        [&](uint64_t payload_id) {
          cand_build_rows_.push_back(static_cast<uint32_t>(payload_id));
        },
        &nodes_this_box);
    local_nodes_visited_ += nodes_this_box;
  }

  if (box_count == 2 && cand_build_rows_.size() > 1) {
    std::sort(cand_build_rows_.begin(), cand_build_rows_.end());
    cand_build_rows_.erase(
        std::unique(cand_build_rows_.begin(), cand_build_rows_.end()),
        cand_build_rows_.end());
  }

  local_bbox_candidates_ += cand_build_rows_.size();
  if (!cand_build_rows_.empty()) {
    out_state->mode = CandMode::STR_TREE_FILTERED;
  }
  return Status::Ok();
}

Result<bool> SpatialJoinProbeOp::EvalCandidateSpatial(
    uint32_t build_row_idx, const PreparedProbeState& probe,
    bool apply_leaf_bbox_filter) {
  const uint8_t* b_ptr = state_->build_tuples->RowPtr(build_row_idx);
  if (RowLayout::IsNull(b_ptr, SpatialJoinState::kBuildGeomColIdx)) {
    return false;
  }

  const std::string_view build_rsg1 = state_->build_row_layout.GetStringView(
      b_ptr, SpatialJoinState::kBuildGeomColIdx);
  auto b_hdr_res = geometry_codec::ReadHeader(build_rsg1);
  if (!b_hdr_res.ok()) {
    return b_hdr_res.status();
  }
  const GeometryHeader& b_hdr = b_hdr_res.value();

  if (apply_leaf_bbox_filter &&
      !PassesLeafBBoxFilter(state_->pred_kind, b_hdr.bbox, probe.hdr.bbox)) {
    ++local_refine_rejected_;
    return false;
  }

  // When STR-Tree already proved BBox overlap and parity passed, `&&` needs no
  // GEOS call.
  if (state_->pred_kind == SpatialPredKind::BBOX_OVERLAPS &&
      apply_leaf_bbox_filter) {
    return true;
  }

  if (state_->pred_kind == SpatialPredKind::EQUALS) {
    auto eq_res = geometry_ops::EvalSpatialPredicate(
        geometry_geos::SpatialRelOp::EQUALS, build_rsg1, probe.rsg1);
    if (!eq_res.ok()) {
      return eq_res.status();
    }
    if (!eq_res.value() && apply_leaf_bbox_filter) {
      ++local_refine_rejected_;
    }
    return eq_res.value();
  }

  std::shared_ptr<const geometry_geos::PreparedGeometryHandle> prep_handle;
  geometry_ops::PreparedPairView prep_view{};
  const std::string_view build_wkb = geometry_codec::WkbSlice(build_rsg1);
  if (!b_hdr.is_empty() && b_hdr.subtype != GeometrySubtype::POINT &&
      build_wkb.size() >= kPreparedWkbMinBytes) {
    const uint64_t cache_key =
        (static_cast<uint64_t>(current_block_idx_) << 32) |
        static_cast<uint64_t>(build_row_idx);
    bool cache_hit = false;
    auto prep_res = prep_cache_.GetOrPrepare(cache_key, build_wkb, &cache_hit);
    if (!prep_res.ok()) {
      return prep_res.status();
    }
    if (cache_hit) {
      ++local_prepared_hits_;
    }
    prep_handle = std::move(prep_res).value();
    prep_view.prep_a = prep_handle.get();
  }

  auto match_res = EvalExactSpatialPredicate(
      state_->pred_kind, build_rsg1, probe.rsg1, probe.radius, prep_view);
  if (!match_res.ok()) {
    return match_res.status();
  }
  if (!match_res.value() && apply_leaf_bbox_filter) {
    ++local_refine_rejected_;
  }
  return match_res.value();
}

Result<bool> SpatialJoinProbeOp::EvaluateResidualForVectorProbe(
    const DataChunk& probe_chunk, size_t probe_row,
    const uint8_t* build_row_ptr) {
  if (residual_condition_ == nullptr) {
    return true;
  }

  if (!eval_chunk_init_) {
    std::vector<LogicalType> eval_types;
    eval_types.reserve(state_->build_types.size() + state_->probe_types.size());
    if (state_->output_build_first) {
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
    } else {
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
    }
    eval_chunk_.Initialize(eval_types, 1);
    eval_chunk_init_ = true;
  }

  eval_chunk_.Reset();
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), &eval_chunk_, 0, 0);
    CopyChunkRowToChunk(probe_chunk, probe_row, &eval_chunk_, 0,
                        state_->build_types.size());
  } else {
    CopyChunkRowToChunk(probe_chunk, probe_row, &eval_chunk_, 0, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), &eval_chunk_, 0,
        state_->probe_types.size());
  }
  eval_chunk_.SetCardinality(1);

  if (Status st = residual_exec_.EvaluateExpression(0, eval_chunk_, &eval_out_);
      !st.ok()) {
    return st;
  }
  return !eval_out_.IsNull(0) && eval_out_.GetBool(0);
}

Result<bool> SpatialJoinProbeOp::EvaluateResidualForCompactProbe(
    const uint8_t* probe_row_ptr, const uint8_t* build_row_ptr) {
  if (residual_condition_ == nullptr) {
    return true;
  }

  if (!eval_chunk_init_) {
    std::vector<LogicalType> eval_types;
    eval_types.reserve(state_->build_types.size() + state_->probe_types.size());
    if (state_->output_build_first) {
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
    } else {
      eval_types.insert(eval_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
      eval_types.insert(eval_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
    }
    eval_chunk_.Initialize(eval_types, 1);
    eval_chunk_init_ = true;
  }

  eval_chunk_.Reset();
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), &eval_chunk_, 0, 0);
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        &eval_chunk_, 0, state_->build_types.size());
  } else {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        &eval_chunk_, 0, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), &eval_chunk_, 0,
        state_->probe_types.size());
  }
  eval_chunk_.SetCardinality(1);

  if (Status st = residual_exec_.EvaluateExpression(0, eval_chunk_, &eval_out_);
      !st.ok()) {
    return st;
  }
  return !eval_out_.IsNull(0) && eval_out_.GetBool(0);
}

void SpatialJoinProbeOp::EmitMatchedVectorRow(const DataChunk& probe_chunk,
                                              size_t probe_row,
                                              const uint8_t* build_row_ptr,
                                              DataChunk* output,
                                              size_t out_row) const {
  if (state_->join_type == JoinType::SEMI) {
    CopyChunkRowToChunk(probe_chunk, probe_row, output, out_row, 0);
    return;
  }
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), output, out_row, 0);
    CopyChunkRowToChunk(probe_chunk, probe_row, output, out_row,
                        state_->build_types.size());
  } else {
    CopyChunkRowToChunk(probe_chunk, probe_row, output, out_row, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), output, out_row,
        state_->probe_types.size());
  }
}

void SpatialJoinProbeOp::EmitUnmatchedVectorProbeRow(
    const DataChunk& probe_chunk, size_t probe_row, DataChunk* output,
    size_t out_row) const {
  if (state_->join_type == JoinType::ANTI) {
    CopyChunkRowToChunk(probe_chunk, probe_row, output, out_row, 0);
    return;
  }
  if (state_->output_build_first) {
    WriteNullColumns(output, 0, state_->build_types.size(), out_row);
    CopyChunkRowToChunk(probe_chunk, probe_row, output, out_row,
                        state_->build_types.size());
  } else {
    CopyChunkRowToChunk(probe_chunk, probe_row, output, out_row, 0);
    WriteNullColumns(output, state_->probe_types.size(),
                     state_->build_types.size(), out_row);
  }
}

void SpatialJoinProbeOp::EmitMatchedCompactRow(const uint8_t* probe_row_ptr,
                                               const uint8_t* build_row_ptr,
                                               DataChunk* output,
                                               size_t out_row) const {
  if (state_->join_type == JoinType::SEMI) {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    return;
  }
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), output, out_row, 0);
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, state_->build_types.size());
  } else {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), output, out_row,
        state_->probe_types.size());
  }
}

void SpatialJoinProbeOp::EmitUnmatchedCompactProbeRow(
    const uint8_t* probe_row_ptr, DataChunk* output, size_t out_row) const {
  if (state_->join_type == JoinType::ANTI) {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    return;
  }
  if (state_->output_build_first) {
    WriteNullColumns(output, 0, state_->build_types.size(), out_row);
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, state_->build_types.size());
  } else {
    probe_buf_layout_.WriteCompactRowToChunkAt(
        probe_row_ptr, probe_buf_payload_offset_, state_->probe_types.size(),
        output, out_row, 0);
    WriteNullColumns(output, state_->probe_types.size(),
                     state_->build_types.size(), out_row);
  }
}

void SpatialJoinProbeOp::EmitUnmatchedBuildRow(const uint8_t* build_row_ptr,
                                               DataChunk* output,
                                               size_t out_row) const {
  if (state_->output_build_first) {
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), output, out_row, 0);
    WriteNullColumns(output, state_->build_types.size(),
                     state_->probe_types.size(), out_row);
  } else {
    WriteNullColumns(output, 0, state_->probe_types.size(), out_row);
    state_->build_row_layout.WriteCompactRowToChunkAt(
        build_row_ptr, SpatialJoinState::kBuildPayloadOffset,
        state_->build_types.size(), output, out_row,
        state_->probe_types.size());
  }
}

Result<OperatorResult> SpatialJoinProbeOp::ExecuteInMemory(
    const DataChunk& input, DataChunk* output) {
  const size_t n_rows = input.size();
  if (n_rows == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  current_block_idx_ = 0;

  if (!active_chunk_ready_) {
    if (Status st = probe_exec_.EvaluateExpression(0, input, &active_geom_vec_);
        !st.ok()) {
      return st;
    }
    if (state_->has_radius) {
      if (Status st =
              probe_exec_.EvaluateExpression(1, input, &active_radius_vec_);
          !st.ok()) {
        active_geom_vec_.ReleaseSharedRef();
        return st;
      }
    }
    active_chunk_ready_ = true;
    active_probe_row_ = 0;
    active_cand_idx_ = 0;
    active_cands_collected_ = false;
    active_probe_matched_ = false;
    cand_build_rows_.clear();
  }

  size_t out_row = 0;
  size_t cancel_ticks = 0;
  const bool is_semi = (state_->join_type == JoinType::SEMI);
  const bool is_anti = (state_->join_type == JoinType::ANTI);

  while (active_probe_row_ < n_rows) {
    if (exec_ctx_ != nullptr && (++cancel_ticks % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (!active_cands_collected_) {
      const bool p_null = active_geom_vec_.IsNull(active_probe_row_);
      const std::string_view p_rsg1 =
          p_null ? std::string_view{}
                 : active_geom_vec_.GetGeometryBytes(active_probe_row_);
      std::optional<double> rad_opt;
      if (state_->has_radius) {
        if (Status st = ExtractRadiusFromVector(active_radius_vec_,
                                                active_probe_row_, &rad_opt);
            !st.ok()) {
          return st;
        }
      }
      if (Status st = PrepareProbeCandidates(p_null, p_rsg1, rad_opt,
                                             state_->resident_summary,
                                             &active_probe_state_);
          !st.ok()) {
        return st;
      }
      active_cands_collected_ = true;
      active_cand_idx_ = 0;
    }

    while (active_cand_idx_ < cand_build_rows_.size()) {
      if (exec_ctx_ != nullptr && (++cancel_ticks % kCancelCheckStride) == 0) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (out_row >= kStandardVectorSize) {
        output->SetCardinality(out_row);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }

      const uint32_t b_row_id = cand_build_rows_[active_cand_idx_++];
      const uint8_t* b_ptr = state_->build_tuples->RowPtr(b_row_id);

      if (active_probe_state_.mode == CandMode::BRANCH_B_RESIDUAL_FIRST) {
        auto res_ok =
            EvaluateResidualForVectorProbe(input, active_probe_row_, b_ptr);
        if (!res_ok.ok()) {
          return res_ok.status();
        }
        if (!res_ok.value()) {
          continue;
        }
        auto sp_ok = EvalCandidateSpatial(b_row_id, active_probe_state_,
                                          /*apply_leaf_bbox_filter=*/false);
        if (!sp_ok.ok()) {
          return sp_ok.status();
        }
        if (!sp_ok.value()) {
          continue;
        }
      } else {
        if (active_probe_state_.mode == CandMode::STR_TREE_FILTERED) {
          auto sp_ok = EvalCandidateSpatial(b_row_id, active_probe_state_,
                                            /*apply_leaf_bbox_filter=*/true);
          if (!sp_ok.ok()) {
            return sp_ok.status();
          }
          if (!sp_ok.value()) {
            continue;
          }
        }
        auto res_ok =
            EvaluateResidualForVectorProbe(input, active_probe_row_, b_ptr);
        if (!res_ok.ok()) {
          return res_ok.status();
        }
        if (!res_ok.value()) {
          continue;
        }
      }

      active_probe_matched_ = true;
      if (state_->build_outer && b_row_id < state_->build_matched_count) {
        state_->build_matched[b_row_id].store(1u, std::memory_order_relaxed);
      }

      if (is_anti) {
        active_cand_idx_ = cand_build_rows_.size();
        break;
      }

      EmitMatchedVectorRow(input, active_probe_row_, b_ptr, output, out_row++);

      if (is_semi) {
        active_cand_idx_ = cand_build_rows_.size();
        break;
      }
    }

    if (!active_probe_matched_ && (state_->probe_outer || is_anti)) {
      if (out_row >= kStandardVectorSize) {
        output->SetCardinality(out_row);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      EmitUnmatchedVectorProbeRow(input, active_probe_row_, output, out_row++);
    }

    ++active_probe_row_;
    active_cand_idx_ = 0;
    active_cands_collected_ = false;
    active_probe_matched_ = false;
  }

  active_geom_vec_.ReleaseSharedRef();
  active_radius_vec_.ReleaseSharedRef();
  active_chunk_ready_ = false;
  output->SetCardinality(out_row);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> SpatialJoinProbeOp::ExecuteSpilledProbeBatch(
    DataChunk* output) {
  if (probe_buf_ == nullptr || probe_buf_->RowCount() == 0) {
    spill_probe_phase_ = SpillProbePhase::BUFFERING;
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  const uint64_t n_probes = probe_buf_->RowCount();
  const bool is_semi = (state_->join_type == JoinType::SEMI);
  const bool is_anti = (state_->join_type == JoinType::ANTI);
  const bool track_probe_match = (state_->probe_outer || is_semi || is_anti);

  size_t out_row = 0;
  size_t cancel_ticks = 0;

  while (true) {
    if (spill_probe_phase_ == SpillProbePhase::PROBING_BLOCKS) {
      if (spill_block_idx_ >= state_->build_blocks.size()) {
        state_->ClearIndex();
        state_->build_tuples->Reset();
        spill_block_loaded_ = false;

        if (state_->probe_outer || is_anti) {
          spill_probe_phase_ = SpillProbePhase::EMITTING_UNMATCHED_PROBES;
          spill_probe_row_ = 0;
          continue;
        }

        ReleaseSpilledProbeBuffer();
        spill_probe_phase_ = SpillProbePhase::BUFFERING;
        output->SetCardinality(out_row);
        return OperatorResult::NEED_MORE_INPUT;
      }

      if (!spill_block_loaded_) {
        if (Status st = state_->LoadSpilledBuildBlock(spill_block_idx_);
            !st.ok()) {
          return st;
        }
        current_block_idx_ = static_cast<uint32_t>(spill_block_idx_);
        spill_block_loaded_ = true;
        spill_probe_row_ = 0;
        spill_cand_idx_ = 0;
        spill_cands_collected_ = false;
        cand_build_rows_.clear();
      }

      // Use `global_summary` in pure Branch A so `SEMI`/`ANTI` rows matching
      // block 0 still detect conflicts in later blocks; use `resident_summary`
      // with residual conditions so homogeneous blocks retain STR-Tree pruning.
      const SpatialBuildSummary& active_summary =
          (residual_condition_ == nullptr) ? state_->global_summary
                                           : state_->resident_summary;

      while (spill_probe_row_ < n_probes) {
        if (exec_ctx_ != nullptr &&
            (++cancel_ticks % kCancelCheckStride) == 0) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        if ((is_semi || is_anti) &&
            probe_buf_matched_[static_cast<size_t>(spill_probe_row_)] != 0u) {
          ++spill_probe_row_;
          spill_cand_idx_ = 0;
          spill_cands_collected_ = false;
          continue;
        }

        const uint8_t* p_ptr = probe_buf_->RowPtr(spill_probe_row_);
        if (!spill_cands_collected_) {
          const bool p_null = RowLayout::IsNull(p_ptr, 0);
          const std::string_view p_rsg1 =
              p_null ? std::string_view{}
                     : probe_buf_layout_.GetStringView(p_ptr, 0);
          std::optional<double> rad_opt;
          if (state_->has_radius &&
              !RowLayout::IsNull(p_ptr, probe_buf_radius_col_)) {
            rad_opt = probe_buf_layout_.GetFloat8(p_ptr, probe_buf_radius_col_);
          }
          if (Status st = PrepareProbeCandidates(
                  p_null, p_rsg1, rad_opt, active_summary, &spill_probe_state_);
              !st.ok()) {
            return st;
          }
          spill_cands_collected_ = true;
          spill_cand_idx_ = 0;
        }

        while (spill_cand_idx_ < cand_build_rows_.size()) {
          if (exec_ctx_ != nullptr &&
              (++cancel_ticks % kCancelCheckStride) == 0) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          if (out_row >= kStandardVectorSize) {
            output->SetCardinality(out_row);
            return OperatorResult::HAVE_MORE_OUTPUT;
          }

          const uint32_t b_row_id = cand_build_rows_[spill_cand_idx_++];
          const uint8_t* b_ptr = state_->build_tuples->RowPtr(b_row_id);

          if (spill_probe_state_.mode == CandMode::BRANCH_B_RESIDUAL_FIRST) {
            auto res_ok = EvaluateResidualForCompactProbe(p_ptr, b_ptr);
            if (!res_ok.ok()) {
              return res_ok.status();
            }
            if (!res_ok.value()) {
              continue;
            }
            auto sp_ok = EvalCandidateSpatial(b_row_id, spill_probe_state_,
                                              /*apply_leaf_bbox_filter=*/false);
            if (!sp_ok.ok()) {
              return sp_ok.status();
            }
            if (!sp_ok.value()) {
              continue;
            }
          } else {
            if (spill_probe_state_.mode == CandMode::STR_TREE_FILTERED) {
              auto sp_ok =
                  EvalCandidateSpatial(b_row_id, spill_probe_state_,
                                       /*apply_leaf_bbox_filter=*/true);
              if (!sp_ok.ok()) {
                return sp_ok.status();
              }
              if (!sp_ok.value()) {
                continue;
              }
            }
            auto res_ok = EvaluateResidualForCompactProbe(p_ptr, b_ptr);
            if (!res_ok.ok()) {
              return res_ok.status();
            }
            if (!res_ok.value()) {
              continue;
            }
          }

          if (track_probe_match) {
            probe_buf_matched_[static_cast<size_t>(spill_probe_row_)] = 1u;
          }
          if (state_->build_outer &&
              spill_block_idx_ < state_->spilled_build_matched.size()) {
            SetBit(state_->spilled_build_matched[spill_block_idx_], b_row_id);
          }

          if (is_anti) {
            spill_cand_idx_ = cand_build_rows_.size();
            break;
          }

          EmitMatchedCompactRow(p_ptr, b_ptr, output, out_row++);

          if (is_semi) {
            spill_cand_idx_ = cand_build_rows_.size();
            break;
          }
        }

        ++spill_probe_row_;
        spill_cand_idx_ = 0;
        spill_cands_collected_ = false;
      }

      ++spill_block_idx_;
      spill_block_loaded_ = false;
      continue;
    }

    if (spill_probe_phase_ == SpillProbePhase::EMITTING_UNMATCHED_PROBES) {
      while (spill_probe_row_ < n_probes) {
        if (out_row >= kStandardVectorSize) {
          output->SetCardinality(out_row);
          return OperatorResult::HAVE_MORE_OUTPUT;
        }
        if (probe_buf_matched_[static_cast<size_t>(spill_probe_row_)] == 0u) {
          EmitUnmatchedCompactProbeRow(probe_buf_->RowPtr(spill_probe_row_),
                                       output, out_row++);
        }
        ++spill_probe_row_;
      }

      ReleaseSpilledProbeBuffer();
      spill_probe_phase_ = SpillProbePhase::BUFFERING;
      output->SetCardinality(out_row);
      return OperatorResult::NEED_MORE_INPUT;
    }

    break;
  }

  output->SetCardinality(out_row);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> SpatialJoinProbeOp::Execute(const DataChunk& input,
                                                   DataChunk* output) {
  if (state_ == nullptr || output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SpatialJoinProbeOp::Execute called with null state");
  }

  output->Reset();

  if (!state_->spilled) {
    return ExecuteInMemory(input, output);
  }

  if (spill_probe_phase_ != SpillProbePhase::BUFFERING) {
    return ExecuteSpilledProbeBatch(output);
  }

  const size_t n_rows = input.size();
  if (n_rows == 0) {
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (probe_buf_ == nullptr) {
    probe_buf_ = std::make_unique<TupleDataCollection>(probe_buf_layout_,
                                                       &state_->tracker);
  }

  if (Status st = probe_exec_.EvaluateExpression(0, input, &active_geom_vec_);
      !st.ok()) {
    return st;
  }
  if (state_->has_radius) {
    if (Status st =
            probe_exec_.EvaluateExpression(1, input, &active_radius_vec_);
        !st.ok()) {
      active_geom_vec_.ReleaseSharedRef();
      return st;
    }
    probe_radius_f8_vec_.Reset(n_rows);
    for (size_t r = 0; r < n_rows; ++r) {
      std::optional<double> rad_opt;
      if (Status st = ExtractRadiusFromVector(active_radius_vec_, r, &rad_opt);
          !st.ok()) {
        active_geom_vec_.ReleaseSharedRef();
        active_radius_vec_.ReleaseSharedRef();
        return st;
      }
      if (rad_opt.has_value()) {
        probe_radius_f8_vec_.SetFloat8(r, *rad_opt);
      } else {
        probe_radius_f8_vec_.SetNull(r);
      }
    }
  }

  probe_combined_cols_[0].Reference(active_geom_vec_);
  if (state_->has_radius) {
    probe_combined_cols_[probe_buf_radius_col_].Reference(probe_radius_f8_vec_);
  }
  for (size_t c = 0; c < state_->probe_types.size(); ++c) {
    probe_combined_cols_[probe_buf_payload_offset_ + c].Reference(
        input.data(c));
  }

  for (size_t r = 0; r < n_rows; ++r) {
    (void)probe_buf_->AppendRowFromVectors(probe_combined_cols_, r);
    const uint64_t appended_row = probe_buf_->RowCount() - 1u;
    probe_buf_payload_bytes_ += EstimateCompactRowPayloadBytes(
        probe_buf_layout_, probe_buf_->RowPtr(appended_row));
  }

  for (Vector& v : probe_combined_cols_) {
    v.ReleaseSharedRef();
  }
  active_geom_vec_.ReleaseSharedRef();
  active_radius_vec_.ReleaseSharedRef();

  const bool track_probe_match =
      (state_->probe_outer || state_->join_type == JoinType::SEMI ||
       state_->join_type == JoinType::ANTI);
  if (track_probe_match) {
    const size_t needed = static_cast<size_t>(probe_buf_->RowCount());
    const uint64_t prev_cap = tracked_probe_matched_bytes_;
    probe_buf_matched_.resize(needed, 0u);
    const uint64_t new_cap = probe_buf_matched_.capacity();
    if (new_cap > prev_cap) {
      state_->tracker.Reserve(new_cap - prev_cap);
      tracked_probe_matched_bytes_ = new_cap;
    }
  }

  const uint64_t dyn_wm = state_->tracker.EffectiveWorkMemBytes();
  const uint64_t dyn_block_budget =
      (dyn_wm > 0) ? std::min<uint64_t>(
                         state_->block_budget_bytes,
                         std::max<uint64_t>(kMinWorkMemBytes / 4, dyn_wm / 4))
                   : state_->block_budget_bytes;
  if (probe_buf_payload_bytes_ >= dyn_block_budget ||
      probe_buf_->ResidentBytes() >
          std::max<uint64_t>(dyn_block_budget, kSlabOverflowHardFloorBytes)) {
    spill_probe_phase_ = SpillProbePhase::PROBING_BLOCKS;
    spill_block_idx_ = 0;
    spill_probe_row_ = 0;
    spill_cand_idx_ = 0;
    spill_cands_collected_ = false;
    spill_block_loaded_ = false;
    return ExecuteSpilledProbeBatch(output);
  }

  output->SetCardinality(0);
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> SpatialJoinProbeOp::Drain(DataChunk* output) {
  if (state_ == nullptr || output == nullptr) {
    return OperatorResult::FINISHED;
  }

  output->Reset();

  if (!state_->spilled) {
    if (!state_->build_outer || state_->build_tuples == nullptr) {
      output->SetCardinality(0);
      return OperatorResult::FINISHED;
    }

    const uint64_t total_build = state_->build_tuples->RowCount();
    size_t out_row = 0;
    while (in_mem_drain_cursor_ < total_build &&
           out_row < kStandardVectorSize) {
      const uint64_t b = in_mem_drain_cursor_++;
      const bool matched = (b < state_->build_matched_count &&
                            state_->build_matched[static_cast<size_t>(b)].load(
                                std::memory_order_relaxed) != 0u);
      if (!matched) {
        EmitUnmatchedBuildRow(state_->build_tuples->RowPtr(b), output,
                              out_row++);
      }
    }

    output->SetCardinality(out_row);
    return (in_mem_drain_cursor_ < total_build)
               ? OperatorResult::HAVE_MORE_OUTPUT
               : OperatorResult::FINISHED;
  }

  // Spilled Drain Phase 1: flush any final partial buffered probe batch.
  if (!spill_drain_flushed_buf_) {
    if (probe_buf_ != nullptr && probe_buf_->RowCount() > 0) {
      if (spill_probe_phase_ == SpillProbePhase::BUFFERING) {
        spill_probe_phase_ = SpillProbePhase::PROBING_BLOCKS;
        spill_block_idx_ = 0;
        spill_probe_row_ = 0;
        spill_cand_idx_ = 0;
        spill_cands_collected_ = false;
        spill_block_loaded_ = false;
      }
      auto res = ExecuteSpilledProbeBatch(output);
      if (!res.ok()) {
        return res.status();
      }
      if (res.value() == OperatorResult::HAVE_MORE_OUTPUT) {
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      spill_drain_flushed_buf_ = true;
      if (output->size() > 0) {
        return state_->build_outer ? OperatorResult::HAVE_MORE_OUTPUT
                                   : OperatorResult::FINISHED;
      }
    } else {
      spill_drain_flushed_buf_ = true;
    }
  }

  // Spilled Drain Phase 2: emit unmatched build rows (`LEFT`/`FULL`).
  if (!state_->build_outer) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  size_t out_row = 0;
  while (spill_drain_block_idx_ < state_->build_blocks.size()) {
    if (!spill_drain_block_loaded_) {
      state_->ClearIndex();
      state_->build_tuples->Reset();
      const auto& desc = state_->build_blocks[spill_drain_block_idx_];
      SpillStream::Reader reader = state_->build_spill_file.NewRangeReader(
          desc.start_offset, desc.end_offset);
      uint64_t loaded = 0;
      while (reader.Valid()) {
        if (exec_ctx_ != nullptr && (loaded % kCancelCheckStride) == 0) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        auto row_res =
            state_->build_tuples->AppendSerializedRow(reader.Payload());
        if (!row_res.ok()) {
          return row_res.status();
        }
        ++loaded;
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
      spill_drain_block_loaded_ = true;
      spill_drain_row_idx_ = 0;
    }

    const uint64_t block_rows = state_->build_tuples->RowCount();
    const auto& matched_bits =
        state_->spilled_build_matched[spill_drain_block_idx_];

    while (spill_drain_row_idx_ < block_rows) {
      if (out_row >= kStandardVectorSize) {
        output->SetCardinality(out_row);
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      const uint64_t r = spill_drain_row_idx_++;
      if (!TestBit(matched_bits, r)) {
        EmitUnmatchedBuildRow(state_->build_tuples->RowPtr(r), output,
                              out_row++);
      }
    }

    ++spill_drain_block_idx_;
    spill_drain_block_loaded_ = false;
    state_->build_tuples->Reset();
  }

  output->SetCardinality(out_row);
  return OperatorResult::FINISHED;
}

}  // namespace rocksql
