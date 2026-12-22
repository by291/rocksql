// =============================================================================
// execution/operators/spatial_index_scan.cpp — MVCC STR-Tree Spatial Index Scan
// =============================================================================
//
// Implements `PhysicalSpatialIndexScan`:
//   1. Prepares table prefix / historical `TRUNCATE` check and acquires a
//      `SERIALIZABLE` SSI prefix lock via `SidecarScanHelper`.
//   2. Evaluates one-shot scalar query geometry and DWithin radius expressions,
//      deferring `NaN` radii and invalid geographic query coordinates to
//      `ExecuteExactFallback` (preserving empty-table / all-NULL / NULL-radius
//      `SQLSTATE 22023` parity).
//   3. Performs bounded `SpatialIndexManager::WaitForVisibleTs` catch-up and
//      captures a lock-free `SpatialSearchSnapshot`.
//   4. Builds an O(W) Read-Your-Own-Writes overlay over uncommitted table
//      writes (falling back cleanly if writes exceed `kMaxRyowOverlayEntries`).
//   5. Runs the strict `(snapshot + RYOW)` SRID & geographic bounds parity gate
//      against every active query geometry before trusting index pruning.
//   6. Dispatches Mode 1 (`PREDICATE_FILTER` DNF compilation + antimeridian
//      2-box expansion + leaf tightness filters + batched MVCC/Refine or
//      zero-column `COUNT(*)` fast path) or Mode 2 (`KNN_TOPK` Best-First
//      Euclidean/Spherical cursor merged with Delta + RYOW + window clip +
//      `PreparedGeometryHandle` reranking + `NULLS LAST` / `EMPTY` fallback).
// =============================================================================

#include "execution/operators/spatial_index_scan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_ops.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"
#include "execution/operators/sidecar_scan_helper.hpp"
#include "execution/perf_profiler.hpp"
#include "execution/pipeline.hpp"
#include "spatial_index/spatial_delta_store.hpp"
#include "spatial_index/spatial_index.hpp"
#include "spatial_index/spatial_index_manager.hpp"
#include "spatial_index/spatial_segment.hpp"
#include "txn/txn.hpp"

namespace rocksql {

struct SpatialScanExecutionAccess {
  static Status RunPredicateFilter(
      PhysicalSpatialIndexScan& op, const sidecar_scan::SidecarTablePrefix& pfx,
      const SpatialSearchSnapshot& snapshot,
      const std::vector<SpatialDeltaLiveEntry>& ryow_live,
      const SpatialDeltaPkSet& ryow_superseded, bool ryow_has_empty,
      int32_t combined_uniform_srid, const BBox2D& combined_extent,
      RocksPerfAccum* perf);

  static Status RunKnnTopK(PhysicalSpatialIndexScan& op,
                           const sidecar_scan::SidecarTablePrefix& pfx,
                           const SpatialSearchSnapshot& snapshot,
                           const std::vector<SpatialDeltaLiveEntry>& ryow_live,
                           const SpatialDeltaPkSet& ryow_superseded,
                           bool ryow_has_empty, int32_t combined_uniform_srid,
                           const BBox2D& combined_extent,
                           std::string_view knn_query_rsg1,
                           const GeometryHeader& knn_query_hdr,
                           RocksPerfAccum* perf);
};

namespace {

constexpr size_t kPredicateVerifyBatchSize = 1024;
constexpr size_t kMaxRyowOverlayEntries = 65536;
constexpr size_t kMaxAdaptiveKnnBatchSize = 4096;

// RAII guard syncing a stack `RocksPerfAccum` back into `PhysicalSpatialIndexScan`
// fields even when `ExecuteSearch()` exits early on error or cancellation.
struct PerfAccumSyncGuard {
  RocksPerfAccum* accum = nullptr;
  double* dst_io_ms = nullptr;
  uint64_t* dst_mg_calls = nullptr;
  uint64_t* dst_mg_keys = nullptr;
  uint64_t* dst_hits = nullptr;
  uint64_t* dst_misses = nullptr;
  uint64_t* dst_bytes = nullptr;

  ~PerfAccumSyncGuard() noexcept {
    if (accum == nullptr || dst_io_ms == nullptr) {
      return;
    }
    *dst_io_ms += accum->io_wait_ms;
    *dst_mg_calls += accum->multiget_calls;
    *dst_mg_keys += accum->multiget_keys;
    *dst_hits += accum->block_cache_hits;
    *dst_misses += accum->block_cache_misses;
    *dst_bytes += accum->storage_bytes_read;
    accum->Reset();
  }
};

// Converts a numeric radius `Value` (`FLOAT8`/`INT4`/`INT8`/`NUMERIC`) to
// `double`, returning `std::nullopt` for `SQL NULL`.
[[nodiscard]] Result<std::optional<double>> ValueToRadiusDouble(
    const Value& v) {
  if (v.IsNull()) {
    return std::optional<double>{std::nullopt};
  }
  switch (v.Type().id) {
    case TypeId::FLOAT8:
      return std::optional<double>{v.GetFloat8()};
    case TypeId::INT4:
      return std::optional<double>{static_cast<double>(v.GetInt4())};
    case TypeId::INT8:
      return std::optional<double>{static_cast<double>(v.GetInt8())};
    case TypeId::NUMERIC: {
      const double scale = std::pow(10.0, static_cast<double>(v.Type().scale));
      return std::optional<double>{static_cast<double>(v.GetNumeric()) / scale};
    }
    default:
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "spatial distance radius must be numeric, got {}",
                            v.Type().Name());
  }
}

[[nodiscard]] inline bool IsValidFiniteExtent(const BBox2D& b) noexcept {
  return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
         std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
         b.min_x <= b.max_x && b.min_y <= b.max_y;
}

[[nodiscard]] inline bool IsWithinGeographicExtent(const BBox2D& b) noexcept {
  return b.min_x >= -180.0 && b.max_x <= 180.0 && b.min_y >= -90.0 &&
         b.max_y <= 90.0;
}

struct EvaluatedAtom {
  SpatialPredKind kind = SpatialPredKind::BBOX_OVERLAPS;
  bool query_is_null = false;
  std::string query_rsg1;
  GeometryHeader query_hdr{};
  bool has_radius = false;
  std::optional<double> radius;

  // An atom is active iff none of its scalar inputs (`query_geom`, or `radius`
  // for `DWITHIN`/`DWITHIN_SPHERE`) evaluated to `SQL NULL`. Strict SQL spatial
  // functions return `NULL` immediately on `NULL` args without checking SRIDs
  // or geographic bounds.
  [[nodiscard]] bool IsActive() const noexcept {
    return !query_is_null && (!has_radius || radius.has_value());
  }
};

// Evaluates one `SpatialPredicateAtom` once and checks whether its operands
// require exact fallback under the No-Eager-Fault rule (`NaN` radius or invalid
// geographic query on active `DWITHIN_SPHERE`).
[[nodiscard]] Status EvaluateSingleAtom(const SpatialPredicateAtom& atom,
                                        const ExecContext* exec_ctx,
                                        EvaluatedAtom* out,
                                        bool* need_fallback) {
  out->kind = atom.kind;
  out->query_is_null = false;
  out->query_rsg1.clear();
  out->has_radius = (atom.kind == SpatialPredKind::DWITHIN ||
                     atom.kind == SpatialPredKind::DWITHIN_SPHERE);
  out->radius.reset();

  if (atom.query_geom_expr == nullptr) {
    *need_fallback = true;
    return Status::Ok();
  }

  auto q_res = sidecar_scan::EvalScalarOnce(*atom.query_geom_expr, exec_ctx);
  if (!q_res.ok()) {
    return q_res.status();
  }
  const Value& qval = q_res.value();
  if (qval.IsNull()) {
    out->query_is_null = true;
  } else {
    if (qval.Type().id != TypeId::GEOMETRY) {
      return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                            "spatial query operand must be GEOMETRY, got {}",
                            qval.Type().Name());
    }
    out->query_rsg1 = qval.GetGeometryBytes();
    auto hdr_res = geometry_codec::ReadHeader(out->query_rsg1);
    if (!hdr_res.ok()) {
      return hdr_res.status();
    }
    out->query_hdr = hdr_res.value();
  }

  if (out->has_radius) {
    if (atom.radius_expr == nullptr) {
      *need_fallback = true;
      return Status::Ok();
    }
    auto r_res = sidecar_scan::EvalScalarOnce(*atom.radius_expr, exec_ctx);
    if (!r_res.ok()) {
      return r_res.status();
    }
    auto d_res = ValueToRadiusDouble(r_res.value());
    if (!d_res.ok()) {
      return d_res.status();
    }
    out->radius = d_res.value();
  }

  if (out->IsActive()) {
    if (out->has_radius && std::isnan(*out->radius)) {
      *need_fallback = true;
    }
    if (out->kind == SpatialPredKind::DWITHIN_SPHERE &&
        !geometry_ops::CheckGeographicOperand(out->query_hdr).ok()) {
      *need_fallback = true;
    }
  }

  return Status::Ok();
}

// Verifies Checks A & B against table-wide `(combined_uniform_srid,
// combined_extent)` for one evaluated atom.
[[nodiscard]] bool PassesParityGateForAtom(const EvaluatedAtom& atom,
                                           int32_t combined_uniform_srid,
                                           const BBox2D& combined_extent) {
  if (!atom.IsActive()) {
    return true;
  }

  // Check A: SRID compatibility (even for EMPTY query geometries).
  if (atom.query_hdr.srid != 0 &&
      (combined_uniform_srid == -1 ||
       (combined_uniform_srid != 0 &&
        combined_uniform_srid != atom.query_hdr.srid))) {
    return false;
  }

  // Check B: geographic SRID and [-180,180] x [-90,90] bounds for
  // `DWITHIN_SPHERE`.
  if (atom.kind == SpatialPredKind::DWITHIN_SPHERE) {
    if (combined_uniform_srid != 0 && combined_uniform_srid != 4326) {
      return false;
    }
    if (IsValidFiniteExtent(combined_extent) &&
        !IsWithinGeographicExtent(combined_extent)) {
      return false;
    }
  }

  return true;
}

enum class LeafTightnessKind : uint8_t {
  ITEM_CONTAINS_QUERY = 0,  // ST_Contains / ST_Covers(col, q)
  QUERY_CONTAINS_ITEM = 1,  // ST_Within / ST_CoveredBy(col, q)
  BBOX_EQUALS = 2,          // ST_Equals(col, q)
};

struct LeafTightnessCheck {
  LeafTightnessKind kind = LeafTightnessKind::ITEM_CONTAINS_QUERY;
  BBox2D query_bbox{};
};

struct AtomBoxFilter {
  std::vector<BBox2D>
      boxes;  // 1 box, or 2 boxes for antimeridian DWITHIN_SPHERE
};

struct CompiledBranch {
  std::vector<BBox2D> driver_boxes;
  std::vector<AtomBoxFilter> atom_filters;
  std::vector<LeafTightnessCheck> tightness;
};

[[nodiscard]] inline bool MatchesTightness(
    const BBox2D& item_bbox,
    std::span<const LeafTightnessCheck> checks) noexcept {
  for (const LeafTightnessCheck& chk : checks) {
    switch (chk.kind) {
      case LeafTightnessKind::ITEM_CONTAINS_QUERY:
        if (!BBoxContains(item_bbox, chk.query_bbox)) {
          return false;
        }
        break;
      case LeafTightnessKind::QUERY_CONTAINS_ITEM:
        if (!BBoxContains(chk.query_bbox, item_bbox)) {
          return false;
        }
        break;
      case LeafTightnessKind::BBOX_EQUALS:
        if (!BBoxEquals(item_bbox, chk.query_bbox)) {
          return false;
        }
        break;
    }
  }
  return true;
}

[[nodiscard]] inline bool MatchesAnyBox(
    const BBox2D& item_bbox, std::span<const BBox2D> boxes) noexcept {
  for (const BBox2D& b : boxes) {
    if (BBoxOverlaps(item_bbox, b)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] inline bool MatchesAllAtomFilters(
    const BBox2D& bbox, std::span<const AtomBoxFilter> filters) noexcept {
  for (const AtomBoxFilter& af : filters) {
    if (!MatchesAnyBox(bbox, af.boxes)) {
      return false;
    }
  }
  return true;
}

struct BoxListMeasure {
  double area = 0.0;
  double perimeter = 0.0;

  [[nodiscard]] constexpr bool operator<(
      const BoxListMeasure& other) const noexcept {
    if (area != other.area) {
      return area < other.area;
    }
    return perimeter < other.perimeter;
  }
};

[[nodiscard]] inline BoxListMeasure MeasureBoxList(
    std::span<const BBox2D> boxes) noexcept {
  BoxListMeasure m;
  for (const BBox2D& b : boxes) {
    const double w = b.max_x - b.min_x;
    const double h = b.max_y - b.min_y;
    m.perimeter += (w + h);
    if (w > 0.0 && h > 0.0) {
      m.area += (w * h);
    }
  }
  return m;
}

struct BranchCompileOutcome {
  bool unsat = false;
  bool needs_fallback = false;
  bool has_finite_boxes = false;
  CompiledBranch branch;
};

// Compiles one conjunction (`AND`-branch) of evaluated spatial atoms into:
//   - per-atom box filters (`atom_filters`) so every active atom is preserved
//     losslessly even when non-containment boxes are disjoint (e.g. a polygon
//     satisfying both `geom && POINT(1 1)` and `geom && POINT(9 9)`) or split
//     across the antimeridian,
//   - containment intersection pruning only across `WITHIN` / `COVERED_BY` /
//     `EQUALS` (`item.bbox ⊆ q.bbox`),
//   - narrowest sound `driver_boxes` to drive STR-Tree traversal without false
//     pruning, and
//   - leaf-level tightness constraints (`CONTAINS` / `COVERS` / `WITHIN` /
//     `COVERED_BY` / `EQUALS`).
// Assumes `EvaluateSingleAtom` and `PassesParityGateForAtom` have already run.
[[nodiscard]] BranchCompileOutcome CompileConjunctionBranch(
    std::span<const EvaluatedAtom> atoms, bool any_empty_rows_in_table) {
  BranchCompileOutcome out;
  std::optional<BBox2D> containment_box;

  for (const EvaluatedAtom& atom : atoms) {
    if (!atom.IsActive()) {
      out.unsat = true;
      return out;
    }

    if (atom.query_hdr.is_empty()) {
      if (atom.kind == SpatialPredKind::EQUALS && any_empty_rows_in_table) {
        out.needs_fallback = true;
        return out;
      }
      out.unsat = true;
      return out;
    }

    if (atom.has_radius && *atom.radius < 0.0) {
      out.unsat = true;
      return out;
    }

    std::array<BBox2D, 2> atom_boxes{};
    size_t atom_box_count = 0;

    if (atom.kind == SpatialPredKind::DWITHIN) {
      if (std::isinf(*atom.radius)) {
        // `+Inf` Euclidean radius accepts every non-empty row; treat as
        // unbounded unless another atom in this branch provides a finite box.
        continue;
      }
      auto exp_box = ExpandBBoxEuclidean(atom.query_hdr.bbox, *atom.radius);
      if (!exp_box.has_value()) {
        // Overflow near coordinate extremes falls back cleanly if unbounded.
        continue;
      }
      atom_boxes[0] = *exp_box;
      atom_box_count = 1;
    } else if (atom.kind == SpatialPredKind::DWITHIN_SPHERE) {
      if (std::isinf(*atom.radius)) {
        continue;
      }
      atom_box_count =
          ExpandBBoxSpherical(atom.query_hdr.bbox, *atom.radius, &atom_boxes);
      if (atom_box_count == 0u) {
        continue;
      }
    } else {
      atom_boxes[0] = atom.query_hdr.bbox;
      atom_box_count = 1;
    }

    AtomBoxFilter af;
    af.boxes.assign(atom_boxes.begin(), atom_boxes.begin() + atom_box_count);
    out.branch.atom_filters.push_back(std::move(af));
    out.has_finite_boxes = true;

    // Only `WITHIN` / `COVERED_BY` / `EQUALS` imply `item.bbox ⊆ q.bbox` and
    // therefore permit mandatory intersection; disjoint overlap boxes can
    // still hold simultaneously for a non-point geometry.
    const bool is_containment_atom =
        (atom.kind == SpatialPredKind::WITHIN ||
         atom.kind == SpatialPredKind::COVERED_BY ||
         atom.kind == SpatialPredKind::EQUALS);
    if (is_containment_atom) {
      if (!containment_box.has_value()) {
        containment_box = atom.query_hdr.bbox;
      } else {
        containment_box =
            BBoxIntersection(*containment_box, atom.query_hdr.bbox);
        if (!containment_box.has_value()) {
          out.unsat = true;
          return out;
        }
      }
    }

    switch (atom.kind) {
      case SpatialPredKind::CONTAINS:
      case SpatialPredKind::COVERS:
        out.branch.tightness.push_back(LeafTightnessCheck{
            LeafTightnessKind::ITEM_CONTAINS_QUERY, atom.query_hdr.bbox});
        break;
      case SpatialPredKind::WITHIN:
      case SpatialPredKind::COVERED_BY:
        out.branch.tightness.push_back(LeafTightnessCheck{
            LeafTightnessKind::QUERY_CONTAINS_ITEM, atom.query_hdr.bbox});
        break;
      case SpatialPredKind::EQUALS:
        out.branch.tightness.push_back(LeafTightnessCheck{
            LeafTightnessKind::BBOX_EQUALS, atom.query_hdr.bbox});
        break;
      default:
        break;
    }
  }

  if (!out.has_finite_boxes) {
    // An active conjunction whose atoms all had `+Inf`/overflowing radii
    // matches every non-empty row -> delegate to exact full-table scan.
    out.needs_fallback = true;
    return out;
  }

  if (containment_box.has_value()) {
    for (const AtomBoxFilter& af : out.branch.atom_filters) {
      if (!MatchesAnyBox(*containment_box, af.boxes)) {
        out.unsat = true;
        return out;
      }
    }
    for (const LeafTightnessCheck& chk : out.branch.tightness) {
      if (chk.kind == LeafTightnessKind::ITEM_CONTAINS_QUERY &&
          !BBoxContains(*containment_box, chk.query_bbox)) {
        out.unsat = true;
        return out;
      }
    }
  }

  // Choose the narrowest sound `driver_boxes` without ever falsely pruning:
  // intersecting single boxes only when `BBoxIntersection` is non-empty
  // (justified by 2D interval Helly's theorem), or keeping the smaller-area
  // box when disjoint.
  std::optional<BBox2D> best_single = containment_box;
  for (const AtomBoxFilter& af : out.branch.atom_filters) {
    if (af.boxes.size() != 1u) {
      continue;
    }
    const BBox2D& b = af.boxes[0];
    if (!best_single.has_value()) {
      best_single = b;
      continue;
    }
    if (auto ix = BBoxIntersection(*best_single, b); ix.has_value()) {
      best_single = *ix;
    } else if (MeasureBoxList(std::span<const BBox2D>(&b, 1u)) <
               MeasureBoxList(std::span<const BBox2D>(&*best_single, 1u))) {
      best_single = b;
    }
  }

  if (best_single.has_value()) {
    out.branch.driver_boxes.push_back(*best_single);
  } else {
    // Every finite atom in this branch is a 2-box antimeridian split; drive
    // from the smallest-total-area 2-box pair.
    std::optional<size_t> best_idx;
    BoxListMeasure best_measure{};
    for (size_t i = 0; i < out.branch.atom_filters.size(); ++i) {
      const BoxListMeasure m = MeasureBoxList(out.branch.atom_filters[i].boxes);
      if (!best_idx.has_value() || m < best_measure) {
        best_idx = i;
        best_measure = m;
      }
    }
    if (best_idx.has_value()) {
      out.branch.driver_boxes = out.branch.atom_filters[*best_idx].boxes;
    }
  }

  return out;
}

[[nodiscard]] Result<
    std::shared_ptr<const geometry_geos::PreparedGeometryHandle>>
MaybePrepareQueryHandle(const GeometryHeader& hdr, std::string_view rsg1) {
  if (hdr.is_empty() || hdr.subtype == GeometrySubtype::POINT) {
    return std::shared_ptr<const geometry_geos::PreparedGeometryHandle>{};
  }
  return geometry_geos::PrepareWkb(geometry_codec::WkbSlice(rsg1));
}

struct RyowOverlayState {
  SpatialDeltaPkSet superseded_pks;
  std::vector<SpatialDeltaLiveEntry> live_entries;
  bool has_empty = false;
  int32_t uniform_srid = 0;
  BBox2D extent = EmptySpatialBBox();
  bool overflow = false;
};

[[nodiscard]] Status BuildRyowOverlay(
    const Transaction& txn, const TableCatalogEntry& table,
    const sidecar_scan::SidecarTablePrefix& pfx,
    std::span<const LogicalType> full_schema_types, uint32_t indexed_col_idx,
    bool collect_perf, RocksPerfAccum* perf, RyowOverlayState* out) {
  ScopedRocksPerfGuard perf_guard(collect_perf, perf);
  const uint32_t decode_cols[1] = {indexed_col_idx};

  return sidecar_scan::ScanUncommittedTableRows(
      txn, table, pfx.tbl_prefix, pfx.tbl_upper, full_schema_types, decode_cols,
      &out->superseded_pks,
      [&](std::string&& pk, std::vector<Value>&& row_vals) -> Status {
        if (out->overflow) {
          return Status::Ok();
        }
        if (row_vals.empty() || row_vals[0].IsNull()) {
          return Status::Ok();
        }
        if (row_vals[0].Type().id != TypeId::GEOMETRY) {
          return Status::Errorf(
              SqlState::DATATYPE_MISMATCH,
              "indexed spatial column must be GEOMETRY, got {}",
              row_vals[0].Type().Name());
        }
        auto hdr_res =
            geometry_codec::ReadHeader(row_vals[0].GetGeometryBytes());
        if (!hdr_res.ok()) {
          return hdr_res.status();
        }
        const GeometryHeader& hdr = hdr_res.value();
        out->uniform_srid = CombineSridSummary(out->uniform_srid, hdr.srid);
        if (hdr.is_empty()) {
          out->has_empty = true;
          return Status::Ok();
        }
        out->extent = UnionBBox(out->extent, hdr.bbox);
        if (out->live_entries.size() >= kMaxRyowOverlayEntries) {
          out->overflow = true;
          return Status::Ok();
        }
        out->live_entries.push_back(
            SpatialDeltaLiveEntry{std::move(pk), hdr.srid, hdr.bbox});
        return Status::Ok();
      });
}

// Iterative DFS window query matching `StrTree::QueryBBox` traversal & node
// accounting while enforcing every `AND`-atom's box filter on internal nodes
// (valid because MBR union is monotone) and applying `tightness` directly on
// each visited `StrTreeItem::bbox` (note `item.payload_id` indexes the external
// PK arena, not the STR-sorted `tree.items()` array).
template <typename EmitFn>
void QueryStrTreeWithTightness(const StrTree& tree, const BBox2D& query_bbox,
                               std::span<const AtomBoxFilter> atom_filters,
                               std::span<const LeafTightnessCheck> tightness,
                               EmitFn&& emit_payload_id,
                               uint64_t* nodes_visited) {
  if (tree.empty() || !(query_bbox.min_x <= query_bbox.max_x &&
                        query_bbox.min_y <= query_bbox.max_y)) {
    return;
  }
  const auto& nodes = tree.nodes();
  const auto& items = tree.items();
  const uint32_t root_idx = tree.root_index();
  if (!BBoxOverlaps(nodes[root_idx].bbox, query_bbox) ||
      !MatchesAllAtomFilters(nodes[root_idx].bbox, atom_filters)) {
    return;
  }

  constexpr size_t kInlineStackCap = 64;
  std::array<uint32_t, kInlineStackCap> stack_buf{};
  size_t inline_top = 0;
  std::vector<uint32_t> overflow_stack;
  bool use_overflow = false;

  auto push_node = [&](uint32_t idx) {
    if (!use_overflow) {
      if (inline_top < kInlineStackCap) {
        stack_buf[inline_top++] = idx;
        return;
      }
      overflow_stack.reserve(kInlineStackCap * 2u);
      overflow_stack.assign(stack_buf.data(), stack_buf.data() + inline_top);
      use_overflow = true;
    }
    overflow_stack.push_back(idx);
  };

  auto has_nodes = [&]() noexcept -> bool {
    return use_overflow ? !overflow_stack.empty() : inline_top > 0u;
  };

  auto pop_node = [&]() noexcept -> uint32_t {
    if (use_overflow) {
      const uint32_t idx = overflow_stack.back();
      overflow_stack.pop_back();
      return idx;
    }
    return stack_buf[--inline_top];
  };

  push_node(root_idx);
  while (has_nodes()) {
    const uint32_t node_idx = pop_node();
    if (nodes_visited != nullptr) {
      ++(*nodes_visited);
    }

    const StrTreeNode& node = nodes[node_idx];
    const uint32_t begin = node.child_offset;
    const uint32_t count = node.child_count();

    if (node.is_leaf()) {
      for (uint32_t k = 0; k < count; ++k) {
        const StrTreeItem& item = items[begin + k];
        if (!BBoxOverlaps(item.bbox, query_bbox)) {
          continue;
        }
        if (!MatchesAllAtomFilters(item.bbox, atom_filters)) {
          continue;
        }
        if (!tightness.empty() && !MatchesTightness(item.bbox, tightness)) {
          continue;
        }
        emit_payload_id(item.payload_id);
      }
    } else {
      for (uint32_t k = count; k > 0; --k) {
        const uint32_t child_idx = begin + (k - 1u);
        const BBox2D& child_bbox = nodes[child_idx].bbox;
        if (BBoxOverlaps(child_bbox, query_bbox) &&
            MatchesAllAtomFilters(child_bbox, atom_filters)) {
          push_node(child_idx);
        }
      }
    }
  }
}

// Best-First STR-Tree KNN cursor supporting multi-atom conjunctive clip
// filters (including disjoint boxes on non-point rows and antimeridian 2-box
// splits) and leaf-level tightness constraints directly on `StrTreeItem::bbox`.
class MultiClipStrTreeCursor {
 public:
  MultiClipStrTreeCursor(const StrTree* tree, BBox2D query_bbox,
                         StrTreeDistanceMetric metric,
                         std::span<const AtomBoxFilter> atom_filters,
                         std::span<const LeafTightnessCheck> tightness)
      : tree_(tree),
        query_bbox_(query_bbox),
        metric_(metric),
        atom_filters_(atom_filters),
        tightness_(tightness) {
    if (tree_ == nullptr || tree_->empty() ||
        !IsValidFiniteExtent(query_bbox_)) {
      return;
    }
    const uint32_t root_idx = tree_->root_index();
    const BBox2D& root_bbox = tree_->nodes()[root_idx].bbox;
    if (!MatchesAllAtomFilters(root_bbox, atom_filters_)) {
      return;
    }
    heap_.push(HeapEntry{ComputeDist(root_bbox), root_idx, /*is_item=*/false});
  }

  [[nodiscard]] bool Next(uint64_t* out_payload_id, double* out_min_dist,
                          uint64_t* nodes_visited) {
    if (heap_.empty() || tree_ == nullptr) {
      return false;
    }
    const auto& nodes = tree_->nodes();
    const auto& items = tree_->items();
    while (!heap_.empty()) {
      const HeapEntry top = heap_.top();
      heap_.pop();

      if (top.is_item) {
        *out_payload_id = items[top.idx].payload_id;
        *out_min_dist = top.min_dist;
        return true;
      }

      if (nodes_visited != nullptr) {
        ++(*nodes_visited);
      }

      const StrTreeNode& node = nodes[top.idx];
      const uint32_t begin = node.child_offset;
      const uint32_t end = begin + node.child_count();
      if (node.is_leaf()) {
        for (uint32_t i = begin; i < end; ++i) {
          const BBox2D& b = items[i].bbox;
          if (!MatchesAllAtomFilters(b, atom_filters_)) {
            continue;
          }
          if (!tightness_.empty() && !MatchesTightness(b, tightness_)) {
            continue;
          }
          heap_.push(HeapEntry{ComputeDist(b), i, /*is_item=*/true});
        }
      } else {
        for (uint32_t i = begin; i < end; ++i) {
          const BBox2D& b = nodes[i].bbox;
          if (!MatchesAllAtomFilters(b, atom_filters_)) {
            continue;
          }
          heap_.push(HeapEntry{ComputeDist(b), i, /*is_item=*/false});
        }
      }
    }
    return false;
  }

 private:
  struct HeapEntry {
    double min_dist = 0.0;
    uint32_t idx = 0;
    bool is_item = false;
  };
  struct HeapEntryGreater {
    [[nodiscard]] constexpr bool operator()(const HeapEntry& a,
                                            const HeapEntry& b) const noexcept {
      if (a.min_dist != b.min_dist) {
        return a.min_dist > b.min_dist;
      }
      if (a.is_item != b.is_item) {
        return !a.is_item;
      }
      return a.idx > b.idx;
    }
  };

  [[nodiscard]] double ComputeDist(const BBox2D& b) const noexcept {
    return (metric_ == StrTreeDistanceMetric::SPHERICAL_METERS)
               ? BBoxMinSphericalDistMeters(query_bbox_, b)
               : BBoxMinDistSq(query_bbox_, b);
  }

  const StrTree* tree_ = nullptr;
  BBox2D query_bbox_{};
  StrTreeDistanceMetric metric_ = StrTreeDistanceMetric::EUCLIDEAN_SQ;
  std::span<const AtomBoxFilter> atom_filters_;
  std::span<const LeafTightnessCheck> tightness_;
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, HeapEntryGreater>
      heap_;
};

struct OverlayHeapEntry {
  double min_dist = 0.0;
  std::string_view pk;
};

struct OverlayHeapGreater {
  [[nodiscard]] constexpr bool operator()(
      const OverlayHeapEntry& a, const OverlayHeapEntry& b) const noexcept {
    if (a.min_dist != b.min_dist) {
      return a.min_dist > b.min_dist;
    }
    return a.pk > b.pk;
  }
};

}  // namespace

PhysicalSpatialIndexScan::PhysicalSpatialIndexScan(
    std::shared_ptr<const TableCatalogEntry> table, IndexCatalogEntry index,
    uint32_t indexed_col_idx, SpatialScanMode mode,
    std::vector<std::vector<SpatialPredicateAtom>> predicate_dnf,
    bool index_path_exact_bbox_only, SpatialKnnMetric knn_metric,
    std::unique_ptr<PhysicalExpr> knn_query_expr,
    std::vector<SpatialPredicateAtom> knn_window_atoms, uint64_t limit,
    uint64_t offset, bool emit_distance_col, bool col_is_not_null,
    bool filter_excludes_empty, std::vector<uint32_t> projected_col_indices,
    std::unique_ptr<PhysicalExpr> residual_filter, const Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : table_(std::move(table)),
      index_(std::move(index)),
      indexed_col_idx_(indexed_col_idx),
      mode_(mode),
      predicate_dnf_(std::move(predicate_dnf)),
      index_path_exact_bbox_only_(index_path_exact_bbox_only),
      knn_metric_(knn_metric),
      knn_query_expr_(std::move(knn_query_expr)),
      knn_window_atoms_(std::move(knn_window_atoms)),
      limit_(limit),
      offset_(offset),
      emit_distance_col_(emit_distance_col),
      col_is_not_null_(col_is_not_null),
      filter_excludes_empty_(filter_excludes_empty),
      projected_col_indices_(std::move(projected_col_indices)),
      residual_filter_(std::move(residual_filter)),
      txn_(txn),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      plan_node_(plan_node) {
  const bool emit_metric =
      (mode_ == SpatialScanMode::KNN_TOPK) && emit_distance_col_;
  auto schema = sidecar_scan::BuildSidecarScanSchema(
      table_.get(), projected_col_indices_, emit_metric);
  full_schema_types_ = std::move(schema.full_schema_types);
  all_col_indices_ = std::move(schema.all_col_indices);
  output_types_ = std::move(schema.output_types);

  if (residual_filter_ != nullptr) {
    filter_exec_ =
        std::make_unique<ExpressionExecutor>(*residual_filter_, exec_ctx_);
  }
}

size_t PhysicalSpatialIndexScan::PreferredBatchCapacity() const noexcept {
  if (mode_ == SpatialScanMode::KNN_TOPK) {
    if (limit_ == 0u) {
      return 1u;
    }
    return static_cast<size_t>(
        std::min<uint64_t>(limit_, static_cast<uint64_t>(kStandardVectorSize)));
  }
  return kStandardVectorSize;
}

bool PhysicalSpatialIndexScan::ResultRowLess(const ResultRow& a,
                                             const ResultRow& b) noexcept {
  if (a.metric_is_null != b.metric_is_null) {
    return !a.metric_is_null;
  }
  if (a.metric_is_null) {
    return a.logical_pk < b.logical_pk;
  }

  const bool a_nan = std::isnan(a.metric);
  const bool b_nan = std::isnan(b.metric);
  if (a_nan != b_nan) {
    return !a_nan;
  }
  if (a_nan) {
    return a.logical_pk < b.logical_pk;
  }

  if (a.metric != b.metric) {
    return a.metric < b.metric;
  }
  return a.logical_pk < b.logical_pk;
}

Status SpatialScanExecutionAccess::RunPredicateFilter(
    PhysicalSpatialIndexScan& op, const sidecar_scan::SidecarTablePrefix& pfx,
    const SpatialSearchSnapshot& snapshot,
    const std::vector<SpatialDeltaLiveEntry>& ryow_live,
    const SpatialDeltaPkSet& ryow_superseded, bool ryow_has_empty,
    int32_t combined_uniform_srid, const BBox2D& combined_extent,
    RocksPerfAccum* perf) {
  if (op.predicate_dnf_.empty()) {
    return op.ExecuteExactFallback(/*query_is_null=*/false, "");
  }

  std::vector<std::vector<EvaluatedAtom>> eval_dnf;
  eval_dnf.reserve(op.predicate_dnf_.size());
  bool need_fallback = false;

  for (const auto& branch : op.predicate_dnf_) {
    if (branch.empty()) {
      return op.ExecuteExactFallback(/*query_is_null=*/false, "");
    }
    std::vector<EvaluatedAtom> eval_branch;
    eval_branch.reserve(branch.size());
    for (const SpatialPredicateAtom& atom : branch) {
      EvaluatedAtom eval_atom;
      if (Status st = EvaluateSingleAtom(atom, op.exec_ctx_, &eval_atom,
                                         &need_fallback);
          !st.ok()) {
        return st;
      }
      eval_branch.push_back(std::move(eval_atom));
    }
    eval_dnf.push_back(std::move(eval_branch));
  }

  if (need_fallback) {
    return op.ExecuteExactFallback(/*query_is_null=*/false, "");
  }

  // Strict `SeqScan` SRID & geographic bounds parity gate across every active
  // query geometry in the DNF (even when `index_path_exact_bbox_only_` is
  // true for `COUNT(*)`).
  for (const auto& eval_branch : eval_dnf) {
    for (const EvaluatedAtom& eval_atom : eval_branch) {
      if (!PassesParityGateForAtom(eval_atom, combined_uniform_srid,
                                   combined_extent)) {
        return op.ExecuteExactFallback(/*query_is_null=*/false, "");
      }
    }
  }

  const bool any_empty = snapshot.has_empty_rows || ryow_has_empty;
  std::vector<CompiledBranch> compiled_branches;
  compiled_branches.reserve(eval_dnf.size());

  for (const auto& eval_branch : eval_dnf) {
    BranchCompileOutcome comp =
        CompileConjunctionBranch(eval_branch, any_empty);
    if (comp.needs_fallback) {
      return op.ExecuteExactFallback(/*query_is_null=*/false, "");
    }
    if (!comp.unsat) {
      compiled_branches.push_back(std::move(comp.branch));
    }
  }

  // All `OR`-branches were unsatisfiable and the parity gate passed -> 0 rows.
  if (compiled_branches.empty()) {
    return Status::Ok();
  }

  SpatialDeltaPkSet seen_pks;
  std::vector<std::string> candidate_pks;
  const auto& tree = snapshot.segment->tree();

  for (const CompiledBranch& cb : compiled_branches) {
    if (op.exec_ctx_ != nullptr) {
      if (Status st = op.exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    for (const BBox2D& win_box : cb.driver_boxes) {
      uint64_t branch_nodes = 0;
      QueryStrTreeWithTightness(
          tree, win_box, cb.atom_filters, cb.tightness,
          [&](uint64_t payload_id) {
            const std::string_view pk = snapshot.segment->GetPk(payload_id);
            if (pk.empty() || snapshot.superseded_pks.contains(pk) ||
                ryow_superseded.contains(pk) || seen_pks.contains(pk)) {
              return;
            }
            seen_pks.emplace(pk);
            candidate_pks.emplace_back(pk);
          },
          &branch_nodes);
      op.rtree_nodes_visited_ += branch_nodes;
    }

    for (const SpatialDeltaLiveEntry& entry : snapshot.delta_entries) {
      ++op.delta_scanned_;
      if (ryow_superseded.contains(entry.logical_pk) ||
          seen_pks.contains(entry.logical_pk)) {
        continue;
      }
      if (!MatchesAnyBox(entry.bbox, cb.driver_boxes) ||
          !MatchesAllAtomFilters(entry.bbox, cb.atom_filters) ||
          !MatchesTightness(entry.bbox, cb.tightness)) {
        continue;
      }
      seen_pks.emplace(entry.logical_pk);
      candidate_pks.push_back(entry.logical_pk);
    }

    for (const SpatialDeltaLiveEntry& entry : ryow_live) {
      ++op.delta_scanned_;
      if (seen_pks.contains(entry.logical_pk)) {
        continue;
      }
      if (!MatchesAnyBox(entry.bbox, cb.driver_boxes) ||
          !MatchesAllAtomFilters(entry.bbox, cb.atom_filters) ||
          !MatchesTightness(entry.bbox, cb.tightness)) {
        continue;
      }
      seen_pks.emplace(entry.logical_pk);
      candidate_pks.push_back(entry.logical_pk);
    }
  }

  op.bbox_candidates_ = candidate_pks.size();
  if (candidate_pks.empty()) {
    return Status::Ok();
  }

  ExpressionExecutor* active_filter =
      op.index_path_exact_bbox_only_ ? nullptr : op.filter_exec_.get();
  const bool collect_perf = (op.telemetry_ != nullptr);

  std::vector<std::string_view> batch_views;
  batch_views.reserve(kPredicateVerifyBatchSize);

  for (size_t offset = 0; offset < candidate_pks.size();
       offset += kPredicateVerifyBatchSize) {
    if (op.exec_ctx_ != nullptr) {
      if (Status st = op.exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const size_t batch_end =
        std::min(offset + kPredicateVerifyBatchSize, candidate_pks.size());
    batch_views.clear();
    for (size_t i = offset; i < batch_end; ++i) {
      batch_views.emplace_back(candidate_pks[i]);
    }

    sidecar_scan::VerifiedBaseRowBatch verified;
    {
      ScopedRocksPerfGuard perf_guard(collect_perf, perf);
      if (collect_perf) {
        perf->RecordMultiGet(batch_views.size());
      }
      if (Status st = sidecar_scan::VerifyAndFetchBaseRows(
              *op.txn_, *op.table_, pfx.tbl_prefix, batch_views,
              op.full_schema_types_, op.all_col_indices_,
              op.projected_col_indices_, active_filter,
              /*require_full_row=*/false,
              /*allow_zero_col_fast_path=*/op.index_path_exact_bbox_only_,
              &op.mvcc_filtered_, &op.refine_rejected_, &verified);
          !st.ok()) {
        return st;
      }
    }

    if (verified.zero_col_only) {
      for (size_t idx : verified.candidate_indices) {
        PhysicalSpatialIndexScan::ResultRow out_row;
        out_row.logical_pk = std::move(candidate_pks[offset + idx]);
        op.results_.push_back(std::move(out_row));
      }
      continue;
    }

    for (size_t r = 0; r < verified.candidate_indices.size(); ++r) {
      const size_t cand_idx = offset + verified.candidate_indices[r];
      PhysicalSpatialIndexScan::ResultRow out_row;
      out_row.projected_vals = sidecar_scan::ExtractProjectedValues(
          std::move(verified.rows[r]), verified.rows_are_full_schema,
          op.projected_col_indices_, op.table_->table_id);
      out_row.logical_pk = std::move(candidate_pks[cand_idx]);
      op.results_.push_back(std::move(out_row));
    }
  }

  return Status::Ok();
}

Status SpatialScanExecutionAccess::RunKnnTopK(
    PhysicalSpatialIndexScan& op, const sidecar_scan::SidecarTablePrefix& pfx,
    const SpatialSearchSnapshot& snapshot,
    const std::vector<SpatialDeltaLiveEntry>& ryow_live,
    const SpatialDeltaPkSet& ryow_superseded, bool ryow_has_empty,
    int32_t combined_uniform_srid, const BBox2D& combined_extent,
    std::string_view knn_query_rsg1, const GeometryHeader& knn_query_hdr,
    RocksPerfAccum* perf) {
  // Evaluate optional conjunctive `knn_window_atoms` before entering cursor.
  std::vector<EvaluatedAtom> eval_windows;
  eval_windows.reserve(op.knn_window_atoms_.size());
  bool window_needs_fallback = false;

  for (const SpatialPredicateAtom& atom : op.knn_window_atoms_) {
    EvaluatedAtom eval_atom;
    if (Status st = EvaluateSingleAtom(atom, op.exec_ctx_, &eval_atom,
                                       &window_needs_fallback);
        !st.ok()) {
      return st;
    }
    eval_windows.push_back(std::move(eval_atom));
  }
  if (window_needs_fallback) {
    return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
  }

  // Parity gate on the KNN query itself and on all active window atoms.
  if (knn_query_hdr.srid != 0 &&
      (combined_uniform_srid == -1 ||
       (combined_uniform_srid != 0 &&
        combined_uniform_srid != knn_query_hdr.srid))) {
    return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
  }
  if (op.knn_metric_ == SpatialKnnMetric::SPHERICAL) {
    if (combined_uniform_srid != 0 && combined_uniform_srid != 4326) {
      return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
    }
    if (IsValidFiniteExtent(combined_extent) &&
        !IsWithinGeographicExtent(combined_extent)) {
      return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
    }
  }
  for (const EvaluatedAtom& eval_atom : eval_windows) {
    if (!PassesParityGateForAtom(eval_atom, combined_uniform_srid,
                                 combined_extent)) {
      return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
    }
  }

  const bool any_empty = snapshot.has_empty_rows || ryow_has_empty;
  std::vector<AtomBoxFilter> atom_filters;
  std::vector<LeafTightnessCheck> tightness;
  std::optional<double> max_dist_cap;

  if (!eval_windows.empty()) {
    BranchCompileOutcome comp =
        CompileConjunctionBranch(eval_windows, any_empty);
    if (comp.unsat) {
      // Unsatisfiable window after parity gate passed -> 0 matching rows.
      return Status::Ok();
    }
    if (comp.needs_fallback) {
      // E.g. `ST_Equals(geom, 'POINT EMPTY')` when EMPTY rows exist, or `+Inf`
      // radius window. If `ST_Equals(EMPTY)` triggered fallback, execute exact
      // fallback cleanly; if `+Inf`, continue unclipped.
      bool has_empty_equals = false;
      for (const EvaluatedAtom& ew : eval_windows) {
        if (ew.kind == SpatialPredKind::EQUALS && ew.query_hdr.is_empty()) {
          has_empty_equals = true;
          break;
        }
      }
      if (has_empty_equals) {
        return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
      }
    } else {
      atom_filters = std::move(comp.branch.atom_filters);
      tightness = std::move(comp.branch.tightness);
    }

    for (const EvaluatedAtom& ew : eval_windows) {
      if (!ew.IsActive() || !ew.has_radius || std::isinf(*ew.radius)) {
        continue;
      }
      const bool metric_matches =
          (ew.kind == SpatialPredKind::DWITHIN &&
           op.knn_metric_ == SpatialKnnMetric::EUCLIDEAN) ||
          (ew.kind == SpatialPredKind::DWITHIN_SPHERE &&
           op.knn_metric_ == SpatialKnnMetric::SPHERICAL);
      if (metric_matches && ew.query_rsg1 == knn_query_rsg1) {
        max_dist_cap = max_dist_cap.has_value()
                           ? std::min(*max_dist_cap, *ew.radius)
                           : *ew.radius;
      }
    }
  }

  auto prep_res = MaybePrepareQueryHandle(knn_query_hdr, knn_query_rsg1);
  if (!prep_res.ok()) {
    return prep_res.status();
  }
  auto knn_query_prep = std::move(prep_res).value();
  const geometry_ops::PreparedPairView prep_view{nullptr, knn_query_prep.get()};

  const StrTreeDistanceMetric cursor_metric =
      (op.knn_metric_ == SpatialKnnMetric::SPHERICAL)
          ? StrTreeDistanceMetric::SPHERICAL_METERS
          : StrTreeDistanceMetric::EUCLIDEAN_SQ;

  auto compute_mbr_lb = [&](const BBox2D& item_bbox) noexcept -> double {
    if (op.knn_metric_ == SpatialKnnMetric::SPHERICAL) {
      return BBoxMinSphericalDistMeters(knn_query_hdr.bbox, item_bbox);
    }
    const double dist_sq = BBoxMinDistSq(knn_query_hdr.bbox, item_bbox);
    if (std::isfinite(dist_sq)) {
      return std::sqrt(std::max(0.0, dist_sq)) * (1.0 - 1e-12);
    }
    // `BBoxMinDistSq` overflows to `+Inf` when `|dx|` or `|dy|` exceeds
    // `~1.34e154`. Fall back to `std::hypot(dx, dy)` (finite up to `DBL_MAX`)
    // so overlay delta/RYOW entries retain accurate finite ordering.
    auto axis_gap = [](double a_min, double a_max, double b_min,
                       double b_max) noexcept -> double {
      if (a_max < b_min) {
        return b_min - a_max;
      }
      if (b_max < a_min) {
        return a_min - b_max;
      }
      return 0.0;
    };
    const BBox2D& q = knn_query_hdr.bbox;
    const double dx =
        axis_gap(q.min_x, q.max_x, item_bbox.min_x, item_bbox.max_x);
    const double dy =
        axis_gap(q.min_y, q.max_y, item_bbox.min_y, item_bbox.max_y);
    return std::hypot(dx, dy) * (1.0 - 1e-12);
  };

  // Build secondary min-heap over visible delta + RYOW live entries.
  std::priority_queue<OverlayHeapEntry, std::vector<OverlayHeapEntry>,
                      OverlayHeapGreater>
      overlay_heap;
  for (const SpatialDeltaLiveEntry& entry : snapshot.delta_entries) {
    ++op.delta_scanned_;
    if (ryow_superseded.contains(entry.logical_pk)) {
      continue;
    }
    if (!atom_filters.empty() &&
        !MatchesAllAtomFilters(entry.bbox, atom_filters)) {
      continue;
    }
    if (!tightness.empty() && !MatchesTightness(entry.bbox, tightness)) {
      continue;
    }
    overlay_heap.push(
        OverlayHeapEntry{compute_mbr_lb(entry.bbox), entry.logical_pk});
  }
  for (const SpatialDeltaLiveEntry& entry : ryow_live) {
    ++op.delta_scanned_;
    if (!atom_filters.empty() &&
        !MatchesAllAtomFilters(entry.bbox, atom_filters)) {
      continue;
    }
    if (!tightness.empty() && !MatchesTightness(entry.bbox, tightness)) {
      continue;
    }
    overlay_heap.push(
        OverlayHeapEntry{compute_mbr_lb(entry.bbox), entry.logical_pk});
  }

  // Use Task 1's `StrTreeKnnCursor` directly when unclipped or when there is a
  // single 1-box clip filter without tightness checks; otherwise use
  // `MultiClipStrTreeCursor` so multi-atom `AND` boxes (even disjoint ones),
  // antimeridian 2-box splits, and leaf-level tightness constraints all prune
  // losslessly across both internal nodes and leaf items.
  const bool single_box_only =
      (atom_filters.size() == 1u && atom_filters[0].boxes.size() == 1u);
  const bool use_multi_clip =
      (!atom_filters.empty() && !single_box_only) || !tightness.empty();
  std::optional<BBox2D> cursor_clip;
  if (!use_multi_clip && single_box_only) {
    cursor_clip = atom_filters[0].boxes[0];
  }
  std::optional<StrTreeKnnCursor> std_cursor;
  std::optional<MultiClipStrTreeCursor> multi_cursor;
  if (use_multi_clip) {
    multi_cursor.emplace(&snapshot.segment->tree(), knn_query_hdr.bbox,
                         cursor_metric, atom_filters, tightness);
  } else {
    std_cursor.emplace(&snapshot.segment->tree(), knn_query_hdr.bbox,
                       cursor_metric, cursor_clip);
  }

  // Buffered `Next()` slot: never rely on `!seg_cursor.Empty()` when
  // `clip_bbox` is active, because `Next()` can still exhaust cleanly if an
  // ancestor MBR overlapped `clip_bbox` in a gap between children.
  bool seg_has_buffered = false;
  std::string_view seg_buf_pk;
  double seg_buf_dist = 0.0;

  auto next_cursor_item = [&](uint64_t* payload_id, double* raw_dist) -> bool {
    if (use_multi_clip) {
      return multi_cursor->Next(payload_id, raw_dist, &op.rtree_nodes_visited_);
    }
    return std_cursor->Next(payload_id, raw_dist, &op.rtree_nodes_visited_);
  };

  auto advance_seg_cursor = [&]() {
    seg_has_buffered = false;
    uint64_t payload_id = 0;
    double raw_dist = 0.0;
    while (next_cursor_item(&payload_id, &raw_dist)) {
      const std::string_view pk = snapshot.segment->GetPk(payload_id);
      if (pk.empty()) {
        continue;
      }
      if (snapshot.superseded_pks.contains(pk) ||
          ryow_superseded.contains(pk)) {
        continue;
      }
      seg_buf_pk = pk;
      seg_buf_dist = (op.knn_metric_ == SpatialKnnMetric::EUCLIDEAN)
                         ? std::sqrt(std::max(0.0, raw_dist)) * (1.0 - 1e-12)
                         : raw_dist;
      seg_has_buffered = true;
      return;
    }
  };
  advance_seg_cursor();

  const uint64_t target = sidecar_scan::SaturatingAddU64(op.limit_, op.offset_);
  const uint32_t cfg_batch = (op.exec_ctx_ != nullptr)
                                 ? op.exec_ctx_->config.spatial_knn_batch_size
                                 : kDefaultSpatialKnnBatchSize;
  const uint64_t clamped_target_2x =
      std::min<uint64_t>(target, kMaxAdaptiveKnnBatchSize / 2u) * 2u;
  size_t batch_size =
      std::max<size_t>(std::max<uint32_t>(cfg_batch, 1u),
                       static_cast<size_t>(std::min<uint64_t>(
                           clamped_target_2x, kMaxAdaptiveKnnBatchSize)));

  // Bounded max-heap holding at most `target` best rows under `ResultRowLess`
  // (`accepted.front()` is the worst of the current top `target`).
  std::vector<PhysicalSpatialIndexScan::ResultRow> accepted;
  accepted.reserve(static_cast<size_t>(std::min<uint64_t>(target, 4096u)) + 1u);

  auto push_accepted = [&](PhysicalSpatialIndexScan::ResultRow&& cand) {
    if (accepted.size() < target) {
      accepted.push_back(std::move(cand));
      std::push_heap(accepted.begin(), accepted.end(),
                     PhysicalSpatialIndexScan::ResultRowLess);
    } else if (!accepted.empty() && PhysicalSpatialIndexScan::ResultRowLess(
                                        cand, accepted.front())) {
      std::pop_heap(accepted.begin(), accepted.end(),
                    PhysicalSpatialIndexScan::ResultRowLess);
      accepted.back() = std::move(cand);
      std::push_heap(accepted.begin(), accepted.end(),
                     PhysicalSpatialIndexScan::ResultRowLess);
    }
  };

  auto should_stop_before_lb = [&](double next_lb) noexcept -> bool {
    if (!std::isfinite(next_lb)) {
      // `BBoxMinDistSq` overflows to `+Inf` above `~1.34e154`, whereas exact
      // `EvalDistance` (`std::hypot`) stays finite up to `DBL_MAX`. `+Inf` from
      // `EUCLIDEAN_SQ` overflow is NOT a finite lower bound on exact distance,
      // so overflowed entries must be drained and verified instead of pruned.
      return false;
    }
    if (max_dist_cap.has_value() && next_lb > *max_dist_cap) {
      return true;
    }
    if (accepted.size() >= target && !accepted.front().metric_is_null &&
        !std::isnan(accepted.front().metric) &&
        next_lb > accepted.front().metric) {
      return true;
    }
    return false;
  };

  auto choose_seg_over_overlay = [&]() noexcept -> bool {
    if (!seg_has_buffered) {
      return false;
    }
    if (overlay_heap.empty()) {
      return true;
    }
    const double ov_dist = overlay_heap.top().min_dist;
    if (seg_buf_dist <= ov_dist) {
      return true;
    }
    // When `seg_buf_dist` overflowed `BBoxMinDistSq` to `+Inf`, its true exact
    // distance may be smaller than a finite `ov_dist`. Drain the overflowed
    // segment entry before letting `ov_dist` trigger an early cutoff.
    if (!std::isfinite(seg_buf_dist) && should_stop_before_lb(ov_dist)) {
      return true;
    }
    return false;
  };

  auto peek_next_min_dist = [&](double* out_dist) noexcept -> bool {
    if (!seg_has_buffered && overlay_heap.empty()) {
      return false;
    }
    *out_dist =
        choose_seg_over_overlay() ? seg_buf_dist : overlay_heap.top().min_dist;
    return true;
  };

  SpatialDeltaPkSet seen_pks;
  auto pop_next_candidate = [&](std::string* out_pk) -> bool {
    while (seg_has_buffered || !overlay_heap.empty()) {
      if (choose_seg_over_overlay()) {
        if (should_stop_before_lb(seg_buf_dist)) {
          return false;
        }
        std::string pk(seg_buf_pk);
        advance_seg_cursor();
        if (seen_pks.emplace(pk).second) {
          *out_pk = std::move(pk);
          return true;
        }
      } else {
        if (should_stop_before_lb(overlay_heap.top().min_dist)) {
          return false;
        }
        std::string pk(overlay_heap.top().pk);
        overlay_heap.pop();
        if (seen_pks.emplace(pk).second) {
          *out_pk = std::move(pk);
          return true;
        }
      }
    }
    return false;
  };

  const bool collect_perf = (op.telemetry_ != nullptr);
  std::vector<std::string> batch_pks;
  std::vector<std::string_view> batch_views;
  batch_pks.reserve(batch_size);
  batch_views.reserve(batch_size);

  for (;;) {
    if (op.exec_ctx_ != nullptr) {
      if (Status st = op.exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    double next_lb = 0.0;
    if (!peek_next_min_dist(&next_lb) || should_stop_before_lb(next_lb)) {
      break;
    }

    batch_pks.clear();
    while (batch_pks.size() < batch_size) {
      if (!peek_next_min_dist(&next_lb) || should_stop_before_lb(next_lb)) {
        break;
      }
      std::string pk;
      if (!pop_next_candidate(&pk)) {
        break;
      }
      batch_pks.push_back(std::move(pk));
      ++op.bbox_candidates_;
    }
    if (batch_pks.empty()) {
      break;
    }

    batch_views.clear();
    batch_views.reserve(batch_pks.size());
    for (const std::string& pk : batch_pks) {
      batch_views.emplace_back(pk);
    }

    sidecar_scan::VerifiedBaseRowBatch verified;
    {
      ScopedRocksPerfGuard perf_guard(collect_perf, perf);
      if (collect_perf) {
        perf->RecordMultiGet(batch_views.size());
      }
      if (Status st = sidecar_scan::VerifyAndFetchBaseRows(
              *op.txn_, *op.table_, pfx.tbl_prefix, batch_views,
              op.full_schema_types_, op.all_col_indices_,
              op.projected_col_indices_, op.filter_exec_.get(),
              /*require_full_row=*/true, /*allow_zero_col_fast_path=*/false,
              &op.mvcc_filtered_, &op.refine_rejected_, &verified);
          !st.ok()) {
        return st;
      }
    }

    for (size_t r = 0; r < verified.candidate_indices.size(); ++r) {
      auto& row = verified.rows[r];
      if (op.indexed_col_idx_ >= row.size() ||
          row[op.indexed_col_idx_].IsNull()) {
        ++op.mvcc_filtered_;
        continue;
      }

      const std::string_view row_rsg1 =
          row[op.indexed_col_idx_].GetGeometryBytes();
      auto dist_res =
          (op.knn_metric_ == SpatialKnnMetric::SPHERICAL)
              ? geometry_ops::EvalDistanceSphere(row_rsg1, knn_query_rsg1,
                                                 prep_view)
              : geometry_ops::EvalDistance(row_rsg1, knn_query_rsg1, prep_view);
      if (!dist_res.ok()) {
        return dist_res.status();
      }

      PhysicalSpatialIndexScan::ResultRow out_row;
      out_row.projected_vals = sidecar_scan::ExtractProjectedValues(
          std::move(row), verified.rows_are_full_schema,
          op.projected_col_indices_, op.table_->table_id);
      out_row.logical_pk = std::move(batch_pks[verified.candidate_indices[r]]);
      if (!dist_res.value().has_value()) {
        out_row.metric_is_null = true;
        out_row.metric = 0.0;
      } else {
        out_row.metric_is_null = false;
        out_row.metric = *dist_res.value();
      }
      push_accepted(std::move(out_row));
    }

    if (verified.candidate_indices.size() * 4u < batch_pks.size()) {
      batch_size = std::min<size_t>(batch_size * 2u, kMaxAdaptiveKnnBatchSize);
    }
  }

  // `NULLS LAST` & `EMPTY` plan-invariance guard: if fewer than `limit +
  // offset` finite-distance rows matched and the table may contain live `NULL`
  // or `EMPTY` rows not excluded by the filter, fall back cleanly so trailing
  // `NULL`-distance rows match `SeqScan + TopN` 100%.
  const bool may_have_null_dist_rows =
      (!op.col_is_not_null_) || (!op.filter_excludes_empty_ && any_empty);
  if (accepted.size() < target && may_have_null_dist_rows) {
    return op.ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
  }

  sidecar_scan::FinalizeTopKResults(&accepted, op.limit_, op.offset_,
                                    PhysicalSpatialIndexScan::ResultRowLess);
  op.results_ = std::move(accepted);
  return Status::Ok();
}

Status PhysicalSpatialIndexScan::ExecuteExactFallback(
    bool query_is_null, std::string_view query_rsg1) {
  fallback_exact_ = true;
  results_.clear();

  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSpatialIndexScan::ExecuteExactFallback missing table/txn");
  }

  const bool is_knn = (mode_ == SpatialScanMode::KNN_TOPK);
  if (is_knn && limit_ == 0u) {
    return Status::Ok();
  }

  std::shared_ptr<const geometry_geos::PreparedGeometryHandle> knn_query_prep;
  if (is_knn && !query_is_null && !query_rsg1.empty()) {
    auto hdr_res = geometry_codec::ReadHeader(query_rsg1);
    if (!hdr_res.ok()) {
      return hdr_res.status();
    }
    auto prep_res = MaybePrepareQueryHandle(hdr_res.value(), query_rsg1);
    if (!prep_res.ok()) {
      return prep_res.status();
    }
    knn_query_prep = std::move(prep_res).value();
  }
  const geometry_ops::PreparedPairView prep_view{nullptr, knn_query_prep.get()};

  const uint64_t need =
      is_knn ? sidecar_scan::SaturatingAddU64(limit_, offset_) : 0u;
  std::vector<ResultRow> top_heap;
  if (is_knn) {
    top_heap.reserve(static_cast<size_t>(std::min<uint64_t>(need, 4096u)) + 1u);
  }

  auto push_knn_row = [&](ResultRow&& cand) {
    if (top_heap.size() < need) {
      top_heap.push_back(std::move(cand));
      std::push_heap(top_heap.begin(), top_heap.end(), ResultRowLess);
    } else if (!top_heap.empty() && ResultRowLess(cand, top_heap.front())) {
      std::pop_heap(top_heap.begin(), top_heap.end(), ResultRowLess);
      top_heap.back() = std::move(cand);
      std::push_heap(top_heap.begin(), top_heap.end(), ResultRowLess);
    }
  };

  RocksPerfAccum perf;
  PerfAccumSyncGuard perf_sync{&perf,
                               &perf_io_wait_ms_,
                               &perf_multiget_calls_,
                               &perf_multiget_keys_,
                               &perf_block_cache_hits_,
                               &perf_block_cache_misses_,
                               &perf_storage_bytes_read_};

  Status scan_st = [&]() {
    ScopedRocksPerfGuard perf_guard(telemetry_ != nullptr, &perf);
    return sidecar_scan::RunFullTableFallbackScan(
        *txn_, *table_, exec_ctx_, full_schema_types_, all_col_indices_,
        filter_exec_.get(), /*filter_inside_helper=*/true, &refine_rejected_,
        [&](const std::vector<std::string>& batch_pks,
            const std::vector<std::vector<Value>>& batch_rows,
            const std::vector<uint32_t>& passing_pos) -> Status {
          for (uint32_t pos : passing_pos) {
            const auto& row = batch_rows[pos];
            ResultRow out_row;
            out_row.projected_vals.reserve(projected_col_indices_.size());
            for (uint32_t col_idx : projected_col_indices_) {
              out_row.projected_vals.push_back(row[col_idx]);
            }
            out_row.logical_pk = batch_pks[pos];

            if (!is_knn) {
              results_.push_back(std::move(out_row));
              continue;
            }

            if (query_is_null || indexed_col_idx_ >= row.size() ||
                row[indexed_col_idx_].IsNull()) {
              out_row.metric_is_null = true;
              out_row.metric = 0.0;
            } else {
              const std::string_view row_rsg1 =
                  row[indexed_col_idx_].GetGeometryBytes();
              auto dist_res = (knn_metric_ == SpatialKnnMetric::SPHERICAL)
                                  ? geometry_ops::EvalDistanceSphere(
                                        row_rsg1, query_rsg1, prep_view)
                                  : geometry_ops::EvalDistance(
                                        row_rsg1, query_rsg1, prep_view);
              if (!dist_res.ok()) {
                return dist_res.status();
              }
              if (!dist_res.value().has_value()) {
                out_row.metric_is_null = true;
                out_row.metric = 0.0;
              } else {
                out_row.metric_is_null = false;
                out_row.metric = *dist_res.value();
              }
            }
            push_knn_row(std::move(out_row));
          }
          return Status::Ok();
        });
  }();

  if (!scan_st.ok()) {
    return scan_st;
  }

  if (is_knn) {
    sidecar_scan::FinalizeTopKResults(&top_heap, limit_, offset_,
                                      ResultRowLess);
    results_ = std::move(top_heap);
  }
  return Status::Ok();
}

Status PhysicalSpatialIndexScan::ExecuteSearch() {
  if (table_ == nullptr || txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalSpatialIndexScan missing table or txn");
  }
  if (indexed_col_idx_ >= table_->columns.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalSpatialIndexScan indexed_col_idx out of bounds");
  }
  if (mode_ == SpatialScanMode::KNN_TOPK && knn_query_expr_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalSpatialIndexScan KNN mode missing query");
  }

  auto prefix_res = sidecar_scan::PrepareSidecarScanPrefix(
      *txn_, *table_, /*record_ssi_if_serializable=*/true);
  if (!prefix_res.ok()) {
    return prefix_res.status();
  }
  const auto& prefix = prefix_res.value();

  if (mode_ == SpatialScanMode::KNN_TOPK && limit_ == 0u) {
    return Status::Ok();
  }

  // In `KNN_TOPK` mode, evaluate the query expression first so both index
  // search and exact fallback share the evaluated query bytes.
  bool knn_query_is_null = false;
  std::string knn_query_rsg1;
  GeometryHeader knn_query_hdr{};
  if (mode_ == SpatialScanMode::KNN_TOPK) {
    auto q_res = sidecar_scan::EvalScalarOnce(*knn_query_expr_, exec_ctx_);
    if (!q_res.ok()) {
      return q_res.status();
    }
    const Value& qval = q_res.value();
    if (qval.IsNull()) {
      knn_query_is_null = true;
    } else {
      if (qval.Type().id != TypeId::GEOMETRY) {
        return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                              "spatial KNN query must be GEOMETRY, got {}",
                              qval.Type().Name());
      }
      knn_query_rsg1 = qval.GetGeometryBytes();
      auto hdr_res = geometry_codec::ReadHeader(knn_query_rsg1);
      if (!hdr_res.ok()) {
        return hdr_res.status();
      }
      knn_query_hdr = hdr_res.value();
    }
  }

  if (prefix.is_historical_generation) {
    return ExecuteExactFallback(knn_query_is_null, knn_query_rsg1);
  }

  if (mode_ == SpatialScanMode::KNN_TOPK) {
    if (knn_query_is_null || knn_query_hdr.is_empty()) {
      return ExecuteExactFallback(knn_query_is_null, knn_query_rsg1);
    }
    if (knn_metric_ == SpatialKnnMetric::SPHERICAL &&
        !geometry_ops::CheckGeographicOperand(knn_query_hdr).ok()) {
      return ExecuteExactFallback(/*query_is_null=*/false, knn_query_rsg1);
    }
  }

  SpatialIndexManager* sim = (exec_ctx_ != nullptr)
                                 ? exec_ctx_->services.spatial_index_manager
                                 : nullptr;
  if (sim == nullptr) {
    return ExecuteExactFallback(knn_query_is_null, knn_query_rsg1);
  }

  const uint64_t timeout_ms = (exec_ctx_ != nullptr)
                                  ? exec_ctx_->config.spatial_catchup_timeout_ms
                                  : kDefaultSpatialCatchupTimeoutMs;
  const SessionActivity* activity =
      (exec_ctx_ != nullptr) ? exec_ctx_->services.activity : nullptr;

  auto sidx_res =
      sidecar_scan::TryCatchUpSidecar<SpatialIndexManager, SpatialIndex>(
          sim, index_.index_id, index_.sidecar_artifact_id, txn_->read_ts(),
          timeout_ms, activity);
  if (!sidx_res.ok()) {
    return sidx_res.status();
  }
  auto sidx = std::move(sidx_res).value();
  if (sidx == nullptr) {
    return ExecuteExactFallback(knn_query_is_null, knn_query_rsg1);
  }

  SpatialSearchSnapshot snapshot;
  if (!sidx->SnapshotForSearch(txn_->read_ts(), &snapshot) ||
      snapshot.segment == nullptr ||
      snapshot.indexed_col_idx != indexed_col_idx_) {
    return ExecuteExactFallback(knn_query_is_null, knn_query_rsg1);
  }

  RocksPerfAccum perf;
  PerfAccumSyncGuard perf_sync{&perf,
                               &perf_io_wait_ms_,
                               &perf_multiget_calls_,
                               &perf_multiget_keys_,
                               &perf_block_cache_hits_,
                               &perf_block_cache_misses_,
                               &perf_storage_bytes_read_};

  RyowOverlayState ryow;
  if (Status ryow_st = BuildRyowOverlay(*txn_, *table_, prefix,
                                        full_schema_types_, indexed_col_idx_,
                                        telemetry_ != nullptr, &perf, &ryow);
      !ryow_st.ok()) {
    return ryow_st;
  }
  if (ryow.overflow) {
    return ExecuteExactFallback(knn_query_is_null, knn_query_rsg1);
  }

  const int32_t combined_uniform_srid =
      CombineSridSummary(snapshot.snapshot_uniform_srid, ryow.uniform_srid);
  const BBox2D combined_extent =
      UnionBBox(snapshot.snapshot_extent_bbox, ryow.extent);

  if (mode_ == SpatialScanMode::PREDICATE_FILTER) {
    return SpatialScanExecutionAccess::RunPredicateFilter(
        *this, prefix, snapshot, ryow.live_entries, ryow.superseded_pks,
        ryow.has_empty, combined_uniform_srid, combined_extent, &perf);
  }

  return SpatialScanExecutionAccess::RunKnnTopK(
      *this, prefix, snapshot, ryow.live_entries, ryow.superseded_pks,
      ryow.has_empty, combined_uniform_srid, combined_extent, knn_query_rsg1,
      knn_query_hdr, &perf);
}

void PhysicalSpatialIndexScan::FlushTelemetry() noexcept {
  if (telemetry_flushed_ || telemetry_ == nullptr || plan_node_ == nullptr) {
    return;
  }
  telemetry_flushed_ = true;
  telemetry_->AddSpatialIndexStats(
      plan_node_, rtree_nodes_visited_, bbox_candidates_, delta_scanned_,
      mvcc_filtered_, refine_rejected_, fallback_exact_);
  if (perf_io_wait_ms_ > 0.0 || perf_multiget_calls_ > 0u ||
      perf_multiget_keys_ > 0u || perf_block_cache_hits_ > 0u ||
      perf_block_cache_misses_ > 0u || perf_storage_bytes_read_ > 0u) {
    telemetry_->AddProfileStats(
        plan_node_, perf_io_wait_ms_, /*lock_wait_ms=*/0.0,
        perf_multiget_calls_, perf_multiget_keys_, perf_block_cache_hits_,
        perf_block_cache_misses_, perf_storage_bytes_read_);
  }
}

Result<SourceResult> PhysicalSpatialIndexScan::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalSpatialIndexScan::GetData null chunk");
  }

  if (!executed_) {
    executed_ = true;
    Status st = ExecuteSearch();
    FlushTelemetry();
    if (!st.ok()) {
      return st;
    }
  }

  const bool emit_metric =
      (mode_ == SpatialScanMode::KNN_TOPK) && emit_distance_col_;
  return sidecar_scan::EmitSidecarResultBatch<ResultRow>(
      results_, output_types_, projected_col_indices_, emit_metric, &emit_pos_,
      chunk);
}

void PhysicalSpatialIndexScan::Close() noexcept {
  FlushTelemetry();
  results_.clear();
  results_.shrink_to_fit();
  emit_pos_ = 0;
}

}  // namespace rocksql
