// =============================================================================
// optimizer/cbo/selectivity_spatial.cpp — 2D Spatial Grid Selectivity Estimator
// =============================================================================
//
// Estimates filter selectivity for all 12 GiST/PAX pushable spatial scalar
// predicates (`st_bbox_overlaps`, `st_intersects`, `st_contains`, `st_within`,
// `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`,
// `st_equals`, `st_dwithin`, `st_dwithinsphere`) using compact 2D grid
// histogram statistics stored in `ColumnStats::spatial_stats`.
//
// Design Guarantees:
//   - Works identically on `BoundScalarFuncExpr` (logical/physical) and
//     `PhysicalScalarFuncExpr` via `ExprTraits<ExprT>` (mirroring
//     `selectivity_jsonb.cpp`).
//   - Exact disjointness fast-path against `observed_extent` returns `1 / N`.
//   - Overflow-safe cell edge interpolation handles extreme `DBL_MAX` extents.
//   - Minkowski-sum adjustment expands query windows by half average object
//     width/height for overlap/containment predicates so point queries over
//     wide polygons do not collapse to floor selectivity, while leaving
//     `WITHIN`, `COVERED_BY`, `EQUALS`, `TOUCHES`, and `CROSSES` unexpanded.
//   - Zero double-counting across 2-box antimeridian `ST_DWithinSphere` splits.
//   - Zero `execution/` or `<geos_c.h>` dependencies.
// =============================================================================

#include "optimizer/cbo/selectivity_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "function/scalar_function.hpp"

namespace rocksql::optimizer_detail {
namespace {

// -----------------------------------------------------------------------------
// Spatial Predicate Lookup Table & Argument Normalization
// -----------------------------------------------------------------------------

struct SpatialPredSpec {
  std::string_view func_name;
  size_t arity = 2;
  SpatialPredKind fwd_kind = SpatialPredKind::BBOX_OVERLAPS;
  SpatialPredKind rev_kind = SpatialPredKind::BBOX_OVERLAPS;
};

constexpr std::array<SpatialPredSpec, 12> kSpatialPredTable = {{
    {"st_bbox_overlaps", 2, SpatialPredKind::BBOX_OVERLAPS,
     SpatialPredKind::BBOX_OVERLAPS},
    {"st_intersects", 2, SpatialPredKind::INTERSECTS,
     SpatialPredKind::INTERSECTS},
    {"st_contains", 2, SpatialPredKind::CONTAINS, SpatialPredKind::WITHIN},
    {"st_within", 2, SpatialPredKind::WITHIN, SpatialPredKind::CONTAINS},
    {"st_covers", 2, SpatialPredKind::COVERS, SpatialPredKind::COVERED_BY},
    {"st_coveredby", 2, SpatialPredKind::COVERED_BY, SpatialPredKind::COVERS},
    {"st_touches", 2, SpatialPredKind::TOUCHES, SpatialPredKind::TOUCHES},
    {"st_crosses", 2, SpatialPredKind::CROSSES, SpatialPredKind::CROSSES},
    {"st_overlaps", 2, SpatialPredKind::OVERLAPS, SpatialPredKind::OVERLAPS},
    {"st_equals", 2, SpatialPredKind::EQUALS, SpatialPredKind::EQUALS},
    {"st_dwithin", 3, SpatialPredKind::DWITHIN, SpatialPredKind::DWITHIN},
    {"st_dwithinsphere", 3, SpatialPredKind::DWITHIN_SPHERE,
     SpatialPredKind::DWITHIN_SPHERE},
}};

[[nodiscard]] const SpatialPredSpec* LookupSpatialPredSpec(
    std::string_view func_name) noexcept {
  for (const SpatialPredSpec& spec : kSpatialPredTable) {
    if (spec.func_name == func_name) {
      return &spec;
    }
  }
  return nullptr;
}

[[nodiscard]] double SpatialPredicateHeuristic(SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::INTERSECTS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return 0.05;

    case SpatialPredKind::CONTAINS:
    case SpatialPredKind::WITHIN:
    case SpatialPredKind::COVERS:
    case SpatialPredKind::COVERED_BY:
    case SpatialPredKind::TOUCHES:
    case SpatialPredKind::CROSSES:
    case SpatialPredKind::OVERLAPS:
      return 0.02;

    case SpatialPredKind::EQUALS:
      return 0.005;
  }
  return 0.05;
}

[[nodiscard]] double SpatialTopologicalFactor(SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::EQUALS:
      return 0.25;

    case SpatialPredKind::TOUCHES:
    case SpatialPredKind::CROSSES:
      return 0.50;

    case SpatialPredKind::CONTAINS:
    case SpatialPredKind::WITHIN:
    case SpatialPredKind::COVERS:
    case SpatialPredKind::COVERED_BY:
      return 0.75;

    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::INTERSECTS:
    case SpatialPredKind::OVERLAPS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return 1.0;
  }
  return 1.0;
}

[[nodiscard]] bool ShouldApplyMinkowskiExpansion(
    SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::CONTAINS:
    case SpatialPredKind::COVERS:
    case SpatialPredKind::INTERSECTS:
    case SpatialPredKind::OVERLAPS:
    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return true;

    case SpatialPredKind::WITHIN:
    case SpatialPredKind::COVERED_BY:
    case SpatialPredKind::EQUALS:
    case SpatialPredKind::TOUCHES:
    case SpatialPredKind::CROSSES:
      return false;
  }
  return false;
}

// Unwraps identity or widening unconstrained `GEOMETRY` casts (`GEOMETRY(T, S)`
// -> `GEOMETRY` or identical typmod) while refusing narrowing typmod casts
// that enforce subtype/SRID validation at runtime.
template <typename ExprT>
[[nodiscard]] const typename ExprTraits<ExprT>::ColumnRef*
StripIdentityGeometryCastAndMatchColT(const ExprT* expr) noexcept {
  using ET = ExprTraits<ExprT>;
  while (expr != nullptr && expr->kind == ET::Kind::CAST) {
    const auto* cast = static_cast<const typename ET::Cast*>(expr);
    if (cast->arg != nullptr &&
        cast->arg->return_type.id == TypeId::GEOMETRY &&
        cast->return_type.id == TypeId::GEOMETRY &&
        (cast->return_type == cast->arg->return_type ||
         (cast->return_type.GeomSubtype() == GeometrySubtype::ANY &&
          cast->return_type.GeomSrid() == 0))) {
      expr = cast->arg.get();
    } else {
      break;
    }
  }
  if (expr != nullptr && expr->kind == ET::Kind::COLUMN_REF &&
      expr->return_type.id == TypeId::GEOMETRY) {
    return static_cast<const typename ET::ColumnRef*>(expr);
  }
  return nullptr;
}

[[nodiscard]] std::optional<double> ExtractNumericRadius(
    const Value& v) noexcept {
  switch (v.Type().id) {
    case TypeId::FLOAT8:
      return v.GetFloat8();
    case TypeId::INT4:
      return static_cast<double>(v.GetInt4());
    case TypeId::INT8:
      return static_cast<double>(v.GetInt8());
    case TypeId::NUMERIC: {
      const double denom = std::pow(10.0, static_cast<int>(v.Type().scale));
      if (denom <= 0.0 || !std::isfinite(denom)) {
        return std::nullopt;
      }
      return static_cast<double>(v.GetNumeric()) / denom;
    }
    default:
      return std::nullopt;
  }
}

// -----------------------------------------------------------------------------
// Overflow-Safe 2D Grid Geometry Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] bool IsFiniteNonInvertedBBox(const BBox2D& b) noexcept {
  return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
         std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
         b.min_x <= b.max_x && b.min_y <= b.max_y;
}

[[nodiscard]] bool HasValidSpatialGrid(const SpatialColumnStats& ss) noexcept {
  if (ss.sampled_non_empty == 0u || ss.grid_nx == 0u || ss.grid_ny == 0u ||
      ss.grid_nx > kMaxSpatialGridDim || ss.grid_ny > kMaxSpatialGridDim) {
    return false;
  }
  const size_t expected_cells =
      static_cast<size_t>(ss.grid_nx) * static_cast<size_t>(ss.grid_ny);
  if (ss.cell_counts.size() != expected_cells) {
    return false;
  }
  if (!IsFiniteNonInvertedBBox(ss.observed_extent) ||
      !IsFiniteNonInvertedBBox(ss.grid_extent)) {
    return false;
  }
  if (!std::isfinite(ss.avg_bbox_width) || ss.avg_bbox_width < 0.0 ||
      !std::isfinite(ss.avg_bbox_height) || ss.avg_bbox_height < 0.0) {
    return false;
  }
  for (float c : ss.cell_counts) {
    if (!std::isfinite(c) || c < 0.0f) {
      return false;
    }
  }
  return true;
}

// Overflow-safe linear interpolation for grid cell boundary coordinates.
// Avoids `(hi - lo)` overflow when `lo == -DBL_MAX` and `hi == DBL_MAX`.
[[nodiscard]] double GridEdge(double lo, double hi, uint32_t idx,
                              uint32_t dim) noexcept {
  if (lo == hi) {
    return lo;
  }
  if (idx == 0u) {
    return lo;
  }
  if (idx >= dim) {
    return hi;
  }
  const double t = static_cast<double>(idx) / static_cast<double>(dim);
  return lo * (1.0 - t) + hi * t;
}

// Returns the fraction `[0, 1]` of cell interval `[c_lo, c_hi]` covered by
// query interval `[q_lo, q_hi]`. Adjacent boundary-touching intervals return
// `0.0` so shared cell edges are never double-counted, while degenerate 1-point
// grid axes (`c_hi <= c_lo`) return `1.0` when covered.
[[nodiscard]] double AxisOverlapFraction(double q_lo, double q_hi, double c_lo,
                                         double c_hi) noexcept {
  if (q_hi < c_lo || q_lo > c_hi) {
    return 0.0;
  }
  if (c_hi <= c_lo) {
    return 1.0;
  }
  const double ov_lo = std::max(q_lo, c_lo);
  const double ov_hi = std::min(q_hi, c_hi);
  if (ov_hi <= ov_lo) {
    return 0.0;
  }

  double ov_w = ov_hi - ov_lo;
  double c_w = c_hi - c_lo;
  if (!std::isfinite(ov_w) || !std::isfinite(c_w)) {
    ov_w = ov_hi * 0.5 - ov_lo * 0.5;
    c_w = c_hi * 0.5 - c_lo * 0.5;
  }
  if (!std::isfinite(ov_w) || !std::isfinite(c_w) || c_w <= 0.0) {
    return 0.0;
  }
  return std::clamp(ov_w / c_w, 0.0, 1.0);
}

[[nodiscard]] BBox2D ApplyMinkowskiExpansion(const BBox2D& box, double half_w,
                                             double half_h,
                                             bool clamp_geographic) noexcept {
  double min_x = box.min_x - half_w;
  double max_x = box.max_x + half_w;
  double min_y = box.min_y - half_h;
  double max_y = box.max_y + half_h;
  if (!std::isfinite(min_x) || !std::isfinite(max_x) ||
      !std::isfinite(min_y) || !std::isfinite(max_y)) {
    return box;
  }
  if (clamp_geographic) {
    min_x = std::clamp(min_x, -180.0, 180.0);
    max_x = std::clamp(max_x, -180.0, 180.0);
    min_y = std::clamp(min_y, -90.0, 90.0);
    max_y = std::clamp(max_y, -90.0, 90.0);
  }
  if (min_x > max_x || min_y > max_y) {
    return box;
  }
  return BBox2D{min_x, min_y, max_x, max_y};
}

[[nodiscard]] double AccumulateGridOverlapMass(
    const SpatialColumnStats& ss, const std::array<BBox2D, 2>& boxes,
    size_t box_count) noexcept {
  const uint32_t nx = ss.grid_nx;
  const uint32_t ny = ss.grid_ny;
  const double gx0 = ss.grid_extent.min_x;
  const double gx1 = ss.grid_extent.max_x;
  const double gy0 = ss.grid_extent.min_y;
  const double gy1 = ss.grid_extent.max_y;

  // Detect exact 2-box antimeridian splits sharing identical Y bounds so we can
  // compute exact 1D X-interval union even if Minkowski expansion makes the two
  // boxes touch or overlap inside a cell.
  const bool same_y_split = (box_count == 2u) &&
                            (boxes[0].min_y == boxes[1].min_y) &&
                            (boxes[0].max_y == boxes[1].max_y);

  double accum_mass = 0.0;
  for (uint32_t iy = 0; iy < ny; ++iy) {
    const double cy0 = GridEdge(gy0, gy1, iy, ny);
    const double cy1 = GridEdge(gy0, gy1, iy + 1u, ny);

    double fy0 = AxisOverlapFraction(boxes[0].min_y, boxes[0].max_y, cy0, cy1);
    double fy1 =
        (box_count == 2u && !same_y_split)
            ? AxisOverlapFraction(boxes[1].min_y, boxes[1].max_y, cy0, cy1)
            : fy0;
    if (fy0 == 0.0 && (box_count < 2u || fy1 == 0.0)) {
      continue;
    }

    const size_t row_off = static_cast<size_t>(iy) * static_cast<size_t>(nx);
    for (uint32_t ix = 0; ix < nx; ++ix) {
      const float count = ss.cell_counts[row_off + static_cast<size_t>(ix)];
      if (count <= 0.0f) {
        continue;
      }
      const double cx0 = GridEdge(gx0, gx1, ix, nx);
      const double cx1 = GridEdge(gx0, gx1, ix + 1u, nx);

      double cell_frac = 0.0;
      if (box_count == 1u) {
        const double fx =
            AxisOverlapFraction(boxes[0].min_x, boxes[0].max_x, cx0, cx1);
        cell_frac = fx * fy0;
      } else if (same_y_split) {
        const double fx0 =
            AxisOverlapFraction(boxes[0].min_x, boxes[0].max_x, cx0, cx1);
        const double fx1 =
            AxisOverlapFraction(boxes[1].min_x, boxes[1].max_x, cx0, cx1);
        double fx_union = fx0 + fx1;
        const double ov_lo = std::max(boxes[0].min_x, boxes[1].min_x);
        const double ov_hi = std::min(boxes[0].max_x, boxes[1].max_x);
        if (ov_hi > ov_lo) {
          fx_union -= AxisOverlapFraction(ov_lo, ov_hi, cx0, cx1);
        }
        cell_frac = std::clamp(fx_union, 0.0, 1.0) * fy0;
      } else {
        const double fx0 =
            AxisOverlapFraction(boxes[0].min_x, boxes[0].max_x, cx0, cx1);
        const double fx1 =
            AxisOverlapFraction(boxes[1].min_x, boxes[1].max_x, cx0, cx1);
        cell_frac = std::clamp(fx0 * fy0 + fx1 * fy1, 0.0, 1.0);
      }

      if (cell_frac > 0.0) {
        accum_mass += static_cast<double>(count) * cell_frac;
      }
    }
  }

  return std::clamp(accum_mass, 0.0, static_cast<double>(ss.sampled_non_empty));
}

// -----------------------------------------------------------------------------
// Shared Template Implementation (`BoundExpr` & `PhysicalExpr`)
// -----------------------------------------------------------------------------

template <typename Traits>
std::optional<double> TryEstimateSpatialFuncSelectivityT(
    const typename Traits::Expr::ScalarFunc& sf,
    const typename Traits::Map& col_sources,
    const SelectivityConfig& sel_cfg) {
  using ET = typename Traits::Expr;
  if (sf.func == nullptr) {
    return std::nullopt;
  }

  const SpatialPredSpec* spec = LookupSpatialPredSpec(sf.func->name);
  if (spec == nullptr || sf.args.size() != spec->arity) {
    return std::nullopt;
  }
  for (const auto& arg : sf.args) {
    if (arg == nullptr) {
      return std::nullopt;
    }
  }

  const typename ET::Expr* radius_expr = nullptr;
  if (spec->arity == 3u) {
    radius_expr = sf.args[2].get();
    if (HasLocalColumnRef(radius_expr)) {
      return std::nullopt;
    }
  }

  const typename ET::Expr* arg0 = sf.args[0].get();
  const typename ET::Expr* arg1 = sf.args[1].get();
  const typename ET::ColumnRef* col_ref = nullptr;
  const typename ET::Expr* query_expr = nullptr;
  SpatialPredKind kind = spec->fwd_kind;

  if (const auto* c0 = StripIdentityGeometryCastAndMatchColT(arg0);
      c0 != nullptr && arg1->return_type.id == TypeId::GEOMETRY &&
      !HasLocalColumnRef(arg1)) {
    col_ref = c0;
    query_expr = arg1;
    kind = spec->fwd_kind;
  } else if (const auto* c1 = StripIdentityGeometryCastAndMatchColT(arg1);
             c1 != nullptr && arg0->return_type.id == TypeId::GEOMETRY &&
             !HasLocalColumnRef(arg0)) {
    col_ref = c1;
    query_expr = arg0;
    kind = spec->rev_kind;
  } else {
    return std::nullopt;
  }

  const ColumnStatSource* src = nullptr;
  typename Traits::Key key{};
  if (Traits::ExtractKey(*col_ref, &key)) {
    src = Traits::Find(key, col_sources);
  }
  const ColumnStats* cs = (src != nullptr && src->col_stats != nullptr)
                              ? src->col_stats.get()
                              : nullptr;
  const double table_rows =
      (src != nullptr) ? InferTableRows(*src) : CostModel::kDefaultTableRows;
  const double null_frac =
      (cs != nullptr) ? std::clamp(cs->null_frac, 0.0, 1.0) : 0.0;
  const double non_null = std::clamp(1.0 - null_frac, 0.0, 1.0);
  const double floor_sel = std::clamp(1.0 / std::max(table_rows, 1.0), 0.0, 1.0);
  const double clamped_floor = std::min(floor_sel, non_null);
  const double heuristic = non_null * SpatialPredicateHeuristic(kind);

  const std::optional<Value> query_val =
      ResolveConstantOrSampleParam(query_expr, sel_cfg.sample_params);
  const std::optional<Value> radius_val =
      (radius_expr != nullptr)
          ? ResolveConstantOrSampleParam(radius_expr, sel_cfg.sample_params)
          : std::nullopt;

  // SQL NULL query or radius always evaluates to SQL NULL (zero matches).
  if (query_val.has_value() && query_val->IsNull()) {
    return clamped_floor;
  }

  double radius = 0.0;
  bool radius_is_pos_inf = false;
  if (radius_val.has_value()) {
    if (radius_val->IsNull()) {
      return clamped_floor;
    }
    const std::optional<double> r_opt = ExtractNumericRadius(*radius_val);
    if (!r_opt.has_value()) {
      return heuristic;
    }
    radius = *r_opt;
    if (std::isnan(radius)) {
      return non_null * 0.05;
    }
    if (radius < 0.0) {
      return clamped_floor;
    }
    if (std::isinf(radius)) {
      radius_is_pos_inf = true;
    }
  }

  if (!query_val.has_value() || query_val->Type().id != TypeId::GEOMETRY) {
    return heuristic;
  }

  const Result<GeometryHeader> hdr_res =
      geometry_codec::ReadHeader(query_val->GetGeometryBytes());
  if (!hdr_res.ok()) {
    return heuristic;
  }
  const GeometryHeader& qhdr = hdr_res.value();

  // `EMPTY` query check precedes `+Inf` radius so `ST_DWithin(g, 'POINT EMPTY',
  // 'Infinity')` returns floor selectivity rather than `1 - null_frac`.
  if (qhdr.is_empty()) {
    if (kind == SpatialPredKind::EQUALS) {
      if (cs != nullptr && cs->spatial_stats.has_value()) {
        const SpatialColumnStats& ss = *cs->spatial_stats;
        const double total_sampled = static_cast<double>(ss.sampled_non_empty) +
                                     static_cast<double>(ss.sampled_empty);
        if (total_sampled > 0.0) {
          const double empty_sel =
              (static_cast<double>(ss.sampled_empty) / total_sampled) *
              non_null;
          return std::clamp(empty_sel, clamped_floor, non_null);
        }
      }
      return non_null * 0.005;
    }
    return clamped_floor;
  }

  if (spec->arity == 3u) {
    if (!radius_val.has_value()) {
      return heuristic;
    }
    if (radius_is_pos_inf) {
      if (cs != nullptr && cs->spatial_stats.has_value() &&
          cs->spatial_stats->sampled_non_empty == 0u &&
          cs->spatial_stats->sampled_empty > 0u) {
        return clamped_floor;
      }
      return non_null;
    }
  }

  if (cs == nullptr || !cs->spatial_stats.has_value()) {
    return heuristic;
  }
  const SpatialColumnStats& ss = *cs->spatial_stats;
  if (ss.sampled_non_empty == 0u) {
    return (ss.sampled_empty > 0u) ? clamped_floor : heuristic;
  }
  if (!HasValidSpatialGrid(ss) || !IsFiniteNonInvertedBBox(qhdr.bbox)) {
    return heuristic;
  }

  std::array<BBox2D, 2> query_boxes{};
  size_t box_count = 0;
  if (kind == SpatialPredKind::DWITHIN) {
    const std::optional<BBox2D> expanded =
        ExpandBBoxEuclidean(qhdr.bbox, radius);
    if (!expanded.has_value()) {
      return heuristic;
    }
    query_boxes[0] = *expanded;
    box_count = 1u;
  } else if (kind == SpatialPredKind::DWITHIN_SPHERE) {
    box_count = ExpandBBoxSpherical(qhdr.bbox, radius, &query_boxes);
    if (box_count == 0u) {
      return heuristic;
    }
  } else {
    query_boxes[0] = qhdr.bbox;
    box_count = 1u;
  }

  // Exact disjointness fast-path against raw union `observed_extent`.
  bool overlaps_observed = false;
  for (size_t b = 0; b < box_count; ++b) {
    if (BBoxOverlaps(query_boxes[b], ss.observed_extent)) {
      overlaps_observed = true;
      break;
    }
  }
  if (!overlaps_observed) {
    return clamped_floor;
  }

  // Minkowski-sum adjustment so point/tiny queries over wide polygons capture
  // expected overlap mass rather than collapsing to zero area.
  if (ShouldApplyMinkowskiExpansion(kind) &&
      (ss.avg_bbox_width > 0.0 || ss.avg_bbox_height > 0.0)) {
    const double half_w = 0.5 * ss.avg_bbox_width;
    const double half_h = 0.5 * ss.avg_bbox_height;
    const bool clamp_geo = (kind == SpatialPredKind::DWITHIN_SPHERE);
    for (size_t b = 0; b < box_count; ++b) {
      query_boxes[b] =
          ApplyMinkowskiExpansion(query_boxes[b], half_w, half_h, clamp_geo);
    }
  }

  const double accum_mass =
      AccumulateGridOverlapMass(ss, query_boxes, box_count);
  const double total_sampled = static_cast<double>(ss.sampled_non_empty) +
                               static_cast<double>(ss.sampled_empty);
  const double raw_sel =
      (accum_mass / total_sampled) * non_null * SpatialTopologicalFactor(kind);
  return std::clamp(raw_sel, clamped_floor, non_null);
}

}  // namespace

std::optional<double> TryEstimateSpatialFuncSelectivity(
    const BoundScalarFuncExpr& sf, const std::vector<ColumnStatSource>& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateSpatialFuncSelectivityT<PhysicalColLookup>(sf, sources,
                                                                 sel_cfg);
}

std::optional<double> TryEstimateSpatialFuncSelectivity(
    const PhysicalScalarFuncExpr& sf,
    const std::vector<ColumnStatSource>& sources, SelectivityConfig sel_cfg) {
  return TryEstimateSpatialFuncSelectivityT<PhysicalExprColLookup>(sf, sources,
                                                                     sel_cfg);
}

std::optional<double> TryEstimateSpatialFuncSelectivity(
    const BoundScalarFuncExpr& sf, const LogicalColumnStatMap& sources,
    SelectivityConfig sel_cfg) {
  return TryEstimateSpatialFuncSelectivityT<LogicalColLookup>(sf, sources,
                                                                sel_cfg);
}

}  // namespace rocksql::optimizer_detail
