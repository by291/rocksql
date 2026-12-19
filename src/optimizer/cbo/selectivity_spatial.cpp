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
#include <numbers>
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
// Spatial Predicate Argument Normalization & Selectivity Heuristics
// -----------------------------------------------------------------------------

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

[[nodiscard]] bool IsContainmentPredKind(SpatialPredKind kind) noexcept {
  switch (kind) {
    case SpatialPredKind::CONTAINS:
    case SpatialPredKind::COVERS:
    case SpatialPredKind::WITHIN:
    case SpatialPredKind::COVERED_BY:
      return true;

    case SpatialPredKind::BBOX_OVERLAPS:
    case SpatialPredKind::INTERSECTS:
    case SpatialPredKind::TOUCHES:
    case SpatialPredKind::CROSSES:
    case SpatialPredKind::OVERLAPS:
    case SpatialPredKind::EQUALS:
    case SpatialPredKind::DWITHIN:
    case SpatialPredKind::DWITHIN_SPHERE:
      return false;
  }
  return false;
}

// Per-axis within-cell coincidence probability used for zero-width
// point-vs-point joins when `delta == 0.0` (e.g., `ST_Intersects(pt_a, pt_b)`
// or `ST_Equals(pt_a, pt_b)`), avoiding an analytical zero across overlapping
// cells (`0.01 * 0.01 = 1e-4` within a shared cell).
inline constexpr double kPointAxisMatchFactor = 0.01;
inline constexpr double kMetersPerDegree = 111194.9;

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

// Tail term in the closed-form difference-of-uniforms CDF
// `Phi(wa, wb, s) = wa * wb - 0.5 * NegTail(wa, wb, s)`.
[[nodiscard]] double DifferenceUniformNegTail(double wa, double wb,
                                              double s) noexcept {
  const double t1 = std::max(0.0, wa - s);
  const double t2 = std::max(0.0, -s);
  const double t3 = std::max(0.0, wa - wb - s);
  const double t4 = std::max(0.0, -wb - s);
  return t1 * t1 - t2 * t2 - t3 * t3 + t4 * t4;
}

// Exact analytical probability `P(|X_A - X_B| <= delta)` for independent
// `X_A ~ Uniform[a0, a1]` and `X_B ~ Uniform[b0, b1]` with `delta >= 0`.
// Rescales coordinates when widths or gaps risk IEEE-754 overflow or underflow,
// and handles degenerate zero-width intervals exactly.
[[nodiscard]] double IntervalProximityProb(double a0, double a1, double b0,
                                           double b1, double delta) noexcept {
  if (!std::isfinite(a0) || !std::isfinite(a1) || !std::isfinite(b0) ||
      !std::isfinite(b1) || std::isnan(delta) || delta < 0.0) {
    return 0.0;
  }
  if (std::isinf(delta)) {
    return 1.0;
  }
  if (a1 < b0 && delta < (b0 - a1)) {
    return 0.0;
  }
  if (b1 < a0 && delta < (a0 - b1)) {
    return 0.0;
  }

  const double max_dist_ab = a1 - b0;
  const double max_dist_ba = b1 - a0;
  if (std::isfinite(max_dist_ab) && std::isfinite(max_dist_ba) &&
      delta >= std::max(max_dist_ab, max_dist_ba)) {
    return 1.0;
  }

  double w_a = a1 - a0;
  double w_b = b1 - b0;
  double d = a0 - b0;
  double del = delta;
  if (!std::isfinite(w_a) || !std::isfinite(w_b) || !std::isfinite(d)) {
    const double coord_scale =
        std::max({std::abs(a0), std::abs(a1), std::abs(b0), std::abs(b1),
                  delta});
    if (!std::isfinite(coord_scale) || coord_scale <= 0.0) {
      return 0.0;
    }
    const double sa0 = a0 / coord_scale;
    const double sa1 = a1 / coord_scale;
    const double sb0 = b0 / coord_scale;
    const double sb1 = b1 / coord_scale;
    w_a = sa1 - sa0;
    w_b = sb1 - sb0;
    d = sa0 - sb0;
    del = delta / coord_scale;
    if (!std::isfinite(w_a) || !std::isfinite(w_b) || !std::isfinite(d) ||
        !std::isfinite(del)) {
      return 0.0;
    }
  }

  w_a = std::max(0.0, w_a);
  w_b = std::max(0.0, w_b);
  if (w_a == 0.0 && w_b == 0.0) {
    return (std::abs(d) <= del) ? 1.0 : 0.0;
  }
  if (w_a == 0.0) {
    const double lo = std::max(0.0, d - del);
    const double hi = std::min(w_b, d + del);
    if (hi <= lo) {
      return 0.0;
    }
    return std::clamp((hi - lo) / w_b, 0.0, 1.0);
  }
  if (w_b == 0.0) {
    const double lo = std::max(0.0, -d - del);
    const double hi = std::min(w_a, -d + del);
    if (hi <= lo) {
      return 0.0;
    }
    return std::clamp((hi - lo) / w_a, 0.0, 1.0);
  }

  // Normalize widths and offsets to `[0, 1]` before squaring so `s^2` and
  // `w_a * w_b` never overflow or underflow.
  const double dim_scale = std::max({w_a, w_b, std::abs(d), del});
  if (!std::isfinite(dim_scale) || dim_scale <= 0.0) {
    return 0.0;
  }
  const double wa = w_a / dim_scale;
  const double wb = w_b / dim_scale;
  const double ds = d / dim_scale;
  const double dn = del / dim_scale;
  if (wa <= 0.0 && wb <= 0.0) {
    return (std::abs(ds) <= dn) ? 1.0 : 0.0;
  }
  const double area = wa * wb;
  if (area <= 0.0 || !std::isfinite(area)) {
    if (wa <= 0.0) {
      const double lo = std::max(0.0, ds - dn);
      const double hi = std::min(wb, ds + dn);
      return (hi <= lo) ? 0.0 : std::clamp((hi - lo) / wb, 0.0, 1.0);
    }
    const double lo = std::max(0.0, -ds - dn);
    const double hi = std::min(wa, -ds + dn);
    return (hi <= lo) ? 0.0 : std::clamp((hi - lo) / wa, 0.0, 1.0);
  }

  const double s_lo = -dn - ds;
  const double s_hi = dn - ds;
  const double num = 0.5 * (DifferenceUniformNegTail(wa, wb, s_lo) -
                            DifferenceUniformNegTail(wa, wb, s_hi));
  if (!std::isfinite(num)) {
    return 0.0;
  }
  return std::clamp(num / area, 0.0, 1.0);
}

// Symmetric within-cell coincidence probability for zero-tolerance (`delta == 0`)
// point-vs-point joins across intervals `[a0, a1]` and `[b0, b1]`.
[[nodiscard]] double PointAxisMatchProb(double a0, double a1, double b0,
                                        double b1) noexcept {
  if (a1 < b0 || b1 < a0) {
    return 0.0;
  }
  if (a0 == a1 && b0 == b1) {
    return (a0 == b0) ? 1.0 : 0.0;
  }
  if (a0 == a1 || b0 == b1) {
    return kPointAxisMatchFactor;
  }
  const double frac_ab = AxisOverlapFraction(a0, a1, b0, b1);
  const double frac_ba = AxisOverlapFraction(b0, b1, a0, a1);
  return std::clamp(std::min(frac_ab, frac_ba) * kPointAxisMatchFactor, 0.0,
                    1.0);
}

[[nodiscard]] double CellAxisProximityProb(double a0, double a1, double b0,
                                           double b1, double delta) noexcept {
  if (delta == 0.0) {
    return PointAxisMatchProb(a0, a1, b0, b1);
  }
  return IntervalProximityProb(a0, a1, b0, b1, delta);
}

// -----------------------------------------------------------------------------
// Shared Template Implementation (`BoundExpr` & `PhysicalExpr`)
// -----------------------------------------------------------------------------

// Estimates col-vs-col spatial join selectivity via closed-form separable 2D
// Grid x 2D Grid convolution over two distinct geometry columns.
template <typename Traits>
double EstimateSpatialJoinGridSelectivityT(
    const typename Traits::Expr::ColumnRef& col_a,
    const typename Traits::Expr::ColumnRef& col_b, SpatialPredKind kind,
    const typename Traits::Expr::Expr* radius_expr,
    const typename Traits::Map& col_sources,
    const SelectivityConfig& sel_cfg) {
  const ColumnStatSource* src_a = nullptr;
  const ColumnStatSource* src_b = nullptr;
  typename Traits::Key key_a{};
  typename Traits::Key key_b{};
  if (Traits::ExtractKey(col_a, &key_a)) {
    src_a = Traits::Find(key_a, col_sources);
  }
  if (Traits::ExtractKey(col_b, &key_b)) {
    src_b = Traits::Find(key_b, col_sources);
  }

  const ColumnStats* cs_a = (src_a != nullptr && src_a->col_stats != nullptr)
                                ? src_a->col_stats.get()
                                : nullptr;
  const ColumnStats* cs_b = (src_b != nullptr && src_b->col_stats != nullptr)
                                ? src_b->col_stats.get()
                                : nullptr;

  const double p_a =
      (cs_a != nullptr) ? std::clamp(1.0 - cs_a->null_frac, 0.0, 1.0) : 1.0;
  const double p_b =
      (cs_b != nullptr) ? std::clamp(1.0 - cs_b->null_frac, 0.0, 1.0) : 1.0;
  const double non_null = std::clamp(p_a * p_b, 0.0, 1.0);
  if (non_null <= 0.0) {
    return 0.0;
  }

  const bool has_rows_a =
      (src_a != nullptr && src_a->table_stats != nullptr &&
       src_a->table_stats->row_count > 0u);
  const bool has_rows_b =
      (src_b != nullptr && src_b->table_stats != nullptr &&
       src_b->table_stats->row_count > 0u);
  double raw_floor = 1e-6;
  if (has_rows_a && has_rows_b) {
    const double prod =
        std::max(1.0, InferTableRows(*src_a) * InferTableRows(*src_b));
    raw_floor = std::isfinite(prod) ? std::max(1e-7, 1.0 / prod) : 1e-7;
  }
  const double clamped_floor = std::min(non_null, raw_floor);
  const double heuristic = non_null * SpatialPredicateHeuristic(kind);

  double radius = 0.0;
  if (radius_expr != nullptr) {
    if (HasLocalColumnRef(radius_expr)) {
      return heuristic;
    }
    const std::optional<Value> radius_val =
        ResolveConstantOrSampleParam(radius_expr, sel_cfg.sample_params);
    if (!radius_val.has_value()) {
      return heuristic;
    }
    if (radius_val->IsNull()) {
      return clamped_floor;
    }
    const std::optional<double> r_opt = ExtractNumericRadius(*radius_val);
    if (!r_opt.has_value() || std::isnan(*r_opt)) {
      return heuristic;
    }
    radius = *r_opt;
    if (radius < 0.0) {
      return clamped_floor;
    }
    if (std::isinf(radius)) {
      double ne_a = 1.0;
      double ne_b = 1.0;
      if (cs_a != nullptr && cs_a->spatial_stats.has_value()) {
        const SpatialColumnStats& ss = *cs_a->spatial_stats;
        const double total = static_cast<double>(ss.sampled_non_empty) +
                             static_cast<double>(ss.sampled_empty);
        if (total > 0.0) {
          ne_a = static_cast<double>(ss.sampled_non_empty) / total;
        }
      }
      if (cs_b != nullptr && cs_b->spatial_stats.has_value()) {
        const SpatialColumnStats& ss = *cs_b->spatial_stats;
        const double total = static_cast<double>(ss.sampled_non_empty) +
                             static_cast<double>(ss.sampled_empty);
        if (total > 0.0) {
          ne_b = static_cast<double>(ss.sampled_non_empty) / total;
        }
      }
      return std::clamp(non_null * ne_a * ne_b, clamped_floor, non_null);
    }
  }

  if (cs_a == nullptr || !cs_a->spatial_stats.has_value() || cs_b == nullptr ||
      !cs_b->spatial_stats.has_value()) {
    return heuristic;
  }
  const SpatialColumnStats& ss_a = *cs_a->spatial_stats;
  const SpatialColumnStats& ss_b = *cs_b->spatial_stats;
  const double total_a = static_cast<double>(ss_a.sampled_non_empty) +
                         static_cast<double>(ss_a.sampled_empty);
  const double total_b = static_cast<double>(ss_b.sampled_non_empty) +
                         static_cast<double>(ss_b.sampled_empty);
  if (total_a <= 0.0 || total_b <= 0.0) {
    return heuristic;
  }

  const double empty_frac_a = static_cast<double>(ss_a.sampled_empty) / total_a;
  const double empty_frac_b = static_cast<double>(ss_b.sampled_empty) / total_b;
  if (ss_a.sampled_non_empty == 0u || ss_b.sampled_non_empty == 0u) {
    if (kind == SpatialPredKind::EQUALS) {
      return std::clamp(non_null * empty_frac_a * empty_frac_b, clamped_floor,
                        non_null);
    }
    return clamped_floor;
  }
  if (!HasValidSpatialGrid(ss_a) || !HasValidSpatialGrid(ss_b)) {
    return heuristic;
  }

  // Global `observed_extent` disjointness fast path.
  std::array<BBox2D, 2> expanded_a{};
  size_t expanded_count = 0;
  bool check_disjoint = true;
  if (kind == SpatialPredKind::DWITHIN) {
    const std::optional<BBox2D> exp =
        ExpandBBoxEuclidean(ss_a.observed_extent, radius);
    if (exp.has_value()) {
      expanded_a[0] = *exp;
      expanded_count = 1u;
    } else {
      // Extreme finite radius overflowed bounding box expansion; let the
      // overflow-safe grid convolution evaluate it directly.
      check_disjoint = false;
    }
  } else if (kind == SpatialPredKind::DWITHIN_SPHERE) {
    expanded_count =
        ExpandBBoxSpherical(ss_a.observed_extent, radius, &expanded_a);
    if (expanded_count == 0u) {
      return heuristic;
    }
  } else {
    expanded_a[0] = ss_a.observed_extent;
    expanded_count = 1u;
  }

  if (check_disjoint) {
    bool overlaps_observed = false;
    for (size_t b = 0; b < expanded_count; ++b) {
      if (BBoxOverlaps(expanded_a[b], ss_b.observed_extent)) {
        overlaps_observed = true;
        break;
      }
    }
    if (!overlaps_observed) {
      const double empty_eq =
          (kind == SpatialPredKind::EQUALS && ss_a.sampled_empty > 0u &&
           ss_b.sampled_empty > 0u)
              ? (non_null * empty_frac_a * empty_frac_b)
              : 0.0;
      return std::clamp(empty_eq, clamped_floor, non_null);
    }
  }

  // Minkowski half-tolerance along each axis (computed by halving before
  // summing to avoid overflow on extreme finite object widths).
  const bool is_sphere = (kind == SpatialPredKind::DWITHIN_SPHERE);
  double delta_x = 0.0;
  double delta_y = 0.0;
  if (is_sphere) {
    const double ov_min_y =
        std::max(ss_a.observed_extent.min_y, ss_b.observed_extent.min_y);
    const double ov_max_y =
        std::min(ss_a.observed_extent.max_y, ss_b.observed_extent.max_y);
    const double mid_lat =
        std::clamp((ov_min_y <= ov_max_y)
                       ? (0.5 * ov_min_y + 0.5 * ov_max_y)
                       : (0.25 * (ss_a.observed_extent.min_y +
                                  ss_a.observed_extent.max_y +
                                  ss_b.observed_extent.min_y +
                                  ss_b.observed_extent.max_y)),
                   -90.0, 90.0);
    const double cos_lat =
        std::max(0.01, std::cos(mid_lat * (std::numbers::pi / 180.0)));
    delta_y = 0.5 * ss_a.avg_bbox_height + 0.5 * ss_b.avg_bbox_height +
              (radius / kMetersPerDegree);
    delta_x = 0.5 * ss_a.avg_bbox_width + 0.5 * ss_b.avg_bbox_width +
              std::min(180.0, radius / (kMetersPerDegree * cos_lat));
  } else if (IsContainmentPredKind(kind)) {
    delta_x = 0.5 * std::max(ss_a.avg_bbox_width, ss_b.avg_bbox_width);
    delta_y = 0.5 * std::max(ss_a.avg_bbox_height, ss_b.avg_bbox_height);
  } else {
    delta_x =
        0.5 * ss_a.avg_bbox_width + 0.5 * ss_b.avg_bbox_width + radius;
    delta_y =
        0.5 * ss_a.avg_bbox_height + 0.5 * ss_b.avg_bbox_height + radius;
  }

  const uint32_t nx_a = ss_a.grid_nx;
  const uint32_t ny_a = ss_a.grid_ny;
  const uint32_t nx_b = ss_b.grid_nx;
  const uint32_t ny_b = ss_b.grid_ny;

  std::array<double, kMaxSpatialGridDim + 1u> ax_edges{};
  std::array<double, kMaxSpatialGridDim + 1u> ay_edges{};
  std::array<double, kMaxSpatialGridDim + 1u> bx_edges{};
  std::array<double, kMaxSpatialGridDim + 1u> by_edges{};
  for (uint32_t i = 0; i <= nx_a; ++i) {
    ax_edges[i] =
        GridEdge(ss_a.grid_extent.min_x, ss_a.grid_extent.max_x, i, nx_a);
  }
  for (uint32_t j = 0; j <= ny_a; ++j) {
    ay_edges[j] =
        GridEdge(ss_a.grid_extent.min_y, ss_a.grid_extent.max_y, j, ny_a);
  }
  for (uint32_t u = 0; u <= nx_b; ++u) {
    bx_edges[u] =
        GridEdge(ss_b.grid_extent.min_x, ss_b.grid_extent.max_x, u, nx_b);
  }
  for (uint32_t v = 0; v <= ny_b; ++v) {
    by_edges[v] =
        GridEdge(ss_b.grid_extent.min_y, ss_b.grid_extent.max_y, v, ny_b);
  }

  // Precompute separable 1D axis proximity tables sized to `kMaxSpatialGridDim`.
  double px[kMaxSpatialGridDim][kMaxSpatialGridDim]{};
  double py[kMaxSpatialGridDim][kMaxSpatialGridDim]{};
  for (uint32_t i = 0; i < nx_a; ++i) {
    for (uint32_t u = 0; u < nx_b; ++u) {
      double p = 0.0;
      if (is_sphere) {
        for (double shift : {-360.0, 0.0, 360.0}) {
          p += CellAxisProximityProb(ax_edges[i], ax_edges[i + 1u],
                                     bx_edges[u] + shift,
                                     bx_edges[u + 1u] + shift, delta_x);
        }
      } else {
        p = CellAxisProximityProb(ax_edges[i], ax_edges[i + 1u], bx_edges[u],
                                  bx_edges[u + 1u], delta_x);
      }
      px[i][u] = std::clamp(p, 0.0, 1.0);
    }
  }
  for (uint32_t j = 0; j < ny_a; ++j) {
    for (uint32_t v = 0; v < ny_b; ++v) {
      py[j][v] = std::clamp(
          CellAxisProximityProb(ay_edges[j], ay_edges[j + 1u], by_edges[v],
                                by_edges[v + 1u], delta_y),
          0.0, 1.0);
    }
  }

  const double inv_total_a = 1.0 / total_a;
  const double inv_total_b = 1.0 / total_b;
  double grid_sel = 0.0;
  for (uint32_t i = 0; i < nx_a; ++i) {
    for (uint32_t u = 0; u < nx_b; ++u) {
      const double p_x = px[i][u];
      if (p_x <= 0.0) {
        continue;
      }
      double y_sum = 0.0;
      for (uint32_t j = 0; j < ny_a; ++j) {
        const float ca =
            ss_a.cell_counts[static_cast<size_t>(j) * nx_a + i];
        if (ca <= 0.0f) {
          continue;
        }
        const double fa = static_cast<double>(ca) * inv_total_a;
        for (uint32_t v = 0; v < ny_b; ++v) {
          const double p_y = py[j][v];
          if (p_y <= 0.0) {
            continue;
          }
          const float cb =
              ss_b.cell_counts[static_cast<size_t>(v) * nx_b + u];
          if (cb <= 0.0f) {
            continue;
          }
          y_sum += p_y * fa * (static_cast<double>(cb) * inv_total_b);
        }
      }
      grid_sel += p_x * y_sum;
    }
  }

  grid_sel = std::clamp(grid_sel, 0.0, 1.0);
  const double empty_eq =
      (kind == SpatialPredKind::EQUALS) ? (empty_frac_a * empty_frac_b) : 0.0;
  const double raw_sel =
      (grid_sel * SpatialTopologicalFactor(kind) + empty_eq) * non_null;
  return std::clamp(raw_sel, clamped_floor, non_null);
}

template <typename Traits>
std::optional<double> TryEstimateSpatialFuncSelectivityT(
    const typename Traits::Expr::ScalarFunc& sf,
    const typename Traits::Map& col_sources,
    const SelectivityConfig& sel_cfg) {
  using ET = typename Traits::Expr;
  if (sf.func == nullptr) {
    return std::nullopt;
  }

  const SpatialPredSpec* spec =
      LookupSpatialPredSpec(sf.func->name, sf.args.size());
  if (spec == nullptr) {
    return std::nullopt;
  }
  for (const auto& arg : sf.args) {
    if (arg == nullptr) {
      return std::nullopt;
    }
  }

  const typename ET::Expr* radius_expr =
      (spec->arity == 3u) ? sf.args[2].get() : nullptr;
  const typename ET::Expr* arg0 = sf.args[0].get();
  const typename ET::Expr* arg1 = sf.args[1].get();

  // Col-vs-col spatial join predicate (`col_a != col_b`), routed through the
  // 2D Grid x 2D Grid convolution estimator (including non-constant column
  // radius fallback to `SpatialPredicateHeuristic * non_null`).
  const auto* c0 = StripIdentityGeometryCastAndMatchColT(arg0);
  const auto* c1 = StripIdentityGeometryCastAndMatchColT(arg1);
  if (c0 != nullptr && c1 != nullptr) {
    typename Traits::Key key0{};
    typename Traits::Key key1{};
    if (!Traits::ExtractKey(*c0, &key0) || !Traits::ExtractKey(*c1, &key1) ||
        key0 == key1) {
      return std::nullopt;
    }
    return EstimateSpatialJoinGridSelectivityT<Traits>(
        *c0, *c1, spec->fwd_kind, radius_expr, col_sources, sel_cfg);
  }

  if (spec->arity == 3u && HasLocalColumnRef(radius_expr)) {
    return std::nullopt;
  }

  const typename ET::ColumnRef* col_ref = nullptr;
  const typename ET::Expr* query_expr = nullptr;
  SpatialPredKind kind = spec->fwd_kind;

  if (c0 != nullptr && arg1->return_type.id == TypeId::GEOMETRY &&
      !HasLocalColumnRef(arg1)) {
    col_ref = c0;
    query_expr = arg1;
    kind = spec->fwd_kind;
  } else if (c1 != nullptr && arg0->return_type.id == TypeId::GEOMETRY &&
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
