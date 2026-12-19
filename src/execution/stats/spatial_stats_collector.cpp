// =============================================================================
// execution/stats/spatial_stats_collector.cpp — 2D Spatial Grid Stats Collector
// =============================================================================

#include "execution/stats/spatial_stats_collector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "common/types/geometry_codec.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {
namespace {

// Domain-separation constant mixed into `(table_id, col_id)` PRNG seed
// ("SPATIAL1" in ASCII).
constexpr uint64_t kSpatialStatsSeedMix = 0x5350415449414C31ULL;

// Minimum reservoir size required before enabling 1%..99% center-quantile
// outlier clamping for `grid_extent`.
constexpr size_t kMinSamplesForQuantileClamp = 100;

// Portable modulo-free rejection-sampled uniform draw in `[0, bound)`.
// Returns `0` when `bound <= 1`. Produces identical sequences across libc++ and
// libstdc++ (unlike `std::uniform_int_distribution`).
[[nodiscard]] uint64_t DrawUniformU64(std::mt19937_64& rng,
                                      uint64_t bound) noexcept {
  if (bound <= 1u) {
    return 0u;
  }
  const uint64_t threshold = (uint64_t{0} - bound) % bound;
  for (;;) {
    const uint64_t r = rng();
    if (r >= threshold) {
      return r % bound;
    }
  }
}

[[nodiscard]] bool IsFiniteNonInvertedBBox(const BBox2D& b) noexcept {
  return std::isfinite(b.min_x) && std::isfinite(b.min_y) &&
         std::isfinite(b.max_x) && std::isfinite(b.max_y) &&
         b.min_x <= b.max_x && b.min_y <= b.max_y;
}

// Computes an overflow-safe axis midpoint (`0.5 * lo + 0.5 * hi`).
[[nodiscard]] double BBoxCenterCoord(double lo, double hi) noexcept {
  return 0.5 * lo + 0.5 * hi;
}

// Computes the 1%..99% quantile interval of `values` via `std::nth_element`,
// widening to `[fallback_lo, fallback_hi]` if degenerate or non-finite.
void ComputeClampedAxisInterval(std::vector<double>* values, double fallback_lo,
                                double fallback_hi, double* out_lo,
                                double* out_hi) noexcept {
  const size_t n = values->size();
  const size_t lo_idx = n / 100u;
  const size_t hi_idx = n - 1u - lo_idx;
  std::nth_element(values->begin(),
                   values->begin() + static_cast<std::ptrdiff_t>(lo_idx),
                   values->end());
  const double p01 = (*values)[lo_idx];
  std::nth_element(values->begin() + static_cast<std::ptrdiff_t>(lo_idx),
                   values->begin() + static_cast<std::ptrdiff_t>(hi_idx),
                   values->end());
  const double p99 = (*values)[hi_idx];
  if (std::isfinite(p01) && std::isfinite(p99) && p01 < p99) {
    *out_lo = std::max(fallback_lo, p01);
    *out_hi = std::min(fallback_hi, p99);
    if (*out_lo < *out_hi) {
      return;
    }
  }
  *out_lo = fallback_lo;
  *out_hi = fallback_hi;
}

// Maps coordinate `coord` onto grid cell index `[0, n_cells - 1]`, clamping
// out-of-range coordinates to the nearest boundary cell.
[[nodiscard]] uint32_t CoordToCell(double coord, double min_c, double span_c,
                                   uint32_t n_cells) noexcept {
  if (n_cells <= 1u || !(span_c > 0.0) || !std::isfinite(span_c)) {
    return 0u;
  }
  if (coord <= min_c) {
    return 0u;
  }
  if (coord >= min_c + span_c) {
    return n_cells - 1u;
  }
  const double frac = (coord - min_c) / span_c;
  const int64_t idx =
      static_cast<int64_t>(std::floor(frac * static_cast<double>(n_cells)));
  if (idx <= 0) {
    return 0u;
  }
  const int64_t max_idx = static_cast<int64_t>(n_cells - 1u);
  if (idx >= max_idx) {
    return n_cells - 1u;
  }
  return static_cast<uint32_t>(idx);
}

// Rasterizes `b` onto row-major `accum` (`nx * ny`) with total mass `1.0`.
// Disjoint outliers outside `grid_extent` clamp to the nearest boundary cell
// so zero mass is lost when `grid_extent` excludes extreme outliers.
void RasterizeBBox(const BBox2D& b, const BBox2D& grid_extent, double extent_w,
                   double extent_h, uint32_t nx, uint32_t ny,
                   std::vector<double>* accum) noexcept {
  const auto clipped_opt = BBoxIntersection(b, grid_extent);
  if (!clipped_opt.has_value()) {
    const double cx = BBoxCenterCoord(b.min_x, b.max_x);
    const double cy = BBoxCenterCoord(b.min_y, b.max_y);
    const uint32_t ix = CoordToCell(cx, grid_extent.min_x, extent_w, nx);
    const uint32_t iy = CoordToCell(cy, grid_extent.min_y, extent_h, ny);
    (*accum)[static_cast<size_t>(iy) * nx + ix] += 1.0;
    return;
  }

  const BBox2D& clip = *clipped_opt;
  const double cw = clip.max_x - clip.min_x;
  const double ch = clip.max_y - clip.min_y;
  const uint32_t ix0 = CoordToCell(clip.min_x, grid_extent.min_x, extent_w, nx);
  const uint32_t ix1 = CoordToCell(clip.max_x, grid_extent.min_x, extent_w, nx);
  const uint32_t iy0 = CoordToCell(clip.min_y, grid_extent.min_y, extent_h, ny);
  const uint32_t iy1 = CoordToCell(clip.max_y, grid_extent.min_y, extent_h, ny);

  const bool weight_x = (nx > 1u && cw > 0.0 && std::isfinite(cw));
  const bool weight_y = (ny > 1u && ch > 0.0 && std::isfinite(ch));
  if (!weight_x && !weight_y) {
    (*accum)[static_cast<size_t>(iy0) * nx + ix0] += 1.0;
    return;
  }

  // Factorized `(ox / cw) * (oy / ch)` avoids area overflow/underflow on
  // extreme coordinate magnitudes and handles 1D segments and 1-cell axes
  // (including overflowing extents) uniformly with axis weight `1.0`.
  const uint32_t eff_ix1 = weight_x ? ix1 : ix0;
  const uint32_t eff_iy1 = weight_y ? iy1 : iy0;
  const double step_x =
      weight_x ? (extent_w / static_cast<double>(nx)) : 0.0;
  const double step_y =
      weight_y ? (extent_h / static_cast<double>(ny)) : 0.0;
  double added_weight = 0.0;

  for (uint32_t iy = iy0; iy <= eff_iy1; ++iy) {
    double wy = 1.0;
    if (weight_y) {
      const double cell_y0 =
          (iy == 0u) ? grid_extent.min_y
                     : (grid_extent.min_y + step_y * static_cast<double>(iy));
      const double cell_y1 =
          (iy + 1u == ny)
              ? grid_extent.max_y
              : (grid_extent.min_y + step_y * static_cast<double>(iy + 1u));
      const double oy =
          std::max(0.0, std::min(clip.max_y, cell_y1) -
                            std::max(clip.min_y, cell_y0));
      wy = oy / ch;
      if (!(wy > 0.0) || !std::isfinite(wy)) {
        continue;
      }
    }

    const size_t row_off = static_cast<size_t>(iy) * nx;
    for (uint32_t ix = ix0; ix <= eff_ix1; ++ix) {
      double wx = 1.0;
      if (weight_x) {
        const double cell_x0 =
            (ix == 0u) ? grid_extent.min_x
                       : (grid_extent.min_x + step_x * static_cast<double>(ix));
        const double cell_x1 =
            (ix + 1u == nx)
                ? grid_extent.max_x
                : (grid_extent.min_x + step_x * static_cast<double>(ix + 1u));
        const double ox =
            std::max(0.0, std::min(clip.max_x, cell_x1) -
                              std::max(clip.min_x, cell_x0));
        wx = ox / cw;
        if (!(wx > 0.0) || !std::isfinite(wx)) {
          continue;
        }
      }
      const double w = wx * wy;
      (*accum)[row_off + ix] += w;
      added_weight += w;
    }
  }

  // Guarantee exact mass conservation against 1-ULP boundary rounding.
  if (!(added_weight > 0.0)) {
    (*accum)[static_cast<size_t>(iy0) * nx + ix0] += 1.0;
  }
}

}  // namespace

// =============================================================================
// SpatialStatsAccumulator
// =============================================================================

SpatialStatsAccumulator::SpatialStatsAccumulator(uint32_t table_id,
                                                 uint32_t col_id) noexcept
    : rng_(static_cast<uint64_t>(table_id) ^
           (static_cast<uint64_t>(col_id) << 32u) ^ kSpatialStatsSeedMix) {}

void SpatialStatsAccumulator::Observe(std::string_view rsg1_bytes,
                                      TrackedReservation* reservation) {
  auto hdr_res = geometry_codec::ReadHeader(rsg1_bytes);
  if (!hdr_res.ok()) {
    // Ignore malformed payloads cleanly without aborting `ANALYZE`.
    return;
  }

  const GeometryHeader& hdr = hdr_res.value();
  // Merge SRID for every non-NULL geometry (including `EMPTY` rows).
  uniform_srid_ = MergeUniformSrid(uniform_srid_, hdr.srid);

  if (hdr.is_empty()) {
    ++sampled_empty_;
    return;
  }

  const BBox2D& b = hdr.bbox;
  if (!IsFiniteNonInvertedBBox(b)) {
    return;
  }

  if (!has_observed_extent_) {
    observed_extent_ = b;
    has_observed_extent_ = true;
  } else {
    observed_extent_.min_x = std::min(observed_extent_.min_x, b.min_x);
    observed_extent_.min_y = std::min(observed_extent_.min_y, b.min_y);
    observed_extent_.max_x = std::max(observed_extent_.max_x, b.max_x);
    observed_extent_.max_y = std::max(observed_extent_.max_y, b.max_y);
  }

  const double w = b.max_x - b.min_x;
  const double h = b.max_y - b.min_y;
  if (std::isfinite(w) && w >= 0.0) {
    sum_width_ += w;
  }
  if (std::isfinite(h) && h >= 0.0) {
    sum_height_ += h;
  }
  ++sampled_non_empty_;

  if (!reservoir_capped_ && bbox_reservoir_.size() < kMaxSpatialStatsReservoir) {
    if (bbox_reservoir_.size() < bbox_reservoir_.capacity()) {
      bbox_reservoir_.push_back(b);
      return;
    }

    const size_t cur_cap = bbox_reservoir_.capacity();
    const size_t target_cap = std::min<size_t>(
        kMaxSpatialStatsReservoir,
        std::max<size_t>(size_t{64}, cur_cap * size_t{2}));
    const uint64_t add_bytes =
        static_cast<uint64_t>(target_cap - cur_cap) * sizeof(BBox2D);

    if (reservation == nullptr || reservation->TryAdd(add_bytes).ok()) {
      if (reservation != nullptr) {
        tracked_bytes_ += add_bytes;
      }
      bbox_reservoir_.reserve(target_cap);
      bbox_reservoir_.push_back(b);
      return;
    }

    // Memory headroom is tight: try a smaller growth step before freezing the
    // reservoir capacity and falling through to Vitter replacement.
    const size_t step = std::max<size_t>(size_t{1}, (target_cap - cur_cap) / 4u);
    const size_t fallback_cap =
        std::min<size_t>(kMaxSpatialStatsReservoir, cur_cap + step);
    const uint64_t fallback_bytes =
        static_cast<uint64_t>(fallback_cap - cur_cap) * sizeof(BBox2D);
    if (fallback_cap > cur_cap && reservation->TryAdd(fallback_bytes).ok()) {
      tracked_bytes_ += fallback_bytes;
      bbox_reservoir_.reserve(fallback_cap);
      bbox_reservoir_.push_back(b);
      return;
    }

    reservoir_capped_ = true;
  }

  if (!bbox_reservoir_.empty()) {
    const uint64_t slot = DrawUniformU64(rng_, sampled_non_empty_);
    if (slot < static_cast<uint64_t>(bbox_reservoir_.size())) {
      bbox_reservoir_[static_cast<size_t>(slot)] = b;
    }
  }
}

SpatialColumnStats SpatialStatsAccumulator::Finalize(
    TrackedReservation* reservation) {
  SpatialColumnStats stats;
  stats.sampled_non_empty = sampled_non_empty_;
  stats.sampled_empty = sampled_empty_;
  stats.uniform_srid = uniform_srid_;

  if (sampled_non_empty_ == 0u || !has_observed_extent_) {
    stats.sampled_non_empty = 0u;
    ReleaseMemory(reservation);
    return stats;
  }

  stats.observed_extent = observed_extent_;
  const double avg_w = sum_width_ / static_cast<double>(sampled_non_empty_);
  const double avg_h = sum_height_ / static_cast<double>(sampled_non_empty_);
  stats.avg_bbox_width = (std::isfinite(avg_w) && avg_w >= 0.0) ? avg_w : 0.0;
  stats.avg_bbox_height = (std::isfinite(avg_h) && avg_h >= 0.0) ? avg_h : 0.0;

  if (bbox_reservoir_.empty()) {
    // Even the initial reservoir allocation was denied under tight memory;
    // emit a valid 1x1 grid covering the exact `observed_extent_`.
    stats.grid_extent = observed_extent_;
    stats.grid_nx = 1u;
    stats.grid_ny = 1u;
    stats.cell_counts = {static_cast<float>(sampled_non_empty_)};
    ReleaseMemory(reservation);
    return stats;
  }

  BBox2D grid_extent = observed_extent_;
  if (bbox_reservoir_.size() >= kMinSamplesForQuantileClamp) {
    std::vector<double> center_xs;
    std::vector<double> center_ys;
    center_xs.reserve(bbox_reservoir_.size());
    center_ys.reserve(bbox_reservoir_.size());
    for (const BBox2D& b : bbox_reservoir_) {
      center_xs.push_back(BBoxCenterCoord(b.min_x, b.max_x));
      center_ys.push_back(BBoxCenterCoord(b.min_y, b.max_y));
    }
    ComputeClampedAxisInterval(&center_xs, observed_extent_.min_x,
                               observed_extent_.max_x, &grid_extent.min_x,
                               &grid_extent.max_x);
    ComputeClampedAxisInterval(&center_ys, observed_extent_.min_y,
                               observed_extent_.max_y, &grid_extent.min_y,
                               &grid_extent.max_y);
  }

  const double extent_w = grid_extent.max_x - grid_extent.min_x;
  const double extent_h = grid_extent.max_y - grid_extent.min_y;
  const uint32_t nx =
      (extent_w > 0.0 && std::isfinite(extent_w)) ? kDefaultSpatialGridNx : 1u;
  const uint32_t ny =
      (extent_h > 0.0 && std::isfinite(extent_h)) ? kDefaultSpatialGridNy : 1u;

  std::vector<double> accum(static_cast<size_t>(nx) * static_cast<size_t>(ny),
                            0.0);
  for (const BBox2D& b : bbox_reservoir_) {
    RasterizeBBox(b, grid_extent, extent_w, extent_h, nx, ny, &accum);
  }

  const double scale = static_cast<double>(sampled_non_empty_) /
                       static_cast<double>(bbox_reservoir_.size());
  stats.grid_extent = grid_extent;
  stats.grid_nx = nx;
  stats.grid_ny = ny;
  stats.cell_counts.resize(accum.size());
  for (size_t i = 0; i < accum.size(); ++i) {
    stats.cell_counts[i] = static_cast<float>(accum[i] * scale);
  }

  ReleaseMemory(reservation);
  return stats;
}

void SpatialStatsAccumulator::ReleaseMemory(
    TrackedReservation* reservation) noexcept {
  std::vector<BBox2D>().swap(bbox_reservoir_);
  if (reservation != nullptr && tracked_bytes_ > 0u) {
    reservation->Release(tracked_bytes_);
  }
  tracked_bytes_ = 0u;
}

}  // namespace rocksql
