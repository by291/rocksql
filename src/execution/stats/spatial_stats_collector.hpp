#pragma once

// =============================================================================
// execution/stats/spatial_stats_collector.hpp — 2D Spatial Grid Stats Collector
// =============================================================================
//
// Implements a lightweight, GEOS-free streaming accumulator that builds compact
// 2D grid histograms (`SpatialColumnStats`) for `TypeId::GEOMETRY` columns
// during `ANALYZE` and background `AUTO-ANALYZE`:
//   - Bounded deterministic Vitter Algorithm R reservoir (`<= 8,192` `BBox2D`s,
//     `<= 256 KiB` tracked via `TrackedReservation*`).
//   - Portable modulo-free rejection-sampled PRNG seeded from `(table_id,
//     col_id)` so grid histograms are reproducible across libc++ and libstdc++.
//   - Exact `observed_extent`, `uniform_srid` (including `EMPTY` geometries),
//     `sampled_empty` / `sampled_non_empty`, and average bbox dimensions even
//     when memory pressure caps reservoir growth.
//   - 1%..99% center-quantile outlier clamping with fractional area/length
//     overlap rasterization and boundary-cell clamping so total grid mass
//     preserves `sampled_non_empty`.
//
// Compile-Firewall Invariant:
//   Zero `server/`, `optimizer/`, or `<geos_c.h>` dependencies.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <random>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/types/geometry_types.hpp"

namespace rocksql {

class TrackedReservation;

// Maximum bounding boxes retained per `GEOMETRY` column (`8192 * 32B = 256 KiB`).
inline constexpr size_t kMaxSpatialStatsReservoir = 8192;

// Streaming Phase 1 accumulator for one `TypeId::GEOMETRY` column.
class SpatialStatsAccumulator {
 public:
  explicit SpatialStatsAccumulator(uint32_t table_id,
                                   uint32_t col_id) noexcept;

  // Inspects one non-NULL `RSG1` geometry payload in O(1) via
  // `geometry_codec::ReadHeader`, updating exact counters/extents/SRID and
  // sampling its `BBox2D` into the bounded reservoir. Malformed payloads are
  // ignored cleanly without failing `ANALYZE`.
  void Observe(std::string_view rsg1_bytes, TrackedReservation* reservation);

  // Builds the finalized `SpatialColumnStats` 2D grid histogram (1%..99%
  // outlier clamping + fractional overlap rasterization) and immediately
  // releases all reservoir memory tracked under `reservation`.
  [[nodiscard]] SpatialColumnStats Finalize(TrackedReservation* reservation);

  // Releases the internal bounding-box reservoir and returns all tracked bytes
  // to `reservation` (safe to call multiple times or on partial failure).
  void ReleaseMemory(TrackedReservation* reservation) noexcept;

  [[nodiscard]] uint64_t sampled_non_empty() const noexcept {
    return sampled_non_empty_;
  }
  [[nodiscard]] uint64_t sampled_empty() const noexcept {
    return sampled_empty_;
  }
  [[nodiscard]] int32_t uniform_srid() const noexcept { return uniform_srid_; }
  [[nodiscard]] uint64_t tracked_bytes() const noexcept {
    return tracked_bytes_;
  }

 private:
  std::mt19937_64 rng_;
  uint64_t sampled_non_empty_ = 0;
  uint64_t sampled_empty_ = 0;
  int32_t uniform_srid_ = 0;
  bool has_observed_extent_ = false;
  BBox2D observed_extent_{};
  double sum_width_ = 0.0;
  double sum_height_ = 0.0;
  bool reservoir_capped_ = false;
  uint64_t tracked_bytes_ = 0;
  std::vector<BBox2D> bbox_reservoir_;
};

}  // namespace rocksql
