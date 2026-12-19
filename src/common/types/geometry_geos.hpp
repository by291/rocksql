#pragma once

// =============================================================================
// common/types/geometry_geos.hpp — Compile-Firewalled GEOS C API Gateway
// =============================================================================
//
// Exposes pure C++20 `Status`/`Result<T>` wrappers over `libgeos_c` (`GEOS::geos_c`)
// for WKT <-> canonical 2D LE ISO WKB conversion, OGC validity checking,
// coordinate counting, thread-migration-safe `PreparedGeometryHandle` caching,
// topological DE-9IM predicates, distance/nearest-point queries, measurements,
// and centroid computation.
//
// Compile-Firewall Invariant:
//   `<geos_c.h>` is strictly confined to `src/common/types/geometry_geos.cpp`
//   (enforced by `scripts/check_layer_deps.py` Rule 2ab) and MUST NEVER leak
//   into this header or any other file in `src/`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/types/geometry_types.hpp"

namespace rocksql::geometry_geos {

// -----------------------------------------------------------------------------
// Stage 1A WKT/WKB Codec & Validity Primitives
// -----------------------------------------------------------------------------

// Parses WKT text (e.g. `"POINT(1 2)"`, `"POLYGON EMPTY"`) into canonical 2D
// little-endian ISO WKB bytes. Rejects 3D/M geometries (`POINT Z`, `POINT M`,
// `POINT ZM`) and unsupported curved types with `SqlState::FEATURE_NOT_SUPPORTED`
// (`0A000`), and malformed WKT or non-finite coordinates with
// `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
[[nodiscard]] Result<std::string> ParseWktToCanonicalWkb(std::string_view wkt);

// Formats canonical 2D WKB bytes into trimmed WKT text (e.g. `"POINT (1 2)"`,
// `"POINT EMPTY"`). Returns `SqlState::INVALID_PARAMETER_VALUE` (`22023`) on
// malformed WKB.
[[nodiscard]] Result<std::string> FormatWkbToWkt(std::string_view wkb);

// Evaluates OGC Simple Features validity (`GEOSisValid_r`) on canonical 2D WKB
// bytes. Returns `SqlState::INVALID_PARAMETER_VALUE` (`22023`) on malformed WKB.
[[nodiscard]] Result<bool> IsValidWkb(std::string_view wkb);

// Counts the total number of vertex coordinates in canonical 2D WKB bytes
// (`0` for any `EMPTY` geometry). Returns `SqlState::INVALID_PARAMETER_VALUE`
// (`22023`) on malformed WKB.
[[nodiscard]] Result<int64_t> CountWkbPoints(std::string_view wkb);

// -----------------------------------------------------------------------------
// Stage 1B Topological Predicates, Prepared Geometry Handles & Caches
// -----------------------------------------------------------------------------

// OGC DE-9IM binary spatial relationship operators supported by `EvalSpatialRel`
// and `EvalPreparedRel`.
enum class SpatialRelOp : uint8_t {
  INTERSECTS = 0,
  CONTAINS = 1,
  WITHIN = 2,
  COVERS = 3,
  COVERED_BY = 4,
  TOUCHES = 5,
  CROSSES = 6,
  OVERLAPS = 7,
  DISJOINT = 8,
  EQUALS = 9,
};

// Pair of closest 2D points `(x1, y1)` on geometry A and `(x2, y2)` on
// geometry B returned by `GEOSNearestPoints_r` / `GEOSPreparedNearestPoints_r`.
struct NearestPointPair {
  double x1 = 0.0;
  double y1 = 0.0;
  double x2 = 0.0;
  double y2 = 0.0;
};

// Opaque, move-only pimpl wrapper owning a `GEOSGeometry*` and its associated
// `GEOSPreparedGeometry*`.
//
// Thread-Migration Invariant:
//   NEVER stores a raw `GEOSContextHandle_t`. Every GEOS operation and `~Impl()`
//   fetches the current thread's `ThreadGeosContext()` so handles created on
//   Thread A remain valid after Thread A exits and can be queried or destroyed
//   safely on Threads B/C under `CooperativeScheduler` task migration.
//
// Concurrency Invariant:
//   Safe for serial cross-thread migration (CooperativeScheduler), NOT for
//   simultaneous multi-thread queries (use per-worker PreparedGeometryLruCache).
class PreparedGeometryHandle {
 public:
  struct Impl;

  explicit PreparedGeometryHandle(std::unique_ptr<Impl> impl) noexcept;
  ~PreparedGeometryHandle() noexcept;
  PreparedGeometryHandle(PreparedGeometryHandle&&) noexcept;
  PreparedGeometryHandle& operator=(PreparedGeometryHandle&&) noexcept;
  PreparedGeometryHandle(const PreparedGeometryHandle&) = delete;
  PreparedGeometryHandle& operator=(const PreparedGeometryHandle&) = delete;

  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] const Impl& impl() const noexcept;

 private:
  std::unique_ptr<Impl> impl_;
};

// Parses canonical 2D WKB and builds an indexed `GEOSPreparedGeometry*` handle.
[[nodiscard]] Result<std::shared_ptr<const PreparedGeometryHandle>> PrepareWkb(
    std::string_view wkb);

// Zero-lock 2-slot expression cache embedded on `ExpressionState` (slot 0 for
// left operand, slot 1 for right operand). Mirrors `JsonPathCompileCache` for
// lock-free single-query execution across chunks.
struct PreparedGeometryCache {
  struct Slot {
    uint64_t wkb_hash = 0;
    size_t wkb_len = 0;
    std::string last_wkb;
    uint32_t consecutive_hits = 0;
    std::shared_ptr<const PreparedGeometryHandle> prepared;
  };

  Slot slots[2];

  // Returns a prepared handle for `wkb` on `slot_idx` (`0` or `1`).
  // When `force_prepare` is true (e.g. `VectorType::CONSTANT` batch), prepares
  // immediately on first miss; otherwise prepares once `consecutive_hits >= 2`.
  // Returns `nullptr` (non-error) when skipping preparation on non-repeating
  // rows.
  [[nodiscard]] Result<std::shared_ptr<const PreparedGeometryHandle>>
  MaybeGetOrPrepare(size_t slot_idx, std::string_view wkb, bool force_prepare);

  void Clear() noexcept;
};

// Reusable per-worker bounded LRU cache keyed by opaque `uint64_t` ID
// (e.g. `build_row_idx` in Stage 3B `PhysicalSpatialJoinProbe`).
class PreparedGeometryLruCache {
 public:
  struct Impl;

  explicit PreparedGeometryLruCache(size_t capacity = 256);
  ~PreparedGeometryLruCache() noexcept;
  PreparedGeometryLruCache(PreparedGeometryLruCache&&) noexcept;
  PreparedGeometryLruCache& operator=(PreparedGeometryLruCache&&) noexcept;
  PreparedGeometryLruCache(const PreparedGeometryLruCache&) = delete;
  PreparedGeometryLruCache& operator=(const PreparedGeometryLruCache&) = delete;

  // Returns a prepared handle for `key`, preparing `wkb` on cache miss. When
  // `out_hit != nullptr`, writes `true` on LRU hit and `false` otherwise.
  [[nodiscard]] Result<std::shared_ptr<const PreparedGeometryHandle>>
  GetOrPrepare(uint64_t key, std::string_view wkb, bool* out_hit = nullptr);

  void Clear() noexcept;
  [[nodiscard]] size_t size() const noexcept;

 private:
  std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// Unprepared & Prepared GEOS 3.15 Compute Entry Points
// -----------------------------------------------------------------------------

[[nodiscard]] Result<bool> EvalSpatialRel(SpatialRelOp op,
                                          std::string_view wkb_a,
                                          std::string_view wkb_b);

[[nodiscard]] Result<bool> EvalPreparedRel(SpatialRelOp op,
                                           const PreparedGeometryHandle& prep_a,
                                           std::string_view wkb_b);

// GEOS 3.15 zero-allocation point fast probes against a prepared geometry.
[[nodiscard]] Result<bool> EvalPreparedIntersectsXY(
    const PreparedGeometryHandle& prep_a, double x, double y);

[[nodiscard]] Result<bool> EvalPreparedContainsXY(
    const PreparedGeometryHandle& prep_a, double x, double y);

[[nodiscard]] Result<double> EvalDistance(std::string_view wkb_a,
                                          std::string_view wkb_b);

[[nodiscard]] Result<double> EvalPreparedDistance(
    const PreparedGeometryHandle& prep_a, std::string_view wkb_b);

[[nodiscard]] Result<bool> EvalDWithin(std::string_view wkb_a,
                                       std::string_view wkb_b, double dist);

[[nodiscard]] Result<bool> EvalPreparedDWithin(
    const PreparedGeometryHandle& prep_a, std::string_view wkb_b, double dist);

[[nodiscard]] Result<NearestPointPair> EvalNearestPoints(
    std::string_view wkb_a, std::string_view wkb_b);

[[nodiscard]] Result<NearestPointPair> EvalPreparedNearestPoints(
    const PreparedGeometryHandle& prep_a, std::string_view wkb_b);

[[nodiscard]] Result<double> EvalArea(std::string_view wkb);

// PostGIS-exact linear length: `0.0` for points/polygons, `GEOSLength_r` for
// `LineString`/`MultiLineString`, and recursive linear sum on collections.
[[nodiscard]] Result<double> EvalLength(std::string_view wkb);

// PostGIS-exact areal boundary perimeter: `0.0` for points/lines,
// `GEOSLength_r` for `Polygon`/`MultiPolygon` (exterior + holes), and recursive
// areal sum on collections.
[[nodiscard]] Result<double> EvalPerimeter(std::string_view wkb);

// Computes the geometric centroid as canonical 2D LE ISO WKB (`POINT` or
// `POINT EMPTY`).
[[nodiscard]] Result<std::string> EvalCentroidWkb(std::string_view wkb);

}  // namespace rocksql::geometry_geos
