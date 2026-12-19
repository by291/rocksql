// =============================================================================
// common/types/geometry_geos.cpp — Thread-Local GEOS Context & C API Wrappers
// =============================================================================
//
// Confines `<geos_c.h>` and its mechanical `thread_local` `GEOSContextHandle_t`
// scratch state strictly to this translation unit (enforced by
// `scripts/check_layer_deps.py` Rules 2n and 2ab).
//
// Thread-Safety & Error Handling:
//   - Every worker thread initializes its own reentrant `GEOSContextHandle_t`
//     via `GEOS_init_r()` and frees it deterministically at thread exit via
//     `~GeosContextGuard()` (`GEOS_finish_r()`).
//   - `PreparedGeometryHandle` NEVER retains a `GEOSContextHandle_t`; every
//     operation and `~Impl()` queries `ThreadGeosContext()` on the executing
//     thread so prepared handles migrate safely across threads.
//   - Per-call `GeosErrorScope` installs a stack-local error buffer as the
//     context's message handler `userdata` and clears it on scope exit so GEOS
//     never aborts, prints to stderr, or dereferences dangling pointers.
// =============================================================================

#include "common/types/geometry_geos.hpp"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <ankerl/unordered_dense.h>
#include <geos_c.h>

#include "common/base/hash_utils.hpp"

namespace rocksql::geometry_geos {
namespace {

// -----------------------------------------------------------------------------
// Thread-Local Reentrant GEOS Context & Scoped Error Capture
// -----------------------------------------------------------------------------

// Trivially-destructible guard flag flipped by `~GeosContextGuard()` so any
// `PreparedGeometryHandle` whose lifetime outlives `thread_local ctx` during
// thread/process shutdown never touches `ThreadGeosContext()` or a freed handle.
thread_local bool g_geos_ctx_destroyed = false;

void OnGeosNotice(const char* /*message*/, void* /*userdata*/) {
  // Suppress stderr notice spam; warnings do not abort or alter query results.
}

void OnGeosError(const char* message, void* userdata) {
  auto* err_buf = static_cast<std::string*>(userdata);
  if (err_buf != nullptr && message != nullptr) {
    err_buf->assign(message);
  }
}

struct GeosContextGuard {
  GEOSContextHandle_t handle = nullptr;
  GEOSWKTReader* wkt_reader = nullptr;
  GEOSWKTWriter* wkt_writer = nullptr;
  GEOSWKBReader* wkb_reader = nullptr;
  GEOSWKBWriter* wkb_writer = nullptr;

  GeosContextGuard() {
    handle = GEOS_init_r();
    if (handle == nullptr) {
      return;
    }

    GEOSContext_setNoticeMessageHandler_r(handle, &OnGeosNotice, nullptr);
    GEOSContext_setErrorMessageHandler_r(handle, &OnGeosError, nullptr);

    wkt_reader = GEOSWKTReader_create_r(handle);
    wkt_writer = GEOSWKTWriter_create_r(handle);
    if (wkt_writer != nullptr) {
      GEOSWKTWriter_setTrim_r(handle, wkt_writer, 1);
      GEOSWKTWriter_setOutputDimension_r(handle, wkt_writer, 2);
    }

    wkb_reader = GEOSWKBReader_create_r(handle);
    wkb_writer = GEOSWKBWriter_create_r(handle);
    if (wkb_writer != nullptr) {
      GEOSWKBWriter_setOutputDimension_r(handle, wkb_writer, 2);
      GEOSWKBWriter_setByteOrder_r(handle, wkb_writer, GEOS_WKB_NDR);
      GEOSWKBWriter_setFlavor_r(handle, wkb_writer, GEOS_WKB_ISO);
      GEOSWKBWriter_setIncludeSRID_r(handle, wkb_writer, 0);
    }
  }

  ~GeosContextGuard() {
    if (handle != nullptr) {
      if (wkb_writer != nullptr) {
        GEOSWKBWriter_destroy_r(handle, wkb_writer);
        wkb_writer = nullptr;
      }
      if (wkb_reader != nullptr) {
        GEOSWKBReader_destroy_r(handle, wkb_reader);
        wkb_reader = nullptr;
      }
      if (wkt_writer != nullptr) {
        GEOSWKTWriter_destroy_r(handle, wkt_writer);
        wkt_writer = nullptr;
      }
      if (wkt_reader != nullptr) {
        GEOSWKTReader_destroy_r(handle, wkt_reader);
        wkt_reader = nullptr;
      }
      GEOS_finish_r(handle);
      handle = nullptr;
    }
    g_geos_ctx_destroyed = true;
  }

  GeosContextGuard(const GeosContextGuard&) = delete;
  GeosContextGuard& operator=(const GeosContextGuard&) = delete;

  [[nodiscard]] bool valid() const noexcept {
    return handle != nullptr && wkt_reader != nullptr &&
           wkt_writer != nullptr && wkb_reader != nullptr &&
           wkb_writer != nullptr;
  }
};

GeosContextGuard& ThreadGeosContext() {
  thread_local GeosContextGuard ctx;
  return ctx;
}

class GeosErrorScope {
 public:
  GeosErrorScope(GEOSContextHandle_t handle, std::string* err_buf)
      : handle_(handle) {
    err_buf->clear();
    GEOSContext_setErrorMessageHandler_r(handle_, &OnGeosError, err_buf);
  }

  ~GeosErrorScope() {
    GEOSContext_setErrorMessageHandler_r(handle_, &OnGeosError, nullptr);
  }

  GeosErrorScope(const GeosErrorScope&) = delete;
  GeosErrorScope& operator=(const GeosErrorScope&) = delete;

 private:
  GEOSContextHandle_t handle_;
};

// RAII deleters bound strictly to the current thread's `GEOSContextHandle_t`.
struct GeosGeomDeleter {
  GEOSContextHandle_t handle = nullptr;
  void operator()(GEOSGeometry* g) const noexcept {
    if (g != nullptr && handle != nullptr) {
      GEOSGeom_destroy_r(handle, g);
    }
  }
};

struct GeosCoordSeqDeleter {
  GEOSContextHandle_t handle = nullptr;
  void operator()(GEOSCoordSequence* cs) const noexcept {
    if (cs != nullptr && handle != nullptr) {
      GEOSCoordSeq_destroy_r(handle, cs);
    }
  }
};

using ScopedGeosGeom = std::unique_ptr<GEOSGeometry, GeosGeomDeleter>;
using ScopedGeosCoordSeq =
    std::unique_ptr<GEOSCoordSequence, GeosCoordSeqDeleter>;

// -----------------------------------------------------------------------------
// WKT / WKB Hygiene & Shared Execution Helpers
// -----------------------------------------------------------------------------

[[nodiscard]] bool AsciiIEquals(std::string_view a,
                                std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    if (std::tolower(ca) != std::tolower(cb)) {
      return false;
    }
  }
  return true;
}

// Rejects standalone `NaN`, `Inf`, and `Infinity` identifier tokens in WKT so
// inputs like `POINT(NaN NaN)` or `POINT(NaN 1)` always fail with `22023`
// instead of being coerced to `POINT EMPTY` by GEOS WKTReader.
[[nodiscard]] bool ContainsNonFiniteWktToken(std::string_view wkt) noexcept {
  size_t i = 0;
  while (i < wkt.size()) {
    const unsigned char ch = static_cast<unsigned char>(wkt[i]);
    if (std::isalpha(ch) != 0) {
      const size_t start = i;
      while (i < wkt.size() &&
             std::isalnum(static_cast<unsigned char>(wkt[i])) != 0) {
        ++i;
      }
      const std::string_view tok = wkt.substr(start, i - start);
      if (AsciiIEquals(tok, "nan") || AsciiIEquals(tok, "inf") ||
          AsciiIEquals(tok, "infinity")) {
        return true;
      }
    } else {
      ++i;
    }
  }
  return false;
}

[[nodiscard]] Result<ScopedGeosGeom> ReadWkbInternal(GeosContextGuard& ctx,
                                                     std::string_view wkb,
                                                     std::string* err_buf) {
  if (wkb.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid WKB geometry: empty buffer");
  }

  ScopedGeosGeom geom(
      GEOSWKBReader_read_r(ctx.handle, ctx.wkb_reader,
                           reinterpret_cast<const unsigned char*>(wkb.data()),
                           wkb.size()),
      GeosGeomDeleter{ctx.handle});
  if (!geom) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         err_buf->empty() ? "invalid WKB geometry" : *err_buf);
  }
  return geom;
}

template <typename Fn>
auto WithGeosContext(Fn&& fn) {
  GeosContextGuard& ctx = ThreadGeosContext();
  using RetT = decltype(fn(ctx, std::declval<std::string&>()));
  if (!ctx.valid()) {
    return RetT(Status::Error(SqlState::INTERNAL_ERROR,
                              "failed to initialize GEOS context"));
  }
  std::string err_buf;
  GeosErrorScope err_scope(ctx.handle, &err_buf);
  return fn(ctx, err_buf);
}

template <typename Fn>
auto WithUnaryWkb(std::string_view wkb, Fn&& fn) {
  return WithGeosContext([&](GeosContextGuard& ctx, std::string& err_buf) {
    using RetT = decltype(fn(ctx, std::declval<ScopedGeosGeom&>(), err_buf));
    auto geom_res = ReadWkbInternal(ctx, wkb, &err_buf);
    if (!geom_res.ok()) {
      return RetT(geom_res.status());
    }
    return fn(ctx, geom_res.value(), err_buf);
  });
}

template <typename Fn>
auto WithBinaryWkb(std::string_view wkb_a, std::string_view wkb_b, Fn&& fn) {
  return WithGeosContext([&](GeosContextGuard& ctx, std::string& err_buf) {
    using RetT = decltype(fn(ctx, std::declval<const GEOSGeometry*>(),
                             std::declval<const GEOSGeometry*>(), err_buf));
    auto geom_a = ReadWkbInternal(ctx, wkb_a, &err_buf);
    if (!geom_a.ok()) {
      return RetT(geom_a.status());
    }
    auto geom_b = ReadWkbInternal(ctx, wkb_b, &err_buf);
    if (!geom_b.ok()) {
      return RetT(geom_b.status());
    }
    return fn(ctx, geom_a.value().get(), geom_b.value().get(), err_buf);
  });
}

template <typename Fn>
auto WithPreparedWkb(const PreparedGeometryHandle& prep_a,
                     std::string_view wkb_b, Fn&& fn) {
  using RetT = decltype(fn(std::declval<GeosContextGuard&>(),
                           std::declval<const GEOSGeometry*>(),
                           std::declval<const std::string&>()));
  if (!prep_a.valid()) {
    return RetT(Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid prepared geometry handle"));
  }
  return WithGeosContext([&](GeosContextGuard& ctx, std::string& err_buf) {
    auto geom_b = ReadWkbInternal(ctx, wkb_b, &err_buf);
    if (!geom_b.ok()) {
      return RetT(geom_b.status());
    }
    return fn(ctx, geom_b.value().get(), err_buf);
  });
}

template <typename Fn>
Result<bool> WithPreparedXY(const PreparedGeometryHandle& prep_a, double x,
                            double y, Fn&& fn) {
  if (!prep_a.valid()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid prepared geometry handle");
  }
  if (!std::isfinite(x) || !std::isfinite(y)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "non-finite point coordinates");
  }
  return WithGeosContext([&](GeosContextGuard& ctx, std::string& err_buf) {
    return fn(ctx, err_buf);
  });
}

[[nodiscard]] Result<std::string> WriteGeomToCanonicalWkb(
    GeosContextGuard& ctx, const GEOSGeometry* geom,
    const std::string& err_buf) {
  size_t wkb_size = 0;
  unsigned char* wkb_raw =
      GEOSWKBWriter_write_r(ctx.handle, ctx.wkb_writer, geom, &wkb_size);
  if (wkb_raw == nullptr || wkb_size == 0) {
    if (wkb_raw != nullptr) {
      GEOSFree_r(ctx.handle, wkb_raw);
    }
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to serialize WKB geometry" : err_buf);
  }

  std::string out(reinterpret_cast<const char*>(wkb_raw), wkb_size);
  GEOSFree_r(ctx.handle, wkb_raw);
  return out;
}

// Translates GEOS `char`-returning predicate sentinel (`2` = exception, `1` =
// true, `0` = false) into `Result<bool>`.
[[nodiscard]] Result<bool> CheckGeosPredicateChar(char ret,
                                                  const std::string& err_buf,
                                                  const char* fallback_msg) {
  if (ret == 2) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         err_buf.empty() ? fallback_msg : err_buf);
  }
  return ret == 1;
}

[[nodiscard]] Result<NearestPointPair> ExtractNearestPointPair(
    GEOSContextHandle_t handle, ScopedGeosCoordSeq cs,
    const std::string& err_buf) {
  if (!cs) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to compute nearest points" : err_buf);
  }

  unsigned int size = 0;
  if (GEOSCoordSeq_getSize_r(handle, cs.get(), &size) == 0 || size < 2u) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         err_buf.empty()
                             ? "invalid nearest points coordinate sequence"
                             : err_buf);
  }

  NearestPointPair pair;
  if (GEOSCoordSeq_getXY_r(handle, cs.get(), 0u, &pair.x1, &pair.y1) == 0 ||
      GEOSCoordSeq_getXY_r(handle, cs.get(), 1u, &pair.x2, &pair.y2) == 0) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         err_buf.empty()
                             ? "failed to extract nearest point coordinates"
                             : err_buf);
  }
  return pair;
}

// Recursively sums either linear (`LineString`/`MultiLineString`/`LinearRing`)
// or areal boundary (`Polygon`/`MultiPolygon`) lengths over `GEOSGeometry`,
// matching PostGIS `ST_Length` vs `ST_Perimeter` collection semantics.
[[nodiscard]] Result<double> EvalComponentLengthRec(
    GEOSContextHandle_t handle, const GEOSGeometry* g, bool want_linear,
    const std::string& err_buf) {
  const char is_empty = GEOSisEmpty_r(handle, g);
  if (is_empty == 2) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to check geometry emptiness" : err_buf);
  }
  if (is_empty == 1) {
    return 0.0;
  }

  const int type_id = GEOSGeomTypeId_r(handle, g);
  if (type_id < 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to inspect geometry type" : err_buf);
  }
  if (type_id > GEOS_GEOMETRYCOLLECTION) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "curved or unsupported geometry type is not supported");
  }

  if (type_id == GEOS_GEOMETRYCOLLECTION) {
    const int n = GEOSGetNumGeometries_r(handle, g);
    if (n < 0) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          err_buf.empty() ? "failed to inspect GeometryCollection" : err_buf);
    }

    double total = 0.0;
    for (int i = 0; i < n; ++i) {
      const GEOSGeometry* child = GEOSGetGeometryN_r(handle, g, i);
      if (child == nullptr) {
        return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                             err_buf.empty()
                                 ? "failed to access GeometryCollection element"
                                 : err_buf);
      }
      auto child_len =
          EvalComponentLengthRec(handle, child, want_linear, err_buf);
      if (!child_len.ok()) {
        return child_len.status();
      }
      total += child_len.value();
    }
    return total;
  }

  const bool matches_dim =
      want_linear
          ? (type_id == GEOS_LINESTRING || type_id == GEOS_MULTILINESTRING ||
             type_id == GEOS_LINEARRING)
          : (type_id == GEOS_POLYGON || type_id == GEOS_MULTIPOLYGON);
  if (!matches_dim) {
    return 0.0;
  }

  double len = 0.0;
  if (GEOSLength_r(handle, g, &len) == 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "GEOS length computation failed" : err_buf);
  }
  return len;
}

[[nodiscard]] Result<bool> EvalUnpreparedRelOnGeoms(
    GEOSContextHandle_t handle, SpatialRelOp op, const GEOSGeometry* ga,
    const GEOSGeometry* gb, const std::string& err_buf) {
  char ret = 2;
  switch (op) {
    case SpatialRelOp::INTERSECTS:
      ret = GEOSIntersects_r(handle, ga, gb);
      break;
    case SpatialRelOp::CONTAINS:
      ret = GEOSContains_r(handle, ga, gb);
      break;
    case SpatialRelOp::WITHIN:
      ret = GEOSWithin_r(handle, ga, gb);
      break;
    case SpatialRelOp::COVERS:
      ret = GEOSCovers_r(handle, ga, gb);
      break;
    case SpatialRelOp::COVERED_BY:
      ret = GEOSCoveredBy_r(handle, ga, gb);
      break;
    case SpatialRelOp::TOUCHES:
      ret = GEOSTouches_r(handle, ga, gb);
      break;
    case SpatialRelOp::CROSSES:
      ret = GEOSCrosses_r(handle, ga, gb);
      break;
    case SpatialRelOp::OVERLAPS:
      ret = GEOSOverlaps_r(handle, ga, gb);
      break;
    case SpatialRelOp::DISJOINT:
      ret = GEOSDisjoint_r(handle, ga, gb);
      break;
    case SpatialRelOp::EQUALS:
      ret = GEOSEquals_r(handle, ga, gb);
      break;
  }
  return CheckGeosPredicateChar(ret, err_buf, "GEOS spatial predicate failed");
}

}  // namespace

// -----------------------------------------------------------------------------
// PreparedGeometryHandle & Caches
// -----------------------------------------------------------------------------

struct PreparedGeometryHandle::Impl {
  GEOSGeometry* geom = nullptr;
  const GEOSPreparedGeometry* prep = nullptr;

  ~Impl() noexcept {
    // Short-circuit if this thread's `GeosContextGuard` has already been
    // destroyed during thread/process shutdown.
    if (g_geos_ctx_destroyed) {
      return;
    }

    // Always use the destroying thread's GEOS context (handles can migrate
    // across threads after the creating thread has exited).
    GeosContextGuard& ctx = ThreadGeosContext();
    if (ctx.handle != nullptr) {
      if (prep != nullptr) {
        GEOSPreparedGeom_destroy_r(ctx.handle, prep);
      }
      if (geom != nullptr) {
        GEOSGeom_destroy_r(ctx.handle, geom);
      }
    }
  }
};

PreparedGeometryHandle::PreparedGeometryHandle(
    std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}

PreparedGeometryHandle::~PreparedGeometryHandle() noexcept = default;
PreparedGeometryHandle::PreparedGeometryHandle(
    PreparedGeometryHandle&&) noexcept = default;
PreparedGeometryHandle& PreparedGeometryHandle::operator=(
    PreparedGeometryHandle&&) noexcept = default;

bool PreparedGeometryHandle::valid() const noexcept {
  return impl_ != nullptr && impl_->geom != nullptr && impl_->prep != nullptr;
}

const PreparedGeometryHandle::Impl& PreparedGeometryHandle::impl()
    const noexcept {
  return *impl_;
}

Result<std::shared_ptr<const PreparedGeometryHandle>> PrepareWkb(
    std::string_view wkb) {
  return WithUnaryWkb(
      wkb,
      [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
          const std::string& err_buf)
          -> Result<std::shared_ptr<const PreparedGeometryHandle>> {
        const GEOSPreparedGeometry* prep =
            GEOSPrepare_r(ctx.handle, geom.get());
        if (prep == nullptr) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              err_buf.empty() ? "failed to prepare GEOS geometry" : err_buf);
        }

        auto impl = std::make_unique<PreparedGeometryHandle::Impl>();
        impl->geom = geom.release();
        impl->prep = prep;
        return std::make_shared<PreparedGeometryHandle>(std::move(impl));
      });
}

Result<std::shared_ptr<const PreparedGeometryHandle>>
PreparedGeometryCache::MaybeGetOrPrepare(size_t slot_idx, std::string_view wkb,
                                         bool force_prepare) {
  if (slot_idx >= 2u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "invalid prepared geometry cache slot {}", slot_idx);
  }

  if (wkb.empty()) {
    if (!force_prepare) {
      return std::shared_ptr<const PreparedGeometryHandle>{};
    }
    return PrepareWkb(wkb);
  }

  Slot& slot = slots[slot_idx];
  const uint64_t hash = HashBytes64(wkb);
  const bool same_wkb = (slot.wkb_len == wkb.size() && slot.wkb_hash == hash &&
                         slot.last_wkb == wkb);

  if (same_wkb) {
    if (slot.consecutive_hits < UINT32_MAX) {
      ++slot.consecutive_hits;
    }
    if (slot.prepared != nullptr) {
      return slot.prepared;
    }
    if (!force_prepare && slot.consecutive_hits < 2u) {
      return std::shared_ptr<const PreparedGeometryHandle>{};
    }

    auto prep_res = PrepareWkb(wkb);
    if (!prep_res.ok()) {
      return prep_res.status();
    }
    slot.prepared = std::move(prep_res).value();
    return slot.prepared;
  }

  if (force_prepare) {
    auto prep_res = PrepareWkb(wkb);
    if (!prep_res.ok()) {
      slot.wkb_hash = 0;
      slot.wkb_len = 0;
      slot.last_wkb.clear();
      slot.consecutive_hits = 0;
      slot.prepared.reset();
      return prep_res.status();
    }
    slot.wkb_hash = hash;
    slot.wkb_len = wkb.size();
    slot.last_wkb.assign(wkb.data(), wkb.size());
    slot.consecutive_hits = 1u;
    slot.prepared = std::move(prep_res).value();
    return slot.prepared;
  }

  slot.wkb_hash = hash;
  slot.wkb_len = wkb.size();
  slot.last_wkb.assign(wkb.data(), wkb.size());
  slot.consecutive_hits = 1u;
  slot.prepared.reset();
  return std::shared_ptr<const PreparedGeometryHandle>{};
}

void PreparedGeometryCache::Clear() noexcept {
  for (Slot& slot : slots) {
    slot.wkb_hash = 0;
    slot.wkb_len = 0;
    slot.last_wkb.clear();
    slot.consecutive_hits = 0;
    slot.prepared.reset();
  }
}

struct PreparedGeometryLruCache::Impl {
  struct Entry {
    uint64_t key = 0;
    std::shared_ptr<const PreparedGeometryHandle> handle;
  };

  size_t capacity = 256;
  std::list<Entry> lru;
  ankerl::unordered_dense::map<uint64_t, std::list<Entry>::iterator> index;

  explicit Impl(size_t cap) : capacity(cap) {}
};

PreparedGeometryLruCache::PreparedGeometryLruCache(size_t capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

PreparedGeometryLruCache::~PreparedGeometryLruCache() noexcept = default;
PreparedGeometryLruCache::PreparedGeometryLruCache(
    PreparedGeometryLruCache&&) noexcept = default;
PreparedGeometryLruCache& PreparedGeometryLruCache::operator=(
    PreparedGeometryLruCache&&) noexcept = default;

Result<std::shared_ptr<const PreparedGeometryHandle>>
PreparedGeometryLruCache::GetOrPrepare(uint64_t key, std::string_view wkb,
                                       bool* out_hit) {
  if (out_hit != nullptr) {
    *out_hit = false;
  }
  if (impl_ == nullptr) {
    impl_ = std::make_unique<Impl>(256u);
  }

  if (impl_->capacity == 0u) {
    return PrepareWkb(wkb);
  }

  auto it = impl_->index.find(key);
  if (it != impl_->index.end()) {
    impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
    if (out_hit != nullptr) {
      *out_hit = true;
    }
    return it->second->handle;
  }

  auto prep_res = PrepareWkb(wkb);
  if (!prep_res.ok()) {
    return prep_res.status();
  }

  if (impl_->index.size() >= impl_->capacity) {
    const uint64_t victim_key = impl_->lru.back().key;
    impl_->index.erase(victim_key);
    impl_->lru.pop_back();
  }

  impl_->lru.push_front(Impl::Entry{key, prep_res.value()});
  impl_->index.emplace(key, impl_->lru.begin());
  return std::move(prep_res).value();
}

void PreparedGeometryLruCache::Clear() noexcept {
  if (impl_ != nullptr) {
    impl_->index.clear();
    impl_->lru.clear();
  }
}

size_t PreparedGeometryLruCache::size() const noexcept {
  return (impl_ != nullptr) ? impl_->index.size() : 0u;
}

// -----------------------------------------------------------------------------
// Stage 1A WKT/WKB Codec & Validity Primitives
// -----------------------------------------------------------------------------

Result<std::string> ParseWktToCanonicalWkb(std::string_view wkt) {
  if (wkt.empty() || wkt.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "invalid WKT geometry");
  }
  if (ContainsNonFiniteWktToken(wkt)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "non-finite coordinate is not allowed in WKT");
  }

  return WithGeosContext([&](GeosContextGuard& ctx,
                             std::string& err_buf) -> Result<std::string> {
    const std::string wkt_cstr(wkt);
    ScopedGeosGeom geom(
        GEOSWKTReader_read_r(ctx.handle, ctx.wkt_reader, wkt_cstr.c_str()),
        GeosGeomDeleter{ctx.handle});
    if (!geom) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           err_buf.empty() ? "invalid WKT geometry" : err_buf);
    }

    const char has_z = GEOSHasZ_r(ctx.handle, geom.get());
    const char has_m = GEOSHasM_r(ctx.handle, geom.get());
    if (has_z == 2 || has_m == 2) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          err_buf.empty() ? "failed to inspect geometry dimensions" : err_buf);
    }
    if (has_z == 1 || has_m == 1) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "3D (Z) and measured (M) geometries are not supported");
    }

    const int type_id = GEOSGeomTypeId_r(ctx.handle, geom.get());
    if (type_id < GEOS_POINT || type_id > GEOS_GEOMETRYCOLLECTION) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "curved or unsupported geometry type is not supported");
    }

    return WriteGeomToCanonicalWkb(ctx, geom.get(), err_buf);
  });
}

Result<std::string> FormatWkbToWkt(std::string_view wkb) {
  return WithUnaryWkb(
      wkb,
      [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
          const std::string& err_buf) -> Result<std::string> {
        char* wkt_raw =
            GEOSWKTWriter_write_r(ctx.handle, ctx.wkt_writer, geom.get());
        if (wkt_raw == nullptr) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              err_buf.empty() ? "failed to format WKT geometry" : err_buf);
        }
        std::string out(wkt_raw);
        GEOSFree_r(ctx.handle, wkt_raw);
        return out;
      });
}

Result<bool> IsValidWkb(std::string_view wkb) {
  return WithUnaryWkb(
      wkb,
      [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
          const std::string& err_buf) -> Result<bool> {
        const char valid = GEOSisValid_r(ctx.handle, geom.get());
        return CheckGeosPredicateChar(valid, err_buf,
                                      "failed to evaluate geometry validity");
      });
}

Result<int64_t> CountWkbPoints(std::string_view wkb) {
  return WithUnaryWkb(
      wkb,
      [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
          const std::string& err_buf) -> Result<int64_t> {
        const char is_empty = GEOSisEmpty_r(ctx.handle, geom.get());
        if (is_empty == 2) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              err_buf.empty() ? "failed to check empty geometry" : err_buf);
        }
        if (is_empty == 1) {
          return int64_t{0};
        }

        const int n = GEOSGetNumCoordinates_r(ctx.handle, geom.get());
        if (n < 0) {
          return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                               err_buf.empty()
                                   ? "failed to count geometry coordinates"
                                   : err_buf);
        }
        return static_cast<int64_t>(n);
      });
}

// -----------------------------------------------------------------------------
// Stage 1B GEOS 3.15 Compute Entry Points
// -----------------------------------------------------------------------------

Result<bool> EvalSpatialRel(SpatialRelOp op, std::string_view wkb_a,
                            std::string_view wkb_b) {
  return WithBinaryWkb(wkb_a, wkb_b,
                       [&](GeosContextGuard& ctx, const GEOSGeometry* ga,
                           const GEOSGeometry* gb, const std::string& err_buf) {
                         return EvalUnpreparedRelOnGeoms(ctx.handle, op, ga, gb,
                                                         err_buf);
                       });
}

Result<bool> EvalPreparedRel(SpatialRelOp op,
                             const PreparedGeometryHandle& prep_a,
                             std::string_view wkb_b) {
  return WithPreparedWkb(
      prep_a, wkb_b,
      [&](GeosContextGuard& ctx, const GEOSGeometry* gb,
          const std::string& err_buf) -> Result<bool> {
        const GEOSPreparedGeometry* pg1 = prep_a.impl().prep;
        if (op == SpatialRelOp::EQUALS) {
          return CheckGeosPredicateChar(
              GEOSEquals_r(ctx.handle, prep_a.impl().geom, gb), err_buf,
              "GEOSEquals_r failed");
        }

        char ret = 2;
        switch (op) {
          case SpatialRelOp::INTERSECTS:
            ret = GEOSPreparedIntersects_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::CONTAINS:
            ret = GEOSPreparedContains_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::WITHIN:
            ret = GEOSPreparedWithin_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::COVERS:
            ret = GEOSPreparedCovers_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::COVERED_BY:
            ret = GEOSPreparedCoveredBy_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::TOUCHES:
            ret = GEOSPreparedTouches_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::CROSSES:
            ret = GEOSPreparedCrosses_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::OVERLAPS:
            ret = GEOSPreparedOverlaps_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::DISJOINT:
            ret = GEOSPreparedDisjoint_r(ctx.handle, pg1, gb);
            break;
          case SpatialRelOp::EQUALS:
            break;
        }
        return CheckGeosPredicateChar(ret, err_buf,
                                      "GEOS prepared predicate failed");
      });
}

Result<bool> EvalPreparedIntersectsXY(const PreparedGeometryHandle& prep_a,
                                      double x, double y) {
  return WithPreparedXY(
      prep_a, x, y, [&](GeosContextGuard& ctx, const std::string& err_buf) {
        const char ret =
            GEOSPreparedIntersectsXY_r(ctx.handle, prep_a.impl().prep, x, y);
        return CheckGeosPredicateChar(ret, err_buf,
                                      "GEOSPreparedIntersectsXY_r failed");
      });
}

Result<bool> EvalPreparedContainsXY(const PreparedGeometryHandle& prep_a,
                                    double x, double y) {
  return WithPreparedXY(
      prep_a, x, y, [&](GeosContextGuard& ctx, const std::string& err_buf) {
        const char ret =
            GEOSPreparedContainsXY_r(ctx.handle, prep_a.impl().prep, x, y);
        return CheckGeosPredicateChar(ret, err_buf,
                                      "GEOSPreparedContainsXY_r failed");
      });
}

Result<double> EvalDistance(std::string_view wkb_a, std::string_view wkb_b) {
  return WithBinaryWkb(
      wkb_a, wkb_b,
      [&](GeosContextGuard& ctx, const GEOSGeometry* ga, const GEOSGeometry* gb,
          const std::string& err_buf) -> Result<double> {
        double dist = 0.0;
        if (GEOSDistance_r(ctx.handle, ga, gb, &dist) == 0) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              err_buf.empty() ? "GEOSDistance_r failed" : err_buf);
        }
        return dist;
      });
}

Result<double> EvalPreparedDistance(const PreparedGeometryHandle& prep_a,
                                    std::string_view wkb_b) {
  return WithPreparedWkb(
      prep_a, wkb_b,
      [&](GeosContextGuard& ctx, const GEOSGeometry* gb,
          const std::string& err_buf) -> Result<double> {
        double dist = 0.0;
        if (GEOSPreparedDistance_r(ctx.handle, prep_a.impl().prep, gb, &dist) ==
            0) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              err_buf.empty() ? "GEOSPreparedDistance_r failed" : err_buf);
        }
        return dist;
      });
}

Result<bool> EvalDWithin(std::string_view wkb_a, std::string_view wkb_b,
                         double dist) {
  if (std::isnan(dist)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "distance threshold cannot be NaN");
  }
  return WithBinaryWkb(
      wkb_a, wkb_b,
      [&](GeosContextGuard& ctx, const GEOSGeometry* ga, const GEOSGeometry* gb,
          const std::string& err_buf) -> Result<bool> {
        if (dist < 0.0) {
          return false;
        }
        const char ret = GEOSDistanceWithin_r(ctx.handle, ga, gb, dist);
        return CheckGeosPredicateChar(ret, err_buf,
                                      "GEOSDistanceWithin_r failed");
      });
}

Result<bool> EvalPreparedDWithin(const PreparedGeometryHandle& prep_a,
                                 std::string_view wkb_b, double dist) {
  if (std::isnan(dist)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "distance threshold cannot be NaN");
  }
  return WithPreparedWkb(prep_a, wkb_b,
                         [&](GeosContextGuard& ctx, const GEOSGeometry* gb,
                             const std::string& err_buf) -> Result<bool> {
                           if (dist < 0.0) {
                             return false;
                           }
                           const char ret = GEOSPreparedDistanceWithin_r(
                               ctx.handle, prep_a.impl().prep, gb, dist);
                           return CheckGeosPredicateChar(
                               ret, err_buf,
                               "GEOSPreparedDistanceWithin_r failed");
                         });
}

Result<NearestPointPair> EvalNearestPoints(std::string_view wkb_a,
                                           std::string_view wkb_b) {
  return WithBinaryWkb(
      wkb_a, wkb_b,
      [&](GeosContextGuard& ctx, const GEOSGeometry* ga, const GEOSGeometry* gb,
          const std::string& err_buf) {
        ScopedGeosCoordSeq cs(GEOSNearestPoints_r(ctx.handle, ga, gb),
                              GeosCoordSeqDeleter{ctx.handle});
        return ExtractNearestPointPair(ctx.handle, std::move(cs), err_buf);
      });
}

Result<NearestPointPair> EvalPreparedNearestPoints(
    const PreparedGeometryHandle& prep_a, std::string_view wkb_b) {
  return WithPreparedWkb(
      prep_a, wkb_b,
      [&](GeosContextGuard& ctx, const GEOSGeometry* gb,
          const std::string& err_buf) {
        ScopedGeosCoordSeq cs(
            GEOSPreparedNearestPoints_r(ctx.handle, prep_a.impl().prep, gb),
            GeosCoordSeqDeleter{ctx.handle});
        return ExtractNearestPointPair(ctx.handle, std::move(cs), err_buf);
      });
}

Result<double> EvalArea(std::string_view wkb) {
  return WithUnaryWkb(wkb,
                      [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
                          const std::string& err_buf) -> Result<double> {
                        double area = 0.0;
                        if (GEOSArea_r(ctx.handle, geom.get(), &area) == 0) {
                          return Status::Error(
                              SqlState::INVALID_PARAMETER_VALUE,
                              err_buf.empty() ? "GEOSArea_r failed" : err_buf);
                        }
                        return area;
                      });
}

Result<double> EvalLength(std::string_view wkb) {
  return WithUnaryWkb(wkb, [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
                               const std::string& err_buf) {
    return EvalComponentLengthRec(ctx.handle, geom.get(),
                                  /*want_linear=*/true, err_buf);
  });
}

Result<double> EvalPerimeter(std::string_view wkb) {
  return WithUnaryWkb(wkb, [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
                               const std::string& err_buf) {
    return EvalComponentLengthRec(ctx.handle, geom.get(),
                                  /*want_linear=*/false, err_buf);
  });
}

Result<std::string> EvalCentroidWkb(std::string_view wkb) {
  return WithUnaryWkb(
      wkb,
      [&](GeosContextGuard& ctx, ScopedGeosGeom& geom,
          const std::string& err_buf) -> Result<std::string> {
        ScopedGeosGeom centroid(GEOSGetCentroid_r(ctx.handle, geom.get()),
                                GeosGeomDeleter{ctx.handle});
        if (!centroid) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              err_buf.empty() ? "GEOSGetCentroid_r failed" : err_buf);
        }
        return WriteGeomToCanonicalWkb(ctx, centroid.get(), err_buf);
      });
}

}  // namespace rocksql::geometry_geos
