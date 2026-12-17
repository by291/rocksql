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
//   - Per-call `GeosErrorScope` installs a stack-local error buffer as the
//     context's message handler `userdata` and clears it on scope exit so GEOS
//     never aborts, prints to stderr, or dereferences dangling pointers.
// =============================================================================

#include "common/types/geometry_geos.hpp"

#include <geos_c.h>

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace rocksql::geometry_geos {
namespace {

// -----------------------------------------------------------------------------
// Thread-Local Reentrant GEOS Context & Scoped Error Capture
// -----------------------------------------------------------------------------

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
    if (handle == nullptr) {
      return;
    }
    if (wkb_writer != nullptr) {
      GEOSWKBWriter_destroy_r(handle, wkb_writer);
    }
    if (wkb_reader != nullptr) {
      GEOSWKBReader_destroy_r(handle, wkb_reader);
    }
    if (wkt_writer != nullptr) {
      GEOSWKTWriter_destroy_r(handle, wkt_writer);
    }
    if (wkt_reader != nullptr) {
      GEOSWKTReader_destroy_r(handle, wkt_reader);
    }
    GEOS_finish_r(handle);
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

// RAII deleter for `GEOSGeometry*` bound to a thread-local context handle.
struct GeosGeomDeleter {
  GEOSContextHandle_t handle = nullptr;
  void operator()(GEOSGeometry* g) const noexcept {
    if (g != nullptr && handle != nullptr) {
      GEOSGeom_destroy_r(handle, g);
    }
  }
};

using ScopedGeosGeom = std::unique_ptr<GEOSGeometry, GeosGeomDeleter>;

// -----------------------------------------------------------------------------
// WKT Input Hygiene Helpers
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
      GEOSWKBReader_read_r(
          ctx.handle, ctx.wkb_reader,
          reinterpret_cast<const unsigned char*>(wkb.data()), wkb.size()),
      GeosGeomDeleter{ctx.handle});
  if (!geom) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf->empty() ? "invalid WKB geometry" : *err_buf);
  }
  return geom;
}

}  // namespace

// -----------------------------------------------------------------------------
// Public Compile-Firewalled GEOS Operations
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

  GeosContextGuard& ctx = ThreadGeosContext();
  if (!ctx.valid()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "failed to initialize GEOS context");
  }

  std::string err_buf;
  GeosErrorScope err_scope(ctx.handle, &err_buf);

  const std::string wkt_cstr(wkt);
  ScopedGeosGeom geom(
      GEOSWKTReader_read_r(ctx.handle, ctx.wkt_reader, wkt_cstr.c_str()),
      GeosGeomDeleter{ctx.handle});
  if (!geom) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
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
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "3D (Z) and measured (M) geometries are not supported");
  }

  const int type_id = GEOSGeomTypeId_r(ctx.handle, geom.get());
  if (type_id < GEOS_POINT || type_id > GEOS_GEOMETRYCOLLECTION) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "curved or unsupported geometry type is not supported");
  }

  size_t wkb_size = 0;
  unsigned char* wkb_raw = GEOSWKBWriter_write_r(ctx.handle, ctx.wkb_writer,
                                                 geom.get(), &wkb_size);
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

Result<std::string> FormatWkbToWkt(std::string_view wkb) {
  GeosContextGuard& ctx = ThreadGeosContext();
  if (!ctx.valid()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "failed to initialize GEOS context");
  }

  std::string err_buf;
  GeosErrorScope err_scope(ctx.handle, &err_buf);

  auto geom_res = ReadWkbInternal(ctx, wkb, &err_buf);
  if (!geom_res.ok()) {
    return geom_res.status();
  }

  char* wkt_raw =
      GEOSWKTWriter_write_r(ctx.handle, ctx.wkt_writer, geom_res.value().get());
  if (wkt_raw == nullptr) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to format WKT geometry" : err_buf);
  }

  std::string out(wkt_raw);
  GEOSFree_r(ctx.handle, wkt_raw);
  return out;
}

Result<bool> IsValidWkb(std::string_view wkb) {
  GeosContextGuard& ctx = ThreadGeosContext();
  if (!ctx.valid()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "failed to initialize GEOS context");
  }

  std::string err_buf;
  GeosErrorScope err_scope(ctx.handle, &err_buf);

  auto geom_res = ReadWkbInternal(ctx, wkb, &err_buf);
  if (!geom_res.ok()) {
    return geom_res.status();
  }

  const char valid = GEOSisValid_r(ctx.handle, geom_res.value().get());
  if (valid == 2) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to evaluate geometry validity" : err_buf);
  }

  return valid == 1;
}

Result<int64_t> CountWkbPoints(std::string_view wkb) {
  GeosContextGuard& ctx = ThreadGeosContext();
  if (!ctx.valid()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "failed to initialize GEOS context");
  }

  std::string err_buf;
  GeosErrorScope err_scope(ctx.handle, &err_buf);

  auto geom_res = ReadWkbInternal(ctx, wkb, &err_buf);
  if (!geom_res.ok()) {
    return geom_res.status();
  }

  const char is_empty = GEOSisEmpty_r(ctx.handle, geom_res.value().get());
  if (is_empty == 2) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to check empty geometry" : err_buf);
  }
  if (is_empty == 1) {
    return int64_t{0};
  }

  const int n = GEOSGetNumCoordinates_r(ctx.handle, geom_res.value().get());
  if (n < 0) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        err_buf.empty() ? "failed to count geometry coordinates" : err_buf);
  }
  return static_cast<int64_t>(n);
}

}  // namespace rocksql::geometry_geos
