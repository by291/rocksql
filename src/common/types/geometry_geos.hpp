#pragma once

// =============================================================================
// common/types/geometry_geos.hpp — Compile-Firewalled GEOS C API Gateway
// =============================================================================
//
// Exposes pure C++20 `Status`/`Result<T>` wrappers over `libgeos_c` (`GEOS::geos_c`)
// for WKT <-> canonical 2D LE ISO WKB conversion, OGC validity checking, and
// coordinate counting.
//
// Compile-Firewall Invariant:
//   `<geos_c.h>` is strictly confined to `src/common/types/geometry_geos.cpp`
//   (enforced by `scripts/check_layer_deps.py` Rule 2ab) and MUST NEVER leak
//   into this header or any other file in `src/`.
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql::geometry_geos {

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

}  // namespace rocksql::geometry_geos
