#pragma once

// =============================================================================
// common/types/geometry_codec.hpp — `RSG1` Envelope & WKT/WKB/GeoJSON Codec
// =============================================================================
//
// Encodes, decodes, validates, and formats RockSQL `TypeId::GEOMETRY` values
// using the fixed 40-byte `RSG1` envelope prefix followed by canonical 2D
// little-endian ISO/OGC WKB:
//
//   `[version_flags:1B][geom_subtype:1B][reserved:2B][srid:4B LE]`
//   `[bbox:32B (min_x, min_y, max_x, max_y as float64 LE)][2D LE ISO WKB...]`
//
// Supported Input & Output Formats:
//   - Binary WKB & PostGIS EWKB (both NDR little-endian `0x01` and XDR
//     big-endian `0x00`, including embedded EWKB SRID flag `0x20000000`).
//   - Text WKT, EWKT (`SRID=N;<WKT>`), and PostGIS EWKB Hex (auto-detected).
//   - RFC 7946 GeoJSON via `jsonb_utils.hpp` (keeping `<simdjson.h>` confined
//     to `jsonb_codec.cpp`).
//
// Validation Guarantees:
//   - Rejects Z/M/ZM geometries and >2D GeoJSON positions with
//     `SqlState::FEATURE_NOT_SUPPORTED` (`0A000`).
//   - Rejects non-finite coordinates (`NaN`/`Inf`), truncated/malformed WKB,
//     out-of-range SRIDs, invalid GeoJSON, and typmod mismatches with
//     `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "common/types/geometry_types.hpp"

namespace rocksql::geometry_codec {

// -----------------------------------------------------------------------------
// Zero-Allocation `RSG1` Header Inspection & Canonical Ordering
// -----------------------------------------------------------------------------

// Reads and validates the 40-byte `RSG1` envelope header without copying or
// parsing the trailing WKB payload.
[[nodiscard]] Result<GeometryHeader> ReadHeader(std::string_view rsg1);

// Returns the canonical 2D LE ISO WKB payload slice starting at byte offset 40
// (or an empty view if `rsg1.size() <= kGeomHeaderBytes`).
[[nodiscard]] std::string_view WkbSlice(std::string_view rsg1) noexcept;

// Deterministic total order (`-1`, `0`, `+1`) matching PostGIS binary equality
// and B-Tree ordering: compares `(srid, wkb_bytes)` lexicographically.
[[nodiscard]] int CompareGeometryBytes(std::string_view a,
                                       std::string_view b) noexcept;

// -----------------------------------------------------------------------------
// Direct Binary & Text Ingestion -> Canonical `RSG1`
// -----------------------------------------------------------------------------

// Validates and normalizes raw WKB or EWKB (LE/BE, optional `0x20000000` SRID)
// into a canonical `RSG1` buffer. When `override_srid < 0`, preserves the
// embedded EWKB SRID (or `0` if absent); otherwise enforces `override_srid`.
[[nodiscard]] Result<std::string> EncodeFromWkb(std::string_view wkb_or_ewkb,
                                                int32_t override_srid = -1);

// Directly encodes a finite 2D point `(x, y)` with `srid` into a 61-byte
// `RSG1` buffer (`40B header + 21B WKB`).
[[nodiscard]] Result<std::string> EncodePoint(double x, double y,
                                              int32_t srid = 0);

// Encodes an axis-aligned 2D bounding box `[xmin, ymin, xmax, ymax]`, yielding:
//   - `POINT` when `xmin == xmax && ymin == ymax`,
//   - 2-point `LINESTRING` when 1D-degenerate,
//   - 5-vertex closed `POLYGON` otherwise.
// Rejects `xmin > xmax || ymin > ymax`, non-finite bounds, or invalid `srid`
// with `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
[[nodiscard]] Result<std::string> EncodeEnvelope(double xmin, double ymin,
                                                 double xmax, double ymax,
                                                 int32_t srid = 0);

// Parses EWKB hex, EWKT (`SRID=N;...`), or WKT text into canonical `RSG1`.
// When `override_srid < 0`, keeps the input's embedded SRID (or `0`).
[[nodiscard]] Result<std::string> ParseText(std::string_view text,
                                            int32_t override_srid = -1);

// Parses RFC 7946 GeoJSON text (delegating JSON parsing to `jsonb`) into
// canonical `RSG1` with `srid = 0`.
[[nodiscard]] Result<std::string> ParseGeoJsonText(std::string_view json_text);

// Parses a pre-encoded RockSQL Binary JSONB slice representing a GeoJSON
// geometry object into canonical `RSG1` with `srid = 0`.
[[nodiscard]] Result<std::string> ParseGeoJsonBinary(
    std::string_view jsonb_bytes);

// -----------------------------------------------------------------------------
// Formatting, SRID Transform, Envelope Derivation & Typmod Enforcement
// -----------------------------------------------------------------------------

// Formats `rsg1` as uppercase PostGIS EWKB hex (embedding `0x20000000` + SRID
// iff `srid != 0`).
[[nodiscard]] Result<std::string> FormatEwkbHex(std::string_view rsg1);

// Formats `rsg1` as WKT (without SRID prefix).
[[nodiscard]] Result<std::string> FormatWkt(std::string_view rsg1);

// Formats `rsg1` as EWKT (`"SRID=<n>;<wkt>"` when `srid != 0`, else WKT).
[[nodiscard]] Result<std::string> FormatEwkt(std::string_view rsg1);

// Extracts the canonical 2D LE ISO WKB bytes (without SRID) from `rsg1`.
[[nodiscard]] Result<std::string> FormatWkb(std::string_view rsg1);

// Formats `rsg1` as an RFC 7946 GeoJSON geometry object string.
[[nodiscard]] Result<std::string> FormatGeoJson(std::string_view rsg1);

// Returns a copy of `rsg1` with its header SRID updated to `new_srid` in O(1).
[[nodiscard]] Result<std::string> WithSrid(std::string_view rsg1,
                                           int32_t new_srid);

// Computes the `ST_Envelope` geometry of `rsg1` in O(1) directly from the
// header `BBox2D` (returning `rsg1` unchanged if `is_empty()`).
[[nodiscard]] Result<std::string> ComputeEnvelopeGeometry(
    std::string_view rsg1);

// Verifies that `rsg1` satisfies `(expected_subtype, expected_srid)` typmod
// constraints (`ANY`/`0` mean unconstrained), raising `22023` on mismatch.
[[nodiscard]] Status ValidateTypmod(std::string_view rsg1,
                                    GeometrySubtype expected_subtype,
                                    int32_t expected_srid);

}  // namespace rocksql::geometry_codec
