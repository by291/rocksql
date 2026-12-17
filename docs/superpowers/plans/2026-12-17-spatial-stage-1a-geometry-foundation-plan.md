# Spatial Stage 1A: `GEOMETRY` Type & Storage/Protocol Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add first-class `TypeId::GEOMETRY` (with optional PostGIS typmod `GEOMETRY(Subtype, SRID)`), the `RSG1` O(1)-BBox binary envelope, `GEOS::geos_c` compile firewall, `TOAST`/Catalog/Wire/`COPY`/`PAX` pass-through integration, and Stage 1A WKT/WKB/GeoJSON constructors and metadata accessors.

**Architecture:** Isolate `GEOS::geos_c` strictly inside `rocksql_common` (`src/common/types/geometry_geos.cpp`), pair it with a pure C++20 `RSG1` 40-byte envelope & WKB/GeoJSON codec (`geometry_codec.{hpp,cpp}` reusing `jsonb_utils.hpp` so `simdjson.h` stays confined), and wire `TypeId::GEOMETRY` as an `IsVarLenBytes()` + `TOAST`-eligible type with `ExtraTypeInfoKind::GEOMETRY` so `sizeof(LogicalType)` remains 24 bytes and all downstream stages (`1B`–`3B`) build with zero format migration.

**Tech Stack:** C++20, CMake 3.22+, vcpkg (`geos` -> `GEOS::geos_c`), RocksDB 5-CF (`cf_blob` TOAST), Protobuf (`catalog.proto`), `libpg-query`, `simdjson` (indirect via `jsonb_utils.hpp`), GTest.

**Spec:** `docs/superpowers/specs/2026-12-17-spatial-htap-architecture-design.md`

---

## Global Constraints

- **Compile firewall (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):**
  - `<geos_c.h>` and `<geos/...>` MUST NEVER appear in any `.hpp` file under `src/`; `<geos_c.h>` is strictly confined to `src/common/types/geometry_geos.cpp` (`GEOS::geos_c` linked `PRIVATE` on `rocksql_common`); `<geos/...>` C++ headers are forbidden everywhere.
  - `"common/types/geometry_geos.cpp"` is added to `tls_allowlist` in `scripts/check_layer_deps.py` strictly for its mechanical `thread_local` `GEOSContextHandle_t` scratch handle (zero session/query state).
  - `simdjson_allowlist` stays `{"common/types/jsonb_codec.cpp"}` (GeoJSON text parsing routes through `jsonb::ParseTextToBinary` / `jsonb::DecodeBinaryToNode`).
  - Zero `dynamic_cast<...>`, zero `phase*` test filenames, zero `src/` warnings under `-Wall -Wextra -Wpedantic`, all touched `.cpp` TUs `<= 2,500` LOC.
- **Type & binary stability:**
  - `sizeof(LogicalType) == 24` (`static_assert` enforced).
  - `RSG1` header is exactly 40 bytes: `[version_flags:1B][geom_subtype:1B][reserved:2B][srid:4B LE][bbox:32B (4x f64 LE)][canonical 2D LE ISO WKB]`.
  - PG OIDs: `kGeometryPgOid = 6010` (`geometry`), `kGeometryArrayPgOid = 6011` (`_geometry`).
  - `catalog.proto` `LogicalTypePb` uses strictly fresh tags `9` (`uint32 geom_subtype`) and `10` (`int32 geom_srid`).
  - Typmod encoding: unconstrained (`subtype == ANY && srid == 0`) -> `-1`; constrained -> `(srid << 8) | (subtype << 2)` with `0 <= srid <= 999999`.
- **Verification commands:** `cmake --build build --target <target> -j`, `ctest --test-dir build --output-on-failure -R <regex>`, and `python3 scripts/check_layer_deps.py`.

## Review Focus

1. **NaN / Inf / 3D-Z / M / truncated / big-endian XDR & EWKB inputs**: `POINT(NaN 1)` and truncated WKB must fail with `SQLSTATE 22023`; `POINT Z (1 2 3)` / 3D WKB (`0x80000000`) / M WKB (`0x40000000`) must fail with `SQLSTATE 0A000`; valid big-endian XDR WKB and EWKB with SRID flag (`0x20000000`) must normalize cleanly into canonical 2D little-endian `RSG1`. (Pinned in Task 1)
2. **`EMPTY` geometries across accessors, typmod, wire, and PAX**: `'POINT EMPTY'`, `'POLYGON EMPTY'`, `'GEOMETRYCOLLECTION EMPTY'` must satisfy matching subtype typmod, yield `ST_IsEmpty() = true`, `ST_NPoints() = 0`, `NULL` for `ST_X`/`ST_Y`/`ST_XMin`/`ST_YMin`/`ST_XMax`/`ST_YMax`, and round-trip cleanly through EWKB hex wire and PAX. (Pinned in Tasks 1, 4, 5)
3. **Typmod enforcement across every write & cast entry point**: Writing a wrong subtype or wrong SRID into `GEOMETRY(Point, 4326)` via `INSERT`, `UPDATE`, `COPY FROM`, `DEFAULT`, or `CAST(... AS geometry(Point, 4326))` must fail with `SQLSTATE 22023`, while `NULL` and `'SRID=4326;POINT EMPTY'` succeed. (Pinned in Tasks 3, 5)
4. **`ST_X`/`ST_Y` on non-Point and `ST_MakeEnvelope` inverted/degenerate bounds**: `ST_X(linestring)` / `ST_Y(polygon)` must fail with `SQLSTATE 22023`; `ST_MakeEnvelope(10, 0, 5, 5)` (`xmin > xmax` or `ymin > ymax`) must fail with `22023`; `xmin == xmax && ymin == ymax` returns a `POINT`; 1D-degenerate returns a `LINESTRING`. (Pinned in Task 4)
5. **Large `GEOMETRY` (>10 KB polygon) across `TOAST` (`cf_blob`), `PAX` columnar replica, and `COPY JSONL`**: A 1,000-vertex polygon must externalize to `cf_blob`, survive `UPDATE` without corrupting pointers, flush/scan bit-identically via `PAX`, and round-trip via `COPY FORMAT jsonl` (accepting both EWKB-hex/WKT strings and GeoJSON objects). (Pinned in Tasks 2, 5)

---

## File Map

| Area | Files | Responsibility |
| :--- | :--- | :--- |
| Build & Firewall | `vcpkg.json`, `CMakeLists.txt`, `scripts/check_layer_deps.py` | Add `geos` (`GEOS::geos_c` PRIVATE on `rocksql_common`), enforce `geos_allowlist` + `tls_allowlist` |
| Geometry Kernel | `src/common/types/geometry_types.hpp` (new), `geometry_geos.{hpp,cpp}` (new), `geometry_codec.{hpp,cpp}` (new) | `BBox2D`, `GeometrySubtype`, typmod pack/unpack, thread-local `GEOSContextHandle_t`, `RSG1` envelope, WKB/EWKB/WKT/EWKT/GeoJSON codecs |
| Core Types & Storage | `src/common/types/{type,value,value_compare,composite_codec,jsonb_ops,jsonb_patch,sql_json_convert}.*`, `src/common/vector/{type_traits.hpp,vector.*}`, `src/runtime/row_layout*.cpp`, `src/storage/{toast_codec.*,key_codec.cpp,scan_predicate.cpp}` | `TypeId::GEOMETRY`, `GeometryTypeInfo`, `Value`/`Vector`, `RowLayout`, `TOAST` (`cf_blob`), `KeyCodec`, `CompositeCodec` |
| Catalog & `pg_catalog` | `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`, `src/catalog/pg_catalog/{pg_live_catalog_tables,pg_formatters}.cpp` | Protobuf typmod persistence (`tags 9..10`), `pg_type` OIDs `6010`/`6011`, `pg_attribute.atttypmod`, `format_type` |
| Parser & Binder | `src/parser/{parse_expr,ast_format}.cpp`, `src/binder/{bind_expr,bind_ddl_index}.cpp`, `src/ddl/alter_table_columns.cpp` | `GEOMETRY[(Subtype[, SRID])]` parsing/formatting, `TEXT`/`BYTEA`/`GEOMETRY` casts, DML typmod enforcement |
| Stage 1A Builtins | `src/function/builtins/geometry.cpp` (new), `src/function/builtins/builtin_registration.hpp`, `src/function/function_registry.cpp` | 20+ Stage 1A constructors, I/O formatters, metadata & coordinate accessors |
| Engine, PAX, Wire, COPY | `src/execution/{tuple_utils,point_executor,runtime_filter,expr/expr_scalar_helpers,stats/stats_analyzer,operators/{values,update,index_scan_bounds,merge_join,hash_join_internal}}.*`, `src/optimizer/{rewrites/constant_folding,analysis/predicate_properties,cbo/{selectivity_scalar,selectivity_join_index}}.cpp`, `src/plan/explain.cpp`, `src/function/{aggregate_function.hpp,builtins/{agg_collection,agg_ordered,math}.cpp}`, `src/columnar/{pax_codec_internal.hpp,pax_encoder.cpp,pax_segment_writer.cpp}`, `src/server/{wire/pg_wire.cpp,copy/copy_jsonl.cpp}` | Exhaustive `TypeId` wiring, PAX `PLAIN` pass-through, PG Wire EWKB hex + typmod, `COPY` TEXT/CSV/JSONL |
| Tests | `tests/unit/geometry_codec_test.cpp` (new), `tests/unit/geometry_type_test.cpp` (new), `tests/unit/geometry_functions_test.cpp` (new), `tests/integration/geometry_sql_test.cpp` (new) | Codec, type/TOAST/catalog, builtin functions, and full SQL/Wire/COPY/PAX integration tests |

---

### Task 1: `geos` Dependency, Compile Firewall, `RSG1` Envelope & WKT/WKB/GeoJSON Codec

**Files:**
- Modify: `vcpkg.json:1-33`, `CMakeLists.txt:30-47,133-214,642-685`, `scripts/check_layer_deps.py:1160-1170,2143-2176`
- Create: `src/common/types/geometry_types.hpp`, `src/common/types/geometry_geos.hpp`, `src/common/types/geometry_geos.cpp`, `src/common/types/geometry_codec.hpp`, `src/common/types/geometry_codec.cpp`
- Test: `tests/unit/geometry_codec_test.cpp` (in `rocksql_storage_txn_tests`)

**Interfaces:**
- Consumes: `jsonb::ParseTextToBinary`, `jsonb::DecodeBinaryToNode`, `jsonb::FormatBinaryToText`, `jsonb::EncodeNodeToBinary` (`src/common/types/jsonb_utils.hpp`), `Status` / `Result<T>` (`src/common/base/status.hpp`).
- Produces:
  - `src/common/types/geometry_types.hpp`:
    - `enum class GeometrySubtype : uint8_t { ANY = 0, POINT = 1, LINESTRING = 2, POLYGON = 3, MULTIPOINT = 4, MULTILINESTRING = 5, MULTIPOLYGON = 6, GEOMETRYCOLLECTION = 7 };`
    - `struct BBox2D { double min_x, min_y, max_x, max_y; };`
    - `struct GeometryHeader { uint8_t version_flags; GeometrySubtype subtype; int32_t srid; BBox2D bbox; bool is_empty() const noexcept; };`
    - `inline constexpr size_t kGeomHeaderBytes = 40; inline constexpr int32_t kMaxGeometrySrid = 999999;`
    - `int32_t EncodeGeometryTypmod(GeometrySubtype subtype, int32_t srid) noexcept;` (`-1` if unconstrained)
    - `std::pair<GeometrySubtype, int32_t> DecodeGeometryTypmod(int32_t typmod) noexcept;`
    - `std::optional<GeometrySubtype> ParseGeometrySubtypeName(std::string_view name) noexcept;` (accepts `"geometry"`->`ANY`, `"point"`, `"linestring"`, `"polygon"`, `"multipoint"`, `"multilinestring"`, `"multipolygon"`, `"geometrycollection"`, case-insensitive)
    - `std::string_view GeometrySubtypeName(GeometrySubtype subtype) noexcept;` (`"Geometry"`, `"Point"`, `"LineString"`, `"Polygon"`, `"MultiPoint"`, `"MultiLineString"`, `"MultiPolygon"`, `"GeometryCollection"`)
    - `std::string_view GeometrySubtypeStName(GeometrySubtype subtype) noexcept;` (`"ST_Point"`, `"ST_LineString"`, etc.)
  - `src/common/types/geometry_geos.hpp`:
    - `Result<std::string> ParseWktToCanonicalWkb(std::string_view wkt);`
    - `Result<std::string> FormatWkbToWkt(std::string_view wkb);`
    - `Result<bool> IsValidWkb(std::string_view wkb);`
    - `Result<int64_t> CountWkbPoints(std::string_view wkb);`
  - `src/common/types/geometry_codec.hpp` (`namespace rocksql::geometry_codec`):
    - `Result<GeometryHeader> ReadHeader(std::string_view rsg1);`
    - `std::string_view WkbSlice(std::string_view rsg1) noexcept;`
    - `Result<std::string> EncodeFromWkb(std::string_view wkb_or_ewkb, int32_t override_srid = -1);` (`override_srid < 0` keeps embedded EWKB SRID or `0`)
    - `Result<std::string> EncodePoint(double x, double y, int32_t srid = 0);`
    - `Result<std::string> EncodeEnvelope(double xmin, double ymin, double xmax, double ymax, int32_t srid = 0);`
    - `Result<std::string> ParseText(std::string_view text, int32_t override_srid = -1);` (EWKB hex, EWKT `SRID=N;...`, or WKT)
    - `Result<std::string> ParseGeoJsonText(std::string_view json_text);`
    - `Result<std::string> ParseGeoJsonBinary(std::string_view jsonb_bytes);`
    - `Result<std::string> FormatEwkbHex(std::string_view rsg1);`
    - `Result<std::string> FormatWkt(std::string_view rsg1);`
    - `Result<std::string> FormatEwkt(std::string_view rsg1);`
    - `Result<std::string> FormatWkb(std::string_view rsg1);`
    - `Result<std::string> FormatGeoJson(std::string_view rsg1);`
    - `Result<std::string> WithSrid(std::string_view rsg1, int32_t new_srid);`
    - `Result<std::string> ComputeEnvelopeGeometry(std::string_view rsg1);`
    - `Status ValidateTypmod(std::string_view rsg1, GeometrySubtype expected_subtype, int32_t expected_srid);`
    - `int CompareGeometryBytes(std::string_view a, std::string_view b) noexcept;`

- [ ] **Step 1: Add `"geos"` to `vcpkg.json`, wire `GEOS::geos_c` in `CMakeLists.txt`, and add firewall rules in `scripts/check_layer_deps.py`**
  - Add `"geos"` to `vcpkg.json` dependencies.
  - In `CMakeLists.txt`: add `find_package(geos CONFIG REQUIRED)` (verify exact exported package/target name in `build/vcpkg_installed/arm64-osx/share/geos/geos-config.cmake` after configure), add `src/common/types/geometry_geos.cpp` and `src/common/types/geometry_codec.cpp` to `rocksql_common`, and link `GEOS::geos_c` strictly under `PRIVATE` on `rocksql_common`.
  - In `scripts/check_layer_deps.py`:
    - Add `"common/types/geometry_geos.cpp"` to `tls_allowlist` (Rule 2n).
    - Add `geos_allowlist = {"common/types/geometry_geos.cpp"}` in Rule 2ab rejecting `inc == "geos_c.h"` outside `geos_allowlist` and rejecting `inc.startswith("geos/")` everywhere (zero allowlist).
  - Run CMake configure: `cmake --preset default` and confirm `geos` resolves cleanly.

- [ ] **Step 2: Write failing unit tests in `tests/unit/geometry_codec_test.cpp`**
  - Register `tests/unit/geometry_codec_test.cpp` in `rocksql_storage_txn_tests` in `CMakeLists.txt`.
  - Include assertions covering:
    - `EncodeGeometryTypmod` / `DecodeGeometryTypmod`: `(ANY, 0) -> -1`, `(POINT, 4326) -> (4326 << 8) | (1 << 2)` round-trip, negative/out-of-range SRID rejection.
    - `RSG1` header layout: `EncodePoint(116.4, 39.9, 4326)` produces `size() == 40 + 21`, `ReadHeader()` gives `subtype == POINT`, `srid == 4326`, `!is_empty()`, `bbox == {116.4, 39.9, 116.4, 39.9}`.
    - Round-trips for all 7 OGC 2D subtypes (`Point`, `LineString`, `Polygon` with hole, `MultiPoint`, `MultiLineString`, `MultiPolygon`, `GeometryCollection`) across WKT, EWKT (`SRID=4326;...`), WKB (both NDR LE and XDR BE + EWKB SRID flag `0x20000000`), EWKB hex, and GeoJSON (text + JSONB binary).
    - **Review Focus #1**: `POINT(NaN 1)` / `POINT(Inf 0)` / truncated WKB -> `SQLSTATE 22023`; `POINT Z (1 2 3)` / `POINT M (1 2 3)` / 3D WKB (`0x80000000`) -> `SQLSTATE 0A000`; big-endian XDR EWKB with SRID=4326 normalizes to canonical 2D LE ISO WKB + `srid == 4326`.
    - **Review Focus #2**: `'POINT EMPTY'`, `'POLYGON EMPTY'`, `'GEOMETRYCOLLECTION EMPTY'` set `is_empty() == true`, preserve subtype & SRID, pass `ValidateTypmod(..., POINT, 4326)` for `'SRID=4326;POINT EMPTY'`, and round-trip through `FormatEwkbHex` -> `ParseText`.
    - `ValidateTypmod`: rejects mismatched subtype or mismatched SRID with `SQLSTATE 22023`; allows `ANY`/`0`.
    - `CompareGeometryBytes`: orders by `(srid, wkb_bytes)` deterministically and is reflexive/antisymmetric.

- [ ] **Step 3: Run build/test to verify failure**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j`
  - Expected: FAIL (missing `geometry_types.hpp` / `geometry_codec.hpp`).

- [ ] **Step 4: Implement `geometry_types.hpp`, `geometry_geos.{hpp,cpp}`, and `geometry_codec.{hpp,cpp}`**
  - `geometry_geos.cpp`: `thread_local` RAII `GeosContextGuard` calling `GEOS_init_r()` / `GEOS_finish_r()` with `GEOSContext_setErrorMessageHandler_r` capturing the last error string per call into a caller-provided buffer (no abort, no stderr spam); WKT reader/writer with `GEOSWKBWriter_setOutputDimension_r(..., 2)` and explicit `GEOSHasZ_r` / `GEOSHasM_r` rejection (`0A000`).
  - `geometry_codec.cpp`:
    - Pure C++20 WKB/EWKB recursive parser verifying bounds, finite IEEE-754 coords, rejecting Z/M flags (`0x80000000` / `0x40000000` or ISO 1000/2000/3000 type codes -> `0A000`), computing exact `BBox2D` and `is_empty`, and normalizing XDR/EWKB into canonical 2D LE ISO WKB.
    - `EncodeEnvelope`: rejects `xmin > xmax || ymin > ymax` or non-finite with `22023`; `xmin == xmax && ymin == ymax` -> `POINT`; 1D-degenerate -> 2-point `LINESTRING`; else 5-vertex closed `POLYGON`.
    - `ParseGeoJsonText` delegates to `jsonb::ParseTextToBinary` then `ParseGeoJsonBinary` (parses `"type"` / `"coordinates"` / `"geometries"`, rejects non-2D coordinate tuples with `>2` numbers via `0A000` or invalid structure via `22023`).
    - `CompareGeometryBytes`: compares `ReadHeader().srid` then `WkbSlice()` lexicographically.

- [ ] **Step 5: Run tests and compile-firewall check**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j && ctest --test-dir build --output-on-failure -R GeometryCodecTest && python3 scripts/check_layer_deps.py`
  - Expected: All `GeometryCodecTest.*` PASS and `check_layer_deps.py` exits `0`.

- [ ] **Step 6: Commit**
  - `git add vcpkg.json CMakeLists.txt scripts/check_layer_deps.py src/common/types/geometry_* tests/unit/geometry_codec_test.cpp`
  - `git commit -m "feat(spatial): add geos_c compile firewall and RSG1 geometry codec"`

---

### Task 2: `TypeId::GEOMETRY`, `Value`/`Vector`/`RowLayout`, `TOAST`, `KeyCodec`, `Catalog`, & Engine-Wide Exhaustive Switch Wiring

**Files:**
- Modify:
  - `src/common/types/type.hpp:97-293,361-394`, `src/common/types/type.cpp:102-673`
  - `src/common/types/value.hpp:124-263`, `src/common/types/value.cpp:97-666`, `src/common/types/value_compare.cpp:23-166`
  - `src/common/types/composite_codec.cpp:114-331`, `src/common/types/jsonb_ops.cpp:795-980`, `src/common/types/jsonb_patch.cpp:1889,1949`, `src/common/types/sql_json_convert.cpp:76`
  - `src/common/vector/type_traits.hpp:391-576`, `src/common/vector/vector.hpp`, `src/common/vector/vector.cpp:665-804`
  - `src/runtime/row_layout.cpp:188-931`, `src/runtime/row_layout_codec.cpp:121-280,936-943`
  - `src/storage/toast_codec.hpp:86-88`, `src/storage/toast_codec.cpp:43-54,553-571`, `src/storage/key_codec.cpp:350-367,567-598,780-824,1648-1676,2073-2121`, `src/storage/scan_predicate.cpp:133-158`
  - `src/catalog/proto/catalog.proto:77-86`, `src/catalog/catalog_codec.cpp:88-195,306-325,397-423`
  - `src/catalog/pg_catalog/pg_live_catalog_tables.cpp:153-196,552-575`, `src/catalog/pg_catalog/pg_formatters.cpp:35-220`
  - Exhaustive `TypeId` switches for zero-warning full build: `src/execution/{tuple_utils.cpp,point_executor.cpp,runtime_filter.cpp,expr/expr_scalar_helpers.cpp,stats/stats_analyzer.cpp,operators/{values.cpp,update.cpp,index_scan_bounds.cpp,merge_join.cpp,hash_join_internal.hpp}}`, `src/function/{aggregate_function.hpp,builtins/{agg_collection.cpp,agg_ordered.cpp,math.cpp}}`, `src/optimizer/{rewrites/constant_folding.cpp,analysis/predicate_properties.cpp,cbo/{selectivity_scalar.cpp,selectivity_join_index.cpp}}`, `src/plan/explain.cpp`, `src/columnar/{pax_codec_internal.hpp,pax_encoder.cpp,pax_segment_writer.cpp}`, `src/server/{wire/pg_wire.cpp,copy/copy_jsonl.cpp}`, `src/parser/ast_format.cpp`
- Test: `tests/unit/geometry_type_test.cpp` (in `rocksql_execution_tests`) + extend `tests/unit/toast_storage_test.cpp` (or add a dedicated TOAST geometry case in `geometry_type_test.cpp` / `toast_storage_test.cpp`)

**Interfaces:**
- Consumes: Task 1's `geometry_types.hpp` and `geometry_codec.hpp`.
- Produces:
  - `TypeId::GEOMETRY`, `ExtraTypeInfoKind::GEOMETRY = 3`, `struct GeometryTypeInfo final : ExtraTypeInfo { GeometrySubtype subtype; int32_t srid; }`
  - `LogicalType::Geometry(GeometrySubtype subtype = GeometrySubtype::ANY, int32_t srid = 0)` (`extra_info == nullptr` when unconstrained; `static_assert(sizeof(LogicalType) == 24)`)
  - `LogicalType::GeomSubtype() const noexcept`, `LogicalType::GeomSrid() const noexcept`, `LogicalType::kGeometryPgOid = 6010`, `LogicalType::kGeometryArrayPgOid = 6011`
  - `Value::MakeGeometry(std::string rsg1_bytes, GeometrySubtype subtype = GeometrySubtype::ANY, int32_t srid = 0)` and `Value::GetGeometryBytes() const`
  - `Vector::GetGeometryBytes(size_t idx) const` and `Vector::SetGeometryBytes(size_t idx, std::string_view val)`
  - `ToastCodec` eligibility for `TypeId::GEOMETRY` (`IsToastEligibleType`, `ExtractToastEligibleBytes`, `DecodeToastedCellValue`)
  - `LogicalTypePb` tags `9` (`geom_subtype`) and `10` (`geom_srid`)

- [ ] **Step 1: Write failing unit tests in `tests/unit/geometry_type_test.cpp`**
  - Register `tests/unit/geometry_type_test.cpp` in `rocksql_execution_tests` in `CMakeLists.txt`.
  - Assertions:
    - `static_assert(sizeof(LogicalType) == 24)`.
    - `LogicalType::Geometry()` vs `LogicalType::Geometry(POINT, 4326)`: `operator==` distinguishes typmods (watch `type.cpp:447`!), `PgOid() == 6010`, `LogicalType::Array(LogicalType::Geometry()).PgOid() == 6011`, `FromPgOid(6010) == LogicalType::Geometry()`, `IsVarLenBytes() == true`, `IsHashable() == true`, `IsOrderable() == true`, `CommonSuperType(Geometry(POINT, 4326), Geometry(POLYGON, 4326)) == Geometry(ANY, 4326)`, `IsAssignmentCoercible(Geometry(), Geometry(POINT, 4326)) == true`.
    - `Value::ParseFromText(Geometry(POINT, 4326), "SRID=4326;POINT(1 2)")` -> `ToPgText()` returns valid EWKB hex -> round-trips back to equal `Value`; `CastTo(Geometry(POLYGON, 4326))` fails with `22023`; `CastTo(BYTEA)` returns raw WKB and `BYTEA -> GEOMETRY` decodes WKB.
    - `Vector` `SetGeometryBytes`/`GetGeometryBytes` + `RowLayout` compare/hash/spill round-trip.
    - `CompositeCodec` round-trip for `ARRAY<GEOMETRY>` and `STRUCT<id INT, loc GEOMETRY(Point, 4326)>`.
    - `KeyCodec::EncodeValueAsc` / `DecodeValueAsc` / `DecodeValueDesc` round-trip preserving `(srid, wkb)` order.
    - **Review Focus #5 (Storage layer)**: `ToastCodec` compresses & externalizes a 1,000-vertex polygon (>16 KB) into `cf_blob` via `ExternalToastPointer` and resolves it back bit-identically.
    - `Catalog` protobuf (`WriteLogicalTypePb`/`ReadLogicalTypePb`) round-trip for bare `GEOMETRY` and `GEOMETRY(Polygon, 4326)`, plus `FormatPgTypeName(6010, EncodeGeometryTypmod(POLYGON, 4326), ...)` -> `"geometry(Polygon,4326)"`.

- [ ] **Step 2: Run build to verify failure**
  - Run: `cmake --build build --target rocksql_execution_tests -j`
  - Expected: FAIL (`TypeId::GEOMETRY` undeclared).

- [ ] **Step 3: Implement `TypeId::GEOMETRY` across `common/types`, `common/vector`, `runtime`, `storage`, `catalog`, and exhaustive switches across the engine**
  - In `type.cpp`: fix `LogicalType::operator==` so non-composite `GEOMETRY` compares `GeomSubtype()` and `GeomSrid()` (do NOT short-circuit before checking `TypeId::GEOMETRY`!).
  - In `value.cpp`: `ToPgText` calls `geometry_codec::FormatEwkbHex`, `ParseFromText` calls `geometry_codec::ParseText` + `ValidateTypmod`, `CastTo` handles `GEOMETRY -> GEOMETRY` (re-validating typmod), `TEXT <-> GEOMETRY`, and `BYTEA <-> GEOMETRY` (`EncodeFromWkb` / `FormatWkb`).
  - In `row_layout.cpp` & `row_layout_codec.cpp`: compare via `geometry_codec::CompareGeometryBytes` and hash canonical `(srid, wkb)` bytes (NOT the 32B BBox header in case of `-0.0` vs `+0.0` float sign bits!).
  - In `key_codec.cpp`: encode canonical `(srid_be_u32 || wkb_bytes)` using the standard MemComparable byte-string encoding in `EncodeValueAsc`, and reconstruct `RSG1` via `geometry_codec::EncodeFromWkb(wkb, srid)` in `DecodeValueAsc`/`DecodeValueDesc` so B-Tree ordering matches `CompareGeometryBytes` 100%.
  - In `toast_codec.hpp/.cpp`: add `TypeId::GEOMETRY` to `IsToastEligibleType`, `ExtractToastEligibleBytes`, and `DecodeToastedCellValue`.
  - In `catalog.proto` & `catalog_codec.cpp`: add `uint32 geom_subtype = 9; int32 geom_srid = 10;` to `LogicalTypePb` and wire `WriteLogicalTypePb`/`ReadLogicalTypePb`/`IsValidPersistedTypeId`/`WriteStatValuePb`/`ReadStatValuePb`.
  - In `pg_live_catalog_tables.cpp` & `pg_formatters.cpp`: register `geometry` (`6010`) and `_geometry` (`6011`), populate `atttypmod = EncodeGeometryTypmod(...)`, and format `geometry` / `geometry(Subtype,SRID)`.
  - Wire remaining exhaustive `TypeId` switches cleanly (`pax_codec_internal.hpp`/`pax_encoder.cpp`/`pax_segment_writer.cpp` using `PaxEncoding::PLAIN` and `has_zone_map = false` for Stage 1A; `stats_analyzer.cpp` skipping 1D MCV/histogram; `pg_wire.cpp` setting `PgTypeSize = -1` and `type_mod = EncodeGeometryTypmod(...)`; `copy_jsonl.cpp` accepting either a JSON string via `Value::ParseFromText` or a JSON object via `geometry_codec::ParseGeoJsonBinary` + `ValidateTypmod`; `jsonb_ops.cpp` formatting `GEOMETRY` as its EWKB-hex JSON string via `val.ToPgText()`).

- [ ] **Step 4: Build entire workspace and run unit tests + firewall**
  - Run: `cmake --build build -j && ctest --test-dir build --output-on-failure -R "GeometryCodecTest|GeometryTypeTest|ToastStorageTest|TypesCodecTest|CatalogTest|VirtualCatalogTest" && python3 scripts/check_layer_deps.py`
  - Expected: 0 compiler warnings in `src/`, all tests PASS, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add src/ tests/unit/geometry_type_test.cpp CMakeLists.txt`
  - `git commit -m "feat(types): add TypeId::GEOMETRY with typmod, TOAST, KeyCodec, and catalog support"`

---

### Task 3: Parser & Binder Support for `GEOMETRY[(Subtype[, SRID])]`, Casts, & DML Typmod Enforcement

**Files:**
- Modify:
  - `src/parser/parse_expr.cpp:1682-1889`
  - `src/parser/ast_format.cpp:193-245,372-412`
  - `src/binder/bind_expr.cpp:615-705`
  - `src/binder/bind_ddl_index.cpp:118-128` (verify incompatible non-BTREE AMs cleanly reject `GEOMETRY`)
  - `src/execution/operators/insert.cpp` / `src/execution/operators/update.cpp` (verify assignment cast / typmod enforcement fires on all `GEOMETRY(Subtype, SRID)` column writes — check if Binder already wraps non-matching `LogicalType` in `BoundCastExpr`!)
- Test: `tests/unit/parser_test.cpp` (add `GeometryTypeParsing` cases) and `tests/unit/binder_planner_test.cpp` (add `GeometryTypmodBindingAndCasts` cases)

**Interfaces:**
- Consumes: Task 1's `ParseGeometrySubtypeName` / `GeometrySubtypeName`, Task 2's `LogicalType::Geometry`, `Value::CastTo`.
- Produces:
  - `ParseTypeRef` support for `GEOMETRY`, `GEOMETRY(Point)`, `GEOMETRY(Point, 4326)`, `GEOMETRY(Geometry, 4326)`, `GEOMETRY(Polygon, 0)[]` (case-insensitive subtype names; rejects unknown subtype or invalid SRID `< 0` / `> 999999` or `> 2` modifiers with `SQLSTATE 22023`).
  - `IsExplicitCastSupported`: allows `TEXT <-> GEOMETRY`, `BYTEA <-> GEOMETRY`, and `GEOMETRY(...) <-> GEOMETRY(...)`.
  - Binder assignment coercion: whenever a DML target column (`INSERT`, `UPDATE`, `ON CONFLICT DO UPDATE`, `CREATE TABLE ... DEFAULT`) has `dst.id == TypeId::GEOMETRY` with `dst.GeomSubtype() != ANY || dst.GeomSrid() != 0` and `src != dst`, wraps the value expression in `BoundCastExpr(..., dst)` so runtime `ValidateTypmod` ALWAYS fires!

- [ ] **Step 1: Write failing parser & binder tests**
  - In `tests/unit/parser_test.cpp`: parse `CREATE TABLE t (g1 GEOMETRY, g2 GEOMETRY(Point), g3 GEOMETRY(Polygon, 4326), g4 GEOMETRY(MultiLineString, 4326)[])`, verify `LogicalType` subtype/SRID and `FormatLogicalTypeSql` round-trip; verify `GEOMETRY(Bogus, 4326)` and `GEOMETRY(Point, -1)` fail with `22023`.
  - In `tests/unit/binder_planner_test.cpp`:
    - Bind `'POINT(1 2)'::geometry`, `'SRID=4326;POINT(1 2)'::geometry(Point, 4326)`, `g::bytea`, `b::geometry`.
    - **Review Focus #3**: Verify `INSERT INTO t(g_pt4326) VALUES ('LINESTRING(0 0, 1 1)'::geometry)` and `UPDATE t SET g_pt4326 = ...` emit an assignment `BoundCastExpr` to `GEOMETRY(Point, 4326)` (and verify `CREATE INDEX ... USING hnsw/gin/bm25/trigram ON t (g)` fails cleanly with type error, while `USING btree` succeeds).

- [ ] **Step 2: Run tests to verify failure**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R "ParserTest|BinderPlannerTest"`
  - Expected: FAIL (`unknown type "geometry"`).

- [ ] **Step 3: Implement `ParseTypeRef`, `ast_format.cpp`, and `bind_expr.cpp` / DML assignment cast**
  - In `parse_expr.cpp`: handle `raw_name == "geometry"` in `ParseTypeRef` right after `vector`:
    - `0` mods -> `LogicalType::Geometry()`
    - `1` mod -> extract identifier (`COLUMN_REF` single string field or `A_CONST` string) via `ParseGeometrySubtypeName` -> `LogicalType::Geometry(subtype, 0)`
    - `2` mods -> subtype + `ParseTypeModInt` (`0 <= srid <= 999999`) -> `LogicalType::Geometry(subtype, srid)`
    - `> 2` mods -> error `22023`
  - In `bind_expr.cpp`: add `BYTEA <-> GEOMETRY` in `IsExplicitCastSupported`, and verify `CoerceToTargetType` emits `BoundCastExpr` whenever `src.id == TypeId::GEOMETRY && dst.id == TypeId::GEOMETRY && src != dst` (since `LogicalType::operator==` compares typmod, existing `src != dst` checks automatically emit the cast — verify and explicitly test `INSERT`, `UPDATE`, `DEFAULT`!).

- [ ] **Step 4: Run frontend unit tests and firewall check**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R "ParserTest|BinderPlannerTest" && python3 scripts/check_layer_deps.py`
  - Expected: PASS, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add src/parser/ src/binder/ tests/unit/parser_test.cpp tests/unit/binder_planner_test.cpp`
  - `git commit -m "feat(sql): add GEOMETRY typmod parsing, casts, and DML binder coercion"`

---

### Task 4: Stage 1A Built-In Spatial Constructors, Formatters & Metadata Accessors

**Files:**
- Create: `src/function/builtins/geometry.cpp`
- Modify: `src/function/builtins/builtin_registration.hpp:1-44`, `src/function/function_registry.cpp:35-68`, `CMakeLists.txt:291-318`
- Test: `tests/unit/geometry_functions_test.cpp` (in `rocksql_frontend_opt_tests`)

**Interfaces:**
- Consumes: Task 1's `geometry_codec.hpp` & `geometry_geos.hpp`, Task 2's `TypeId::GEOMETRY` / `Value::MakeGeometry`, `FunctionRegistry` / `RunScalarRowLoop` (`src/function/eval_helpers.hpp`).
- Produces: `function_detail::RegisterGeometryBuiltins(FunctionRegistry&)` registering all Stage 1A `IMMUTABLE`, `is_strict = true` scalar functions:
  - Constructors & I/O:
    - `st_geomfromtext(text [, int4]) -> geometry`
    - `st_geomfromewkt(text) -> geometry`
    - `st_geomfromwkb(bytea [, int4]) -> geometry`
    - `st_geomfromgeojson(text | jsonb) -> geometry` (defaults `srid = 0`, matching PostGIS)
    - `st_astext(geometry) -> text`
    - `st_asewkt(geometry) -> text`
    - `st_asbinary(geometry) -> bytea`
    - `st_asgeojson(geometry) -> text`
    - `st_point(float8, float8 [, int4]) -> geometry` (returns unconstrained `LogicalType::Geometry()` with `srid = 0` or the 3rd argument stored in the `RSG1` header)
    - `st_makepoint(float8, float8) -> geometry`
    - `st_makeenvelope(float8, float8, float8, float8 [, int4]) -> geometry`
  - Metadata & Accessors:
    - `st_srid(geometry) -> int4`
    - `st_setsrid(geometry, int4) -> geometry`
    - `st_geometrytype(geometry) -> text` (`"ST_Point"`, `"ST_LineString"`, `"ST_Polygon"`, `"ST_MultiPoint"`, `"ST_MultiLineString"`, `"ST_MultiPolygon"`, `"ST_GeometryCollection"`)
    - `st_isempty(geometry) -> boolean`
    - `st_isvalid(geometry) -> boolean`
    - `st_x(geometry) -> float8` (NULL on `POINT EMPTY`; `SQLSTATE 22023` on non-Point!)
    - `st_y(geometry) -> float8` (NULL on `POINT EMPTY`; `SQLSTATE 22023` on non-Point!)
    - `st_xmin(geometry) -> float8`, `st_ymin(geometry) -> float8`, `st_xmax(geometry) -> float8`, `st_ymax(geometry) -> float8` (NULL on any `EMPTY` geometry!)
    - `st_envelope(geometry) -> geometry`
    - `st_npoints(geometry) -> int8` (`0` on `EMPTY`)

- [ ] **Step 1: Write failing unit tests in `tests/unit/geometry_functions_test.cpp`**
  - Register `tests/unit/geometry_functions_test.cpp` in `rocksql_frontend_opt_tests` in `CMakeLists.txt`.
  - Verify every registered function's overload resolution, `IMMUTABLE` volatility (so `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED` works!), `NULL` strictness, and exact return values.
  - **Review Focus #2**: `ST_IsEmpty('POINT EMPTY'::geometry) = true`, `ST_X('POINT EMPTY'::geometry) IS NULL`, `ST_XMin('POLYGON EMPTY'::geometry) IS NULL`, `ST_NPoints('GEOMETRYCOLLECTION EMPTY'::geometry) = 0`, `ST_GeometryType('POINT EMPTY'::geometry) = 'ST_Point'`.
  - **Review Focus #4**: `ST_X(ST_GeomFromText('LINESTRING(0 0, 1 1)'))` raises `SQLSTATE 22023`; `ST_MakeEnvelope(10, 0, 5, 5)` raises `SQLSTATE 22023`; `ST_MakeEnvelope(1, 2, 1, 2)` produces `POINT(1 2)`; `ST_MakeEnvelope(1, 2, 3, 2)` produces `LINESTRING(1 2, 3 2)`; `ST_MakeEnvelope(0, 0, 10, 20, 4326)` produces a 5-vertex `POLYGON` with `SRID=4326`.
  - `ST_GeomFromGeoJSON` works on both `TEXT` and `JSONB` arguments (e.g., `ST_GeomFromGeoJSON('{"type":"Point","coordinates":[116.4,39.9]}'::jsonb)`), and `ST_AsGeoJSON` round-trips cleanly.
  - `ST_IsValid`: returns `true` for valid polygon and `false` for bowtie self-intersecting polygon (`POLYGON((0 0, 2 2, 2 0, 0 2, 0 0))`).

- [ ] **Step 2: Run build/test to verify failure**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R GeometryFunctionsTest`
  - Expected: FAIL (unregistered `st_*` functions).

- [ ] **Step 3: Implement `src/function/builtins/geometry.cpp` and register in `function_registry.cpp`**
  - Follow `src/function/builtins/vector.cpp` pattern strictly (`RunScalarRowLoop`, numeric coercion via `CommonSuperType` -> `FLOAT8` for coordinate args, `INT4` for SRID args).
  - Mark all functions `FunctionVolatility::IMMUTABLE` and `is_strict = true`.

- [ ] **Step 4: Run tests and firewall check**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R "GeometryFunctionsTest|FunctionRegistryTest" && python3 scripts/check_layer_deps.py`
  - Expected: All PASS, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add src/function/ CMakeLists.txt tests/unit/geometry_functions_test.cpp`
  - `git commit -m "feat(spatial): add Stage 1A GEOMETRY constructors, I/O formatters, and accessors"`

---

### Task 5: End-to-End Storage, `TOAST`, `PAX`, `COPY`, PG Wire, & `GENERATED STORED` Integration Suite

**Files:**
- Modify (if any gaps uncovered during end-to-end testing): `src/server/wire/pg_wire.cpp`, `src/server/copy/copy_jsonl.cpp`, `src/common/types/jsonb_ops.cpp`, `src/columnar/pax_segment_writer.cpp`
- Create: `tests/integration/geometry_sql_test.cpp` (register in `rocksql_integration_tests` in `CMakeLists.txt`)
- Test: `tests/unit/pg_wire_test.cpp` (add `GeometryRowDescriptionAndTextWire` case), `tests/integration/geometry_sql_test.cpp`

**Interfaces:**
- Consumes: All Stage 1A components from Tasks 1–4.
- Produces: Full SQL end-to-end verification of Stage 1A contracts across RowStore, `TOAST`, `PAX` columnar replicas, `COPY` (`TEXT`/`CSV`/`JSONL`), PG v3 wire, `GENERATED ALWAYS AS (...) STORED`, `ARRAY<GEOMETRY>`, and `pg_catalog`.

- [ ] **Step 1: Write integration & wire tests**
  - In `tests/unit/pg_wire_test.cpp`: verify `RowDescription ('T')` sends `type_oid = 6010`, `type_size = -1`, `type_mod = EncodeGeometryTypmod(POINT, 4326)` for `GEOMETRY(Point, 4326)`, and `DataRow ('D')` sends canonical uppercase EWKB hex matching `ST_GeomFromText` round-trip.
  - In `tests/integration/geometry_sql_test.cpp`:
    1. **DDL, Typmod & `pg_catalog` (Review Focus #3)**: `CREATE TABLE` with bare `GEOMETRY`, `GEOMETRY(Point, 4326)`, `GEOMETRY(Polygon, 4326)`, `GEOMETRY[]`, and `GENERATED ALWAYS AS (ST_Point(lon, lat, 4326)) STORED`; verify `pg_type`, `pg_attribute.atttypmod`, `format_type()`; verify `INSERT`/`UPDATE`/`COPY` reject wrong subtype or SRID with `SQLSTATE 22023` while allowing `NULL` and `'SRID=4326;POINT EMPTY'`.
    2. **Large Polygon `TOAST` + `UPDATE` + `DELETE` (Review Focus #5)**: Insert a 1,000-vertex polygon (>16 KB), verify `EXPLAIN (ANALYZE, BUFFERS)` / storage detoast round-trip, `UPDATE` a non-geometry column (verifying zero-amplification pointer passthrough) and `UPDATE` the geometry column, then reopen the database cleanly.
    3. **`PAX` Columnar Replica Pass-Through (Review Focus #5)**: Create table `WITH (columnar_replica = on)`, insert mixed points, `EMPTY` geometries, `NULL`s, and a 1,000-vertex TOASTed polygon, force flush/sync, and verify `SELECT` routed through `PAX` returns bit-identical `ST_AsText` / `ST_SRID` / `ST_NPoints` to RowStore.
    4. **`COPY` Round-Trip (`TEXT`, `CSV`, `JSONL`) (Review Focus #2 & #5)**: `COPY TO` / `COPY FROM` across `TEXT`, `CSV`, and `JSONL` (including JSONL importing both EWKB-hex/WKT strings and raw GeoJSON objects, plus `EMPTY` and >10 KB polygons).
    5. **Relational Interop**: `GROUP BY geom`, `DISTINCT geom`, `ORDER BY geom`, `ARRAY_AGG(geom)`, and `ANALYZE` on a `GEOMETRY` table (verifying `avg_width` populated and zero crashes).

- [ ] **Step 2: Run full verification matrix**
  - Build all targets: `cmake --build build -j` (verify **0 compiler warnings** in `src/`).
  - Run new & related tests: `ctest --test-dir build --output-on-failure -R "Geometry|ToastStorage|PgWire|Copy|Columnar|VirtualCatalog"`
  - Run full CTest suite: `ctest --test-dir build --output-on-failure -j4`
  - Run firewall check: `python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings, 0 firewall violations.

- [ ] **Step 3: Fix any uncovered edge cases in `pg_wire.cpp` / `copy_jsonl.cpp` / `pax_segment_writer.cpp` (if Step 2 surfaces any) and re-run Step 2**

- [ ] **Step 4: Commit**
  - `git add tests/unit/pg_wire_test.cpp tests/integration/geometry_sql_test.cpp CMakeLists.txt src/`
  - `git commit -m "test(spatial): add Stage 1A GEOMETRY SQL, TOAST, PAX, COPY, and PG wire integration suite"`
