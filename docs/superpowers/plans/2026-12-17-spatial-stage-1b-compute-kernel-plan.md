# Spatial Stage 1B: Hybrid Geometry Compute Kernel, Operators & `ST_*` Predicates Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's hybrid C++20 Fast-Path + GEOS 3.15 compute kernel, thread-migration-safe `PreparedGeometry` caching (`ExpressionState` -> `FunctionContext` + Stage 3B LRU), canonical binder lowering for `&&` and `<->`, all 19 Stage 1B `ST_*` scalar predicates/distances/measurements, and the spill-safe `ST_Extent` spatial aggregate.

**Architecture:** Extend the compile-firewalled `geometry_geos.{hpp,cpp}` gateway with GEOS 3.15 prepared/XY/distance/measurement primitives and zero-affinity `PreparedGeometryHandle`, layer a pure C++20 Fast-Path + symmetric-prepared dispatcher in `geometry_ops.{hpp,cpp}`, thread a 2-slot `PreparedGeometryCache` from `ExpressionState` into `FunctionContext` (mirroring `JsonPathCompileCache`), register 19 scalar functions (`builtins/geometry_ops.cpp`) + `ST_Extent` (`builtins/agg_geometry.cpp`), and lower `&&` / `<->` in the Binder directly into `array_overlap` / `st_bbox_overlaps` and `l2_distance` / `st_distance` without adding `BinaryOp` enum values to `expr_enums.hpp`.

**Tech Stack:** C++20, GEOS 3.15.0 (`GEOS::geos_c`, `PRIVATE` on `rocksql_common`), `xxHash` (`XXH3_64bits`), `ankerl::unordered_dense`, GTest.

**Spec:** `docs/superpowers/specs/2026-12-17-spatial-stage-1b-compute-kernel-design.md`

---

## Global Constraints

- **Compile firewall (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):**
  - `<geos_c.h>` stays strictly confined to `src/common/types/geometry_geos.cpp`; `<geos/...>` C++ headers are forbidden everywhere.
  - Zero new `thread_local` files (`tls_allowlist` unchanged).
  - Zero new `BinaryOp` enumerators in `src/common/base/expr_enums.hpp`.
  - Zero `dynamic_cast<...>`, zero `phase*` test filenames, zero `src/` warnings under `-Wall -Wextra -Wpedantic`, all touched `.cpp` TUs `<= 2,500` LOC.
- **Thread-migration safety:** `PreparedGeometryHandle` MUST NEVER cache a raw `GEOSContextHandle_t*`; every GEOS operation and destructor MUST fetch the current thread's `ThreadGeosContext()`.
- **Semantic contracts:**
  - Mixed non-zero SRIDs on any binary spatial op or `ST_Extent` group raise `SQLSTATE 22023`.
  - `ST_Distance` / `<->` / `ST_DistanceSphere` with an `EMPTY` operand return SQL `NULL`; topological predicates return `FALSE` (`ST_Disjoint` -> `TRUE`; `ST_Equals(EMPTY, EMPTY)` -> `TRUE` after SRID check).
  - `ST_DWithin` / `ST_DWithinSphere`: `NaN` -> `22023`; negative distance -> `FALSE`; `+Inf` -> `TRUE` for valid non-empty inputs.
  - `ST_DistanceSphere` / `ST_DWithinSphere`: require `SRID in {0, 4326}` and `|lon| <= 180, |lat| <= 90` (`22023` otherwise); WGS84 mean radius `R = 6371008.8 m`; non-point intersecting -> `0.0`, disjoint -> `GEOSNearestPoints_r` -> Haversine.
  - `ST_Length` measures linear components only (`0.0` on polygons); `ST_Perimeter` measures areal boundaries only (`0.0` on linestrings).
  - `ST_Centroid` preserves `srid`, returns `g` in O(1) for non-empty `POINT`, returns `POINT EMPTY` (with `g.srid`) for `EMPTY`.
- **Code style:** RockSQL C++20 code style (`docs/development/conventions.md`) with logical blank lines and detailed comments; grouped semantic commits (never `phase*`).

## Review Focus

1. **Cross-thread `PreparedGeometryHandle` migration (Thread A creates → Thread B queries → Thread C destroys)**: Must never dereference a stale creator `GEOSContextHandle_t` or trigger ASan/TSan issues when `ExpressionState` migrates across `CooperativeScheduler` threads. (Pinned in Task 1)
2. **Antimeridian (`±179.99°`), polar, and non-point interior `ST_DistanceSphere` / `ST_DWithinSphere`**: Two points across `±180°` (~220 m apart) must NOT be falsely rejected by planar BBox pruning; a point strictly inside a polygon must return `0.0` meters; projected `SRID=3857` or `|lat| > 90` must raise `22023`. (Pinned in Tasks 1, 4)
3. **`ST_Length` vs `ST_Perimeter` on `Polygon`, `LineString`, and mixed `GeometryCollection`**: `ST_Length(POLYGON)` must be `0.0` (not perimeter), `ST_Perimeter(LINESTRING)` must be `0.0`, and `GeometryCollection(LINESTRING, POLYGON)` must split length vs perimeter strictly by component dimension. (Pinned in Tasks 1, 2)
4. **`ST_Extent` parallel `Combine`, `HashAgg` spill, and mixed-SRID `EMPTY` rows**: Mixing `SRID=4326;POINT(1 2)` with `SRID=3857;POINT EMPTY` in the same group must fail with `22023`; all-`NULL`/`EMPTY` groups return `NULL`; spilled `HashAgg` preserves exact `BBox2D` and `srid`. (Pinned in Tasks 2, 4)
5. **`&&` and `<->` operator disambiguation & non-regression**: `ARRAY && ARRAY -> array_overlap`, `GEOMETRY && GEOMETRY -> st_bbox_overlaps`, `VECTOR <-> VECTOR -> l2_distance` (preserving HNSW), `GEOMETRY <-> GEOMETRY -> st_distance`, string literals / `$1` params / `NULL` coerce cleanly, `VECTOR <-> GEOMETRY` and `1 && 2` fail with `42883`, and views/`CHECK`/`GENERATED` SQL round-trips preserve `&&` / `<->`. (Pinned in Tasks 3, 4)

---

## File Map

| Area | Files | Responsibility |
| :--- | :--- | :--- |
| Geometry Kernel | `src/common/types/geometry_types.hpp`, `geometry_geos.{hpp,cpp}`, `geometry_ops.{hpp,cpp}` (new), `CMakeLists.txt` | BBox helpers, GEOS 3.15 predicates/XY probes/distances/measurements/centroid, `PreparedGeometryHandle`/`Cache`/`LruCache`, unified Fast-Path + Prepared dispatcher |
| Exec Cache & Builtins | `src/function/function_context.hpp`, `src/execution/expr/{expr_internal.hpp,expr_eval_nodes.cpp}`, `src/function/builtins/{geometry_ops.cpp (new),agg_geometry.cpp (new),builtin_registration.hpp}`, `src/function/function_registry.cpp` | `ExpressionState::prepared_geom_cache` -> `FunctionContext`, 19 Stage 1B scalar functions + `ST_Extent` aggregate |
| Operators (Parser/Binder) | `src/parser/{ast.hpp,parse_expr.cpp,ast_format.cpp}`, `src/binder/bind_expr_ops.cpp` | `ast::BinaryOp::OVERLAPS` (`&&`) + `<->` type-directed lowering to `array_overlap`/`st_bbox_overlaps` and `l2_distance`/`st_distance` |
| Tests | `tests/unit/geometry_ops_test.cpp` (new), `tests/unit/geometry_ops_functions_test.cpp` (new), `tests/unit/{function_registry_test,parser_test,binder_planner_test}.cpp`, `tests/integration/geometry_ops_sql_test.cpp` (new) | Kernel/DE-9IM/thread-migration unit tests, scalar/aggregate/cache unit tests, parser/binder operator tests, and full SQL/spill/HNSW/array integration suite |

---

### Task 1: GEOS 3.15 Compute & Prepared Gateway (`geometry_geos`) + Hybrid Fast-Path Dispatcher (`geometry_ops`)

**Files:**
- Modify: `src/common/types/geometry_types.hpp`, `src/common/types/geometry_geos.hpp`, `src/common/types/geometry_geos.cpp`, `CMakeLists.txt:137-160,642-685`
- Create: `src/common/types/geometry_ops.hpp`, `src/common/types/geometry_ops.cpp`
- Test: `tests/unit/geometry_ops_test.cpp` (in `rocksql_storage_txn_tests`)

**Interfaces:**
- Consumes: Stage 1A `geometry_types.hpp`, `geometry_codec.hpp`, `GEOS::geos_c` (inside `geometry_geos.cpp` only), `xxhash.h`, `ankerl/unordered_dense.h`.
- Produces:
  - In `geometry_types.hpp`: inline `BBoxOverlaps(const BBox2D&, const BBox2D&)`, `BBoxContains(const BBox2D& outer, const BBox2D& inner)`, `BBoxEquals(const BBox2D&, const BBox2D&)`, `BBoxMinDistSq(const BBox2D&, const BBox2D&)`.
  - In `geometry_geos.hpp` (`namespace rocksql::geometry_geos`):
    - `enum class SpatialRelOp : uint8_t { INTERSECTS, CONTAINS, WITHIN, COVERS, COVERED_BY, TOUCHES, CROSSES, OVERLAPS, DISJOINT, EQUALS };`
    - `struct NearestPointPair { double x1, y1, x2, y2; };`
    - `class PreparedGeometryHandle` (pimpl, move-only, `valid()`, thread-migration-safe destructor using current thread's `ThreadGeosContext()`).
    - `Result<std::shared_ptr<const PreparedGeometryHandle>> PrepareWkb(std::string_view wkb);`
    - `struct PreparedGeometryCache` (2-slot zero-lock cache: `MaybeGetOrPrepare(size_t slot_idx, std::string_view wkb, bool force_prepare)`, `Clear()`).
    - `class PreparedGeometryLruCache` (configurable capacity default `256`: `GetOrPrepare(uint64_t key, std::string_view wkb)`, `Clear()`, `size()`).
    - `EvalSpatialRel`, `EvalPreparedRel`, `EvalPreparedIntersectsXY`, `EvalPreparedContainsXY`, `EvalDistance`, `EvalPreparedDistance`, `EvalDWithin`, `EvalPreparedDWithin`, `EvalNearestPoints`, `EvalPreparedNearestPoints`, `EvalArea`, `EvalLength`, `EvalPerimeter`, `EvalCentroidWkb`.
  - In `geometry_ops.hpp` (`namespace rocksql::geometry_ops`):
    - `inline constexpr double kWgs84MeanRadiusMeters = 6371008.8;`
    - `Status CheckCompatibleSrid(int32_t srid_a, int32_t srid_b);`
    - `Status CheckGeographicOperand(const GeometryHeader& h);`
    - `double HaversineMeters(double lon1, double lat1, double lon2, double lat2) noexcept;`
    - `struct PreparedPairView { const geometry_geos::PreparedGeometryHandle* prep_a = nullptr; const geometry_geos::PreparedGeometryHandle* prep_b = nullptr; };`
    - `Result<bool> EvalBBoxOverlaps(std::string_view rsg1_a, std::string_view rsg1_b);`
    - `Result<bool> EvalSpatialPredicate(geometry_geos::SpatialRelOp op, std::string_view rsg1_a, std::string_view rsg1_b, PreparedPairView prep = {});`
    - `Result<std::optional<double>> EvalDistance(std::string_view rsg1_a, std::string_view rsg1_b, PreparedPairView prep = {});`
    - `Result<bool> EvalDWithin(std::string_view rsg1_a, std::string_view rsg1_b, double dist, PreparedPairView prep = {});`
    - `Result<std::optional<double>> EvalDistanceSphere(std::string_view rsg1_a, std::string_view rsg1_b, PreparedPairView prep = {});`
    - `Result<bool> EvalDWithinSphere(std::string_view rsg1_a, std::string_view rsg1_b, double meters, PreparedPairView prep = {});`
    - `Result<double> EvalArea(std::string_view rsg1);`
    - `Result<double> EvalLength(std::string_view rsg1);`
    - `Result<double> EvalPerimeter(std::string_view rsg1);`
    - `Result<std::string> EvalCentroid(std::string_view rsg1);`

- [ ] **Step 1: Write failing unit tests in `tests/unit/geometry_ops_test.cpp`**
  - Register `src/common/types/geometry_ops.cpp` in `rocksql_common` and `tests/unit/geometry_ops_test.cpp` in `rocksql_storage_txn_tests` in `CMakeLists.txt`.
  - Assert:
    - All 10 DE-9IM predicates across points, lines, polygons with holes, boundary touch vs interior contain (`ST_Covers` true vs `ST_Contains` false on polygon boundary point!), `ST_Crosses` vs `ST_Overlaps`, `ST_Equals` vertex reordering, `ST_Disjoint` = `!ST_Intersects`, `&&` BBox overlap.
    - Symmetric `PreparedPairView` parity: for every predicate + `EvalDistance` + `EvalDWithin` + `EvalDistanceSphere`, verify `(prep_a, nullptr)` AND `(nullptr, prep_b)` match unprepared `(nullptr, nullptr)` identically (including `ST_Within(pt, prep_poly)` and `ST_CoveredBy(pt, prep_poly)`).
    - **Review Focus #1**: Construct `PreparedGeometryHandle` on Thread A (and let Thread A join/exit!), run `EvalSpatialPredicate` + `EvalPreparedContainsXY` on Thread B, move and destroy handle on Thread C; verify zero crashes/leaks and exact results.
    - **Review Focus #2**: `ST_DistanceSphere` & `ST_DWithinSphere` for Beijing–Shanghai points (~1,068 km), antimeridian pair `POINT(179.999 0)` vs `POINT(-179.999 0)` (~222.4 m, `ST_DWithinSphere(..., 500) == true`!), polar pair `POINT(0 89.99)` vs `POINT(180 89.99)`, point inside polygon (`0.0` m), `SRID=3857` -> `22023`, `POINT(181 0)` / `POINT(0 91)` -> `22023`, `NaN` dist -> `22023`, negative dist -> `false`, `+Inf` -> `true`.
    - **Review Focus #3**: `ST_Area(unit_square) == 1.0`, `ST_Length(unit_square) == 0.0`, `ST_Perimeter(unit_square) == 4.0`, `ST_Perimeter(linestring) == 0.0`, `ST_Length(linestring) == expected`, `Polygon` with hole perimeter includes inner ring, `GeometryCollection(LINESTRING(0 0, 3 4), POLYGON((0 0, 2 0, 2 2, 0 2, 0 0)))` yields `Area == 4.0`, `Length == 5.0`, `Perimeter == 8.0`; `ST_Centroid` preserves SRID and returns `POINT EMPTY` on empty input.
    - `EMPTY` & mixed-SRID `22023` matrix across every op (including `ST_Equals('SRID=4326;POINT EMPTY', 'SRID=3857;POINT EMPTY')` -> `22023` and `ST_Equals('POINT EMPTY', 'POLYGON EMPTY')` -> `true`).
    - `PreparedGeometryCache` (force_prepare vs `consecutive_hits >= 2` threshold) and `PreparedGeometryLruCache` eviction at capacity.

- [ ] **Step 2: Run build to verify failure**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j`
  - Expected: FAIL (`geometry_ops.hpp` missing).

- [ ] **Step 3: Implement `geometry_types.hpp` BBox helpers, `geometry_geos.{hpp,cpp}`, and `geometry_ops.{hpp,cpp}`**
  - In `geometry_geos.cpp`: check `ret == 2` on all `char`-returning GEOS predicates and `ret == 0` on all `int`-returning GEOS measurement/distance calls; implement `EvalLength`/`EvalPerimeter` recursive collection walkers (`GEOSGetNumGeometries_r` / `GEOSGetGeometryN_r` / `GEOSGeomTypeId_r`) for PostGIS exactness.
  - In `geometry_ops.cpp`: implement the complete Fast-Path -> Prepared -> GEOS dispatch table from Spec §3.2, including the antimeridian/pole-safe `ST_DWithinSphere` BBox fast reject.

- [ ] **Step 4: Run tests and firewall check**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j && ctest --test-dir build --output-on-failure -R "GeometryOpsTest|GeometryCodecTest" && python3 scripts/check_layer_deps.py`
  - Expected: 100% PASS, 0 warnings in `src/`, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/common/types/geometry_* tests/unit/geometry_ops_test.cpp`
  - `git commit -m "feat(spatial): add PreparedGeometry cache, GEOS 3.15 compute primitives, and fast-path geometry_ops"`

---

### Task 2: `ExpressionState`/`FunctionContext` Prepared Cache Wiring, 19 Stage 1B Scalar Functions & `ST_Extent` Aggregate

**Files:**
- Modify:
  - `src/function/function_context.hpp:30-112`
  - `src/execution/expr/expr_internal.hpp:35-95`
  - `src/execution/expr/expr_eval_nodes.cpp:1148-1153`
  - `src/function/builtins/builtin_registration.hpp:17-45`
  - `src/function/function_registry.cpp:40-68`
  - `CMakeLists.txt:291-318,735-770`
  - `tests/unit/function_registry_test.cpp:50-56` (and user-facing count assertion)
- Create: `src/function/builtins/geometry_ops.cpp`, `src/function/builtins/agg_geometry.cpp`
- Test: `tests/unit/geometry_ops_functions_test.cpp` (in `rocksql_frontend_opt_tests`)

**Interfaces:**
- Consumes: Task 1's `geometry_geos.hpp` (`PreparedGeometryCache`) and `geometry_ops.hpp`, `FunctionRegistry`, `AggregateFunction`, `ScalarFunction`, `ExpressionExecutor`.
- Produces:
  - `ExpressionState::prepared_geom_cache` & `FunctionContext::prepared_geom_cache` (wired in `expr_eval_nodes.cpp`).
  - `function_detail::RegisterGeometryOpsBuiltins(FunctionRegistry&)` registering all 19 `IMMUTABLE`, `is_strict = true` scalars:
    `st_bbox_overlaps` (`explain_name = "&&"`), `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_disjoint`, `st_distance`, `st_dwithin`, `st_distancesphere`, `st_dwithinsphere`, `st_area`, `st_length`, `st_perimeter`, `st_centroid`.
  - `function_detail::RegisterAggGeometryBuiltins(FunctionRegistry&)` registering `st_extent(geometry) -> geometry` (`AggDynamicGrowthKind::NONE`, fixed 48B `StExtentState`, `Init`/`Update`/`UpdateBatch`/`Combine`/`CombineBatch`/`Finalize`/`Serialize`/`Deserialize`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/geometry_ops_functions_test.cpp` and update `function_registry_test.cpp`**
  - Register `src/function/builtins/geometry_ops.cpp` and `src/function/builtins/agg_geometry.cpp` in `rocksql_core` and `tests/unit/geometry_ops_functions_test.cpp` in `rocksql_frontend_opt_tests` in `CMakeLists.txt`.
  - Update `tests/unit/function_registry_test.cpp` scalar count (`198 -> 217`, user-facing `179 -> 198`) and aggregate count (verify exact current aggregate count and add `+1` for `st_extent`).
  - Test assertions in `geometry_ops_functions_test.cpp`:
    - All 19 scalar functions + `st_extent` resolve, are `IMMUTABLE`, strict (`NULL` args -> `NULL`), reject plain `TEXT` columns (`42883`), accept string literals and `$n` params, and coerce numeric distance args (`INT4`/`NUMERIC`/`FLOAT8`).
    - Vectorized evaluation across `FLAT`, `CONSTANT`, and `DICTIONARY` sliced `DataChunk`s via stateful `ExpressionExecutor` (verifying `ExpressionState::prepared_geom_cache` is populated on constant complex polygon argument across multiple chunks and produces exact results for both `ST_Contains(const_poly, col)` and `ST_Within(col, const_poly)`).
    - **Review Focus #3**: SQL evaluation of `ST_Area`, `ST_Length`, `ST_Perimeter`, `ST_Centroid` on `Point`, `LineString`, `Polygon` with hole, `GeometryCollection`, and `EMPTY`.
    - **Review Focus #4**: `ST_Extent` direct `Init`/`Update`/`UpdateBatch`/`Combine`/`CombineBatch`/`Serialize`/`Deserialize`/`Finalize` unit test: normal points/polygons, single-point degenerate extent (`POINT`), all-`NULL` & all-`EMPTY` (`NULL`), SRID propagation, and mixed non-zero SRID (`SRID=4326;POINT(1 2)` + `SRID=3857;POINT EMPTY`) raising `22023`.

- [ ] **Step 2: Run build/test to verify failure**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
  - Expected: FAIL (missing `RegisterGeometryOpsBuiltins` / `RegisterAggGeometryBuiltins`).

- [ ] **Step 3: Implement cache wiring, `src/function/builtins/geometry_ops.cpp`, and `src/function/builtins/agg_geometry.cpp`**
  - In `builtins/geometry_ops.cpp`: binary predicates/distance kernels obtain `PreparedGeometryHandle` once per chunk when `arg_vecs[0]` or `arg_vecs[1]` is `VectorType::CONSTANT` (skipping `POINT` and `EMPTY`), or via `ctx->prepared_geom_cache->MaybeGetOrPrepare(..., /*force_prepare=*/false)` for repeating non-constant complex rows; handle `all_const` -> `VectorType::CONSTANT` output.
  - In `builtins/agg_geometry.cpp`: implement fixed 48B `StExtentState` with `AggDynamicGrowthKind::NONE`, scalar + vectorized batch `Update`/`Combine`, 37-byte LE `Serialize`/`Deserialize`, and strict SRID check (including on `EMPTY` rows with non-zero SRID).

- [ ] **Step 4: Run tests and firewall check**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R "GeometryOpsFunctionsTest|FunctionRegistryTest" && python3 scripts/check_layer_deps.py`
  - Expected: All PASS, 0 warnings in `src/`, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/function/ src/execution/expr/ tests/unit/geometry_ops_functions_test.cpp tests/unit/function_registry_test.cpp`
  - `git commit -m "feat(spatial): wire PreparedGeometryCache and add Stage 1B ST_* scalars and ST_Extent aggregate"`

---

### Task 3: Parser & Binder `&&` (`OVERLAPS`) and `<->` Operator Lowering

**Files:**
- Modify:
  - `src/parser/ast.hpp:155-168`
  - `src/parser/parse_expr.cpp:640-653,699-716`
  - `src/parser/ast_format.cpp:515-530`
  - `src/binder/bind_expr_ops.cpp:95-108,160-175,235-250,1005-1080`
- Test: `tests/unit/parser_test.cpp` (add `OverlapAndDistanceOperatorParsing`), `tests/unit/binder_planner_test.cpp` (add `SpatialAndArrayOverlapAndDistanceBinding`)

**Interfaces:**
- Consumes: Task 2's registered `st_bbox_overlaps` and `st_distance`, existing `array_overlap` and `l2_distance`.
- Produces:
  - `ast::BinaryOp::OVERLAPS` (`"&&"` in `GetBinaryOpTable()`, formatted as `"&&"` in `ast_format.cpp`).
  - Binder dispatch for `OVERLAPS` (`&&`): `ARRAY -> array_overlap`, `GEOMETRY -> st_bbox_overlaps` (with string literal / `$n` param / `SQL_NULL` coercion), invalid types -> `SQLSTATE 42883`.
  - Binder dispatch for `VEC_L2_DIST` (`<->`): `VECTOR -> l2_distance` (unchanged), `GEOMETRY -> st_distance` (with string literal / `$n` param / `SQL_NULL` coercion), `VECTOR <-> GEOMETRY` or invalid types -> `SQLSTATE 42883`.

- [ ] **Step 1: Write failing parser & binder tests**
  - In `tests/unit/parser_test.cpp`: verify `a && b` parses to `ast::BinaryOp::OVERLAPS` (not `FuncCallExpr("array_overlap")`), `FormatExpr` renders `"a && b"`, and `a <-> b` parses and renders `"a <-> b"`.
  - **Review Focus #5** in `tests/unit/binder_planner_test.cpp`:
    - `ARRAY[1, 2] && ARRAY[2, 3]` binds to `BoundScalarFuncExpr("array_overlap")`.
    - `g && 'POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'` and `g && $1` bind to `BoundScalarFuncExpr("st_bbox_overlaps")` with `explain_name == "&&"` and `$1` inferred as `GEOMETRY`.
    - `g <-> 'POINT(0 0)'` and `g <-> $1` bind to `BoundScalarFuncExpr("st_distance")` with `$1` inferred as `GEOMETRY`.
    - `v <-> '[1,2,3]'` still binds to `BoundScalarFuncExpr("l2_distance")` with `VECTOR(3)`.
    - `v <-> g`, `1 && 2`, `'abc' && 'def'`, `arr && g` fail with `SQLSTATE 42883`.
    - `CREATE VIEW` / `CHECK (g && ...)` / `GENERATED ALWAYS AS (g <-> 'POINT(0 0)') STORED` format round-trips cleanly.

- [ ] **Step 2: Run tests to verify failure**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R "ParserTest|BinderPlannerTest"`
  - Expected: FAIL (`&&` lowers to `array_overlap` in parser; `GEOMETRY <->` rejected in binder).

- [ ] **Step 3: Implement `ast::BinaryOp::OVERLAPS` and Binder dispatch for `&&` / `<->`**
  - Verify ALL `switch (op)` sites on `ast::BinaryOp` across `src/parser/` and `src/binder/` compile with 0 warnings.
  - Ensure `array_overlap` binder path preserves exact existing type resolution (`array_ops.cpp`'s `arg_hint` + `resolve`, including `ARRAY && NULL` and `ARRAY && '{1,2}'` literal coercion!).
  - Ensure `GEOMETRY &&` and `GEOMETRY <->` coerce string literals and untyped `$n` parameters cleanly, reject plain `TEXT` columns (`42883`), and handle `NULL && g` / `g && NULL` cleanly.

- [ ] **Step 4: Run frontend tests and firewall check**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j && ctest --test-dir build --output-on-failure -R "ParserTest|BinderPlannerTest|VectorOptimizerTest" && python3 scripts/check_layer_deps.py`
  - Expected: All PASS, 0 warnings in `src/`, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit**
  - `git add src/parser/ src/binder/ tests/unit/parser_test.cpp tests/unit/binder_planner_test.cpp`
  - `git commit -m "feat(sql): dispatch && and <-> operators for GEOMETRY alongside ARRAY and VECTOR"`

---

### Task 4: End-to-End Spatial Compute, `PreparedGeometry`, `ST_Extent` Spill & Non-Regression Integration Suite

**Files:**
- Create: `tests/integration/geometry_ops_sql_test.cpp` (register in `rocksql_integration_tests` in `CMakeLists.txt`)
- Modify: `CMakeLists.txt:868-975`

**Interfaces:**
- Consumes: All Stage 1B components from Tasks 1–3.
- Produces: Complete end-to-end SQL integration verification of Stage 1B as the exact SeqScan oracle for Stages 2B–3B.

- [ ] **Step 1: Write `tests/integration/geometry_ops_sql_test.cpp`**
  - Cover:
    1. **Multi-Chunk `PreparedGeometry` Filter & Symmetry (`10,000` rows)**: Generate a 10,000-row table of points + polygons (spanning 10+ `DataChunk`s), query `WHERE ST_Contains(const_poly_with_hole, pt)`, `WHERE ST_Within(pt, const_poly_with_hole)`, `WHERE ST_Intersects(poly, const_poly)`, `WHERE geom && const_env`, and parameterized `$1` polygon queries; assert exact counts match ground truth (including holes and boundary touches).
    2. **KNN Ordering (`<->` & `ST_Distance`) with `NULL` / `EMPTY` `NULLS LAST`**: `ORDER BY geom <-> ST_Point(0, 0, 4326) LIMIT 5` and `ORDER BY ST_Distance(geom, ...) LIMIT 5` produce identical results with finite distances first and `EMPTY`/`NULL` at the tail (`NULLS LAST`).
    3. **LBS Spherical Queries (`ST_DistanceSphere` & `ST_DWithinSphere`, Review Focus #2)**: Real city coordinates (Beijing/Tianjin/Shanghai), antimeridian `±179.999°` proximity, point inside district polygon (`0.0` m, `ST_DWithinSphere(..., 100) = true`), and error parity (`22023` on `SRID=3857` or `|lat| > 90`).
    4. **Measurements, Centroid, `GENERATED STORED`, & Views**: `ST_Area`, `ST_Length`, `ST_Perimeter`, `ST_Centroid`, `GENERATED ALWAYS AS (ST_Area(poly)) STORED`, `CREATE VIEW` containing `&&` and `<->`, and mixed-SRID `22023` rejection across all binary predicates.
    5. **`ST_Extent` Parallel & Spilled `HashAgg` (Review Focus #4)**: Multi-group `GROUP BY region SELECT ST_Extent(geom)` with both normal and tight memory limit (forcing `HashAgg` spill), all-`NULL`/all-`EMPTY` groups returning `NULL`, single-point group returning `POINT`, and mixed-SRID (`SRID=4326` + `SRID=3857;POINT EMPTY`) failing with `22023`.
    6. **Non-Regression (Review Focus #5)**: `ARRAY && ARRAY` queries and `VECTOR <-> VECTOR` HNSW index queries remain 100% intact.

- [ ] **Step 2: Run full verification matrix**
  - Build full workspace: `cmake --build build -j` (0 compiler warnings in `src/`).
  - Run spatial & related suites: `ctest --test-dir build --output-on-failure -R "Geometry|Array|VectorSql|VectorOptimizer|Parser|BinderPlanner|FunctionRegistry"`
  - Run full non-e2e CTest suite: `ctest --test-dir build --output-on-failure -LE e2e -j4` (and any sandbox-blocked socket tests cleanly verified).
  - Run compile firewall: `python3 scripts/check_layer_deps.py` (must exit 0).

- [ ] **Step 3: Commit**
  - `git add CMakeLists.txt tests/integration/geometry_ops_sql_test.cpp`
  - `git commit -m "test(spatial): add Stage 1B SQL compute, PreparedGeometry, spherical, and ST_Extent integration suite"`
