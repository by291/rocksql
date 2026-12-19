# Spatial Stage 3A: Spatial CBO 2D Grid Histograms & PAX Columnar Two-Level Spatial ZoneMaps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver RockSQL's 2D spatial grid histogram CBO (`ANALYZE` -> `SpatialColumnStats` -> `selectivity_spatial.cpp`) and two-level PAX columnar spatial ZoneMaps (RowGroup 64K + Mini-Block 4K) with strict `SeqScan` SRID/geographic/EMPTY/3VL fault parity, plus 3 surgical Stage 2A/2B micro-hardening fixes.

**Architecture:** Place plain 40B POD `SpatialZoneMap` and `MergeUniformSrid` in `src/common/types/geometry_types.hpp`, `PushedSpatialPredicate` in `src/storage/scan_predicate.hpp`, and `SpatialColumnStats` in `src/catalog/catalog_types.hpp` (mirroring `JsonbColumnStats`). Isolate `ANALYZE` spatial reservoir/grid construction in `src/execution/stats/spatial_stats_collector.{hpp,cpp}` (keeping `stats_analyzer.cpp <= 2,500` LOC), add `src/optimizer/cbo/selectivity_spatial.cpp` (mirroring `selectivity_jsonb.cpp`), and extract lossless PAX spatial pruning hints directly from `PhysicalSeqScan::pushed_filter_` with zero new `PhysicalSeqScanNode` AST fields.

**Tech Stack:** C++20, Protobuf (`catalog.proto`, `columnar.proto`), PAX Columnar Engine (`PaxSegmentWriter`, `PaxSegmentReader`, `ColumnarScanSession`), `SelectivityEstimator`, `TrackedReservation`, GTest.

**Spec:** `docs/superpowers/specs/2026-12-19-spatial-stage-3a-cbo-pax-zonemaps-design.md`

---

## Global Constraints

- **Compile firewall (`python3 scripts/check_layer_deps.py` must pass with 0 errors and 0 SCCs):**
  - `src/common/types/geometry_types.hpp` stays pure C++20 stdlib (zero `<geos_c.h>`, zero upward deps).
  - `src/storage/scan_predicate.hpp` depends strictly on `common/` (zero `catalog/`, `columnar/`, `execution/`).
  - `src/columnar/` stays strictly isolated under **Rule 3c** (zero `execution/`, `optimizer/`, `spatial_index/`, `<rocksdb/...>`, `<geos_c.h>`).
  - `src/execution/stats/` keeps zero transitive `server/` or `optimizer/` includes.
  - Zero `dynamic_cast<...>`, zero new `thread_local`, zero `<geos_c.h>` outside `src/common/types/geometry_geos.cpp`, zero `phase*` test filenames, zero `src/` compiler warnings under `-Wall -Wextra -Wpedantic`.
  - Keep `src/execution/stats/stats_analyzer.cpp` and `src/plan/explain.cpp` strictly `<= 2,500` LOC.
- **Semantic & Fault-Ordering Contracts:**
  - Legacy `.pax` files (`has_spatial_zone_map == false`) MUST never be pruned by spatial predicates.
  - Multi-predicate spatial `AND` on PAX MUST verify ALL pushed spatial predicates' SRID & geographic parity gates on a block BEFORE allowing any single spatial predicate to prune that block.
  - Under `has_trailing_faulting`: `NULL`-query / `NULL`-radius predicates MUST NOT be pushed (preserve `NULL AND <fault>`); active non-NULL spatial predicates set `require_no_nulls = true` (only prune blocks with `null_count == 0`). Extraction stops at the first unpushable `MayPhysicalExprFault` conjunct (including skipped spatial conjuncts).
  - `ST_Equals` with an `EMPTY` query (`allow_empty_match == true`) MUST never prune any block with `has_empty == true`.
- **Code style:** RockSQL C++20 style (`docs/development/conventions.md`) — braced `if`/`else`/`for`/`while` everywhere, descriptive identifiers, sorted `#include`s, file header banners & section dividers, `[[nodiscard]]`/`noexcept`, logical blank lines, detailed comments, Conventional Commits (never `phase*`).

## Review Focus

1. **Legacy `.pax` backward compatibility & corrupt footer validation**: Legacy segments without `has_spatial_zone_map` MUST never prune, while Stage 3A all-`NULL` blocks (`has_spatial_zone_map == true && !has_bbox && !has_empty`) prune cleanly; corrupt/NaN/inverted spatial boxes in `.pax` footers or `ColumnStatsPb` MUST be cleanly rejected. (Pinned in Tasks 2, 3)
2. **3VL `NULL AND <fault>` and left-to-right `22023` / `22012` parity on PAX**: `WHERE ST_Intersects(geom, NULL) AND 1/x > 0`, `WHERE ST_DWithinSphere(geom, 'POINT(200 0)', NULL) AND 1/x > 0`, `WHERE ST_Intersects(g1, bad_q) AND ST_Intersects(g2, q2)`, and disjoint mixed-SRID `22023` outliers in otherwise-disjoint blocks MUST match RowStore `SeqScan` 100%. (Pinned in Tasks 1, 2, 5)
3. **`ST_Equals(geom, 'POINT EMPTY')` & `EMPTY` SRID tracking on PAX**: Blocks containing `SRID=3857 POINT EMPTY` MUST record `uniform_srid = 3857` and `has_empty = true` so mixed-SRID `22023` and `EMPTY == EMPTY` matches are never falsely pruned at RowGroup or Mini-Block level. (Pinned in Tasks 1, 2, 5)
4. **Outlier-clamped `16×16` grid + exact `observed_extent` + Minkowski point-in-polygon selectivity**: One stray `(0,0)` outlier MUST NOT crush grid resolution (1%–99% clamping), yet disjoint boxes outside `observed_extent` still estimate `1/N`, and point queries over wide polygons don't underestimate to `0`. (Pinned in Tasks 3, 4, 5)
5. **HTAP 3-way CBO crossover & `AUTO-ANALYZE` invalidation**: On a table with both `columnar_replica = on` and `USING gist`, `ANALYZE` drives selective viewports to `SpatialIndexScan` and broad queries to `ColumnarScan` (with `estimated_zonemap_skip_ratio > 0`), and material spatial extent / density / SRID / geographic-bounds shifts invalidate cached plans in `TableStatsChangedMaterially`. (Pinned in Tasks 3, 4, 5)

---

## File Map

| Area | Files | Responsibility |
| :--- | :--- | :--- |
| Common Spatial ZoneMap & Hardening | `src/common/types/geometry_types.hpp`, `src/storage/scan_predicate.hpp`, `src/spatial_index/spatial_index_manager.{hpp,cpp}`, `tests/unit/{str_tree_test,spatial_index_test}.cpp` | `SpatialZoneMap`, `MergeUniformSrid`, `PushedSpatialPredicate`, `SpatialZoneMapCanPrune`, date-line/antipode spherical guards, `SyncOneIndex` `sync_mutex` resync serialization |
| PAX Two-Level Spatial ZoneMaps & Scan Pruning | `src/columnar/{proto/columnar.proto,pax_format.hpp,pax_encoder.cpp,pax_segment_writer.cpp,pax_segment_reader.{hpp,cpp}}`, `src/execution/scan/{table_scan_session.hpp,columnar_scan_session.{hpp,cpp}}`, `src/execution/operators/seq_scan.cpp`, `tests/unit/columnar_pax_test.cpp` | RowGroup & Mini-Block `SpatialZoneMap` persistence/validation, `CanPruneRowGroup` + `CanPruneMiniBlockSpatial`, `ExtractPushedSpatialPredicates` in `PhysicalSeqScan` |
| Spatial Catalog Stats & `ANALYZE` Collector | `src/catalog/{proto/catalog.proto,catalog_types.hpp,catalog_codec.cpp,stats_manager.cpp}`, `src/execution/stats/spatial_stats_collector.{hpp,cpp}` (new), `src/execution/stats/stats_analyzer.cpp`, `CMakeLists.txt`, `tests/unit/{catalog_test,stats_analyze_test}.cpp` | `SpatialColumnStatsPb`, `SpatialColumnStats`, codec validation, `AUTO-ANALYZE` invalidation, memory-tracked `BBox2D` reservoir & `16×16` grid collector |
| Spatial Selectivity & HTAP CBO | `src/optimizer/cbo/selectivity_spatial.cpp` (new), `src/optimizer/cbo/{selectivity_internal.hpp,selectivity_extended.cpp}`, `src/optimizer/physical/{physical_spatial_candidates.cpp,physical_scan_candidates.cpp}`, `CMakeLists.txt`, `tests/unit/spatial_optimizer_test.cpp` | 2D grid selectivity estimator, real selectivity in `TryBuildSpatialFilterCandidate`, PAX `estimated_zonemap_skip_ratio` for spatial predicates |
| End-to-End HTAP Integration Suite | `tests/integration/spatial_pax_cbo_integration_test.cpp` (new), `CMakeLists.txt` | Multi-RowGroup & Mini-Block PAX pruning (`EXPLAIN ANALYZE`), RowStore parity (`TOAST`/Delta/RYOW/MVCC/SSI/`22023`/`22012`/`ST_Equals(EMPTY)`), 3-way HTAP CBO crossover, `AUTO-ANALYZE` invalidation |

---

### Task 1: Shared `SpatialZoneMap`, `MergeUniformSrid`, `PushedSpatialPredicate` & Stage 2A/2B Micro-Hardening

**Files:**
- Modify: `src/common/types/geometry_types.hpp`, `src/storage/scan_predicate.hpp`, `src/spatial_index/spatial_index_manager.hpp`, `src/spatial_index/spatial_index_manager.cpp`
- Test: `tests/unit/str_tree_test.cpp`, `tests/unit/spatial_index_test.cpp`

**Interfaces:**
- Consumes: `BBox2D`, `BBoxOverlaps`, `BBoxContains`, `ExpandBBoxSpherical`, `BBoxMinSphericalDistMeters` (`src/common/types/geometry_types.hpp`).
- Produces:
  - In `src/common/types/geometry_types.hpp` (`namespace rocksql`):
    - `[[nodiscard]] constexpr int32_t MergeUniformSrid(int32_t current, int32_t next_srid) noexcept;`
    - `struct SpatialZoneMap { BBox2D bbox{}; int32_t uniform_srid = 0; bool has_bbox = false; bool has_empty = false; constexpr bool operator==(const SpatialZoneMap&) const noexcept = default; };`
    - Hardened `ExpandBBoxSpherical` (`kAngularGuard`) and `BBoxMinSphericalDistMeters` (antipodal cap & `-1e-7` guard).
  - In `src/storage/scan_predicate.hpp` (`namespace rocksql`):
    - `struct PushedSpatialPredicate` (fields from Spec §6.2: `col_idx`, `col_id`, `query_boxes`, `box_count`, `query_srid`, `require_geographic_bounds`, `allow_empty_match`, `require_no_nulls`, `require_block_contains_query`).
    - `[[nodiscard]] inline bool SpatialZoneMapPassesParityGates(const SpatialZoneMap& zm, bool has_zm, uint32_t null_count, const PushedSpatialPredicate& sp) noexcept;`
    - `[[nodiscard]] inline bool SpatialZoneMapIsDisjoint(const SpatialZoneMap& zm, const PushedSpatialPredicate& sp) noexcept;`
    - `[[nodiscard]] inline bool SpatialZoneMapCanPrune(const SpatialZoneMap& zm, bool has_zm, uint32_t null_count, const PushedSpatialPredicate& sp) noexcept;`
  - In `src/spatial_index/spatial_index_manager.{hpp,cpp}`:
    - `RebuildIndexFromCurrentSnapshotLocked` (called while holding `sidx->sync_mutex()` continuously from `DrainStreamBatchesLocked` in `SyncOneIndex` and in `RecoverOnOpen`).

- [ ] **Step 1: Add failing unit tests in `tests/unit/str_tree_test.cpp`**
  - Test `ExpandBBoxSpherical` tiny radius (`1.57e-9` m) at `lon = 180.0` and `-180.0` produces 2 boxes covering both `±180°` representations.
  - Test `BBoxMinSphericalDistMeters` near antipodes (`(0, 0)` vs `(180, 0)`) stays strictly `<= HaversineMeters`.
  - Test `MergeUniformSrid` lattice (`0+0->0`, `0+4326->4326`, `4326+0->4326`, `4326+4326->4326`, `4326+3857->-1`, `-1+4326->-1`).
  - Test `SpatialZoneMapPassesParityGates` & `SpatialZoneMapCanPrune`: legacy `has_zm == false` never prunes; `require_no_nulls && null_count > 0` never prunes; SRID mismatch/mixed never prunes; geographic out-of-range (`lon = 200` or `srid = 3857`) never prunes; `allow_empty_match && has_empty` never prunes; all-NULL block (`has_zm && !has_bbox && !has_empty`) prunes cleanly; antimeridian 2-box split & `require_block_contains_query` prune accurately.

- [ ] **Step 2: Build target to verify RED failure**
  - Run: `cmake --build build --target rocksql_storage_txn_tests -j`
  - Expected: FAIL (`SpatialZoneMap`, `MergeUniformSrid`, `PushedSpatialPredicate` undeclared).

- [ ] **Step 3: Implement `geometry_types.hpp`, `scan_predicate.hpp`, and `spatial_index_manager.{hpp,cpp}`**
  - Follow Spec §3.1, §6.2, and §1.4 with clean RockSQL comments and braced control flow.
  - Also verify `SpatialIndexManager::SyncOneIndex` holds `sync_mutex()` through `RebuildIndexFromCurrentSnapshotLocked` cleanly without deadlock (`sync_mu_` -> `mu_` -> leaf locks preserved!).

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_storage_txn_tests rocksql_execution_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "StrTreeTest|GeometryOps|SpatialIndexTest|SpatialIndexScanTest"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit Task 1**
  - Commit `src/common/types/geometry_types.hpp`, `src/storage/scan_predicate.hpp`, `src/spatial_index/spatial_index_manager.{hpp,cpp}`, and `tests/unit/str_tree_test.cpp` with message:
    `feat(spatial): add shared SpatialZoneMap pruning contract and harden spherical bounds and resync locking`

---

### Task 2: PAX Columnar Two-Level Spatial ZoneMaps & `ColumnarScanSession` / `PhysicalSeqScan` Pruning

**Files:**
- Modify: `src/columnar/proto/columnar.proto`, `src/columnar/pax_format.hpp`, `src/columnar/pax_encoder.cpp`, `src/columnar/pax_segment_writer.cpp`, `src/columnar/pax_segment_reader.hpp`, `src/columnar/pax_segment_reader.cpp`, `src/execution/scan/table_scan_session.hpp`, `src/execution/scan/columnar_scan_session.hpp`, `src/execution/scan/columnar_scan_session.cpp`, `src/execution/operators/seq_scan.cpp`
- Test: `tests/unit/columnar_pax_test.cpp`

**Interfaces:**
- Consumes: `SpatialZoneMap`, `MergeUniformSrid`, `PushedSpatialPredicate`, `SpatialZoneMapPassesParityGates`, `SpatialZoneMapIsDisjoint` (Task 1), `geometry_codec::ReadHeader`.
- Produces:
  - `ColumnZoneMap` & `MiniBlockMeta` (`src/columnar/pax_format.hpp`): `bool has_spatial_zone_map = false; SpatialZoneMap spatial_zone_map;` persisted in `columnar.proto` (`ColumnZoneMapPb` tags `6..13`, `MiniBlockMetaPb` tags `9..16`).
  - `PaxSegmentReader::CanPruneRowGroup(uint32_t rg_idx, std::span<const PushedColumnPredicate> pushed_predicates, std::span<const PushedRuntimeFilter> pushed_rfs = {}, const TableCatalogEntry* table = nullptr, std::span<const PushedSpatialPredicate> pushed_spatial_predicates = {}) const;`
  - `PaxSegmentReader::CanPruneMiniBlockSpatial(uint32_t rg_idx, uint32_t mb_idx, std::span<const PushedSpatialPredicate> pushed_spatial_predicates, const TableCatalogEntry* table = nullptr) const;`
  - `TableScanRequest::pushed_spatial_predicates` (`std::vector<PushedSpatialPredicate>`), populated by `ExtractPushedSpatialPredicates` in `PhysicalSeqScan` (`src/execution/operators/seq_scan.cpp`) and enforced at both RowGroup and pre-decode Mini-Block levels in `ColumnarScanSession`.

- [ ] **Step 1: Add failing unit tests in `tests/unit/columnar_pax_test.cpp`**
  - Write a multi-RowGroup, multi-Mini-Block `.pax` segment (`row_group_target_rows = 1024, mini_block_rows = 128`) with a `GEOMETRY` column containing spatially partitioned clusters (Points, Polygons, `EMPTY` rows, `NULL`s, and a mixed-SRID block), verify `PaxSegmentReader` loads exact RowGroup & Mini-Block `SpatialZoneMap`s (`has_spatial_zone_map`, `has_bbox`, `has_empty`, `uniform_srid`, `bbox`).
  - Verify `CanPruneRowGroup` and `CanPruneMiniBlockSpatial`:
    - Prunes disjoint RowGroups & disjoint intra-RowGroup Mini-Blocks (including all-NULL blocks).
    - Never prunes blocks with mixed/mismatched SRID (including `SRID=3857 POINT EMPTY`), out-of-range geographic coords (`lon = 200`), `ST_Equals(EMPTY)` on `has_empty` blocks, or multi-predicate `AND` when ANY predicate fails its parity gate on that block (Review Focus #2, #3).
    - Legacy `.pax` footer (`has_spatial_zone_map == false`) never prunes; corrupt NaN/inverted spatial bbox in footer returns `INTERNAL_ERROR` (Review Focus #1).

- [ ] **Step 2: Build target to verify RED failure**
  - Run: `cmake --build build --target rocksql_execution_tests -j`
  - Expected: FAIL (`has_spatial_zone_map`, `CanPruneMiniBlockSpatial` undeclared).

- [ ] **Step 3: Implement PAX Spatial ZoneMaps, `ColumnarScanSession` pruning, and `PhysicalSeqScan` extraction**
  - Update `columnar.proto`, `pax_format.hpp`, `pax_encoder.cpp` (encode + strict finite/non-inverted decode validation), `pax_segment_writer.cpp` (O(1) `geometry_codec::ReadHeader` accumulation per Mini-Block & union into RowGroup), and `pax_segment_reader.{hpp,cpp}` (two-phase check per block: FIRST verify `SpatialZoneMapPassesParityGates` for ALL predicates in `pushed_spatial_predicates`; if ANY fails parity -> return `false`; THEN return `true` if ANY predicate satisfies `SpatialZoneMapIsDisjoint`!).
  - Add `pushed_spatial_predicates` to `TableScanRequest`, `ColumnarScanSession` (RowGroup pruning + pre-decode Mini-Block pruning incrementing `mini_blocks_skipped_late_mat`), and `ExtractPushedSpatialPredicates` in `src/execution/operators/seq_scan.cpp` (honoring strict left-to-right fault barrier, `NULL`-query/`NULL`-radius trailing-fault skip, and No-Eager-Fault rule per Spec §6.3!).

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_execution_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "ColumnarPax|ColumnarManager|ColumnarScan|SeqScan"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, Rule 3c green, 0 SCCs.

- [ ] **Step 5: Commit Task 2**
  - Commit all Task 2 files with message:
    `feat(columnar): persist two-level PAX spatial ZoneMaps and wire RowGroup and Mini-Block pruning`

---

### Task 3: `SpatialColumnStats` Catalog Persistence, `ANALYZE` 2D Grid Collector & `AUTO-ANALYZE` Invalidation

**Files:**
- Create: `src/execution/stats/spatial_stats_collector.hpp`, `src/execution/stats/spatial_stats_collector.cpp`
- Modify: `src/catalog/proto/catalog.proto`, `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`, `src/catalog/stats_manager.cpp`, `src/execution/stats/stats_analyzer.cpp`, `CMakeLists.txt`
- Test: `tests/unit/catalog_test.cpp`, `tests/unit/stats_analyze_test.cpp`

**Interfaces:**
- Consumes: `BBox2D`, `MergeUniformSrid` (Task 1), `geometry_codec::ReadHeader`, `TrackedReservation`.
- Produces:
  - `SpatialColumnStats` (`src/catalog/catalog_types.hpp`) & `ColumnStats::spatial_stats` (`std::optional<SpatialColumnStats>`), persisted via `SpatialColumnStatsPb` on `ColumnStatsPb` tag `10`.
  - `class SpatialStatsAccumulator` (`src/execution/stats/spatial_stats_collector.hpp`):
    - `explicit SpatialStatsAccumulator(uint32_t table_id, uint32_t col_id) noexcept;`
    - `void Observe(std::string_view rsg1_bytes, TrackedReservation* reservation);`
    - `[[nodiscard]] SpatialColumnStats Finalize(TrackedReservation* reservation);`
    - `void ReleaseMemory(TrackedReservation* reservation) noexcept;`
  - `TableStatsChangedMaterially` in `src/catalog/stats_manager.cpp` checks spatial presence, `uniform_srid`, empty/non-empty toggles, geographic validity of `observed_extent`, `>= 20%` extent shift, and `>= 0.25` normalized L1 grid shift.

- [ ] **Step 1: Add failing unit tests in `tests/unit/catalog_test.cpp` and `tests/unit/stats_analyze_test.cpp`**
  - In `catalog_test.cpp`: test `SpatialColumnStats` Protobuf round-trip through `SerializeTableStatsProto` / `DeserializeTableStatsProto`, verify corrupt payloads (NaN/inverted extent, `grid_nx > 32`, `cell_counts.size() != grid_nx * grid_ny`, negative `cell_counts`) are rejected/sanitized cleanly (Review Focus #1), and test `TableStatsChangedMaterially` triggers on spatial extent/density/SRID/geographic-bounds drift while staying false on minor noise (Review Focus #5).
  - In `stats_analyze_test.cpp`: run `ANALYZE` on a table with `GEOMETRY` columns (dense cluster + 1 stray `(0, 0)` outlier + polygons + `EMPTY` + `NULL` + `SRID=4326`), assert `mcv.empty()`, `histogram_bounds.empty()`, `!min_val.has_value()`, `!max_val.has_value()`, `spatial_stats.has_value()`, `grid_nx == 16 && grid_ny == 16`, `sum(cell_counts) ≈ sampled_non_empty`, `grid_extent` clamps out the `(0, 0)` outlier while `observed_extent` still covers `(0, 0)`, `uniform_srid == 4326`, `sampled_empty > 0`, and degenerate single-point/all-EMPTY tables handle cleanly (Review Focus #4).

- [ ] **Step 2: Build targets to verify RED failure**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests rocksql_server_wire_tests -j`
  - Expected: FAIL (`SpatialColumnStats` / `spatial_stats` undeclared).

- [ ] **Step 3: Implement `SpatialColumnStats`, codec, `stats_manager.cpp`, and `spatial_stats_collector.{hpp,cpp}`**
  - Add `SpatialColumnStatsPb` (`catalog.proto`), `SpatialColumnStats` (`catalog_types.hpp`), compact validated encode/decode (`catalog_codec.cpp`, ~65 lines), and `TableStatsChangedMaterially` spatial diff (`stats_manager.cpp`).
  - Implement `src/execution/stats/spatial_stats_collector.{hpp,cpp}` (registered in `rocksql_execution` in `CMakeLists.txt`) with portable rejection-sampled reservoir (`<= 8,192` boxes = `256 KiB` cap), 1%–99% quantile clamping, fractional-overlap rasterization, and clean `TrackedReservation` accounting.
  - Hook into `src/execution/stats/stats_analyzer.cpp` (~35 lines, keeping `stats_analyzer.cpp <= 2,250` LOC!), skipping 1D sample/min/max/MCV/histogram on `TypeId::GEOMETRY`.

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests rocksql_server_wire_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "CatalogTest|StatsAnalyzeTest"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, `stats_analyzer.cpp <= 2,500` LOC, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit Task 3**
  - Commit all Task 3 files with message:
    `feat(stats): collect and persist 2D spatial grid histograms in ANALYZE and AUTO-ANALYZE`

---

### Task 4: Spatial Selectivity Estimator (`src/optimizer/cbo/selectivity_spatial.cpp`) & Unified HTAP Costing

**Files:**
- Create: `src/optimizer/cbo/selectivity_spatial.cpp`
- Modify: `src/optimizer/cbo/selectivity_internal.hpp`, `src/optimizer/cbo/selectivity_extended.cpp`, `src/optimizer/physical/physical_spatial_candidates.cpp`, `src/optimizer/physical/physical_scan_candidates.cpp`, `CMakeLists.txt`
- Test: `tests/unit/spatial_optimizer_test.cpp`

**Interfaces:**
- Consumes: `SpatialColumnStats` (Task 3), `BBox2D`, `ExpandBBoxEuclidean`, `ExpandBBoxSpherical` (Task 1), `SelectivityEstimator` / `ExprTraits` (`src/optimizer/cbo/selectivity_internal.hpp`).
- Produces (`namespace rocksql::optimizer_detail`):
  - `TryEstimateSpatialPredSelectivity(...)` overloads for `(BoundScalarFuncExpr, LogicalColLookup)` and `(PhysicalScalarFuncExpr, PhysicalColLookup)` declared in `selectivity_internal.hpp` and defined in `src/optimizer/cbo/selectivity_spatial.cpp` (mirroring `selectivity_jsonb.cpp`).
  - Wired into `selectivity_extended.cpp`, `physical_spatial_candidates.cpp` (real spatial selectivity replacing hardcoded `0.05`), and `physical_scan_candidates.cpp` (`has_simple_zonemap_predicate` recognizing spatial predicates for `COLUMNAR_PAX` `estimated_zonemap_skip_ratio`).

- [ ] **Step 1: Add failing unit tests in `tests/unit/spatial_optimizer_test.cpp`**
  - Test `SelectivityEstimator` with populated `SpatialColumnStats` (`16×16` grid):
    - Disjoint query box outside `observed_extent` -> selectivity ≈ `1 / N` (far below `0.05`).
    - Dense hotspot query box > sparse corner query box (monotonic with grid mass).
    - Point query over wide polygons (`avg_bbox_width > 0`) uses Minkowski expansion and returns positive non-floor selectivity (Review Focus #4).
    - Antimeridian `ST_DWithinSphere` splits across `±180°` without double-counting; `ST_Equals(EMPTY)` uses `sampled_empty` ratio; `NULL` query / negative radius returns floor `1 / N`.
  - Test unified HTAP 3-way CBO crossover on a 50,000-row table with BOTH `columnar_replica = on` AND `USING gist` + `SpatialColumnStats` (Review Focus #5):
    - Tight selective viewport (`sel ≈ 0.005`) chooses `SpatialIndexScan`.
    - Broad continent-wide query (`sel ≈ 0.70`) chooses `SeqScan (columnar)` (`StorageFormat::COLUMNAR_PAX`) over `SpatialIndexScan`!
    - Medium-selectivity query on a PAX-only table (no GiST index) stamps `estimated_zonemap_skip_ratio > 0.0` on `PhysicalSeqScanNode`.

- [ ] **Step 2: Build target to verify RED failure**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
  - Expected: FAIL (selectivity still returns flat fallback / broad query still picks `SpatialIndexScan` at hardcoded `0.05` / PAX `estimated_zonemap_skip_ratio == 0.0`).

- [ ] **Step 3: Implement `selectivity_spatial.cpp` and wire into `selectivity_extended.cpp`, `physical_spatial_candidates.cpp`, and `physical_scan_candidates.cpp`**
  - Register `src/optimizer/cbo/selectivity_spatial.cpp` in `rocksql_frontend` inside `CMakeLists.txt`.
  - Follow Spec §5.1–§5.2 cleanly (mirroring `selectivity_jsonb.cpp` style, banners, braces, and `ExprTraits<ExprT>`).

- [ ] **Step 4: Build & verify tests + compile firewall**
  - Run: `cmake --build build --target rocksql_frontend_opt_tests -j`
  - Run: `ctest --test-dir build --output-on-failure -R "SpatialOptimizer|SpatialPlanExplain|StatsCost"`
  - Run: `python3 scripts/check_layer_deps.py`
  - Expected: All tests PASS, 0 `src/` warnings, `check_layer_deps.py` exits `0`.

- [ ] **Step 5: Commit Task 4**
  - Commit all Task 4 files with message:
    `feat(optimizer): add 2D spatial grid selectivity estimator and PAX ZoneMap CBO costing`

---

### Task 5: End-to-End HTAP Integration Suite & Full Regression Verification

**Files:**
- Create: `tests/integration/spatial_pax_cbo_integration_test.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: End-to-end `Database` / `Session` SQL execution, `CREATE TABLE ... WITH (columnar_replica = on, columnar_row_group_rows = 16384)`, `CREATE INDEX ... USING gist`, `ANALYZE`, `EXPLAIN (ANALYZE, BUFFERS)`, `PREPARE` / `EXECUTE`.
- Produces: Complete Stage 3A end-to-end HTAP verification suite (`SpatialPaxCboIntegrationTest`).

- [ ] **Step 1: Write `tests/integration/spatial_pax_cbo_integration_test.cpp` and register in `rocksql_integration_tests`**
  - Implement 5 focused end-to-end SQL scenarios (`SpatialPaxCboIntegrationTest`):
    1. **`PaxTwoLevelSpatialPruningRowGroupAndMiniBlock`**: Creates a table with `WITH (columnar_replica = on, columnar_row_group_rows = 16384)` (4 Mini-Blocks per RowGroup, NO GiST index), inserts 32,768+ spatially clustered rows (distinct RowGroup regions + distinct intra-RowGroup Mini-Block sub-regions), flushes PAX, and verifies via `EXPLAIN (ANALYZE, BUFFERS)`:
       - RowGroup-disjoint queries report `row_groups_pruned_zonemap > 0` across all 12 spatial predicates + antimeridian `ST_DWithinSphere`, for both literal queries and `$1` Prepared Statements.
       - Intra-RowGroup Mini-Block-disjoint queries report `mini_blocks_skipped_late_mat > 0` while returning 100% identical rows to `SET enable_columnar_scan = off`.
    2. **`PaxSpatialParityWithToastDeltaRyowMvccAndSsi`**: Verifies exact PAX vs RowStore parity with >16 KB `TOAST`ed polygons, `EMPTY` geometries, `NULL`s, post-flush `DeltaStore` `INSERT`/`UPDATE`/`DELETE`, uncommitted RYOW mutations, `REPEATABLE READ` snapshot isolation, and `SERIALIZABLE` write-skew `40001`.
    3. **`PaxStrictFaultParitySridGeographicEmptyAnd3vl`**: Verifies exact SQLSTATE & row parity vs `enable_columnar_scan = off` for (Review Focus #2, #3):
       - Disjoint mixed-SRID `SRID=3857` row and `SRID=3857 POINT EMPTY` inside an otherwise spatially disjoint Mini-Block/RowGroup (`22023`).
       - Out-of-range geographic coordinate (`lon=200`) on `ST_DWithinSphere` (`22023`).
       - `ST_Equals(geom, 'POINT EMPTY')` returning `EMPTY` rows even when blocks have `has_bbox == false && has_empty == true`.
       - `WHERE ST_Intersects(geom, NULL::geometry) AND 1/x > 0` and `WHERE ST_DWithinSphere(geom, 'POINT(200 0)', NULL) AND 1/x > 0` raising `22012` on `x = 0` (preserving `NULL AND <fault>`!), and `WHERE ST_Intersects(geom, box) AND 1/x > 0` on nullable vs non-NULL blocks.
    4. **`UnifiedHtapThreeWayCboCrossoverAfterAnalyze`**: Table with BOTH `columnar_replica = on` AND `USING gist`, populated with spatially skewed clusters + 1 stray `(0, 0)` outlier; runs `ANALYZE`, verifies tight viewport picks `SpatialIndexScan`, broad query picks `SeqScan (columnar)` (PAX), disjoint box estimates near-1 row, and toggling `spatial.enable_indexscan` / `enable_columnar_scan` yields 100% identical rows across all three access paths (Review Focus #4, #5).
    5. **`AutoAnalyzeMaterialSpatialShiftInvalidatesGenericPlan`**: Prepares a parameterized spatial query (warming up to Generic Plan), shifts table geometry distribution materially, runs `AUTO-ANALYZE` (`AnalyzeTable(..., force_bump_version = false)` / `ANALYZE`), and verifies plan cache invalidation / fresh plan adaptation (Review Focus #5).

- [ ] **Step 2: Run full verification matrix**
  - Run: `cmake --build build -j` (0 `src/` warnings, 0 warnings in new test TU).
  - Run: `python3 scripts/check_layer_deps.py` (exit `0`, 0 SCCs, `stats_analyzer.cpp` & `explain.cpp` `<= 2,500` LOC).
  - Run targeted suite: `ctest --test-dir build --output-on-failure -R "StrTree|Spatial|Geometry|Columnar|CatalogTest|StatsAnalyze|StatsCost|Sidecar" -j4`.
  - Run full non-e2e CTest suite (`ctest --test-dir build --output-on-failure -LE e2e -j4`, plus unsandboxed `AsioServerTest` if sandbox blocks sockets).
  - Expected: 100% PASS, 0 `src/` warnings.

- [ ] **Step 3: Commit Task 5**
  - Commit `tests/integration/spatial_pax_cbo_integration_test.cpp` and `CMakeLists.txt` with message:
    `test(spatial): add Stage 3A PAX two-level spatial ZoneMap, fault parity, and HTAP CBO integration suite`
