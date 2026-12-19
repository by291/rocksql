# Spatial Stage 3B — Native Parallel `SPATIAL_JOIN` Physical Operator & CBO Design Specification

**Date:** 2026-12-19
**Status:** Ready for User Approval (Builder Check Completed)
**Parent Spec:** [2026-12-17-spatial-htap-architecture-design.md](2026-12-17-spatial-htap-architecture-design.md)
**Predecessor:** Stage 3A (`7869ca32` on `main`: 2D Spatial Grid Histograms + PAX Two-Level Spatial ZoneMaps)
**Target Location:** `docs/superpowers/specs/2026-12-19-spatial-stage-3b-spatial-join-design.md`

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent & Why
Stages `1A`–`3A` delivered RockSQL's `GEOMETRY` data type, hybrid C++20/GEOS compute kernel, disk-backed Sidecar STR-Tree spatial indexes (`PhysicalSpatialIndexScan`), 2D spatial grid histograms (`ANALYZE`), and PAX columnar two-level spatial ZoneMaps. However, **spatial joins** (`a JOIN b ON ST_Intersects(a.geom, b.geom)`, point-in-polygon joins, proximity joins `ST_DWithin` / `ST_DWithinSphere`, and semi/anti spatial filters) still execute as $O(N \times M)$ `PhysicalNestedLoopJoin` (or `HashJoin` with huge bucket chains when paired with low-cardinality equi-keys), and `SelectivityEstimator` lacks col-vs-col spatial join selectivity.

Stage 3B completes the 6-stage Spatial HTAP roadmap by introducing a **native, parallel, spill-safe `SPATIAL_JOIN` physical operator** (`PhysicalSpatialJoinNode`, `SpatialJoinBuildSink`, `SpatialJoinProbeOp`) and full **CBO join selectivity, join ordering, and physical lowering** integration — reusing Stage 2A's flat-array `StrTree` (`src/common/types/str_tree.{hpp,cpp}`) and Stage 1B's worker-local `PreparedGeometryLruCache` (`src/common/types/geometry_geos.{hpp,cpp}`) with **zero prebuilt spatial index required**.

### Goals
1. **Shared Spatial Predicate Metadata Consolidation**: Unify `SpatialPredKind`, `SpatialPredSpec`, `kSpatialPredTable`, and `LookupSpatialPredSpec` into `src/common/base/index_enums.hpp`, removing the 3-way duplication from Stage 3A (`selectivity_spatial.cpp`, `physical_spatial_candidates.cpp`, `seq_scan.cpp`) and forwarding `CombineSridSummary` (`src/spatial_index/spatial_segment.hpp`) to `MergeUniformSrid`.
2. **Full 6-Join-Type Parallel & Spill-Safe `SPATIAL_JOIN` Operator**:
   - Support all 12 spatial predicates (`&&` / `st_bbox_overlaps`, `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_crosses`, `st_overlaps`, `st_equals`, `st_dwithin`, `st_dwithinsphere`), arbitrary non-spatial/additional-spatial `residual_condition`, and all 6 relational join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`).
   - Support constant, query-parameter (`$1`), and single-table column/expression radii for `ST_DWithin` / `ST_DWithinSphere`.
   - Execute **morsel-driven lock-free parallel Probe** over an immutable in-memory `StrTree` with worker-local `PreparedGeometryLruCache` (256-slot hot-polygon acceleration) when Build fits in memory; degrade cleanly via **frame-aligned block-spill (`BuildBlockDesc` + `SpillStream`)** mirroring `RangeJoin` when Build exceeds `work_mem`, guaranteeing bounded memory under `RootMemoryPool::OLAP_SPILLABLE` and zero OOM.
   - Preserve **100% semantic, `NULL`, `EMPTY`, SRID (`22023`), geographic bounds (`22023`), `NaN` radius (`22023`), and multi-tenant residual parity** with `NestedLoopJoin` / `HashJoin`.
3. **Full CBO Loop (2D Grid × 2D Grid Selectivity + Cost Model + Join Ordering + Lowering)**:
   - Extend `src/optimizer/cbo/selectivity_spatial.cpp` with exact closed-form separable 2D Grid × 2D Grid spatial join selectivity using Stage 3A's `SpatialColumnStats` histograms.
   - Add `CostModel::EstimateSpatialJoinCost` shared identically across logical join-order pricing (`join_order_pricing.cpp`), physical join lowering (`physical_join_lowering.cpp`), and physical plan costing (`cost_model_physical.cpp`).
   - Compete `SPATIAL_JOIN` in both pure non-equi joins (4-way `{NLJ, RANGE, SPATIAL, INLJ}`) and mixed equi + spatial joins (6-way `{HASH, MERGE, RANGE, SPATIAL, INLJ, NLJ}`).
   - Add `spatial.enable_join` GUC (default `on`), `EXPLAIN` / `EXPLAIN (ANALYZE, BUFFERS)` telemetry, AQE safety gate, and plan-cache shape hashing.

### Non-Goals (Explicitly Out of Scope)
- **`MARK` / `SINGLE` join types**: Keep `MARK` and `SINGLE` on `NestedLoopJoin` / `HashJoin` (standard correlated `EXISTS` / `NOT EXISTS` decorrelates to `SEMI` / `ANTI` and IS supported by `SPATIAL_JOIN`).
- **Index-Nested-Loop Spatial Join (`INLJ` over Sidecar `USING gist`)**: Out of scope for Stage 3B; `SPATIAL_JOIN` builds an ephemeral in-memory `StrTree` with zero index prerequisite and handles OLAP joins uniformly across RowStore, PAX, subqueries, and CTEs.
- **Spatial KNN Join (`LATERAL (... ORDER BY a.geom <-> b.geom LIMIT k)`)**: Deferred; Stage 2B covers single-query KNN scans and `LATERAL` already executes via `DependentJoin` + `SpatialIndexScan`.
- **Two-sided radius expressions (`ST_DWithin(a.g, b.g, a.r + b.r)`) or Build-pinned radius expressions on `SEMI`/`ANTI`**: Fall back cleanly to `NestedLoopJoin`.
- **Grace 2D Spatial Grid Partitioned Spill** (see §2 Approaches) and **Stage 3C join sampling / `EXPLAIN (FORMAT JSON)`**.

### Anti-Goals (Hard Invariants)
- **Zero compile-firewall regressions** (`python3 scripts/check_layer_deps.py` must exit `0` with `0` SCCs):
  - `<geos_c.h>` stays confined exclusively to `src/common/types/geometry_geos.cpp`.
  - `src/execution/operators/spatial_join.*` includes `common/types/{str_tree,geometry_types,geometry_codec,geometry_ops,geometry_geos}.hpp` and MUST NOT include anything from `src/spatial_index/`, `src/optimizer/`, `src/binder/`, `src/parser/`, or `<rocksdb/...>`.
  - Zero `dynamic_cast<...>`, zero `std::map`/`std::set` in `src/optimizer/`, zero new `thread_local`, zero `phase*` test filenames or commit messages.
- **TU-size discipline (`<= 2,500` LOC)**:
  - Keep `src/plan/explain.cpp` (`<= 2,500`), `src/optimizer/cbo/cost_model_physical.cpp` (`<= 2,500`), `src/optimizer/physical/physical_join_lowering.cpp` (`<= 2,500`), and `src/execution/operators/spatial_join*.cpp` cleanly decomposed (split `spatial_join_build.cpp` / `spatial_join_probe.cpp` or `spatial_join_internal.hpp` if needed, matching `hash_join_*`).
- **Zero silent wrong results or memory leaks**:
  - `OperatorMemoryPool` MUST track `TupleDataCollection`, `StrTree` (`EstimatedMemoryBytes()`), `empty_build_row_ids`, `build_matched`, `spilled_build_matched`, and `probe_buf_`, and release every tracked byte on `Close()` / destruction (including cancellation and mid-query errors).
  - Never share a `PreparedGeometryHandle` concurrently across threads; every parallel worker owns its own `PreparedGeometryLruCache`.

---

## 2. Architectural Approaches Considered

| Approach | Description | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **Option A — Block-Spill `RangeJoin`-Isomorphic `SPATIAL_JOIN` + Full 2D Grid CBO** | In-memory immutable `StrTree` + lock-free parallel Probe + worker-local `PreparedGeometryLruCache`; frame-aligned `BuildBlockDesc` + `SpillStream` block-spill on `work_mem` pressure; all 6 join types (`INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI`/`ANTI`); 4-way & 6-way CBO competition + 2D Grid × 2D Grid join selectivity + `join_order_pricing` integration. | Reuses RockSQL's proven `RangeJoin` spill & parallel-drain architecture verbatim; zero cross-tile polygon replication/deduplication bugs; full CBO utilization of Stage 3A histograms. Spilled mode does $O(B_{\text{blocks}} \times N_{\text{probe}} \log N_{\text{block}})$ work (still dramatically faster than NLJ). | **Selected (User Approved)** |
| **Option B — Grace 2D Spatial Grid Partitioned Spill** | On spill, partition Build and Probe into 2D spatial tiles on disk and join partition-by-partition. | Fewer probe passes on huge uniformly-distributed spills, but polygons straddling tile borders require multi-partition replication + global `(build_id, probe_id)` deduplication, cross-partition `build_matched` merging (`LEFT`/`FULL`/`ANTI`), broadcast partitions for `NULL`/`EMPTY`/mixed-SRID rows, and complex variable-radius routing. High complexity and diverges from `RangeJoin`. | Rejected |
| **Option C — Minimal `INNER`/`LEFT`/`SEMI`/`ANTI` + Heuristic Selectivity** | Block-spill without `FULL`, without mixed equi + spatial CBO competition, and without 2D Grid × 2D Grid join selectivity or `join_order_pricing`. | Smaller initial diff, but underuses Stage 3A's `16×16` histograms, misprices multi-table spatial joins as $O(N \times M)$ NLJ during DP ordering, and misses low-cardinality equi + spatial joins. | Rejected |

---

## 3. Shared Spatial Predicate Metadata Consolidation

Before adding `SPATIAL_JOIN`, consolidate the spatial predicate table duplicated across 3 TUs in Stage 3A:

1. **Move to `src/common/base/index_enums.hpp`** (Tier-1 stdlib-only header, zero upward deps):
   - Move `enum class SpatialPredKind : uint8_t` (currently `src/plan/physical_plan.hpp:621-634`) into `namespace rocksql` in `index_enums.hpp` (keeping `physical_plan.hpp` including `index_enums.hpp`, so all existing callers compile identically).
   - Define `struct SpatialPredSpec`:
     ```cpp
     struct SpatialPredSpec {
       std::string_view func_name;  // lowercase canonical SQL name
       uint8_t arity;               // 2 or 3
       SpatialPredKind fwd_kind;    // kind when primary operand is arg 0
       SpatialPredKind rev_kind;    // kind when primary operand is arg 1
     };
     ```
   - Define `inline constexpr std::array<SpatialPredSpec, 12> kSpatialPredTable`, `LookupSpatialPredSpec(std::string_view func_name, size_t arg_count)`, `FlipSpatialPredKind(SpatialPredKind kind)`, and `SpatialPredSqlName(SpatialPredKind kind)` (for `EXPLAIN` rendering: `"&&"`, `"ST_Intersects"`, `"ST_Contains"`, `"ST_Within"`, `"ST_Covers"`, `"ST_CoveredBy"`, `"ST_Touches"`, `"ST_Crosses"`, `"ST_Overlaps"`, `"ST_Equals"`, `"ST_DWithin"`, `"ST_DWithinSphere"`).
2. **Update existing consumers**:
   - Remove local `SpatialPredSpec` / `kSpatialPredTable` / `LookupSpatialPredSpec` from `src/optimizer/cbo/selectivity_spatial.cpp`, `src/optimizer/physical/physical_spatial_candidates.cpp`, and `src/execution/operators/seq_scan.cpp`; call the shared helpers from `index_enums.hpp`.
   - Forward `CombineSridSummary` in `src/spatial_index/spatial_segment.hpp` to `MergeUniformSrid` from `src/common/types/geometry_types.hpp`.
   - Tighten `require_block_contains_query && sp.box_count == 1u` in `src/storage/scan_predicate.hpp` (Stage 3A final-review hygiene).

---

## 4. Plan IR, GUC, Telemetry & `EXPLAIN` Contract

### 4.1 `PhysicalSpatialJoinNode` (`src/plan/physical_plan.hpp`)

Add `PhysicalPlanKind::SPATIAL_JOIN` and `struct PhysicalSpatialJoinNode : PhysicalPlanNode`:

```cpp
// Native in-memory / block-spillable STR-Tree spatial join physical operator.
//
// Structural invariants (mirroring `PhysicalRangeJoinNode` and `PhysicalHashJoinNode`):
//   - `children[0]` is ALWAYS the Build input; `children[1]` is ALWAYS the Probe input.
//   - `join_type` stores the **flipped physical `JoinType`** whenever logical right
//     is placed on `children[0]` (`output_build_first == false`), applying
//     `FlipOuterJoinType` (`LEFT <-> RIGHT`) identically to `PhysicalHashJoinNode`
//     and `PhysicalRangeJoinNode`. Consequently:
//       * `build_outer = (join_type == JoinType::LEFT || join_type == JoinType::FULL)`
//       * `probe_outer = (join_type == JoinType::RIGHT || join_type == JoinType::FULL)`
//     across `pipeline_builder_joins.cpp`, `cost_model_physical.cpp`,
//     `spatial_join.*`, and `explain.cpp`.
//   - `pred_kind` is canonically oriented as `pred_kind(build_geom, probe_geom)`:
//     e.g., logical `ST_Within(probe, build)` normalizes to `CONTAINS(build, probe)`
//     so `build_geom_expr` is always argument 0 and `probe_geom_expr` is argument 1.
//   - `probe_radius_expr` is non-null strictly when `pred_kind` is `DWITHIN` or
//     `DWITHIN_SPHERE` and evaluates strictly against `children[1]->schema` (Probe).
//   - `SEMI` and `ANTI` pin logical right as Build (`output_build_first == false`,
//     `build_outer == false`, `probe_outer == false`) and emit `children[1]->schema`
//     only.
//   - `residual_condition` (optional) ALWAYS evaluates against logical `left || right`
//     (`build || probe` when `output_build_first`, else `probe || build`).
struct PhysicalSpatialJoinNode : PhysicalPlanNode {
  JoinType join_type = JoinType::INNER;
  SpatialPredKind pred_kind = SpatialPredKind::INTERSECTS;
  std::unique_ptr<PhysicalExpr> build_geom_expr;
  std::unique_ptr<PhysicalExpr> probe_geom_expr;
  std::unique_ptr<PhysicalExpr> probe_radius_expr;
  std::unique_ptr<PhysicalExpr> residual_condition;
  bool output_build_first = true;
  // ... constructor appending `build_child`, `probe_child` to `children` ...
};
```

### 4.2 Exhaustive `PhysicalPlanKind::SPATIAL_JOIN` Touchpoints

All 8 switches over `PhysicalPlanKind` MUST handle `SPATIAL_JOIN`:
1. `src/plan/physical_plan.hpp` (`ForEachPhysicalNodeExpr`): visit `build_geom_expr`, `probe_geom_expr`, `probe_radius_expr`, `residual_condition`.
2. `src/plan/explain.cpp`: format `SpatialJoin [<JoinType>] (...)` and `EXPLAIN (ANALYZE, BUFFERS)` spatial counters.
3. `src/optimizer/physical/physical_planner.cpp`: row-width propagation (`SEMI`/`ANTI` use `children[1]` width; other join types sum `children[0]` + `children[1]`, matching `RANGE_JOIN`).
4. `src/optimizer/cbo/cost_model_physical.cpp`: `ResolvePhysicalColumnSourcesImpl`, `EstimatePhysicalNode`, `PhysicalSubtreeHasParallelSource`.
5. `src/execution/pipeline_builder.cpp`: dispatch `PhysicalPlanKind::SPATIAL_JOIN` to `LowerJoinNode`.
6. `src/execution/pipeline_builder_joins.cpp`: lower `PhysicalSpatialJoinNode` into `SpatialJoinState` + `SpatialJoinBuildSink` (child 0 pipeline) + `SpatialJoinProbeOp` (child 1 pipeline), identical to `RANGE_JOIN`.
7. `src/execution/aqe_safety_gates.cpp`: verify purity & fault-safety of `build_geom_expr`, `probe_geom_expr`, `probe_radius_expr`, `residual_condition` (matching `RANGE_JOIN`).
8. `src/server/plan_cache_manager.cpp`: include `PhysicalPlanKind::SPATIAL_JOIN` in `ComputePhysicalPlanShapeHash` (`join_type`, `pred_kind`, `output_build_first`, `probe_radius_expr != nullptr`, `residual_condition != nullptr`) and include `enable_spatial_join` in `OptimizerConfig` cache fingerprint.

### 4.3 GUC & Optimizer Toggle
- Add `bool enable_spatial_join = true;` to `OptimizerToggles` (`src/optimizer/optimizer_context.hpp`, covered by `operator==` and config hash).
- Register GUC **`spatial.enable_join`** (boolean, default `on`, `GucContext::USERSET`) in `src/server/guc_registry.cpp` right beside `spatial.enable_indexscan`.
- When `spatial.enable_join = off`, `physical_join_lowering.cpp` and `join_order_pricing.cpp` exclude `SPATIAL_JOIN` (falling back to `HashJoin` / `RangeJoin` / `NestedLoopJoin`), enabling direct differential parity testing and user escape hatch.

### 4.4 Telemetry & `EXPLAIN (ANALYZE, BUFFERS)`
- Extend `OperatorTelemetry` (`src/plan/physical_plan.hpp`) with:
  - `uint64_t spatial_prepared_hits = 0;` (reusing existing `spatial_rtree_nodes_visited`, `spatial_bbox_candidates`, `spatial_refine_rejected`).
- Add `PipelineTelemetryTable::AddSpatialJoinStats(const PhysicalPlanNode* node, uint64_t rtree_nodes, uint64_t bbox_candidates, uint64_t refine_rejected, uint64_t prepared_hits)` in `src/execution/pipeline.hpp` & `src/execution/telemetry.cpp` (atomic accumulation across parallel workers).
- In `src/plan/explain.cpp`:
  - Node header:
    - 2-arg predicate: `SpatialJoin [INNER] (ST_Intersects(a.geom, b.geom))` (or `&&` for `BBOX_OVERLAPS`, plus `, residual=...` when `residual_condition != nullptr`).
    - 3-arg predicate: `SpatialJoin [LEFT] (ST_DWithin(a.geom, b.geom, 100.0))`.
  - Analyze stats: when `node.kind == PhysicalPlanKind::SPATIAL_JOIN`, render `(spatial: rtree_nodes=N bbox_candidates=M refine_rejected=R prepared_hits=H)` (plus existing `Memory` and `Spill` annotations emitted automatically by `OperatorMemoryPool` / `SpillStream`!).

---

## 5. Execution Architecture (`src/execution/operators/spatial_join*`)

### 5.1 File Layout & TU Budget
To keep every TU well under 2,500 LOC and match `hash_join_*` / `range_join.cpp`:
- `src/execution/operators/spatial_join.hpp` — `SpatialJoinState`, `SpatialJoinBuildSink`, `SpatialJoinProbeOp` declarations (keeps `join_operators.hpp` at 1,544 LOC instead of bloating it further!).
- `src/execution/operators/spatial_join.cpp` (or split into `spatial_join_build.cpp` + `spatial_join_probe.cpp` if implementation exceeds ~1,400 LOC — builder's call).

### 5.2 `SpatialJoinState` Layout & Memory Governance
Member declaration order enforces deterministic teardown (`tracker` FIRST, `build_spill_file` BEFORE any reader):

- **Memory pools**: `OperatorMemoryPool tracker` (spillable, initialized with `work_mem_bytes`), `OperatorMemoryPool spill_scratch_pool` (unspillable scratch for spill framing). `block_budget_bytes = std::max<uint64_t>(kMinWorkMemBytes / 4, eff_wm / 4)`.
- **Build Tuple Layout**: `build_row_layout` stores `[build_geom (col 0, GEOMETRY), payload_cols (1 .. 1 + build_types.size() - 1)]` in `std::unique_ptr<TupleDataCollection> build_tuples`.
  - Storing the evaluated `build_geom` in col 0 avoids re-evaluating `build_geom_expr` during Refine or spilled block reloads!
- **Resident Spatial Index (tracked in `tracker`)**:
  - `StrTree str_tree;` (flat-array STR-Tree over all non-NULL, non-EMPTY finite build rows in the currently loaded block; `payload_id = local_row_idx`).
  - `std::vector<uint32_t> non_empty_row_ids;` (all `local_row_idx` indexed in `str_tree`, for O(N_block) scan on `+Inf` radius or Euclidean overflow).
  - `std::vector<uint32_t> empty_row_ids;` (all `local_row_idx` in the currently loaded block whose `build_geom` is non-NULL and `is_empty()`, for `ST_Equals(EMPTY, EMPTY)`).
  - `uint64_t tracked_index_bytes = 0;` — exact byte count of `str_tree.EstimatedMemoryBytes()` + vector capacities charged to `tracker` and returned in `ClearIndex()`.
- **Global & Per-Block Fault Parity Summary**:
  - `struct SpatialBuildSummary`:
    ```cpp
    struct SpatialBuildSummary {
      int32_t uniform_srid = 0;          // 0=none/zero-only, >0=uniform, -1=mixed
      bool has_non_null_geom = false;
      bool has_non_geo_srid = false;     // any non-NULL geom has srid != 0 && srid != 4326
      bool has_out_of_geo_bounds = false;// any non-EMPTY geom outside [-180,180]x[-90,90]
    };
    ```
  - `SpatialBuildSummary global_summary;` (accumulated across ALL build rows across all blocks during Build).
  - `SpatialBuildSummary resident_summary;` (summary of the currently loaded block).
- **Match Tracking (for `build_outer = (join_type == JoinType::LEFT || join_type == JoinType::FULL)` under the flipped physical `join_type` convention; `probe_outer = (join_type == JoinType::RIGHT || join_type == JoinType::FULL)`)**:
  - In-memory (`!spilled`): `std::unique_ptr<std::atomic<uint8_t>[]> build_matched` (`build_matched_count` entries, tracked in `tracker`, relaxed atomic stores during parallel probe).
  - Spilled (`spilled`): `std::vector<std::vector<uint8_t>> spilled_build_matched` (1 bit per build row per block, tracked in `tracker`).
- **Spill State**:
  - `SpillStream build_spill_file;`
  - `struct BuildBlockDesc { uint64_t start_offset; uint64_t end_offset; uint64_t row_count; SpatialBuildSummary summary; };`
  - `std::vector<BuildBlockDesc> build_blocks;`

### 5.3 Build Phase (`SpatialJoinBuildSink : PhysicalSink`)

1. **`Consume(const DataChunk& chunk)`**:
   - Check `exec_ctx_->CheckCancelled()`.
   - Evaluate `build_geom_expr` into `geom_vec`.
   - For each row `i` in `chunk`:
     - If `!geom_vec.IsNull(i)`:
       - Call `geometry_codec::ReadHeader(rsg1)` — returns `SQLSTATE 22023` on corrupt `RSG1`.
       - Update `state_->global_summary` and `state_->resident_summary`:
         - `has_non_null_geom = true`
         - `uniform_srid = MergeUniformSrid(uniform_srid, hdr.srid)`
         - If `hdr.srid != 0 && hdr.srid != 4326`: `has_non_geo_srid = true`
         - If `!hdr.is_empty()` and (`hdr.bbox.min_x < -180.0 || hdr.bbox.max_x > 180.0 || hdr.bbox.min_y < -90.0 || hdr.bbox.max_y > 90.0`): `has_out_of_geo_bounds = true`.
   - Append `[geom_vec, chunk columns...]` to `state_->build_tuples` (retaining `NULL` and `EMPTY` rows in `build_tuples` for outer emission and `ST_Equals(EMPTY, EMPTY)`).
   - **Spill trigger**: If `state_->build_tuples->RowCount() > 0 && state_->tracker.CurrentBytes() > state_->block_budget_bytes`, call `state_->FlushResidentBuildBlock()` (writes frame-aligned rows to `build_spill_file`, records `BuildBlockDesc`, sets `spilled = true`, resets `build_tuples` and `resident_summary`).
2. **`Finalize()`**:
   - If `state_->spilled`:
     - If `state_->build_tuples->RowCount() > 0`: flush final block via `FlushResidentBuildBlock()`.
     - If `state_->build_outer`: allocate `spilled_build_matched[b]` bitsets (charging `tracker`).
     - Set `build_finalized = true`, report memory/spill telemetry.
   - If `!state_->spilled`:
     - Call `state_->BuildIndexForResidentTuples()`:
       - Scan `build_tuples` col 0: for each non-NULL row `r`, read 40B header; if `hdr.is_empty()`, append `r` to `empty_row_ids`; else if finite non-inverted `hdr.bbox`, append `StrTreeItem{hdr.bbox, r}` to `items` and `r` to `non_empty_row_ids`.
       - Call `StrTree::Build(std::move(items), /*node_capacity=*/16)`.
       - Charge `str_tree.EstimatedMemoryBytes() + vector bytes` to `tracker`.
       - **Post-build budget guard**: If `!state_->spilled && state_->tracker.CurrentBytes() > eff_wm` and `build_tuples->RowCount() > 1`, clear index and flush as spilled blocks (splitting into `<= block_budget_bytes` blocks) so `StrTree` overhead itself can never cause OOM!
       - If `!state_->spilled && state_->build_outer`: allocate `build_matched` (`std::atomic<uint8_t>[]`), charging `tracker`.
     - Set `build_finalized = true`, report memory telemetry.

### 5.4 Probe Phase (`SpatialJoinProbeOp : PhysicalOperator`)

#### Parallelism & Worker Isolation
- `SupportsParallel()`: `state_ != nullptr && state_->build_finalized && !state_->spilled`.
- `NeedsParallelDrain()`: `state_ != nullptr && state_->build_outer`.
- `CloneForWorker()`: creates a worker-local `SpatialJoinProbeOp` sharing `std::shared_ptr<SpatialJoinState> state_` with `owns_shared_cleanup = false`, cloned `probe_geom_expr` / `probe_radius_expr` / `residual_condition`, fresh `ExpressionExecutor`s, fresh worker-local `geometry_geos::PreparedGeometryLruCache prep_cache_(256)`, and worker-local telemetry counters (`local_nodes_visited_`, `local_bbox_candidates_`, `local_refine_rejected_`, `local_prepared_hits_`) flushed into `PipelineTelemetryTable` on `Close()`.

#### Exact Per-Probe-Row Execution & Parity Algorithm
Given a probe row `p` (either from incoming `DataChunk` in-memory or from compact `probe_buf_` when spilled) and the currently loaded resident Build block (`block_idx`, `summary = spilled ? state_->global_summary : state_->resident_summary`):

1. **Evaluate Probe Geometry & Optional Radius**:
   - Evaluate `probe_geom_expr` -> `probe_rsg1` (or `NULL`).
   - If `probe_radius_expr != nullptr`, evaluate `probe_radius_expr` -> `double radius` (or `NULL`). Support `FLOAT8`, `FLOAT4`, `INT2`/`INT4`/`INT8`, and `NUMERIC` (with overflow/zero-denom guard matching `selectivity_spatial.cpp`).
   - If `probe_geom` is `NULL`, OR (`has_radius && radius_is_null`): spatial predicate is `NULL` -> **0 matches, zero spatial error** (mark probe unmatched).
2. **Header Decode & Empty-Build Short-Circuit**:
   - Decode `p_hdr = geometry_codec::ReadHeader(probe_rsg1)` (`22023` on corrupt `RSG1`).
   - If `!summary.has_non_null_geom`: spatial predicate only ever sees `NULL` build geometries (or 0 build rows) -> **0 matches, zero spatial error**.
3. **Spatial Fault Parity Gate (O(1))**:
   - Compute:
     - `const bool srid_conflict = (summary.uniform_srid == -1 && p_hdr.srid != 0) || (summary.uniform_srid > 0 && p_hdr.srid != 0 && summary.uniform_srid != p_hdr.srid);`
     - `const bool geo_conflict = (pred_kind == DWITHIN_SPHERE) && (!geometry_ops::CheckGeographicOperand(p_hdr).ok() || summary.has_non_geo_srid || summary.has_out_of_geo_bounds);`
     - `const bool radius_nan = has_radius && std::isnan(radius);`
   - **Branch A (`residual_condition_ == nullptr` — pure spatial join)**:
     - If `srid_conflict`: return `Status::Error(SqlState::INVALID_PARAMETER_VALUE, "Operation on mixed SRID geometries")` immediately.
     - If `geo_conflict`: return `CheckGeographicOperand` `22023` error immediately.
     - If `radius_nan`: return `Status::Error(SqlState::INVALID_PARAMETER_VALUE, "ST_DWithin distance cannot be NaN")` immediately.
   - **Branch B (`residual_condition_ != nullptr` AND `srid_conflict || geo_conflict || radius_nan`) — Residual-Aware Parity Fallback**:
     - Do **not** blindly error before testing `residual_condition_` (preserves multi-tenant queries like `ON a.tenant = b.tenant AND ST_Intersects(a.geom, b.geom)` where each tenant has a consistent SRID!).
     - Instead, for this probe row only, scan all rows `r = 0 .. resident_row_count - 1` of the resident build block:
       1. Evaluate `residual_condition_(p, r)`. If `!res.ok()`, return error; if `!res.value()` (`FALSE` or `NULL`), skip `r`.
       2. If `build_geom(r)` is `NULL`, skip `r`.
       3. Evaluate exact spatial Refine `EvalExactSpatial(build_rsg1(r), probe_rsg1, radius)` — raises `22023` if row `r` genuinely conflicts, or emits the match if compatible!
     - Zero performance impact on the 99.99% homogeneous-SRID case (`srid_conflict == false && geo_conflict == false && !radius_nan`).
4. **Fast Paths (after parity gate passes)**:
   - If `has_radius && radius < 0.0`: **0 matches**.
   - If `p_hdr.is_empty()`:
     - If `pred_kind == EQUALS`: candidate list = `state_->empty_row_ids` (exact spatial result is `true`; run `residual_condition_` only).
     - Else: **0 matches**.
   - If `has_radius && std::isinf(radius) && radius > 0.0`:
     - Candidate list = `state_->non_empty_row_ids` (exact spatial result is `true`; run `residual_condition_` only).
5. **STR-Tree Filter + Leaf BBox Prune + Prepared-GEOS Refine**:
   - Build query BBox array `std::array<BBox2D, 2> qboxes`, `size_t box_count`:
     - `DWITHIN`: `ExpandBBoxEuclidean(p_hdr.bbox, radius)`. If `std::nullopt` (extreme overflow), fall back to `state_->non_empty_row_ids`.
     - `DWITHIN_SPHERE`: `box_count = ExpandBBoxSpherical(p_hdr.bbox, radius, &qboxes)`.
     - All other 10 predicates: `qboxes[0] = p_hdr.bbox`, `box_count = 1`.
   - Query `state_->str_tree.QueryBBox(qboxes[b], ..., &local_nodes_visited_)` appending `payload_id` to `cand_build_rows_`.
   - If `box_count == 2` and `cand_build_rows_.size() > 1`: `std::sort` + `std::unique` `cand_build_rows_` to prevent duplicate matches across the antimeridian split.
   - Increment `local_bbox_candidates_ += cand_build_rows_.size()`.
   - For each candidate `build_row_idx` in `cand_build_rows_` (checking `exec_ctx_->CheckCancelled()` every `kCancelCheckStride = 1024`):
     - Read `build_rsg1` from `build_tuples` col 0 (zero-copy `std::string_view`), decode 40B header `b_hdr`.
     - **Leaf BBox Sub-Filter** (zero-GEOS fast rejection):
       - `CONTAINS` / `COVERS`: if `!BBoxContains(b_hdr.bbox, p_hdr.bbox)` -> increment `local_refine_rejected_`, continue.
       - `WITHIN` / `COVERED_BY`: if `!BBoxContains(p_hdr.bbox, b_hdr.bbox)` -> increment `local_refine_rejected_`, continue.
       - `EQUALS`: if `!BBoxEquals(b_hdr.bbox, p_hdr.bbox)` -> increment `local_refine_rejected_`, continue.
     - **Exact Spatial Refine**:
       - `BBOX_OVERLAPS`: already proved true (SRID parity passed, both non-empty, BBoxes overlap) -> **zero GEOS call**!
       - `EQUALS`: `geometry_ops::EvalSpatialPredicate(SpatialRelOp::EQUALS, build_rsg1, probe_rsg1)`.
       - Other 10 predicates (`INTERSECTS`, `CONTAINS`, `WITHIN`, `COVERS`, `COVERED_BY`, `TOUCHES`, `CROSSES`, `OVERLAPS`, `DWITHIN`, `DWITHIN_SPHERE`):
         - If `b_hdr.subtype != GeometrySubtype::POINT && geometry_codec::WkbSlice(build_rsg1).size() >= kPreparedWkbMinBytes` (`128` bytes):
           - `uint64_t cache_key = (static_cast<uint64_t>(current_block_idx_) << 32) | build_row_idx;`
           - Look up / populate `prep_cache_.GetOrPrepare(cache_key, wkb)` (tracking `local_prepared_hits_` on hit).
           - Call `geometry_ops::EvalSpatialPredicate` / `EvalDWithin` / `EvalDWithinSphere` with `PreparedPairView{prep.get(), nullptr}`.
         - Else: call `geometry_ops::Eval*` directly (hits zero-alloc Point-Point fast path or unprepared GEOS).
       - If `!spatial_match`: increment `local_refine_rejected_`, continue.
     - **Residual Evaluation & Emission**:
       - If `residual_condition_ != nullptr`: evaluate in logical `left || right` order; if not `TRUE`, continue.
       - Mark `build_matched` (relaxed atomic store when `!spilled`, bitset set when `spilled`).
       - Emit according to `join_type`:
         - `INNER` / `LEFT` / `RIGHT` / `FULL`: emit combined `(build, probe)` row in `output_build_first` order.
         - `SEMI`: emit probe row once and break candidate loop for this probe row!
         - `ANTI`: mark probe matched and break candidate loop (suppresses unmatched emission).
6. **Unmatched Probe & Unmatched Build Emission**:
   - In-memory (`!spilled`):
     - If `!probe_matched` and (`probe_outer || join_type == ANTI`): emit probe row (NULL-padded build side for `probe_outer`; probe-only for `ANTI`).
     - In `Drain()` when `build_outer`: stream every `r` with `build_matched[r].load(relaxed) == 0` emitting NULL-padded probe side.
   - Spilled (`spilled`):
     - Mirrors `RangeJoinProbeOp::ExecuteSpilled` / `DrainSpilled` verbatim: buffer probe batches up to `block_budget_bytes` in `probe_buf_` (`TupleDataCollection`), maintain `probe_matched_flags_` across all `build_blocks` (`block_idx = 0 .. build_blocks.size() - 1`), load each block via `LoadSpilledBuildBlock(block_idx)` (which rebuilds `StrTree` + `empty_row_ids` and records `resident_summary`), emit `INNER`/`LEFT`/`RIGHT`/`FULL`/`SEMI` matches during block probes, emit unmatched probe rows (`probe_outer || ANTI`) after the last block finishes for the buffered probe batch, and on final `Drain()` reload each block to stream unmatched `build_outer` rows using `spilled_build_matched[block_idx]`.
     - **Note on `SEMI` / `ANTI` in spilled mode**: once `probe_matched_flags_[p] == 1` in an earlier block, skip probing `p` in all subsequent blocks! (Preserves `SEMI` emit-once and `ANTI` suppress-on-match across blocks, while still running the O(1) parity gate on block 0 because `global_summary` covers all blocks!)

---

## 6. Optimizer & CBO Architecture

### 6.1 2D Grid × 2D Grid Spatial Join Selectivity (`src/optimizer/cbo/selectivity_spatial.cpp`)

Extend `TryEstimateSpatialFuncSelectivityT` to recognize **col-vs-col** spatial join predicates (`arg0` resolves to `col_a`, `arg1` resolves to `col_b` with `col_a != col_b`, plus optional constant `radius_expr` for `DWITHIN`/`DWITHIN_SPHERE`):

1. **Null / Empty / Special Radius Fast Paths**:
   - Let $p_A = 1 - \text{null\_frac}_A$, $p_B = 1 - \text{null\_frac}_B$, $\text{non\_null} = p_A \cdot p_B$. If $\text{non\_null} \le 0$, return `0.0`.
   - `clamped_floor = std::min(non_null, std::max(1e-7, 1.0 / std::max(1.0, row_count_a * row_count_b)))` (falls back to `min(non_null, 1e-6)` when table row counts are unavailable).
   - For `DWITHIN`/`DWITHIN_SPHERE`:
     - Non-constant radius (e.g. probe column `b.radius`) or `NaN`: return `SpatialPredicateHeuristic(kind) * non_null`.
     - `radius < 0`: return `clamped_floor`.
     - `radius == +Inf`: return `non_null * non_empty_frac_a * non_empty_frac_b` (clamped to `[clamped_floor, non_null]`).
   - If either column lacks a valid `SpatialColumnStats` grid (`!HasValidSpatialGrid`): return `SpatialPredicateHeuristic(kind) * non_null`.
   - If `ss_a.sampled_non_empty == 0 || ss_b.sampled_non_empty == 0`:
     - For `EQUALS`: return `std::clamp(non_null * empty_frac_a * empty_frac_b, clamped_floor, non_null)`.
     - For all other predicates: return `clamped_floor`.
2. **Global `observed_extent` Disjoint Fast Path**:
   - Expand `ss_a.observed_extent` by `radius` (`ExpandBBoxEuclidean` for `DWITHIN`, `ExpandBBoxSpherical` up to 2 boxes for `DWITHIN_SPHERE`, identity otherwise).
   - If NO expanded box overlaps `ss_b.observed_extent`: return `clamped_floor` (even when `EQUALS` has some `EMPTY` rows, include `non_null * empty_frac_a * empty_frac_b` if both sides have `sampled_empty > 0`!).
3. **Closed-Form Separable 2D Grid Convolution**:
   - Let half-tolerance along each axis be:
     - Euclidean/topological: $\Delta_x = \frac{\text{avg\_w}_A + \text{avg\_w}_B}{2} + r$, $\Delta_y = \frac{\text{avg\_h}_A + \text{avg\_h}_B}{2} + r$ (with `avg_w`/`avg_h` omitted on directional containment predicates where `ShouldApplyMinkowskiExpansion` is false — wait: for a join `A op B`, two random shapes overlap iff their centers are within half-sum of widths $\frac{\bar{w}_A + \bar{w}_B}{2}$; for `CONTAINS(A, B)` / `COVERS(A, B)`, B's center must lie inside A, so effective half-tolerance is $\frac{\max(0.0, \bar{w}_A - \bar{w}_B)}{2}$ clamped below at a small fraction of $\bar{w}_A$ — or simpler and symmetric: use $\Delta_x = \frac{\bar{w}_A + \bar{w}_B}{2} + r$ for overlap/proximity predicates and $\Delta_x = \frac{\max(\bar{w}_A, \bar{w}_B)}{2}$ for containment predicates, then apply `SpatialTopologicalFactor(kind)`!).
     - Spherical (`DWITHIN_SPHERE`): compute mid-latitude $\phi_m$ of overlapping extent; $\Delta_{\text{lat}} = \frac{\bar{h}_A + \bar{h}_B}{2} + \frac{r}{111194.9}$, $\Delta_{\text{lon}} = \frac{\bar{w}_A + \bar{w}_B}{2} + \min\left(180.0, \frac{r}{111194.9 \cdot \max(0.01, \cos\phi_m)}\right)$.
   - For any two 1D cell intervals $[a_0, a_1]$ (width $W_A$) and $[b_0, b_1]$ (width $W_B$) and half-tolerance $\Delta \ge 0$, define the exact analytical probability $P(|X_A - X_B| \le \Delta)$:
     - Using $\Phi(W_A, W_B, s) = W_A W_B - \frac{1}{2}\big[\max(0, W_A - s)^2 - \max(0, -s)^2 - \max(0, W_A - W_B - s)^2 + \max(0, -W_B - s)^2\big]$:
       $$P([a_0, a_1], [b_0, b_1], \Delta) = \frac{\Phi(W_A, W_B, \Delta - (a_0 - b_0)) - \Phi(W_A, W_B, -\Delta - (a_0 - b_0))}{W_A \cdot W_B}$$
       with exact zero-width degenerate handling (`W_A == 0` / `W_B == 0`) and overflow protection via shifted coordinates (`GridEdge`).
     - For `DWITHIN_SPHERE` along longitude, evaluate over shifts $b + \{-360, 0, +360\}$ and clamp $P_x \le 1.0$.
     - **Point-vs-Point ($\Delta_x == 0$ or $\Delta_y == 0$)**: When both sides are pure zero-width points and $r = 0$ (e.g., `ST_Intersects(pt_a, pt_b)` or `ST_Equals(pt_a, pt_b)`), use a small within-cell coincidence probability for overlapping cells (`AxisOverlapFraction(A_i, B_u) * kPointAxisMatchFactor`, where `kPointAxisMatchFactor = 0.01`, yielding `1e-4` within a cell) instead of analytical zero.
   - Precompute stack arrays `double px[16][16]` and `double py[16][16]`, then sum:
     $$\text{grid\_sel} = \sum_{i, u : P_x[i][u] > 0} P_x[i][u] \sum_{j, v : P_y[j][v] > 0} P_y[j][v] \cdot f_A(i, j) \cdot f_B(u, v)$$
     where $f_A(i, j) = \text{cell\_counts}_A[j \cdot nx_A + i] / T_A$ and $f_B(u, v) = \text{cell\_counts}_B[v \cdot nx_B + u] / T_B$.
   - Apply `SpatialTopologicalFactor(kind)`, add `empty_frac_a * empty_frac_b` when `kind == EQUALS`, multiply by `non_null`, and clamp to `[clamped_floor, non_null]`.
   - Because `EstimateJoinStepT` (`selectivity_join_index.cpp:122`) already calls `Traits::EstimateAndConjuncts(residual_conjuncts, combined_sources, sel_cfg)` which invokes `TryEstimateSpatialFuncSelectivity`, **all** logical/physical join cost estimators and join ordering immediately receive exact 2D Grid × 2D Grid cardinalities!

### 6.2 Unified Cost Model (`EstimateSpatialJoinCost`)
Add `CostModel::EstimateSpatialJoinCost` in `src/optimizer/cbo/cost_model.hpp` & `cost_model_logical.cpp`, called identically from `cost_model_physical.cpp`, `physical_join_lowering.cpp`, and `join_order_pricing.cpp`:

- **Build memory estimation**:
  - `est_build_bytes = N_build * (build_row_width + 96.0)` (row tuple + ~40B `StrTreeItem` + ~16B amortized `StrTreeNode` + `TupleDataCollection` framing + optional `build_matched`).
  - `block_budget = max(kMinWorkMemBytes / 4, max(kMinWorkMemBytes, work_mem_bytes) / 4)`.
  - `spilled = (est_build_bytes > block_budget * 1.5)` (conservative threshold accounting for `StrTree` + `TupleDataCollection` combined residency); `est_blocks = spilled ? ceil(est_build_bytes / block_budget) : 1.0`.
- **Startup cost (Build)**:
  - `build_est.total_cost + probe_est.startup_cost`
  - `+ N_build * (params.cpu_tuple_cost + 1.5 * log2(max(2.0, N_build / est_blocks)) * params.cpu_operator_cost)` (STR-Tree sort + pack).
  - If `spilled`: add spill write + reload I/O cost (`est_build_bytes / page_size * seq_page_cost * 2.0`).
- **Run cost (Probe + Refine)**:
  - Estimate BBox candidate fan-out per probe row: `avg_cands = max(1.0, (out_rows / max(1.0, N_probe)) / max(0.15, SpatialTopologicalFactor(pred_kind)))` (bounded by `N_build`).
  - `refine_op_cost`: `1.5 * params.cpu_operator_cost` for `BBOX_OVERLAPS`, `6.0 * params.cpu_operator_cost` for topological / `DWITHIN` (prepared GEOS amortized), `10.0 * params.cpu_operator_cost` for `DWITHIN_SPHERE`.
  - `probe_work = N_probe * est_blocks * (log2(max(2.0, N_build / est_blocks)) * 2.0 * params.cpu_operator_cost + (avg_cands / est_blocks) * refine_op_cost)` + `out_rows * params.cpu_tuple_cost` (+ unmatched outer build scan cost when `build_outer`).
  - If `!build_outer && !spilled && probe_parallel_eligible && max_parallel_workers > 1`: divide `probe_work` by parallel speedup factor (same formula as `EstimateRangeJoinCost`!).
- **Comparison against `NestedLoopJoin` & `HashJoin`**:
  - On typical spatial joins ($N_{\text{build}} \ge 16$, $N_{\text{probe}} \ge 16$), $O((N_b + N_p)\log N_b + K)$ easily beats $O(N_b \times N_p)$ `NLJ`.
  - On tiny tables (e.g., 2 × 2 rows), `NLJ` avoids STR-Tree build overhead and wins naturally.
  - On mixed equi + spatial joins (`a.id = b.id AND ST_Intersects(a.g, b.g)`), high-cardinality equi-keys give `HashJoin` ~1 candidate/probe (so `HashJoin` wins), while low-cardinality equi-keys (`a.region = b.region AND ST_Intersects(a.g, b.g)`) penalize `HashJoin` on bucket-chain scanning so `SpatialJoin` wins cleanly!

### 6.3 Join Ordering (`src/optimizer/cbo/join_hypergraph.cpp` & `join_order_pricing.cpp`)
- **Typmod-Safe Reorderability Exemption in `join_hypergraph.cpp` (User Approved — Option 2a)**:
  - Keep `src/optimizer/analysis/expr_properties.cpp` completely unchanged so Filter Pushdown, Projection Pushdown, AQE, and PAX ZoneMap fault-isolation invariants remain untouched.
  - Strictly inside `src/optimizer/cbo/join_hypergraph.cpp` (when evaluating `edge.predicates` for an `INNER` join edge), add a focused helper `IsProvablyFaultFreeSpatialJoinPred(const BoundExpr* pred)` that exempts a spatial conjunct from setting `edge.has_unsafe_expr = true` **if and only if**:
    1. `pred` is a `BoundScalarFuncExpr` matching `LookupSpatialPredSpec(name, arg_count)` with `kind != SpatialPredKind::DWITHIN_SPHERE` (spherical functions can still raise `22023` on out-of-range coordinates even under typmod `4326`).
    2. Both geometry arguments (`arg0`, `arg1`) are themselves free of `ExprHasVolatileOrSubquery` and `MayRaiseRuntimeError`, and their `LogicalType` carries **identical non-zero typmod SRIDs** (`arg0->type.GeometrySrid() > 0 && arg0->type.GeometrySrid() == arg1->type.GeometrySrid()` — guaranteed uniform on every row by Stage 1A write/cast typmod enforcement).
    3. For `SpatialPredKind::DWITHIN`: `arg2` (radius) is a `BoundConstantExpr` whose value is either `NULL` or a numeric/float constant converting to a non-`NaN` `double` (finite or `±Inf`; `NaN` raises `22023`).
  - Bare untyped `GEOMETRY` columns (`srid == 0`), mismatched/unconstrained typmods, `ST_DWithinSphere`, variable-radius `ST_DWithin`, and outer/semi/anti edges stay strictly fault-pinned (`is_pinned_atomic == true`) with zero `22023` fault-ordering regressions.
- **Spatial Edge Pricing in `join_order_pricing.cpp`**:
  - In `join_order_pricing.cpp`'s non-equi pricing path (around line 959), when `ctx.config.toggles.enable_spatial_join` is true and the join edge's predicates contain an extractable spatial join conjunct (`TryExtractSpatialJoinSpec`):
    - Price `CostModel::EstimateSpatialJoinCost` (choosing the legal minimum-cost orientation) alongside `NLJ` / `INLJ` and take the minimum cost.
    - Together with the typmod-safe exemption above, multi-table spatial joins over standard typmod schemas (e.g., `GEOMETRY(Point, 4326)` × `GEOMETRY(Polygon, 4326)` × `GEOMETRY(Polygon, 4326)`) both price accurately and reorder freely under DPhyp!

### 6.4 Physical Join Lowering (`src/optimizer/physical/physical_join_lowering.cpp`)
- Add `TryExtractSpatialJoinSpec(join_type, left_slots, right_slots, all_conjuncts, ...)`:
  - Scans `all_conjuncts` for scalar function calls matching `LookupSpatialPredSpec(name, arg_count)` (with `GEOMETRY` arg0/arg1 after unwrapping identity geometry casts).
  - Requires `arg0` references strictly `left_slots` (and non-empty) and `arg1` references strictly `right_slots` (and non-empty), OR vice versa! Rejects expressions referencing both sides in one geometry operand or containing subqueries / volatile functions.
  - For 3-arg `DWITHIN`/`DWITHIN_SPHERE`: requires `arg2` (radius) to be non-volatile, subquery-free, and reference **at most one side** (`CONST`, `LEFT_ONLY`, or `RIGHT_ONLY`).
    - `SEMI` / `ANTI` pin logical right as Build (`output_build_first = false`): reject if `arg2` is `RIGHT_ONLY`.
    - `INNER` / `LEFT` / `RIGHT` / `FULL`: `LEFT_ONLY` pins left as Probe (right as Build); `RIGHT_ONLY` pins right as Probe (left as Build); `CONST` allows either orientation!
  - If multiple spatial conjuncts exist in the same `ON` clause, pick the single primary conjunct with lowest estimated selectivity (preferring non-`BBOX_OVERLAPS` or smallest heuristic/2D-grid selectivity on ties), and keep ALL other conjuncts (equi-keys, other spatial predicates, non-spatial predicates) in `residual_condition`.
- **Candidate Competition in `LowerJoinNode`**:
  - Pure non-equi joins (`logical_left_keys.empty()`): compete 4-way `{NLJ, RANGE, SPATIAL, INLJ}` on effective cost.
  - Equi + residual joins (`!logical_left_keys.empty()`): compete 6-way `{HASH, MERGE, RANGE, SPATIAL, INLJ, NLJ}` on effective cost.
  - Note on `HashJoin` + spatial residual: `HashJoin` remains the winner whenever equi-keys are selective (`avg_bucket_chain` small); when equi-keys are very broad (e.g., `a.country = b.country` with `NDV=5` and 10K rows per country), `HashJoin`'s probe chain cost exceeds `SpatialJoin`'s $O(\log N)$ STR-Tree cost and `SpatialJoin` wins!
    - **Builder note**: verify `EstimateHashJoinStepCost` accounts for non-equi spatial residual cost proportional to equi-matched pairs (`equi_pairs_probed * spatial_refine_cost`), mirroring how `RANGE_JOIN` already charges `hash_band_collision_extra` at `physical_join_lowering.cpp:1520-1601`!

---

## 7. What Is Left to the Builder

1. **Exact TU Decomposition**: Whether `spatial_join.cpp` stays a single file (`~1,200–1,400` LOC) or splits into `spatial_join_build.cpp` + `spatial_join_probe.cpp` + `spatial_join_internal.hpp` (keeping every file cleanly under 2,500 LOC).
2. **Exact Constant Tuning**: `kDefaultSpatialJoinNodeCapacity = 16`, `kPreparedCacheCapacity = 256`, `kPreparedWkbMinBytes = 128`, `kCancelCheckStride = 1024`, and `EstimateSpatialJoinCost` CPU multipliers — tune and calibrate against unit & integration tests so small joins stay on `NLJ`, selective spatial joins pick `SpatialJoin`, and high-cardinality equi + spatial joins stay on `HashJoin`.
3. **`HashJoin` Spatial-Residual Collision Costing Detail**: Exact formula for charging `HashJoin` on equi-matched candidate rows that must evaluate a spatial residual in `physical_join_lowering.cpp` (analogous to `hash_band_collision_extra`), verified by unit tests in `spatial_optimizer_test.cpp`.
4. **Test Decomposition & Coverage**:
   - Unit tests for `SpatialPredSpec` consolidation, 2D Grid × 2D Grid join selectivity (`SelectivitySpatialTest`), `SpatialJoin` CBO costing & 4-way/6-way lowering & `join_order_pricing` (`SpatialOptimizerTest`), and `EXPLAIN` / `plan_cache` / `aqe_safety_gates`.
   - Comprehensive end-to-end integration test suite (`tests/integration/spatial_join_integration_test.cpp`):
     - All 12 spatial predicates + all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) differential parity against `SET spatial.enable_join = off` (`NestedLoopJoin`).
     - Parallel multi-worker execution (`SET max_parallel_workers = 4`) + `PreparedGeometryLruCache` hit telemetry (`EXPLAIN ANALYZE` `prepared_hits > 0`) on point-in-polygon joins.
     - Forced low `work_mem` out-of-core block spill across all 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`) verifying exact parity + zero memory leak + `.spill` cleanup.
     - Strict fault & edge-case parity: mixed SRID (`22023`), multi-tenant per-tenant SRID with `residual_condition` (no false error!), invalid spherical coordinates/SRID (`22023`), `NaN` / negative / `+Inf` / `NULL` / probe-column radii, `ST_Equals(EMPTY, EMPTY)`, antimeridian `ST_DWithinSphere`, `TOAST` polygons, mixed equi + spatial CBO crossover, multi-table 3-way typmod-typed spatial join DPhyp reordering (`GEOMETRY(Point, 4326)` × `GEOMETRY(Polygon, 4326)` × `GEOMETRY(Polygon, 4326)`), and fault-pinning verification for bare `GEOMETRY` / `ST_DWithinSphere`.
     - Cooperative cancellation & memory-limit / spill tests under `RootMemoryPool`.
