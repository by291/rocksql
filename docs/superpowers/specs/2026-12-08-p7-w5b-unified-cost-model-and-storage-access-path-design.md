# Phase 7 Wave 5b Design Spec: Unified `CostModel`, Shared `LogicalProperties` Cardinality & Dual-Format HTAP `StorageAccessPath`

- **Date**: 2026-12-08
- **Status**: Completed (2026-12-08)
- **Parent Roadmap**: [2026-12-06-architecture-clean-slate-htap-roadmap.md](2026-12-06-architecture-clean-slate-htap-roadmap.md)
- **Targets**: `R5` (part 2 — unified logical/physical `CostModel` & zero post-hoc `estimated_rows` patching), `R12` (part 1 — `StorageFormat` & `StorageAccessPath` HTAP extensibility seam)
- **Predecessor**: [Wave 5a](2026-12-08-p7-w5a-optimizer-infra-value-domain-expr-properties-design.md) (`Completed`, `0e93631`)
- **Successor**: Wave 5c (Unified Property-Enforced Physical Optimizer & Logical IR Physical-Hint Removal)

---

## 1. Intent & Architectural Scope

Wave 5a unified rewrite convergence, `ValueDomain`, `ExprProperties`, and `ankerl::unordered_dense` across `src/optimizer/`. Wave 5b now cleans up the **cardinality, selectivity, and cost-modeling layer** and establishes a **restrained, concrete HTAP storage access-path abstraction** before Wave 5c unifies the physical search engines:

1. **Single Cardinality Source of Truth (`LogicalProperties`) & Zero Post-Hoc Patching**:
   - Today, `PhysicalOptimizer::Optimize` pre-warms a `LogicalPropertyDeriver` once over the logical tree, yet `planner_detail::AnnotateNodeCost` (`src/optimizer/physical_planner.cpp:89`) ignores it completely and calls `CostModel::EstimatePhysicalNode(*node, lctx.opt_ctx)` (`src/optimizer/cost_model_physical.cpp`, 1,738 LOC), which recomputes every operator's cardinality from scratch across 18 operator families.
   - Because `EstimatePhysicalNode` lacks `known_empty`, `max_one_row`, `unique_keys`, and `functional_dependencies`, `physical_optimizer.cpp` resorts to **5 post-hoc `estimated_rows` patch blocks** (`L1714–1717`, `L1742–1747`, `L1766–1768`, `L2175–2201`) that overwrite `estimated_rows` *after* `AnnotateNodeCost` has already computed `estimated_cost` from the wrong row count, while `physical_ordered_agg.cpp:691–693` patches `limit_node->estimated_cost` post-hoc and `physical_optimizer.cpp:1286–1295` assigns INLJ inner `estimated_rows`/`estimated_cost` inline.
   - Meanwhile, `RangeJoin` cost is copy-pasted with formula drift between `cost_model_physical.cpp:1167–1231` and `physical_join_lowering.cpp:1122–1172` (the latter omits `WidthFactor` and parallel probe Amdahl speedup), `PartitionedTopN` cost is duplicated between `cost_model_logical.cpp:832–845` and `cost_model_physical.cpp:801–815`, `EstimateLimitRowsLocal` in `logical_properties.cpp:741–757` duplicates `cost_detail::EstimateLimitRows`, and `cost_model_physical.cpp` repeats 3 manual join-cardinality blocks (`HASH_JOIN`, `MERGE_JOIN`, `RANGE_JOIN`).
2. **Retire `EstimateLegacyRangeFraction` & Dead Overloads**:
   - `EstimateLegacyRangeFraction` (`src/optimizer/selectivity_scalar.cpp:455–530`) only handles `histogram_bounds.size() < 2` and fails for `TEXT`, `BYTEA`, `UUID`, `JSONB`, and >53-bit `INT8`/`NUMERIC` via `NumericLikeToDouble`. Synthesizing a zero-allocation 2-bound `std::array<Value, 2>{*cs.min_val, *cs.max_val}` into `HistCdf(std::span<const Value>, ...)` + the existing closed-endpoint floor unifies all 13 ordered SQL types cleanly (keeping a 5-line `0.09`/`0.3` fallback when `min_val`/`max_val` are absent or inverted).
   - Retire the 0-caller overload `CostModel::EstimatePhysicalNode(const PhysicalPlanNode&, const CatalogView&)`.
3. **Restrained Dual-Format HTAP `StorageAccessPath` + `StorageFormat` Seam (Zero Speculative Execution Bloat)**:
   - RockSQL currently executes only `StorageFormat::ROW_ROCKSDB` (no columnar storage engine or scan operator exists yet).
   - Today's row-store cost path is encumbered by a 9-argument boolean soup (`EstimateIndexScanCost(rows, no_extra_lookup, range_count, params, is_pk_point_get, table_width, index_width, is_pk_range, max_parallel_workers)`) repeated across `index_selection.cpp`, `cost_model_logical.cpp`, `cost_model_physical.cpp`, and `physical_optimizer.cpp`, and hardcodes full-table row width everywhere.
   - Wave 5b introduces a concrete `StorageAccessPath` descriptor in `src/planner/plan_types.hpp` (`rocksql_physical_plan`) and a unified `CostModel::EstimateAccessPathCost(const StorageAccessPath&, const CostParameters&, uint32_t max_parallel_workers)` that **immediately cleans up today's `ROW_ROCKSDB` scan costing** (100% bit-identical math & EXPLAIN output for `ROW_ROCKSDB`) while providing a minimal, YAGNI-compliant `StorageFormat::COLUMNAR_PAX` seam on `StorageFormat` (`storage_access.hpp`), `TableCatalogEntry` (`catalog_types.hpp` + `catalog.proto` tag 18 defaulting to `0`), and `CostParameters` (pure struct fields, zero dead SQL syntax or unused GUCs).

---

## 2. Goals, Non-Goals & Layer Boundaries

### Goals
1. Thread `const LogicalProperties* logical_props = nullptr` into `planner_detail::AnnotateNodeCost` and `CostModel::EstimatePhysicalNode`, and unconditionally pre-warm `lower_opt_ctx.logical_props->Derive(logical)` in `PhysicalOptimizer::Optimize` so every lowered physical node gets O(1) cached `LogicalProperties` before computing `estimated_cost`.
2. Eliminate **all** direct `->estimated_{rows,cost,startup_cost,row_width_bytes} =` writes outside `src/optimizer/physical_planner.cpp` (deleting all 5 post-hoc `estimated_rows` patch blocks in `physical_optimizer.cpp`, moving the `Index-Only MIN/MAX` zero-row residual limit cost guard into `EstimatePhysicalNode(LIMIT)`, and routing INLJ inner per-probe annotation through `planner_detail::AnnotateInljInnerScanCost`), plus eliminate redundant double `AnnotateNodeCost` on `AGGREGATE`/`DISTINCT`.
3. Deduplicate shared operator cost/cardinality helpers:
   - `CostModel::EstimateRangeJoinCost(...)` with orientation-agnostic `bool build_is_outer` and `bool* out_spilled = nullptr` (single source of truth for `cost_model_physical.cpp` and `physical_join_lowering.cpp`).
   - `CostModel::EstimatePartitionedTopNCost(...)` with `row_width_bytes` and `work_mem_bytes` (single source of truth for `cost_model_logical.cpp` and `cost_model_physical.cpp`).
   - Unify `EstimateLimitRowsLocal` (`logical_properties.cpp`) with `cost_detail::EstimateLimitRows` (`cost_model_internal.hpp`).
   - Collapse `cost_model_physical.cpp`'s 3 hand-written join-cardinality blocks (`HASH_JOIN`, `MERGE_JOIN`, `RANGE_JOIN`) into shared `EstimatePhysicalEquiKeysSelectivity` + `EstimatePhysicalJoinRowsFromSelectivity(jt, l_rows, r_rows, total_sel, semi_uses_right)` for `logical_props == nullptr`, and clamp `EstimateLogicalPlan(JOIN)` to `0.0` rows on `lp.known_empty`.
4. Retire `EstimateLegacyRangeFraction` (`src/optimizer/selectivity_scalar.cpp`) in favor of zero-allocation 2-bound `std::span<const Value>` `HistCdf` (all 13 ordered types including `JSONB`, plus `enc_min > enc_max` and `enc_min == enc_max` guards) and delete the 0-caller `CostModel::EstimatePhysicalNode(PhysicalPlanNode, CatalogView)` overload.
5. Introduce `StorageFormat::COLUMNAR_PAX` (`storage/storage_access.hpp`), `TableCatalogEntry::storage_format` (`catalog_types.hpp` including hand-written `operator==` + `catalog.proto` tag 18 + `catalog_codec.cpp`), `AccessPathKind` + `StorageAccessPath` + `EstimateProjectedColumnsWidthBytes` (`planner/plan_types.hpp` / `planner/physical_plan.cpp`), `CostParameters::{columnar_scan_row_cost, columnar_rowgroup_overhead_cost}`, and `CostModel::{EstimateAccessPathCost, BuildSeqScanAccessPath, BuildIndexScanAccessPath}` (`cost_model.hpp` / `cost_model_logical.cpp`), wiring `index_selection.cpp`, `cost_model_logical.cpp`, `cost_model_physical.cpp`, `physical_planner.cpp`, and both `SEQ_SCAN` branches of `explain.cpp`.
6. Add **Rule `2y`** to `scripts/check_layer_deps.py` enforcing Wave 5b invariants.

### Non-Goals (Strictly Deferred to Wave 5c or Future Columnar Storage Phase)
- **No Wave 5c physical-search unification**: Do NOT delete `LogicalIndexScan` / `LogicalMultiIndexScan` / `LogicalIndexNestedLoopJoin`, do NOT strip `prefer_pk_order` / `order_hint` / `order_hint_credit` from `LogicalPlanNode`, and do NOT remove `ResolvePhysicalColumnSources` / `PhysicalCteStatsMap`.
- **No fake columnar execution or DDL/GUC bloat**: Do NOT implement stub columnar storage operators, fake `CREATE TABLE ... USING columnar` SQL syntax, or unimplemented columnar GUCs.
- **Zero `ROW_ROCKSDB` default cost or EXPLAIN drift**: Existing `EstimateSeqScanCost`, `EstimateIndexScanCost`, `EstimateInljCost`, and `ROW_ROCKSDB` EXPLAIN formatting remain 100% bit-identical.
- **Zero changes to `src/execution/`, `src/txn/`, `src/binder/`, `src/parser/`, `src/ddl/`, `src/server/`** (only `src/storage/storage_access.hpp`, `src/catalog/{catalog_types.hpp,catalog_codec.cpp,proto/catalog.proto}`, `src/planner/{plan_types.hpp,physical_plan.cpp,explain.cpp}`, `src/optimizer/*`, `scripts/check_layer_deps.py`, and `tests/`).

---

## 3. Detailed Design

### 3.1 Shared `LogicalProperties` Cardinality & Unified `AnnotateNodeCost`

#### A. `EstimatePhysicalNode` & `AnnotateNodeCost` API
In `src/optimizer/cost_model.hpp`:
```cpp
// Estimates `(rows, total_cost, startup_cost)` for a physical plan node.
// When `logical_props != nullptr`, consumes `logical_props->estimated_rows`
// (which already reflects `known_empty`, `max_one_row`, strict `unique_keys`,
// FDs, and extended statistics) directly as the operator's output cardinality
// BEFORE computing `total_cost` and `startup_cost`, ensuring cost and row
// counts never diverge. When `logical_props == nullptr` (e.g., synthesized
// `PhysicalSortNode` enforcers or standalone test nodes), falls back to
// physical-only row estimation.
[[nodiscard]] static CostEstimate EstimatePhysicalNode(
    const PhysicalPlanNode& node, const OptimizerContext& ctx,
    const LogicalProperties* logical_props = nullptr);
```
- Delete the 0-caller convenience overload `EstimatePhysicalNode(const PhysicalPlanNode&, const CatalogView&)`.
- In `src/optimizer/physical_lowering_helpers.hpp` & `src/optimizer/physical_planner.cpp`:
  ```cpp
  void AnnotateNodeCost(PhysicalPlanNode* node, const LowerContext& lctx,
                        const LogicalProperties* logical_props = nullptr);

  // Annotates an INLJ inner `PhysicalIndexScanNode` with its per-probe row and
  // single-threaded seek cost (`max_parallel_workers = 1`), keeping
  // `physical_planner.cpp` the sole writer of `PhysicalPlanNode::estimated_*`.
  void AnnotateInljInnerScanCost(PhysicalIndexScanNode* inner_scan,
                                 double per_probe_rows,
                                 const LowerContext& lctx);

  [[nodiscard]] inline const LogicalProperties* LookupLogicalProps(
      const LogicalPlanNode& logical, const LowerContext& lctx) {
    return (lctx.opt_ctx.logical_props != nullptr)
               ? &lctx.opt_ctx.logical_props->Derive(logical)
               : nullptr;
  }
  ```
- **Unconditional Pre-Warming (`src/optimizer/physical_optimizer.cpp:2215–2220`)**:
  Always execute `(void)lower_opt_ctx.logical_props->Derive(logical);` in `PhysicalOptimizer::Optimize` even when the caller supplied a non-null `ctx.logical_props`! This is an O(1) cache hit if already pre-warmed and prevents CTE / `RecursiveUnion` cache-miss corruption when a caller attaches a fresh, un-warmed `LogicalPropertyDeriver`.

#### B. Exact Passing Discipline Across All Lowering Sites
Every `AnnotateNodeCost` call site across `physical_optimizer.cpp`, `physical_join_lowering.cpp`, and `physical_ordered_agg.cpp` follows these exact rules:
1. **`physical_optimizer.cpp`**:
   - `LowerIndexScanLeaf`:
     - `scan_node` (`L235`) -> `LookupLogicalProps(scan, lctx)`
     - `filter_node` (`L254`) -> `LookupLogicalProps(*enclosing_filter, lctx)`
   - `LowerGetLeaf`:
     - `seq_node` (`L275`) -> `LookupLogicalProps(get, lctx)`
     - `filter_node` (`L297`) -> `LookupLogicalProps(*enclosing_filter, lctx)`
     - `cand_node` (`L395`) -> `enclosing_filter == nullptr ? LookupLogicalProps(get, lctx) : (base_cand->residual_predicate == nullptr ? LookupLogicalProps(*enclosing_filter, lctx) : nullptr)` (when a residual filter remains above `cand_node`, `cand_node`'s pre-residual scan rows are strictly `>=` filter output rows)
     - `res_filter` (`L413`) -> `LookupLogicalProps(*enclosing_filter, lctx)`
   - `LogicalDependentJoin` As-Of lowering:
     - Intermediate synthesized nodes (`L1044`, `L1062`, `L1087`) -> `nullptr`
     - Final lowered `AsOfJoin` / output nodes (`L1106`, `L1154`) -> `LookupLogicalProps(dj, lctx)`
   - `LogicalIndexNestedLoopJoin`:
     - Inner scan (`L1286–1295`) -> `AnnotateInljInnerScanCost(inner_phys.get(), per_probe_rows, lctx)` (passes `max_parallel_workers = 1u` via `BuildIndexScanAccessPath` + `EstimateAccessPathCost`)
   - `LogicalWindow` synthesized `sort_node` (`L1444`) -> `nullptr`
   - `LogicalLimit`:
     - Ordered-limit path (`L1702` `strip_proj` -> `LookupLogicalProps(*strip_proj, lctx)`; `L1713` `lim_node` -> `LookupLogicalProps(logical, lctx)`)
     - Fused `TopN` path (`L1741` `topn_node` -> `LookupLogicalProps(logical, lctx)`; `L1765` hoisted `strip_proj` -> `LookupLogicalProps(logical, lctx)` since stripping hidden sort columns is a 1:1 row-preserving projection)
   - `LogicalAggregate` (`L1350–1360`) and `LogicalDistinct` (`L1792–1802`):
     - Return `OptimizeAggregateNode(...)` / `OptimizeDistinctNode(...)` directly instead of falling through to `L2169`, eliminating redundant double `AnnotateNodeCost` calls!
   - Main `LowerLogicalNode` tail (`L2169`) -> `LookupLogicalProps(logical, lctx)`.
2. **`physical_join_lowering.cpp`**:
   - Synthesized `PhysicalSortNode` enforcers (`L121`, etc.) -> `nullptr`.
   - Final lowered join nodes (`BuildPhysicalRangeJoinNode` at `L396`, `HashJoin`/`MergeJoin`/`AsOfJoin`/`NestedLoopJoin` at `L605`, `L1263`, `L1285`, `L1348`) -> `LookupLogicalProps(join, lctx)`.
3. **`physical_ordered_agg.cpp`**:
   - Synthesized intermediates (`Index-Only MIN/MAX` inner `scan_node` `L657`, `filter_node` `L677`, `limit_node` `L686`; `Sort` enforcers `L1026`, `L1265`) -> `nullptr`.
   - Final lowered `Aggregate` / `Distinct` nodes (`L710`, `L774`, `L895`, `L1010`, `L1031`, `L1055`, `L1145`, `L1245`, `L1269`) -> `LookupLogicalProps(agg/dist, lctx)`.
4. **Delete ALL Post-Hoc Patch Blocks**:
   - Delete `physical_optimizer.cpp:1714–1717`, `1742–1747`, `1766–1768`, `2175–2201`, and `physical_ordered_agg.cpp:688–693`.

#### C. `EstimatePhysicalNode` Operator Costing with `logical_props`
Inside `CostModel::EstimatePhysicalNode(node, ctx, logical_props)`:
- **`SEQ_SCAN`**:
  - `rows = (logical_props != nullptr) ? logical_props->estimated_rows : (scan.table ? EstimateSeqScanRows(*scan.table, catalog) : kDefaultTableRows)`.
  - Build `StorageAccessPath` via `BuildSeqScanAccessPath(*scan.table, scan.projected_col_indices, rows, tbl_stats)` and price via `EstimateAccessPathCost(path, params, ctx.config.max_parallel_workers)`.
- **`INDEX_SCAN`**:
  - Compute `est_rows`:
    - When `logical_props != nullptr`:
      ```cpp
      double est_rows =
          logical_props->known_empty ? 0.0 : logical_props->estimated_rows;
      if (scan.spec.AllPointLookups()) {
        est_rows =
            std::min(est_rows, static_cast<double>(scan.spec.ranges.size()));
      }
      ```
      *(Clamping by `spec.ranges.size()` on `AllPointLookups()` prevents 100x row inflation on un-analyzed PK/Unique point lookups where `LogicalFilter` over an un-analyzed table keeps default `100.0` rows!)*
    - When `logical_props == nullptr`: keep existing `EstimateIndexSpecSelectivity` + `AllPointLookups()` clamp (preserving `logical_properties_test.cpp:780,796` for standalone NULL-bound `PhysicalIndexScanNode`).
  - Build `StorageAccessPath` via `BuildIndexScanAccessPath(*scan.table, scan.spec, est_rows, tbl_stats, scan.preserve_order)` and price via `EstimateAccessPathCost(path, params, ctx.config.max_parallel_workers)`.
- **Other Leaf Scans (`VIRTUAL_SCAN`, `MULTI_INDEX_SCAN`, `VALUES`, `TABLE_FUNC`, `CTE_SCAN`, `WORK_TABLE_SCAN`)**:
  - Use `logical_props->estimated_rows` when `logical_props != nullptr` (retaining physical fallback when `nullptr`).
- **`FILTER`**:
  - When `logical_props != nullptr`: `out_rows = logical_props->estimated_rows` (skips `ResolvePhysicalColumnSources` + `EstimateSelectivity`!).
  - Cost formula matches existing `cost_model_{logical,physical}.cpp`: `ch.estimated_cost + ch.estimated_rows * 0.1` (startup = `ch.estimated_startup_cost`).
- **`HASH_JOIN` / `MERGE_JOIN` / `RANGE_JOIN` / `ASOF_JOIN` / `NESTED_LOOP_JOIN` / `DEPENDENT_JOIN` / `INDEX_NESTED_LOOP_JOIN`**:
  - When `logical_props != nullptr`: `out_rows = logical_props->estimated_rows` directly!
  - When `logical_props == nullptr`: collapse the 3 duplicated join-cardinality blocks (`HASH_JOIN`, `MERGE_JOIN`, `RANGE_JOIN`) into two shared private helpers in `cost_model_physical.cpp`:
    - `EstimatePhysicalEquiKeysSelectivity(left_keys, right_keys, left_srcs, right_srcs, left_rows, right_rows, sel_cfg)`
    - `EstimatePhysicalJoinRowsFromSelectivity(JoinType jt, double l_rows, double r_rows, double total_sel, bool semi_uses_right)` — explicitly respecting `semi_uses_right = true` for `HASH_JOIN`/`RANGE_JOIN` (`children[0]=Build, children[1]=Probe`) vs `semi_uses_right = false` for `MERGE_JOIN` (`children[0]=Left, children[1]=Right`).
  - `RANGE_JOIN` calls the new unified `CostModel::EstimateRangeJoinCost(...)`.
- **`HASH_AGG` / `STREAM_AGG` / `DISTINCT` / `SORTED_DISTINCT`**:
  - When `logical_props != nullptr`: `out_rows = logical_props->estimated_rows` directly BEFORE calling `EstimateHashAggCost` / `EstimateStreamAggCost` / `EstimateDistinctCost` / `EstimateSortedDistinctCost` (automatically honoring `known_empty`, `max_one_row`, strict `unique_keys`, `ROLLUP`/`GROUPING SETS`, and FD-based NDV!).
- **`LIMIT`**:
  1. Always compute `CostEstimate est = cost_detail::EstimateLimitCost(ch_est, lim.limit.get(), lim.offset.get());` (preserving exact `LIMIT $1` and `offset_frac` startup semantics).
  2. If `logical_props != nullptr`, set `est.rows = logical_props->estimated_rows;`.
  3. Zero-row residual filter guard (absorbs `physical_ordered_agg.cpp:691–693` cleanly):
     ```cpp
     const bool known_empty =
         (logical_props != nullptr && logical_props->known_empty);
     const auto const_limit = ExtractConstLimitValue(lim.limit.get());
     if (!known_empty && (!const_limit.has_value() || *const_limit > 0) &&
         ch.kind == PhysicalPlanKind::FILTER && ch_est.rows <= 0.0 &&
         !ch.children.empty() && ch.children[0] != nullptr &&
         ch.children[0]->estimated_rows > 0.0) {
       est.cost = ch_est.cost;
       est.startup_cost = std::min(est.startup_cost, est.cost);
     }
     ```
     *(For `WHERE FALSE LIMIT 1`, `known_empty == true` so the guard does NOT fire; for `Index-Only MIN/MAX`, `logical_props == nullptr` and `const_limit == 1` so it reproduces `physical_ordered_agg.cpp:691–693` identically!)*
- **`TOP_N`**:
  - Price via `EstimateTopNHeapCost(ch_est, heap_k, ...)`; when `logical_props != nullptr`, set `est.rows = logical_props->estimated_rows`.
- **`PARTITIONED_TOP_N`**:
  - Call the new unified `CostModel::EstimatePartitionedTopNCost(...)` using `out_rows = (logical_props != nullptr) ? logical_props->estimated_rows : fallback`.
- **`UNION` / `SET_OP` / `RECURSIVE_UNION`**:
  - When `logical_props != nullptr`: `out_rows = logical_props->estimated_rows` directly before computing set-op/union operator cost.

#### D. Align `EstimateLogicalPlan` & Shared Cost Primitives
1. **Unify `EstimateLimitRows`**:
   - Declare `double EstimateLimitRows(double child_rows, const BoundExpr* limit_expr, const BoundExpr* offset_expr)` in `src/optimizer/cost_model_internal.hpp` (defined once in `cost_model_logical.cpp`) and delete the verbatim duplicate `EstimateLimitRowsLocal` in `src/optimizer/logical_properties.cpp:741–757`.
2. **Align `EstimateLogicalPlan(JOIN)` with `LogicalPropertyDeriver`**:
   - In `cost_model_logical.cpp:947–951`, when `deriver.Derive(node).known_empty` is `true`, clamp `est.rows = 0.0` (do NOT clamp on `max_one_row` alone so un-analyzed table behavior matches `LogicalProperties::JOIN`).
3. **Add `CostModel::EstimateRangeJoinCost`**:
   ```cpp
   [[nodiscard]] static CostEstimate EstimateRangeJoinCost(
       bool build_is_outer, RangeJoinMode mode, const CostEstimate& build_est,
       const CostEstimate& probe_est, double out_rows, double equi_sel,
       const CostParameters& params = kDefaultCostParameters,
       double build_width_bytes = 64.0, double probe_width_bytes = 64.0,
       uint64_t work_mem_bytes = 0, uint32_t max_parallel_workers = 1,
       bool probe_parallel_eligible = false, bool* out_spilled = nullptr);
   ```
   - Orientation-agnostic `bool build_is_outer`:
     - In `physical_join_lowering.cpp`: pass `rj_build_outer = (join.join_type == JoinType::FULL) || (join.join_type == JoinType::LEFT && rj_build_left) || (join.join_type == JoinType::RIGHT && !rj_build_left)` and `&rj_spilled`.
     - In `cost_model_physical.cpp`: pass `build_is_outer = (rj.join_type == JoinType::LEFT || rj.join_type == JoinType::FULL)`.
   - Uses `WidthFactor(build_width_bytes, params)`, `WidthFactor(probe_width_bytes, params)`, and parallel probe Amdahl speedup when `probe_parallel_eligible && !spilled && !build_is_outer` in BOTH callers, permanently eliminating the drift!
4. **Add `CostModel::EstimatePartitionedTopNCost`**:
   ```cpp
   [[nodiscard]] static CostEstimate EstimatePartitionedTopNCost(
       const CostEstimate& child_est, double out_rows,
       int64_t limit_per_partition, double row_width_bytes = 64.0,
       uint64_t work_mem_bytes = 0,
       const CostParameters& params = kDefaultCostParameters) noexcept;
   ```
   - Single canonical implementation in `cost_model_logical.cpp` (preserving `mem_bytes = out_rows * (row_width_bytes + 64.0)` and `EstimateSortCost` spill fallback), called by both `cost_model_logical.cpp` and `cost_model_physical.cpp`.

---

### 3.2 Retire `EstimateLegacyRangeFraction` (`src/optimizer/selectivity_scalar.cpp`)

In `src/optimizer/selectivity_scalar.cpp`:
- **Delete** `EstimateLegacyRangeFraction` (`L455–530`) completely.
- Change `HistCdf` (`L590`) from `const std::vector<Value>& bounds` to `std::span<const Value> bounds` and extract a small local helper `EstimateHistogramRangeFraction(std::span<const Value> bounds, const ColumnStats& cs, ...)` encapsulating `HistCdf` + the closed-endpoint floor (`L786–816`).
- In `EstimateColumnRangeSelectivity` (`L785–828`):
  1. When `cs.histogram_bounds.size() >= 2`: call `EstimateHistogramRangeFraction(cs.histogram_bounds, ...)` -> `hist_sel = rem_mass * frac`.
  2. When `cs.histogram_bounds.size() < 2`:
     - Check `cs.min_val.has_value() && cs.max_val.has_value() && !cs.min_val->IsNull() && !cs.max_val->IsNull() && cs.min_val->Type() == col_type && cs.max_val->Type() == col_type`.
     - If valid, compute `enc_min = EncodeCanonicalAsc(*cs.min_val)` and `enc_max = EncodeCanonicalAsc(*cs.max_val)`:
       - `enc_min > enc_max` (corrupt/inverted manual stats): fall back to `rem_mass * (low.has_value() && high.has_value() ? 0.09 : 0.3)` (never pass unsorted bounds to binary-search `HistCdf`).
       - `enc_min == enc_max` (single-value column): check directly whether `enc_min` satisfies `[enc_lo, enc_hi]` (respecting `low_inc`/`high_inc`) -> `hist_sel = satisfied ? rem_mass : 0.0`.
       - `enc_min < enc_max`: pass stack-allocated `std::array<Value, 2>{*cs.min_val, *cs.max_val}` into `EstimateHistogramRangeFraction` -> `hist_sel = rem_mass * frac` (zero heap allocation, exact support for all 13 ordered SQL types including `TEXT`, `BYTEA`, `UUID`, `JSONB`, `INT8`, `NUMERIC`, and finite monotonic `FLOAT8 -Inf/+Inf`).
     - Otherwise (missing `min_val` or `max_val`): `hist_sel = rem_mass * (low.has_value() && high.has_value() ? 0.09 : 0.3)`.

---

### 3.3 Dual-Format HTAP `StorageFormat` & `StorageAccessPath` Abstraction

#### A. Storage Format Enum & Catalog Persistence (Minimal, Zero-Bloat Seam)
1. **`src/storage/storage_access.hpp`**:
   ```cpp
   enum class StorageFormat : uint8_t {
     ROW_ROCKSDB = 0,
     COLUMNAR_PAX = 1,
   };
   ```
2. **`src/catalog/catalog_types.hpp`** (`TableCatalogEntry`):
   - Include `"storage/storage_access.hpp"` (verified compliant with Rules `2e`/`2f` and `rocksql_catalog -> rocksql_txn -> rocksql_storage`).
   - Add `StorageFormat storage_format = StorageFormat::ROW_ROCKSDB;` to `TableCatalogEntry`.
   - Update hand-written `TableCatalogEntry::operator==` (`L455–469`) to compare `storage_format == o.storage_format`!
3. **`src/catalog/proto/catalog.proto`** (`TableCatalogEntryPb`):
   - Add `uint32 storage_format = 18;` (proto3 default `0` = `StorageFormat::ROW_ROCKSDB`, 100% backward-compatible with all existing persisted tables).
4. **`src/catalog/catalog_codec.cpp`**:
   - Serialize `doc.set_storage_format(static_cast<uint32_t>(entry.storage_format));`.
   - Deserialize validating `doc.storage_format() <= static_cast<uint32_t>(StorageFormat::COLUMNAR_PAX)` (returning `INTERNAL_ERROR` on unknown enum values, defaulting cleanly to `ROW_ROCKSDB` when tag 18 is omitted).

#### B. `StorageAccessPath` & `EstimateProjectedColumnsWidthBytes` (`src/planner/plan_types.hpp` / `physical_plan.cpp`)
Lives in `rocksql_physical_plan` (verified compliant with Rule `2v`/`2w` and 0 SCCs):
```cpp
// Classifies the physical table/index access strategy evaluated by `CostModel`
// and lowered into scan nodes, decoupling storage-engine assumptions from
// generic cost formulas.
enum class AccessPathKind : uint8_t {
  ROW_SEQ_SCAN = 0,             // Full clustered row-store table scan (`cf_data`)
  PK_POINT_GET = 1,             // Clustered PK point lookup (`Transaction::Get` / `MultiGet`)
  PK_RANGE_SCAN = 2,            // Clustered PK contiguous range scan (`cf_data`)
  SECONDARY_INDEX_COVERING = 3, // Index-only secondary scan (`cf_index`, no base lookup)
  SECONDARY_INDEX_LOOKUP = 4,   // Secondary scan (`cf_index`) + PK row lookup (`cf_data`)
  COLUMNAR_SCAN = 5,            // Projected-column scan over columnar/PAX row groups
};

// Format-agnostic scan access-path descriptor replacing scattered boolean flags
// (`is_pk_point_get`, `is_pk_range`, `no_extra_lookup`) and hardcoded full-row
// width assumptions across `CostModel`, `IndexSelection`, and `PhysicalOptimizer`.
struct StorageAccessPath {
  StorageFormat format = StorageFormat::ROW_ROCKSDB;
  AccessPathKind kind = AccessPathKind::ROW_SEQ_SCAN;

  double estimated_scan_rows = 1.0;
  size_t range_count = 1;

  // Full row width in bytes (used for row-store `cf_data` reads & base lookups).
  double table_row_width_bytes = 64.0;
  // Effective width read per row by this path:
  //   - `ROW_SEQ_SCAN` / `PK_*`: `table_row_width_bytes`
  //   - `SECONDARY_INDEX_*`: index key entry width
  //   - `COLUMNAR_SCAN`: projected columns width ONLY (no 24B row header!)
  double access_width_bytes = 64.0;

  // Fraction of row groups pruned by columnar min/max zone maps (`[0.0, 1.0)`).
  double zone_map_skip_ratio = 0.0;
  bool preserves_order = false;
  bool supports_parallel = true;
};

// Estimates average byte width of ONLY `projected_col_indices` (omitting the
// row-store 24B `kTupleHeaderOverheadBytes`), floored at 4.0B for 0-column
// `COUNT(*)` scans. Used by columnar/PAX access paths so I/O scales linearly
// with projected columns rather than full table width.
[[nodiscard]] double EstimateProjectedColumnsWidthBytes(
    const TableCatalogEntry& table,
    const std::vector<uint32_t>& projected_col_indices,
    const std::optional<TableStats>& tbl_stats) noexcept;
```
- **EXPLAIN Stability (`src/planner/explain.cpp:592–614`)**:
  - For `StorageFormat::ROW_ROCKSDB`: EXPLAIN output is **100% unchanged**.
  - For `StorageFormat::COLUMNAR_PAX`: append ` [columnar]` in **both** `PhysicalPlanKind::SEQ_SCAN` `fmt::format` branches (with and without `rf_probes`).

#### C. Unified `CostModel::EstimateAccessPathCost` & `CostParameters`
1. **`src/optimizer/optimizer_context.hpp` (`CostParameters`)**:
   - Add two pure cost-model fields (no new SQL GUCs yet):
     ```cpp
     // Columnar/PAX scan coefficients (used when `StorageAccessPath::kind ==
     // AccessPathKind::COLUMNAR_SCAN`; inactive for `ROW_ROCKSDB`).
     double columnar_scan_row_cost = 0.25;
     double columnar_rowgroup_overhead_cost = 0.5;
     ```
2. **`src/optimizer/cost_model.hpp` & `src/optimizer/cost_model_logical.cpp`**:
   - Builder helpers + unified cost entrypoint:
     ```cpp
     [[nodiscard]] static StorageAccessPath BuildSeqScanAccessPath(
         const TableCatalogEntry& table,
         const std::vector<uint32_t>& projected_col_indices, double scan_rows,
         const std::optional<TableStats>& tbl_stats,
         bool supports_parallel = true, double zone_map_skip_ratio = 0.0);

     [[nodiscard]] static StorageAccessPath BuildIndexScanAccessPath(
         const TableCatalogEntry& table, const IndexScanSpec& spec,
         double scan_rows, const std::optional<TableStats>& tbl_stats,
         bool preserve_order = false,
         std::optional<bool> is_covering_override = std::nullopt);
     [[nodiscard]] static StorageAccessPath BuildIndexScanAccessPath(
         const TableCatalogEntry& table, const PhysicalIndexScanSpec& spec,
         double scan_rows, const std::optional<TableStats>& tbl_stats,
         bool preserve_order = false,
         std::optional<bool> is_covering_override = std::nullopt);

     // Unified access-path cost model for row-store (`ROW_ROCKSDB`) and
     // columnar/PAX (`COLUMNAR_PAX`) scan paths. Returns `{scan_rows, total_cost,
     // startup_cost}`.
     [[nodiscard]] static CostEstimate EstimateAccessPathCost(
         const StorageAccessPath& path,
         const CostParameters& params = kDefaultCostParameters,
         uint32_t max_parallel_workers = 1);
     ```
   - **`BuildIndexScanAccessPath` Covering & Parallelism Rules**:
     - `const bool is_covering = is_covering_override.value_or(spec.is_covering);` (so `index_selection.cpp::FinalizeCandidateEval` passes `eval->no_extra_lookup` before `PruneColumnsInPlan` populates `spec.is_covering`!).
     - `path.supports_parallel = !preserve_order && !(spec.AllPointLookups() && spec.ranges.size() < kMinParallelIndexPointKeys);`
     - Maps cleanly to `PK_POINT_GET`, `PK_RANGE_SCAN`, `SECONDARY_INDEX_COVERING`, or `SECONDARY_INDEX_LOOKUP`.
   - **Exact Bit-Identical Formulas for `ROW_ROCKSDB` in `EstimateAccessPathCost`**:
     - `ROW_SEQ_SCAN`: exact same math as `EstimateSeqScanCost` (Amdahl speedup when `path.supports_parallel && max_parallel_workers > 1`), `startup_cost = 0.0`.
     - `PK_POINT_GET`: `rows * params.point_get_cost * WidthFactor(path.table_row_width_bytes, params) + rc * params.point_get_cost` — **NO** Amdahl parallel speedup (bit-identical to `cost_model_logical.cpp:409–413`), `startup_cost = min(rc * params.point_get_cost, total)`.
     - `PK_RANGE_SCAN`: `rows * params.seq_page_cost * WidthFactor(path.table_row_width_bytes, params) + rc * params.index_seek_cost`, with Amdahl speedup when `path.supports_parallel && max_parallel_workers > 1`, `startup_cost = min(rc * params.index_seek_cost, total)`.
     - `SECONDARY_INDEX_COVERING`: `rows * params.index_covering_row_cost * WidthFactor(path.access_width_bytes, params) + rc * params.index_seek_cost`, with Amdahl speedup when `path.supports_parallel && max_parallel_workers > 1`, `startup_cost = min(rc * params.index_seek_cost, total)`.
     - `SECONDARY_INDEX_LOOKUP`: `rows * params.random_page_cost * WidthFactor(path.table_row_width_bytes, params) + rc * params.index_seek_cost` (**MUST** use `table_row_width_bytes`, NOT `access_width_bytes`!), with Amdahl speedup when `path.supports_parallel && max_parallel_workers > 1`, `startup_cost = min(rc * params.index_seek_cost, total)`.
     - `EstimateSeqScanCost` and `EstimateIndexScanCost` forward directly to `EstimateAccessPathCost`, preserving 100% bit-identical `EXPECT_DOUBLE_EQ` values for all existing tests and callers.
   - **`COLUMNAR_SCAN` Formula (Linear Projected-Column Scaling, No 64B Cliff)**:
     - `const double effective_rows = std::max(0.0, path.estimated_scan_rows) * std::clamp(1.0 - path.zone_map_skip_ratio, 0.0, 1.0);`
     - `const double width_ratio = std::max(4.0, path.access_width_bytes) / std::max(1.0, params.baseline_row_width_bytes);`
     - `double scan_cost = effective_rows * params.columnar_scan_row_cost * width_ratio;`
     - Apply Amdahl parallel speedup (`EffectiveParallelDop(effective_rows, max_parallel_workers, params)`) when `path.supports_parallel && max_parallel_workers > 1`.
     - `const double total_cost = scan_cost + params.columnar_rowgroup_overhead_cost;`
     - `const double startup_cost = std::min(params.columnar_rowgroup_overhead_cost, total_cost);`
   - **Wiring in Callers**:
     - `cost_model_logical.cpp` (`GET`, `INDEX_SCAN`), `cost_model_physical.cpp` (`SEQ_SCAN`, `INDEX_SCAN`), `index_selection.cpp` (`FinalizeCandidateEval`, `SelectIndexesInSubtree`), and `physical_planner.cpp` (`AnnotateInljInnerScanCost` with `max_parallel_workers = 1u`) all route through `BuildSeqScanAccessPath` / `BuildIndexScanAccessPath` + `EstimateAccessPathCost`.

---

### 3.4 Compile-Firewall & Cost-Model Hygiene Rule `2y` (`scripts/check_layer_deps.py`)

Add **Rule `2y`** to `scripts/check_layer_deps.py`:
1. **Zero retired legacy range/limit duplicates**: zero non-comment occurrences of `EstimateLegacyRangeFraction` or `EstimateLimitRowsLocal` across `src/optimizer/`.
2. **Exclusive physical cost annotation (`physical_planner.cpp` only)**: zero non-comment assignments matching `->estimated_(?:rows|cost|startup_cost|row_width_bytes)\s*=` in `{"optimizer/physical_optimizer.cpp", "optimizer/physical_join_lowering.cpp", "optimizer/physical_ordered_agg.cpp"}` (scoping strictly to the 3 physical lowering TUs avoids false positives on `LogicalProperties::estimated_rows` in `logical_properties.cpp` or `TableFuncEstimate` in `selectivity_join_index.cpp`).
3. **`StorageFormat` & `StorageAccessPath` single-definition & firewall check**: `StorageFormat` stays defined strictly in `storage/storage_access.hpp`, `StorageAccessPath` stays defined strictly in `planner/plan_types.hpp`, and Rule `2v` continues to verify `planner/plan_types.hpp` has zero upward leaks.

---

## 4. Verification Plan

1. **New & Updated Unit Tests**:
   - **Cardinality / Cost Parity (`tests/unit/logical_properties_test.cpp` & `tests/unit/cost_model_fk_test.cpp`)**:
     - Verify `known_empty` `DISTINCT`, `HASH_AGG`, `STREAM_AGG`, `SET_OP`, `LIMIT`, and fused `TopN` produce consistent `estimated_rows == 0.0` AND proportional `estimated_cost` computed directly inside `AnnotateNodeCost` (zero post-hoc mutation).
     - Verify `DISTINCT` over a strict PK/UNIQUE key uses exact child `estimated_rows` during `EstimateDistinctCost` (not `0.7x`).
     - Verify `CostModel::EstimateRangeJoinCost` matches `PhysicalRangeJoinNode`'s annotated cost identically across both `LEFT`/`RIGHT` orientations and `out_spilled`.
     - Verify `CostModel::EstimatePartitionedTopNCost` matches logical & physical `PartitionedTopN` identically (including spill-to-sort threshold).
   - **Unified Range Selectivity (`tests/unit/stats_cost_test.cpp`)**:
     - Verify `min_val`/`max_val`-only `ColumnStats` (empty `histogram_bounds`) produces accurate non-fallback range selectivity for `TEXT`, `BYTEA`, `UUID`, `JSONB`, `INT4`, `INT8`, `DATE`, `min == max` degenerate stats, and inverted `min > max` fallback, while missing `min_val`/`max_val` keeps `0.09`/`0.3`.
   - **Dual-Format HTAP `StorageFormat` & `StorageAccessPath` (`tests/unit/stats_cost_test.cpp` & `tests/unit/catalog_test.cpp`)**:
     - Protobuf round-trip of `TableCatalogEntry::storage_format` (`ROW_ROCKSDB` default + `COLUMNAR_PAX` + legacy payload without tag 18 defaulting cleanly to `ROW_ROCKSDB`, validated via `TableCatalogEntry::operator==`).
     - `EstimateAccessPathCost` bit-identical parity with `EstimateSeqScanCost` / `EstimateIndexScanCost` for all `ROW_ROCKSDB` access kinds (`ROW_SEQ_SCAN`, `PK_POINT_GET`, `PK_RANGE_SCAN`, `SECONDARY_INDEX_COVERING`, `SECONDARY_INDEX_LOOKUP`).
     - `COLUMNAR_PAX` scan costing scales linearly with projected column width (`EstimateProjectedColumnsWidthBytes`: projecting 1 `INT4` column of a 10-column table costs strictly less than projecting all 10 columns even when total width `< 64B`, and beats `ROW_ROCKSDB` `SeqScan`), respects `zone_map_skip_ratio`, and formats `[columnar]` in both `SEQ_SCAN` branches of `EXPLAIN` while `ROW_ROCKSDB` EXPLAIN remains 100% unchanged.
2. **4 Sequential Final Verification Gates**:
   - **Gate 1**: `python3 scripts/check_layer_deps.py` (Rules `2a`–`2y` PASS, 0 SCCs).
   - **Gate 2**: `cmake --build --preset default -j8` (`0` warnings) + `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS) + `ctest --preset default -L e2e --output-on-failure` (100% PASS).
   - **Gate 3**: `cmake --build --preset asan-ubsan -j8` (`0` warnings) + `ctest --preset asan-ubsan -L "frontend_opt|engine_unit" --output-on-failure -j4` (0 ASan/UBSan errors, 0 leaks).
   - **Gate 4**: `cmake --build --preset tsan -j8` (`0` warnings) + `ctest --preset tsan -L "frontend_opt|execution" --output-on-failure -j4` (0 data races).

---

## 5. Verification Summary

- **Commits**: `bf1ef19` (retire `EstimateLegacyRangeFraction`, `EstimateLimitRowsLocal`, dead physical overload), `5d5ea9f` (`StorageFormat`, `TableCatalogEntry::storage_format` Protobuf tag 18, `StorageAccessPath`, `EstimateProjectedColumnsWidthBytes`, `EstimateAccessPathCost`, `[columnar]` EXPLAIN), `41aa663` (unified `EstimateRangeJoinCost`, `EstimatePartitionedTopNCost`, shared physical join selectivity/cardinality helpers, `EstimateLogicalPlan(JOIN)` `known_empty` clamp), `67912dc` (`LogicalProperties`-driven `EstimatePhysicalNode`/`AnnotateNodeCost`/`AnnotateInljInnerScanCost`, zero post-hoc `estimated_*` patching, unconditional root `Derive(logical)` pre-warming), `1a07894` (Rule `2y` in `scripts/check_layer_deps.py`), `32944f6` (whole-branch review fixes: projected INLJ inner width, pre-pruning columnar seq needed columns, tightened Rule `2y` regexes).
- **Whole-Branch Adversarial Review**: 0 Critical, 2 Important + 1 Minor — all 3 resolved in `32944f6` prior to running final verification gates.
- **Gate 1 (`check_layer_deps.py`)**: Rules `2a`–`2y` PASS, 0 module SCCs (173 headers, 200 TUs).
- **Gate 2 (`default`)**: `0` warnings; `905/905` non-E2E tests PASS (100%); `1/1` (`e2e_pytest`) E2E suite PASS (100%).
- **Gate 3 (`asan-ubsan`)**: `0` warnings; `266/266` `frontend_opt|engine_unit` tests PASS (0 ASan/UBSan errors, 0 leaks).
- **Gate 4 (`tsan`)**: `0` warnings; `148/148` `frontend_opt|execution` tests PASS (0 data races).
