# Phase 4.3b: FK-PK Cardinality & Storage / Memory / Parallel-Aware Cost Model Design

> **Parent Roadmap**: [Optimizer v2 Roadmap & Refactoring](2026-12-03-optimizer-v2-roadmap-and-refactoring.md) (Phase 4.3b — resolves B4-b and completes Section 2.3 Statistics & Cardinality Estimation)
> **Dependencies**: Phase 4.1a (`OptimizerContext` / `CostParameters`), Phase 4.1b (`LogicalProperties`), Phase 4.3a (`ColumnStatSource::{scan_instance_id, table_id, col_id}` & multi-column `ndistinct`)
> **Status**: Hardened via independent `pro` Builder Check (all 8 Must-Fix + 5 Nice-to-Have invariants incorporated)

---

## 1. Problem Statement & Goals

Phase 4.1–4.3a established `OptimizerContext`, memoized `LogicalProperties`, semantic constraint rewrites, and multi-column extended statistics (`ndistinct`, `dependencies`, `mcv`). Four major gaps remain in RockSQL's cardinality and cost model before Phase 4.4's `PhysicalOptimizer` and **DPhyp** hypergraph join search can reliably rank competing physical plans:

1. **Foreign-Key Referential-Integrity Join Cardinality Blindness**:
   - `EstimateEquiJoinPairSelectivity` multiplies per-column selectivities independently (`prod (1 - nf) / max(ndv_L, ndv_R)`).
   - For a **composite foreign key** `(c1, c2) REFERENCES parent(k1, k2)`, independent multiplication squares the denominator (`1 / (ndv1 * ndv2)`), underestimating join cardinality by `10x–100x` whenever `parent.row_count << ndv1 * ndv2`.
   - For single-column or composite FKs over a skewed/partially covered child or filtered/fanned-out parent, catalog referential integrity provides an exact anchor: every non-NULL child row matches at most one base parent row, yielding `sel = prod(1 - null_frac(fk_i)) / N_parent`.
2. **Row-Width & RocksDB LSM Storage Blindness**:
   - `ColumnStats` lacks `avg_width` (PostgreSQL `stawidth`), so `CostModel` prices a 20-byte narrow OLTP row identically to a 4 KiB wide `TEXT`/`JSONB` row.
   - `SeqScan` vs covering secondary `IndexScan` vs non-covering secondary `IndexScan` vs RocksDB single-key PK `Point-Get` (Bloom-filtered `Get()` vs iterator seek) do not reflect tuple width or LSM access semantics.
3. **`work_mem` Spill Cliffs & Parallel DOP/`Combine` Blindness**:
   - `OptimizerConfig::work_mem_bytes` and `OptimizerConfig::max_parallel_workers` are plumbed into `OptimizerContext`, yet `CostModel` ignores both:
     - Oversized `HashJoin` build tables, `HashAgg`, `Distinct`, `Sort`, and `TopN` that spill via `TupleDataCollection` are priced identically to in-memory runs, failing to flip build side to a narrower input or shift toward pre-sorted `MergeJoin` / `INLJ` / index-ordered scans when `work_mem` is tight.
     - Parallelizable pipelines matching `Pipeline::CanParallelizePipeline()` are priced identically to sequential execution regardless of `max_parallel_workers_per_gather`, missing Amdahl speedup, `parallel_setup_cost`, and `CombineWorkerSinks` merge overhead.
4. **Hardcoded `TABLE_FUNC` & `SET_OP` Cardinalities**:
   - `LogicalTableFunc` / `PhysicalTableFuncNode` unconditionally estimate `10.0` rows even for constant `generate_series(1, 100000)` or `unnest(ARRAY[...])`, and `ResolvePhysicalColumnSourcesImpl(TABLE_FUNC)` returns empty stats.
   - `LogicalSetOp` / `PhysicalSetOpNode` (`INTERSECT [ALL]`, `EXCEPT [ALL]`) unconditionally apply `0.5x`, ignoring available column and multi-column `ndistinct` overlap statistics.

### Design Goals & Non-Goals
- **Goals**:
  - **Zero Baseline Drift on Narrow In-Memory Sequential OLTP Plans**: Existing `CostModel` low-level scalar helpers keep backward-compatible default parameters (`row_width_bytes = baseline_row_width_bytes`, `work_mem_bytes = 0` / in-memory, `max_parallel_workers = 1`), preserving bit-identical baseline assertions in `OptimizerContextRewriteLoopTest`, `StatsCostTest`, and `AggJoinSpillTest`.
  - **Logical / Physical Estimation Parity**: Every cardinality and cost rule (FK-PK, width/LSM, spill cliff, build-side orientation, DOP/`Combine`, `TABLE_FUNC`, `SET_OP`, `LIMIT(SORT)` -> `TopN`) is shared across `LogicalPropertyDeriver`, `CostModel::EstimateLogicalPlan`, `join_order.cpp`, `index_selection.cpp`, `physical_planner.cpp`, and `CostModel::EstimatePhysicalNode`.
  - **Strict MVCC, RYOW & 3VL Soundness**: FK-PK enforces `fk.created_commit_ts <= snapshot_read_ts`, excludes `IS NOT DISTINCT FROM` (`null_safe == true`), excludes lossy narrowing casts, and isolates scan instances (`left_scan_id != right_scan_id`, both non-zero).
  - **Zero New External Dependencies** (`vcpkg.json` unchanged) and **Zero Compiler Warnings** (`-Wall -Wextra -Wpedantic`).
- **Non-Goals**:
  - No new physical execution operators (`StreamAgg`, `Index-Only MIN/MAX` belong to Phase 4.4a).
  - No `DPhyp` or `(subset, interesting_order)` DP rewrite (belongs to Phase 4.4b).
  - No runtime AQE feedback loop (belongs to Phase 4.5b).

---

## 2. Detailed Component Design

### 2.1 FK-PK Referential-Integrity Join Cardinality Estimation

#### Shared Entry Point & Plumbing (`src/optimizer/selectivity_estimator.{hpp,cpp}`)
```cpp
struct EquiJoinPairSpec {
  const ColumnStatSource* left_src = nullptr;
  const ColumnStatSource* right_src = nullptr;
  bool null_safe = false;  // true for `IS NOT DISTINCT FROM` (excluded from FK-PK)
};

[[nodiscard]] double EstimateEquiJoinPairsSelectivity(
    const std::vector<EquiJoinPairSpec>& pairs,
    double left_rows,
    double right_rows,
    const Catalog* catalog = nullptr,
    uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max());
```
- **Unified Call Sites**:
  1. `EstimateJoinStepT` (`LogicalJoin`, DP `join_order.cpp`, `PhysicalNestedLoopJoinNode`, `LowerJoinNode`) collects all equi-join pairs `(l_src, r_src, null_safe)` into `std::vector<EquiJoinPairSpec>` and calls `EstimateEquiJoinPairsSelectivity(...)`, while batching all non-equijoin conjuncts into `EstimateAndConjunctsSelectivityT`.
  2. `CostModel::EstimatePhysicalNode(HASH_JOIN)` populates `EquiJoinPairSpec{b_src, p_src, hj.null_safe_keys[i]}` and calls `EstimateEquiJoinPairsSelectivity(pairs, b_est.rows, p_est.rows, catalog, ctx.snapshot_read_ts)`.
  3. `CostModel::EstimatePhysicalNode(MERGE_JOIN)` populates `EquiJoinPairSpec{l_src, r_src, /*null_safe=*/false}` and calls `EstimateEquiJoinPairsSelectivity(pairs, l_est.rows, r_est.rows, catalog, ctx.snapshot_read_ts)`.
- **Lossless FK Cast Guard**:
  - Helper `UnwrapLosslessJoinColRef(const BoundExpr* expr)`: accepts direct `BoundColumnRefExpr` or lossless widening casts (`INT4 -> INT8`, identity casts). Rejects lossy narrowing casts (e.g., `INT8 -> INT4`, `TIMESTAMP -> DATE`) from FK-PK matching (still evaluated as regular join expressions).
- **Catalog Lookup Memoization**:
  - Inside `EstimateEquiJoinPairsSelectivity`, memoize `table_id -> std::shared_ptr<const TableCatalogEntry>` in a small stack-local map so multi-column / multi-FK joins look up each child table at most once via RYOW-aware `Catalog::GetTableById(table_id)`. Obtain `parent_tbl_stats` directly from `parent_src->table_stats` (zero lock, zero copy!) before falling back to `catalog->GetTableStats`.

#### Matching & Cardinality Algorithm
1. **Pinned-Constant Fast-Path & Contradiction Check (Always First)**:
   - Track `std::vector<bool> consumed(pairs.size(), false)`.
   - For every pair `i` where BOTH `left_src->pinned_constant` and `right_src->pinned_constant` are set:
     - Evaluate exact pinned equality (`1.0` if equal, `0.0` if contradictory).
     - If `0.0`, return `0.0` immediately (contradictory constants like `o.cust_id = 1 AND c.id = 2` NEVER get overridden by FK-PK).
     - Mark `consumed[i] = true` (prevents composite FKs whose prefix column was pushed to BOTH sides via EC from applying base `1 / N_parent` instead of the filtered subdomain!).
2. **FK-PK Group Detection** (when `catalog != nullptr`):
   - Strictly exclude any pair with `consumed[i] == true` OR `pairs[i].null_safe == true` (`IS NOT DISTINCT FROM` matches multiple NULL parent rows under PG `NULLS DISTINCT` UNIQUE keys, violating FK-PK's `<= 1` guarantee!).
   - Require both sides of each candidate pair to carry valid non-zero scan instances (`scan_instance_id != 0 && table_id != 0`) with `left_scan_id != right_scan_id` (cleanly supports self-FKs like `emp e JOIN emp m ON e.mgr_id = m.id`).
   - Group unconsumed non-null-safe pairs by directed `(child_scan_id, child_table_id, parent_scan_id, parent_table_id)` across both orientations (`left -> right` and `right -> left`).
   - For each directed group, look up `child_table = catalog->GetTableById(child_table_id)` and find the best matching `ForeignKeyConstraintDef fk`:
     - **MVCC Visibility Guard**: `fk.created_commit_ts <= snapshot_read_ts`, `fk.ref_table_id == parent_table_id`, `!fk.col_ids.empty()`, `fk.col_ids.size() == fk.ref_col_ids.size()`.
     - **Full Unconsumed Coverage**: every `(fk.col_ids[k], fk.ref_col_ids[k])` must match an unconsumed non-null-safe pair in this group.
     - **Parent Base Cardinality**: obtain `parent_tbl_stats` from matched `parent_src->table_stats` (or `catalog->GetTableStats(parent_table_id)`). If absent, skip FK-PK override. If `parent_tbl_stats->row_count == 0`, return `0.0` immediately (`sel = 0.0`). Otherwise `n_parent = static_cast<double>(parent_tbl_stats->row_count)`.
     - **Child `MATCH SIMPLE` Non-NULL Probability**:
       `child_non_null = prod_{k} (c_src->pinned_constant.has_value() ? 1.0 : (c_src->col_stats.has_value() ? (1.0 - clamp(c_src->col_stats->null_frac, 0.0, 1.0)) : 1.0))`
     - **FK-PK Selectivity**: `sel_fk = std::clamp(child_non_null / n_parent, 0.0, 1.0)`.
       - Unfiltered parent (`R_parent == N_parent`): `R_child * N_parent * (child_non_null / N_parent) == R_child * child_non_null` (exact for both `FK -> PK` and `FK -> UNIQUE`!).
       - Filtered parent (`R_parent < N_parent`): `R_child * child_non_null * (R_parent / N_parent)` (exact proportional retention).
       - Fanned-out parent (`R_parent > N_parent`, e.g., parent already joined with a 1:N table): `R_child * child_non_null * (R_parent / N_parent)` (exact fanout preservation).
     - Tie-break multiple candidate FKs on the same pair set by largest `fk.col_ids.size()` (composite FKs first), then lowest `fk.fk_id`.
     - Multiply `total_sel *= sel_fk` and mark all `k` matched pairs `consumed[idx] = true`.
3. **Remaining Unconsumed Equi-Join Pairs**:
   - Evaluate every remaining unconsumed pair with existing `EstimateEquiJoinPairSelectivity(l_src, r_src, left_rows, right_rows)` (for `null_safe == true`, include the `l_nf * r_nf` NULL-matches-NULL term when stats exist!).

---

### 2.2 `ColumnStats::avg_width`, Codec Persistence & Row-Width Estimation

#### Catalog & Codec (`src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`)
- Add `int32_t avg_width = 0;` at the end of `ColumnStats` (with default member initializer `= 0` so all existing aggregate initializers stay warning-free).
- `ValidateAndNormalizeTableStats`: reject `avg_width < 0 || avg_width > (1 << 24)` with `SqlState::INTERNAL_ERROR` (matching `null_frac` validation).
- `SerializeTableStatsJson`: emit `"avg_width": cs.avg_width` when `cs.avg_width > 0`.
- `DeserializeTableStatsJson`: read optional `"avg_width"` (defaulting to `0` when absent in legacy stats JSON) and pass it into the `ColumnStats{...}` construction at `catalog_codec.cpp:1876`.

#### Single-Pass Collection in `ANALYZE` (`src/server/stats_analyzer.cpp`)
- Accumulate `uint64_t total_width_bytes = 0` and `uint64_t non_null_width_count = 0` on every visible non-NULL value (including oversized varlens `> 1024B`!) via `ValueByteWidth(const Value& v)`:
  - `BOOLEAN`: `1`; `INT4`/`DATE`: `4`; `INT8`/`FLOAT8`/`TIMESTAMP`/`TIMESTAMPTZ`: `8`; `UUID`/`INTERVAL`/`NUMERIC`: `16`.
  - `TEXT`: `v.GetText().size()`; `BYTEA`: `v.GetBytea().size()`; `JSONB`: **`v.GetJsonb().size()`**.
  - `ARRAY`: `4 + sum(ValueByteWidth(elem) + 1)` over `v.GetArray()` (capped at `1 << 20`).
  - `STRUCT`: `4 + sum(ValueByteWidth(field) + 1)` over `v.GetStruct()` (capped at `1 << 20`).
- Finalize `cs.avg_width = (non_null_width_count > 0) ? clamp(round(total_width_bytes / non_null_width_count), 1, 1 << 20) : DefaultTypeWidthBytes(col.type)`.

#### Tuple & Index Key Width Helpers (`src/optimizer/cost_model.{hpp,cpp}`)
- `DefaultTypeWidthBytes(const LogicalType& type)`: `BOOLEAN=1`, `INT4/DATE=4`, `INT8/FLOAT8/TIMESTAMP/TIMESTAMPTZ=8`, `UUID/INTERVAL/NUMERIC=16`, `TEXT/BYTEA/JSONB=32`, `ARRAY/STRUCT=64`, fallback `8`.
- `kTupleHeaderOverheadBytes = 24.0`.
- `EstimateSchemaRowWidthBytes(schema, col_sources)` & `EstimateTableRowWidthBytes(table, tbl_stats)`:
  `24.0 + sum_i max(1.0, (1.0 - null_frac_i) * effective_col_width_i)`.
  Note: A table with `header + cols <= 64B` (e.g. `id INT4 + k INT4 + small TEXT(10B) = 42B`) yields `WidthFactor == 1.0`.
- `EstimateIndexKeyWidthBytes(table, spec, tbl_stats)`:
  `24.0 + sum` over `spec.index->key_columns` + distinct `table.pk_col_indices` (exact RocksDB secondary index entry width, independent of wide non-indexed payload columns!).

---

### 2.3 Refined Cost Model: Row-Width, RocksDB LSM, `work_mem` Spill Cliffs & DOP/`Combine`

#### `CostParameters` & Session GUCs (`src/optimizer/optimizer_context.hpp`, `src/server/session_guc.cpp`)
```cpp
  // PostgreSQL-compatible parallel cost GUCs (exposed via SET/SHOW/RESET):
  double parallel_setup_cost = 1000.0;  // Worker spawn & barrier setup overhead
  double parallel_tuple_cost = 0.1;     // Per-tuple worker->coordinator combine cost

  // Calibrated Phase 4.3b storage, width, spill, and parallelism weights:
  double baseline_row_width_bytes = 64.0;   // Reference narrow OLTP tuple width
  double row_width_cost_weight = 0.5;       // Width scaling slope above baseline
  double point_get_cost = 1.5;              // RocksDB Bloom-filtered PK Point-Get cost
  double spill_io_penalty = 3.0;            // External spill write+read I/O multiplier
  double parallel_efficiency = 0.75;        // Amdahl efficiency per extra worker (0..1]
  double min_parallel_rows = 4096.0;        // Minimum rows before parallel speedup applies
```
- Expose `parallel_setup_cost` and `parallel_tuple_cost` in `src/server/session_guc.cpp` (`SET [SESSION|LOCAL]`, `SHOW`, `RESET [ALL]`, `ParsePgDoubleGuc` `22023` validation, transactional/savepoint rollback, Plan Cache invalidation via `OptimizerConfig::operator==`).

#### Unified Cost Metadata Struct (`src/optimizer/cost_model.hpp`)
To eliminate all logical/physical plumbing gaps across `join_order.cpp`, `index_selection.cpp`, `physical_planner.cpp`, and `cost_model.cpp`, introduce:
```cpp
struct JoinCostContext {
  const Catalog* catalog = nullptr;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  uint32_t max_parallel_workers = 1;
  double left_width_bytes = 64.0;
  double right_width_bytes = 64.0;
  bool left_parallel_eligible = false;
  bool right_parallel_eligible = false;
};
```
- `PlanTreeShape` in `src/optimizer/join_order.cpp` tracks `double row_width_bytes = 64.0;` and `bool parallel_eligible = false;` (for leaves: computed from `EstimateSchemaRowWidthBytes` & `SubtreeHasParallelSource`; for joins: `left.width + right.width - kTupleHeaderOverheadBytes` and `probe_side_parallel && !spilled`).
- Existing 2/4/7/8-arg scalar `CostModel::Estimate*` overloads retain default parameters (`row_width_bytes = 64.0`, `work_mem_bytes = 0`, `max_parallel_workers = 1`) so all existing scalar unit tests stay bit-identical.

#### Exact Cost Formulas

1. **Row-Width Factor**:
   $$\text{WidthFactor}(w) = 1.0 + \text{row\_width\_cost\_weight} \cdot \max\!\left(0.0,\; \frac{w - \text{baseline\_row\_width\_bytes}}{\text{baseline\_row\_width\_bytes}}\right)$$

2. **RocksDB LSM Scan & Lookup Costing**:
   - **SeqScan**:
     `seq_cost = max(0, rows) * seq_page_cost * WidthFactor(w_table)`
     When parallel-eligible (`max_parallel_workers > 1 && rows >= min_parallel_rows`):
     `par_cost = parallel_setup_cost + seq_cost / AmdahlSpeedup(dop)` -> `effective_cost = min(seq_cost, par_cost)` with `startup_cost = 0.0` (so `LIMIT K` on large scans never pays false `1000.0` startup distortion, while full scans amortize `parallel_setup_cost` cleanly!).
     **Parity**: `IndexSelection::SelectBestIndexForGetFilter` uses the EXACT same width-aware & parallel-aware `EstimateSeqScanCost` as `EstimateLogicalPlan(GET)` and `EstimatePhysicalNode(SEQ_SCAN)`.
   - **IndexScan**:
     - **PK Point-Get** (`!spec.index.has_value() && spec.AllPointLookups()`):
       `cost = seeks * point_get_cost + est_rows * index_covering_row_cost * WidthFactor(w_table)`
     - **Covering Secondary Index / PK Range Scan** (`no_extra_lookup == true`):
       `cost = seeks * index_seek_cost + est_rows * index_covering_row_cost * WidthFactor(spec.index ? w_index : w_table)`
     - **Non-Covering Secondary Index** (`no_extra_lookup == false`):
       `cost = seeks * index_seek_cost + est_rows * random_page_cost * WidthFactor(w_table)`
   - **INLJ**:
     - Scale `random_page_cost` (when `!inner_no_extra_lookup`) by `WidthFactor(w_inner_table)` and `index_covering_row_cost` (when covering secondary index) by `WidthFactor(w_inner_index)`.

3. **`work_mem` Spill Cliff Modeling (Base-16 Grace-Hash Parity + `out_rows` Trigger + `TopN` Fallback)**:
   - Per-row memory overhead constants: `HashJoinBuild = 48B`, `HashAgg = 64B`, `Distinct = 40B`, `Sort/TopN = 24B`.
   - **Grace-Hash `HashJoin`** (matching RockSQL's `kNumPartitions = 16` in `src/execution/operators/join_operators.hpp:85`):
     - `build_mem = build_rows * (w_build + 48.0)`
     - `spilled = (work_mem_bytes > 0 && build_mem > work_mem_bytes)`
     - When `spilled`:
       - `ratio = build_mem / work_mem_bytes`
       - `passes = 1.0 + std::max(0.0, std::floor(std::log(ratio) / std::log(16.0)))` (1 pass for `1 < ratio <= 16`, 2 passes for `16 < ratio <= 256`, matching exact 16-way recursive Grace-Hash depth!)
       - `spill_cost = (build_rows * WidthFactor(w_build) + probe_rows * WidthFactor(w_probe)) * spill_io_penalty * passes`
     - **Width- & Spill-Aware Build-Side Orientation**:
       - When `!is_right_pinned`, evaluate BOTH `left_is_build = true` and `left_is_build = false` (mirroring `FlipOuterJoinType` for `build_outer`) in `EstimateJoinStepT`, `LowerJoinNode`, and `join_order.cpp`, picking the cheaper orientation (tie-breaking equal costs by `l_rows <= r_rows`).
       - Thus a narrow `150`-row input (`4.8 KiB <= 64 KiB`) cleanly beats a wide `100`-row input (`200 KiB > 64 KiB`) as Build side without spilling!
       - And single-depth Grace-Hash (`passes = 1`) stays strictly cheaper than two full-width unsorted external `Sort`s (`2x` per side), preserving `AggJoinSpillTest`'s `FLIPPED_*_COMPOSITE` tests while pre-sorted/indexed `MergeJoin` (`0` sorts) and `INLJ` (`0` build spill) cleanly beat spilled `HashJoin`!
   - **`HashAgg` & `Distinct`** (triggered on **distinct `out_rows`**, NOT `child_rows`!):
     - `mem = out_rows * (w_out + overhead)` (so low-cardinality `GROUP BY dept_id` on 1M rows uses ~1 KiB and NEVER false-spills!).
     - When `work_mem_bytes > 0 && mem > work_mem_bytes`:
       - `ratio = mem / work_mem_bytes`
       - `passes = 1.0 + std::max(0.0, std::floor(std::log(ratio) / std::log(16.0)))`
       - `spill_cost = child_rows * WidthFactor(w_child) * spill_io_penalty * passes`
   - **External `Sort`**:
     - `mem = rows * (w_sort + 24.0)`
     - When `work_mem_bytes > 0 && mem > work_mem_bytes`:
       - `ratio = mem / work_mem_bytes`
       - `merge_passes = std::max(1.0, std::ceil(std::log(ratio) / std::log(16.0)))`
       - `spill_cost = rows * WidthFactor(w_sort) * spill_io_penalty * (1.0 + merge_passes)`
   - **`TopN` Heap Fallback** (matching `TopNSink::FALLBACK_SORT` in `src/execution/operators/topn.cpp:427`):
     - `heap_rows = std::min(rows, fetch_k)`
     - `mem = heap_rows * (w_topn + 24.0)`
     - When `work_mem_bytes > 0 && mem > work_mem_bytes`, `TopN` falls back to external `EstimateSortCost(child_est, params, w_topn, work_mem_bytes)`!
   - **`LogicalLimit(LogicalSort)` Parity**:
     - In `EstimateLogicalPlan(LIMIT)`, when child is `LogicalSort` with constant `limit` and `offset`, price via `EstimateTopNHeapCost` matching `PhysicalTopNNode`!

4. **DOP & `CombineWorkerSinks` Parallel Speedup Modeling (Strictly Aligned with `Pipeline::CanParallelizePipeline()`)**:
   - `EffectiveParallelDop(work_rows, max_parallel_workers, params)`:
     `1u` when `max_parallel_workers <= 1 || work_rows < min_parallel_rows`, else `clamp(1u + floor(work_rows / min_parallel_rows), 2u, max_parallel_workers)`.
   - `AmdahlSpeedup(dop) = 1.0 + (dop - 1.0) * clamp(parallel_efficiency, 0.05, 1.0)`.
   - **`SubtreeHasParallelSource(node)`** (identical logical & physical rules matching `src/execution/pipeline.cpp:487-566`):
     - `GET` / `SEQ_SCAN` / `CTE_SCAN`: `true`.
     - `FILTER` / `PROJECTION` / `SUBQUERY`: recurse into `children[0]` (returning `false` if node expressions contain subqueries or `VOLATILE` functions).
     - `HASH_JOIN`: `true` iff `!build_outer && !build_spilled` AND probe child (`children[1]` in physical, non-build side in logical) has parallel source (and no volatile/subquery residual)!
     - ALL pipeline breakers (`SORT`, `HASH_AGG`, `TOP_N`, `DISTINCT`, `LIMIT`, `SET_OP`, `UNION`, `WINDOW`, `LOCK_ROWS`, `INDEX_SCAN`, `INLJ`, `MERGE_JOIN`, `NLJ`, `VALUES`, `TABLE_FUNC`, `VIRTUAL_SCAN`): `false`.
   - **Per-Operator Parallel Work + `CombineWorkerSinks` Cost** (no double-counting `parallel_tuple_cost` at `SEQ_SCAN`!):
     - `SEQ_SCAN`: scan work divided by `AmdahlSpeedup(dop)` + `parallel_setup_cost` (capped at sequential cost).
     - `HASH_JOIN`:
       - Build work parallelizes if `build_parallel_eligible && build_rows >= min_parallel_rows`: `build_cpu / speedup + build_rows * parallel_tuple_cost` (`HashJoinBuildSink::CombineWorkerSinks`).
       - Probe work parallelizes ONLY if `!spilled && probe_parallel_eligible && probe_rows >= min_parallel_rows`: `probe_cpu / speedup + out_rows * parallel_tuple_cost`.
     - `HASH_AGG`: parallelizes iff `child_parallel_eligible && !has_distinct_agg && child_rows >= min_parallel_rows` (checked identically via `agg->is_distinct` in both logical `LogicalAggregate` and physical `PhysicalHashAggNode`):
       `agg_cpu / speedup + out_rows * (dop - 1.0) * parallel_tuple_cost` (`HashAggSink::CombineWorkerSinks`).
     - `SORT` / `TOP_N` / `DISTINCT`: parallelizes if `child_parallel_eligible && child_rows >= min_parallel_rows`:
       worker CPU divided by `speedup` + `out_rows * std::log2(max(2.0, dop)) * parallel_tuple_cost` (`CombineWorkerSinks`).
     - `INDEX_SCAN`, `INLJ`, `MERGE_JOIN`, `NESTED_LOOP_JOIN`: strictly sequential (`dop = 1`).

---

### 2.4 `TABLE_FUNC` & `SET_OP` Cardinality & Stat Propagation Calibration

#### `TABLE_FUNC` (`generate_series` & `unnest`)
Shared helper `EstimateTableFuncProperties(func, args, schema)` in `src/optimizer/selectivity_estimator.{hpp,cpp}`, called identically from:
1. `LogicalPropertyDeriver::ComputeNode(TABLE_FUNC)`
2. `CostModel::EstimateLogicalPlan(TABLE_FUNC)`
3. `CostModel::EstimatePhysicalNode(TABLE_FUNC)`
4. `CostModel::ResolvePhysicalColumnSourcesImpl(TABLE_FUNC)` (ensuring downstream physical `Filter`/`HashJoin`/`HashAgg` see the exact same `ColumnStats` as logical plans!).

Rules:
- **`generate_series(start, stop [, step])`**:
  - Unwrap lossless `INT4 -> INT8` / `SQL_NULL` casts inserted by `BindGenerateSeries`.
  - Any constant SQL `NULL` arg -> `rows = 0.0`, `known_empty = true`, `max_one_row = true`.
  - All non-NULL constant ints:
    - `step == 0` -> **preserve runtime `22003` error**: `known_empty = false`, `rows = 1.0`.
    - `(step > 0 && start > stop) || (step < 0 && start < stop)` -> `rows = 0.0`, `known_empty = true`, `max_one_row = true`.
    - Else exact `__int128` count `cnt`:
      - `rows = static_cast<double>(cnt)`, `max_one_row = (cnt <= 1)`.
      - Populate `ColumnStats` (`null_frac = 0.0`, `ndv = min(cnt, UINT64_MAX)`, `min_val`, `max_val`, `avg_width = 4 or 8`).
      - In `LogicalProperties`: `non_null_bindings.insert(b)` and `unique_keys.push_back(UniqueKey{{b}, /*nulls_distinct=*/false})`.
  - Dynamic args -> calibrated default `1000.0` (matching PostgreSQL).
- **`unnest(array_expr)`**:
  - Unwrap `SQL_NULL` / identity casts inserted by `BindUnnest`.
  - Constant `BoundConstantExpr`:
    - SQL `NULL` -> `rows = 0.0`, `known_empty = true`, `max_one_row = true`.
    - `TypeId::ARRAY` -> exact `elems.size()`, `known_empty = elems.empty()`, `max_one_row = (elems.size() <= 1)`, plus exact `null_frac`, `ndv`, `avg_width`, and `non_null_bindings` if zero NULLs.
  - Non-folded `BoundScalarFuncExpr` with `func->name == "__make_array"` (`ARRAY[e1, e2, ...]`):
    - `rows = sf.args.size()`, `max_one_row = (sf.args.size() <= 1)`.
    - Set `known_empty = sf.args.empty()` ONLY when `std::none_of(sf.args, MayRaiseRuntimeError)` (never calling `MayRaiseRuntimeError` on `__make_array` itself, which would always return `true`!).
  - Dynamic args -> calibrated default `10.0`.

#### `SET_OP` (`INTERSECT [ALL]` & `EXCEPT [ALL]`)
Shared helper `EstimateSetOpRows(op, left_rows, right_rows, left_srcs, right_srcs, enable_extended_stats)` used identically by `LogicalPropertyDeriver::ComputeNode(SET_OP)` and `CostModel::EstimatePhysicalNode(SET_OP)`:
- Short-circuit empty inputs first (`left_rows <= 0.0` -> `0.0`; `is_intersect && right_rows <= 0.0` -> `0.0`; `!is_intersect && right_rows <= 0.0` -> `is_dedup ? d_left : left_rows`).
- Estimate `d_left`, `d_right` via `EstimateDistinctFromSources` when all columns have `col_stats` (leveraging Phase 4.3a multi-column `ndistinct` when `enable_extended_stats == true`); otherwise fall back to `is_intersect ? min(l, r) * 0.5 : l * 0.5`.
- Safe clamping helper `SafeClampRows(double est, double cap)` (`cap <= 0.0 -> 0.0`, `cap < 1.0 -> clamp(est, 0.0, cap)`, else `clamp(est, 1.0, cap)` — **zero `std::clamp` UB**!).
- Formulas when `d_left > 0.0 && d_right > 0.0`:
  - `overlap_ratio = std::clamp(std::min(d_left, d_right) / std::max(d_left, d_right), 0.0, 1.0)`
  - `INTERSECT`: `SafeClampRows(std::min(d_left, d_right) * std::sqrt(overlap_ratio), std::min({left_rows, right_rows, d_left, d_right}))`
  - `INTERSECT ALL`: `SafeClampRows(std::min(left_rows, right_rows) * std::clamp(std::sqrt(overlap_ratio), 0.05, 1.0), std::min(left_rows, right_rows))`
  - `EXCEPT`: `elim_frac = std::clamp(d_right / std::max(d_left, d_right), 0.0, 0.9)`; `SafeClampRows(d_left * (1.0 - elim_frac), std::min(left_rows, d_left))`
  - `EXCEPT ALL`: `SafeClampRows(left_rows * (1.0 - std::clamp(right_rows / std::max(1.0, left_rows + right_rows), 0.0, 0.9)), left_rows)`

---

## 3. Verification Plan

1. **Unit Suite (`tests/unit/phase4_3b_cost_and_fk_test.cpp`)**:
   - FK-PK single/composite/filtered/fanned-out/nullable/self-FK/MVCC `created_commit_ts`/both-sides-pinned/`IS NOT DISTINCT FROM` exclusion/lossy-cast exclusion/logical-vs-physical parity.
   - `ColumnStats::avg_width` collection across all types (including `> 1024B` `TEXT`/`JSONB` via `GetJsonb()`), JSON roundtrip & legacy JSON compatibility.
   - Row-width & RocksDB LSM costing (wide covering `IndexScan` beats `SeqScan`, PK `Point-Get`, narrow baseline bit-identity).
   - `work_mem` spill cliffs (base-16 Grace-Hash, build-side width flip, `HashAgg`/`Distinct` `out_rows` trigger, `Sort` & `TopN` fallback, `AggJoinSpillTest` preservation).
   - DOP & `Combine` parallel costing (`parallel_setup_cost` / `parallel_tuple_cost` GUCs, spilled `HashJoin` probe sequential fallback, `HasDistinctAgg` parity, `LIMIT` startup safety).
   - `TABLE_FUNC` (`generate_series` exact/empty/NULL/`step=0`, `unnest` constant/`__make_array` + physical `ResolvePhysicalColumnSources`) and `SET_OP` (`INTERSECT`/`EXCEPT` + `0.0`/`< 1.0` clamp safety).
2. **Integration & E2E Suites**:
   - `tests/integration/phase4_3b_integration_test.cpp`: end-to-end `EXPLAIN` plan shifts (composite FK join order, wide-table covering index, `work_mem = '64kB'` build-flip & `MergeJoin`/`INLJ` flip, `max_parallel_workers_per_gather` / `parallel_setup_cost` switch + Plan Cache invalidation, `generate_series(1, 10000)` join build flip).
   - `tests/e2e/test_cost_model_fk.py`: live TCP `psycopg` E2E verification.
3. **Final Verification Gate**:
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
   - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
