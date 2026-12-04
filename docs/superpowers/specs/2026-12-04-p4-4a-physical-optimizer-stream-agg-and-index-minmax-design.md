# RockSQL Phase 4.4a: Dedicated `PhysicalOptimizer`, `PhysicalStreamAgg`, `PhysicalSortedDistinct` & `Index-Only MIN/MAX` Design Spec (Hardened)

- **Date**: 2026-12-04
- **Roadmap Milestone**: Phase 4.4a ([Optimizer v2 Roadmap](2026-12-03-optimizer-v2-roadmap-and-refactoring.md) — Resolves Structural Bottleneck **B2-a**, delivers `PhysicalStreamAggNode`, `PhysicalSortedDistinctNode`, and `Index-Only MIN/MAX` single-seek optimization)
- **Prerequisite Milestones**: Phases 4.1a–4.3b (verified at `0a2d041`)
- **Builder Check**: Hardened via independent `pro` Builder Check (`ef364dc3-5137-428e-bfdf-10231f991ece`) incorporating all 7 Must-Fix + 4 Nice-to-Have invariants.
- **Zero New Dependencies**: Uses only existing C++20 stdlib, RocksDB, and RockSQL internal libraries.

---

## 1. Goals & Architectural Boundary

Phase 4.4a resolves Bottleneck **B2-a** and delivers three high-impact streaming physical optimizations without altering SQL semantics:

1. **Dedicated Physical Optimization Module (`src/optimizer/physical_optimizer.{hpp,cpp}`)**:
   - Extract physical search, candidate costing, order-aware access-path enumeration, join algorithm selection (`HashJoin` vs `MergeJoin` vs `NestedLoopJoin`), sort elimination & `TopN` fusion, window sort elimination, streaming aggregation / sorted distinct / `Index-Only MIN/MAX` selection, and post-lowering `AttachRuntimeFilters` out of `src/planner/physical_planner.cpp` (currently 3,282 lines) into `src/optimizer/physical_optimizer.{hpp,cpp}`.
   - Keep `src/planner/physical_planner.cpp` slim and focused on pure `ColumnBinding -> slot_idx` lowering helpers (`SlotMap`, `BuildSlotMap`, `ResolvePhysicalExpr*`, `ResolveIndexScanSpecRanges`, `AnnotateNodeCost`, `CompileSubqueryPhysicalPlan`) and the public `Planner::CreatePhysicalPlan` entry point.
   - Maintain strictly acyclic layering (`src/optimizer/physical_optimizer.hpp` includes ONLY `optimizer_context.hpp`, `logical_plan.hpp`, `physical_plan.hpp`; `LowerContext` carries a `SubqueryCompileFn` callback provided by `Planner::CreatePhysicalPlan`).

2. **`PhysicalStreamAggNode` & `PhysicalStreamAgg` Operator (Zero-Breaker Streaming Ordered Aggregation)**:
   - Execute single-grouping-set `GROUP BY` over an input stream already ordered by a permutation of the grouping keys in **O(1) memory per group** as a streaming `PhysicalOperator` (`Execute()` + `Drain()` + `Close()`).
   - Use `RowLayout::PackVectorTupleToBuffer` + `RowLayout::EqualCompactRowRangeToVectors` + `WriteCompactRowToChunkAt` for **zero per-row `Value` allocation** key comparison & group key retention (matching `PhysicalWindowOperator` and `PhysicalMergeJoin`) with exact PostgreSQL distinctness across all types (`NULL == NULL`, `-0.0 == +0.0`, `NaN == NaN`, `INTERVAL`, `JSONB`, `ARRAY`, `STRUCT`).
   - Support all registered `AggregateFunction`s (tracking `spec.func->dynamic_bytes` deltas on `MemoryTracker`), `FILTER (WHERE ...)`, and group-local spillable `agg(DISTINCT ...)` (using a standalone `DistinctTracker` without `gid`, **draining spilled distinct partitions into `slot` BEFORE `spec.func->finalize()`** on every spilled group boundary and in `Drain()`!).
   - Propagate exact grouping-key `OrderSpec` upward so downstream `ORDER BY group_key [LIMIT K]` eliminates `Sort` and stops early via `LIMIT`.

3. **`PhysicalSortedDistinctNode` & `PhysicalSortedDistinct` Operator (Zero-Breaker Streaming Ordered `DISTINCT`)**:
   - Execute `SELECT DISTINCT` over an input stream already ordered by a permutation of all output columns in **O(1) memory** as a streaming `PhysicalOperator`.
   - Use `RowLayout::PackVectorTupleToBuffer` + `EqualCompactRowRangeToVectors` with explicit `bool has_last_key_ = false;` (0-column and first-row safe!) and zero-copy output slicing via `Vector::Reference` / `Vector::ReferenceAndSlice` (mirroring `PhysicalFilter::Execute`).
   - Preserve exact input `PhysicalProperties` upward so `SELECT DISTINCT k FROM t ORDER BY k LIMIT K` performs zero `Sort`, zero hash table, and stops after emitting `K` distinct keys.

4. **`Index-Only MIN/MAX` Single-Seek Optimization**:
   - Accelerate single-aggregate global `MIN(col)` / `MAX(col)` queries (including composite-index equality prefixes like `SELECT MAX(ts) FROM orders WHERE cust_id = 42` and optional non-faulting residual filters) into an `O(log N)` single-key seek:
     `PhysicalHashAgg(PhysicalLimit(1, [PhysicalFilter(residual),] PhysicalIndexScan(FORWARD/BACKWARD, exclude_range_col_nulls=true, max_batch_rows=1)))`.
   - Add `bool exclude_range_col_nulls = false;` on `IndexScanRange` + `PhysicalIndexScan::ResolvedRange` so RocksDB seeks skip `ASC` trailing NULLs (`0x01`), `DESC` leading NULLs (`0xFE`), and unique `0x00` NULL partitions directly in storage.
   - Add `size_t max_batch_rows = 0;` (`0` = default `kStandardVectorSize = 1024`) on `PhysicalIndexScanNode` + `PhysicalIndexScan` (set to `1` when there is no residual filter above `IndexScan` under `Limit(1)`!) so non-covering and covering `MIN/MAX` read literally **1 single RocksDB key** (`actual_rows == 1` in `EXPLAIN ANALYZE`).
   - Handle BOTH `LogicalGet` AND single-range `LogicalIndexScan` leaves already created by logical Pass 5 (`IndexSelection`), reconstructing absorbed `eq_prefix` / `range_low` / `range_high` predicates into the candidate pool so no predicate is ever dropped and composite indexes `(a, b)` are still discovered when Pass 5 picked `idx_a(a)`.

---

## 2. Detailed Design & Hardened Invariants

### 2.1 `PhysicalOptimizer` Module Split (`src/optimizer/physical_optimizer.{hpp,cpp}`)

- **`src/planner/planner_internal.hpp`**:
  - Declares lowering helpers in `namespace rocksql::planner_detail` (WITHOUT including `planner/planner.hpp`, keeping `logical_planner.cpp` isolated from `physical_plan.hpp`):
    - `using SlotMap = std::unordered_map<ColumnBinding, uint32_t>;`
    - `using SubqueryCompileFn = Result<std::shared_ptr<const PhysicalPlanNode>> (*)(const BoundSelect&, const OptimizerContext&);`
    - `struct LowerContext { OptimizerContext opt_ctx; int* merge_explore_budget = nullptr; std::vector<const SlotMap*> outer_slot_stack; SubqueryCompileFn compile_subquery = nullptr; };`
    - `BuildSlotMap`, `ResolvePhysicalExpr`, `ResolvePhysicalExprList`, `ResolveIndexScanSpecRanges`, `AnnotateNodeCost`.
- **`src/planner/physical_planner.cpp`** (~750 lines, down from 3,282):
  - Implements `planner_detail::*` helpers + `CompileSubqueryPhysicalPlan` + `Planner::OptimizeLogicalPlan` + `Planner::CreatePhysicalPlan` (pre-warms one `LogicalPropertyDeriver`, delegates to `PhysicalOptimizer::Optimize(logical, lower_opt_ctx, &CompileSubqueryPhysicalPlan)`).
- **`src/optimizer/physical_optimizer.{hpp,cpp}`** (registered in `CMakeLists.txt` under `rocksql_core`):
  - `PhysicalOptimizer::Optimize(const LogicalPlanNode&, const OptimizerContext&, SubqueryCompileFn)`:
    - Houses all physical lowering & optimization search (`OptimizeNode`, `OptimizeGetLeaf`, `OptimizeIndexScanLeaf`, `OptimizeJoinNode`, `OptimizeAggregateNode`, `OptimizeDistinctNode`, `OptimizeWindowNode`, `OptimizeSortNode`, `OptimizeLimitNode`, `TryOptimizeIndexMinMax`, and post-lowering `AttachRuntimeFilters`).
    - Retains exact `known_empty`, `max_one_row`, and `HasUniqueKeySubsetOf` physical row-count alignment for `HASH_AGG`, `STREAM_AGG`, `DISTINCT`, `SORTED_DISTINCT`, `SET_OP`, `RECURSIVE_UNION`, and `LIMIT`.

---

### 2.2 `PhysicalStreamAggNode` & `PhysicalStreamAgg`

#### Plan IR & All Exhaustive Switches
- Add `PhysicalPlanKind::STREAM_AGG` and `PhysicalStreamAggNode` (`group_by`, `aggregates`, `key_order_perm`, `key_order_specs`, `schema`, `child`) in `src/planner/physical_plan.hpp`.
- Wire `PhysicalPlanKind::STREAM_AGG` into EVERY exhaustive switch:
  1. `ForEachPhysicalNodeExpr` (`src/planner/physical_plan.hpp`): visits `group_by` and `aggregates`.
  2. `CostModel::ResolvePhysicalColumnSourcesImpl` (`src/optimizer/cost_model.cpp`): projects group-by column stat sources (reusing `ProjectHashAggColumnSources` / shared helper).
  3. `CostModel::EstimatePhysicalNode` (`src/optimizer/cost_model.cpp`): estimates distinct group count via `EstimateMultiColDistinctRowsPhysical` and costs via `CostModel::EstimateStreamAggCost`.
  4. `CostModel::PhysicalSubtreeHasParallelSource` (`src/optimizer/cost_model.cpp`): returns `false`.
  5. `Explain` (`src/planner/explain.cpp`): prints `StreamAgg (group=[...], aggs=[...]) (cost=... rows=...)`.
  6. `PipelineBuilder::BuildPipelineChain` & `BuildRootComponents` (`src/execution/pipeline_builder.cpp`): appends streaming `PhysicalStreamAgg` to `out_operators` (same pattern as `WINDOW`).
  7. `planner_detail::AnnotateNodeCost` & `known_empty` parity (`src/planner/physical_planner.cpp`, `src/optimizer/physical_optimizer.cpp`).

#### Execution Operator (`src/execution/operators/stream_agg_distinct_operators.hpp`, `src/execution/operators/stream_agg.cpp`)
- **Zero-Allocation Group Key Comparison**:
  - `RowLayout group_key_layout_(group_key_types)` + reusable single-row buffer `active_key_buf_` + `bool has_active_group_ = false;` + reusable scratch `std::string jsonb_scratch_`.
  - On each input row `r`:
    - If `!has_active_group_`: `group_key_layout_.PackVectorTupleToBuffer(gb_vecs, r, &active_key_buf_)` + initialize single reusable over-aligned `state_buf_` via `spec.func->init` + `has_active_group_ = true`.
    - Else if `!group_key_layout_.EqualCompactRowRangeToVectors(active_key_buf_.data(), gb_vecs, r, 0, num_group_cols, &jsonb_scratch_)`:
      1. **Drain any spilled group-local `DistinctTracker`s into `state_buf_` BEFORE `finalize()`** (exact 16-way Grace-Hash partition drain with `CheckCancelled()` and `ReportSpillTelemetry`).
      2. Emit completed group into `output` (`WriteCompactRowToChunkAt(active_key_buf_.data(), output, out_row)` for group keys + `spec.func->finalize(spec, slot, &output->data(num_gb + j), out_row)`).
      3. Destroy & re-init `state_buf_` (`Release` dynamic bytes tracked via `spec.func->dynamic_bytes`, call `destroy`, reset every `DistinctTracker`, call `init`).
      4. `PackVectorTupleToBuffer(gb_vecs, r, &active_key_buf_)` for the new group.
    - Update each aggregate slot for row `r`: evaluate `FILTER (WHERE ...)`, check group-local `DistinctTracker` if `spec.is_distinct`, and invoke `spec.func->update` while reconciling `spec.func->dynamic_bytes` deltas on `MemoryTracker`.
- **`Drain(DataChunk* output)`**:
  - If `has_active_group_`: drain any spilled `DistinctTracker`s into `state_buf_`, finalize & emit 1 row into `output`, destroy `state_buf_` and trackers, set `has_active_group_ = false`, report telemetry, and return `OperatorResult::FINISHED`.
  - Otherwise emit 0 rows and return `OperatorResult::FINISHED`.
- **Standalone Group-Local `DistinctTracker`**:
  - Lives in `stream_agg_distinct_operators.hpp` (no `INT8 gid` prefix; layout is strictly `[arg_0, ..., arg_{m-1}]`, keyed on `MemoryTracker*` + `spill_dir` + unique `streamagg_dist_` prefix).
  - Supports in-memory fast path (`TupleDataCollection` + `LinearProbingHashTable`) + 16-way recursive Grace-Hash spill & drain into `spec.func->update` prior to `finalize()`, with full `Close()` / destructor cleanup and telemetry reporting.

#### Ordering Satisfaction, Propagation & Costing
- **`GroupByOrderSatisfied(provided, group_by, &out_perm, &out_specs)`** (`src/optimizer/physical_properties.{hpp,cpp}`):
  - Mirrors `WindowOrderSatisfied`: skips constant expressions and `constant_bindings`, deduplicates `group_by` via binding equality or `provided.eq_classes.AreEquivalent(...)`, and verifies that all remaining distinct non-constant `group_by` bindings match a leading non-constant prefix of `provided.order` in ANY permutation, ANY direction, and ANY NULL placement.
  - Emits `out_perm` (strict permutation of `0 .. group_by.size() - 1` when non-empty) and `out_specs`.
- **`BuildGroupByRequiredOrder(agg, parent_req)`**:
  - Aligns leading keys with `parent_req` when `parent_req` references `agg`'s `group_by` output bindings, appending remaining non-constant direct `group_by` bindings (`ASC NULLS LAST`).
- **`PropagateStreamAggProperties(child_props, agg)`**:
  - Maps the matched `child_props.order` prefix bindings into `agg.bindings[0 .. group_by.size() - 1]` preserving exact `(is_desc, nulls_first)`, plus `constant_bindings`, `non_null_bindings`, and `eq_classes` on group-by output bindings.
- **`CostModel::EstimateStreamAggCost(child_est, out_rows, params)`**:
  - `stream_cpu = child_rows * params.stream_agg_row_cost` (`0.6`, vs `HashAgg` `1.5`).
  - `first_group_frac = (out_rows > 0.0) ? std::clamp(1.0 / out_rows, 0.0, 1.0) : 1.0`.
  - `startup_cost = child_startup + (child_run + stream_cpu) * first_group_frac`.
  - `total_cost = child_est.cost + stream_cpu`.
- **Candidate Competition (`PhysicalOptimizer::OptimizeAggregateNode`)**:
  - Eligible for `StreamAgg` iff `!agg.group_by.empty()`, `agg.grouping_sets.size() <= 1`, `agg.grouping_func_args.empty()`, and all `group_by` expressions are non-volatile, subquery-free direct column refs (or constants).
  - Competes:
    1. `PhysicalHashAggNode` over unordered baseline child (allowing parallel `SeqScan` + parallel `HashAgg`).
    2. `PhysicalStreamAggNode` over baseline child (if already ordered) or probed ordered child (using `merge_explore_budget` / leaf-only fast probe when `enable_indexscan`).
    3. `PhysicalStreamAggNode(PhysicalSort(baseline_child))` ONLY when `HashAgg` spills under `work_mem` OR `!required_order.Empty()` matches `group_by`.
  - Picks the strictly cheaper effective cost (factoring in downstream `Sort`/`TopN` for `required_order` and `EstimateBoundedLimitCost` for `enclosing_limit_rows`, tie-breaking toward `HashAgg` on exact equality).

---

### 2.3 `PhysicalSortedDistinctNode` & `PhysicalSortedDistinct`

- Add `PhysicalPlanKind::SORTED_DISTINCT` and `PhysicalSortedDistinctNode` in `src/planner/physical_plan.hpp` (wired into all 7 exhaustive switch sites matching `DISTINCT`, including `AnnotateNodeCost` O(1) width forwarding and `known_empty` / `HasUniqueKeySubsetOf` alignment).
- **Streaming Operator (`PhysicalSortedDistinct`)**:
  - Uses `RowLayout(schema_types_)` + `std::vector<uint8_t> last_key_buf_` + `bool has_last_key_ = false;`.
  - For each row `r` in `input`:
    - If `!has_last_key_` OR (`!schema_types_.empty()` && `!layout_.EqualCompactRowRangeToVectors(last_key_buf_.data(), input_vecs, r, 0, col_count, &jsonb_scratch_)`):
      - `has_last_key_ = true;`
      - `layout_.PackVectorTupleToBuffer(input_vecs, r, &last_key_buf_);`
      - Append `r` to `SelectionVector`.
  - Zero-copy output emission matching `PhysicalFilter::Execute`:
    - `kept == 0` -> `output->Reset(); output->SetCardinality(0);`
    - `kept == input.size()` -> `output->data(c).Reference(input.data(c))` + `SetCardinality(kept)`
    - else -> `output->data(c).ReferenceAndSlice(input.data(c), sel, kept)` + `SetCardinality(kept)`.
- **`DistinctOrderSatisfied` & `BuildDistinctRequiredOrder`**:
  - Mirrors `GroupByOrderSatisfied` over all output bindings (EC-equivalence + constant-binding skip).
  - `PropagateSortedDistinctProperties(child_props)` returns `child_props` verbatim.
- **`CostModel::EstimateSortedDistinctCost(child_est, out_rows, params)`**:
  - `cpu = child_rows * params.sorted_distinct_row_cost` (`0.4`, vs `Hash Distinct` `1.2`).
  - `startup_cost = child_est.startup_cost`, `total_cost = child_est.cost + cpu`.
- **Candidate Competition (`PhysicalOptimizer::OptimizeDistinctNode`)**:
  - Competes `PhysicalDistinctNode` (unordered, parallel-eligible) vs `PhysicalSortedDistinctNode` (already-ordered child or probed ordered index scan, preserving `required_order` and prorating under `enclosing_limit_rows`).

---

### 2.4 `Index-Only MIN/MAX` Single-Seek Optimization

#### Storage-Level NULL Exclusion & `max_batch_rows = 1`
- **`IndexScanRange` (`src/planner/logical_plan.hpp`)** & **`PhysicalIndexScan::ResolvedRange` (`src/execution/operators/scan_operators.hpp`)**:
  - Add `bool exclude_range_col_nulls = false;`.
  - Propagate in `IndexScanRange::Clone()`, `IndexScanSpec::IsFullIndexScan()` (return `false` if `r.exclude_range_col_nulls`), `AreIndexScanRangesIdentical()`, `SignatureHasher::MixPlanNode()`, and `PhysicalIndexScan::EnsureBoundsEvaluated()`.
  - In `PhysicalIndexScan::InitRangeScans` (`src/execution/operators/index_scan.cpp`):
    - Guard unique `0x00` NULL-partition emission with `!rng.exclude_range_col_nulls`.
    - In `BuildRangeForBasePrefix`: when `!range_low && !range_high && exclude_range_col_nulls`:
      - For `split_single_col_unique && eq_len == 0`: `main_prefix` is already the `0x01` non-NULL partition (`[main_prefix, PrefixUpperBound(main_prefix))`), zero extra bytes needed!
      - Else (`non-unique` or `multi-col unique` with `eq_len < key_cols.size()`):
        - `!col_is_desc` (`ASC`): `[base_prefix, base_prefix + '\x01')` (excludes `0x01` NULLs).
        - `col_is_desc` (`DESC`): `[base_prefix + '\xFF', PrefixUpperBound(base_prefix))` (skips `0xFE` NULLs).
- **`max_batch_rows` Hint**:
  - Add `size_t max_batch_rows = 0;` (`0` = default `kStandardVectorSize = 1024`) to `PhysicalIndexScanNode` and `PhysicalIndexScan`.
  - In `PhysicalIndexScan::GetDataRangeScan`: loop cap is `const size_t batch_cap = (max_batch_rows_ > 0) ? std::min(max_batch_rows_, kStandardVectorSize) : kStandardVectorSize;`.
  - `TryOptimizeIndexMinMax` sets `max_batch_rows = 1` when there is NO residual filter above `PhysicalIndexScanNode` (so `EXPLAIN ANALYZE` reports exact `actual rows=1` on `IndexScan` and performs literally 1 RocksDB seek + at most 1 base-table `Get()`!).
- **`DeriveIndexScanProperties` & `EstimateSingleRangeSelectivity`**:
  - In `DeriveIndexScanProperties`: handle `rng.exclude_range_col_nulls` BEFORE the multi-col unique early return (inserting `key_cols[eq_len]` into `props.non_null_bindings`).
  - In `EstimateSingleRangeSelectivity`: when `!range_low && !range_high && rng.exclude_range_col_nulls`, scale by `(1.0 - cs->null_frac)`.

#### `PhysicalOptimizer::TryOptimizeIndexMinMax`
Triggered inside `OptimizeAggregateNode` when:
1. `agg.group_by.empty()`, `agg.grouping_sets.size() <= 1`, `agg.grouping_func_args.empty()`, `agg.aggregates.size() == 1`, `agg.aggregates[0]->filter_expr == nullptr`, `func->name ∈ {"min", "max"}`, `args.size() == 1` is a direct `BoundColumnRefExpr` of an index-ordered scalar type (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BYTEA`, `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`, `UUID`).
2. `ctx.config.toggles.enable_indexscan == true`.
3. Unwrap pure column-mapping `LogicalProjection` / `LogicalSubquery` layers above a base leaf (`LogicalGet` OR single-range `LogicalIndexScan` with `spec.ranges.size() == 1`) with an optional `LogicalFilter`:
   - Disqualify immediately if any unwrapped `LogicalProjection` contains `VOLATILE` / `MayRaiseRuntimeError` / subquery expressions, OR if a `LogicalFilter` sits above a non-identity `LogicalProjection`, OR if leaf is `LogicalIndexScan` with `spec.ranges.size() != 1`.
   - Reconstruct all absorbed predicates from a single-range `LogicalIndexScan` (`eq_prefix_exprs[i]`, `range_low`, `range_high`) into the unified conjunct list alongside any `LogicalFilter` conjuncts (resolving all column refs to base-table column indices!).
   - Disqualify immediately if ANY conjunct in the unified list is `VOLATILE` or `MayRaiseRuntimeError` (so `LIMIT 1` can NEVER swallow a runtime error like `1/0 = 1` on a later row!).
4. Enumerate explicit PK (`!has_hidden_rowid`) + all snapshot-visible secondary indexes (`idx.created_commit_ts <= snapshot_read_ts`):
   - Extract leading equality prefix on `key_cols[0 .. eq_len - 1]` + optional range bounds on `key_cols[eq_len]` where `key_cols[eq_len] == target_table_col_idx`.
   - Enforce multi-column unique safety: if `idx.is_unique && key_cols.size() > 1`, require all trailing key columns `k > eq_len` to be catalog `NOT NULL`.
   - Set `scan_direction = (is_max ^ key_cols[eq_len].is_desc) ? ScanDirection::BACKWARD : ScanDirection::FORWARD`.
   - When `!range_low && !range_high && spec.index.has_value()`: set `rng.exclude_range_col_nulls = true` (and `unique_nulls_first = false` for single-col unique).
   - Build exact `projected_col_indices` covering `target_table_col_idx` plus every column referenced by unconsumed residual conjuncts; compute `spec.is_covering`.
5. Construct candidate plan:
   `PhysicalHashAggNode(0 group_by, [MIN/MAX]) -> PhysicalLimitNode(LIMIT 1) -> [PhysicalFilterNode(residual)] -> PhysicalIndexScanNode(max_batch_rows = residual ? 0 : 1)`
   - Guard cost comparison when a residual filter estimates `filter_rows <= 0.0` on a non-`known_empty` scan (floor `residual_sel` at `1.0 / max(1.0, scan_rows)` so `EstimateLimitCost` never under-prices a full scan as `2.0`).
   - Pick `Index-Only MIN/MAX` iff strictly cheaper than the baseline `HashAgg` plan!

---

### 2.5 Existing Test Compatibility Note

- In `tests/integration/agg_join_spill_test.cpp:690-707`, two tests (`HASHAGG_SINGLE_KEY_EXTREME_SKEW` and `NARROW_INT4_HASHAGG_HT_SPILL`) explicitly test `HashAgg` spill under `work_mem = '64kB'` while appending `ORDER BY k` / `ORDER BY g`. Because `StreamAgg(Sort)` now legitimately beats `Sort(HashAgg)` on cost for those ordered queries, update those two test queries to drop the top-level `ORDER BY` (comparing sorted result vectors in C++ via `ExpectPgEquivalentRows`) so `HashAgg`'s narrow-HT-doubling and extreme-skew spill paths remain 100% covered!

---

## 3. Verification Plan

1. **Unit Suite (`tests/unit/phase4_4a_physical_opt_test.cpp`)**:
   - `PhysicalOptimizer` extraction parity & slim `physical_planner.cpp`.
   - `PhysicalStreamAgg`: all aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `ARRAY_AGG`, `STRING_AGG`, `BOOL_AND`, `BOOL_OR`, `ANY_VALUE`), `FILTER (WHERE ...)`, group-local `agg(DISTINCT ...)` including single-group spill + pre-finalize drain, `NULL`/`-0.0`/`NaN`/`INTERVAL`/`JSONB`/`TEXT(\0)` group keys, empty input, `> 1024` groups, `LIMIT` early-stop, cost crossover vs parallel `HashAgg` and tight `work_mem` spill.
   - `PhysicalSortedDistinct`: 0-col/first-row safety, `NULL`/`-0.0`/`NaN`/`INTERVAL`/`JSONB`, multi-batch `> 1024` rows, `SELECT DISTINCT k FROM t ORDER BY k LIMIT 5` zero-Sort early-stop, cost crossover vs parallel `Hash Distinct`.
   - `Index-Only MIN/MAX`: PK `MIN`/`MAX`, `ASC`/`DESC` secondary indexes, single-col & multi-col unique safety, composite prefix `WHERE a = C` (including when Pass 5 already produced `LogicalIndexScan` on `idx_a` or `idx_c`!), multi-range `IN`/`OR` disqualification, nullable column with 5,000 NULLs (`actual_rows == 1`!), empty & all-NULL tables returning `NULL`, MVCC `created_commit_ts` gating, and `VOLATILE` / `1/0` faulting filter disqualification.
2. **Integration Suite (`tests/integration/phase4_4a_integration_test.cpp`)**:
   - End-to-end `EXPLAIN ANALYZE` telemetry verification (`StreamAgg`, `SortedDistinct`, `Index-Only MIN/MAX` `actual rows=1` on 10,000-row nullable table), `enable_indexscan = off`, streaming portal (`ExecutePortal` with `max_rows = 2` across `StreamAgg` + `SortedDistinct`!), and Prepared Generic Plan Cache compatibility.
3. **Live TCP Wire E2E (`tests/e2e/test_physical_opt_stream_agg.py`)**:
   - Live `psycopg` verification of `StreamAgg`, `SortedDistinct`, and `Index-Only MIN/MAX` plans and SQL results.
4. **Final Verification Gate**:
   - Independent `pro` whole-branch code review + single TDD hardening pass.
   - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`).
   - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**).
   - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**).
