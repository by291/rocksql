# RockSQL 3-Regime LSM INLJ Cost Model & Bounded-Dynamic-Bytes HashAgg Vectorization Design (Iteration C)

**Date:** 2026-12-10
**Status:** Draft (Builder-Checked — Pending User Approval)
**Scope:**
- **C1-A (Optimizer & AQE-2):** `src/optimizer/{optimizer_context.hpp,cost_model.hpp,cost_model_logical.cpp,cost_model_physical.cpp,inlj_selection.cpp,physical_join_lowering.cpp}`, `src/planner/plan_types.hpp`, `src/execution/operators/adaptive_join.cpp`
- **C2-A (Aggregate Framework & HashAgg):** `src/function/{aggregate_function.hpp,function_registry.cpp}`, `src/execution/functions/aggregate_kernels.cpp`, `src/execution/operators/{hash_agg_distinct_operators.hpp,hash_agg_internal.hpp,hash_agg_state.cpp,hash_agg_sink.cpp,hash_agg_source.cpp,hash_agg_combine.cpp,stream_agg.cpp}`
- **Tests & Docs:** `tests/unit/`, `docs/query-optimizer.md`, `docs/execution-engine.md`

---

## 1. Intent & Why

Profiling RockSQL's OLAP benchmark suite (`opt-olap-pax` baseline) exposed two remaining architectural bottlenecks in TPC-H Q18 that stem from overly coarse abstractions affecting the whole engine rather than Q18 alone:

1. **C1 — Row-store `olap/tpch_q18/row` (`122.28 ms`, `40.36 MB` random storage reads):**
   - `CostModel::EstimateInljCost` (`src/optimizer/cost_model_logical.cpp:812-832`) prices **all** primary-key and covering-index INLJ probes identically (`inlj_probe_setup_cost = 10.0`, `index_covering_row_cost = 1.2 * WidthFactor`), failing to distinguish:
     - **Full-key BKA point lookups** (batched sorted `MultiGet` + RocksDB Bloom filters, zero `TxnIterator` allocation), vs.
     - **Non-BKA prefix / range seeks** (e.g., `lineitem(l_orderkey, l_linenumber)` probed by `l_orderkey = o_orderkey`: no Bloom filter, no BKA `MultiGet`, serial unsorted per-outer-row `TxnIterator` create/seek/destroy across overlapping LSM levels, random SST block decompression amplified by `kOlapScanReadOptions` `fill_cache = false`).
   - Empirical measurement on `tpch_q18/row` confirms 6,600 serial composite-PK prefix probes take `361.15 ms` (`54.7 µs/probe`, ~`46` cost units/probe) vs. `272.82 ms` for a full `120k`-row sequential scan (`2.27 µs/row`, parallelizable across `4–7` workers). Because `EstimateInljCost` underprices each range probe at `19.17` cost units, the CBO selects serial `IndexNestedLoopJoin` over parallel `HashJoin + SeqScan + RuntimeFilter`.
   - Additionally, runtime AQE-2 (`AdaptiveInljProbeOp`, `src/execution/operators/adaptive_join.cpp:141-145`) unconditionally sets `is_unique_point = !inner_spec_.index.has_value() || ...`, misclassifying composite-PK prefix probes as 1-row unique point lookups.

2. **C2 — Columnar `olap/tpch_q18/columnar` (2nd `HashAgg` runs 4.5× slower per row: `3.84 ms` for 26.4k rows vs. `3.89 ms` for 120k rows):**
   - `constraint_rewrites.cpp` (`TryPruneGroupByFunctionalDeps`) correctly prunes Q18's 5-column `GROUP BY` to `GROUP BY o_orderkey` with 4 `ANY_VALUE(...)` carriers (`c_name`, `c_custkey`, `o_orderdate`, `o_totalprice`).
   - However, `HashAgg` (`hash_agg_internal.hpp:59-67,158-230`) uses a single binary check (`spec.func->dynamic_bytes != nullptr`) that conflates **unbounded per-row accumulators** (`STRING_AGG`, `ARRAY_AGG`, which can OOM a single hot group mid-chunk) with **bounded per-group single-value accumulators** (`MIN`, `MAX`, `ANY_VALUE`, which store at most 1 value per group and allocate **0** heap bytes for all fixed-width types).
   - As a result, any `HashAgg` containing `ANY_VALUE`, `MIN`, or `MAX` (even on fixed-width `INT8`/`DATE`/`NUMERIC`) poisons the **entire operator**—disabling Stage-3 column-major `update_batch` for sibling `SUM`/`COUNT`/`AVG` aggregates, locking the already-implemented `UpdateMinMaxBatch`/`CombineMinMaxBatch` out of `HashAgg`, and forcing parallel `Combine` out of `RunBatchCombines()` into scalar `MergeImmediateAggs()`. On top of that, `any_value` currently lacks `update_batch` and `combine_batch` kernels altogether.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **3-Regime LSM INLJ Cost Model (C1-A):**
   - Introduce `CostParameters::inlj_range_probe_setup_cost = 30.0` (empirically calibrated against RockSQL's RocksDB LSM `TxnIterator` seek cost) and teach `CostModel::EstimateInljCost` to distinguish BKA full-key point lookups from non-BKA prefix/range seeks (charging `inlj_range_probe_setup_cost` plus random SST block cost on the first matched row per range seek, and `index_covering_row_cost` for subsequent contiguous rows in the same seek).
   - Keep full-key BKA point-lookup costs **100% unchanged** so all existing OLTP and BKA plans exhibit zero drift.
   - Fix `AdaptiveInljProbeOp::is_unique_point` and snapshot `inlj_range_probe_setup_cost` onto `AdaptiveJoinCostSpec` so runtime AQE-2 mirrors the optimizer cost model.
2. **3-Tier Aggregate Dynamic-Bytes Classification & Batch Accounting (C2-A):**
   - Add `AggDynamicGrowthKind { NONE, BOUNDED_PER_GROUP, UNBOUNDED_PER_ROW }` to `AggregateFunction` and `AggregateKernelSpec`.
   - Gate `HashAgg`'s per-row slow path (`HasUnboundedDynamicBytesAgg`) strictly on `UNBOUNDED_PER_ROW` (`STRING_AGG`, `ARRAY_AGG`), and allow `BOUNDED_PER_GROUP` (`MIN`, `MAX`, `ANY_VALUE`) to execute via Stage-3 vectorized `update_batch` (both grouped and ungrouped, and spilled partition reload in `HashAggSource`) and parallel `RunBatchCombines()`.
   - Make dynamic-byte tracking type-aware (`SpecNeedsDynamicBytesTracking(spec)` returns `false` for fixed-width `MIN`/`MAX`/`ANY_VALUE`, and `true` only for `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`).
   - Extend `AggStateUpdateBatchFn` and `AggStateCombineBatchFn` with an optional `int64_t* out_dynamic_bytes_delta` parameter (`nullptr` when `!SpecNeedsDynamicBytesTracking(spec)`) so varlen/composite `MIN`/`MAX`/`ANY_VALUE` reconcile exact heap byte deltas once per batch/chunk with `OperatorMemoryPool` and preserve 100% `work_mem` spill safety.
3. **Full-Type Vectorized `ANY_VALUE` Kernels & Unlocked `MIN`/`MAX` Batch Kernels (C2-A):**
   - Implement `UpdateAnyValueBatch` and `CombineAnyValueBatch` using `UnifiedVectorFormat` covering all 15 PostgreSQL types (`BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC` with `NormalizeNumericSpec`, `INTERVAL`, `UUID`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`), short-circuiting already-populated groups (`if (st->has_value) continue;`) with zero `Value` boxing or string copies.
   - Wire `out_dynamic_bytes_delta` into `UpdateMinMaxBatch`, `CombineMinMaxBatch`, `UpdateAnyValueBatch`, and `CombineAnyValueBatch`, unlocking vectorized `MIN`/`MAX` inside `HashAgg` as well.

### Non-Goals
- Rewriting `IndexNestedLoopProbeOp` / `PhysicalIndexScan` to reuse `TxnIterator` across outer rows or sort range-probe batches (Approach C1-B — deferred; Q18's 6.6k-row join belongs on parallel `HashJoin`).
- Changing `AnyValueState` or `MinMaxState` from `Value`-based slots to type-specialized dynamic-size POD structs (Approach C2-B — deferred; requires intrusive changes across `AggregateFunction::state_size`, `StreamAgg`, `Window`, and binary spill serialization).
- Adding new SQL GUCs or CLI flags for `inlj_range_probe_setup_cost` (lives on `CostParameters` & `AdaptiveJoinCostSpec` alongside `inlj_probe_setup_cost` — *architect's call*).
- Changing binary partial-state serialization formats (`SerializeAnyValueState` / `SerializeMinMaxState` remain 100% wire-compatible).

### Anti-Goals
- Hardcoding Q18-specific heuristics or disabling INLJ globally (selective small-outer range INLJ like `outer = 1..50` MUST remain INLJ).
- Losing memory tracking or breaking `work_mem` spill triggers for large `TEXT`/`ARRAY`/`STRUCT` `MIN`/`MAX`/`ANY_VALUE` inputs.
- Violating RockSQL's compile firewall (`src/function/` must keep zero `execution/`/`storage/` includes; `src/planner/` must keep zero `optimizer/` includes; 0 SCCs in `scripts/check_layer_deps.py`).

---

## 3. Approaches Considered

| Dimension | Alternatives | Verdict |
| :--- | :--- | :--- |
| **C1 (INLJ)** | **C1-A:** 3-regime LSM cost model (`inlj_range_probe_setup_cost` + first-row random SST block cost) + `AdaptiveInljProbeOp` fix. **vs. C1-B:** C1-A + `TxnIterator` cross-row reuse & batch-sorted range INLJ. | **C1-A selected** — cleanly fixes the optimizer & AQE-2 physical model with low risk; Q18's 6,600-key join belongs on parallel `HashJoin + RF`, not serial INLJ. |
| **C2 (HashAgg)** | **C2-A:** `AggDynamicGrowthKind` 3-tier classification + `out_dynamic_bytes_delta` batch accounting + vectorized `UpdateAnyValueBatch`/`CombineAnyValueBatch` (unlocking `MIN`/`MAX` too). **vs. C2-B:** C2-A + type-specialized unboxed POD state layouts. | **C2-A selected** — fixes the root framework flaw across all queries and aggregate types without breaking static `state_size` or spill serialization contracts. |

---

## 4. Detailed Design

### 4.1 C1-A: 3-Regime LSM INLJ Cost Model & AQE-2 Fix

#### 1. Helper: Exact BKA Point-Lookup Eligibility (`IsBkaPointLookupSpec`)
Mirror `PhysicalIndexScan::IsSinglePointLookupSpec()` (`src/execution/operators/index_scan.cpp:1053-1079`) in a shared template helper (in `src/optimizer/cost_model_logical.cpp` / declared in `src/optimizer/cost_model.hpp`):
```cpp
template <typename ExprT>
[[nodiscard]] bool IsBkaPointLookupSpecT(
    const TableCatalogEntry& table,
    const IndexScanSpecT<ExprT>& spec) noexcept {
  if (spec.ranges.size() != 1u) {
    return false;
  }
  const auto& rng = spec.ranges[0];
  if (!rng.is_point_lookup) {
    return false;
  }
  if (!spec.index.has_value()) {
    return !table.pk_col_indices.empty() &&
           rng.eq_prefix_exprs.size() == table.pk_col_indices.size();
  }
  return spec.index->is_unique &&
         !spec.index->key_columns.empty() &&
         rng.eq_prefix_exprs.size() == spec.index->key_columns.size();
}
```
Exposed as two overloads `CostModel::IsInljBkaPointLookup(table, IndexScanSpec)` and `CostModel::IsInljBkaPointLookup(table, PhysicalIndexScanSpec)`.

#### 2. Calibrated Cost Parameter (`src/optimizer/optimizer_context.hpp` & `src/planner/plan_types.hpp`)
- Add to `CostParameters`:
  ```cpp
  // Per-probe setup overhead for non-BKA INLJ range/prefix seeks (no RocksDB
  // Bloom filter, no batched MultiGet, per-outer-row TxnIterator seek across
  // overlapping LSM levels).
  double inlj_range_probe_setup_cost = 30.0;
  ```
- Sync `AdaptiveJoinCostSpec` (`src/planner/plan_types.hpp`) default initializers to match `CostParameters` (`index_covering_row_cost = 1.2`, `inlj_probe_setup_cost = 10.0`, `inlj_range_probe_setup_cost = 30.0`, `hash_build_row_cost = 1.5`, `hash_probe_row_cost = 1.0`, `spill_io_penalty = 3.0`) so default-constructed `AdaptiveJoinCostSpec{}` instances (e.g. unit tests) have consistent 3× point-vs-range ratios instead of legacy pre-calibration constants, and populate `inlj_range_probe_setup_cost` in `src/optimizer/physical_join_lowering.cpp` from `cp.inlj_range_probe_setup_cost`.

#### 3. 3-Regime `CostModel::EstimateInljCost` (`src/optimizer/cost_model.{hpp,cpp}`)
Extend signature with trailing default parameter `bool is_bka_point_lookup = true` (preserving source compatibility with existing callers/tests):
```cpp
double CostModel::EstimateInljCost(
    const CostEstimate& outer_est, double per_probe_inner_rows,
    bool inner_no_extra_lookup, size_t inner_range_count, double out_rows,
    bool has_residual_filter, const CostParameters& params,
    double inner_table_width_bytes, double inner_index_width_bytes,
    bool is_bka_point_lookup) noexcept {
  const double outer_rows = std::max(0.0, outer_est.rows);
  const double clamped_inner = std::max(0.0, per_probe_inner_rows);
  const double seeks =
      static_cast<double>(std::max<size_t>(1, inner_range_count));
  const double residual_extra =
      has_residual_filter ? params.inlj_residual_row_cost : 0.0;

  double inner_rows_cost = 0.0;
  if (!inner_no_extra_lookup) {
    // Non-covering secondary index lookup: random PK lookup per matched row.
    const double row_factor =
        params.random_page_cost * WidthFactor(inner_table_width_bytes, params) +
        residual_extra;
    inner_rows_cost = clamped_inner * row_factor;
  } else if (is_bka_point_lookup) {
    // Full-key BKA point lookup (PK or covering unique secondary index):
    // batched sorted MultiGet + Bloom filter — unchanged from baseline.
    const double row_factor =
        params.index_covering_row_cost *
            WidthFactor(inner_index_width_bytes, params) +
        residual_extra;
    inner_rows_cost = clamped_inner * row_factor;
  } else {
    // Non-BKA clustered-PK prefix or covering secondary-index range seek:
    // the first matched row per seek pays random SST block read/decompression
    // (`random_page_cost * WidthFactor`), while subsequent contiguous rows
    // within the same seek pay `index_covering_row_cost * WidthFactor`.
    const double wf = WidthFactor(inner_index_width_bytes, params);
    const double first_rows = std::min(clamped_inner, seeks);
    const double cont_rows = std::max(0.0, clamped_inner - first_rows);
    inner_rows_cost =
        first_rows * (params.random_page_cost * wf + residual_extra) +
        cont_rows * (params.index_covering_row_cost * wf + residual_extra);
  }

  const double setup_per_seek = is_bka_point_lookup
                                    ? params.inlj_probe_setup_cost
                                    : params.inlj_range_probe_setup_cost;
  const double per_probe_cost = inner_rows_cost + setup_per_seek * seeks;
  return outer_est.cost + outer_rows * per_probe_cost +
         std::max(0.0, out_rows) * params.join_output_row_cost;
}
```
Both `src/optimizer/inlj_selection.cpp` (`BuildBestInljCandidate`) and `src/optimizer/cost_model_physical.cpp` (`PhysicalPlanKind::INDEX_NESTED_LOOP_JOIN`) compute `is_bka_point_lookup = CostModel::IsInljBkaPointLookup(*table, spec)` and pass it explicitly.

#### 4. Runtime AQE-2 Fix (`src/execution/operators/adaptive_join.cpp:140-154`)
- Fix `is_unique_point` to check `inner_spec_.ranges[0].is_point_lookup` AND full key-column arity for **both** PK (`eq_prefix_exprs.size() == inner_table_->pk_col_indices.size()`) and unique secondary indexes (`is_unique && eq_prefix_exprs.size() == key_columns.size()`).
- Mirror the 3-regime setup & first-row random-block cost using `cp.inlj_probe_setup_cost` vs `cp.inlj_range_probe_setup_cost`, and check `no_extra_lookup = !inner_spec_.index.has_value() || inner_spec_.is_covering` (fixing a secondary bug where PK probes had `inner_spec_.is_covering == false` in `AdaptiveInljProbeOp`).

---

### 4.2 C2-A: `AggDynamicGrowthKind`, Batch Dynamic-Bytes Accounting & Vectorized `ANY_VALUE`

#### 1. `AggregateFunction` Contract (`src/function/aggregate_function.hpp` & `src/function/function_registry.cpp`)
- Add enum:
  ```cpp
  enum class AggDynamicGrowthKind : uint8_t {
    NONE = 0,               // Fixed-size state (`count`, `sum`, `avg`, `bool_and`, `bool_or`)
    BOUNDED_PER_GROUP = 1,  // At most 1 owned value per group (`min`, `max`, `any_value`)
    UNBOUNDED_PER_ROW = 2,  // Grows unboundedly per input row (`string_agg`, `array_agg`)
  };
  ```
- Add `AggDynamicGrowthKind dynamic_growth = AggDynamicGrowthKind::NONE;` to both `AggregateFunction` and `AggregateKernelSpec` (copied in `FunctionRegistry::TryAttachAggregateKernel`).
- Extend batch callback signatures with a trailing optional output pointer `int64_t* out_dynamic_bytes_delta`:
  ```cpp
  using AggStateUpdateBatchFn = Status (*)(
      const AggregateExecSpec& spec, const std::vector<const Vector*>& arg_vecs,
      size_t input_row_count, const uint32_t* row_indices, size_t count,
      uint8_t* const* group_states, uint8_t* single_state, size_t state_offset,
      int64_t* out_dynamic_bytes_delta);

  using AggStateCombineBatchFn = Status (*)(
      const AggregateExecSpec& spec, const uint8_t* const* src_group_states,
      uint8_t* const* dst_group_states, size_t count, size_t state_offset,
      int64_t* out_dynamic_bytes_delta);
  ```
  - **Contract:** When `out_dynamic_bytes_delta != nullptr`, the batch kernel accumulates the exact signed net change in `EstimateValueHeapBytes` across all mutated states in this batch into `*out_dynamic_bytes_delta` (adding to the caller's value, or caller initializes `int64_t delta = 0;` before calling). Fixed-size kernels (`count`, `sum`, `avg`, `bool_and`, `bool_or`) simply ignore `out_dynamic_bytes_delta` (`(void)out_dynamic_bytes_delta`).

#### 2. `HashAggState::ApplyTrackedAggDynamicBytesDelta` & Classification Helpers (`hash_agg_distinct_operators.hpp`, `hash_agg_state.cpp`, `hash_agg_internal.hpp`)
- Add `void HashAggState::ApplyTrackedAggDynamicBytesDelta(int64_t delta) noexcept`:
  - `if (delta > 0)`: `tracked_agg_dynamic_bytes += udelta; tracker.Reserve(udelta);`
  - `if (delta < 0)`: `const uint64_t release = std::min(udelta, tracked_agg_dynamic_bytes); tracked_agg_dynamic_bytes -= release; tracker.Release(release);`
  - (Exact signed counterpart to `AdjustTrackedAggDynamicBytes(before, after)`.)
- Add type-aware helpers in `hash_agg_internal.hpp`:
  - `TypeHasDynamicHeapBytes(TypeId id) noexcept`: returns `true` iff `id` is `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, or `STRUCT`.
  - `SpecNeedsDynamicBytesTracking(const AggregateExecSpec& spec) noexcept`:
    - `false` if `spec.func == nullptr || spec.func->dynamic_bytes == nullptr || spec.func->dynamic_growth == AggDynamicGrowthKind::NONE`.
    - If `BOUNDED_PER_GROUP`: returns `TypeHasDynamicHeapBytes(spec.return_type.id)`.
    - If `UNBOUNDED_PER_ROW`: returns `true`.
  - `HasUnboundedDynamicBytesAgg(const std::vector<AggregateExecSpec>& specs) noexcept`: returns `true` iff any spec has `spec.func != nullptr && spec.func->dynamic_growth == AggDynamicGrowthKind::UNBOUNDED_PER_ROW`.
- Update `ClassifyCombineModes`, `MergeImmediateAggs`, and `RunBatchCombines` in `hash_agg_internal.hpp`:
  - Batch-combinable predicate: `spec.func != nullptr && spec.func->combine_batch != nullptr && spec.func->dynamic_growth != AggDynamicGrowthKind::UNBOUNDED_PER_ROW`.
  - `RunBatchCombines(HashAggState* dst_state, src_states, dst_states)` (takes non-const `HashAggState* dst_state` so it can pass `&delta` when `SpecNeedsDynamicBytesTracking(spec)` and call `dst_state->ApplyTrackedAggDynamicBytesDelta(delta)` once per aggregate column!).
  - `MergeImmediateAggs` handles only aggregates NOT matching the batch-combinable predicate (`STRING_AGG`, `ARRAY_AGG`, or any custom aggregate without `combine_batch`).

#### 3. `HashAggSink`, `HashAggSource`, `HashAggCombine`, and `PhysicalStreamAgg` Integration
- **`HashAggSink::Consume` (`src/execution/operators/hash_agg_sink.cpp`):**
  - Replace `const bool has_dynamic_agg = HasDynamicBytesAgg(state_->agg_specs);` with `const bool has_unbounded_dynamic_agg = HasUnboundedDynamicBytesAgg(state_->agg_specs);`.
  - **Ungrouped fast path (`!has_distinct_agg && !has_unbounded_dynamic_agg`)**: for each `j` with `update_batch != nullptr`, pass `int64_t delta = 0; int64_t* delta_ptr = SpecNeedsDynamicBytesTracking(spec) ? &delta : nullptr;` and apply `state_->ApplyTrackedAggDynamicBytesDelta(delta)` after `update_batch`. If `state_->tracked_agg_dynamic_bytes > 0 && !state_->spill_dir.empty() && state_->tracker.ShouldSpill()`, invoke `SpillUngroupedGlobalToPartial(...)` cleanly just like the per-row path.
  - **Grouped Stage-3 batch path (`!has_unbounded_dynamic_agg`)**: for each `j` with `!spec.is_distinct && spec.func->update_batch != nullptr`, pass `delta_ptr` when `SpecNeedsDynamicBytesTracking(spec)`, apply `state_->ApplyTrackedAggDynamicBytesDelta(delta)` right after `update_batch`, and accumulate `int64_t chunk_dynamic_delta` across the chunk.
  - **Deterministic Post-Stage-3 Spill Policy (`HashAggSink::Consume`):**
    After Stage 3 finishes on a non-empty resident set (`!state_->spill_dir.empty() && state_->group_keys->RowCount() > 0 && state_->tracker.ShouldSpill()`):
    1. Compute `const uint64_t eff_wm = state_->tracker.EffectiveWorkMemBytes();` and `const uint64_t dyn_flush_threshold = (eff_wm > 0u) ? (eff_wm / 2u) : (state_->tracker.UsedBytes() / 2u);`.
    2. If `!has_distinct_agg && chunk_dynamic_delta > 0 && state_->tracked_agg_dynamic_bytes > 0 && state_->tracked_agg_dynamic_bytes >= dyn_flush_threshold`: flush resident groups via `SpillResidentGroupsToPartialPartitions(...)` + `DestroyActiveGroups()` (setting `state_->spilled = true; state_->resident_flushed_to_partial = true;`), reclaiming large varlen/composite `BOUNDED_PER_GROUP` payloads cleanly under tight `work_mem` (or global pool pressure).
    3. Otherwise, if `state_->sink_partitions.empty()`: call `init_sink_partitions()` (single-pass Partition-Freeze), avoiding unnecessary partial-state flushes when group-key cardinality rather than short `ANY_VALUE`/`MIN`/`MAX` strings drove the spill.
- **`LoadSingleHashAggPartition` (`src/execution/operators/hash_agg_source.cpp`):**
  - Replace `HasDynamicBytesAgg` with `HasUnboundedDynamicBytesAgg`, pass `delta_ptr` in Stage-3 `update_batch`, apply `state->ApplyTrackedAggDynamicBytesDelta(delta)`, and keep its existing Partition-Freeze `freeze_partition()` guard (lines 486-490), matching `STRING_AGG`/`ARRAY_AGG` in `LoadSingleHashAggPartition` today (no depth-parameterized partial-agg eviction needed).
- **`HashAggCombine` (`src/execution/operators/hash_agg_combine.cpp`):**
  - Both Case 2b (`CombineAndFinalize` line 351) and parallel Phase 2 (`CombineAndFinalizeTypedParallel` line 795) call `RunBatchCombines(state_.get(), ...)` / `RunBatchCombines(ps.get(), ...)` which reconciles varlen `BOUNDED_PER_GROUP` byte deltas once per batch!
  - In Case 2b (serial combine across workers): check `if (!state_->spilled && !state_->spill_dir.empty() && state_->group_keys->RowCount() > 0 && state_->tracker.ShouldSpill()) { EnsurePartialAggPartitions(state_.get()); state_->spilled = true; }` right after `RunBatchCombines` so subsequent workers respect `work_mem`! (In Phase 2, `FinalizeActiveGroupsToResults` runs immediately after `RunBatchCombines` and frees the partition state!)
- **`PhysicalStreamAgg` (`src/execution/operators/stream_agg.cpp:824-857`):**
  - Update its `update_batch` calls to pass `/*out_dynamic_bytes_delta=*/nullptr` (it already brackets single-group `update_batch` with `before`/`after` `dynamic_bytes()`, or even better: skip `before`/`after` when `!SpecNeedsDynamicBytesTracking(spec)`!).

#### 4. Vectorized `UpdateAnyValueBatch`, `CombineAnyValueBatch`, and Delta-Aware `UpdateMinMaxBatch`/`CombineMinMaxBatch` (`src/execution/functions/aggregate_kernels.cpp`)
- **`UpdateAnyValueBatch`:**
  - Early exit if `count == 0` or `IsAllNullArgVector(*arg_vecs[0])`.
  - `UnifiedVectorFormat fmt; vec.ToUnifiedFormat(input_row_count, &fmt);`
  - **Single-target mode (`group_states == nullptr`)**: if `st->has_value`, return `Ok()` immediately in O(1)! Otherwise scan `i in [0..count)` for the **first** non-NULL element, set `st->val`, `st->payload_bytes`, `st->has_value = true`, add `st->payload_bytes` to `*out_dynamic_bytes_delta` if non-null, and return immediately!
  - **Grouped scatter mode (`group_states != nullptr`)**: hoist `switch (vec.type().id)` strictly outside the `i in [0..count)` loop:
    - For every fixed-width type (`BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC` with `NormalizeNumericSpec`, `INTERVAL`, `UUID`):
      ```cpp
      for (size_t i = 0; i < count; ++i) {
        auto* st = reinterpret_cast<AnyValueState*>(group_states[i] + state_offset);
        if (st->has_value) {
          continue;  // Hot 1-byte short-circuit on duplicate group rows!
        }
        const size_t r = (row_indices != nullptr) ? row_indices[i] : i;
        const uint32_t phys = sel[r];
        if (!all_valid && !fmt.IsValid(phys)) {
          continue;
        }
        st->val = make_val_fn(data[phys]);
        st->payload_bytes = 0;
        st->has_value = true;
      }
      ```
      Notice: checking `if (st->has_value) continue;` **before** reading `sel[r]` / `fmt.IsValid(phys)` / `data[phys]` skips 75%+ of rows in Q18 without even touching the input vector's validity or data buffers!
    - For varlen types (`TEXT`, `BYTEA`, `JSONB`): same `if (st->has_value) continue;` fast skip, reads `std::string_view sv = data[phys]`, sets `st->val = make_val_fn(sv)`, `st->payload_bytes = sv.size()`, `st->has_value = true`, and accumulates `delta += static_cast<int64_t>(sv.size())` (added to `*out_dynamic_bytes_delta` once at loop end!).
    - For composite types (`ARRAY`, `STRUCT`): same `if (st->has_value) continue;` fast skip, uses logical index `r` for `vec.GetValue(r)` (so `DICTIONARY` selections apply once, matching `UpdateMinMaxBatch`), sets `st->payload_bytes = EstimateValueHeapBytes(st->val)`, `st->has_value = true`, accumulates `delta`.
- **`CombineAnyValueBatch`:**
  - Loops `i in [0..count)`:
    ```cpp
    auto* dst = reinterpret_cast<AnyValueState*>(dst_group_states[i] + state_offset);
    if (dst->has_value) {
      continue;
    }
    const auto* src = reinterpret_cast<const AnyValueState*>(src_group_states[i] + state_offset);
    if (!src->has_value) {
      continue;
    }
    dst->val = src->val;
    dst->payload_bytes = src->payload_bytes;
    dst->has_value = true;
    delta += static_cast<int64_t>(dst->payload_bytes);
    ```
    Applies `delta` once at loop end if `out_dynamic_bytes_delta != nullptr`.
- **`UpdateMinMaxBatch` & `CombineMinMaxBatch`:**
  - Add `int64_t* out_dynamic_bytes_delta` parameter; for fixed-width types (`BOOLEAN`..`UUID`), zero overhead (`out_dynamic_bytes_delta` untouched); for `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` (and `CombineMinMaxBatch` when `out_dynamic_bytes_delta != nullptr`), accumulate `static_cast<int64_t>(new_bytes) - static_cast<int64_t>(old_bytes)` ONLY when `st->val` actually changes!
- **`AttachAggregateKernels` (`aggregate_kernels.cpp:2528-2677`):**
  - `count`, `sum`, `avg`, `bool_and`, `bool_or`: `.dynamic_growth = AggDynamicGrowthKind::NONE`
  - `min`, `max`: `.dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP`
  - `any_value`: `.dynamic_growth = AggDynamicGrowthKind::BOUNDED_PER_GROUP`, `.update_batch = &UpdateAnyValueBatch`, `.combine_batch = &CombineAnyValueBatch`
  - `string_agg`, `array_agg`: `.dynamic_growth = AggDynamicGrowthKind::UNBOUNDED_PER_ROW`

---

## 5. Verification Plan

1. **Unit & Integration Tests:**
   - **Optimizer & AQE-2 (`tests/unit/inlj_test.cpp`, `tests/unit/optimizer_context_rewrite_loop_test.cpp`, `tests/unit/adaptive_query_exec_test.cpp`):**
     - Verify `EstimateInljCost` produces identical costs for `is_bka_point_lookup = true`, and higher range-seek + random-block cost for `is_bka_point_lookup = false`.
     - Verify Q18-shaped composite-PK prefix join (`orders` 3k–6.6k rows joining `lineitem(l_orderkey, l_linenumber)` 120k rows) chooses `HashJoin` over `IndexNestedLoopJoin`, while small-outer composite-PK prefix joins (`outer <= 20`) and full-PK BKA point lookups still choose `IndexNestedLoopJoin`.
     - Verify `AdaptiveInljProbeOp` classifies composite-PK prefix probes as `is_unique_point == false` and switches to `HashJoin` under underestimation.
     - Run all existing optimizer/INLJ/DPhyp/AQE/BKA unit & integration tests (zero regressions!).
   - **`HashAgg` & `ANY_VALUE`/`MIN`/`MAX` (`tests/unit/agg_radix_sort_test.cpp`, `tests/unit/vector_exec_test.cpp` or `tests/integration/agg_join_spill_test.cpp`):**
     - Test `UpdateAnyValueBatch` & `CombineAnyValueBatch` across all 15 types (`BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC`, `INTERVAL`, `UUID`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`), including `NULL`s, `DICTIONARY` vectors, `FILTER (WHERE ...)`, single-target ungrouped mode, grouped scatter mode, and exact `out_dynamic_bytes_delta` reconciliation.
     - Test `HashAgg` with mixed `SUM` + `ANY_VALUE(varlen)` + `MIN(varlen)` + `MAX(fixed)` under tight `work_mem` spill (verifying exact `tracked_agg_dynamic_bytes` release, spill triggering, and zero memory leak under `OperatorMemoryPool` + ASan+UBSan).
     - Test `STRING_AGG` / `ARRAY_AGG` hot-group spill remains 100% intact.
2. **Sanitizers & Static Checks:**
   - Default + `asan-ubsan` on affected unit/integration suites; `python3 -B scripts/check_layer_deps.py` (0 SCCs, 0 firewall violations); 0 compiler warnings under `-Wall -Wextra -Wpedantic`.
3. **`-O3` OLAP Benchmark & Profile Verification:**
   - Run full `olap/` suite vs `benchmarks/baselines/opt-olap-pax.json`, verifying 100% Row vs Columnar result parity, 0 regressions, major speedup on `olap/tpch_q18/row` (switching from 122 ms serial INLJ to parallel `HashJoin`) and `olap/tpch_q18/columnar` (2nd `HashAgg` vectorized speedup), and save new baseline `benchmarks/baselines/opt-olap-q18-hashagg.json`.

---

## 6. Open Calls Left to Builder (or Overrideable by User)

- `inlj_range_probe_setup_cost = 30.0` is calibrated directly from `tpch_q18/row`'s measured LSM seek-to-scan ratio (`46.0` cost units/probe vs `44.52` modeled) and lives on `CostParameters` / `AdaptiveJoinCostSpec` without adding a new SQL GUC/CLI flag unless requested.
- `StreamAgg` may either keep its existing `before`/`after` `dynamic_bytes()` check around single-group `update_batch` (passing `out_dynamic_bytes_delta = nullptr`) or gate it on `SpecNeedsDynamicBytesTracking(spec)` to avoid fixed-width calls.
