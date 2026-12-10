# 3-Regime LSM INLJ Cost Model & Bounded-Dynamic-Bytes HashAgg Vectorization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate Q18 row-store's mispriced serial composite-PK range INLJ (`122.3 ms`) via a calibrated 3-regime LSM INLJ cost model + AQE-2 alignment, and eliminate Q18 columnar's scalar `HashAgg` bottleneck by introducing 3-tier `AggDynamicGrowthKind` classification, batch-granularity dynamic-byte accounting, vectorized `ANY_VALUE`, and unlocked `MIN`/`MAX` batch paths in `HashAgg`.

**Architecture:** Part C1-A adds `CostParameters::inlj_range_probe_setup_cost = 30.0`, `CostModel::IsInljBkaPointLookup`, and 3-regime pricing in `CostModel::EstimateInljCost` (charging random SST block cost on the first matched row per non-BKA range seek while leaving full-key BKA point lookups untouched), and syncs `AdaptiveJoinCostSpec` defaults + fixes `AdaptiveInljProbeOp::is_unique_point` and `no_extra_lookup`. Part C2-A introduces `AggDynamicGrowthKind { NONE, BOUNDED_PER_GROUP, UNBOUNDED_PER_ROW }` on `AggregateFunction`, appends optional `int64_t* out_dynamic_bytes_delta` to `update_batch`/`combine_batch`, gates `HashAgg`'s per-row slow path strictly on `UNBOUNDED_PER_ROW`, implements full-15-type `UnifiedVectorFormat` `UpdateAnyValueBatch` / `CombineAnyValueBatch` (with 1-byte `st->has_value` fast skip), and adds delta-aware tracking to `UpdateMinMaxBatch`/`CombineMinMaxBatch` and all `HashAgg` batch call sites.

**Tech Stack:** C++20, GoogleTest (`rocksql_engine_unit_tests`, `rocksql_execution_tests`, `rocksql_integration_tests`), ASan+UBSan, `scripts/check_layer_deps.py`, `benchmarks/bench.py`.

**Spec:** [docs/superpowers/specs/2026-12-10-inlj-cost-and-hashagg-vectorization-design.md](../specs/2026-12-10-inlj-cost-and-hashagg-vectorization-design.md)

## Global Constraints

- **Compile firewall:** `src/function/` MUST keep zero `execution/`/`storage/` includes; `src/planner/` MUST keep zero `optimizer/` includes; `python3 -B scripts/check_layer_deps.py` must pass with 0 SCCs and 0 violations.
- **Zero compiler warnings:** Build cleanly under `-Wall -Wextra -Wpedantic`.
- **Code style:** RockSQL conventions — logical blank lines between phases, detailed comments explaining cost physics, spill thresholds, and type handling; zero `dynamic_cast`, zero new `thread_local`.
- **BKA zero-drift invariant:** Full-key PK and unique secondary-index BKA point lookups (`is_bka_point_lookup == true`) must keep the exact baseline `EstimateInljCost` formula (`inlj_probe_setup_cost = 10.0`, `index_covering_row_cost = 1.2`).
- **Spill & serialization compatibility:** Keep `SerializeAnyValueState` / `SerializeMinMaxState` binary formats 100% unchanged; keep `OperatorMemoryPool` / `tracked_agg_dynamic_bytes` accounting exact (zero leaks, zero underflow) across normal, spilled, and parallel-combined `HashAgg`.
- **Sanitizer cleanliness:** All touched unit/integration tests must pass under default build and `asan-ubsan`.

## Review Focus

- **Selective small-outer range INLJ must still choose INLJ:** Increasing non-BKA range setup cost to `30.0` + first-row random-block cost must NOT flip small-outer range joins (`outer = 1..50`, e.g., `inlj_test.cpp`) away from `IndexNestedLoopJoin`, while Q18-shaped `3,000..6,600`-row composite-PK prefix probes must switch to `HashJoin` (pinned in Task 1 `inlj_test.cpp`).
- **Composite-PK AQE-2 misprediction switch:** `AdaptiveInljProbeOp` must classify composite-PK prefix probes (`eq_prefix_exprs.size() < pk_col_indices.size()`) as `is_unique_point == false` and switch to `HashJoin` when actual outer cardinality spikes (pinned in Task 1 `adaptive_query_exec_test.cpp`).
- **`ANY_VALUE` & `MIN`/`MAX` `DICTIONARY` vectors, `NULL`s, and `NUMERIC(0,0)`:** `UpdateAnyValueBatch` must use logical row index `r` for `ARRAY`/`STRUCT` `vec.GetValue(r)` (so `DICTIONARY` selections apply once), normalize unparameterized `NUMERIC` via `NormalizeNumericSpec`, and handle all-NULL / sparse `row_indices` / `FILTER` vectors identically to scalar `UpdateAnyValueState` (pinned in Task 2 `agg_radix_sort_test.cpp`).
- **Tight `work_mem` large-blob `BOUNDED_PER_GROUP` spill reclamation:** When existing resident groups receive huge varlen/composite values (`ANY_VALUE`/`MIN`/`MAX`) causing `tracked_agg_dynamic_bytes >= dyn_flush_threshold` under tight `work_mem`, `HashAggSink` Stage 3 must flush via `SpillResidentGroupsToPartialPartitions` + `DestroyActiveGroups()` and release `tracked_agg_dynamic_bytes` cleanly without corrupting `OperatorMemoryPool` (pinned in Task 2 `agg_radix_sort_test.cpp`).
- **`STRING_AGG` / `ARRAY_AGG` hot-group spill preservation:** Moving `MIN`/`MAX`/`ANY_VALUE` to `BOUNDED_PER_GROUP` must leave `UNBOUNDED_PER_ROW` (`STRING_AGG`, `ARRAY_AGG`) per-row hot-group spilling and `MergeImmediateAggs` 100% intact (pinned in Task 2 `agg_radix_sort_test.cpp` and `agg_join_spill_test.cpp`).

---

### Task 1: 3-Regime LSM INLJ Cost Model & AQE-2 Alignment (C1-A)

**Files:**
- Modify: `src/optimizer/optimizer_context.hpp`
- Modify: `src/optimizer/cost_model.hpp`
- Modify: `src/optimizer/cost_model_logical.cpp`
- Modify: `src/optimizer/cost_model_physical.cpp`
- Modify: `src/optimizer/inlj_selection.cpp`
- Modify: `src/optimizer/physical_join_lowering.cpp`
- Modify: `src/planner/plan_types.hpp`
- Modify: `src/execution/operators/adaptive_join.cpp`
- Test: `tests/unit/optimizer_context_rewrite_loop_test.cpp`, `tests/unit/inlj_test.cpp`, `tests/unit/adaptive_query_exec_test.cpp`

**Interfaces:**
- Consumes: Existing `CostParameters`, `IndexScanSpecT<ExprT>`, `PhysicalIndexNestedLoopJoinNode`, `AdaptiveInljProbeOp`.
- Produces:
  - `CostParameters::inlj_range_probe_setup_cost = 30.0` (`src/optimizer/optimizer_context.hpp`).
  - `AdaptiveJoinCostSpec` synced defaults (`index_covering_row_cost = 1.2`, `inlj_probe_setup_cost = 10.0`, `inlj_range_probe_setup_cost = 30.0`, `hash_build_row_cost = 1.5`, `hash_probe_row_cost = 1.0`, `spill_io_penalty = 3.0`) (`src/planner/plan_types.hpp`).
  - `CostModel::IsInljBkaPointLookup(const TableCatalogEntry&, const IndexScanSpec&)` and `PhysicalIndexScanSpec` overload (`src/optimizer/cost_model.hpp`, `cost_model_logical.cpp`).
  - `CostModel::EstimateInljCost(..., bool is_bka_point_lookup = true)` (`src/optimizer/cost_model.hpp`, `cost_model_logical.cpp`).

- [ ] **Step 1: Write failing unit tests for 3-regime `EstimateInljCost`, Q18-shaped composite-PK join plan crossover, and AQE-2 composite-PK detection**

Add tests:
1. In `tests/unit/optimizer_context_rewrite_loop_test.cpp`: `InljCostDistinguishesBkaPointLookupFromRangeSeek` — asserts `EstimateInljCost(..., /*is_bka_point_lookup=*/true)` equals exact baseline (`outer.cost + outer.rows * (10.0 + 4.0 * 1.2 * WF) + out_rows * 0.2`), while `is_bka_point_lookup = false` charges `inlj_range_probe_setup_cost (30.0)` + `1.0 * random_page_cost * WF` + `(per_probe - 1.0) * index_covering_row_cost * WF` (verify `44.52` per-probe ratio on `WidthFactor(180B)` and `per_probe = 4.0`).
2. In `tests/unit/inlj_test.cpp`: `CompositePkPrefixJoinSwitchesToHashJoinAtMediumOuterAndKeepsInljAtSmallOuter` — creates `orders(o_orderkey INT PRIMARY KEY, o_tag INT)` (6,000 rows) and wide `lineitem(l_orderkey INT, l_linenumber INT, l_qty INT, l_pad TEXT, PRIMARY KEY (l_orderkey, l_linenumber))` (24,000 rows, ~180 B rows), runs `ANALYZE`:
   - Selective outer (`WHERE o.o_orderkey <= 10`): asserts plan picks `IndexNestedLoopJoin`.
   - Broad Q18-shaped outer (`WHERE o.o_orderkey <= 3000`, ~50% of orders, 12k lineitems): asserts plan picks `HashJoin` and NOT `IndexNestedLoopJoin`, and verifies exact query results.
3. In `tests/unit/adaptive_query_exec_test.cpp`: `Aqe2SwitchesCompositePkPrefixInljToHashJoin` — verifies `AdaptiveInljProbeOp` probing a composite PK `(k1, k2)` on prefix `k1` (where `actual_outer` exceeds `estimated_outer * 4.0`) treats `is_unique_point == false` and switches cleanly to the `HashJoin` fallback with exact output parity.

- [ ] **Step 2: Build and run targeted tests to confirm RED failure**

Run: `cmake --build build --target rocksql_engine_unit_tests -j8 && ./build/rocksql_engine_unit_tests --gtest_filter="OptimizerContextRewriteLoopTest.InljCostDistinguishesBkaPointLookupFromRangeSeek:InljTest.CompositePkPrefixJoinSwitchesToHashJoinAtMediumOuterAndKeepsInljAtSmallOuter:AdaptiveQueryExecTest.Aqe2SwitchesCompositePkPrefixInljToHashJoin"`
Expected: FAIL (compile error on `inlj_range_probe_setup_cost` / 10-arg `EstimateInljCost`, or plan mismatch).

- [ ] **Step 3: Implement 3-regime LSM INLJ cost model and AQE-2 fix**

Implement Spec §4.1 verbatim across:
1. `src/optimizer/optimizer_context.hpp`: add `double inlj_range_probe_setup_cost = 30.0;` to `CostParameters`.
2. `src/planner/plan_types.hpp`: sync `AdaptiveJoinCostSpec` defaults to `CostParameters` (`1.2`, `10.0`, `30.0`, `1.5`, `1.0`, `3.0`).
3. `src/optimizer/cost_model.hpp` & `src/optimizer/cost_model_logical.cpp`: add `IsInljBkaPointLookup` (both `IndexScanSpec` and `PhysicalIndexScanSpec` overloads) and update `EstimateInljCost` with trailing `bool is_bka_point_lookup = true` implementing the 3-regime formula.
4. `src/optimizer/inlj_selection.cpp` & `src/optimizer/cost_model_physical.cpp`: pass `CostModel::IsInljBkaPointLookup(*table, spec)` into `EstimateInljCost`.
5. `src/optimizer/physical_join_lowering.cpp`: copy `cp.inlj_range_probe_setup_cost` onto `adaptive_cost_spec.inlj_range_probe_setup_cost`.
6. `src/execution/operators/adaptive_join.cpp`: fix `is_unique_point` to check `inner_spec_.ranges[0].is_point_lookup` + full key arity for both PK and unique secondary indexes, fix `no_extra_lookup = !inner_spec_.index.has_value() || inner_spec_.is_covering`, and mirror the 3-regime setup (`inlj_probe_setup_cost` vs `inlj_range_probe_setup_cost`) and first-row random-block cost.

- [ ] **Step 4: Run all optimizer/INLJ/BKA/AQE tests (default + ASan+UBSan) and layer dependency check**

Run:
- `cmake --build build --target rocksql_engine_unit_tests rocksql_execution_tests -j8`
- `./build/rocksql_engine_unit_tests --gtest_filter="InljTest.*:OptimizerContextRewriteLoopTest.*:AdaptiveQueryExecTest.*:PhysicalExprTest.*:DphypParetoJoinOrderTest.*:CostModelFkTest.*:OptimizerTest.*:RangeAsofJoinRfTest.*"`
- `./build/rocksql_execution_tests --gtest_filter="StorageExecBkaTest.*"`
- `cmake --build build-asan --target rocksql_engine_unit_tests rocksql_execution_tests -j8 && ctest --preset asan-ubsan -R "^(InljTest|OptimizerContextRewriteLoopTest|AdaptiveQueryExecTest|StorageExecBkaTest)\."`
- `python3 -B scripts/check_layer_deps.py`
Expected: 100% PASS, 0 compiler warnings, 0 SCCs.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/optimizer/optimizer_context.hpp src/optimizer/cost_model.hpp src/optimizer/cost_model_logical.cpp src/optimizer/cost_model_physical.cpp src/optimizer/inlj_selection.cpp src/optimizer/physical_join_lowering.cpp src/planner/plan_types.hpp src/execution/operators/adaptive_join.cpp tests/unit/optimizer_context_rewrite_loop_test.cpp tests/unit/inlj_test.cpp tests/unit/adaptive_query_exec_test.cpp
git commit -m "perf(optimizer): model 3-regime LSM INLJ range-probe costs and fix AQE-2 composite-PK detection"
```

---

### Task 2: `AggDynamicGrowthKind` Batch Accounting, Vectorized `ANY_VALUE` & Unlocked `MIN`/`MAX` in `HashAgg` (C2-A)

**Files:**
- Modify: `src/function/aggregate_function.hpp`
- Modify: `src/function/function_registry.cpp`
- Modify: `src/execution/functions/aggregate_kernels.cpp`
- Modify: `src/execution/operators/hash_agg_distinct_operators.hpp`
- Modify: `src/execution/operators/hash_agg_internal.hpp`
- Modify: `src/execution/operators/hash_agg_state.cpp`
- Modify: `src/execution/operators/hash_agg_sink.cpp`
- Modify: `src/execution/operators/hash_agg_source.cpp`
- Modify: `src/execution/operators/hash_agg_combine.cpp`
- Modify: `src/execution/operators/stream_agg.cpp`
- Test: `tests/unit/agg_radix_sort_test.cpp`

**Interfaces:**
- Consumes: Existing `AggregateFunction`, `AggregateKernelSpec`, `HashAggState`, `OperatorMemoryPool::EffectiveWorkMemBytes()`, `UnifiedVectorFormat`, `EstimateValueHeapBytes`, `NormalizeNumericSpec`.
- Produces:
  - `enum class AggDynamicGrowthKind : uint8_t { NONE = 0, BOUNDED_PER_GROUP = 1, UNBOUNDED_PER_ROW = 2 };`
  - `AggregateFunction::dynamic_growth` & `AggregateKernelSpec::dynamic_growth`.
  - Updated `AggStateUpdateBatchFn` / `AggStateCombineBatchFn` with trailing `int64_t* out_dynamic_bytes_delta`.
  - `HashAggState::ApplyTrackedAggDynamicBytesDelta(int64_t delta) noexcept`.
  - `TypeHasDynamicHeapBytes(TypeId)`, `SpecNeedsDynamicBytesTracking(const AggregateExecSpec&)`, `HasUnboundedDynamicBytesAgg(const std::vector<AggregateExecSpec>&)`.
  - `RunBatchCombines(HashAggState* dst_state, std::span<const uint8_t* const> src_states, std::span<uint8_t* const> dst_states)`.
  - `UpdateAnyValueBatch` and `CombineAnyValueBatch` attached to `"any_value"`.

- [ ] **Step 1: Write failing unit tests for `ANY_VALUE` batch kernels (all 15 types + `DICTIONARY` + `NULL` + delta tracking), `MIN`/`MAX` delta tracking, and tight-`work_mem` `BOUNDED_PER_GROUP` spill reclamation**

Update and add tests in `tests/unit/agg_radix_sort_test.cpp`:
1. Update existing kernel-registration check (`agg_radix_sort_test.cpp:114-121`) so `"any_value"` is now asserted to have non-null `update_batch` and `combine_batch` AND `dynamic_growth == AggDynamicGrowthKind::BOUNDED_PER_GROUP`, `"min"`/`"max"` have `BOUNDED_PER_GROUP`, `"string_agg"`/`"array_agg"` have `UNBOUNDED_PER_ROW`, and the 5 fixed aggregates (`count`, `sum`, `avg`, `bool_and`, `bool_or`) have `NONE`. Update existing direct `update_batch`/`combine_batch` calls in `agg_radix_sort_test.cpp` to pass trailing `/*out_dynamic_bytes_delta=*/nullptr`.
2. Add `AnyValueBatchAndCombineParityAll15TypesAndDeltaTracking`: exercises `UpdateAnyValueBatch` (single-target ungrouped + grouped scatter + sparse `row_indices` + `DICTIONARY` vectors + all-NULL + `NUMERIC(0,0)`) and `CombineAnyValueBatch` across all 15 PG types (`BOOLEAN`, `INT4`, `DATE`, `INT8`, `TIMESTAMP`, `TIMESTAMPTZ`, `FLOAT8`, `NUMERIC`, `INTERVAL`, `UUID`, `TEXT`, `BYTEA`, `JSONB`, `ARRAY`, `STRUCT`), verifying bit-exact parity with scalar `UpdateAnyValueState`/`CombineAnyValueState` AND exact `out_dynamic_bytes_delta` matching `sum(DynamicBytesAnyValueState)` (`0` for fixed-width types, exact byte sum for varlen/composite).
3. Add `MinMaxBatchDeltaTrackingMatchesDynamicBytes`: verifies `UpdateMinMaxBatch` and `CombineMinMaxBatch` on `TEXT` and `ARRAY` (including value replacements where `new_bytes < old_bytes` and `new_bytes > old_bytes`) yield `out_dynamic_bytes_delta` equal to exact `DynamicBytesMinMaxState` net change.
4. Add `HashAggBoundedPerGroupMixedSpillAndMemoryReclamation`: runs `HashAggSink` + `CombineAndFinalize` + `HashAggSource` (both serial and parallel DOP=4) on mixed `SUM(int8) + ANY_VALUE(text) + MIN(text) + MAX(int8)` under tight `work_mem = 64 KiB` with both short strings (Partition-Freeze path) and large 32 KiB strings arriving for existing groups (partial-agg flush path), verifying exact SQL results, `spill_count > 0`, and `tracker.UsedBytes() == 0` after teardown.

- [ ] **Step 2: Build and run `AggRadixSortTest` to confirm RED failure**

Run: `cmake --build build --target rocksql_execution_tests -j8 && ./build/rocksql_execution_tests --gtest_filter="AggRadixSortTest.*"`
Expected: FAIL (compile error on `AggDynamicGrowthKind` / trailing `out_dynamic_bytes_delta` parameter).

- [ ] **Step 3: Implement `AggDynamicGrowthKind`, delta-aware batch kernels, `UpdateAnyValueBatch`/`CombineAnyValueBatch`, and `HashAgg`/`StreamAgg` batch integration**

Implement Spec §4.2 verbatim across:
1. `src/function/aggregate_function.hpp` & `src/function/function_registry.cpp`: add `AggDynamicGrowthKind`, add `dynamic_growth` to `AggregateFunction` and `AggregateKernelSpec` (wired in `TryAttachAggregateKernel`), and append `int64_t* out_dynamic_bytes_delta` to `AggStateUpdateBatchFn` and `AggStateCombineBatchFn`.
2. `src/execution/functions/aggregate_kernels.cpp`:
   - Add `int64_t* out_dynamic_bytes_delta` parameter to `UpdateCountBatch`, `CombineCountBatch`, `UpdateSumBatch`, `CombineSumBatch`, `UpdateAvgBatch`, `CombineAvgBatch`, `UpdateBoolAggBatch`, `CombineBoolAggBatch` (ignored via `(void)`).
   - Add exact signed delta accumulation to `UpdateMinMaxBatch` and `CombineMinMaxBatch` for `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` when `out_dynamic_bytes_delta != nullptr` (zero overhead when `nullptr`).
   - Implement `UpdateAnyValueBatch` (single-target first-non-NULL O(1) short-circuit + grouped scatter `if (st->has_value) continue;` hot short-circuit across all 15 types, `NormalizeNumericSpec` for `NUMERIC`, logical row `r` for `ARRAY`/`STRUCT`, delta accumulation for varlen/composite) and `CombineAnyValueBatch`.
   - Set `.dynamic_growth` on all 10 aggregates in `AttachAggregateKernels` and attach `.update_batch = &UpdateAnyValueBatch`, `.combine_batch = &CombineAnyValueBatch` on `"any_value"`.
3. `src/execution/operators/hash_agg_distinct_operators.hpp` & `src/execution/operators/hash_agg_state.cpp`: add `HashAggState::ApplyTrackedAggDynamicBytesDelta(int64_t delta) noexcept`.
4. `src/execution/operators/hash_agg_internal.hpp`: add `TypeHasDynamicHeapBytes`, `SpecNeedsDynamicBytesTracking`, `HasUnboundedDynamicBytesAgg`; update `ClassifyCombineModes`, `MergeImmediateAggs`, and `RunBatchCombines(HashAggState* dst_state, ...)` so `BOUNDED_PER_GROUP` runs in `RunBatchCombines` with per-batch delta reconciliation.
5. `src/execution/operators/hash_agg_sink.cpp`: switch from `HasDynamicBytesAgg` to `HasUnboundedDynamicBytesAgg` in both ungrouped and grouped paths; pass `&delta` when `SpecNeedsDynamicBytesTracking(spec)` and apply `ApplyTrackedAggDynamicBytesDelta(delta)`; implement the exact deterministic post-Stage-3 spill policy from Spec §4.2.3 (`dyn_flush_threshold = (eff_wm > 0) ? (eff_wm / 2) : (UsedBytes() / 2)` -> `SpillResidentGroupsToPartialPartitions + DestroyActiveGroups()`, else `init_sink_partitions()`), plus ungrouped post-chunk spill guard.
6. `src/execution/operators/hash_agg_source.cpp`: switch to `HasUnboundedDynamicBytesAgg`, pass `&delta` to Stage-3 `update_batch`, apply `ApplyTrackedAggDynamicBytesDelta(delta)`, keep existing `freeze_partition()` guard.
7. `src/execution/operators/hash_agg_combine.cpp`: pass `state_.get()` / `ps.get()` into `RunBatchCombines`, and add post-`RunBatchCombines` `ShouldSpill()` check in Case 2b.
8. `src/execution/operators/stream_agg.cpp`: pass `/*out_dynamic_bytes_delta=*/nullptr` to `update_batch` and skip `before`/`after` `dynamic_bytes()` calls when `!SpecNeedsDynamicBytesTracking(spec)`.

- [ ] **Step 4: Run all HashAgg/StreamAgg unit & integration tests (default + ASan+UBSan) and layer check**

Run:
- `cmake --build build --target rocksql_execution_tests rocksql_engine_unit_tests rocksql_integration_tests -j8`
- `./build/rocksql_execution_tests --gtest_filter="AggRadixSortTest.*:CompactAggJoinTest.*"`
- `./build/rocksql_integration_tests --gtest_filter="AggJoinSpillTest.*:AggRadixSortIntegrationTest.*:PhysicalOptStreamAggIntegrationTest.*:ConstraintRewritesIntegrationTest.*"`
- `cmake --build build-asan --target rocksql_execution_tests -j8 && ctest --preset asan-ubsan -R "^(AggRadixSortTest|CompactAggJoinTest)\."`
- `python3 -B scripts/check_layer_deps.py`
Expected: 100% PASS, 0 compiler warnings, 0 SCCs.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/function/aggregate_function.hpp src/function/function_registry.cpp src/execution/functions/aggregate_kernels.cpp src/execution/operators/hash_agg_distinct_operators.hpp src/execution/operators/hash_agg_internal.hpp src/execution/operators/hash_agg_state.cpp src/execution/operators/hash_agg_sink.cpp src/execution/operators/hash_agg_source.cpp src/execution/operators/hash_agg_combine.cpp src/execution/operators/stream_agg.cpp tests/unit/agg_radix_sort_test.cpp
git commit -m "perf(execution): vectorize ANY_VALUE and unlock bounded-dynamic-bytes batch paths in HashAgg"
```

---

### Task 3: End-to-End Integration Verification, `-O3` OLAP Benchmarks & Parity, Whole-Branch Review & Docs Sync

**Files:**
- Modify: `docs/query-optimizer.md`
- Modify: `docs/execution-engine.md`
- Modify: `docs/superpowers/specs/2026-12-10-inlj-cost-and-hashagg-vectorization-design.md` (status -> `Implemented`)
- Save: `benchmarks/baselines/opt-olap-q18-hashagg.json`

- [ ] **Step 1: Run full `-O3` OLAP Macro Benchmarks & Parity Check vs `opt-olap-pax.json`**

Run:
- `cmake --build build-bench --target rocksql_benchmarks -j8`
- `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-pax.json --save opt-olap-q18-hashagg`
- `python3 benchmarks/bench.py profile macro 'olap/tpch_q18/row' --scale quick --duration 3`
- `python3 benchmarks/bench.py profile macro 'olap/tpch_q18/columnar' --scale quick --duration 3`
Expected: 100% Row vs Columnar result parity across all 24 OLAP cases, 0 regressions, major speedup on `olap/tpch_q18/row` (now using parallel `HashJoin`) and `olap/tpch_q18/columnar` (2nd `HashAgg` vectorized).

- [ ] **Step 2: Run Whole-Branch Final Review (on `pro`)**

Generate full branch review package (`review-package`) and dispatch fresh `research` reviewer on `pro`.

- [ ] **Step 3: Sync Documentation, Clean SDD Workspace & Commit**

Update `docs/query-optimizer.md` (3-regime LSM INLJ cost model & `inlj_range_probe_setup_cost`) and `docs/execution-engine.md` (`AggDynamicGrowthKind`, chunk/batch dynamic-bytes accounting, vectorized `ANY_VALUE` / unlocked `MIN`/`MAX` in `HashAgg`); mark spec `Implemented (2026-12-10)`; delete SDD workspace; commit:
```bash
git add docs/query-optimizer.md docs/execution-engine.md docs/superpowers/specs/2026-12-10-inlj-cost-and-hashagg-vectorization-design.md
git commit -m "docs(olap): sync optimizer and execution docs for INLJ range cost model and HashAgg vectorization"
```
