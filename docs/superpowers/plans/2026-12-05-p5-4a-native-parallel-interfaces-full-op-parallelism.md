# Phase 5.4a: Native `GlobalState`/`LocalState` Parallel Interfaces & Full-Operator Parallelism Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate all hardcoded `dynamic_cast` parallel allow-lists from `Pipeline` by promoting native virtual parallel lifecycle contracts (`GlobalSourceState`, `ParallelSourceRequest`, `SupportsParallel`, `ActualMaterializedRows`, `CloneForWorker`, `NeedsWorkerLocalDrain`, `NeedsParallelDrain`, `PrepareParallelDrain`, `CreateParallelDrainWorker`, `CreateWorkerSink`, `CombineWorkerSinks`) onto `PhysicalSource`/`PhysicalOperator`/`PhysicalSink`, unlock parallel execution across `PhysicalIndexScan`, `HashAggSource`, `DistinctSource`, `SortSource`, `Union`, `CteMaterializeSink`, partition-aligned `PhysicalWindowOperator`, and spilled `HashJoin`, and enforce OLTP Protection Guardrails G1 & G2 uniformly.

**Architecture:** `Pipeline::CanParallelizePipeline()` and `Pipeline::ExecuteParallel()` dispatch purely through base-class virtual hooks in `src/execution/operator_base.hpp`. Materialized/breaker sources expose exact finalized row counts via `ActualMaterializedRows()` so AQE-4 (`enable_aqe`, `min_parallel_rows = 4096.0`) skips `ExecuteParallel()` completely with zero parallel allocation on small stages, while bound-dependent sources (`PhysicalIndexScan`, `SortSource` partition snapping) return `EffectiveWorkers <= 1` to fall back straight to `ExecuteSequential()`.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB SST metadata (`CollectRangeSplitKeys`), GoogleTest, CTest, Python `pytest` + `psycopg` (Live Wire E2E).

**Spec:** [2026-12-05-p5-4a-native-parallel-interfaces-full-op-parallelism-design.md](../specs/2026-12-05-p5-4a-native-parallel-interfaces-full-op-parallelism-design.md)

## Global Constraints

- C++20, **0 warnings** under `-Wall -Wextra -Wpedantic` across all build targets (`rocksql-server`, `rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`).
- **Clean logical blank lines + detailed comments** explaining lifecycle invariants, concurrency/SSI guarantees, order preservation, and G1/G2 admission rules.
- **Zero `dynamic_cast` parallel allow-lists** remaining in `src/execution/pipeline.cpp`.
- **Guardrails G1 & G2**: Zero parallel allocations on sequential/small-row stages; single PK lookups (`WHERE id = $1`) and `< min_parallel_rows` materialized stages stay strictly sequential; preserve exact AQE-4 (`enable_aqe = on/off`, `min_parallel_rows = 4096.0`, `DOP_ADJUSTED`) behavior.
- **Zero `MemoryManager` leaks** (`CurrentBytes() == 0`), **zero leftover `.spill` files**, **zero cross-chunk upstream buffer pinning (C1)**, and **exact `SERIALIZABLE` SSI conflict detection (`40001`)**.
- Keep all commits local on `main` (**never `git push`**).

## Review Focus

1. **Ordered `IndexScan` / `SeqScan` / `SortSource` order corruption**: Any `ORDER BY`, `StreamAgg`, `SortedDistinct`, or `MergeJoin` relying on leaf scan order MUST have `preserve_order = true` (including retroactively on baseline `OrderSpec{}` scans), and `SortSource` parallel execution MUST preserve exact `worker_id` order end-to-end.
2. **Mixed Drain Pipeline Silent Row Drops / Post-Combine `Consume`**: Mixing a concurrent-drain op (spilled `HashJoin`) with any other `NeedsParallelDrain()` op in one pipeline MUST fall back to sequential; coordinator drain MUST write into a fresh `CreateWorkerSink()` strictly BEFORE `CombineWorkerSinks()`.
3. **Fallback State Hygiene on `EffectiveWorkers <= 1`**: When `CreateGlobalSourceState` returns `EffectiveWorkers <= 1` (e.g. single PK lookup, unsplit single index range, or 1 giant window partition), `source_` MUST remain untouched so `ExecuteSequential()` runs cleanly from row 0 with zero double-emits or leaked iterators.
4. **Spilled Parallel `HashAgg` / `Distinct` / `HashJoin` Teardown & `work_mem` Scaling**: Worker-local spilled states MUST scale `work_mem_bytes = max(64 KiB, parent_work_mem / workers)`, fold peak/spill telemetry once on exit, and unlink all worker spill files cleanly on normal finish, error, or mid-parallel cancellation (`57014`).
5. **AQE-4 / AQE-3 Existing Test Parity**: `Phase45bAqeTest`, `Phase51aExecHardeningTest`, `ParallelRuntimeFilterTest`, and `test_phase4_5b_aqe_and_psp.py` MUST pass without regressions (`enable_aqe = off` 10-row CTE still gets `workers=4`; `5000`-row CTE under default `min_parallel_rows = 4096` still gets `workers=2` and `aqe=[dop-adjusted]`).

---

### Task 1: Native Virtual Parallel Lifecycle (`operator_base.hpp`, `pipeline.{hpp,cpp}`) & Zero `dynamic_cast` Refactor

**Files:**
- Modify: `src/execution/operator_base.hpp`
- Modify: `src/execution/pipeline.hpp`
- Modify: `src/execution/pipeline.cpp`
- Modify: `src/execution/operators/scan_operators.hpp`, `src/execution/operators/seq_scan.cpp`, `src/execution/operators/filter.cpp`, `src/execution/operators/projection.cpp`
- Modify: `src/execution/operators/cte_subquery_operators.hpp`, `src/execution/operators/cte.cpp`
- Modify: `src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/hash_agg.cpp`, `src/execution/operators/distinct.cpp`
- Modify: `src/execution/operators/sort_topn_operators.hpp`, `src/execution/operators/sort.cpp`, `src/execution/operators/topn.cpp`
- Modify: `src/execution/operators/join_operators.hpp`, `src/execution/operators/hash_join.cpp`
- Modify: `CMakeLists.txt`
- Create: `tests/unit/phase5_4a_native_parallel_test.cpp`

**Interfaces:**
- Produces: `kMinParallelIndexPointKeys`, `ParallelSourceRequest`, `GlobalSourceState`, and virtual parallel hooks on `PhysicalSource`, `PhysicalOperator`, `PhysicalSink` in `operator_base.hpp`; zero-`dynamic_cast` `Pipeline::CanParallelizePipeline()` and `Pipeline::ExecuteParallel()`.

- [ ] **Step 1: Register `tests/unit/phase5_4a_native_parallel_test.cpp` in `CMakeLists.txt` and write RED unit test `Phase54aTest.NativeVirtualParallelInterfacesMockPipelineAndFallback`** covering custom mock `PhysicalSource`/`PhysicalOperator`/`PhysicalSink` running in parallel with zero `pipeline.cpp` edits, `IsShortCircuited()`, `EffectiveWorkers <= 1` zero-allocation sequential fallback, `NeedsWorkerLocalDrain()`, and mixed-drain rejection.
- [ ] **Step 2: Run `cmake --build build --target rocksql_unit_tests -j 4` and verify RED build failure** (`GlobalSourceState` / `ParallelSourceRequest` undefined).
- [ ] **Step 3: Implement native virtual parallel interfaces in `operator_base.hpp`, update existing parallel operators/sources/sinks to override base methods (`std::unique_ptr<PhysicalSource/Operator/Sink>`), and rewrite `pipeline.cpp` removing ALL `dynamic_cast` parallel allow-lists** (including generic AQE-4 `ActualMaterializedRows()`, `EffectiveWorkers <= 1` sequential fallback, worker-local drain loop, mixed-drain guard, and Case 6a/6b drain orchestration).
- [ ] **Step 4: Build (`rocksql_unit_tests` + `rocksql_integration_tests`, 0 warnings) and run `ctest --test-dir build -R "Phase54a|ParallelRuntimeFilter|Phase45b|Phase51a|StreamingPipeline" -j 4 --output-on-failure`**.
- [ ] **Step 5: Verify `rg -n "dynamic_cast" src/execution/pipeline.cpp` returns 0 matches** and commit: `feat(exec): promote native parallel lifecycle contracts to operator_base and remove pipeline dynamic_cast allow-lists`.

---

### Task 2: Parallel `PhysicalIndexScan`, `RocksEngine::CollectRangeSplitKeys`, `preserve_order` & AQE-3 Safety

**Files:**
- Modify: `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`
- Modify: `src/planner/physical_plan.hpp`
- Modify: `src/optimizer/physical_optimizer.cpp`, `src/optimizer/physical_ordered_agg.cpp`, `src/optimizer/physical_join_lowering.cpp`, `src/optimizer/cost_model_physical.cpp`
- Modify: `src/execution/aqe_safety_gates.cpp`, `src/execution/pipeline_builder.cpp`
- Modify: `src/execution/operators/scan_operators.hpp`, `src/execution/operators/index_scan.cpp`
- Test: `tests/unit/phase5_4a_native_parallel_test.cpp`

**Interfaces:**
- Consumes: `GlobalSourceState`, `ParallelSourceRequest`, `PhysicalSource` virtual hooks from Task 1.
- Produces: `RocksEngine::CollectRangeSplitKeys(start_key, end_key, max_splits)`, `PhysicalIndexScanNode::preserve_order`, `MarkSubtreePreserveOrder()`, and parallel `PhysicalIndexScan` (`IndexScanGlobalState` + `IndexScanWorkerSource`).

- [ ] **Step 1: Add RED unit test `Phase54aTest.RocksRangeSplitKeysAndParallelIndexScanWithOrderAndG1Guards`** covering `CollectRangeSplitKeys` (PK & secondary index sub-range filtering before downsampling), parallel multi-key `IN` (`>= 256` keys) vs single-PK G1/G2 sequential fallback, parallel multi-range & wide single-range SST-split index scans, and `preserve_order == true` disabling parallel execution.
- [ ] **Step 2: Run build and verify RED failure** (`CollectRangeSplitKeys` / `preserve_order` missing).
- [ ] **Step 3: Implement `RocksEngine::CollectRangeSplitKeys`, `PhysicalIndexScanNode::preserve_order` + `MarkSubtreePreserveOrder()` across optimizer/cost-model/AQE-3/pipeline-builder, and parallel `PhysicalIndexScan` (`IndexScanGlobalState` + `IndexScanWorkerSource`)**.
- [ ] **Step 4: Build (`0` warnings) and run `ctest --test-dir build -R "Phase54a|Index|SortElim|MergeJoin|Phase44a|Phase44b|Phase45a|Phase45b|Phase51b|ParallelRuntimeFilter" -j 4 --output-on-failure`**.
- [ ] **Step 5: Commit**: `feat(exec): add RocksEngine::CollectRangeSplitKeys, IndexScan preserve_order and parallel PhysicalIndexScan`.

---

### Task 3: Parallel `HashAggSource`, `DistinctSource`, `Union`, `CteMaterializeSink`, `SortSource` & Partition-Sharded `PhysicalWindowOperator`

**Files:**
- Modify: `src/execution/operators/hash_agg_distinct_operators.hpp`, `src/execution/operators/hash_agg.cpp`, `src/execution/operators/distinct.cpp`
- Modify: `src/execution/operators/scan_operators.hpp`, `src/execution/operators/union_table_func.cpp`
- Modify: `src/execution/operators/cte_subquery_operators.hpp`, `src/execution/operators/cte.cpp`
- Modify: `src/execution/operators/sort_topn_operators.hpp`, `src/execution/operators/sort.cpp`
- Modify: `src/execution/operators/window_setop_operators.hpp`, `src/execution/operators/window.cpp`
- Modify: `src/execution/pipeline_builder.cpp`
- Test: `tests/unit/phase5_4a_native_parallel_test.cpp`

**Interfaces:**
- Consumes: Task 1 native virtual parallel hooks (`ActualMaterializedRows`, `SupportsPartitionAlignedParallel`, `RequiresParallelOrderPreservation`, `RequiredSourcePartitionKeyCount`, `NeedsWorkerLocalDrain`).
- Produces: Parallel `HashAggSource` (in-memory + spilled), `DistinctSource` (in-memory + spilled), `UnionSink`/`UnionSource`, `CteMaterializeSink`, `SortSource` (ordered + partition-aligned), and partition-sharded `PhysicalWindowOperator`.

- [ ] **Step 1: Add RED unit test `Phase54aTest.ParallelPostBreakerSourcesUnionCteAndPartitionAlignedWindow`** verifying `HashAggSource`/`DistinctSource` in-memory & spilled parallel draining (with `work_mem` scaling and zero leaks), `UnionSink`/`UnionSource` & `CteMaterializeSink` parallel combine, `SortSource` ordered slicing & partition-boundary snapping (including 1 giant partition collapsing to `EffectiveWorkers == 1`), `PhysicalWindowOperator::CloneForWorker()` + worker-local `Drain()`, and G1/G2 `< min_parallel_rows` sequential fallback.
- [ ] **Step 2: Run build/test and verify RED failure**.
- [ ] **Step 3: Implement parallel `HashAggSource`, `DistinctSource`, `UnionSink`/`UnionSource`, `CteMaterializeSink`, `SortSource` (ordered + partition-aligned), `PhysicalWindowOperator`, and `PipelineBuilder` leading-key permutation check (`SetWindowPartitionKeyCount`)**.
- [ ] **Step 4: Build (`0` warnings) and run `ctest --test-dir build -R "Phase54a|Agg|Distinct|Sort|Window|Union|Cte|Grouping|Phase45b|Phase53b|ParallelRuntimeFilter" -j 4 --output-on-failure`**.
- [ ] **Step 5: Commit**: `feat(exec): parallelize HashAggSource, DistinctSource, SortSource, Union, CteMaterializeSink and partitioned Window`.

---

### Task 4: Spilled `HashJoin` Partition-Parallel Probe & Concurrent Partition-Pair Drain

**Files:**
- Modify: `src/execution/operators/join_operators.hpp`
- Modify: `src/execution/operators/hash_join.cpp`
- Test: `tests/unit/phase5_4a_native_parallel_test.cpp`

**Interfaces:**
- Consumes: Task 1 `SupportsConcurrentParallelDrain()`, `PrepareParallelDrain(max_workers)`, `CreateParallelDrainWorker(drain_workers)` in `Pipeline::ExecuteParallel` Step 6a.
- Produces: Lock-striped 16-way parallel probe partitioning + `SpilledHashJoinDrainWorkerOp` concurrent partition-pair & `null_key_build_file` draining with scaled `work_mem / drain_workers`.

- [ ] **Step 1: Add RED unit test `Phase54aTest.SpilledHashJoinPartitionParallelProbeAndDrainAllEightTypes`** exercising spilled Grace-Hash `INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE` under tight `work_mem` with NULL build/probe keys, skewed duplicate keys, and recursive skew splits, verifying bit-exact parity between `DOP=4` and `DOP=0`, `0` leftover `.spill` files, and `MemoryManager::CurrentBytes() == 0`.
- [ ] **Step 2: Run test and verify RED failure** (`HashJoinProbeOp::SupportsParallel()` currently returns `false` when spilled / `SupportsConcurrentParallelDrain()` returns `false`).
- [ ] **Step 3: Implement 16-way striped `probe_part_mu` + chunk-batched worker flush in `PartitionSpilledProbeBatch`, `PrepareParallelDrain(max_workers)`, and `SpilledHashJoinDrainWorkerOp` (`CreateParallelDrainWorker(drain_workers)`)**.
- [ ] **Step 4: Build (`0` warnings) and run `ctest --test-dir build -R "Phase54a|HashJoin|AggJoinSpill|Phase51a|Phase53a|ParallelRuntimeFilter" -j 4 --output-on-failure`**.
- [ ] **Step 5: Commit**: `feat(exec): add partition-parallel probe and concurrent partition-pair drain for spilled HashJoin`.

---

### Task 5: Integration Suite, Live Wire E2E, Roadmap 5.4a Sync, Independent `pro` Review & Final Verification Gate

**Files:**
- Modify: `CMakeLists.txt`
- Create: `tests/integration/phase5_4a_integration_test.cpp`
- Create: `tests/e2e/test_phase5_4a_native_parallel.py`
- Modify: `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`

- [ ] **Step 1: Register and create `tests/integration/phase5_4a_integration_test.cpp`** covering parallel `IndexScan` (large `IN`, multi-range, wide PK/secondary SST split, ordered `preserve_order`, single-PK G1/G2 guard), parallel `HashAggSource`/`DistinctSource`/`SortSource`/`Union`/`CteMaterializeSink` (`>= 8192` rows `workers=` present vs `< 4096` rows `workers=` absent under `enable_aqe = on`), partition-sharded parallel `Window` (exact row order + 1-giant-partition fallback), spilled parallel `HashJoin` (all 8 join types, `64KB` `work_mem`, `57014` cancellation, `0` `.spill` leaks), and `CurrentBytes() == 0`.
- [ ] **Step 2: Create `tests/e2e/test_phase5_4a_native_parallel.py`** exercising live `rocksql-server` PostgreSQL wire protocol across all 6 newly parallelized operator families + G1/G2 single-PK guard + spilled `HashJoin` parity.
- [ ] **Step 3: Update `docs/superpowers/specs/2026-12-05-executor-v2-roadmap-and-refactoring.md`** marking **5.4a** `[x] Done` with Spec/Plan links and checking off the two Phase 5.4a Master Capability Checklist items.
- [ ] **Step 4: Build (`cmake --build build -j 4`, 0 warnings), verify `ctest --test-dir build -R "Phase54a"` and `ROCKSQL_SERVER_BIN=build/rocksql-server .venv/bin/pytest tests/e2e/test_phase5_4a_native_parallel.py -v`, and commit**: `test(exec): add Phase 5.4a integration/E2E suites and mark roadmap 5.4a complete`.
- [ ] **Step 5: Dispatch a fresh `pro` `research` reviewer subagent to audit `<plan-commit>..HEAD`** against the spec, all 5 Builder Check resolutions, Guardrails G1/G2, concurrency/SSI/memory/spill safety, and repository code style; fix any valid findings in one hardening commit.
- [ ] **Step 6: Run final full verification gate strictly AFTER the final edit**:
  - `cmake --build build -j 4` (**0 warnings** under `-Wall -Wextra -Wpedantic`)
  - `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (**100% PASS**)
  - `ctest --test-dir build -L e2e --output-on-failure` (**100% PASS**)
