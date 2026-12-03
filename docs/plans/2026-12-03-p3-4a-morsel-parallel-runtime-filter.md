# Phase 3.4a Implementation Plan: Morsel-Driven Parallelism & Runtime Filter Pushdown

- **Spec**: [2026-12-03-p3-4a-morsel-parallel-runtime-filter-design.md](file:///Users/by291/devel/cpp/rocksql/docs/specs/2026-12-03-p3-4a-morsel-parallel-runtime-filter-design.md)
- **Status**: Hardened (Passed Independent `pro` Builder Check — all C1–C7, I1–I6, M1–M4 resolved)
- **Branch**: `main` (local feature-grouped Conventional Commits only; never `git push`)

---

## Pillar 1: `ParallelExecutor`, GUCs, Telemetry Locking & MVCC/SSI Scan Split
1. **Add `ParallelExecutor`** (`src/execution/parallel_executor.{hpp,cpp}`, register in `CMakeLists.txt`):
   - Bounded worker pool using `std::shared_ptr<TaskGroup>` with `remaining_tasks` + `done_cv.notify_one()` strictly under `done_mu` (C7), caller-participates help-execution, `thread_local` nested-call guard, and first-error latch.
2. **Database, Config & Session GUCs**:
   - `src/common/config.hpp`: add `parallel_query_threads`, `max_parallel_workers_per_gather` (default `2`), `enable_runtime_filter` (default `true`).
   - `src/server/database.{hpp,cpp}`: own `std::unique_ptr<ParallelExecutor> parallel_executor_` declared AFTER `engine_`/`memory_manager_`/`txn_manager_`/`session_registry_`/`catalog_`, explicitly stopped in `~Database()` (C7).
   - `src/server/session.hpp`, `src/server/session_guc.cpp`, `src/server/session_internal.hpp`: transactional `SET [SESSION|LOCAL]`, `SHOW`, `RESET [ALL]` for `max_parallel_workers_per_gather` and `enable_runtime_filter`, wired into `BuildEffectiveExecContext` (I6).
   - `src/execution/exec_context.hpp`, `src/execution/pipeline.cpp`, `src/execution/expr/subquery_executor.cpp`, `src/execution/operators/dependent_join.cpp`: propagate `parallel_executor`, `max_parallel_workers`, `enable_runtime_filter`; allocate a **fresh** `RuntimeFilterRegistry` per `PipelineBuilder::Build`/`BuildExecutor` in `MakeEffectiveExecContext` (C5); disable inner parallelism (`max_parallel_workers = 0`) inside per-row correlated loops.
3. **Thread-Safe Telemetry & MVCC/SSI Scan Hooks**:
   - `src/planner/physical_plan.hpp`, `src/planner/explain.cpp`: add `workers_used = 0` and `rf_filtered_rows = 0` on `OperatorTelemetry` (formatted in `EXPLAIN ANALYZE` only when active, M3).
   - `src/execution/pipeline.{hpp,cpp}`: lock `mutable std::mutex mu_` in ALL `PipelineTelemetryTable` methods + add `RecordWorkersUsed` / `AddRfFilteredRows` (M3).
   - `src/txn/txn.{hpp,cpp}`: add `[[nodiscard]] Status RecordSsiReadRange(...) const` (checking `!safe_snapshot_exempt_` & `engine_ != nullptr`, I4) and `ScanRangeNoSsi(...) const`.
   - `src/storage/rocks_engine.{hpp,cpp}`: add `CollectTableSplitKeys(uint32_t table_id, size_t max_splits)` verifying `DecodeMvccKey` prefix membership and emitting **interior split keys only** (I2).
4. **Verify & Commit**: 0 warnings + targeted `Txn|Ssi|Session|Guc|Pipeline` tests.

## Pillar 2: Runtime Filter (Blocked Bloom + Min/Max) Build, Pushdown & Enforcement
1. **Runtime Filter Engine** (`src/execution/runtime_filter.{hpp,cpp}`, register in `CMakeLists.txt`):
   - `BlockedBloomFilter` (64-byte cache-line blocks, 4 bit probes, bitwise-OR `MergeFrom`, `tracker.TryReserve` memory cap + spill saturation guard, M1).
   - `RuntimeFilterState` (`MemoryTracker` FIRST, empty/all-NULL short-circuit, `CompareNonNullPgValues` Min/Max disabling on `FLOAT8 NaN`, canonical `RowLayout::HashVectorTuple` Bloom) & `RuntimeFilterRegistry`.
2. **Post-Lowering Planner Attachment & EXPLAIN**:
   - `src/planner/physical_plan.hpp`: add `RuntimeFilterBuildSpec` (`PhysicalHashJoinNode::rf_builds`) and `RuntimeFilterProbeSpec` (`PhysicalSeqScanNode::rf_probes`, `PhysicalIndexScanNode::rf_probes`).
   - `src/planner/physical_planner.cpp`: implement `AttachRuntimeFilters(PhysicalPlanNode* root)` at the end of `CreatePhysicalPlan` (strictly `INNER`/`SEMI`/Build-outer `LEFT`, non-null-safe equi-keys, exact `LogicalType` match, strict child-`HashJoin` tracing rules blocking `SINGLE` `21000` violations and outer-nullable sides, C6).
   - `src/planner/explain.cpp`: render `rf_build=[rf#...]` / `rf=[rf#...(col)]` when non-empty (sync `subqueries_ctes.test:449` expected `EXPLAIN` output, I1).
3. **Execution Integration**:
   - `src/execution/operators/hash_join.cpp`: build & publish `RuntimeFilterState` in `HashJoinBuildSink` (two-pass optimal in-memory at `Finalize()`, incremental Min/Max + saturation-guarded Bloom on spill).
   - `src/execution/operators/seq_scan.cpp`: empty/all-NULL short-circuit + vectorized Min/Max & Bloom filtering via `SelectionVector` + `rf_filtered_rows` telemetry.
   - `src/execution/operators/index_scan.cpp`: inside `EnsureBoundsEvaluated()`, empty/all-NULL short-circuit + per-range `eq_prefix` Min/Max & Bloom pruning + leading range bound tightening preserving strict `<`/`>` exclusivity + vectorized batch filter + telemetry (I3).
   - `src/execution/pipeline.cpp`: wire `rf_builds` / `rf_probes`.
4. **Verify & Commit**: 0 warnings + targeted `Join|Spill|Index|Scan|Explain|subqueries_ctes` tests.

## Pillar 3: `GlobalState`/`LocalState` Refactor & Morsel-Driven Parallel Pipelines
1. **Binary `serialize`/`deserialize` on `AggregateFunction` (C1)**:
   - `src/function/aggregate_function.hpp`, `src/function/aggregate_functions.cpp`: implement `serialize` and `deserialize` on all 6 built-in aggregate state structs (`CountState`, `SumState`, `AvgState`, `MinMaxState`, `StringAggState`, `BoolAggState`).
2. **Extract `HashJoinProbeLocalState` & `HashJoinProbeLocalSink` (C4)**:
   - `src/execution/analytics_operators.hpp`, `src/execution/operators/hash_join.cpp`: move per-probe cursors + `cand_chunk` into `HashJoinProbeLocalState`; add `owns_shared_cleanup_` (`false` on parallel workers); add `HashJoinProbeLocalSink` for `build_outer == true` (`LEFT`/`FULL`); implement `HashJoinState::Combine()` (aggregating `total_build_rows`/`build_has_null_key`, resizing `build_matched`, concatenating `build_partitions[0..15]` + `null_key_build_file`, C3).
3. **Hybrid Morsel `SeqScanGlobalState` & Parallel `CteScanGlobalState`**:
   - `src/execution/operators/seq_scan.cpp`: Mode A multi-SST interior key-range morsels (`ScanRangeNoSsi`), Mode B MemTable/single-SST value-only morsels (`std::vector<std::string>`, M2), per-morsel `CheckCancelled()` (M4).
   - `src/execution/operators/cte.cpp`: `CteScanGlobalState` + `CteScanWorkerSource` (lock-free in-memory / batched `pread()` spilled).
4. **Parallel Local Sinks + `Combine()`**:
   - `HashAggLocalSink` -> `HashAggState::Combine()` (in-memory `combine()` + spilled `partial_agg_partitions[0..15]` & concatenated `sink_partitions[0..15]` reconciled per partition in `LoadNextPartition()`, plus `total_input_rows` empty-group handling, C1, C2).
   - `SortLocalSink` -> `SortState::Combine()` (upgrade to `std::vector<SequentialSpillFile> spill_files` declared BEFORE `merge_cursors` + `SortRun::file_idx` + ascending `run_id`, I6).
   - `TopNLocalSink` -> `TopNState::Combine()` (bounded heap + `Mode::FALLBACK_SORT` merge via `SortState::Combine()`, I5).
   - `DistinctLocalSink` -> `DistinctState::Combine()` (in-memory HT merge + concatenated single `global->sink_partitions[p]` per partition, C3).
   - `QueryResultLocalSink` -> `QueryResultSink::Combine()`.
5. **Parallel Pipeline Engine (`src/execution/pipeline.{hpp,cpp}`)**:
   - Strict allow-list `CanParallelizePipeline` + `ForEachPhysicalNodeExpr(..., false)` check (I5), runtime spilled-probe `workers = 1` fallback (for both `HashJoinProbeOp` and `HashJoinProbeSink`), worker-local telemetry flush (M3), and clean cancellation/spill teardown (M4).
6. **Verify & Commit**: 0 warnings + full `-LE e2e` regression run.

## Pillar 4: Integration & E2E Suites, Independent `pro` Review & Final Gate
1. Add `tests/integration/p3_4a_parallel_runtime_filter_test.cpp` (register in `CMakeLists.txt`) covering all Spec §5 scenarios.
2. Add `tests/e2e/test_p3_4a_parallel_runtime_filter.py` for live TCP `psycopg` wire verification.
3. Dispatch independent `pro`-model whole-branch code reviewer over `d858593..HEAD`; fix all valid findings + add `ReviewFindingsRegressionSuite`.
4. Sync living roadmap & `AGENTS.md`, then run final verification gate: `cmake --build build -j 4` (0 warnings) + `ctest --test-dir build -LE e2e -j 4 --output-on-failure` (100%) + `ctest --test-dir build -L e2e --output-on-failure` (100%).
