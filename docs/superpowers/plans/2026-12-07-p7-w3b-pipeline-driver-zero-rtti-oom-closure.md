# Phase 7 Wave 3b Implementation Plan: Single `PipelineDriver`, `PipelineBuilder` Split, Zero `dynamic_cast` & HTAP OOM Closure

- **Authoritative Spec**: [2026-12-07-p7-w3b-pipeline-driver-zero-rtti-oom-closure-design.md](../specs/2026-12-07-p7-w3b-pipeline-driver-zero-rtti-oom-closure-design.md) (`Status: Approved`)
- **Code Style**: Logical blank lines separating distinct phases/steps + thorough inline comments explaining lifetimes, ownership, and concurrency invariants.
- **Commit Discipline**: Incremental conventional commits per completed & verified task; no wave/phase labels in commit messages.

---

## Task 1: Eliminate All 25 `dynamic_cast` Calls Across `src/`
- **Files**:
  - `src/execution/operator_base.hpp` (`PhysicalSource::SetWindowPartitionKeyCount`, `SinkKind`, `ParallelSinkBase<Derived, K>`, `QueryResultSink`)
  - `src/execution/pipeline.cpp` (`QueryResultSink::CombineTypedWorkers`)
  - `src/execution/pipeline_builder.cpp` (replace `dynamic_cast<SortSource*>` with `source->SetWindowPartitionKeyCount(k)`)
  - `src/execution/operators/sort_topn_operators.hpp` + `sort.cpp` + `topn.cpp`
  - `src/execution/operators/hash_agg_distinct_operators.hpp` + `hash_agg.cpp` + `distinct.cpp`
  - `src/execution/operators/join_operators.hpp` + `hash_join.cpp`
  - `src/execution/operators/cte_subquery_operators.hpp` + `cte.cpp`
  - `src/execution/operators/scan_operators.hpp` + `union_table_func.cpp`
  - `tests/unit/streaming_pipeline_test.cpp` (unit test verifying `SinkKind` uniqueness & `ParallelSinkBase` mismatch rejection)
- **Verification**: `rg -n 'dynamic_cast' src/` returns 0 code matches; `cmake --build --preset default -j8` 0 warnings; targeted `ctest` PASS.
- **Commit**: `refactor(execution): replace all dynamic_cast downcasts with ParallelSinkBase and source hooks`

## Task 2: Close `PhysicalValues` and `DependentJoinOp` OOM Blind Spots
- **Files**:
  - `src/execution/operators/scan_operators.hpp` + `src/execution/operators/values.cpp` + `src/execution/pipeline_builder.cpp` (borrow `PhysicalValuesNode::rows`, delete `CloneBoundRows`, add `MemoryTracker::TryReserveNonSpillable`, lazy `eval_vecs_`, cancellation checks, `Close()`)
  - `src/execution/operators/cte_subquery_operators.hpp` + `src/execution/operators/dependent_join.cpp` (O(1) streaming `active_right_exec_->ExecuteDependencies()` + `PullNextChunk(&active_right_chunk_)`, remove `active_right_rows_` & right-side `Value` boxing, early-exit `SEMI`/`ANTI`/`MARK`/`SINGLE`, member lifetime ordering `active_outer_stack_` -> `active_row_ctx_` -> `active_right_exec_`, `Close()` override)
  - `tests/integration/decorrelation_lateral_test.cpp` + `tests/unit/vector_exec_test.cpp` (O(1) RAM streaming lateral/correlated tests, early-exit `SEMI`/`ANTI`/`MARK`/`SINGLE` tests, `PhysicalValues` memory-cap `53200` + cancel tests)
- **Verification**: `cmake --build --preset default -j8` 0 warnings; targeted `ctest` PASS.
- **Commit**: `perf(execution): stream DependentJoin in O(1) RAM and bound PhysicalValues memory`

## Task 3: Close `DmlReturningState` and `UnionState` OOM Blind Spots via `TempBlockStream`
- **Files**:
  - `src/execution/operators/dml_operators.hpp` + `src/execution/operators/{insert,update,delete}.cpp` + `src/execution/pipeline_builder.cpp` (`DmlReturningState` with `MemoryTracker` + `TempBlockStream` spill, `Status AppendRow`/`Status MarkFinalized`, FIFO spill reader, deterministic `Cleanup()`)
  - `src/execution/operators/scan_operators.hpp` + `src/execution/operators/union_table_func.cpp` + `src/execution/pipeline_builder.cpp` (`UnionState::BranchBuffer` with `MemoryTracker` + `SpillableStageGroup` + `TupleDataCollection` + `TempBlockStream`, lock-free concurrent DAG branch writes, parallel worker combine, spilled/in-mem `UnionSource`, deterministic `Cleanup()`)
  - `tests/integration/insert_select_returning_test.cpp` + `tests/integration/set_ops_test.cpp` + `tests/unit/phase5_4a_native_parallel_test.cpp` / `phase5_4b_test.cpp` (tight `work_mem` spill parity, `LZ4`/`ZSTD` spill, zero leaked `.spill` files, `MemoryManager::CurrentBytes() == 0`, cancel/early-`LIMIT` cleanup)
- **Verification**: `cmake --build --preset default -j8` 0 warnings; targeted `ctest` PASS.
- **Commit**: `feat(execution): add MemoryTracker and TempBlockStream spill to UnionState and DmlReturningState`

## Task 4: Extract Single `PipelineDriver` & Decompose `pipeline.cpp`
- **Files**:
  - `src/execution/pipeline_driver.hpp` + `src/execution/pipeline_driver.cpp` (`PipelineDriver`, `DriverDrainPolicy`, `PipelineDriverConfig`, `DrainOpSourceAdapter`, `NextChunk`, `NextChunkSwap`, `RunToSink`, `EnterDrainOnlyMode`, `FlushTelemetry`, `Close`)
  - `src/execution/telemetry.cpp` (`detail::PipelineTelemetryTable`, `FlushLocalTelemetry`)
  - `src/execution/parallel_gather.cpp` (`Pipeline::ParallelGatherState`, `TryInitParallelGather`, `PullNextChunkParallelGather`, `CloseParallelGather`)
  - `src/execution/dag_scheduler.cpp` (`PipelineExecutor` DAG scheduler, `OlapAdmissionGate`, `RunStages`, `Execute`, `ExecuteDependencies`, `PullNextChunk`)
  - `src/execution/pipeline.hpp` + `src/execution/pipeline.cpp` (slimmed `QueryResultSink` + `Pipeline` orchestration driving all 6 paths via `PipelineDriver`)
  - `CMakeLists.txt` (register new TUs in `rocksql_core`)
- **Verification**: `cmake --build --preset default -j8` 0 warnings; full non-E2E `ctest` PASS.
- **Commit**: `refactor(execution): unify pipeline loops into PipelineDriver and split pipeline modules`

## Task 5: Decompose `pipeline_builder.cpp` into 5 Domain Lowerers
- **Files**:
  - `src/execution/pipeline_builder_internal.hpp` (`LowerChainContext`, `LoweredChain`, shared helpers, domain lowerer declarations)
  - `src/execution/pipeline_builder.cpp` (orchestrator, `MakeEffectiveExecContext`, telemetry, `DagBuildContext`, `EmitBreaker`, `BuildPipelineChain` dispatcher, `BuildRootComponents`, `BuildExecutor`, `BuildSubplanChain`; zero `execution/operator.hpp`)
  - `src/execution/pipeline_builder_scans.cpp`
  - `src/execution/pipeline_builder_joins.cpp`
  - `src/execution/pipeline_builder_analytics.cpp`
  - `src/execution/pipeline_builder_setops_dml.cpp` (deduplicated `BuildDmlSink` & `MaterializeCteAnchorProducer`)
  - `CMakeLists.txt` (register new TUs in `rocksql_core`)
- **Verification**: `cmake --build --preset default -j8` 0 warnings; full non-E2E `ctest` PASS.
- **Commit**: `refactor(execution): decompose PipelineBuilder into per-domain lowering modules`

## Task 6: Compile-Firewall (`2p`/`2q`/`2r`), Adversarial Review, Full Sanitizer Gate & Doc Sync
- **Files**:
  - `scripts/check_layer_deps.py` (Rules **2p**: zero `dynamic_cast<` in `src/`; **2q**: `pipeline_builder_internal.hpp` privacy; **2r**: `pipeline.hpp` & `pipeline_driver.hpp` zero `operator.hpp`/`operators/*` includes)
  - Adversarial whole-branch review via fresh `research` subagent; fix any real findings cleanly.
  - Run fresh gates strictly sequentially:
    1. `python3 scripts/check_layer_deps.py`
    2. `cmake --build --preset default -j8` + `ctest --preset default -LE e2e --output-on-failure -j4` + `ctest --preset default -L e2e --output-on-failure`
    3. `cmake --build --preset asan-ubsan -j8` + targeted ASan+UBSan `ctest`
    4. `cmake --build --preset tsan -j8` + targeted TSan `ctest`
  - Update spec (`Status: Completed` + `## 6. Verification Summary`) and roadmap progress ledger.
- **Commits**:
  - `chore(scripts): enforce zero dynamic_cast and pipeline header isolation rules`
  - (if needed) `fix(execution): ...`
  - `docs: record PipelineDriver, PipelineBuilder split, zero RTTI, and OOM closure completion`
