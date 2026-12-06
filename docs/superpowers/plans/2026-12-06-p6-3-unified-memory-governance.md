# Phase 6.3 Implementation Plan — Unified Memory Governance & OLTP-Shielded Cooperative Arbitration (H7)

- **Spec**: [2026-12-06-p6-3-unified-memory-governance-design.md](../specs/2026-12-06-p6-3-unified-memory-governance-design.md)
- **Baseline**: `HEAD = 3837a69` (Phase 6.2 complete; 834 non-E2E + 95 E2E tests passing).
- **Conventions**: Clean logical blank lines, detailed English comments on all invariants, zero `dynamic_cast` in `src/execution/pipeline.cpp`, zero `src/txn/ -> src/execution/` include dependencies, 0 compiler warnings, local commits on `main` (never `git push`).

---

## Task 1 — Spec Status & Plan Commit
1. Mark `2026-12-06-p6-3-unified-memory-governance-design.md` as `Approved`.
2. Commit spec + plan locally (`docs(phase6.3): add approved unified memory governance spec and plan`).

## Task 2 — H7.1 & H7.2 Core: `SqlState`, `TxnWriteMemoryCounter`, Disjoint Cache-Line `MemoryManager`, `SpillableStageGroup`, and Pre-Operator OLAP Classification
- **Files**:
  - `src/common/status.hpp`, `src/common/status.cpp`: Add `OUT_OF_MEMORY` (`"53200"`) and `CANT_CHANGE_RUNTIME_PARAM` (`"55P02"`).
  - `src/common/memory_accounting.hpp` (new header-only): Lock-free `alignas(64)` `TxnWriteMemoryCounter`.
  - `src/execution/memory_manager.hpp`, `src/execution/memory_manager.cpp`:
    - `MemoryClass` (`STANDARD`, `OLTP_SHIELDED`) and `MemoryBucket` (`OLAP_SPILLABLE`, `OLTP_SHIELDED`, `NON_SPILLABLE`).
    - Three disjoint `alignas(64)` byte counters + `active_spillable_trackers_` + `peak_bytes_` + `txn_write_counter_`.
    - `SpillableStageGroup` (lock-free `>= 1` / `>= 2` fast paths + `edge_mu` for `0 <-> 1` boundary).
    - `MemoryManager(max_query_memory_bytes, oltp_shield_bytes = 0)`, `TryReserve`, `TryReserveNonSpillable`, `TransferCategoryBytes`, `ComputeArbitratedBudget`, `WouldExceedLimit`, `TxnWriteBytes`, `TotalTrackedBytes`.
    - `MemoryTracker` with `MemoryClass`, optional `stage_group_`, `AttachStageGroup`, `TryReserveNonSpillable`, stage-member budget division (`stage_budget / active_members`), and OLTP shielded floor (`<= 512 KiB`).
  - `src/execution/exec_context.hpp`: Add `inside_olap_query`, `is_oltp_shielded`, and `ExecMemoryClass(const ExecContext*)`.
  - `src/execution/olap_admission_gate.hpp`: Include `DISTINCT` and `SET_OP` in `InspectPlanForOlap`.
  - `src/execution/pipeline_builder.cpp`: Compute `IsHeavyOlapPlan` BEFORE `BuildRootComponents` in both `Build` and `BuildExecutor`, setting `inside_olap_query` and `is_oltp_shielded` monotonically.
- **TDD Verification**: Add `tests/unit/phase6_3_test.cpp` (registered in `CMakeLists.txt`) testing `MemoryManager` alignment, disjoint buckets, 3x3 `TransferCategoryBytes`, `SpillableStageGroup` concurrency + budget division, OLTP shielded floor, and existing `phase5_5a_test` backward compatibility.

## Task 3 — H7.1 & H7.2 Operator Wiring (Stage Groups, OLTP Shield, & Spill Accuracy)
- **Files**:
  - `src/execution/operators/sort_topn_operators.hpp`, `sort.cpp`, `topn.cpp`, `partitioned_topn.cpp`
  - `src/execution/operators/hash_agg_distinct_operators.hpp`, `hash_agg.cpp`, `distinct.cpp`
  - `src/execution/operators/join_operators.hpp`, `hash_join.cpp`, `merge_join.cpp`, `range_join.cpp`, `nested_loop_join.cpp`
  - `src/execution/operators/window_setop_operators.hpp`, `window.cpp`, `set_op.cpp`
  - `src/execution/operators/cte_subquery_operators.hpp`, `cte.cpp`
  - `src/execution/operators/scan_operators.hpp`, `multi_index_scan.cpp`
  - `src/execution/operators/stream_agg_distinct_operators.hpp`, `stream_agg.cpp`
  - `src/execution/runtime_filter.{hpp,cpp}`
- **Changes**:
  - Pass `ExecMemoryClass(ctx)` to all spillable operator trackers.
  - Wire shared `SpillableStageGroup` across coordinator & worker/partition trackers in `Sort`, `TopN` (including eager & lazy `fallback_sort` + zero-spike eviction-first `TransferBytesTo` in `CombineWorkerSinks`), `HashAgg` (workers + 16 radix partitions + `HashAggWorkerSource`), `Distinct` (workers + `DistinctWorkerSource`), `HashJoin` (build workers + `BuildPartition::part_tracker` upgraded from `work_mem=0` to spillable + `HashJoinSpillDrainWorkerOp`), `Window` (`CloneForWorker`), and `CTE` (`CreateWorkerSink`).
  - Switch `NestedLoopJoinState::tracker` to `work_mem_bytes = 0` (non-spillable) and wire `RangeJoinState` to cooperate with `EffectiveWorkMemBytes()` / `ShouldSpill()`.
- **TDD Verification**: Expand `phase6_3_test.cpp` to verify parallel stage slot count `== 1`, OLTP `TopN LIMIT 50` `0` spills and `MultiIndexScan` `0` SeqScan fallbacks under OLAP saturation, plus full unit tests.

## Task 4 — H7.3: `Portal` Transfer, Non-Spillable `53200` Backpressure, Tracked `SubqueryExecCache`, and Spillable `DmlTargetPkSet`
- **Files**:
  - `src/execution/tuple_utils.{hpp,cpp}`: Add `EstimateValueMemoryBytes` and `EstimateRowsMemoryBytes`.
  - `src/execution/operator_base.hpp`, `src/execution/pipeline.{hpp,cpp}`, `src/execution/pipeline_builder.cpp`, `src/server/session_internal.hpp`, `src/server/session.cpp`, `src/server/session_ddl.cpp`:
    - `QueryResultSink` `discard_results` mode (`EXPLAIN ANALYZE` zero-buffer discard), `< 512` compact initial cap, `TakeChunks(MemoryTracker* dst_tracker = nullptr)`, and `TryReserveNonSpillable` with clean rollback on `53200`.
  - `src/server/session_streaming.cpp`, `src/server/session_extended.cpp`:
    - Make `MaterializePortalStream`'s `append_slice` return `Status` with `TryReserveNonSpillable` + clean `olap_burst_guard.Release()` + `AbortStreamingState` on `53200`.
    - Track non-streaming `Portal` results (`ExecutePortal` / `FetchPortalWireBatch`) via `portal.materialized_tracker` + `TryReserveNonSpillable`, and fix `session_extended.cpp:1054` to call `portal.ReleaseMaterializedPayload()`.
  - `src/execution/exec_context.hpp`, `src/execution/pipeline.cpp`, `src/execution/pipeline_builder.cpp`, `src/execution/expr/subquery_executor.cpp`:
    - Thread-safe `SubqueryExecCache` (`std::mutex`, `MemoryTracker`, `shared_ptr<const CachedSubqueryResult>`, double-checked `TryReserveNonSpillable` returning `53200`).
  - `src/execution/operators/dml_target_pk_set.{hpp,cpp}` (new, registered in `CMakeLists.txt`), `src/execution/operators/dml_operators.hpp`, `update.cpp`, `delete.cpp`, `update_plan_buffer.{hpp,cpp}`:
    - Spillable `DmlTargetPkSet` backed by `SortedSpillStore::Contains` + `CompactRuns` + bucket-releasing swap-clear, and `UpdatePlanBuffer` `MemoryTracker` sync.
- **TDD Verification**: Expand `phase6_3_test.cpp` for `Portal` tracking, `53200` OOM on `QueryResultSink` / `MaterializePortalStream` / `SubqueryExecCache`, `EXPLAIN ANALYZE` zero buffer, and `UPDATE FROM` / `DELETE USING` `DmlTargetPkSet` spill parity.

## Task 5 — H7.4 & H7.5: Global `TxnWriteBuffer` Accounting, Unified `total_memory_budget_bytes`, `CliConfig`, and `SHOW` GUCs
- **Files**:
  - `src/txn/txn_write_buffer.{hpp,cpp}`, `src/txn/txn.{hpp,cpp}`, `src/txn/txn_manager.{hpp,cpp}`:
    - Drift-proof `SyncGlobalMemoryAccounting()`, move-ctor/move-assign (with self-assign guard), cooperative spill tightening (`min(spill_bytes, max(256 KiB, spill_bytes / 4))`), backward-compatible optional `mem_counter = nullptr` on `TxnManager`.
  - `src/common/config.hpp`, `src/server/cli_config.cpp`, `src/server/database.{hpp,cpp}`, `src/server/session_guc.cpp`:
    - `total_memory_budget_bytes` (`[32 MiB, 256 GiB]`) + explicitness flags + `--total-memory-budget` / `ROCKSQL_TOTAL_MEMORY_BUDGET` registered in `ValidateUnconsumedEnvVars`.
    - `Database::Open`: derive budgets BEFORE `RocksEngine::Open`, construct `MemoryManager` BEFORE `TxnManager`, store post-derivation `config_`, expose `Database::GetMemorySnapshot()`.
    - `session_guc.cpp`: `IsStartupReadOnlyGuc` (`max_query_memory`, `total_memory_budget` -> `55P02`) + `ExecuteShowGuc` via `FormatWorkMemBytes`.
- **TDD Verification**: Expand `phase6_3_test.cpp` and `tests/unit/logging_cli_test.cpp` for `TxnWriteBuffer` zero-drift accounting, `total_memory_budget_bytes` derivation & validation, `Database::GetMemorySnapshot()`, and `SHOW`/`SET` GUCs.

## Task 6 — Integration Tests, Live Wire E2E Tests, & Roadmap Ledger Update
- Add `tests/integration/phase6_3_integration_test.cpp` (registered in `CMakeLists.txt`).
- Add `tests/e2e/test_phase6_3_memory_governance.py`.
- Update `docs/superpowers/specs/2026-12-06-htap-architecture-hardening-roadmap.md` checking off all Phase 6.3 items and updating the ledger.

## Task 7 — Independent `pro` Whole-Branch Code Review & Mandatory Final 4-Step Verification Gate
- Run independent `pro` reviewer over `3837a69..HEAD`, fix all concrete findings, and commit locally.
- Strictly after the final commit, execute and verify 100% PASS on:
  1. `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches
  2. `cmake --build build -j` -> 0 errors, 0 warnings
  3. `ctest --test-dir build --output-on-failure -LE e2e -j 4` -> 100% PASS
  4. `ctest --test-dir build --output-on-failure -L e2e` -> 100% PASS
