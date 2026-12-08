# Cooperative MLFQ Scheduler, Runtime Workload Demotion & `pg_stat_activity` Observability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `WorkerPool`, `ParallelExecutor`, `OlapAdmissionGate`, and `OlapPlanClassifier` with a single core-aligned `CooperativeScheduler` (`rocksql_common`), runtime `QueryExecutionBudget` MLFQ demotion (`L0_OLTP -> L1_INTERACTIVE -> L2_OLAP` + `QueryMemoryPool::ReparentToOlap()` + dynamic `fill_cache = false`), clean `--olap-max-cores` CLI/GUC surface, upgraded 17-column `pg_stat_activity` + `pg_catalog.rocksql_scheduler_stats`, mixed-workload OLTP P95/P99 latency isolation benchmark gate, and compile-firewall Rule `3b`.

**Architecture:** `ResourceScheduler` (owned by `Database`) owns one `CooperativeScheduler` inside `rocksql_common` shared by `PgServer`, `Pipeline`, `DagScheduler`, `ParallelGather`, `HashJoin`/`HashAgg`/`Sort`, and `AUTO-ANALYZE`. All user queries enter at `WorkloadTier::L0_OLTP` with `MemoryClass::OLTP_SHIELDED` and dynamically demote at chunk/morsel checkpoints (`5ms CPU / 4096 rows -> L1_INTERACTIVE` + `ReparentToOlap()` + `fill_cache = false`; `25ms CPU / 65536 rows / first spill -> L2_OLAP`) with `2ms` cooperative yields whenever `L0` work waits or tier core budgets are exceeded. `SessionActivity` tracks atomic zero-allocation wait events, `workload_tier`, and `backend_xmin` (`read_ts`) across both explicit and autocommit transactions.

**Tech Stack:** C++20, CMake + Ninja (`default`, `asan-ubsan`, `tsan`), GoogleTest, Asio, RocksDB, Python `pytest` (live wire E2E), `scripts/check_layer_deps.py`.

**Spec:** [2026-12-09-p8-2-cooperative-mlfq-scheduler-design.md](../specs/2026-12-09-p8-2-cooperative-mlfq-scheduler-design.md)

## Global Constraints

- Zero dual/legacy paths: hard-delete `src/server/worker_pool.{hpp,cpp}`, `src/execution/parallel_executor.{hpp,cpp}`, `src/execution/olap_admission_gate.hpp`, `src/execution/olap_plan_classifier.{hpp,cpp}`, `tests/unit/worker_pool_test.cpp`, `DbConfig::max_concurrent_olap_queries`, `DbConfig::parallel_query_threads`, `--max-concurrent-olap-queries`, and `--parallel-query-threads`.
- Strict 14-library acyclic CMake DAG (`0` SCCs); `src/common/` MUST NEVER include `storage/`, `execution/`, `txn/`, or `server/`.
- `OnExitBlocking` MUST stay strictly non-blocking (never park on `resume_cv_` while a caller wait mutex like `LockManager::key_shard.mu`, `SsiManager::State::mu`, or `SessionActivity::mu_` may be held).
- Zero per-row `steady_clock::now()` syscalls on hot execution loops (`OnBatchCheckpoint` amortizes clock polling via chunk stride `16` or `rows_delta >= 512` or `spilled_now`).
- Preserve `0` compiler warnings under `-Wall -Wextra -Wpedantic` across `default`, `asan-ubsan`, and `tsan`.
- Code style: generous logical blank lines between logical blocks and detailed doc/inline comments explaining invariants and lock ordering.
- Commit discipline: small, focused, semantic conventional commits per task; NEVER mention historical roadmap labels (`phase8`, `p8-2`, `Stage 8.2`, `D2`, `wave*`) in source comments, test names, `scripts/check_layer_deps.py` comments, or git commit messages.

## Review Focus

1. **AB-BA deadlock on mutex-held `ScopedBlockingWait` exit**: A demoted `L1`/`L2` thread waking inside `LockManager::Acquire`, `SsiManager::AcquireSafeSnapshot`, or `SessionActivity::SleepUntilInterruptible` holds its wait mutex across `~ScopedBlockingWait()`; `OnExitBlocking` MUST stay strictly non-blocking so `L0_TXN_CONTROL` lock releases and `pg_cancel_backend` never deadlock, deferring over-cap throttling to the next lock-free `ShouldYieldFast()` boundary. *(Pinned in Task 1 `CooperativeSchedulerTest.OnExitBlockingIsNonBlockingAndPostWaitYieldEnforcesCap`.)*
2. **Mid-flight demotion over-cap when `l0_waiting_count_ == 0`**: When more than `olap_max_cores` concurrent queries enter at `L0_OLTP` (or `IN_TXN` `L0_TXN_CONTROL`) and demote simultaneously to `L2_OLAP` with zero waiting `L0` tasks, `ShouldYieldFast()` MUST detect `active_l2_ > olap_max_cores_` / `active_compute_ > compute_cores_` and park excess `L2` threads until within cap. *(Pinned in Task 1 `CooperativeSchedulerTest.MidFlightDemotionEnforcesOlapMaxCoresWithoutL0Waiters`.)*
3. **Nested `RunParallel` self-deadlock & pool shutdown with yielded workers**: A parallel worker invoking nested `RunParallel` MUST detect `InParallelWorker() == true` and run inline; `CooperativeScheduler::Stop()` MUST wake all threads parked inside `YieldIfHigherPriorityWaiting` (`resume_cv_`) so shutdown never hangs. *(Pinned in Task 1 `CooperativeSchedulerTest.NestedRunParallelFallsBackInlineAndStopWakesYieldedWorkers`.)*
4. **Mid-stream continuation tier & `53300` immunity**: Streaming query batches `2..N` whose first batch demoted to `L1`/`L2` MUST dispatch at `stream->current_workload_tier()` (never `L0_TXN_CONTROL`) with `bypass_queue_cap = true` so active streams never abort mid-stream with `53300` under queue saturation. *(Pinned in Task 3 `AsioServerTest.StreamingContinuationDispatchesAtDemotedTierAndBypassesQueueCap`.)*
5. **Cancel responsiveness during `("CPU", "OlapThrottle")` & `ResourceScheduler::Stop()` ordering under active `AUTO-ANALYZE`**: A yielded `L2_OLAP` thread MUST abort within `<= 25ms` when `cancel_flag` trips even under continuous `L0_OLTP` load, and `ResourceScheduler::Stop()` MUST stop `auto_analyze_thread_` and `gc_thread_` before calling `scheduler_->Stop()`. *(Pinned in Task 1 `CooperativeSchedulerTest.YieldedL2WorkerWakesPromptlyOnCancel` & Task 3 `CooperativeSchedulerTest.ResourceSchedulerStopDrainsActiveAutoAnalyzeCleanly`.)*

---

### Task 1: `SessionActivity` Atomic Wait-Event Fields, `CooperativeScheduler` Core & `QueryExecutionBudget`

**Files:**
- Modify: `src/common/session_activity.hpp`
- Modify: `src/common/session_activity.cpp`
- Modify: `src/common/memory_pool.hpp`
- Modify: `src/common/blocking_wait_scope.hpp`
- Modify: `src/common/blocking_wait_scope.cpp`
- Create: `src/common/cooperative_scheduler.hpp`
- Create: `src/common/cooperative_scheduler.cpp`
- Create: `src/common/workload_budget.hpp`
- Create: `src/common/workload_budget.cpp`
- Modify: `CMakeLists.txt` (add `cooperative_scheduler.cpp` and `workload_budget.cpp` to `rocksql_common`; register `tests/unit/cooperative_scheduler_test.cpp` in `rocksql_common_unit_tests` or `rocksql_server_wire_unit_tests`)
- Test: `tests/unit/cooperative_scheduler_test.cpp`

**Interfaces:**
- Consumes:
  - `ScopedBlockingWaitHooks`, `ScopedBlockingWait` (`src/common/blocking_wait_scope.hpp`)
  - `QueryMemoryPool::ReparentToOlap()` (`src/common/memory_pool.hpp`)
  - `SessionActivity`, `NowSteadyNs()` (`src/common/session_activity.hpp`)
- Produces:
  - `SessionActivitySnapshot` extended with `std::optional<std::string> wait_event_type`, `std::optional<std::string> wait_event`, `std::optional<std::string> workload_tier`, `std::optional<int64_t> backend_xmin`
  - `SessionActivity::SetWaitEvent(const char* type, const char* event) noexcept`, `ClearWaitEvent() noexcept`, `SetWorkloadTier(const char* tier) noexcept`, `SetBackendXmin(uint64_t read_ts) noexcept`, `OnTransactionStart(uint64_t backend_xid = 0, uint64_t backend_xmin = 0)`
  - `ScopedWaitEvent(SessionActivity* activity, const char* type, const char* event) noexcept` RAII guard (supports nested save/restore of previous wait event)
  - `QueryMemoryPool::MarkSpilled() noexcept` & `HasSpilled() const noexcept` (relaxed atomic flag)
  - `enum class WorkloadTier : uint8_t { L0_TXN_CONTROL = 0, L0_OLTP = 1, L1_INTERACTIVE = 2, L2_OLAP = 3 }` and `const char* WorkloadTierName(WorkloadTier tier) noexcept`
  - `struct CooperativeSchedulerConfig { uint32_t compute_cores; uint32_t max_threads; uint32_t olap_max_cores; uint32_t interactive_max_cores; uint32_t l0_control_reserved_threads; uint32_t max_queued_tasks; uint64_t idle_shrink_timeout_ms; bool lazy_start; }`
  - `struct CooperativeSchedulerStats` (live compute/l1/l2/blocked/os/peak threads, per-tier queued counts, demotions, cooperative yields, rejected submissions, active limits)
  - `class CooperativeScheduler`:
    - `enum class SubmitStatus : uint8_t { ACCEPTED, QUEUE_FULL, STOPPING }`
    - `void EnsureStarted()`, `void Stop()`, `bool IsStopping() const noexcept`
    - `void ReconfigureLimits(const CooperativeSchedulerConfig& cfg)`
    - `SubmitStatus TrySubmit(WorkloadTier tier, std::function<void()> task, uint64_t fair_key = 0, bool bypass_queue_cap = false)`
    - `bool SubmitAsync(WorkloadTier tier, uint64_t fair_key, std::function<void()> task)`
    - `Status RunParallel(uint32_t requested_workers, WorkloadTier tier, const std::function<Status()>& check_cancelled, const std::function<Status(uint32_t worker_id)>& worker_fn)`
    - `uint64_t NextFairKey() noexcept`, `static bool InParallelWorker() noexcept`
    - `uint32_t RecommendedParallelWorkers(WorkloadTier tier, uint32_t requested_max) const noexcept` (caps at `olap_max_cores`)
    - `bool ShouldYieldFast(WorkloadTier current_tier) const noexcept`
    - `void YieldIfHigherPriorityWaiting(WorkloadTier current_tier, SessionActivity* activity = nullptr, const std::atomic<bool>* cancel_flag = nullptr)`
    - `void OnThreadTierDemoted(WorkloadTier old_tier, WorkloadTier new_tier) noexcept`
    - `CooperativeSchedulerStats GetStats() const noexcept`
  - `struct WorkloadDemotionThresholds` (`kL0ToL1CpuNs = 5'000'000`, `kL0ToL1ScanRows = 4'096`, `kL1ToL2CpuNs = 25'000'000`, `kL1ToL2ScanRows = 65'536`, `kYieldQuantumNs = 2'000'000`, `kPollChunkStride = 16`)
  - `class QueryExecutionBudget`:
    - Constructed with `(CooperativeScheduler* scheduler, std::weak_ptr<QueryMemoryPool> query_memory_pool, SessionActivity* activity, WorkloadTier initial_tier = WorkloadTier::L0_OLTP, const std::atomic<bool>* cancel_flag = nullptr)`
    - `WorkloadTier tier() const noexcept`, `bool IsDemoted() const noexcept` (`tier >= L1_INTERACTIVE`)
    - `void OnBatchCheckpoint(uint64_t rows_delta, bool spilled_now, int64_t* local_last_clock_ns, uint32_t* local_chunk_counter)`
    - `void OnSpillTriggered() noexcept`, `void MaybeYield(int64_t now_ns)`

- [ ] **Step 1: Write failing unit tests in `tests/unit/cooperative_scheduler_test.cpp`**

Cover:
1. `PriorityOrderAndComputeCoresCap`: saturates `compute_cores`, verifies `L0_TXN_CONTROL > L0_OLTP > L1_INTERACTIVE > L2_OLAP` dequeue order and `active_compute <= compute_cores`.
2. `OlapMaxCoresAndDrrFairness`: verifies `active_l2 <= olap_max_cores` and interleaved fair completion across multiple `fair_key` rings.
3. `CooperativeYieldPreemptsL2ForWaitingL0`: `L2` workers yield via `YieldIfHigherPriorityWaiting` when `L0_OLTP` arrives, increment `cooperative_yields`, record `("CPU", "OlapThrottle")` on `SessionActivity` while parked, and resume seamlessly after `L0` finishes.
4. `OnExitBlockingIsNonBlockingAndPostWaitYieldEnforcesCap`: worker enters `ScopedBlockingWait` while holding a test mutex, `L0` work arrives, mutex-holding worker exits `ScopedBlockingWait` immediately without deadlocking against an `L0` task acquiring that same test mutex, then drops the mutex and parks cleanly on the subsequent `YieldIfHigherPriorityWaiting`.
5. `MidFlightDemotionEnforcesOlapMaxCoresWithoutL0Waiters`: `compute_cores = 4, olap_max_cores = 1`; 3 workers enter at `L0_OLTP`, demote mid-flight to `L2_OLAP` with `l0_waiting_count_ == 0`; `ShouldYieldFast(L2_OLAP)` returns `true` and excess workers park until `active_l2 <= 1`.
6. `L0TxnControlElasticCompensationUnderOlapSaturation`: all general + `L2_OLAP` workers blocked, `L0_TXN_CONTROL` still runs immediately and compensates if a control thread itself enters `ScopedBlockingWait` (zero deadlock!).
7. `NestedRunParallelFallsBackInlineAndStopWakesYieldedWorkers`: nested `RunParallel` inside a worker executes inline (`InParallelWorker() == true`); calling `Stop()` while `L2` workers are yielded on `resume_cv_` wakes and joins every thread cleanly.
8. `YieldedL2WorkerWakesPromptlyOnCancel`: under continuous `L0_OLTP` pressure, setting `cancel_flag = true` wakes a yielded `L2_OLAP` worker in `< 50ms`.
9. `QueueBackpressureBypassAndReconfigureLimits`: `L0_OLTP` returns `QUEUE_FULL` past `max_queued_tasks`, `L0_TXN_CONTROL` and `bypass_queue_cap = true` still return `ACCEPTED`; `ReconfigureLimits` adjusts `compute_cores` and `olap_max_cores` safely.
10. `LazyStartZeroWaitReapingAndExceptionSafety`: lazy start spawns `0` threads until first submit; elastic threads retire after `idle_shrink_timeout_ms` and are reaped on workers (never blocking `TrySubmit`); task exceptions do not leak tokens.
11. `QueryExecutionBudgetDemotionReparentsMemoryAndSetsActivityTier`: verifies `4096` rows / `5ms` triggers `L0 -> L1` + `QueryMemoryPool::ReparentToOlap()` (draining `OltpShieldedBytes()` to `0`) + `SessionActivity::Snapshot().workload_tier == "L1_INTERACTIVE"`; `65536` rows or `QueryMemoryPool::MarkSpilled()` triggers `L1 -> L2`; off-pool execution demotes cleanly without touching scheduler active counters.

- [ ] **Step 2: Register test target in `CMakeLists.txt` and verify compile/test failure**

Run: `cmake --build build/default --target rocksql_common_unit_tests` (expected fail: headers not created yet).

- [ ] **Step 3: Extend `SessionActivity` (`src/common/session_activity.{hpp,cpp}`), `QueryMemoryPool::MarkSpilled()` (`src/common/memory_pool.hpp`), and update `blocking_wait_scope.{hpp,cpp}` comments**

Add atomic `wait_event_type_`, `wait_event_`, `workload_tier_`, `backend_xmin_` (plus `ScopedWaitEvent` with nested save/restore, `OnTransactionStart(xid, xmin)`, `SetBackendXmin(xmin)`). In `SessionActivity::EndStatementExecution()`, clear `workload_tier_` and wait events cleanly. In `OnTransactionEnd()`, clear `xact_start_pg_usecs_`, `backend_xid_`, and `backend_xmin_`.

- [ ] **Step 4: Implement `CooperativeScheduler` (`src/common/cooperative_scheduler.{hpp,cpp}`) and `QueryExecutionBudget` (`src/common/workload_budget.{hpp,cpp}`)**

Follow all lock-ordering invariants:
- `CooperativeScheduler::mu_` is strictly below external locks; `OnExitBlocking` NEVER blocks; `TrySubmit` NEVER spawns/joins threads under `mu_` (deferring thread construction outside `mu_` and reaping retired threads on worker loop ticks and in `Stop()`).
- Cache-line-aligned atomic mirror struct (`alignas(64)`) holds `l0_waiting_count_`, `active_compute_`, `active_l1_`, `active_l2_`, `compute_cores_`, `interactive_max_cores_`, `olap_max_cores_` so `ShouldYieldFast()` pays only relaxed loads on one cache line.
- `thread_local WorkerTlsState* tls_worker_state` tracks whether the current OS thread is a scheduler worker, its `current_tier`, `is_l0_control_reserved`, and `in_parallel_worker` flag (keeping total TLS files to 1 new file replacing 2 deleted files).
- `RecommendedParallelWorkers(tier, requested_max)` clamps to `std::min(requested_max, olap_max_cores)` (and `>= 1`).

- [ ] **Step 5: Build and run `CooperativeSchedulerTest` under `default`, `asan-ubsan`, and `tsan`**

Run:
- `cmake --build build/default --target rocksql_common_unit_tests && ./build/default/rocksql_common_unit_tests --gtest_filter="CooperativeSchedulerTest.*"`
- `cmake --build build/tsan --target rocksql_common_unit_tests && ./build/tsan/rocksql_common_unit_tests --gtest_filter="CooperativeSchedulerTest.*"`
Expected: `100%` PASS with `0` compiler warnings and `0` TSan races.

- [ ] **Step 6: Commit Task 1**

```bash
git add CMakeLists.txt src/common/session_activity.hpp src/common/session_activity.cpp src/common/memory_pool.hpp src/common/blocking_wait_scope.hpp src/common/blocking_wait_scope.cpp src/common/cooperative_scheduler.hpp src/common/cooperative_scheduler.cpp src/common/workload_budget.hpp src/common/workload_budget.cpp tests/unit/cooperative_scheduler_test.cpp
git commit -m "feat(common): add cooperative MLFQ scheduler, workload budget, and atomic wait events"
```

---

### Task 2: Execution Engine Cutover — Replace `ParallelExecutor`, `OlapAdmissionGate`, and `OlapPlanClassifier` with `CooperativeScheduler` & `QueryExecutionBudget`

**Files:**
- Delete: `src/execution/parallel_executor.hpp`
- Delete: `src/execution/parallel_executor.cpp`
- Delete: `src/execution/olap_admission_gate.hpp`
- Delete: `src/execution/olap_plan_classifier.hpp`
- Delete: `src/execution/olap_plan_classifier.cpp`
- Modify: `CMakeLists.txt` (remove `olap_plan_classifier.cpp` and `parallel_executor.cpp` from `rocksql_execution`)
- Modify: `src/common/io/spill_engine.cpp` & `src/common/io/sorted_spill_file.cpp` (call `op_pool->query_pool()->MarkSpilled()` on first spill/eviction/flush)
- Modify: `src/execution/exec_context.hpp` (`EngineServices::scheduler`, `QueryState::workload_budget`; remove `parallel_executor`, `olap_gate`, `olap_slot_acquired`, `inside_olap_query`, `is_oltp_shielded`)
- Modify: `src/ddl/ddl_context.hpp` (remove `parallel_executor`, `olap_gate`; keep `scheduler` only if needed)
- Modify: `src/execution/pipeline.hpp`, `src/execution/pipeline.cpp`, `src/execution/pipeline_builder.cpp`, `src/execution/dag_scheduler.cpp`, `src/execution/parallel_gather.cpp`
- Modify: `src/execution/operators/hash_agg_combine.cpp`, `src/execution/operators/hash_join_build.cpp`, `src/execution/operators/join_operators.hpp`, `src/execution/operators/sort.cpp`
- Modify: `src/execution/operators/seq_scan.cpp`, `src/execution/operators/index_scan.cpp`, `src/execution/operators/multi_index_scan.cpp`, `src/execution/operators/recursive_union.cpp`, `src/execution/operators/table_func.cpp`, `src/execution/operators/values.cpp` (add `OnBatchCheckpoint` & dynamic `fill_cache = false` once `budget->IsDemoted()`)
- Modify: `src/execution/stats/stats_analyzer.hpp`, `src/execution/stats/stats_analyzer.cpp` (accept optional `QueryExecutionBudget*` for `L2_OLAP` cooperative yields in `ScanAndSampleTable`)
- Modify: `src/server/resource_scheduler.hpp`, `src/server/resource_scheduler.cpp`, `src/server/database.hpp`, `src/server/database.cpp`, `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_streaming.cpp` (construct `CooperativeScheduler` in `ResourceScheduler`, thread `scheduler` into `ExecContext`, dispatch `AUTO-ANALYZE` at `L2_OLAP` onto `CooperativeScheduler`, expose `Session::ActiveStreamWorkloadTier()`, drop all `OlapAdmissionGuard` logic; `WorkerPool` stays wired to `PgServer` only until Task 3)
- Modify: `src/catalog/catalog_store.hpp`, `src/planner/physical_expr.hpp` (clean stale doc comments referencing `ParallelExecutor`/`OlapPlanClassifier`)
- Modify tests: `tests/unit/htap_isolation_test.cpp`, `tests/integration/htap_isolation_integration_test.cpp`, `tests/unit/native_parallel_exec_test.cpp`, `tests/unit/radix_dag_gather_parallel_test.cpp`, `tests/integration/radix_dag_gather_integration_test.cpp`, `tests/integration/parallel_runtime_filter_test.cpp`, `tests/unit/memory_governance_test.cpp`, `tests/integration/memory_governance_integration_test.cpp`, `tests/unit/oltp_fast_path_test.cpp`, `tests/integration/oltp_fast_path_integration_test.cpp`, `tests/unit/exec_hardening_telemetry_test.cpp`, `tests/integration/array_struct_test.cpp`, `tests/unit/worker_pool_test.cpp` (update `ResourceScheduler` test assertions until Task 3 deletes `worker_pool_test.cpp`)

**Interfaces:**
- Consumes: `CooperativeScheduler`, `QueryExecutionBudget`, `QueryMemoryPool::MarkSpilled()` (Task 1)
- Produces:
  - `ResourceScheduler::scheduler() -> CooperativeScheduler*`
  - `ExecContext::services.scheduler` (`CooperativeScheduler*`) and `ExecContext::state.workload_budget` (`std::shared_ptr<QueryExecutionBudget>`)
  - `Session::ActiveStreamWorkloadTier() const noexcept -> WorkloadTier` (reads active stream/portal `workload_budget->tier()`, defaulting to `WorkloadTier::L0_OLTP`)
  - All execution operators, `Pipeline`, `DagScheduler`, `ParallelGather`, and `AUTO-ANALYZE` running exclusively on `CooperativeScheduler` + `QueryExecutionBudget`

- [ ] **Step 1: Write/update failing `RuntimeDemotionTest` cases in `tests/unit/htap_isolation_test.cpp` and `tests/integration/htap_isolation_integration_test.cpp`**

Replace legacy `OlapPlanClassifier` / `OlapAdmissionGate` tests with runtime demotion tests verifying:
1. Unanalyzed large table scan starts at `L0_OLTP` (`OLTP_SHIELDED`), demotes `L0 -> L1` past `4,096` rows (calling `ReparentToOlap()`, vacating `OltpShieldedBytes()`), switches subsequent scans to `fill_cache = false`, and demotes `L1 -> L2` past `65,536` rows.
2. `generate_series(1, 100000)` TVF and recursive CTE demote to `L2_OLAP` despite having zero table rows.
3. Spill-triggered immediate demotion to `L2_OLAP` when `work_mem` is tight on HashAgg/Sort/HashJoin.
4. `BEGIN; <heavy OLAP>` demotes out of `L0_OLTP` within `4,096` rows / `5ms` CPU and does not starve concurrent OLTP `COMMIT`s.
5. `AUTO-ANALYZE` runs at `WorkloadTier::L2_OLAP` on `CooperativeScheduler` inside `olap_max_cores`.

- [ ] **Step 2: Delete the 5 legacy execution files and migrate `execution/`, `common/io/`, `ResourceScheduler`, `Database`, `Session`, and tests**

Key details:
- `PipelineBuilder::BuildExecutor`:
  - Allocates `query_memory_pool` starting at `MemoryClass::OLTP_SHIELDED` (unless an enclosing `ExecContext::state.workload_budget` already exists — nested subqueries/CTEs inherit parent `workload_budget` and `query_memory_pool`!).
  - Allocates `state.workload_budget = std::make_shared<QueryExecutionBudget>(services.scheduler, state.query_memory_pool, services.activity, WorkloadTier::L0_OLTP, cancel_flag)` and sets `activity->SetWorkloadTier("L0_OLTP")` if `activity != nullptr`.
- `PipelineDriver::Step()` and source operators (`SeqScan`, `IndexScan`, `MultiIndexScan`, `AdaptiveInljProbe`, `RecursiveUnion`, `TableFunc`, `Values`):
  - Maintain stack-local `int64_t last_clock_ns = 0; uint32_t chunk_counter = 0;` and call `budget->OnBatchCheckpoint(chunk.size(), /*spilled_now=*/false, &last_clock_ns, &chunk_counter)` after each chunk/morsel.
  - Scan operators check `budget != nullptr && budget->IsDemoted()` (in addition to existing static cold-scan hints like full-table seq scan) so any demoted scan (even on unanalyzed tables!) sets `ScanReadOptions.fill_cache = false`.
- `Pipeline::Execute`, `DagScheduler::RunStages`, `ParallelGatherState`, `HashJoinBuild`, `HashAggCombine`, `Sort`:
  - Replace `parallel_executor->RunParallel(n, ctx, fn)` with `scheduler->RunParallel(n, tier, [&ctx]() { return ctx.CheckCancelled(); }, fn)` and `ParallelExecutor::InParallelWorker()` with `CooperativeScheduler::InParallelWorker()`.
  - `ParallelGatherState` submits `RunWorkerBurst` via `scheduler->SubmitAsync(budget->tier(), fair_key, ...)` with zero `OlapAdmissionGuard` release/re-acquire.
- `ResourceScheduler::RunAutoAnalyzeNow()` dispatches `auto_analyze_tick_fn_` onto `scheduler_` at `WorkloadTier::L2_OLAP` (waiting on completion via mutex/cv while checking `auto_analyze_stop_`) so `auto_analyze_thread_` stays a lightweight timer thread.
- `Session::PullStreamingBatch` removes all `OlapAdmissionGuard` re-acquire code; streaming `Portal` / `StreamingQueryState` retains `ExecContext` (including `std::shared_ptr<QueryExecutionBudget>`), so `Session::ActiveStreamWorkloadTier()` returns `budget->tier()`.

- [ ] **Step 3: Build & run affected unit/integration tests under `default` and `tsan`**

Run:
- `cmake --build build/default`
- `ctest --test-dir build/default --output-on-failure -R "HtapIsolation|NativeParallel|RadixDag|MemoryGovernance|OltpFastPath|ExecHardening|ParallelRuntimeFilter|ArrayStruct"`
- `cmake --build build/tsan --target rocksql_execution_unit_tests htap_isolation_integration_test`
- `./build/tsan/rocksql_execution_unit_tests --gtest_filter="*Htap*:*Parallel*:*Memory*"`
- `./build/tsan/htap_isolation_integration_test`
Expected: `100%` PASS with `0` warnings and `0` TSan races.

- [ ] **Step 4: Commit Task 2**

```bash
git rm src/execution/parallel_executor.hpp src/execution/parallel_executor.cpp src/execution/olap_admission_gate.hpp src/execution/olap_plan_classifier.hpp src/execution/olap_plan_classifier.cpp
git add CMakeLists.txt src/ tests/
git commit -m "refactor(execution): replace parallel executor and static OLAP gate with cooperative MLFQ demotion"
```

---

### Task 3: Server Wire & CLI/GUC Cutover — Delete `WorkerPool`, Unify `PgServer`/`PgConnection` on `CooperativeScheduler`, Replace CLI Knobs (`--olap-max-cores`)

**Files:**
- Delete: `src/server/worker_pool.hpp`
- Delete: `src/server/worker_pool.cpp`
- Delete: `tests/unit/worker_pool_test.cpp`
- Modify: `CMakeLists.txt` (remove `src/server/worker_pool.cpp` from `rocksql_server`, remove `tests/unit/worker_pool_test.cpp` from `rocksql_server_wire_unit_tests`)
- Modify: `src/common/config.hpp` (delete `parallel_query_threads`, `max_concurrent_olap_queries`, `kMaxConcurrentOlapQueriesCeiling`; add `uint32_t olap_max_cores = 0` and `kMaxOlapMaxCoresCeiling = 64`)
- Modify: `src/server/concurrency_policy.hpp` (rename/replace fields cleanly: `compute_cores`, `max_threads`, `olap_max_cores`, `interactive_max_cores`, `l0_control_reserved_threads`, `max_queued_tasks`, `worker_idle_shrink_ms`, `gc_interval_ms`, `auto_analyze_interval_ms`; delete `parallel_query_threads`, `max_concurrent_olap`, `max_olap_waiters`)
- Modify: `src/server/resource_scheduler.hpp`, `src/server/resource_scheduler.cpp` (delete `CreateWorkerPool`; update `ResourceSchedulerSnapshot` to expose `CooperativeSchedulerStats`; enforce shutdown ordering: `StopAutoAnalyzeThread()` and `StopGcThread()` strictly BEFORE `scheduler_->Stop()`)
- Modify: `src/server/wire/pg_server.hpp`, `src/server/wire/pg_server.cpp` (borrow `db_->resource_scheduler()->scheduler()` directly instead of owning `std::unique_ptr<WorkerPool>`; if non-zero overrides passed to `PgServer`, call `scheduler_->ReconfigureLimits(...)`; call `scheduler_->EnsureStarted()` in `PgServer::Start()`; update `GetWorkerPoolStats()` -> `GetSchedulerStats()`)
- Modify: `src/server/wire/pg_connection.hpp`, `src/server/wire/pg_connection.cpp`, `src/server/wire/wire_codec.hpp` (dispatch using `WorkloadTier`: `L0_TXN_CONTROL` for explicit txn control, `IN_TXN`/`FAILED_TXN` new statements, protocol metadata steps, and disconnect/timeout cleanup; `L0_OLTP` for idle queries; `session_->ActiveStreamWorkloadTier()` with `bypass_queue_cap = true` for streaming continuations in `DrainSimpleStatement` and `Handle(ExecuteMsg)`)
- Modify: `src/server/cli_config.cpp` (delete `--max-concurrent-olap-queries` and `--parallel-query-threads`; add `--olap-max-cores` / `ROCKSQL_OLAP_MAX_CORES` range `[0, 64]` registered in `ValidateUnconsumedEnvVars`)
- Modify: `src/server/guc_registry.cpp` (add `POSTMASTER_RO` `SHOW olap_max_cores` and `SHOW worker_threads` reflecting resolved `ConcurrencyPolicy`)
- Modify: `src/server/database.cpp` (remove stale references to `parallel_query_threads`/`max_concurrent_olap_queries` in startup log/config)
- Modify tests: `tests/unit/asio_server_test.cpp`, `tests/unit/logging_cli_test.cpp`, `tests/unit/cooperative_scheduler_test.cpp` (add `ConcurrencyPolicy` & `ResourceScheduler` stop-ordering tests)

**Interfaces:**
- Consumes: `CooperativeScheduler::{TrySubmit, ReconfigureLimits, EnsureStarted, GetStats}` (Task 1), `Session::ActiveStreamWorkloadTier()` (Task 2)
- Produces:
  - Single-pool wire + execution runtime (`PgServer` borrowing `Database::resource_scheduler()->scheduler()`)
  - `DbConfig::olap_max_cores`, CLI `--olap-max-cores` / `ROCKSQL_OLAP_MAX_CORES`, `SHOW olap_max_cores`, `SHOW worker_threads`
  - `ResourceScheduler::GetSnapshot()` returning `CooperativeSchedulerStats` + `gc_thread_running` + `auto_analyze_thread_running`

- [ ] **Step 1: Add failing tests for streaming continuation tier/bypass, CLI `--olap-max-cores`, `SHOW olap_max_cores`, and `ResourceScheduler::Stop()` under active `AUTO-ANALYZE`**

In `tests/unit/asio_server_test.cpp`:
- `StreamingContinuationDispatchesAtDemotedTierAndBypassesQueueCap`: starts `PgServer` with small `max_queued_tasks`, runs a streaming query that demotes past `4,096` rows, verifies batches `2..N` complete with zero `53300` errors even under concurrent `L0` traffic and `demotions_l0_to_l1 > 0`.
In `tests/unit/logging_cli_test.cpp`:
- Verify `--olap-max-cores` and `ROCKSQL_OLAP_MAX_CORES` valid range `[0, 64]` + invalid rejection, and verify `--max-concurrent-olap-queries` / `--parallel-query-threads` are rejected as unknown flags.
In `tests/unit/cooperative_scheduler_test.cpp`:
- `ConcurrencyPolicyResolveOlapMaxCoresAndInteractiveBudget`: verifies `olap_max_cores = max(1, compute_cores / 2)` default, `[1, compute_cores]` clamping, `interactive_max_cores = max(olap_max_cores, ceil(compute_cores * 3 / 4))`.
- `ResourceSchedulerStopDrainsActiveAutoAnalyzeCleanly`: triggers an active `AUTO-ANALYZE` task dispatched onto `CooperativeScheduler` and calls `ResourceScheduler::Stop()`, asserting prompt clean exit with zero hang.

- [ ] **Step 2: Delete `worker_pool.{hpp,cpp}` and `worker_pool_test.cpp`; migrate `PgServer`, `PgConnection`, `ResourceScheduler`, `ConcurrencyPolicy`, `cli_config`, and `guc_registry`**

Ensure `PgServer` never creates a second thread pool and never calls `scheduler_->Stop()` on `PgServer::Stop()` (since `ResourceScheduler` owns `scheduler_`; `PgServer::Stop()` simply stops accepting, cancels active sessions via `SessionRegistry::CancelAllForShutdown()`, and joins `io_thread_` once all active connection coroutines drain!). Wait — verify `PgServer::Stop()` waits for in-flight wire session tasks submitted to `scheduler_` to finish before destroying `PgConnection`! (`PgConnection` uses `std::shared_ptr<PgConnection>` captured in posted tasks + `active_connections_` drain — verify `PgServer::Stop()` drains active wire tasks cleanly without stopping `Database`'s shared `CooperativeScheduler`, so restarting `PgServer` on the same `Database` works seamlessly!).

- [ ] **Step 3: Build & run wire, CLI, and scheduler tests under `default`, `asan-ubsan`, and `tsan`**

Run:
- `cmake --build build/default`
- `ctest --test-dir build/default --output-on-failure -R "CooperativeScheduler|AsioServer|LoggingCli"`
- `cmake --build build/tsan --target rocksql_server_wire_unit_tests rocksql_common_unit_tests`
- `./build/tsan/rocksql_server_wire_unit_tests --gtest_filter="AsioServerTest.*"`
Expected: `100%` PASS with `0` warnings and `0` TSan races.

- [ ] **Step 4: Commit Task 3**

```bash
git rm src/server/worker_pool.hpp src/server/worker_pool.cpp tests/unit/worker_pool_test.cpp
git add CMakeLists.txt src/ tests/
git commit -m "refactor(server): unify wire server onto cooperative scheduler and replace OLAP CLI knobs"
```

---

### Task 4: `pg_stat_activity` 17-Column Upgrade, All 5 `ScopedWaitEvent` Wait Sites, Auto-Commit XID/Xmin & `pg_catalog.rocksql_scheduler_stats`

**Files:**
- Modify: `src/txn/lock_manager.cpp` (add `ScopedWaitEvent(activity, "Lock", is_mdl ? "relation" : "tuple")` alongside `ScopedBlockingWait`)
- Modify: `src/txn/ssi_manager.cpp` (add `ScopedWaitEvent(activity, "IPC", "SafeSnapshot")` alongside `ScopedBlockingWait`)
- Modify: `src/txn/txn_manager.cpp` (add `ScopedWaitEvent(activity, "WAL", "GroupCommit")` around group-commit wait; thread optional `SessionActivity*` into `Commit()` or `Transaction` if not already present)
- Modify: `src/common/session_activity.cpp` (add `ScopedWaitEvent(const_cast<SessionActivity*>(this), "Timeout", "PgSleep")` inside `SleepUntilInterruptible`)
- Modify: `src/server/txn_statement_scope.cpp` (call `activity_->OnTransactionStart(raw_txn->txn_id(), raw_txn->read_ts())` when creating implicit autocommit `owned_txn_`, and `activity_->OnTransactionEnd()` on commit/abort of `owned_txn_`; update `SetBackendXmin(txn_->read_ts())` on `IN_TXN` statement snapshot refresh)
- Modify: `src/server/session.cpp` (pass `active_txn_->read_ts()` to `OnTransactionStart` in `SyncActivityTxnState()` and clear `workload_tier` on transition to `idle` / `idle in transaction`)
- Modify: `src/common/engine_telemetry.hpp` (add `struct SchedulerStatsSnapshot` and `virtual SchedulerStatsSnapshot SnapshotSchedulerStats() const = 0`)
- Modify: `src/server/database.hpp`, `src/server/database.cpp` (implement `SnapshotSchedulerStats()` from `resource_scheduler_->GetSnapshot()`)
- Modify: `src/catalog/pg_catalog/live_tables.cpp` (append `wait_event_type`, `wait_event`, `workload_tier`, `backend_xmin` to `kPgStatActivityCols` and `MaterializePgStatActivity`; register `pg_catalog.rocksql_scheduler_stats` with all 20 columns from spec Section 3.3)
- Modify: `tests/integration/session_timeouts_activity_test.cpp:542-546`, `tests/sqllogictest/suites/session_timeouts_activity.test:685-694`, `tests/e2e/test_session_control.py:428-433, 454-455` (update legacy autocommit `xact_start IS NULL`/`backend_xid IS NULL` assertions per spec Section 3.3 `Architect's Call`)
- Create: `tests/integration/pg_stat_activity_scheduler_stats_test.cpp` & register in `CMakeLists.txt`

**Interfaces:**
- Consumes: `SessionActivity::{SetWaitEvent, ClearWaitEvent, SetWorkloadTier, SetBackendXmin, OnTransactionStart}`, `ScopedWaitEvent` (Task 1), `ResourceScheduler::GetSnapshot()` (Task 3)
- Produces:
  - 17-column `pg_catalog.pg_stat_activity` (columns 1..13 unchanged; 14..17 = `wait_event_type`, `wait_event`, `workload_tier`, `backend_xmin`)
  - 20-column `pg_catalog.rocksql_scheduler_stats` via `EngineTelemetryProvider::SnapshotSchedulerStats()`
  - Live `ScopedWaitEvent` instrumentation at all 5 wait sites (`Lock`/`IPC`/`WAL`/`CPU`/`Timeout`)

- [ ] **Step 1: Write failing `tests/integration/pg_stat_activity_scheduler_stats_test.cpp`**

Verify:
1. All 17 columns of `pg_stat_activity` in exact positional order (`1..13` backward-compatible + `14=wait_event_type`, `15=wait_event`, `16=workload_tier`, `17=backend_xmin`).
2. Active autocommit query (`SELECT pg_sleep(5)` and heavy autocommit OLAP scan) exposes non-NULL `xact_start`, `backend_xid > 0`, `backend_xmin > 0`, `wait_event_type = 'Timeout'` / `wait_event = 'PgSleep'` (for `pg_sleep`), and `workload_tier = 'L1_INTERACTIVE'` or `'L2_OLAP'` (for heavy scan); returning to `idle` clears all four to `NULL`.
3. Row-lock waiter exposes `wait_event_type = 'Lock'`, `wait_event = 'tuple'`; table MDL waiter exposes `wait_event_type = 'Lock'`, `wait_event = 'relation'`; `SERIALIZABLE READ ONLY DEFERRABLE` waiter exposes `wait_event_type = 'IPC'`, `wait_event = 'SafeSnapshot'`.
4. `SELECT * FROM pg_catalog.rocksql_scheduler_stats` returns 1 row with all 20 columns matching configured `compute_cores`, `olap_max_cores`, `interactive_max_cores`, `demotions_l0_to_l1`, `demotions_l1_to_l2`, `cooperative_yields`, `gc_thread_running`, `auto_analyze_thread_running`; `SHOW olap_max_cores` and `SHOW worker_threads` match resolved policy.

- [ ] **Step 2: Wire all 5 `ScopedWaitEvent` sites, `TxnStatementScope`/`Session` autocommit visibility, `EngineTelemetryProvider`, and `pg_catalog/live_tables.cpp`**

Note: In `TxnManager::Commit()`, check whether `Transaction` already stores or can accept `SessionActivity*` (optional parameter with default `nullptr`) so `ScopedWaitEvent(activity, "WAL", "GroupCommit")` wraps the group-commit `cv.wait` cleanly without breaking any existing `Commit()` callers.

- [ ] **Step 3: Update the 3 pre-existing autocommit `pg_stat_activity` assertions and run tests**

Run:
- `cmake --build build/default --target pg_stat_activity_scheduler_stats_test session_timeouts_activity_test rocksql_sqllogictest`
- `./build/default/pg_stat_activity_scheduler_stats_test`
- `./build/default/session_timeouts_activity_test`
- `ctest --test-dir build/default --output-on-failure -R "session_timeouts_activity"`
Expected: `100%` PASS with `0` warnings.

- [ ] **Step 4: Commit Task 4**

```bash
git add CMakeLists.txt src/ tests/
git commit -m "feat(observability): add pg_stat_activity wait events, workload tier, backend_xmin, and rocksql_scheduler_stats"
```

---

### Task 5: Mixed-Workload OLTP P95/P99 Latency Isolation Benchmark Gate

**Files:**
- Create: `tests/integration/htap_p99_isolation_test.cpp`
- Modify: `CMakeLists.txt` (register `htap_p99_isolation_test` in `rocksql_integration` CTest suite)

**Interfaces:**
- Consumes: `Database`, `PgServer` / `CooperativeScheduler`, `pg_catalog.rocksql_scheduler_stats`, `pg_catalog.rocksql_storage_stats`, `RootMemoryPool::QueryCurrentBytes()` (Tasks 1–4)
- Produces: Automated empirical mixed-workload OLTP P50/P95/P99 latency isolation gate (`HtapP99IsolationTest`).

- [ ] **Step 1: Write `tests/integration/htap_p99_isolation_test.cpp`**

Design deterministic, non-flaky mixed-workload harness running with `sync_wal = true` and `worker_threads = 4`, `olap_max_cores = 2`, dispatching all OLTP and OLAP work through `CooperativeScheduler` (so real MLFQ compute tokens, `olap_max_cores` caps, and `2ms` cooperative yields are exercised!):
1. Populate a hot OLTP table (`oltp_accounts`: 2,000 rows, analyzed) and two large analytical tables (`olap_orders` **intentionally unanalyzed**, 80,000 rows; `olap_items`, 80,000 rows).
2. **Baseline Phase**: Run concurrent OLTP point `SELECT` + point `UPDATE` transactions (`sync_wal = true`) on `oltp_accounts` for a fixed operation count (e.g., 400 ops across 2 OLTP sessions), recording per-op latency and computing baseline P50 / P95 / P99.
3. **Mixed OLAP Storm Phase**: Launch concurrent heavy OLAP loops covering all 4 formerly blind-spotted classes simultaneously:
   - Unanalyzed large `olap_orders` full scan + aggregation
   - Explicit `BEGIN; SELECT ... FROM olap_orders JOIN olap_items ... GROUP BY ...; COMMIT;`
   - Zero-table `SELECT count(*), sum(x) FROM generate_series(1, 120000) AS g(x)` and recursive CTE
   - Concurrent background `AUTO-ANALYZE` & GC ticks
   While the OLAP storm is actively running, execute the same OLTP point `SELECT`/`UPDATE` workload (`sync_wal = true`) through `CooperativeScheduler` and compute mixed P50 / P95 / P99.
4. **Assertions & Telemetry Log**:
   - Print structured P50/P95/P99 baseline vs mixed report (`std::cout` / `RecordProperty`).
   - Assert `0` OLTP errors and `0` mid-stream `53300` OLAP errors.
   - Assert bounded OLTP tail latency: no multi-second stall (`mixed_p99_ms < std::max(500.0, baseline_p99_ms * 15.0)` — tight enough to catch any starvation/queue-head blocking while resilient to CI/debug CPU variance).
   - Assert `stats.demotions_l0_to_l1 > 0`, `stats.demotions_l1_to_l2 > 0`, `stats.cooperative_yields > 0`.
   - Assert `db->memory_pool()->QueryCurrentBytes() == 0` once all sessions return to idle.
   - Assert OLTP BlockCache hit ratio stays high after the OLAP storm (verifying dynamic `fill_cache = false` prevented cache eviction).

- [ ] **Step 2: Build & run `htap_p99_isolation_test` under `default` and `tsan`**

Run:
- `cmake --build build/default --target htap_p99_isolation_test && ./build/default/htap_p99_isolation_test`
- `cmake --build build/tsan --target htap_p99_isolation_test && ./build/tsan/htap_p99_isolation_test`
Expected: PASS with logged P50/P95/P99 latency isolation metrics and `0` TSan races.

- [ ] **Step 3: Commit Task 5**

```bash
git add CMakeLists.txt tests/integration/htap_p99_isolation_test.cpp
git commit -m "test(integration): add mixed-workload OLTP P95/P99 latency isolation gate"
```

---

### Task 6: Compile Firewall Rule `3b`, TLS Allowlist Cleanup, Full Multi-Build/Sanitizer/E2E Verification & Roadmap Ledger Update

**Files:**
- Modify: `scripts/check_layer_deps.py`
  - Update Rule `2k` comment (replace `WorkerPool` with `CooperativeScheduler`).
  - Update Rule `2l` (remove stale `olap_admission_gate.hpp` check; retain `server/session_internal.hpp` privacy check).
  - Update Rule `2n` `tls_allowlist`: remove `execution/olap_admission_gate.hpp` and `execution/parallel_executor.cpp`, add `common/cooperative_scheduler.cpp` (reducing allowlist from 6 files to 5 files!).
  - Add Rule `3b`: ban `#include` of retired scheduling headers (`server/worker_pool.hpp`, `execution/parallel_executor.hpp`, `execution/olap_admission_gate.hpp`, `execution/olap_plan_classifier.hpp`) across `src/` and `tests/`, and assert all 7 deleted files (`src/server/worker_pool.{hpp,cpp}`, `src/execution/parallel_executor.{hpp,cpp}`, `src/execution/olap_admission_gate.hpp`, `src/execution/olap_plan_classifier.{hpp,cpp}`) do not exist on disk.
- Modify: `docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md` (mark Stage `8.2` `[x]` Complete with spec/plan links and commit hash)
- Modify: `docs/superpowers/specs/2026-12-09-p8-2-cooperative-mlfq-scheduler-design.md` (set `Status: Completed`)

**Interfaces:**
- Consumes: Clean deletion of all 7 retired files from Tasks 2–3
- Produces: Permanent compile-firewall Rule `3b` + verified `default`/`asan-ubsan`/`tsan`/`e2e_pytest` green baseline + updated roadmap ledger.

- [ ] **Step 1: Update `scripts/check_layer_deps.py` with Rule `3b` and TLS allowlist cleanup**

Run: `python3 scripts/check_layer_deps.py`
Expected: `All compile-firewall checks PASSED.` with `0` SCCs and Rule `3b` `[OK]`.

- [ ] **Step 2: Run full multi-preset verification (`default`, `asan-ubsan`, `tsan`, `e2e_pytest`)**

Run:
1. `cmake --build build/default` (`0` warnings) & `ctest --test-dir build/default --output-on-failure -E "e2e_pytest" -j4`
2. `cmake --build build/asan-ubsan` (`0` warnings) & unit + scheduler/HTAP/activity integration tests
3. `cmake --build build/tsan` (`0` warnings) & unit + scheduler/HTAP/activity integration tests
4. `.venv/bin/pytest tests/e2e/ -v` (`100%` PASS including updated `test_session_control.py`)
5. `python3 scripts/check_layer_deps.py`

- [ ] **Step 3: Update roadmap ledger & spec status, then commit**

```bash
git add scripts/check_layer_deps.py docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md docs/superpowers/specs/2026-12-09-p8-2-cooperative-mlfq-scheduler-design.md docs/superpowers/plans/2026-12-09-p8-2-cooperative-mlfq-scheduler.md
git commit -m "chore(ci): enforce cooperative scheduler firewall rules and update HTAP roadmap"
```
