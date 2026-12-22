# Cooperative MLFQ Scheduler

`CooperativeScheduler` (`src/runtime/cooperative_scheduler.{hpp,cpp}`, `src/runtime/scheduler_workers.cpp`) is a single core-aligned thread pool in `rocksql_common` shared across PostgreSQL wire sessions (`PgServer`), intra-query parallel pipelines, gathers, and large-graph/spatial analytics (`RunParallel` / `SubmitAsync`), `ResourceScheduler`'s multiplexed background maintenance (`AUTO_ANALYZE`, `PARTITION_MAINT`, `APPEND_ONLY_MAINT`, `CAGG_REFRESH`), and all five sidecar engines via `SidecarSyncDriver` (Dekker lost-wakeup-free `L1_INTERACTIVE` sync and coalesced `L2_OLAP` compaction).

Related documentation:
- [Hierarchical Memory Governance](./memory-governance.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Server Lifecycle](../server/server-lifecycle.md)
- [Server Configuration](../operations/configuration.md)
- [Engineering Conventions](../development/conventions.md)

---

## 1. 4-Tier Priority Architecture & Core Caps

| Tier (`WorkloadTier`) | Workload | Core Budget / Cap | Queueing Policy |
|---|---|---|---|
| `L0_TXN_CONTROL` | `COMMIT`, `ROLLBACK`, `SAVEPOINT`, session teardown/abort | Isolated reserved lane (`l0_control_reserved = max(2, compute_cores / 2)`), elastic compensation up to `4x` | Always bypasses `max_queued_tasks` (`4096`); never starved by saturated OLTP/OLAP |
| `L0_OLTP` | Default entry for all queries & DML | Up to `100%` of `compute_cores` (`max(4, hw_threads)`) | Lock-free direct core-worker handoff (`CoreWorkerSlot` + `spinning_mask`) with FIFO `l0_oltp_queue_` slow path; preempts demoted `L1`/`L2` cooperatively |
| `L1_INTERACTIVE` | Mid-flight demoted medium queries & sidecar `WakeSync` | `interactive_max_cores` (default `max(olap_max_cores, ceil(0.75 * compute_cores))`, shared with `L2`) | Per-`fair_key` round-robin `FairRing` (DRR); yields to waiting `L0` or over-cap |
| `L2_OLAP` | Heavy analytical queries, parallel graph analytics (`GraphPageRank`/`GraphWcc`), `AUTO-ANALYZE`, sidecar backfills & compaction | Hard cap `olap_max_cores` (default `max(1, compute_cores / 2)`, clamped `[1, compute_cores]`) | Per-`fair_key` round-robin `FairRing` (DRR); yields to waiting `L0` or over-cap |

Intra-query parallel fanout (`RecommendedParallelWorkers`) is clamped to `[1, min(requested_max, olap_max_cores)]` across all tiers so stage-1 parallel scans never saturate `L0_OLTP` headroom. `RunParallel()` uses caller-participates dispatch (`worker_id = 0` runs inline) and wraps helper waits in `ScopedBlockingWait`.

---

## 2. `QueryExecutionBudget`: Dynamic MLFQ Demotion & Cooperative Yielding

`QueryExecutionBudget` (`src/runtime/workload_budget.{hpp,cpp}`) tracks cumulative `scanned_rows_`, `cpu_ns_`, and `spilled_` across operators, streaming portals, and sibling parallel workers:

```text
  L0_OLTP
     │  cpu >= 5 ms  OR  scanned_rows >= 4,096
     ▼
  L1_INTERACTIVE   ──▶  QueryMemoryPool::ReparentToOlap()
     │                  SessionActivity::SetWorkloadTier("L1_INTERACTIVE")
     │                  Subsequent cold scans switch to kOlapScanReadOptions
     │
     │  cpu >= 25 ms  OR  scanned_rows >= 65,536  OR  any operator spills
     ▼
  L2_OLAP          ──▶  SessionActivity::SetWorkloadTier("L2_OLAP")
                        Hard-capped at olap_max_cores; yields on L0 contention
```

| Constant (`WorkloadDemotionThresholds`) | Value | Role |
|---|---|---|
| `kL0ToL1CpuNs` | `5,000,000 ns` (`5 ms`) | Cumulative CPU threshold for `L0_OLTP -> L1_INTERACTIVE` |
| `kL0ToL1ScanRows` | `4,096` rows | Cumulative scanned-row threshold for `L0_OLTP -> L1_INTERACTIVE` |
| `kL1ToL2CpuNs` | `25,000,000 ns` (`25 ms`) | Cumulative CPU threshold for `L1_INTERACTIVE -> L2_OLAP` |
| `kL1ToL2ScanRows` | `65,536` rows | Cumulative scanned-row threshold for `L1_INTERACTIVE -> L2_OLAP` |
| `kYieldQuantumNs` | `2,000,000 ns` (`2 ms`) | Minimum CPU slice before yielding for `L0` preemption (bypassed immediately if `IsOverCoreCapFast()`) |
| `kPollChunkStride` | `16` chunks | Amortizes `steady_clock::now()` syscalls so short OLTP queries pay zero clock overhead |

---

## 3. Lock-Free `L0_OLTP` Direct Handoff & Cache-Line Isolation

`CooperativeScheduler` isolates read-mostly configuration limits, slow-path MLFQ hints, hot `L0_OLTP` handoff atomics, and 64 per-core worker slots onto separate cache lines so steady-state `L0_OLTP` tasks pay **0 `mu_` locks and 0 `general_cv_.notify_one()` syscalls**:

```text
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ ColdConfigAtomics   (alignas(64) — Shared MESI; ctor/ReconfigureLimits) │
  │   compute_cores, interactive_max_cores, olap_max_cores,                 │
  │   max_queued_tasks, spin_before_park_us, reconfigure_epoch              │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ SlowPathHintAtomics (alignas(64) — Read-Only in steady L0_OLTP;         │
  │   updated only under mu_ / Stop() via SyncSlowPathHintsLocked(seq_cst): │
  │   l0_waiting_count, total_queued, slow_tier_runnable_count,             │
  │   slow_eligible_count, active_l1, active_l2, yielded_total,             │
  │   exited_workers_pending, started, stopping)                            │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ HandoffHotAtomics   (alignas(64) — ONLY shared mutated line on L0_OLTP) │
  │   spinning_mask (uint64_t), active_compute, general_running             │
  ├─────────────────────────────────────────────────────────────────────────┤
  │ handoff_slots_[0..63]  (64 × alignas(128) CoreWorkerSlot = 8 KiB)       │
  │   state: HandoffSlotState { IDLE, SPINNING, READY, CANCELLED }          │
  │   task:  std::function<void()>    |   direct_handoffs (per-slot atomic) │
  └─────────────────────────────────────────────────────────────────────────┘
```

### 3.1 5-Step `TryDirectHandoffL0Oltp` Protocol

When `TrySubmit(L0_OLTP)` observes `started && !stopping && l0_waiting_count == 0` within queue capacity:
1. **Zero-Write Hint Check**: Return `false` if `active_compute >= compute_cores`.
2. **Core-Packing Claim**: Claim the lowest set bit (`std::countr_zero(mask)`) in `handoff_hot_.spinning_mask` via `seq_cst` CAS, packing active OLTP traffic onto cores `0..K-1` so idle higher-index cores stay parked at 0% CPU.
3. **Priority-Inversion & Token Gate**: Re-check `stopping` and `l0_waiting_count > 0` (`seq_cst`, preventing `L0_OLTP` from overtaking `L0_TXN_CONTROL`) and acquire a compute token via `TryAcquireComputeToken(compute_cores)`. On failure, publish `slot.state = CANCELLED` (`release`) and fall back to `mu_`.
4. **Task Publication**: Increment `general_running` (`release`), move `*task` into `slot.task`, and store `slot.state = READY` (`release`).
5. **Dekker Wake Check**: If `slow_eligible_count.load(seq_cst) > 0`, call `general_cv_.notify_one()`.

### 3.2 Fast-Finish Dekker Handshake & Cross-Platform `SpinForHandoff`

- **Fast-Finish Check**: After an un-demoted `L0_OLTP` core worker finishes with `spin_before_park_us > 0` (default `40 µs`) and zero slow-path/yielded/stopping/reap work, it releases `general_running` and `active_compute` (`seq_cst`), re-verifies all `seq_cst` Dekker hints, and enters `SpinForHandoff` without locking `mu_`.
- **Bounded Concurrent Spinners**: `MaxConcurrentSpinners(compute_cores) = min(compute_cores, min(max(4, compute_cores * 2 / 3), 8))`. Non-OLTP tiers (`L1_INTERACTIVE`, `L2_OLAP`, `L0_TXN_CONTROL`, demoted tasks) and startup idle cores never spin (`0%` idle CPU).
- **Two-Stage `SpinTimer` & `CpuPause()`**: Runs a 16-iteration clock-free fast-poll burst before arming `SpinTimer` (`CNTVCT_EL0`/`CNTFRQ_EL0` on GCC/Clang ARM64, `steady_clock` every 64 pauses on x86-64). `CpuPause()` emits `isb` on ARM64 and `_mm_pause()` on x86-64.
- **`Withdraw` & Graceful `Stop()` Drain**: On timeout or slow-path wakeup, `Withdraw` executes `prev_mask = spinning_mask.fetch_and(~bit, seq_cst)`. If the bit was already cleared by a producer, the worker spins until `slot.state == READY` and executes the already-accepted task to completion even during `Stop()`, guaranteeing zero dropped `ACCEPTED` tasks and clean TSan single-writer/single-reader happens-before ordering.
- **Spinner-Aware Wake Suppression & Yielding**: `PlanGeneralWakeOrSpawnLocked()` suppresses redundant `general_cv_.notify_one()` syscalls when `popcount(spinning_mask) >= EligibleGeneralDemandLocked()`. `YieldIfHigherPriorityWaiting()` releases the compute token, records `("CPU", "OlapThrottle")` on `SessionActivity`, parks on `resume_cv_`, and resets the worker's local clock on resume so parked wait time is never billed to query CPU time.

---

## 4. `ScopedBlockingWait` Elastic Compensation & `30 s` Idle Shrink

Blocking engine wait sites (`LockManager`, `SsiManager`, `TxnManager` Group Commit / WAL sync, `SessionActivity` `pg_sleep`, sidecar `WaitForVisibleTs`, and `RunParallel` join waits) wrap sleeping `cv.wait` calls in `ScopedBlockingWait` (`src/common/obs/blocking_wait_scope.{hpp,cpp}`):
- **Zero-Overhead Off-Pool Fast Path & Re-Entrancy**: Uses a trivial POD `thread_local BlockingWaitHooks` table plus nesting depth counter; only `0 -> 1` calls `OnEnterBlocking` and `1 -> 0` calls `OnExitBlocking`.
- **Elastic Thread Spawning**: Releases the compute token (`--active_compute_`, `++blocked_general_threads_`) and spawns a compensation OS thread (strictly outside `mu_`, up to `max_threads` = `max(compute_cores * 8, 64)`) if eligible work is queued and no idle worker is sleeping.
- **30-Second Idle Shrink & Zero Detached Threads**: Elastic threads idle past `30,000 ms` push their `worker_id` onto `exited_worker_ids_` and exit cleanly; workers join retired threads between tasks (`ReapExitedThreads()`) and during `Stop()`—never on `TrySubmit()` callers (such as Asio I/O threads) and never detached.

---

## 5. Lock-Freedom Invariants, `ConcurrencyPolicy` & `ResourceScheduler`

### 5.1 Leaf-Lock Invariants

1. **Strict Leaf Mutex (`mu_`)**: `CooperativeScheduler::mu_` sits strictly below all external engine locks (`LockManager`, `SsiManager`, `TxnManager`, `SessionActivity`). Under `mu_`, the scheduler never runs user tasks, destroys user captures, spawns/joins `std::thread`, or locks `threads_mu_`.
2. **Independent `threads_mu_`**: Guards only `workers_` registration/reaping; never nested with `mu_`; `std::thread::join()` always runs outside both mutexes.
3. **Non-Blocking `OnExitBlocking`**: Updates counters under `mu_` and returns immediately without parking on `resume_cv_`, because callers may still hold an external wait mutex while unwinding `ScopedBlockingWait`.
4. **2-Thread `ResourceScheduler` Timer-Wheel Coordinator (`src/server/resource_scheduler.{hpp,cpp}`)**:
   In `0.2.0`, `ResourceScheduler` collapses 6 background OS threads down to **at most 2 OS maintenance threads**:
   - **Dedicated `gc_thread_`**: Runs periodic MVCC GC, `DeferredDropQueue` reclamation, and RocksDB compaction with `gc_cancel_requested_` so embedded `DbConfig` defaults (`gc_interval_ms = 30000`) never eagerly wake the `CooperativeScheduler` worker pool while idle and compaction never competes for `olap_max_cores`.
   - **Single Timer-Wheel `maint_coord_thread_`**: Multiplexes all 5 non-GC periodic tasks declared in `MaintenanceTaskId` (bounded by `kMaxMaintenanceIntervalMs = 3,600,000` ms, except `HEALTH_SUMMARY` up to `86,400,000` ms):
     - `HEALTH_SUMMARY` runs inline on `maint_coord_thread_`.
     - `AUTO_ANALYZE`, `PARTITION_MAINT`, `APPEND_ONLY_MAINT`, and `CAGG_REFRESH` dispatch **asynchronously** onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` with per-task atomic `in_flight` coalescing and `std::try_to_lock` on `tasks_[i].run_mu` so slow tasks never head-of-line block other timers or deadlock when `olap_max_cores == 1`.
     - Live `GlobalRuntimeConfig` observer hooks (e.g., `SET rocksql.cagg_refresh_interval_ms`) wake or lazily start `maint_coord_thread_` via `SetCaggRefreshIntervalMs()`.
     - Explicit `RunNow(MaintenanceTaskId)` / `RunSerialized(id, fn)` share one `SubmitAndWaitL2(id)` helper.
   - **Lock Hierarchy & Drain Barrier in `Stop()`**: Strictly `lifecycle_mu_` -> `policy_mu_` / `gc_cv_mu_` / `gc_run_mu_` / `maint_coord_mu_` / `tasks_[i].run_mu` / `async_drain_mu_`. `Stop()` signals all stop/cancel flags, joins `maint_coord_thread_` first, drains `active_async_l2_tasks_ == 0` under `ScopedBlockingWait`, joins `gc_thread_`, and calls `scheduler_->Stop()` strictly last.

### 5.2 `ConcurrencyPolicy::Resolve()` (`src/server/concurrency_policy.hpp`)

Single source of truth shared by `Database`, `ResourceScheduler`, `PgServer`, and read-only `SHOW` GUCs (`worker_threads`, `olap_max_cores`):

| Parameter | Resolution Formula / Default | Valid Range |
|---|---|---|
| `compute_cores` | explicit override > `worker_threads` > `max(4, hw_threads)` | `[0, 4096]` (`0` = auto) |
| `max_threads` | `max(requested, compute_cores)` or `max(compute_cores * 8, 64)` | `[0, 4096]` (`0` = auto) |
| `olap_max_cores` | `clamp(min(requested, 64), 1, compute_cores)` or `max(1, compute_cores / 2)` | `[0, 64]` (`0` = 50% of cores) |
| `interactive_max_cores` | `clamp(max(olap_max_cores, ceil(compute_cores * 3 / 4)), olap_max_cores, compute_cores)` | Derived (`<= 75%` unless `olap_max_cores` is higher) |
| `l0_control_reserved_threads` | `max(2, compute_cores / 2)` (elastic ceiling `4x`) | Derived |
| `max_queued_tasks` | `4096` (bypassed by `L0_TXN_CONTROL` & `SubmitAsync`) | `>= 1` |
| `spin_before_park_us` | `40 µs` (`0` disables direct-handoff spinning) | `[0, 1000]` |
| `worker_idle_shrink_ms` | `30,000 ms` (`30 s`) | Configurable |

### 5.3 Telemetry (`pg_catalog.rocksql_scheduler_stats` & `pg_stat_activity`)

`pg_catalog.rocksql_scheduler_stats` (20 columns, 1 row) exposes `compute_cores`, `olap_max_cores`, `interactive_max_cores`, `max_threads`, `active_{compute,l1,l2}_threads`, `blocked_threads`, `{live,peak}_os_threads`, `{l0_control,l0_oltp,l1,l2}_queued`, `demotions_{l0_to_l1,l1_to_l2}`, `cooperative_yields`, `rejected_submissions`, and `{gc,auto_analyze}_thread_running` (where `auto_analyze_thread_running` reports task enabled with `interval_ms > 0` and `maint_coord_thread_` active for `0.1.0` monitoring query compatibility). `pg_catalog.pg_stat_activity` projects live `workload_tier` and cooperative wait events (`("CPU", "OlapThrottle")`, `("WAL", "GroupCommit")`, `("WAL", "WalSync")`, `("WAL", "WalSyncWait")`, `("IPC", "SafeSnapshot")`, `("Lock", ...)`).
