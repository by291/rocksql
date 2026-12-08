# Phase 8 Stage 8.2 Design Spec: Unified Cooperative MLFQ Scheduler, Runtime Workload Demotion & `pg_stat_activity` Observability

- **Date**: 2026-12-09
- **Status**: Draft (Pending Review & Approval)
- **Parent Roadmap**: [2026-12-08-phase8-htap-dual-engine-roadmap.md](2026-12-08-phase8-htap-dual-engine-roadmap.md)
- **Targets**: `D2` (retire compile-time static `OlapPlanClassifier` hard isolation, blocking `OlapAdmissionGate`, and dual uncoordinated `WorkerPool` + `ParallelExecutor`; replace with single core-aligned Cooperative MLFQ Scheduler + runtime OLTP->OLAP demotion + wait-event/snapshot observability + mixed-workload P99 benchmark gate)
- **Predecessor**: Stage 8.1 (`5f3c82c`)
- **Successor**: Stage 8.3 (OLTP `PointExecutor` Fast Path, Wire Buffering & Per-Table PlanCache)

---

## 1. Intent, Goals, Non-Goals & Anti-Goals

### Intent
Even after Stage 8.1 closed storage I/O and memory leaks, RockSQL's CPU scheduling and workload isolation still suffer from four structural HTAP defects:
1. **Compile-Time Static Classification Blind Spots (`OlapPlanClassifier`)**: Unanalyzed tables (`kDefaultTableRows = 1000.0 < 1024.0`), expression subqueries (`PhysicalSubqueryExpr::compiled_plan`), generators/TVFs (`generate_series`), non-table `RECURSIVE_UNION`s, cached generic range plans with skewed `$1` parameters, and non-pipeline `ANALYZE` / `AUTO-ANALYZE` table scans all bypass `OlapAdmissionGate` completely and masquerade as `MemoryClass::OLTP_SHIELDED`. (Note: MDL-holding DDL backfills such as `CREATE INDEX` / `ALTER TABLE` already use `kOlapScanReadOptions` and `SpillEngine` from Stage 8.1 and are intentionally excluded from `L2_OLAP` cooperative CPU yielding to avoid schema-lock priority inversion — see Section 3.2.)
2. **Dual Uncoordinated Thread Pools (`WorkerPool` + `ParallelExecutor`)**: `PgServer::WorkerPool` (`1.5× hw` core+reserved threads + up to 64 elastic threads) and `Database::ParallelExecutor` (`clamp(hw, 2, 8)` threads) run independently with zero shared core budget — oversubscribing an 8-core host to >26 runnable CPU threads (>3.2× cores) and causing OS preemption jitter on OLTP tail latency.
3. **Priority Hijacking, Reserved-High Deadlock & Mid-Stream `53300` Aborts**: `PgConnection` assigns `Priority::HIGH` to every `IN_TXN` statement (including `BEGIN; <heavy OLAP>`) AND every streaming continuation batch (batches 2..N). Reserved-high threads lack elastic blocking compensation, so 2–4 `IN_TXN` OLAP queries parking on `OlapAdmissionGate` starve genuine lock-holding OLTP `COMMIT`s; meanwhile releasing/re-acquiring `OlapAdmissionGuard` across streaming batches allows mid-stream `53300` aborts and lets `ParallelGatherState` background workers continue executing after gate release.
4. **Invisible Waiters & GC Pinners in `pg_stat_activity`**: `pg_stat_activity` lacks `wait_event_type`, `wait_event`, `workload_tier`, and `backend_xmin` (snapshot `read_ts`), and leaves `xact_start` / `backend_xid` `NULL` for auto-commit OLAP queries pinning `OldestActiveReadTs()`.

### Goals
1. **Clean-Slate Replacement (Zero Dual Paths)**: Hard-delete `src/server/worker_pool.{hpp,cpp}`, `src/execution/parallel_executor.{hpp,cpp}`, `src/execution/olap_admission_gate.hpp`, and `src/execution/olap_plan_classifier.{hpp,cpp}` outright. Replace all four with **one** core-aligned **`CooperativeScheduler`** (`src/common/cooperative_scheduler.{hpp,cpp}` inside `rocksql_common`) owned by `ResourceScheduler` (`Database`) and shared by `PgServer`, `Pipeline`, `DagScheduler`, `ParallelGather`, and `AUTO-ANALYZE`.
2. **Runtime MLFQ Dynamic Demotion + Atomic Memory Reparenting**: Every query starts in `WorkloadTier::L0_OLTP` with `MemoryClass::OLTP_SHIELDED`. At chunk/morsel execution boundaries (`QueryExecutionBudget`), exceeding `5 ms` cumulative CPU OR `4,096` scanned rows dynamically demotes `L0_OLTP -> L1_INTERACTIVE`, atomically calling `QueryMemoryPool::ReparentToOlap()` (built in Stage 8.1) and switching subsequent cold scans to `fill_cache = false`. Exceeding `25 ms` CPU, `65,536` scanned rows, or first spill demotes `L1_INTERACTIVE -> L2_OLAP`.
3. **Millisecond Cooperative Yield & Strict Core Budgets**: Cap concurrent runnable compute threads at `compute_cores`, cap `L1_INTERACTIVE` at `<= 75%` of `compute_cores`, and hard-cap `L2_OLAP` at `olap_max_cores` (default `max(1, compute_cores / 2)`). `L1`/`L2` workers check a single relaxed atomic `l0_waiting_count_` every `2 ms` quantum and cooperatively yield their compute token to waiting `L0_OLTP` / `L0_TXN_CONTROL` work — delivering bounded OLTP P99 without ever aborting an already-streaming OLAP query mid-stream with `53300`.
4. **Deadlock-Free `L0_TXN_CONTROL` Lane**: Reserve `L0_TXN_CONTROL` strictly for transaction lifecycle control (`COMMIT`, `ROLLBACK`, `SAVEPOINT`, disconnect/timeout abort cleanup, and non-OLAP lock-holding continuations that have not been demoted) with elastic blocking compensation and queue-cap bypass; streaming continuations dispatch at the query's **actual** `WorkloadTier` (not hardcoded `HIGH`).
5. **Clean CLI / GUC Surface (Approach 2A)**: Hard-delete legacy `--max-concurrent-olap-queries` (`ROCKSQL_MAX_CONCURRENT_OLAP_QUERIES`) and redundant `--parallel-query-threads` (`ROCKSQL_PARALLEL_QUERY_THREADS`); replace with `--olap-max-cores` (`ROCKSQL_OLAP_MAX_CORES`, `POSTMASTER_RO` `SHOW olap_max_cores`).
6. **`pg_stat_activity` Upgrade, `rocksql_scheduler_stats` View & Mixed P99 Gate**: Add `wait_event_type`, `wait_event`, `workload_tier`, and `backend_xmin` to `pg_stat_activity`, populate `xact_start`/`backend_xid`/`backend_xmin` on auto-commit statements, add `pg_catalog.rocksql_scheduler_stats` via `EngineTelemetryProvider`, and land an automated mixed-workload OLTP P95/P99 latency isolation benchmark gate (`sync_wal = true`).

### Non-Goals
- **No stackless C++20 coroutine / assembly fiber rewrite** of `LockManager`, `SsiManager`, `TxnManager`, or operators.
- **No `PointExecutor` or wire-protocol read/write buffering** (Stage 8.3).
- **No `TxnManager` commit pipeline rewrite** (Stage 8.4).
- **No `TableStats` `shared_ptr` or SST random sampling rewrite** (Stage 8.5).
- **No columnar PAX replica engine** (Stage 8.6).

### Anti-Goals
- Retaining `WorkerPool`, `ParallelExecutor`, `OlapAdmissionGate`, or `OlapPlanClassifier` aliases/shims.
- Leaving `thread_local ThreadOlapSlotDepth()` in the codebase (delete it along with `OlapAdmissionGate`).
- Breaking `0`-SCC 14-library CMake DAG or allowing `common/` to include `execution/` or `server/`.
- Per-row `steady_clock::now()` syscalls in hot execution loops (CPU quantum polling MUST be amortized per chunk/morsel).

---

## 2. Approaches Considered & Selected Approach

| Axis | Approach | Summary & Tradeoffs | Decision |
| :--- | :--- | :--- | :---: |
| **Execution Model** | **Approach A — Single-Pool Compute-Token MLFQ + Cooperative Yield + Bounded Elastic Blocking Compensation** | One `CooperativeScheduler` in `rocksql_common` unifies `WorkerPool` + `ParallelExecutor` under `compute_cores` runnable tokens; 4-tier MLFQ (`L0_TXN_CONTROL > L0_OLTP > L1_INTERACTIVE > L2_OLAP`); `ScopedBlockingWait` releases compute tokens on lock/SSI/WAL/`pg_sleep` waits with elastic compensation (including for `L0_TXN_CONTROL`); runtime demotion (`5ms/4K -> L1`, `25ms/64K/spill -> L2`) + `QueryMemoryPool::ReparentToOlap()` + `2ms` cooperative yield when `l0_waiting_count_ > 0`. Compatible with synchronous C++ stack & ASan/TSan. | **Selected** |
| **Execution Model** | **Approach B — Full C++20 Coroutines / User-Space Fibers** | Suspendable stackless/stackful coroutines across all locks and operators on strictly `N = hw` threads. Requires rewriting 30+ operators + `LockManager`/`SsiManager`/`TxnManager` or assembly fibers that break ASan/TSan on arm64 macOS. | Rejected |
| **CLI Knobs** | **Approach 2A — Clean Hard Replacement (`--olap-max-cores`)** | Delete `--max-concurrent-olap-queries` and `--parallel-query-threads`; replace with `--olap-max-cores` (`ROCKSQL_OLAP_MAX_CORES`) + `--worker-threads` (total `compute_cores`). Zero dual/aliased knobs. | **Selected** |
| **CLI Knobs** | **Approach 2B — Legacy Alias Preservation** | Keep `--max-concurrent-olap-queries` aliased to `--olap-max-cores`. Violates zero-legacy-dual-path discipline. | Rejected |

---

## 3. Detailed Architecture & Component Design

### 3.1 Unified `CooperativeScheduler` (`src/common/cooperative_scheduler.{hpp,cpp}`)

Lives in `rocksql_common` (depends ONLY on C++ stdlib + `common/blocking_wait_scope.hpp` + `common/status.hpp` — zero `execution/`, `server/`, or `asio` includes). Replaces and deletes `src/server/worker_pool.{hpp,cpp}`, `src/execution/parallel_executor.{hpp,cpp}`, `src/execution/olap_admission_gate.hpp`, and `src/execution/olap_plan_classifier.{hpp,cpp}`.

#### Scheduling Tiers & Core-Token Compute Budgets
```cpp
enum class WorkloadTier : uint8_t {
  L0_TXN_CONTROL = 0,   // COMMIT/ROLLBACK/SAVEPOINT/teardown/abort; bypasses queue cap
  L0_OLTP        = 1,   // Default query entry; 100% of compute_cores; OLTP_SHIELDED RAM
  L1_INTERACTIVE = 2,   // Demoted (>5ms CPU or >4096 rows); <= 75% compute_cores; OLAP RAM
  L2_OLAP        = 3,   // Heavy OLAP (>25ms CPU or >65536 rows or spilled) & AUTO-ANALYZE; <= olap_max_cores
};
```

- **Resolved Sizing (`ConcurrencyPolicy` in `src/server/concurrency_policy.hpp`)**:
  - `compute_cores`: explicit `worker_threads` override / `cfg.worker_threads`, else `max(4u, hw)` (same floor as before so small dev/CI VMs keep concurrency headroom).
  - `max_threads`: explicit `max_worker_threads` override / `cfg.max_worker_threads` (clamped `>= compute_cores`), else `min(max(compute_cores * 8u, 64u), UINT32_MAX)` — hard ceiling on total live OS threads (active + blocked in `ScopedBlockingWait`).
  - `olap_max_cores`: explicit `cfg.olap_max_cores` (clamped `[1, compute_cores]`), else `max(1u, compute_cores / 2u)`. Guarantees at least `50%` of `compute_cores` stay immediately available for `L0_OLTP` / `L0_TXN_CONTROL`.
  - `interactive_max_cores`: `max(olap_max_cores, (compute_cores * 3u + 3u) / 4u)` (`<= 75%` of `compute_cores`, clamped `[1, compute_cores]`).
  - `l0_control_reserved_threads`: `max(2u, compute_cores / 2u)` extra OS-thread headroom above `max_threads` strictly for `L0_TXN_CONTROL` when all `max_threads` general threads are blocked, **WITH elastic compensation when a control thread itself blocks on `ScopedBlockingWait`** (capped at `max_threads + l0_control_reserved_threads * 4u`), permanently eliminating the old reserved-high starvation/deadlock bug!
  - `max_queued_tasks`: default `4096` (`L0_TXN_CONTROL` always bypasses so lock holders and disconnect cleanups never reject).
  - `idle_shrink_timeout_ms`: default `30,000 ms` (extra compensation OS threads retire cleanly back to `compute_cores`).

#### Compute-Token Model & Blocking Integration
- **Core Invariant**: At most `compute_cores` worker threads execute **non-blocked** compute work simultaneously (plus up to `l0_control_reserved_threads` emergency `L0_TXN_CONTROL` threads if `compute_cores` are momentarily saturated before the next `<= 2ms` cooperative yield).
  - Active counters (under `mu_`, with relaxed atomic mirrors in a cache-line-aligned stats block for lock-free hot-path polling):
    - `active_compute_`: total non-blocked worker threads currently holding a compute token.
    - `active_l1_`: active non-blocked compute tokens in `L1_INTERACTIVE`.
    - `active_l2_`: active non-blocked compute tokens in `L2_OLAP`.
    - `alignas(64) std::atomic<uint32_t> l0_waiting_count_{0};` — exact count of queued tasks in `L0_TXN_CONTROL` + `L0_OLTP` (polled lock-free by running `L1`/`L2` workers!).
    - `blocked_threads_`: threads currently inside `ScopedBlockingWait`.
- **Dequeue Priority & Per-Query DRR Fairness**:
  - Within `L0_TXN_CONTROL` and `L0_OLTP`: strict FIFO deque (minimal latency).
  - Within `L1_INTERACTIVE` and `L2_OLAP`: per-`fair_key` round-robin ring (reusing `ParallelExecutor`'s proven `FairSlot` DRR design!) so multiple concurrent OLAP queries interleave morsels fairly without FIFO head-of-line blocking.
  - Eligibility check when a worker picks the next task:
    1. `L0_TXN_CONTROL`: always eligible (bypasses `compute_cores` up to `l0_control_reserved_threads` if needed).
    2. `L0_OLTP`: eligible whenever `active_compute_ < compute_cores`.
    3. `L1_INTERACTIVE`: eligible whenever `active_compute_ < compute_cores && (active_l1_ + active_l2_) < interactive_max_cores && l0_waiting_count_ == 0`.
    4. `L2_OLAP`: eligible whenever `active_compute_ < compute_cores && active_l2_ < olap_max_cores && l0_waiting_count_ == 0`.
- **Blocking Wait Compensation (`ScopedBlockingWait` via existing `common/blocking_wait_scope.hpp`)**:
  - Every `CooperativeScheduler` worker OS thread installs `ScopedBlockingWaitHooks` at thread start (replacing `WorkerPool`'s hooks — and now covering **both** session tasks AND parallel helper morsels uniformly!).
  - `OnEnterBlocking`: under `mu_`, decrements `active_compute_` (and `active_l1_`/`active_l2_` according to the thread's current tier), increments `blocked_threads_`, wakes a sleeping worker or spawns an elastic compensation thread if eligible runnable work is queued and `live_threads_ < effective_max_threads`.
  - `OnExitBlocking` (*Architect's Call — Strict Non-Blocking Lock-Order Safety*): `LockManager::Acquire`, `SsiManager::AcquireSafeSnapshot`, and `SessionActivity::SleepUntilInterruptible` construct and destroy `ScopedBlockingWait` **while holding their wait mutexes** (`key_shard.mu`, `SsiManager::State::mu`, `SessionActivity::mu_`). Therefore `OnExitBlocking` MUST stay **strictly non-blocking**: it only decrements `blocked_threads_` and re-increments `active_compute_` (and `active_l1_`/`active_l2_`) under `mu_` and returns immediately — NEVER parking on `resume_cv_` while a caller mutex may be held (eliminating any AB-BA deadlock with `L0_TXN_CONTROL` lock releases, `SERIALIZABLE` txns, or `pg_cancel_backend`). Any resulting brief over-cap on an `L1`/`L2` thread is immediately caught and throttled at the very next lock-free `ShouldYieldFast()` / `YieldIfHigherPriorityWaiting()` boundary after the wait mutex is released.
- **Cooperative Quantum Yield (`ShouldYieldFast` & `YieldIfHigherPriorityWaiting`)**:
  - `ShouldYieldFast(WorkloadTier current_tier) const noexcept` (*Architect's Call — Atomic Over-Cap & Preemption Fast Path*):
    - Returns `false` immediately for `current_tier < WorkloadTier::L1_INTERACTIVE`.
    - For `L1_INTERACTIVE` / `L2_OLAP`, performs lock-free relaxed atomic loads against the scheduler's cache-line-aligned atomic mirrors and returns `true` if ANY of:
      1. `l0_waiting_count_ > 0` (waiting `L0_TXN_CONTROL` or `L0_OLTP` work);
      2. `current_tier == L2_OLAP && active_l2_ > olap_max_cores_`;
      3. `current_tier == L1_INTERACTIVE && (active_l1_ + active_l2_) > interactive_max_cores_`;
      4. `active_compute_ > compute_cores_` (covers demoted `L0_TXN_CONTROL` emergency slots and post-`OnExitBlocking` brief overcommit).
    - Fast path when uncontended and within cap: **2–3 relaxed atomic loads on one cache line, zero mutex, zero syscall** — and guarantees that mid-flight demotions strictly enforce `olap_max_cores` / `interactive_max_cores` even when `l0_waiting_count_ == 0`.
  - `YieldIfHigherPriorityWaiting(WorkloadTier current_tier, SessionActivity* activity = nullptr, const std::atomic<bool>* cancel_flag = nullptr)`:
    1. If the calling thread is NOT a `CooperativeScheduler` worker thread (`tls_worker_state == nullptr`, e.g. embedded C++ caller invoking `Session::Execute` directly off-pool), returns immediately as a no-op (off-pool threads hold no scheduler compute token to release — *Architect's Call*).
    2. Records wait event `("CPU", "OlapThrottle")` via `ScopedWaitEvent` on `activity` (if non-null).
    3. Under `mu_`, releases its compute token (`--active_compute_`, `--active_l1_`/`--active_l2_`), wakes a worker thread to run waiting `L0` work immediately (`work_cv_.notify_one()`), increments `cooperative_yields_`, and waits on `resume_cv_` until `l0_waiting_count_ == 0 && active_compute_ < compute_cores && tier_cap_allows` (waking every `<= 5ms` to check `cancel_flag` or `stopping_`, or immediately when `L0` drains!).
    4. Re-acquires its compute token and resumes its C++ stack seamlessly with **zero mid-stream abort**!
- **Unified Intra-Query Parallelism (`RunParallel` & `SubmitAsync` Directly on `CooperativeScheduler`)**:
  - `NextFairKey() -> uint64_t`: monotonic per-stage DRR key.
  - `InParallelWorker() -> bool`: thread-local recursion guard preventing nested `RunParallel` self-deadlock (same proven safety contract as legacy `ParallelExecutor`).
  - `RecommendedParallelWorkers(WorkloadTier tier, uint32_t requested_max) -> uint32_t` (*Architect's Call — Stage-1 OLAP Core-Cap Discipline*): Caps intra-query parallel helper fanout to `olap_max_cores` across **all** query tiers (including stage-1 fanout while `QueryExecutionBudget` is still `L0_OLTP`). Rationale: genuine single-row/short OLTP queries execute sequentially (never triggering multi-morsel parallel fanout), whereas any query spawning parallel scan/join/agg/sort/gather helpers is analytical work that would otherwise transiently fan out to `compute_cores` workers before demoting on stage 1. Capping helper fanout at `olap_max_cores` guarantees `>= 50%` of `compute_cores` stay instantaneously free for `L0_OLTP` from millisecond zero (and scales up to full `compute_cores` whenever the operator explicitly sets `--olap-max-cores = compute_cores`).
  - `SubmitAsync(WorkloadTier tier, uint64_t fair_key, std::function<void()> task) -> bool`: enqueues a non-blocking helper morsel onto the same MLFQ tier ring (`L0`/`L1`/`L2`) without failing on normal queue cap for already-admitted queries (or falling back inline if `stopping_`).
  - `RunParallel(uint32_t requested_workers, WorkloadTier tier, const std::function<Status()>& check_cancelled, const std::function<Status(uint32_t worker_id)>& worker_fn) -> Status`:
    - Note: Takes a lightweight `check_cancelled` callback (NOT `const ExecContext*`) so `CooperativeScheduler` stays in `rocksql_common` with zero upward dependency on `execution/`!
    - Caller participates as `worker_id = 0`, submits up to `effective_workers - 1` helpers at `tier` under one `fair_key`, brackets `done_cv.wait` in `ScopedBlockingWait` (releasing its compute token while helpers run!), and collects first error cleanly.
- **Zero-Wait Reaping & Lifecycle**:
  - Preserves `WorkerPool`'s non-blocking reactor guarantee: `TrySubmit` from Asio `io_thread_` NEVER constructs/joins threads under `mu_` and NEVER calls `std::thread::join()` on `io_thread_` (exited elastic threads are reaped by worker threads between tasks and in `Stop()`).
  - **Single Owner (`ResourceScheduler` / `Database`)**: `Database::Open()` constructs `ResourceScheduler`, which owns the single `CooperativeScheduler`. `PgServer` borrows `db_->resource_scheduler()->scheduler()` directly! If a test passes explicit non-zero `worker_threads` / `max_worker_threads` overrides to `PgServer`, `PgServer::Start()` calls `scheduler->ReconfigureLimits(policy)` (updating `compute_cores`, `max_threads`, `olap_max_cores`, `interactive_max_cores` safely under `mu_` and spawning any needed permanent core threads) rather than creating a second pool.
  - **Shutdown Ordering (`ResourceScheduler::Stop()`, *Architect's Call*)**: `ResourceScheduler::Stop()` stops `auto_analyze_thread_` and `gc_thread_` (setting their stop/cancel flags and joining both maintenance timer threads) strictly **before** calling `scheduler_->Stop()`, so any `AUTO-ANALYZE` task currently running on `CooperativeScheduler` sees cancellation within `<= 2ms`, completes cleanly, and unblocks `auto_analyze_thread_.join()` before the pool tears down.
  - Embedded C++ tests that open `Database` without `PgServer`: `CooperativeScheduler` starts lazily on first `TrySubmit` / `RunParallel` / `SubmitAsync` (or `EnsureStarted()` in `PgServer::Start()`), keeping lightweight embedded unit tests fast with zero idle background threads unless parallel/wire execution actually runs!

---

### 3.2 Runtime Workload Demotion (`QueryExecutionBudget` on `ExecContext::state`)

Replaces static compile-time `OlapPlanClassifier` hard admission and `OlapAdmissionGate` blocking waits completely.

#### Demotion Thresholds & State Machine
Declared in `src/common/workload_budget.hpp` (or alongside `cooperative_scheduler.hpp` in `rocksql_common`):
```cpp
struct WorkloadDemotionThresholds {
  static constexpr uint64_t kL0ToL1CpuNs      = 5'000'000ULL;   // 5 ms cumulative compute time
  static constexpr uint64_t kL0ToL1ScanRows   = 4'096ULL;       // 4,096 scanned rows
  static constexpr uint64_t kL1ToL2CpuNs      = 25'000'000ULL;  // 25 ms cumulative compute time
  static constexpr uint64_t kL1ToL2ScanRows   = 65'536ULL;      // 65,536 scanned rows
  static constexpr uint64_t kYieldQuantumNs   = 2'000'000ULL;   // 2 ms cooperative yield slice
  static constexpr uint32_t kPollChunkStride  = 16u;            // amortize steady_clock calls
};
```
- **`QueryExecutionBudget`** (owned via `std::shared_ptr<QueryExecutionBudget>` on `ExecContext::state`, retained by suspended `Portal`s and `StreamingQueryState` so demotion persists across streaming batches & parallel workers!):
  - Holds:
    - `std::atomic<WorkloadTier> tier_{WorkloadTier::L0_OLTP};`
    - `std::atomic<uint64_t> scanned_rows_{0};`
    - `std::atomic<uint64_t> cpu_ns_{0};`
    - `std::atomic<bool> spilled_{false};`
    - `std::weak_ptr<QueryMemoryPool> query_memory_pool_;` (locked on `L0 -> L1` transition to invoke `ReparentToOlap()`!)
    - `CooperativeScheduler* scheduler_ = nullptr;`
    - `SessionActivity* activity_ = nullptr;` (updates `activity_->SetWorkloadTier(new_tier)` on transitions!)
  - **Hot-Path Checkpoint (`OnBatchCheckpoint(uint64_t rows_delta, bool spilled_now, uint64_t* local_last_clock_ns, uint32_t* local_chunk_counter)`)**:
    - Invoked inside `PipelineDriver::Step()` (after each chunk), `PhysicalSeqScan`/`PhysicalIndexScan`/`PhysicalMultiIndexScan` (per batch), `RecursiveUnion` / `TableFunc` / `Values` (per chunk), and `SpillEngine` spill hooks (`OnSpillTriggered()`).
    - **Zero-Overhead OLTP Fast Path**: Increments `local_chunk_counter` and `scanned_rows_`. Only calls `NowSteadyNs()` when `(*local_chunk_counter & 15u) == 0` OR `rows_delta >= 512` OR `spilled_now` (a 1-row OLTP query pays **0** clock syscalls inside `OnBatchCheckpoint`!).
    - **Atomic Demotion Transitions (monotonic: `L0_OLTP -> L1_INTERACTIVE -> L2_OLAP`, never demoting below `L2_OLAP`)**:
      1. If `tier == L0_OLTP` and (`cpu_ns >= 5ms` OR `scanned_rows >= 4096` OR `spilled_now`):
         - CAS `tier_` from `L0_OLTP` to `spilled_now ? L2_OLAP : L1_INTERACTIVE`.
         - On winning CAS:
           - Lock `query_memory_pool_` and call `qpool->ReparentToOlap()` (atomically moving the query's bytes from `oltp_bytes_` to `olap_bytes_`/`non_spillable_bytes_` — immediately restoring `OLTP_SHIELDED` headroom!).
           - Update `activity_->SetWorkloadTier(new_tier)`.
           - Notify `scheduler_->OnThreadTierDemoted(old_tier, new_tier)` so the scheduler immediately transfers the running worker thread's accounting token (`active_l1_`/`active_l2_`) and increments `demotions_l0_to_l1_`!
      2. If `tier == L1_INTERACTIVE` and (`cpu_ns >= 25ms` OR `scanned_rows >= 65536` OR `spilled_now`):
         - CAS `tier_` from `L1_INTERACTIVE` to `L2_OLAP`.
         - On winning CAS: update `activity_->SetWorkloadTier(L2_OLAP)`, call `scheduler_->OnThreadTierDemoted(L1_INTERACTIVE, L2_OLAP)`, increment `demotions_l1_to_l2_`.
    - **Dynamic Cache-Bypass Reinforcement**:
      - Once `budget->IsDemoted()` (`tier >= L1_INTERACTIVE`), `PhysicalSeqScan`, `PhysicalIndexScan`, `PhysicalMultiIndexScan`, and `AdaptiveInljProbeOp` automatically switch newly opened iterators / `MultiGet` batches to `kOlapScanReadOptions` (`fill_cache = false`) even on **unanalyzed tables** whose planner `estimated_rows` was `1000.0` or `0.0`!
    - **Cooperative Yield Check**:
      - Whenever `tier >= L1_INTERACTIVE` and `(now_ns - last_yield_ns) >= 2ms` and `scheduler_->ShouldYieldFast(tier)` (covering both `l0_waiting_count_ > 0` and any `active_l2_`/`active_l1_`/`active_compute_` over-cap after demotion or post-blocking wakeup), call `scheduler_->YieldIfHigherPriorityWaiting(tier, activity_, cancel_flag)` (updating `last_yield_ns`).
      - For off-pool embedded callers (`Session::Execute` called directly without `PgServer` / `CooperativeScheduler`), `OnBatchCheckpoint` still performs full tier demotion, `QueryMemoryPool::ReparentToOlap()`, `activity_->SetWorkloadTier()`, and dynamic `fill_cache = false`; `OnThreadTierDemoted` updates demotion telemetry without touching worker token counts, and `YieldIfHigherPriorityWaiting` is a safe no-op.
  - **Initial Tier for Background Maintenance & DDL Scope (*Architect's Call*)**:
    - **`AUTO-ANALYZE`**: `ResourceScheduler::auto_analyze_thread_` remains a lightweight periodic timer thread (preserving `auto_analyze_thread_running` telemetry and lazy startup), and on each due tick dispatches `Database::RunAutoAnalyzeBody` onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` (waiting on completion with stop-flag cancellation). `ScanAndSampleTable` receives an optional `QueryExecutionBudget*` initialized at `WorkloadTier::L2_OLAP`, so `AUTO-ANALYZE` runs strictly inside `olap_max_cores` and yields every `2ms` to waiting `L0_OLTP` queries.
    - **DDL Backfills (`CREATE INDEX`, `ALTER TABLE` rewrite, `TRUNCATE`)**: Intentionally excluded from `L2_OLAP` cooperative CPU yielding in Stage 8.2. Because DDL backfills hold table-level `SHARE`/`EXCLUSIVE` MDL locks, throttling them behind `L0_OLTP` queries waiting on those same MDL locks would cause priority inversion. DDL backfills already enforce BlockCache isolation (`kOlapScanReadOptions`) and RAM/spill governance (`SpillEngine`) from Stage 8.1.
    - **User Queries**: All user queries (including `BEGIN; <OLAP>`, unanalyzed tables, subqueries, TVFs, recursive CTEs, bulk DML, `EXPLAIN ANALYZE`, manual `ANALYZE`) start at `WorkloadTier::L0_OLTP` and let actual runtime consumption classify them with 100% accuracy!

#### `PgConnection` Dispatch Rules (Fixing Priority Hijacking & Streaming Starvation)
- **`L0_TXN_CONTROL`** (bypasses queue cap, elastic compensation):
  - Explicit transaction control statements (`COMMIT`, `ROLLBACK`, `ABORT`, `END`, `SAVEPOINT`, `RELEASE SAVEPOINT`, `ROLLBACK TO SAVEPOINT`), disconnect/timeout abort cleanup (`RunHighCleanupOnWorker`), and `Parse`/`Describe`/`Close`/`Sync` lightweight protocol steps inside `IN_TXN`/`FAILED_TXN`.
  - Note: For a `SimpleQueryMsg` or `ExecuteMsg` inside `IN_TXN`, we inspect whether it is a fast transaction-control command (or let `BEGIN; <OLAP>` start at `L0_OLTP` — wait: what if an `IN_TXN` session holds row locks and sends a normal `UPDATE`/`SELECT` while `L0_OLTP` queue is full?):
    - **Exact Rule**: `IN_TXN` / `FAILED_TXN` new statements enqueue at `L0_TXN_CONTROL` (so lock holders bypass `max_queued_tasks` and never deadlock!) **AND** execute with a `QueryExecutionBudget` starting at `L0_OLTP` — so if the `IN_TXN` statement is actually a heavy `BEGIN; SELECT ... FROM big_table` OLAP query, within **5 ms / 4,096 rows** it **demotes to `L1_INTERACTIVE` / `L2_OLAP`**, gives up its `L0` token via `OnThreadTierDemoted` + `YieldIfHigherPriorityWaiting`, and subsequent streaming continuation batches (batches 2..N) dispatch at `stream->current_workload_tier()` (`L1`/`L2`, NOT `L0_TXN_CONTROL`!)!
    - Meanwhile, genuine short `IN_TXN` OLTP statements (`UPDATE WHERE pk = 1`, `COMMIT`) finish in `< 1 ms` without ever demoting!
- **Streaming Continuations (Batches 2..N in `DrainSimpleStatement` & `Handle(ExecuteMsg)`)**:
  - Dispatch at `session_->ActiveStreamWorkloadTier()` (`L0_OLTP` if still fast, `L1_INTERACTIVE` or `L2_OLAP` if already demoted) with `bypass_queue_cap = true` (already-admitted active streams NEVER fail mid-stream with `53300`!).
- **`ParallelGatherState` Coordination**:
  - Removes all `OlapAdmissionGuard` release/re-acquire logic from `Session::PullStreamingBatch` and `PipelineExecutor::Execute`. `ParallelGatherState` submits its `RunWorkerBurst` tasks to `CooperativeScheduler::SubmitAsync(budget->tier(), fair_key, ...)` so gather workers automatically obey `olap_max_cores` and yield to `L0_OLTP` with zero runaway background workers and zero data races!

---

### 3.3 `pg_stat_activity` Upgrade & `pg_catalog.rocksql_scheduler_stats`

#### `SessionActivity` & `pg_stat_activity` (`src/common/session_activity.{hpp,cpp}`, `src/catalog/pg_catalog/live_tables.cpp`, `src/server/txn_statement_scope.cpp`, `src/server/session.cpp`)
- **4 New Columns Appended to `pg_stat_activity`** (preserving all 13 existing column positions 1..13 for 100% backward compatibility with existing PG clients/tests!):
  14. `wait_event_type TEXT` (`NULL` when running on CPU; `"Lock"`, `"IPC"`, `"WAL"`, `"CPU"`, `"Timeout"` when waiting)
  15. `wait_event TEXT` (`NULL` when running on CPU; `"relation"`, `"tuple"`, `"SafeSnapshot"`, `"GroupCommit"`, `"OlapThrottle"`, `"PgSleep"`)
  16. `workload_tier TEXT` (`NULL` when idle; `"L0_OLTP"`, `"L1_INTERACTIVE"`, `"L2_OLAP"` while active)
  17. `backend_xmin INT8` (`NULL` when no active snapshot; active transaction's `read_ts` — immediately identifying GC watermark pinners!)
- **Lightweight `ScopedWaitEvent` RAII Guard (`src/common/session_activity.hpp`)**:
  - Stores two atomic `const char*` pointers (`wait_event_type_`, `wait_event_`) on `SessionActivity` (zero heap allocation, zero mutex lock on hot path!).
  - Placed alongside `ScopedBlockingWait` at all 5 engine wait sites:
    - `LockManager` (`src/txn/lock_manager.cpp`): `("Lock", is_mdl ? "relation" : "tuple")`
    - `SsiManager::AcquireSafeSnapshot` (`src/txn/ssi_manager.cpp`): `("IPC", "SafeSnapshot")`
    - `TxnManager` group-commit wait (`src/txn/txn_manager.cpp`): `("WAL", "GroupCommit")`
    - `CooperativeScheduler::YieldIfHigherPriorityWaiting` token wait: `("CPU", "OlapThrottle")`
    - `SessionActivity::SleepUntilInterruptible` (`pg_sleep`): `("Timeout", "PgSleep")`
- **Auto-Commit Transaction Visibility (`TxnStatementScope` & `Session`)**:
  - When `TxnStatementScope::BeginForStatement` creates an implicit autocommit transaction (`owned_txn_`), it calls `activity_->OnTransactionStart(txn->txn_id(), txn->read_ts())`, and clears it via `activity_->OnTransactionEnd()` on `Commit()`/`Abort()`.
  - For explicit `IN_TXN` transactions, `Session::SyncActivityTxnState()` passes `active_txn_->read_ts()` as `backend_xmin`, and `TxnManager::BeginStatement()` (for `READ COMMITTED` snapshot refresh) updates `activity_->SetBackendXmin(txn->read_ts())`.
  - Result: Any active auto-commit statement (matching PostgreSQL `pg_stat_activity.xact_start` semantics, and exposing long-running autocommit OLAP queries pinning `OldestActiveReadTs()`) now shows non-NULL `xact_start`, `backend_xid`, `backend_xmin`, `workload_tier`, and live `wait_event_type`/`wait_event` while active, and `NULL` for all four once `idle`!
  - *Architect's Call — Existing Test Updates*: Three existing pre-Phase-8 tests explicitly asserted the old `xact_start IS NULL` / `backend_xid IS NULL` behavior on active autocommit statements (`tests/integration/session_timeouts_activity_test.cpp:542-546`, `tests/sqllogictest/suites/session_timeouts_activity.test:685-694`, and `tests/e2e/test_session_control.py:428-433, 454-455`). Stage 8.2 intentionally updates those three assertions to verify non-NULL `xact_start`, `backend_xid`, and `backend_xmin` during active autocommit queries (while continuing to assert `NULL` in `idle` state).

#### Live SQL View `pg_catalog.rocksql_scheduler_stats` (`src/common/engine_telemetry.hpp`, `src/catalog/pg_catalog/live_tables.cpp`)
- Reuses Stage 8.1's `EngineTelemetryProvider` interface (adds `virtual std::optional<SchedulerStatsSnapshot> SnapshotSchedulerStats() const = 0;`, implemented by `Database`).
- Registers `pg_catalog.rocksql_scheduler_stats` (1 summary row):
  `(compute_cores INT4, olap_max_cores INT4, interactive_max_cores INT4, max_threads INT4, active_compute_threads INT4, active_l1_threads INT4, active_l2_threads INT4, blocked_threads INT4, live_os_threads INT4, peak_os_threads INT4, l0_control_queued INT8, l0_oltp_queued INT8, l1_queued INT8, l2_queued INT8, demotions_l0_to_l1 INT8, demotions_l1_to_l2 INT8, cooperative_yields INT8, rejected_submissions INT8, gc_thread_running BOOLEAN, auto_analyze_thread_running BOOLEAN)`.

#### CLI, `DbConfig` & `GucRegistry` Cleanup (Approach 2A)
- **Delete**: `DbConfig::max_concurrent_olap_queries`, `DbConfig::parallel_query_threads`, `--max-concurrent-olap-queries` (`ROCKSQL_MAX_CONCURRENT_OLAP_QUERIES`), `--parallel-query-threads` (`ROCKSQL_PARALLEL_QUERY_THREADS`).
- **Add**: `DbConfig::olap_max_cores = 0` (`0` = auto `max(1, compute_cores / 2)`), CLI flag `--olap-max-cores` / `ROCKSQL_OLAP_MAX_CORES` (range `[0, 64]`, registered in `ValidateUnconsumedEnvVars`), and `POSTMASTER_RO` `SHOW olap_max_cores` + `SHOW worker_threads` in `src/server/guc_registry.cpp`.

---

## 4. Layer Firewall, CMake & Module Impact

- **CMake Library DAG (`CMakeLists.txt`)**: Remains strictly 14 acyclic libraries (`0` SCCs):
  - `rocksql_common`: adds `src/common/cooperative_scheduler.cpp`.
  - `rocksql_execution`: deletes `src/execution/parallel_executor.cpp` and `src/execution/olap_plan_classifier.cpp`.
  - `rocksql_server`: deletes `src/server/worker_pool.cpp`.
- **Compile Firewall (`scripts/check_layer_deps.py`) — New Rule `3b`**:
  - Ban `#include` of retired headers (`server/worker_pool.hpp`, `execution/parallel_executor.hpp`, `execution/olap_admission_gate.hpp`, `execution/olap_plan_classifier.hpp`) across `src/` and `tests/`, and verify all 7 deleted files do not exist on disk.
  - Remove `execution/olap_admission_gate.hpp` from the 6-file `thread_local` allowlist (dropping it to 5 files: `blocking_wait_scope.cpp`, `cooperative_scheduler.cpp` [replacing `parallel_executor.cpp`'s recursion guard], etc. — net reduction of 1 TLS file!).

---

## 5. What Is Left to the Builder

The builder has full freedom to choose:
- Internal data-structure details for `CooperativeScheduler`'s `L1`/`L2` DRR `FairSlot` rings and thread-reaping list.
- Exact microsecond/nanosecond clock sampling helpers and `ScopedWaitEvent` integration helper overloads inside `LockManager`/`SsiManager`/`TxnManager`.
- Exact table row counts and concurrency parameters inside the mixed-workload OLTP P95/P99 benchmark test (as long as it runs with `sync_wal = true`, exercises real multi-table OLAP + unanalyzed tables + `BEGIN; <OLAP>` + `generate_series`, and verifies deterministic P99 bounds without flaky wall-clock fragility under CI/debug load).

---

## 6. Verification & Acceptance Criteria

1. **Build & Firewall**: `0` warnings under `-Wall -Wextra -Wpedantic` on `default`, `asan-ubsan`, and `tsan`; `python3 scripts/check_layer_deps.py` passes including Rule `3b` and `0` SCCs.
2. **Unit & Concurrency Tests**:
   - `CooperativeSchedulerTest` (replaces `WorkerPoolTest`): single-pool `compute_cores` cap enforcement across mixed session tasks + `RunParallel` + `SubmitAsync`, `L2_OLAP` hard `olap_max_cores` cap (including mid-flight demotion over-cap enforcement via `ShouldYieldFast()`), `L0_OLTP` preemption via `YieldIfHigherPriorityWaiting` (`<= 2ms` quantum), `L0_TXN_CONTROL` elastic blocking compensation under `L2_OLAP` saturation (zero deadlock!), non-blocking `OnExitBlocking` + post-wait yield (zero AB-BA lock-order cycle), lazy start + clean `Stop()` zero detached threads, queue backpressure `53300` with `L0_TXN_CONTROL` bypass — clean under `default`, `asan-ubsan`, and `tsan`.
   - `RuntimeDemotionTest`: verifies `L0 -> L1` demotion at `4096` rows / `5ms` CPU triggers `QueryMemoryPool::ReparentToOlap()` (vacating `OltpShieldedBytes()`), `L1 -> L2` demotion on `65536` rows / `25ms` / first spill, dynamic `fill_cache = false` on unanalyzed tables after demotion, streaming continuation dispatching at demoted tier with zero mid-stream `53300`, and `BEGIN; <OLAP>` demoting out of `L0` without blocking concurrent OLTP `COMMIT`s.
   - `PgStatActivityAndSchedulerStatsTest`: verifies all 17 columns of `pg_stat_activity` (`wait_event_type`, `wait_event`, `workload_tier`, `backend_xmin`, plus non-NULL `xact_start`/`backend_xid`/`backend_xmin` on active auto-commit OLAP), `Lock`/`IPC`/`Timeout`/`CPU` wait events, `pg_catalog.rocksql_scheduler_stats` live counters, and CLI `--olap-max-cores` / `SHOW olap_max_cores`.
3. **Empirical Mixed-Workload OLTP P95/P99 Isolation Benchmark Gate (`tests/integration/htap_p99_isolation_test.cpp`)**:
   - Dispatches concurrent OLTP point `SELECT`/`UPDATE`/`INSERT` sessions (`sync_wal = true`) alongside concurrent heavy OLAP queries (including **unanalyzed** large table scans, `BEGIN; <heavy HashJoin+Agg>`, and `generate_series` / recursive CTE) + background `AUTO-ANALYZE` and GC **through `CooperativeScheduler` / `PgServer`** (exercising real MLFQ tokens and cooperative yields):
     - Computes and logs OLTP P50 / P95 / P99 latencies (comparing baseline vs mixed OLAP storm) and asserts bounded OLTP P99 degradation (no multi-second stalls), `demotions_l0_to_l1 > 0`, `demotions_l1_to_l2 > 0`, `cooperative_yields > 0`, `0` mid-stream `53300` errors, `QueryCurrentBytes() == 0` at idle, and high OLTP BlockCache residency.
4. **Full Regression & Sanitizer Gate**:
   - `100%` non-E2E unit, integration, and SLT suites PASS; `100%` live wire `e2e_pytest` PASS; `asan-ubsan` & `tsan` clean on `storage_txn`, `execution`, `server_wire`, and HTAP/scheduler integration suites.
