# RockSQL CooperativeScheduler Lock-Free Direct Handoff & Adaptive Spin-Park Design (Iteration D)

**Date:** 2026-12-10
**Status:** Draft (Builder-Checked — Pending User Approval)
**Scope:** `src/common/cooperative_scheduler.{hpp,cpp}`, `tests/unit/cooperative_scheduler_test.cpp`, `docs/htap-governance-and-scheduling.md`

---

## 1. Intent & Why

Profiling RockSQL's multi-threaded OLTP and Wire benchmarks exposed two stacked structural bottlenecks in `CooperativeScheduler` (`src/common/cooperative_scheduler.{hpp,cpp}`):

1. **Kernel CV Wakeup Storm (`__psynch_cvsignal` / `__psynch_cvwait`):**
   - In `GeneralWorkerLoop`, a permanent core worker finishing a ~5 µs `L0_OLTP` query re-acquires `mu_`, observes an empty queue, and immediately parks in `general_cv_.wait(lk, pred)`.
   - On the very next microsecond, `TrySubmit` (called from embedded driver threads or Wire `PgServer` Asio I/O reactor threads) locks `mu_`, sees `sleeping_general_workers_ > 0`, unlocks `mu_`, and invokes `general_cv_.notify_one()` — trapping into the kernel on every single request.
   - Measured impact on Apple M4 Pro (14 cores):
     - `oltp/pk_point_select_8t` spends ~71.5% of CPU inside `__psynch_cvsignal` / `__psynch_cvwait` / `mu_`, stalling throughput at `213.2k ops/s` (nearly flat vs `4t`'s `209.0k ops/s`).
     - In `wire/pgbench_pk_select_prepared_c16`, **43 of 50 CPU samples** inside `RunOnScheduler` on the Asio I/O reactor thread are spent in `TrySubmit -> general_cv_.notify_one() -> __psynch_cvsignal`.
   - Moreover, on 14-core hardware with 8 active OLTP threads (or 4 Asio I/O reactors), 6+ core workers remain permanently asleep (`sleeping_general_workers_ > 0`). A naive spin-before-park loop without spinner-aware wake suppression would *still* trigger `general_cv_.notify_one()` on every submit.
2. **Global Mutex (`mu_`) Contention & Cache-Line False Sharing (Secondary Ceiling):**
   - Even after eliminating `general_cv_.notify_one()`, every `L0_OLTP` task currently acquires global `mu_` 2–3 times (`TrySubmit` push, worker pop, worker finish) and writes 7 atomics onto one shared `HotAtomicState` cache line (including rarely changing configuration limits like `compute_cores_`, `interactive_max_cores_`, and `olap_max_cores_`). At 500k–1M+ tasks/sec across 8–16 cores, `mu_` contention itself becomes the next scalability wall.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Zero-lock, zero-syscall `L0_OLTP` steady-state hot path:** Achieve `0` `mu_` lock acquisitions and `0` `general_cv_.notify_one()` syscalls across `TrySubmit(L0_OLTP)` → core-worker dispatch → task completion when core workers are spinning and no slow-path queues or yielded threads require coordination.
2. **Spinner-aware wake suppression on the MLFQ slow path:** Suppress redundant `general_cv_.notify_one()` / `notify_all()` calls in `PlanGeneralWakeOrSpawnLocked` and `RunParallel` whenever active spinning core workers already cover `EligibleGeneralDemandLocked()`, backed by a total-order `seq_cst` Dekker handshake guaranteeing zero lost wakeups.
3. **Cache-line isolation of cold limits, slow-path hints, and handoff state:** Separate read-mostly configuration atomics and slow-path hint atomics from the `L0_OLTP` handoff cache line, and pad each per-worker handoff slot to eliminate L1/L2 false sharing.
4. **100% preservation of MLFQ HTAP isolation & lifecycle invariants:** Maintain strict 4-tier priority (`L0_TXN_CONTROL > L0_OLTP > L1_INTERACTIVE (DRR) > L2_OLAP (DRR)`), exact `compute_cores` / `interactive_max_cores` / `olap_max_cores` enforcement, `max_queued_tasks` backpressure, `ScopedBlockingWait` non-blocking exit, `YieldIfHigherPriorityWaiting` stranding prevention, `ReconfigureLimits`, elastic thread retirement (`idle_shrink_timeout_ms`), and graceful `Stop()` task draining.
5. **Strictly bounded idle CPU:** Idle servers must return to ~0% CPU within `< 0.1 ms` (default `spin_before_park_us = 40`), with automatic core-packing (lowest-index hot cores claimed first so unused cores stay parked).

### Non-Goals
- Replacing the central MLFQ slow path with per-worker Chase-Lev work-stealing deques.
- Modifying `ControlWorkerLoop` (`L0_TXN_CONTROL` isolated lane is only entered on general saturation and is not on the OLTP steady-state hot path).
- Modifying `benchmarks/macro/workload_oltp.cpp`'s driver-side `ScheduledTaskSlot` synchronization (keeping the benchmark harness unchanged ensures apples-to-apples scheduler measurements).
- Changing the 20-column `pg_catalog.rocksql_scheduler_stats` SQL schema or adding new CLI flags / SQL GUCs (configuration lives on `CooperativeSchedulerConfig::spin_before_park_us` for now; can be exposed later if needed — *architect's call*).

### Anti-Goals
- Any unbounded busy-spin or background polling that keeps idle CPU above ~0%.
- Any lost wakeup, task drop on `Stop()`, priority inversion (`L0_OLTP` jumping ahead of queued `L0_TXN_CONTROL`), or TSan data race.
- Violating the `rocksql_common` compile firewall or `mu_` leaf-mutex lock hierarchy.

---

## 3. Approaches Considered

| Approach | Summary | Tradeoffs | Verdict |
| :--- | :--- | :--- | :--- |
| **A. Spinner-Aware Spin-Park on Central Queue** | Add bounded spin-before-park + `spinning_general_workers_` wake suppression while keeping `mu_` for every task push/pop/finish. | Minimal LoC (~250), easy proof, kills `__psynch_cvsignal` storm — but leaves 2–3 global `mu_` lock ops/task as the immediate next bottleneck at high OLTP/Wire concurrency. | Rejected (short-term ceiling) |
| **B. Direct Lock-Free `L0_OLTP` Core-Worker Handoff + Adaptive Spin-Park + Unified MLFQ Slow Path** | Add `kMaxHandoffSlots = 64` cache-line-isolated `CoreWorkerSlot`s + `spinning_mask_` atomic bitmask so steady-state `L0_OLTP` bypasses `mu_` and `general_cv_` end-to-end, while keeping the exact existing `mu_` MLFQ engine for `L0_TXN_CONTROL`/`L1`/`L2`/`RunParallel`/overload/blocking/yield. | Solves **both** the kernel CV storm and global `mu_` contention in one clean architecture; naturally packs active work onto cores `0..K-1`; preserves 100% of MLFQ HTAP invariants; TSan-verifiable state machine. | **Selected** |
| **C. Full Work-Stealing Per-Worker Chase-Lev Deques** | Replace queues with N per-worker lock-free deques + global injection queue. | Mismatches RockSQL's off-pool external-producer model (Asio I/O reactors & client drivers are off-pool), breaks strict global 4-tier priority & DRR fairness, highest complexity/TSan risk for less OLTP gain than Approach B. | Rejected |

---

## 4. Detailed Architecture (Approach B)

### 4.1 Configuration & Telemetry (`src/common/cooperative_scheduler.hpp`)

- **`CooperativeSchedulerConfig`**:
  - Add `uint32_t spin_before_park_us = 40;` (microseconds a permanent core worker spins on its handoff slot before parking on `general_cv_`).
  - `0` disables direct-handoff spinning completely (permanent workers park immediately on `general_cv_`), useful for deterministic unit tests or strict zero-spin environments.
  - Clamped in `ResolveConfig` to `[0, 1000]` (`kMaxSpinBeforeParkUs = 1000`, i.e., max 1 ms) so misconfiguration cannot burn unbounded idle CPU.
  - Updated live by `ReconfigureLimits()` (bumping `reconfigure_epoch_`).
- **`CooperativeSchedulerStats`** (C++ struct only; 20-column SQL `pg_catalog.rocksql_scheduler_stats` unchanged):
  - Append `uint64_t direct_handoffs = 0;` (summed from per-slot relaxed counters inside `GetStats()` — zero cross-core counter contention on the hot path!).
  - Append `uint64_t wakeup_suppressions = 0;` (incremented under `mu_` when `PlanGeneralWakeOrSpawnLocked` or `RunParallel` skips `general_cv_.notify_*()` because active spinners cover demand).

### 4.2 Cache-Line-Isolated State Layout

Replace the single mixed `HotAtomicState` with three explicitly separated cache-line groups plus padded per-worker slots:

```cpp
static constexpr uint32_t kMaxHandoffSlots = 64;
static constexpr uint32_t kNoHandoffSlot = UINT32_MAX;
static constexpr size_t kSlotAlignment = 128;  // Isolates both 64B L1 and 128B Apple Silicon L2 lines

// 1. Read-mostly config limits: written ONLY in ctor and ReconfigureLimits().
//    Stays in Shared (S) MESI state on every core during steady-state OLTP.
struct alignas(64) ColdConfigAtomics {
  std::atomic<uint32_t> compute_cores{4};
  std::atomic<uint32_t> interactive_max_cores{3};
  std::atomic<uint32_t> olap_max_cores{2};
  std::atomic<uint32_t> max_queued_tasks{4096};
  std::atomic<uint32_t> spin_before_park_us{40};
  std::atomic<uint32_t> reconfigure_epoch{0};
};

// 2. Slow-path & MLFQ coordination hints: written ONLY under `mu_` (or Stop()).
//    Stays 100% Read-Only (Shared MESI state) during steady-state L0_OLTP!
//    `SyncSlowPathHintsLocked()` publishes coordination counters with `seq_cst`
//    so every slow-path <-> lock-free fast-path Dekker handshake is total-order.
struct alignas(64) SlowPathHintAtomics {
  std::atomic<uint32_t> l0_waiting_count{0};         // l0_control + l0_oltp queued (seq_cst)
  std::atomic<uint32_t> total_queued{0};             // all 4 queues (seq_cst)
  std::atomic<uint32_t> slow_tier_runnable_count{0}; // L0 + cap-eligible L1/L2 ignoring global compute_cores (seq_cst)
  std::atomic<uint32_t> slow_eligible_count{0};      // EligibleGeneralDemandLocked() (seq_cst)
  std::atomic<uint32_t> active_l1{0};                // relaxed mirror for ShouldYieldFast
  std::atomic<uint32_t> active_l2{0};                // relaxed mirror for ShouldYieldFast
  std::atomic<uint32_t> yielded_total{0};            // yielded_general + yielded_control (seq_cst)
  std::atomic<uint32_t> exited_workers_pending{0};   // 1 iff !exited_worker_ids_.empty() (seq_cst)
  std::atomic<bool> started{false};
  std::atomic<bool> stopping{false};                 // seq_cst on Stop()
};

// 3. Hot L0_OLTP handoff coordination line: the ONLY shared modified cache line
//    on the lock-free L0_OLTP fast path.
struct alignas(64) HandoffHotAtomics {
  std::atomic<uint64_t> spinning_mask{0};   // bit i == 1 iff core slot i is spinning
  std::atomic<uint32_t> active_compute{0};  // authoritative compute-token count
  std::atomic<uint32_t> general_running{0}; // authoritative running general workers
};

enum class HandoffSlotState : uint8_t {
  IDLE = 0,      // Not spinning / executing task (bit in spinning_mask == 0)
  SPINNING = 1,  // Waiting for handoff (bit == 1, or producer just claimed bit)
  READY = 2,     // Producer wrote `task` & published with release
  CANCELLED = 3, // Producer claimed bit but aborted (token full / stopping)
};

// 4. Per-core-worker isolated direct handoff slot (64 * 128B = 8 KiB).
struct alignas(kSlotAlignment) CoreWorkerSlot {
  std::atomic<uint8_t> state{static_cast<uint8_t>(HandoffSlotState::IDLE)};
  std::function<void()> task;
  std::atomic<uint64_t> direct_handoffs{0};  // Per-slot counter, summed in GetStats()
};
```

- **Slot allocation (`allocated_handoff_slots_mask_`, protected by `mu_`):**
  - `ReserveWorkerSlotLocked(is_control=false, is_core=true)` allocates the lowest zero bit in `allocated_handoff_slots_mask_` (`std::countr_one(mask)`) if `< 64`, storing `ticket.handoff_slot_idx` (else `kNoHandoffSlot`).
  - Elastic threads (`!is_core`) and control threads (`is_control`) always receive `kNoHandoffSlot` and never spin, keeping `idle_shrink_timeout_ms` retirement exact and zero-overhead.
  - Slot bit is released back to `allocated_handoff_slots_mask_` under `mu_` on `FinishSpawnWorker` failure rollback or on `GeneralWorkerLoop` retirement/exit (strictly after the worker is no longer in `spinning_mask_`).

### 4.3 Authoritative Atomic Counters & Compute-Token Acquisition

`active_compute_` and `general_running_` move from plain `uint32_t` fields under `mu_` into `handoff_hot_.active_compute` and `handoff_hot_.general_running`.

- **Token reservation helper (`TryAcquireComputeToken(uint32_t limit)`):**
  ```cpp
  bool TryAcquireComputeToken(uint32_t limit) noexcept {
    uint32_t cur = handoff_hot_.active_compute.load(std::memory_order_acquire);
    while (cur < limit) {
      if (handoff_hot_.active_compute.compare_exchange_weak(
              cur, cur + 1u, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }
  ```
- **Where tokens are acquired / released:**
  1. **Fast-path `TrySubmit(L0_OLTP)`**: claims a spinner bit FIRST, then calls `TryAcquireComputeToken(cold_config_.compute_cores.load(acquire))`. If CAS fails, publishes `CANCELLED` to the claimed slot (zero phantom spike on `active_compute_`!). If CAS succeeds, does `general_running.fetch_add(1, release)`.
  2. **Slow-path `TryPopGeneralTaskLocked`**:
     - When `stopping_`: draining bypasses `compute_cores_`, so `active_compute.fetch_add(1, acq_rel)` and `general_running.fetch_add(1, release)`.
     - When `!stopping_`: checks queue eligibility (and `L1`/`L2` caps), then calls `TryAcquireComputeToken(compute_cores_)` **before** popping the task. If token CAS fails (fast-path just took the last core), returns `false` without popping; the finishing fast-path worker sees `total_queued > 0` via the Dekker fence and drains it. On success, pops the task and does `general_running.fetch_add(1, release)`.
  3. **`HandleEnterBlocking` / `HandleExitBlocking` (under `mu_`)**:
     - Enter: `general_running.fetch_sub(1, release)` (or `--control_running_`) **before** `++blocked_general_threads_`, `active_compute.fetch_sub(1, seq_cst)`, then call **`SyncSlowPathHintsLocked()` strictly BEFORE `PlanGeneralWakeOrSpawnLocked()`** so `slow_eligible_count` and `slow_tier_runnable_count` are published with `seq_cst` before reading `spinning_mask`.
     - Exit (strictly non-blocking, allows brief post-wait overcommit as before): `--blocked_general_threads_` **before** `general_running.fetch_add(1, release)`, and `active_compute.fetch_add(1, acq_rel)`.
  4. **`YieldIfHigherPriorityWaiting` (under `mu_`)**:
     - Yield: `general_running.fetch_sub(1, release)` **before** `++yielded_general_threads_`, `active_compute.fetch_sub(1, seq_cst)`, then **`SyncSlowPathHintsLocked()` strictly BEFORE `PlanGeneralWakeOrSpawnLocked()`**.
     - Resume: **`can_wake()` MUST remain strictly pure (side-effect-free)** because `while (!can_wake()) { resume_cv_.wait_for(lk, 2ms, can_wake); }` invokes `can_wake()` twice on wakeup (`CanResumeLocked()` loads `active_compute` with `seq_cst`). Once the wait predicate returns `true`, acquire the compute token **once** outside `can_wake()`:
       - If `stopping_ || is_cancelled() || IsStrandingPreventionTriggeredLocked(is_control)`: execute `active_compute.fetch_add(1, acq_rel)` and break.
       - Otherwise call `TryAcquireComputeToken(compute_cores_)`: on success break; on failure (a fast-path `L0_OLTP` raced for the last core), loop back and wait again on `resume_cv_`.
     - Always decrement `yielded_general_threads_` **before** `general_running.fetch_add(1, release)`.
- **Strict Instruction-Level Invariant & Single-Snapshot Reads (`AvailableGeneralLocked()`):**
  - Provide `AvailableGeneralWithRunningLocked(uint32_t running) const noexcept` so `YieldIfHigherPriorityWaiting`, `IsStrandingPreventionTriggeredLocked`, and `ShouldWakeYieldedLocked` read `handoff_hot_.general_running` **once** per evaluation under `mu_` (preventing split-reads where `running == 0` and `avail == 0` transiently appear simultaneously true).
  - Because `general_running` is ONLY incremented after either decrementing `blocked`/`yielded` under `mu_`, owning an idle worker under `mu_`, or holding exclusive ownership of a `SPINNING` slot (which cannot block/yield/exit until `READY`/`CANCELLED`), `general_running + blocked_general_threads_ + yielded_general_threads_ <= general_threads_` holds at **every single instruction**.

### 4.4 Lock-Free `TrySubmit(L0_OLTP)` Direct Handoff Protocol

In `TrySubmit(WorkloadTier tier, std::function<void()> task, uint64_t fair_key, bool bypass_queue_cap)`:

```cpp
if (tier == WorkloadTier::L0_OLTP &&
    slow_hints_.started.load(std::memory_order_acquire) &&
    !slow_hints_.stopping.load(std::memory_order_acquire) &&
    slow_hints_.l0_waiting_count.load(std::memory_order_acquire) == 0u &&
    (bypass_queue_cap ||
     slow_hints_.total_queued.load(std::memory_order_acquire) <
         cold_config_.max_queued_tasks.load(std::memory_order_relaxed))) {
  if (TryDirectHandoffL0Oltp(&task)) {
    return SubmitStatus::ACCEPTED;
  }
}
// Otherwise fall through to existing `mu_` MLFQ path with `task` intact.
```

Inside `TryDirectHandoffL0Oltp(std::function<void()>* task)`:
1. **Quick hint check (zero write):** Read `compute_limit = cold_config_.compute_cores.load(acquire)`. If `handoff_hot_.active_compute.load(relaxed) >= compute_limit`, return `false`.
2. **Claim lowest-index spinning core (automatic core-packing!):**
   - `uint64_t mask = handoff_hot_.spinning_mask.load(std::memory_order_acquire);`
   - Loop while `mask != 0`:
     - `slot_idx = std::countr_zero(mask);`
     - `bit = uint64_t{1} << slot_idx;`
     - `compare_exchange_weak(mask, mask & ~bit, std::memory_order_seq_cst, std::memory_order_acquire)`.
   - If `mask == 0`, return `false` (`*task` untouched).
3. **Verify not stopping / no waiting `L0` & reserve compute token:**
   - Re-check `slow_hints_.stopping.load(std::memory_order_seq_cst)` AND `slow_hints_.l0_waiting_count.load(std::memory_order_seq_cst) > 0u` (closing the `L0_TXN_CONTROL` priority-inversion race window at zero extra cache-line cost since both live on `SlowPathHintAtomics`), then call `TryAcquireComputeToken(cold_config_.compute_cores.load(acquire))`.
   - If stopping OR `l0_waiting_count > 0` OR token acquisition fails:
     - `handoff_slots_[slot_idx].state.store(CANCELLED, std::memory_order_release);`
     - Return `false` (caller falls through to `mu_` slow path, which returns `STOPPING` or enqueues normally; the cancelled spinner sees `l0_waiting_count > 0` and immediately drains `l0_control_queue_` / `l0_oltp_queue_`).
4. **Publish task to owning core worker:**
   - `handoff_hot_.general_running.fetch_add(1, std::memory_order_release);`
   - `CoreWorkerSlot& slot = handoff_slots_[slot_idx];`
   - `slot.task = std::move(*task);`
   - `slot.state.store(READY, std::memory_order_release);`
5. **Total-order Dekker check against concurrent slow-path submit:**
   - `if (slow_hints_.slow_eligible_count.load(std::memory_order_seq_cst) > 0u) { general_cv_.notify_one(); }`
   - (Cold branch: never taken when slow queues are empty; if a concurrent slow-path producer suppressed `notify_one()` counting on this spinner, this immediately wakes one sleeping worker!)
6. Return `true`.

### 4.5 `GeneralWorkerLoop` Lifecycle, Fast-Finish & Bounded Adaptive Spin-Before-Park

Each permanent core worker with `slot_idx < kMaxHandoffSlots` maintains:
- `uint32_t local_reconfig_epoch` (refreshed whenever holding `mu_`).
- `bool spun_this_idle_cycle = true;` (initialized `true` at thread startup so `lazy_start = false` / `EnsureStarted()` and freshly-spawned idle cores park immediately at 0% CPU until they actually execute a task, and so spurious / `ReconfigureLimits()` / `RunParallel()` `notify_all()` wakeups never induce idle spin storms).

#### Slow-Path `pred()`, `ReconfigureLimits()` Wakeup, & Single-Shot Idle Spin Entry:
- `pred()` returns `true` iff `stopping_ || cold_config_.reconfigure_epoch.load(relaxed) != local_reconfig_epoch || HasEligibleGeneralTaskLocked()`.
- Before calling `general_cv_.wait(lk, pred)` when `!pred()`:
  - If `stay_permanent && slot_idx < kMaxHandoffSlots && !spun_this_idle_cycle && cold_config_.spin_before_park_us.load(relaxed) > 0u`:
    - Set `spun_this_idle_cycle = true;`, unlock `lk`, and call `SpinForHandoff(slot_idx, local_reconfig_epoch)`.
    - If `GOT_TASK`: execute the task directly (bypassing `mu_`!) and continue to Fast-Finish.
    - If `FALLBACK_TO_SLOW_PATH`: re-lock `lk` and loop back (re-evaluating `pred()`; if still `!pred()`, `spun_this_idle_cycle == true` ensures it now parks directly on `general_cv_.wait(lk, pred)` without spinning again).
- Immediately after `general_cv_.wait` / `wait_for`:
  - If `cold_config_.reconfigure_epoch.load(relaxed) != local_reconfig_epoch`: update `local_reconfig_epoch = cold_config_.reconfigure_epoch.load(relaxed);` and `continue;` (never misinterpreting a reconfig wakeup as an idle retirement; excess core workers now observe `stay_permanent == false` on the next iteration and enter `wait_for(idle_shrink_timeout_)` cleanly).
  - *Slot survival on shrink*: Any subset of `compute_cores` surviving core slots is valid (`std::countr_zero(spinning_mask)` still packs active work onto the lowest surviving slot indices), and retiring core workers return their bit to `allocated_handoff_slots_mask_` under `mu_`.
- Whenever the worker executes ANY task (fast-path OR slow-path `L0_TXN_CONTROL`/`L1`/`L2`), reset `spun_this_idle_cycle = false;` so it is eligible to spin once on its next idle transition.

#### Fast-Finish Transition (after `local_task()` returns and is destroyed outside `mu_`):
Check pure atomic eligibility using **`slow_tier_runnable_count`** (NOT `total_queued`, so `L0_OLTP` direct handoff stays **100% active even under HTAP workloads with capped `L1`/`L2` backlogs**!):
```cpp
const bool can_fast_finish =
    (slot_idx < kMaxHandoffSlots) &&
    stay_permanent &&
    (finish_tier == WorkloadTier::L0_OLTP) &&
    (cold_config_.spin_before_park_us.load(std::memory_order_relaxed) > 0u) &&
    !slow_hints_.stopping.load(std::memory_order_acquire) &&
    (cold_config_.reconfigure_epoch.load(std::memory_order_acquire) == local_reconfig_epoch) &&
    (slow_hints_.slow_tier_runnable_count.load(std::memory_order_acquire) == 0u) &&
    (slow_hints_.yielded_total.load(std::memory_order_acquire) == 0u) &&
    (slow_hints_.exited_workers_pending.load(std::memory_order_acquire) == 0u);
```
If `can_fast_finish`:
1. `g_tls_state.holding_token = false;`
2. `handoff_hot_.general_running.fetch_sub(1, std::memory_order_release);`
3. `handoff_hot_.active_compute.fetch_sub(1, std::memory_order_seq_cst);`
4. **Dekker re-checks after `seq_cst` token release:**
   - If `slow_hints_.yielded_total.load(std::memory_order_seq_cst) > 0u` OR `slow_hints_.slow_tier_runnable_count.load(std::memory_order_seq_cst) > 0u` OR `slow_hints_.stopping.load(std::memory_order_seq_cst)` OR `slow_hints_.exited_workers_pending.load(std::memory_order_seq_cst) > 0u`:
     - Fall into `mu_` slow path (`ShouldWakeYieldedLocked()` -> `resume_cv_.notify_all()`, `ReapExitedThreads()`, and normal `TryPopGeneralTaskLocked` loop)!
   - Otherwise, set `spun_this_idle_cycle = true;` and proceed directly to **`SpinForHandoff(slot_idx, local_reconfig_epoch)`** without ever locking `mu_`!

#### `SpinForHandoff(uint32_t slot_idx, uint32_t local_reconfig_epoch)`:
1. `CoreWorkerSlot& slot = handoff_slots_[slot_idx];`
2. `slot.state.store(SPINNING, std::memory_order_relaxed);`
3. `const uint64_t bit = uint64_t{1} << slot_idx;`
4. `handoff_hot_.spinning_mask.fetch_or(bit, std::memory_order_seq_cst);`
5. **Immediate post-publish check (Dekker):** Define `has_slow_work(mo)` as `slow_hints_.slow_eligible_count.load(mo) > 0u || (slow_hints_.slow_tier_runnable_count.load(mo) > 0u && handoff_hot_.active_compute.load(std::memory_order_relaxed) < cold_config_.compute_cores.load(std::memory_order_relaxed))`. If `slow_hints_.stopping.load(seq_cst) || has_slow_work(seq_cst) || cold_config_.reconfigure_epoch.load(seq_cst) != local_reconfig_epoch`, jump straight to **Withdraw** (step 7).
6. **Bounded two-level pause loop (`spin_us = cold_config_.spin_before_park_us.load(relaxed)`):**
   - Compute `deadline = steady_clock::now() + microseconds(spin_us)` once.
   - Outer loop until `steady_clock::now() >= deadline`:
     - Inner burst (`kPauseItersPerClockCheck = 32` iterations):
       - Check `st = slot.state.load(std::memory_order_acquire)`:
         - If `st == READY`: consume task! (`local_task = std::move(slot.task); slot.state.store(IDLE, relaxed); slot.direct_handoffs.fetch_add(1, relaxed); g_tls_state.current_tier = L0_OLTP; g_tls_state.holding_token = true; spun_this_idle_cycle = false; return HandoffResult::GOT_TASK;`)
         - If `st == CANCELLED`: `slot.state.store(IDLE, relaxed);` re-check `stopping`, `has_slow_work(seq_cst)`, `l0_waiting_count.load(seq_cst) > 0`, and `reconfigure_epoch`; if clear and before `deadline`, re-publish bit and continue spinning, else return `FALLBACK_TO_SLOW_PATH`.
       - Check `slow_hints_.stopping.load(relaxed) || has_slow_work(relaxed) || cold_config_.reconfigure_epoch.load(relaxed) != local_reconfig_epoch`: if true, break to **Withdraw**.
       - Call `CpuPause()` (`asm volatile("isb" ::: "memory")` on Apple ARM64 `__aarch64__ && __APPLE__`, `asm volatile("yield" ::: "memory")` on non-Apple ARM64, `_mm_pause()` on x86_64, `std::this_thread::yield()` fallback).
7. **Withdraw (race-free ownership reclamation):**
   - `const uint64_t prev_mask = handoff_hot_.spinning_mask.fetch_and(~bit, std::memory_order_seq_cst);`
   - If `(prev_mask & bit) != 0`:
     - We reclaimed our own bit cleanly! No producer can touch `slot`.
     - `slot.state.store(IDLE, std::memory_order_relaxed);`
     - Return `HandoffResult::FALLBACK_TO_SLOW_PATH` (caller acquires `mu_`, re-checks `pred()`, and either pops slow-path work or parks on `general_cv_.wait(lk, pred)`).
   - Else (`(prev_mask & bit) == 0`):
     - A producer ALREADY claimed our bit and is mid-handoff (takes ~10 ns)!
     - Tightly wait (`CpuPause()`) until `st = slot.state.load(std::memory_order_acquire)` becomes `READY` or `CANCELLED`.
     - If `READY`: move `slot.task`, set `slot.state = IDLE`, increment `slot.direct_handoffs`, set TLS `holding_token = true`, `spun_this_idle_cycle = false`, return `HandoffResult::GOT_TASK` (draining the already-accepted task cleanly even during `Stop()`!).
     - If `CANCELLED`: set `slot.state = IDLE`, return `HandoffResult::FALLBACK_TO_SLOW_PATH`.

### 4.6 Spinner-Aware Wake Suppression (`PlanGeneralWakeOrSpawnLocked` & `RunParallel`)

Under `mu_`, every queue/tier/yield/`exited_worker_ids_` mutation calls `SyncSlowPathHintsLocked()` **strictly before** `PlanGeneralWakeOrSpawnLocked()`, publishing `l0_waiting_count`, `total_queued`, `slow_tier_runnable_count`, `slow_eligible_count`, `yielded_total`, and `exited_workers_pending` with `memory_order_seq_cst` (and every `exited_worker_ids_` mutation site — `GeneralWorkerLoop` retirement, `ControlWorkerLoop` retirement, `ReapExitedThreads` swap and `~ReapGuard` re-insertion, and `Stop()` clear — updates `exited_workers_pending` with `seq_cst`).

- **Single-Snapshot `EligibleGeneralDemandLocked(uint32_t active_compute)` & `PlanGeneralWakeOrSpawnLocked`:**
  1. Reads `const uint32_t active_compute = handoff_hot_.active_compute.load(std::memory_order_seq_cst)` **once**. If `active_compute >= compute_cores_`, return `true` (general saturated — allows `L0_TXN_CONTROL` to spill to control lane).
  2. Computes `eligible = EligibleGeneralDemandLocked(active_compute)` using that **same** snapshot (eliminating any split-read between Step 1 and Step 2 that could drop `L0_TXN_CONTROL` spill). If `eligible == 0`, return `false`.
  3. Reads `spinners = std::popcount(handoff_hot_.spinning_mask.load(std::memory_order_seq_cst))`.
  4. Computes `avail = AvailableGeneralLocked()`.
  5. Wake decision:
     - Only set `*notify_general = true` when `sleeping_general_workers_ > 0u && eligible > spinners`!
     - If `sleeping_general_workers_ > 0u && eligible <= spinners`, increment `wakeup_suppressions_` and keep `*notify_general = false`.
     - Elastic spawn logic (`avail < eligible && allow_spawn && general_threads_ < max_threads_`) remains unchanged (`AvailableGeneralLocked()` already counts both sleeping and spinning idle workers).
- **`RunParallel`:**
  - After enqueuing `effective_helpers` tasks and calling `SyncSlowPathHintsLocked()` under `mu_`, compute `eligible = EligibleGeneralDemandLocked()` and `spinners = std::popcount(handoff_hot_.spinning_mask.load(seq_cst))`.
  - Set `notify_general_all = (sleeping_general_workers_ > 0u && eligible > spinners)`. If suppressed (`sleeping_general_workers_ > 0u && eligible <= spinners`), increment `wakeup_suppressions_` and skip `general_cv_.notify_all()`!

### 4.7 Concurrency & Correctness Proofs (Summary)

1. **No Lost Wakeups (Slow Path vs Spinners):**
   - *Slow-path enqueue vs Spinner entering spin*: Slow-path writes `slow_eligible_count` & `slow_tier_runnable_count` (`seq_cst`) then reads `spinning_mask (seq_cst)`; Spinner writes `spinning_mask (seq_cst)` then reads `slow_eligible_count` / `slow_tier_runnable_count` (`seq_cst`). Total-order Dekker guarantees either slow-path sees fewer spinners and calls `notify_one()`, or spinner sees runnable slow work and immediately withdraws into `mu_`.
   - *Slow-path enqueue vs Fast-path stealing a spinner*: Fast-path clears bit in `spinning_mask (seq_cst)` then reads `slow_eligible_count (seq_cst)`. Either slow-path sees reduced `spinning_mask` and calls `notify_one()`, or fast-path sees `slow_eligible_count > 0` and calls `notify_one()`.
   - *Slow-path enqueue vs Spinner timing out*: Timing-out spinner clears its bit, acquires `mu_`, and re-evaluates `pred()` (`HasEligibleGeneralTaskLocked()`) before calling `general_cv_.wait(lk, pred)`. Mutual exclusion on `mu_` guarantees it sees every enqueued task.
   - *Slow-path enqueue vs Fast-finish releasing last compute token*: Slow-path writes `slow_tier_runnable_count (seq_cst)` then reads `active_compute (seq_cst)` in `PlanGeneralWakeOrSpawnLocked`; fast-finish decrements `active_compute (seq_cst)` then reads `slow_tier_runnable_count (seq_cst)`. Either slow-path sees `< compute_cores_` and wakes a worker, or fast-finish sees `slow_tier_runnable_count > 0` and enters `mu_` to pop it (while capped `L1`/`L2` backlogs keep `slow_tier_runnable_count == 0`, preserving full OLTP direct handoff under HTAP!).
2. **No Stranded Yielded `L1`/`L2` Workers:**
   - Yielding thread writes `yielded_total (seq_cst)` under `mu_` then reads `active_compute (seq_cst)` in `can_wake()`; fast-finish decrements `active_compute (seq_cst)` then reads `yielded_total (seq_cst)`. Either `can_wake()` succeeds directly, or fast-finish enters `mu_` and calls `resume_cv_.notify_all()`.
3. **Graceful `Stop()` Task Draining:**
   - Every task where `TrySubmit` returned `ACCEPTED` via direct handoff is guaranteed to be executed by the owning worker before that worker exits `GeneralWorkerLoop`, because the worker's `Withdraw` step MUST drain `READY` if its bit was claimed before `fetch_and(~bit)`. `Stop()` joins all workers, guaranteeing 100% drain.
4. **TSan Cleanliness:**
   - `CoreWorkerSlot::task` has strict single-writer / single-reader ownership separated by `spinning_mask` `acq_rel`/`seq_cst` claim (worker → producer happens-before) and `slot.state` `release`/`acquire` `READY` store/load (producer → worker happens-before). Zero concurrent non-atomic accesses.

---

## 5. Verification Plan

1. **Unit & Concurrency Tests (`tests/unit/cooperative_scheduler_test.cpp`):**
   - All existing 1,765 lines of MLFQ, priority, DRR fairness, `ScopedBlockingWait`, `YieldIfHigherPriorityWaiting`, `ReconfigureLimits`, lazy start, elastic retirement (`idle_shrink_timeout_ms = 30`), queue backpressure, and cancellation tests pass unchanged.
   - New dedicated tests:
     - `DirectHandoffL0OltpAndCorePacking`: verifies `direct_handoffs > 0` under steady `L0_OLTP` load, exact completion of 50k+ tasks across 8 concurrent producer threads.
     - `SpinBeforeParkZeroDisablesDirectHandoff`: verifies `spin_before_park_us = 0` yields `direct_handoffs == 0` while all tasks execute cleanly.
     - `SpinnerAwareWakeSuppressionAndDekkerNoLostWakeups`: high-contention mixed stress (`L0_OLTP` + `L0_TXN_CONTROL` + `L1_INTERACTIVE` + `L2_OLAP` + `RunParallel` + `YieldIfHigherPriorityWaiting` + `ScopedBlockingWait` + `ReconfigureLimits`) verifying zero deadlocks, zero lost wakeups, and `wakeup_suppressions > 0`.
     - `DirectHandoffStopDrainsAllAcceptedTasks`: concurrent `TrySubmit(L0_OLTP)` storm racing with `Stop()`, verifying every `SubmitStatus::ACCEPTED` task runs to completion before `Stop()` returns.
     - `DirectHandoffReconfigureShrinkRetiresExcessCore`: shrinks `compute_cores` while spinners are active and verifies excess cores retire cleanly and release their handoff slots.
2. **Sanitizers & Static Checks:**
   - `asan-ubsan` + **`tsan`** on `CooperativeSchedulerTest.*` and `AsioServerTest.*` (mandatory for lock-free concurrency!).
   - `python3 -B scripts/check_layer_deps.py` (0 SCCs, 0 firewall violations) and 0 compiler warnings (`-Wall -Wextra -Wpedantic`).
3. **`-O3` End-to-End Benchmarks & Profiles:**
   - Compare against saved baselines (`opt-auto-workmem.json` for `oltp/*`, `opt-wire-multireactor.json` for `wire/*`):
     - `oltp/pk_point_select_1t`, `4t`, `8t`, `oltp/pk_update_async_wal_8t`
     - `wire/pgbench_pk_select_prepared_c4/c16/c32`, `wire/pgbench_pk_select_uds_c4/c16`, `wire/pgbench_oltp_rw_uds_c16`
   - Profile `oltp/pk_point_select_8t` and `wire/pgbench_pk_select_prepared_c16` via `bench.py profile` to verify `__psynch_cvsignal` / `mu_` collapse.
   - Verify HTAP P99 isolation integration test (`htap_p99_isolation_test`, `htap_isolation_integration_test`) remains green.

---

## 6. Open Calls Left to Builder (or Overrideable by User)

- `kPauseItersPerClockCheck = 32` and default `spin_before_park_us = 40` are chosen as sensible hardware-calibrated defaults; builder may tune `kPauseItersPerClockCheck` (e.g. `16..64`) if profiling shows clock-check overhead.
- `spin_before_park_us` is exposed on `CooperativeSchedulerConfig` only (not yet wired as a CLI flag or SQL GUC) to avoid unnecessary user-facing config sprawl unless requested.
- `CoreWorkerSlot` array may live inline as `std::array<CoreWorkerSlot, kMaxHandoffSlots>` inside `CooperativeScheduler` (8 KiB) or heap-allocated via `std::unique_ptr<CoreWorkerSlot[]>` (either is fine; inline `std::array` avoids an extra pointer dereference on the hot path).
