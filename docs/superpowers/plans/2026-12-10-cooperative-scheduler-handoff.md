# CooperativeScheduler Lock-Free Direct Handoff & Adaptive Spin-Park Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate kernel CV wakeup storms (`__psynch_cvsignal`) and global `mu_` contention on `CooperativeScheduler`'s `L0_OLTP` hot path via lock-free per-core direct handoff slots, bounded adaptive spin-before-park, and spinner-aware wake suppression while preserving 100% of RockSQL's 4-tier MLFQ HTAP isolation invariants.

**Architecture:** Split `HotAtomicState` into three cache-line-isolated structs (`ColdConfigAtomics`, `SlowPathHintAtomics`, `HandoffHotAtomics`) plus 64 `alignas(128)` `CoreWorkerSlot`s indexed by an atomic 64-bit `spinning_mask`. Steady-state `TrySubmit(L0_OLTP)` claims the lowest-index spinning core slot via CAS, acquires an authoritative atomic compute token, publishes the task via `release`/`acquire`, and returns with zero `mu_` locks and zero syscalls; slow-path queues (`L0_TXN_CONTROL`, `L1_INTERACTIVE`, `L2_OLAP`, `RunParallel`, backpressure, blocking, yield) remain authoritative under `mu_` with `seq_cst` Dekker handshakes and spinner-aware wake suppression.

**Tech Stack:** C++20 (`<atomic>`, `<bit>`, `<chrono>`, `<array>`), GoogleTest (`rocksql_common_tests`, `rocksql_server_tests`), ASan+UBSan, TSan, `scripts/check_layer_deps.py`, `benchmarks/bench.py`.

**Spec:** [docs/superpowers/specs/2026-12-10-cooperative-scheduler-handoff-design.md](../specs/2026-12-10-cooperative-scheduler-handoff-design.md)

## Global Constraints

- **Compile firewall:** `rocksql_common` (`src/common/cooperative_scheduler.{hpp,cpp}`) MUST keep zero includes from `storage/`, `txn/`, `execution/`, `server/`, or `<asio/...>`; `python3 -B scripts/check_layer_deps.py` must pass with 0 SCCs and 0 violations.
- **Lock hierarchy:** `mu_` remains a strict leaf mutex — never run user tasks, destroy user captures, construct/join `std::thread`, or lock `threads_mu_` while holding `mu_`; `HandleExitBlocking()` remains strictly non-blocking.
- **Zero compiler warnings:** Build cleanly with `-Wall -Wextra -Wpedantic` (no unused variables, narrowing conversions, or sign-compare warnings).
- **Code style:** Follow RockSQL conventions — logical blank lines separating phases/steps, detailed comments explaining every memory ordering and Dekker invariant, no `dynamic_cast`, no new `thread_local` outside existing `g_tls_state`.
- **SQL telemetry compatibility:** Do NOT change the 20-column `pg_catalog.rocksql_scheduler_stats` SQL schema; only append `direct_handoffs` and `wakeup_suppressions` to the C++ `CooperativeSchedulerStats` struct.
- **Configuration bounds:** `CooperativeSchedulerConfig::spin_before_park_us` defaults to `40` and clamps to `[0, 1000]` (`kMaxSpinBeforeParkUs = 1000`); `0` disables direct-handoff spinning completely.
- **Slot invariants:** `kMaxHandoffSlots = 64`, `kNoHandoffSlot = UINT32_MAX`, `kSlotAlignment = 128`; only permanent core workers (`is_core == true`) allocate a handoff slot; elastic (`!is_core`) and control (`is_control`) workers always receive `kNoHandoffSlot` and never spin.
- **Sanitizer cleanliness:** All scheduler unit tests must pass under default build, `asan-ubsan`, and `tsan` with zero races, leaks, or assertion failures.

## Review Focus

- **HTAP OLAP backlog must not disable `L0_OLTP` direct handoff:** When `L2_OLAP` saturates `olap_max_cores` and builds a backlog in `l2_ring_`, `slow_tier_runnable_count == 0` must keep `L0_OLTP` workers on the lock-free direct-handoff fast path (pinned by `HtapOlapBacklogPreservesL0OltpDirectHandoff` in Task 2).
- **Zero `L0_TXN_CONTROL` priority inversion & exact `max_queued_tasks` backpressure:** `TryDirectHandoffL0Oltp` must re-check `l0_waiting_count (seq_cst)` after claiming a slot and cancel if non-zero, and `TrySubmit` must fall back to `mu_` when `total_queued >= max_queued_tasks` (pinned by `DirectHandoffL0TxnControlPriorityAndQueueBackpressure` in Task 2).
- **Parked core workers must retire promptly on `ReconfigureLimits` shrink:** `GeneralWorkerLoop`'s `pred()` must wake on `reconfigure_epoch != local_reconfig_epoch` without treating it as an idle timeout, transitioning excess cores to `wait_for(idle_shrink_timeout_)` and returning their handoff slot bits (pinned by `ReconfigureShrinkRetiresParkedCoreWorkers` in Task 1 and `DirectHandoffReconfigureShrinkRetiresExcessCore` in Task 2).
- **Zero double-token leak in `YieldIfHigherPriorityWaiting` with `cancel_flag`/`activity`:** `can_wake()` must remain side-effect-free so `while (!can_wake()) wait_for(2ms, can_wake)` acquires the compute token exactly once after waking (pinned by `YieldWithCancelFlagDoesNotLeakComputeToken` in Task 1).
- **Startup & `notify_all()` wakeups must not spin idle cores:** `spun_this_idle_cycle` starts `true` so `lazy_start = false` / `EnsureStarted()` and spurious/`ReconfigureLimits`/`RunParallel` wakeups park immediately at 0% CPU until a worker actually runs a task (pinned by `LazyStartFalseAndReconfigureDoNotSpinIdleCores` in Task 2).

---

### Task 1: Cache-Line State Isolation, Authoritative Atomic Counters & Single-Snapshot MLFQ Refactor

**Files:**
- Modify: `src/common/cooperative_scheduler.hpp`
- Modify: `src/common/cooperative_scheduler.cpp`
- Test: `tests/unit/cooperative_scheduler_test.cpp`

**Interfaces:**
- Consumes: Existing `CooperativeScheduler` public API and `CooperativeSchedulerTest` suite.
- Produces:
  - `CooperativeSchedulerConfig::spin_before_park_us = 40` (clamped `[0, 1000]` in `ResolveConfig`).
  - `CooperativeSchedulerStats::{direct_handoffs, wakeup_suppressions}` (initially `0`, populated in `GetStats()`).
  - Cache-line-isolated members: `ColdConfigAtomics cold_config_`, `SlowPathHintAtomics slow_hints_`, `HandoffHotAtomics handoff_hot_`, `std::array<CoreWorkerSlot, kMaxHandoffSlots> handoff_slots_`, `uint64_t allocated_handoff_slots_mask_`, `uint64_t wakeup_suppressions_`.
  - Authoritative atomic helpers:
    - `bool TryAcquireComputeToken(uint32_t limit) noexcept`
    - `void SyncColdConfigLocked() noexcept`
    - `void SyncSlowPathHintsLocked() noexcept` (publishes `l0_waiting_count`, `total_queued`, `slow_tier_runnable_count`, `slow_eligible_count`, `yielded_total`, `exited_workers_pending` with `memory_order_seq_cst`; `active_l1`, `active_l2` with `relaxed`)
    - `size_t TierRunnableDemandLocked() const noexcept`
    - `size_t EligibleGeneralDemandLocked(uint32_t active_compute) const noexcept` (plus 0-arg overload loading `handoff_hot_.active_compute.load(seq_cst)`)
    - `uint32_t AvailableGeneralWithRunningLocked(uint32_t running) const noexcept`
    - `bool IsStrandingPreventionTriggeredLocked(bool is_control, uint32_t general_running) const noexcept`
    - `uint32_t AllocateHandoffSlotLocked() noexcept` / `void ReleaseHandoffSlotLocked(uint32_t slot_idx) noexcept`
  - `SpawnTicket::handoff_slot_idx = kNoHandoffSlot` and `GeneralWorkerLoop(uint64_t worker_id, bool is_core, uint32_t handoff_slot_idx)` with `local_reconfig_epoch` checked inside `pred()`.

- [ ] **Step 1: Write failing unit tests for new config/stats fields, `ReconfigureLimits` shrink of parked cores, and `YieldIfHigherPriorityWaiting` cancel-flag token accounting**

Add to `tests/unit/cooperative_scheduler_test.cpp`:
- `ConfigClampsSpinBeforeParkAndExposesZeroDefaultHandoffStats`: verifies `CooperativeSchedulerConfig{.spin_before_park_us = 5000}` succeeds, `GetStats()` exposes `direct_handoffs == 0` and `wakeup_suppressions == 0` before work, and `ReconfigureLimits` accepts `spin_before_park_us = 0`.
- `ReconfigureShrinkRetiresParkedCoreWorkers`: starts a 4-core scheduler with `idle_shrink_timeout_ms = 30`, `spin_before_park_us = 0`, `lazy_start = false` (all 4 cores parked on `general_cv_`), calls `ReconfigureLimits` shrinking `compute_cores = 2`, and asserts `live_os_threads` drops to `2` within `500 ms` with `idle_retirements == 2`.
- `YieldWithCancelFlagDoesNotLeakComputeToken`: runs a 2-core scheduler (`olap_max_cores = 1`) where an `L2_OLAP` task calls `YieldIfHigherPriorityWaiting(WorkloadTier::L2_OLAP, nullptr, &cancel_flag)` while an `L0_OLTP` task temporarily blocks, then wakes normally (`cancel_flag == false`), finishes, and asserts `GetStats().active_compute_threads == 0`.

- [ ] **Step 2: Build and run the new tests to confirm failure**

Run: `cmake --build build --target rocksql_common_tests -j8 && ./build/tests/unit/rocksql_common_tests --gtest_filter="CooperativeSchedulerTest.ConfigClampsSpinBeforeParkAndExposesZeroDefaultHandoffStats:CooperativeSchedulerTest.ReconfigureShrinkRetiresParkedCoreWorkers:CooperativeSchedulerTest.YieldWithCancelFlagDoesNotLeakComputeToken"`
Expected: FAIL to compile (`spin_before_park_us`, `direct_handoffs`, `wakeup_suppressions` not declared yet).

- [ ] **Step 3: Refactor `src/common/cooperative_scheduler.hpp` and `src/common/cooperative_scheduler.cpp`**

Implement all state-layout, atomic-counter, and single-snapshot invariants from Spec §4.1, §4.2, §4.3, §4.5 (reconfig `pred()`), and §4.6 (without yet enabling `TryDirectHandoffL0Oltp`, `SpinForHandoff`, or wake suppression — keep `*notify_general = true` when `sleeping_general_workers_ > 0` in this commit so Task 1 is a pure structural refactor):
1. Add `spin_before_park_us = 40` to `CooperativeSchedulerConfig`, clamp `[0, 1000]` in `ResolveConfig`, and append `direct_handoffs` / `wakeup_suppressions` to `CooperativeSchedulerStats` (summing `handoff_slots_[i].direct_handoffs.load(relaxed)` in `GetStats()`).
2. Replace `HotAtomicState` + `stopping_atomic_` + plain `active_compute_`/`general_running_` with `ColdConfigAtomics cold_config_`, `SlowPathHintAtomics slow_hints_`, `HandoffHotAtomics handoff_hot_`, and `std::array<CoreWorkerSlot, kMaxHandoffSlots> handoff_slots_`.
3. Update `ReserveWorkerSlotLocked`, `FinishSpawnWorker` rollback, and `GeneralWorkerLoop` retirement/exit to allocate and release `handoff_slot_idx` via `allocated_handoff_slots_mask_` (strictly `kNoHandoffSlot` for `!is_core` or `is_control`).
4. Implement `TryAcquireComputeToken(uint32_t limit)` and use it in `TryPopGeneralTaskLocked` (when `!stopping_`; unconditional `fetch_add(1)` when `stopping_`) and in `YieldIfHigherPriorityWaiting` **strictly outside** pure `can_wake()`.
5. Refactor `EligibleGeneralDemandLocked(uint32_t active_compute)` and `AvailableGeneralWithRunningLocked(uint32_t running)` so `PlanGeneralWakeOrSpawnLocked`, `YieldIfHigherPriorityWaiting`, `IsStrandingPreventionTriggeredLocked`, and `ShouldWakeYieldedLocked` never split-read `active_compute` or `general_running`.
6. Implement `TierRunnableDemandLocked()` and `SyncSlowPathHintsLocked()` (`seq_cst` on `l0_waiting_count`, `total_queued`, `slow_tier_runnable_count`, `slow_eligible_count`, `yielded_total`, `exited_workers_pending`; `relaxed` on `active_l1`, `active_l2`). Move `SyncSlowPathHintsLocked()` strictly **before** `PlanGeneralWakeOrSpawnLocked()` in `HandleEnterBlocking()` and `YieldIfHigherPriorityWaiting()`. Update `exited_workers_pending` at all 5 `exited_worker_ids_` mutation sites (`GeneralWorkerLoop` retirement, `ControlWorkerLoop` retirement, `ReapExitedThreads` swap, `~ReapGuard` re-insert, `Stop()` clear).
7. In `GeneralWorkerLoop`, maintain `uint32_t local_reconfig_epoch`, wake `pred()` on `cold_config_.reconfigure_epoch.load(relaxed) != local_reconfig_epoch`, refresh `local_reconfig_epoch` and `continue` after waking without triggering false idle retirement.

- [ ] **Step 4: Run tests (default, ASan+UBSan, TSan) and layer dependency check**

Run:
- `cmake --build build --target rocksql_common_tests rocksql_server_tests -j8`
- `./build/tests/unit/rocksql_common_tests --gtest_filter="CooperativeSchedulerTest.*"`
- `./build/tests/unit/rocksql_server_tests --gtest_filter="AsioServerTest.*"`
- `cmake --build build-asan --target rocksql_common_tests -j8 && ctest --preset asan-ubsan -R "^CooperativeSchedulerTest\."`
- `cmake --build build-tsan --target rocksql_common_tests -j8 && ./build-tsan/tests/unit/rocksql_common_tests --gtest_filter="CooperativeSchedulerTest.*"`
- `python3 -B scripts/check_layer_deps.py`
Expected: 100% PASS, 0 compiler warnings, 0 SCCs, 0 sanitizer errors.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/common/cooperative_scheduler.hpp src/common/cooperative_scheduler.cpp tests/unit/cooperative_scheduler_test.cpp
git commit -m "refactor(scheduler): isolate cold/slow/hot atomics and enforce single-snapshot MLFQ counters"
```

---

### Task 2: Lock-Free `L0_OLTP` Direct Handoff, Bounded Adaptive Spin-Park & Spinner-Aware Wake Suppression

**Files:**
- Modify: `src/common/cooperative_scheduler.hpp`
- Modify: `src/common/cooperative_scheduler.cpp`
- Test: `tests/unit/cooperative_scheduler_test.cpp`

**Interfaces:**
- Consumes: All Task 1 structs and helpers (`cold_config_`, `slow_hints_`, `handoff_hot_`, `handoff_slots_`, `TryAcquireComputeToken`, `SyncSlowPathHintsLocked`, `EligibleGeneralDemandLocked(active_compute)`, `local_reconfig_epoch`).
- Produces:
  - Private helpers in `CooperativeScheduler`:
    - `enum class HandoffResult : uint8_t { GOT_TASK = 0, FALLBACK_TO_SLOW_PATH = 1 };`
    - `[[nodiscard]] bool TryDirectHandoffL0Oltp(std::function<void()>* task) noexcept;`
    - `[[nodiscard]] HandoffResult SpinForHandoff(uint32_t slot_idx, uint32_t local_reconfig_epoch, std::function<void()>* out_task) noexcept;`
  - File-local `CpuPause() noexcept` in `src/common/cooperative_scheduler.cpp` (`isb` on Apple ARM64, `yield` on non-Apple ARM64, `_mm_pause()` on x86_64, `std::this_thread::yield()` fallback).
  - Spinner-aware wake suppression in `PlanGeneralWakeOrSpawnLocked` and `RunParallel` (updating `wakeup_suppressions_`).
  - `GeneralWorkerLoop` Fast-Finish path and `spun_this_idle_cycle` single-shot idle spin entry.

- [ ] **Step 1: Write failing unit & concurrency stress tests covering direct handoff, HTAP backlog, wake suppression, `Stop()` draining, priority/backpressure, and idle spin guards**

Add to `tests/unit/cooperative_scheduler_test.cpp`:
- `DirectHandoffL0OltpAndCorePacking`: 8-core scheduler (`spin_before_park_us = 200`), 4 concurrent producer threads submit 2,000 sequential request-reply `L0_OLTP` tasks each (8,000 total); asserts every task runs exactly once, `GetStats().direct_handoffs > 0`, and `active_compute_threads == 0` afterwards.
- `SpinBeforeParkZeroDisablesDirectHandoff`: 4-core scheduler (`spin_before_park_us = 0`), submits 500 sequential `L0_OLTP` tasks; asserts all 500 complete and `GetStats().direct_handoffs == 0`.
- `LazyStartFalseAndReconfigureDoNotSpinIdleCores`: 4-core scheduler (`lazy_start = false`, `spin_before_park_us = 1000`); waits `5 ms` without submitting work, submits 1 `L0_OLTP` task via slow path (wait — verifies idle cores start parked so first task cannot direct-handoff: `direct_handoffs == 0` after the very first task!), then submits a rapid follow-up task and asserts `direct_handoffs >= 1`.
- `HtapOlapBacklogPreservesL0OltpDirectHandoff`: 4-core scheduler (`olap_max_cores = 1`, `spin_before_park_us = 200`); pins 1 `L2_OLAP` task on a latch and queues 8 extra `L2_OLAP` tasks (creating a capped `l2_ring_` backlog with `l2_queued == 8`, `slow_tier_runnable_count == 0`), then runs 200 sequential `L0_OLTP` request-reply tasks and asserts `direct_handoffs > 0` while `L2` backlog remains intact; releases latch and verifies all 9 `L2_OLAP` tasks complete.
- `DirectHandoffL0TxnControlPriorityAndQueueBackpressure`:
  1. Verifies backpressure: with `max_queued_tasks = 4`, fills `l2_ring_` with 4 blocked/queued `L2` tasks (`total_queued == 4`) and asserts a non-bypass `TrySubmit(L0_OLTP)` returns `SubmitStatus::QUEUE_FULL` even if a core worker is spinning!
  2. Verifies `L0_TXN_CONTROL` priority: under saturation + mixed `L0_TXN_CONTROL` / `L0_OLTP` load, all `L0_TXN_CONTROL` tasks complete without starvation or deadlock.
- `SpinnerAwareWakeSuppressionAndDekkerNoLostWakeups`: 6-core scheduler (`olap_max_cores = 2`, `spin_before_park_us = 150`); launches concurrent stress threads mixing `L0_OLTP`, `L0_TXN_CONTROL`, `L1_INTERACTIVE`, `L2_OLAP`, `RunParallel(3)`, `ScopedBlockingWait`, and `YieldIfHigherPriorityWaiting` (several thousand tasks total); asserts 100% completion with zero timeouts/deadlocks and `direct_handoffs > 0`.
- `DirectHandoffStopDrainsAllAcceptedTasks`: repeats 20 rounds on a 4-core scheduler (`spin_before_park_us = 200`) where 4 producer threads hammer `TrySubmit(L0_OLTP)` while main thread calls `Stop()` mid-storm; asserts `executed_count == accepted_count` strictly after `Stop()` returns in every round.
- `DirectHandoffReconfigureShrinkRetiresExcessCore`: 6-core scheduler (`idle_shrink_timeout_ms = 30`, `spin_before_park_us = 200`), warms all 6 cores with parallel tasks so spinners are active, immediately calls `ReconfigureLimits` shrinking `compute_cores = 2`, asserts `live_os_threads == 2` within `500 ms`, then re-grows to `compute_cores = 4` and verifies new cores acquire recycled handoff slots and serve `direct_handoffs > 0`.

- [ ] **Step 2: Build and run the new tests to confirm failure**

Run: `cmake --build build --target rocksql_common_tests -j8 && ./build/tests/unit/rocksql_common_tests --gtest_filter="CooperativeSchedulerTest.DirectHandoffL0OltpAndCorePacking:CooperativeSchedulerTest.HtapOlapBacklogPreservesL0OltpDirectHandoff"`
Expected: FAIL (`direct_handoffs == 0`, expected `> 0`).

- [ ] **Step 3: Implement lock-free direct handoff, `SpinForHandoff`, Fast-Finish, and spinner-aware wake suppression in `src/common/cooperative_scheduler.{hpp,cpp}`**

Implement Spec §4.4, §4.5, and §4.6 faithfully:
1. Add `CpuPause()` helper (Apple ARM64 `isb`, non-Apple ARM64 `yield`, x86_64 `_mm_pause()`, fallback `std::this_thread::yield()`).
2. Implement `TryDirectHandoffL0Oltp(std::function<void()>* task)`:
   - Hint check `active_compute < compute_cores`.
   - CAS lowest set bit via `std::countr_zero(mask)` (`seq_cst` on success).
   - Post-claim `seq_cst` re-check of `slow_hints_.stopping` and `slow_hints_.l0_waiting_count > 0` plus `TryAcquireComputeToken(compute_cores)`; write `CANCELLED` (`release`) and return `false` on any failure.
   - Increment `general_running` (`release`), move `*task` into `slot.task`, store `READY` (`release`), and run Dekker check `if (slow_hints_.slow_eligible_count.load(seq_cst) > 0u) { general_cv_.notify_one(); }`.
3. Wire fast-path guard at top of `TrySubmit`: `tier == L0_OLTP && started && !stopping && l0_waiting_count == 0 && (bypass_queue_cap || total_queued < max_queued_tasks)`.
4. Implement `SpinForHandoff(slot_idx, local_reconfig_epoch, out_task)`:
   - Store `SPINNING`, `spinning_mask.fetch_or(bit, seq_cst)`, immediate Dekker post-publish check (`stopping`, `has_slow_work(seq_cst)`, `reconfigure_epoch`), bounded `steady_clock` deadline loop with `kPauseItersPerClockCheck = 32` inner `CpuPause()` iterations, `CANCELLED` handling, and race-free `Withdraw` via `fetch_and(~bit, seq_cst)` draining `READY` if bit was claimed.
5. Update `GeneralWorkerLoop`:
   - Maintain `bool spun_this_idle_cycle = true;` (reset to `false` whenever any task executes).
   - Fast-Finish path after executing `L0_OLTP` without demotion (`finish_tier == L0_OLTP`, `stay_permanent`, `slot_idx < kMaxHandoffSlots`, `spin_before_park_us > 0`, `!stopping`, `reconfigure_epoch` match, `slow_tier_runnable_count == 0`, `yielded_total == 0`, `exited_workers_pending == 0`): decrement `general_running` (`release`) and `active_compute` (`seq_cst`), run `seq_cst` Dekker re-checks (`yielded_total`, `slow_tier_runnable_count`, `stopping`, `exited_workers_pending`), and enter `SpinForHandoff()` directly without locking `mu_`.
   - Slow-path `!pred()` single-shot spin entry when `stay_permanent && slot_idx < kMaxHandoffSlots && !spun_this_idle_cycle && spin_before_park_us > 0`.
6. Update `PlanGeneralWakeOrSpawnLocked` and `RunParallel`:
   - Read `spinners = std::popcount(handoff_hot_.spinning_mask.load(seq_cst))`.
   - Suppress `general_cv_.notify_one()` / `notify_all()` and increment `wakeup_suppressions_` whenever `sleeping_general_workers_ > 0u && eligible <= spinners`.

- [ ] **Step 4: Run default, ASan+UBSan, TSan, server tests, and layer check**

Run:
- `cmake --build build --target rocksql_common_tests rocksql_server_tests -j8`
- `./build/tests/unit/rocksql_common_tests --gtest_filter="CooperativeSchedulerTest.*"`
- `./build/tests/unit/rocksql_server_tests --gtest_filter="AsioServerTest.*"`
- `cmake --build build-asan --target rocksql_common_tests rocksql_server_tests -j8 && ctest --preset asan-ubsan -R "^(CooperativeSchedulerTest|AsioServerTest)\."`
- `cmake --build build-tsan --target rocksql_common_tests -j8 && ./build-tsan/tests/unit/rocksql_common_tests --gtest_filter="CooperativeSchedulerTest.*"`
- `python3 -B scripts/check_layer_deps.py`
Expected: 100% PASS, 0 compiler warnings, 0 SCCs, 0 sanitizer errors.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/common/cooperative_scheduler.hpp src/common/cooperative_scheduler.cpp tests/unit/cooperative_scheduler_test.cpp
git commit -m "perf(scheduler): add lock-free L0_OLTP direct handoff and spinner-aware adaptive spin-park"
```

---

### Task 3: End-to-End Integration Verification, `-O3` OLTP & Wire Benchmarks, Profiling, Whole-Branch Review & Docs Sync

**Files:**
- Modify: `docs/htap-governance-and-scheduling.md`
- Modify: `docs/superpowers/specs/2026-12-10-cooperative-scheduler-handoff-design.md` (status -> `Implemented`)
- Save: `benchmarks/baselines/opt-scheduler-handoff.json`

- [ ] **Step 1: Run HTAP & Scheduler Integration Tests**

Run:
- `cmake --build build --target htap_isolation_integration_test htap_p99_isolation_test pg_stat_activity_scheduler_stats_test -j8`
- `ctest --test-dir build --output-on-failure -R "htap_isolation_integration_test|htap_p99_isolation_test|pg_stat_activity_scheduler_stats_test"`
Expected: 100% PASS (verifying 20-column `pg_catalog.rocksql_scheduler_stats` and HTAP P99 isolation).

- [ ] **Step 2: Build `build-bench` and run `-O3` OLTP & Wire Benchmarks + CPU Profiles**

Run:
- `cmake --build build-bench --target rocksql_benchmarks -j8`
- `python3 benchmarks/bench.py run --layer macro --scale quick --filter 'oltp/' --compare benchmarks/baselines/opt-auto-workmem.json --save opt-scheduler-oltp` (or combined save `opt-scheduler-handoff`)
- `python3 benchmarks/bench.py run --layer wire --scale quick --filter 'pgbench_pk_select|pgbench_oltp_rw_uds_c16|pgbench_oltp_rw_async_c16' --compare benchmarks/baselines/opt-wire-multireactor.json`
- `python3 benchmarks/bench.py profile macro 'oltp/pk_point_select_8t' --scale quick --duration 3`
- `python3 benchmarks/bench.py profile wire 'pgbench_pk_select_prepared_c16' --scale quick --duration 3`
Expected: Substantial `oltp/pk_point_select_8t` scaling jump & Wire QPS improvement, 0 regressions, `__psynch_cvsignal` / `mu_` eliminated from hot profiles.

- [ ] **Step 3: Whole-Branch Final Review (on `pro`)**

Generate full diff from base commit to HEAD and dispatch fresh `research` reviewer on `pro` to inspect every concurrency invariant, memory order, and style rule.

- [ ] **Step 4: Sync Documentation & Commit**

Update `docs/htap-governance-and-scheduling.md` with the lock-free `L0_OLTP` direct-handoff architecture, 3-line cache isolation, `spin_before_park_us`, and spinner-aware wake suppression; update spec status to `Implemented (2026-12-10)`; remove SDD workspace; commit:
```bash
git add docs/htap-governance-and-scheduling.md docs/superpowers/specs/2026-12-10-cooperative-scheduler-handoff-design.md
git commit -m "docs(scheduler): sync scheduling documentation for lock-free L0_OLTP direct handoff"
```
