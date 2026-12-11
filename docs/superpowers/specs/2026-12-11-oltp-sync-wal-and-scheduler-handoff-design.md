# RockSQL Cross-Platform OLTP Sync WAL Group Commit & CooperativeScheduler Handoff Design (Iteration H / 4A + 4B)

**Date:** 2026-12-11
**Status:** Draft (Builder-Checked — Pending User Approval)
**Scope:**
- **4A (`TxnManager` Stage-2 Lock Decoupling & Cross-Platform Adaptive Sync Coalescing):**
  - `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
  - `tests/unit/txn_mvcc_test.cpp`
- **4B (`CooperativeScheduler` Cross-Platform Hardware/Strided Spin Timing, Bounded Spinners, & OLTP-Only Spin Gate):**
  - `src/common/cooperative_scheduler.hpp`, `src/common/cooperative_scheduler.cpp`
  - `tests/unit/cooperative_scheduler_test.cpp`
- **Docs:** `docs/transactions-and-concurrency.md`, `docs/htap-governance-and-scheduling.md`

---

## 1. Intent & Why

Fresh `-O3` CPU profiles across OLTP workloads exposed two orthogonal, cross-platform bottlenecks affecting both Linux (`x86_64` / `ARM64`) and macOS (`ARM64`):

1. **4A — Sync WAL Concurrency Scaling (`oltp/pk_update_sync_wal_1t` 245 ops/s → `8t` only 833–967 ops/s, `3.4×–3.9×`, `p50 = 8.2 ms`, `p99 = 12.8 ms`):**
   - `TxnManager::ExecuteDmlGroupBatch()` already implements a 3-stage pipelined Group Commit, but profiling `pk_update_sync_wal_8t` (`benchmarks/results/profiles/20261211-022852_oltp_pk_update_sync_wal_8t.txt`) proved 3 interlocking defects:
     - **A1 (2-Wave Ping-Pong Phase-Lock):** With default `group_commit_delay_us = 0`, Stage 1 hands off leadership immediately after `WriteBatch(sync=false)` (~50 µs), while `SyncWAL()` takes `F ≈ 4.1 ms` on macOS APFS (or `~1–3 ms` on Linux cloud SSD/EBS). Wave B executes Stage 1 during `SyncWAL #K` and launches `SyncWAL #K+1` ~50 µs before Wave A can complete its next `UPDATE`, mathematically capping 8 threads at `N/2 = 4.0×` (`p50 = 2×F`, avg batch size only `1.85 txns`) and causing 4× concurrent `write()` vs `fsync` contention.
     - **A2 (`wal_sync_mu_` Held Across `SyncWAL()` + Non-FIFO Mutex Convoy):** `synced_ts_` is a plain `uint64_t` guarded by `wal_sync_mu_`, which stays locked for the entire `engine_->SyncWAL()` syscall. Under non-FIFO mutex barging (both macOS `_pthread_mutex_firstfit` and glibc NPTL `pthread_mutex_t`), a newly arriving unsynced Leader routinely barges ahead of already-synced Leaders when `wal_sync_mu_` releases, trapping already-durable batches for an extra full fsync (`p95/p99 = 3×F ≈ 12.8 ms`) and causing Stage 3 `publish_cv_` head-of-line stalls. Wait time on `wal_sync_mu_.lock()` (`2,133` samples) is **3.3× larger** than `SyncWAL()` itself (`649` samples).
     - **A3 (Missing `ScopedBlockingWait` on `wal_sync_mu_`):** Waiting Stage-2 Leaders (`~3.2` threads) block in `__psynch_mutexwait` without releasing `CooperativeScheduler` compute tokens, risking compute-core saturation under concurrent durable writes.

2. **4B — `CooperativeScheduler::SpinForHandoff` CPU Burn (30.5% active CPU on `pk_point_select_8t`, 29.1% on `pk_update_async_wal_8t`, 45.5% on UDS `pgbench_pk_select_uds_c16`):**
   - Four cross-platform defects in `src/common/cooperative_scheduler.cpp`:
     - **B1 (Unconditional Entry Clock + Over-Frequent Sampling):** Calls `steady_clock::now()` before polling `slot.state` even once and re-samples every `kPauseItersPerClockCheck = 32` pauses (~0.4 µs on Apple Silicon, ~0.2–0.5 µs on Linux `x86_64`, and **~10 ns on Linux ARM64** because `yield` is a 1-cycle NOP on Neoverse!). Accounts for 48%–77% of all OLTP clock calls.
     - **B2 (Unbounded Spinner Fanout):** `TryDirectHandoffL0Oltp` packs onto the lowest set bit (`countr_zero`), yet `SpinForHandoff` places zero cap on simultaneous spinners. Idle higher-index cores (6 excess cores on a 14-core host, or 56+ cores on a 64-core Linux server) burn full `40 µs` spins without receiving work and then contend on `mu_` to park.
     - **B3 (OLAP / Non-OLTP Spin Leak):** `GeneralWorkerLoop:2152` resets `spun_this_idle_cycle = false` for all tiers, causing `L1_INTERACTIVE` / `L2_OLAP` parallel workers to spin `40 µs` after every stage even with zero `L0_OLTP` traffic.
     - **B4 (Tight-Loop `slow_hints_` Polling):** Every pause iteration loads 4 fields from `slow_hints_`/`cold_config_`, generating cross-core cache-line traffic whenever slow-path enqueues refresh `slow_hints_`.

---

## 2. Goals & Non-Goals

### Goals
- **4A:**
  - Eliminate `wal_sync_mu_` convoy (`p95/p99` drops from `3×F` to `~1.1–1.3×F`) and compute-token starvation (`ScopedBlockingWait` around Stage-2 waits).
  - Break 2-wave ping-pong via **cross-platform EMA-scaled adaptive coalescing** (zero added delay on `1t`, zero added delay on fast Linux NVMe with `F < 300 µs`, zero delay on `sync_wal = false`, zero delay when `max_batch_size < 2`, and zero change to explicit `group_commit_delay_us > 0` behavior).
  - Target `oltp/pk_update_sync_wal_8t`: `~833–967 ops/s` → `~1,550–1,850 ops/s` (`~6.5×–7.5×` scaling), `p50` `8.2 ms` → `~4.3–4.7 ms`, `1t` unchanged.
- **4B:**
  - Remove `#ifdef __APPLE__` from `CpuPause()`; deliver optimal, `-Wpedantic`-clean behavior across **Linux `x86_64`, Linux `ARM64`, macOS `ARM64`, and MSVC `ARM64`**.
  - Cut `SpinForHandoff` + clock sampling CPU overhead sharply while keeping `direct_handoffs`, `wakeup_suppressions`, OLTP throughput/p99, and pure-OLAP latency clean or improved.
  - Preserve 100% of Dekker `seq_cst` liveness invariants, fail-stop WAL poisoning semantics, MVCC/SSI/ChangeStream ordering, and all existing unit/integration tests.

### Non-Goals
- Changing RocksDB `use_fsync` / `F_FULLFSYNC` durability guarantees or disabling `synchronous_commit` durability semantics.
- Adding fragile `x86_64` `rdtsc` frequency calibration (fast-poll-before-clock + widened stride already makes Linux `x86_64` vDSO `clock_gettime` `< 0.5%`).
- Changing `DbConfig::group_commit_delay_us` default (`0`) or `CooperativeSchedulerConfig::spin_before_park_us` default (`40`).

---

## 3. Detailed Architecture

### Part 4A — `TxnManager` Stage-2 Lock Decoupling & Adaptive Coalescing (`src/txn/txn_manager.{hpp,cpp}`)

#### 3.1 Lock Hierarchy, Headers, & State Changes (`src/txn/txn_manager.hpp`)
- Add `#include <chrono>` to `src/txn/txn_manager.hpp` and `#include <thread>` to `src/txn/txn_manager.cpp`.
- Preserve the exact total lock hierarchy:
  `commit_queue_mu_ -> [Stage 1 Leader Role] -> wal_sync_mu_ -> publish_mu_ -> leaves`.
- Update Stage-2 coordination fields (replacing plain `uint64_t synced_ts_ = 0`):
```cpp
// Active DML write-commit concurrency counter (incremented via RAII strictly
// for non-barrier, non-force_solo DML commits after the read-only/empty fast
// path). Ignores read-only transactions so concurrent SELECTs never trigger
// adaptive coalescing for a single writer.
std::atomic<uint32_t> in_flight_dml_commits_{0};

std::mutex wal_sync_mu_;
std::condition_variable wal_sync_cv_;
std::atomic<uint64_t> synced_ts_{0};
bool wal_sync_in_progress_ = false;
bool wal_sync_failed_ = false;
Status wal_sync_fail_status_ = Status::Ok();

// Adaptive sync coalescing telemetry (guarded by `wal_sync_mu_`; atomic
// mirrors read lock-free by Stage 1 / `AcquireLeadershipOrWait`):
uint64_t ema_wal_sync_us_ = 0;          // EWMA of `engine_->SyncWAL()` wall time
uint64_t last_synced_wave_txns_ = 0;    // txns covered by last completed sync
std::chrono::steady_clock::time_point last_sync_complete_tp_{};
bool has_completed_wal_sync_ = false;
std::atomic<uint64_t> adaptive_stage1_delay_us_{0};
std::atomic<uint64_t> adaptive_target_wave_txns_{1};

// Lock-free mirror of `(before_write_batch_hook_ || before_wal_sync_hook_)`,
// updated under `test_hook_mu_` in both setters so deterministic unit-test
// hooks bypass adaptive sleep windows.
std::atomic<bool> has_test_hooks_{false};
```

#### 3.2 Stage-2 Decoupled `SyncWAL()`, Fail-Stop Error Propagation, & Wait Protocol (`src/txn/txn_manager.cpp`)
In `ExecuteDmlGroupBatch()` Stage 2 (`if (sync_wal_ && !wal_sync_poisoned_fast_.load(std::memory_order_acquire))`):

1. **Lock-free fast path (0 mutex contention for already-durable batches):**
   ```cpp
   if (synced_ts_.load(std::memory_order_acquire) >= max_ts) {
     stat_coalesced_wal_syncs_.fetch_add(1, std::memory_order_relaxed);
   }
   ```
   *Correctness:* `synced_ts_` is only advanced with `release` **after** `engine_->SyncWAL()` returns `Status::Ok()`, and never advances after any failure. Observing `synced_ts_ >= max_ts` proves `max_ts` is durably on disk.

2. **Mutex-decoupled `SyncWAL()` loop (NEVER holds `wal_sync_mu_` during `SyncWAL()`):**
   Acquire `std::unique_lock<std::mutex> sync_lock(wal_sync_mu_);` and loop with checks in this **exact order**:
   1. `if (synced_ts_.load(std::memory_order_acquire) >= max_ts)`:
      `stat_coalesced_wal_syncs_.fetch_add(1, std::memory_order_relaxed); break;`
      *(Consistent with the lock-free fast path: already durable even if a later batch subsequently failed.)*
   2. `if (wal_sync_failed_)`:
      **`sync_status = wal_sync_fail_status_; break;`**
      *(CRITICAL for out-of-order Stage 2 failure safety: if Batch 2 (`first_ts=3`) failed `SyncWAL()` first and is blocked in Stage 3 waiting for `next_publish_ts_ == 3`, Batch 1 (`first_ts=2`) MUST inherit `sync_status = wal_sync_fail_status_` so Batch 1 enters Stage 3 with `!sync_status.ok()`, immediately poisons `publish_mu_`, and NEVER publishes unsynced writes!)*
   3. `if (wal_sync_poisoned_fast_.load(std::memory_order_acquire))`:
      `break;` *(Safe: `wal_sync_poisoned_fast_` is only published after `wal_sync_poisoned_ = true` under `publish_mu_`.)*
   4. `if (wal_sync_in_progress_)`:
      Unlock `sync_lock`, enter `ScopedWaitEvent(leader_req->activity, "WAL", "WalSyncWait")` + `ScopedBlockingWait`, relock `sync_lock`, wait on `wal_sync_cv_` until:
      `!wal_sync_in_progress_ || synced_ts_.load(std::memory_order_acquire) >= max_ts || wal_sync_failed_ || wal_sync_poisoned_fast_.load(std::memory_order_acquire)`,
      unlock before destroying `ScopedBlockingWait`, then relock and re-check the loop.
   5. `else` (`!wal_sync_in_progress_`):
      - Claim `wal_sync_in_progress_ = true;`.
      - Compute optional `stage2_grace_us` (Section 3.3 below) while holding `wal_sync_mu_`.
      - **Unlock `sync_lock` BEFORE any grace sleep, test hook, or `engine_->SyncWAL()`!**
      - Inside `ScopedWaitEvent(leader_req->activity, "WAL", "WalSync")` + `ScopedBlockingWait`:
        - If `stage2_grace_us > 0`, sleep until `grace_deadline` (`std::this_thread::sleep_until(grace_deadline)`) with zero mutexes held (`stage2_grace_us <= 200 µs`).
        - Call `sync_status = InvokeBeforeWalSyncHook(max_ts);`.
        - If `sync_status.ok()`:
          - Snapshot `const uint64_t target_sync_ts = written_to_wal_ts_.load(std::memory_order_acquire);`.
          - Measure `engine_->SyncWAL()` wall time strictly around `engine_->SyncWAL()` (excluding hook time):
            `const auto sync_start = std::chrono::steady_clock::now();`
            `sync_status = engine_->SyncWAL();`
            `const uint64_t sync_elapsed_us = ...;`
      - Relock `sync_lock`:
        - `wal_sync_in_progress_ = false;`
        - If `sync_status.ok()`:
          - `const uint64_t prev_synced = synced_ts_.load(std::memory_order_relaxed);`
          - `const uint64_t new_synced = std::max(prev_synced, target_sync_ts);`
          - `synced_ts_.store(new_synced, std::memory_order_release);`
          - `ema_wal_sync_us_ = has_completed_wal_sync_ ? ((ema_wal_sync_us_ * 3u + sync_elapsed_us) / 4u) : sync_elapsed_us;`
          - `last_synced_wave_txns_ = (new_synced > prev_synced) ? (new_synced - prev_synced) : 0u;`
          - `last_sync_complete_tp_ = std::chrono::steady_clock::now();`
          - `has_completed_wal_sync_ = true;`
          - Update `adaptive_stage1_delay_us_` and `adaptive_target_wave_txns_` (Section 3.3).
        - Else:
          - If `!wal_sync_failed_`: `wal_sync_failed_ = true; wal_sync_fail_status_ = sync_status;`
          - `adaptive_stage1_delay_us_.store(0u, std::memory_order_release);`
        - `wal_sync_cv_.notify_all();`
        - Unlock `sync_lock`; increment `stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);`
        - Break.

3. **All other `synced_ts_` / `wal_sync_mu_` sites (`src/txn/txn_manager.cpp`):**
   - Recovery init (`L313`): `synced_ts_.store(recovered_ts, std::memory_order_release);`.
   - `ExecuteLargeTxnChunkedCommit`, `ExecuteBarrierDdlCommit`, `TryAdvanceIdleWatermarkForGc`: all execute with zero in-flight Stage-2 DML batches (`next_publish_ts_ - 1 == target_ts` or `!active_leader_ && ActiveTxnCount() == 0`); under `wal_sync_mu_`, add `assert(!wal_sync_in_progress_);` and update `synced_ts_` via atomic `store(std::max(synced_ts_.load(relaxed), ts), release)`.
   - In `ExecuteLargeTxnChunkedCommit` and `ExecuteBarrierDdlCommit` rollback-failure poisoning paths, acquire `wal_sync_mu_` **before** `publish_mu_` (strictly obeying `wal_sync_mu_ -> publish_mu_`), set `wal_sync_failed_ = true; wal_sync_fail_status_ = rb_st; wal_sync_cv_.notify_all();`, then poison `publish_mu_`.

#### 3.3 Cross-Platform EMA-Scaled Adaptive Coalescing (Breaking 2-Wave Ping-Pong)
Active **strictly** when `sync_wal_ == true && group_commit_config_.delay_us == 0 && group_commit_config_.max_batch_size >= 2 && !leader_req->force_solo && !has_test_hooks_.load(std::memory_order_acquire)`:

- **Constants:**
  - `kAdaptiveMinSyncUs = 300`: Below `300 µs` (e.g., local Linux NVMe `fdatasync` at 100–250 µs), adaptive coalescing is **disabled (`0 µs`)** so fast disks suffer zero added latency.
  - `kAdaptiveMaxDelayUs = 200`: Hard upper bound (`200 µs` ≈ 4.9% of a 4.1 ms APFS `F_FULLFSYNC`, ~10% of a 2 ms cloud EBS fsync).
  - Budget formula when `ema_wal_sync_us_ >= kAdaptiveMinSyncUs`:
    `const uint64_t budget_us = std::min(ema_wal_sync_us_ / 16u, kAdaptiveMaxDelayUs);`
- **Concurrency Gate (zero penalty on `1t`, read-heavy + 1 writer, or `max_batch_size == 1`):**
  - In `TxnManager::Commit()`, place a small RAII `ScopedInFlightDmlGuard` (`in_flight_dml_commits_.fetch_add(1, relaxed)` / `fetch_sub(1, relaxed)`) **strictly after** the read-only/empty-write fast path and gated on `!has_ddl && !req.force_solo` (right before `AcquireLeadershipOrWait(&req)`).
  - After each completed `SyncWAL()` under `wal_sync_mu_`:
    - `const bool multi_writer = (last_synced_wave_txns_ >= 2u) || (in_flight_dml_commits_.load(std::memory_order_relaxed) >= 2u);`
    - `const bool enable_adaptive = (group_commit_config_.max_batch_size >= 2u) && multi_writer && (ema_wal_sync_us_ >= kAdaptiveMinSyncUs);`
    - `adaptive_stage1_delay_us_.store(enable_adaptive ? budget_us : 0u, std::memory_order_release);`
    - `const uint64_t target_wave = std::min<uint64_t>(std::max<uint64_t>(last_synced_wave_txns_, uint64_t{2}), uint64_t{group_commit_config_.max_batch_size});` *(Safe even when `max_batch_size == 1` — zero `std::clamp` UB!)*
    - `adaptive_target_wave_txns_.store(target_wave, std::memory_order_release);`
  - **Self-disarming:** When concurrent writers drop back to `1`, `last_synced_wave_txns_ == 1` and `in_flight_dml_commits_ <= 1` → `adaptive_stage1_delay_us_` immediately resets to `0`.
- **Stage 1 Early-Sealing Coalesce Window & `AcquireLeadershipOrWait` Wakeup (`txn_manager.cpp:534, 1179`):**
  - When `group_commit_config_.delay_us > 0`: preserve **exact** existing explicit `delay_us` behavior and `max_batch_size` wakeup threshold.
  - Else if `sync_wal_ && group_commit_config_.max_batch_size >= 2 && !has_test_hooks_.load(acquire)`:
    - Read `eff_delay_us = adaptive_stage1_delay_us_.load(acquire)` and `target_wave = std::min<uint64_t>(group_commit_config_.max_batch_size, adaptive_target_wave_txns_.load(acquire))`.
    - If `eff_delay_us > 0`: wait on `leader_wait_cv_.wait_until(q_lock, deadline, ready_to_seal)` where `ready_to_seal` seals early as soon as `queued_dml_count_ + 1 >= target_wave` (or `max_batch_size`, `max_batch_bytes`, barrier, or `force_solo`).
    - In `AcquireLeadershipOrWait()` (`L534-539`), compute the exact matching `seal_size_threshold` (using `adaptive_target_wave_txns_` **only** when `sync_wal_ && group_commit_config_.delay_us == 0 && !has_test_hooks_ && adaptive_stage1_delay_us_ > 0`, otherwise `max_batch_size`) and call `leader_wait_cv_.notify_one()` once `queued_dml_count_ + 1 >= seal_size_threshold`.
- **Stage 2 Straggler Anti-Ping-Pong Grace (Zero Waste on Steady-State Full Waves):**
  - Under `wal_sync_mu_`, after claiming `wal_sync_in_progress_ = true`:
    - `const uint64_t cur_written = written_to_wal_ts_.load(std::memory_order_acquire);`
    - `const uint64_t cur_synced = synced_ts_.load(std::memory_order_relaxed);`
    - `const uint64_t unsynced_txns = (cur_written > cur_synced) ? (cur_written - cur_synced) : 0u;`
  - Only arm `stage2_grace_us` when **all** hold:
    `!leader_req->force_solo && group_commit_config_.delay_us == 0 && group_commit_config_.max_batch_size >= 2 && has_completed_wal_sync_ && last_synced_wave_txns_ >= 2u && unsynced_txns < last_synced_wave_txns_ && ema_wal_sync_us_ >= kAdaptiveMinSyncUs && !has_test_hooks_.load(std::memory_order_acquire)`.
  - Compute `since_last_sync_us = now - last_sync_complete_tp_`; if `since_last_sync_us < budget_us`, `stage2_grace_us = budget_us - since_last_sync_us`.
  - **Result:** On steady-state full waves (Stage 1 already batched all 8 txns so `unsynced_txns == 8 >= last_synced_wave_txns_`), Stage 2 adds **0 µs** extra sleep! Only if a straggler enters Stage 2 with a partial wave right after `SyncWAL #K` woke the main wave does it pause `<= 200 µs` to absorb the woken wave into ONE `SyncWAL #K+1`.
- **Hook Bypass Guard:** Inside both `SetBeforeWriteBatchHookForTest` and `SetBeforeWalSyncHookForTest` (under `test_hook_mu_`), update:
  `has_test_hooks_.store(static_cast<bool>(before_write_batch_hook_) || static_cast<bool>(before_wal_sync_hook_), std::memory_order_release);`.

---

### Part 4B — `CooperativeScheduler` Cross-Platform Handoff & Bounded Spinning (`src/common/cooperative_scheduler.{hpp,cpp}`)

#### 3.4 Unified Cross-Platform `CpuPause()` & `SpinTimer` (`src/common/cooperative_scheduler.cpp`)
1. **Strict `-Wpedantic` & MSVC-Safe Cross-Platform `CpuPause()` (zero `#ifdef __APPLE__`):**
   ```cpp
   inline void CpuPause() noexcept {
   #if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
     __asm__ __volatile__("isb" ::: "memory");
   #elif defined(_M_ARM64)
     __isb(_ARM64_BARRIER_SY);
   #elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
       defined(_M_IX86)
     _mm_pause();
   #else
     std::this_thread::yield();
   #endif
   }
   ```
   *(Include `<intrin.h>` under `#if defined(_M_ARM64)`.)*
   *Why:* On both Apple Silicon and Linux ARM64 servers (Neoverse N1/N2/V1/V2, Ampere), `yield` is a 1-cycle NOP (~0.3 ns) while `isb` provides a ~10–25 cycle (~5–15 ns) pause cleanly across GCC, Clang, and MSVC.

2. **Cross-Platform `SpinTimer` (Zero `#ifdef __APPLE__`, Zero `rdtsc` Calibration, Safe Lazy Init):**
   - Encapsulate spin deadline tracking in a small stack-local `SpinTimer(uint32_t spin_us)` struct with idempotent `void Start() noexcept` and `bool Expired() const noexcept`:
     - Under `#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))` (covers **both Linux ARM64 and macOS ARM64**):
       - Cache `ReadCntFrqHz()` once via function-local `static const uint64_t`: `__asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(freq))`.
       - Guard against both `0` and arithmetic overflow: `use_hw_counter = (freq > 0u) && (freq <= (std::numeric_limits<uint64_t>::max() - 999'999ULL) / kMaxSpinBeforeParkUs)`.
       - When `use_hw_counter`: `Start()` records `start_ticks_ = ReadCntVct()` (`__asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(val))`, ~1 ns) and precomputes `budget_ticks_ = (uint64_t{spin_us} * freq + 999'999ULL) / 1'000'000ULL`; `Expired()` returns `(ReadCntVct() - start_ticks_) >= budget_ticks_` (wrap-safe unsigned subtraction).
       - Otherwise transparently falls back to `std::chrono::steady_clock`.
     - On `x86_64` and all other architectures:
       - Uses `std::chrono::steady_clock::now()`.
   - **Deferred Clock Start + Balanced Cross-Platform Cadence (benefits ALL platforms including Linux `x86_64`):**
     - After `publish_and_dekker_check()` succeeds, run a short **initial fast-poll burst** (`kInitialFastPollIters = 16` iterations, ~150–300 ns) polling `slot.state` every iteration and checking `slow_hints_` at `(iter & 7u) == 7u`, **without calling `timer.Start()`**! Immediate handoffs execute **0 clock reads** on every OS/architecture!
     - If `st == HandoffSlotState::CANCELLED` occurs during the initial fast-poll burst, call `timer.Start()` (idempotent) before checking `timer.Expired()`, and strictly preserve the existing `CANCELLED` control flow (`return HandoffResult::FALLBACK_TO_SLOW_PATH` when giving up after resetting `slot.state = IDLE` — NEVER breaking into `Withdraw` when the producer already cleared `bit` — and `withdraw = true; break;` only if `publish_and_dekker_check()` re-published `bit` and returned `false`!).
     - After the initial fast-poll burst finishes without a handoff, call `timer.Start()` and run the timed spin loop checking `timer.Expired()` every `kPauseItersPerClockCheck = 64` iterations (~0.8 µs on ARM64 at ~1 ns per check = ~0.1% overhead; ~1–3 µs on Linux `x86_64` vDSO = ~13–25 calls per 40 µs spin with tight deadline accuracy across Intel/AMD CPUs).

#### 3.5 Bounded Concurrent Spinners (Cross-Platform High-Core-Count Scaling)
- Define helper:
  ```cpp
  // Cap simultaneous spinning workers so idle excess cores on 14..128-core hosts
  // park cleanly instead of burning full `spin_before_park_us` loops while
  // `TryDirectHandoffL0Oltp` packs handoffs onto the lowest spinning slots.
  inline uint32_t MaxConcurrentSpinners(uint32_t compute_cores) noexcept {
    constexpr uint32_t kMaxSpinnersCap = 4u;
    const uint32_t scaled = std::max(2u, compute_cores / 3u);
    return std::min(compute_cores, std::min(scaled, kMaxSpinnersCap));
  }
  ```
  - Examples: `compute_cores = 1 -> 1`, `2..8 -> 2`, `9..11 -> 3`, `12..128 -> 4`.
- Helper `bool HasSpinnerSlotAvailable() const noexcept`:
  ```cpp
  const uint32_t compute_limit =
      cold_config_.compute_cores.load(std::memory_order_acquire);
  const uint32_t max_spinners = MaxConcurrentSpinners(compute_limit);
  const uint64_t cur_mask =
      handoff_hot_.spinning_mask.load(std::memory_order_relaxed);
  return static_cast<uint32_t>(std::popcount(cur_mask)) < max_spinners;
  ```
- **Two clean check sites:**
  1. In `GeneralWorkerLoop` Stage 1 (`cooperative_scheduler.cpp:2054`), check `HasSpinnerSlotAvailable()` **before** `lk.unlock()` so capped workers park directly on `general_cv_.wait(lk, pred)` with zero wasted `mu_` unlock/relock round-trip.
  2. At the top of `SpinForHandoff()` (for Fast-Finish callers, strictly before publishing `bit` in `spinning_mask`), return `HandoffResult::FALLBACK_TO_SLOW_PATH` immediately if `!HasSpinnerSlotAvailable()`.
- **Dekker Liveness Proof:** A worker rejected by `HasSpinnerSlotAvailable()` never sets its bit in `spinning_mask`, falls straight through to `lk.lock()` → re-checks `pred()` under `mu_` before sleeping on `general_cv_`, so zero lost wakeups are possible. Two workers racing at `popcount == max_spinners - 1` is benign (soft cap avoids extra CAS traffic).

#### 3.6 OLTP-Only Spin Gate (`GeneralWorkerLoop`)
- In `CooperativeScheduler::GeneralWorkerLoop` (`src/common/cooperative_scheduler.cpp:2151-2205`):
  - Remove the unconditional `spun_this_idle_cycle = false;` before `local_task()` at `L2152`.
  - After `try { ... } catch (...) {}` (`L2165`, reading `const WorkloadTier finish_tier = g_tls_state.current_tier;`), set:
    `spun_this_idle_cycle = (finish_tier != WorkloadTier::L0_OLTP);`
  - Result: `L0_OLTP` tasks arm the 1-shot spin (`can_fast_finish` sets `spun_this_idle_cycle = true` right before calling `SpinForHandoff`, or Stage 1 spins once if `can_fast_finish` fell through); `L1_INTERACTIVE`, `L2_OLAP`, `L0_TXN_CONTROL`, and demoted long-running tasks leave `spun_this_idle_cycle = true` and park immediately at **0% CPU** once their parallel stage drains.

#### 3.7 Strided `slow_hints_` Polling Inside `SpinForHandoff`
- Keep `publish_and_dekker_check()` (`seq_cst` store to `spinning_mask` strictly before `seq_cst` loads of `stopping`, `has_slow_work`, `reconfigure_epoch`) and the `CANCELLED` / withdraw `seq_cst` protocols **100% unchanged**.
- Inside both the 16-iter initial fast-poll loop and the 64-iter timed spin loop:
  - Poll `slot.state.load(std::memory_order_acquire)` on **every** iteration (sub-15 ns handoff latency).
  - Poll `slow_hints_.stopping`, `has_slow_work(relaxed)`, and `cold_config_.reconfigure_epoch` every `kSlowHintCheckStride = 8` iterations (`(iter & 7u) == 7u`, ~80–120 ns withdrawal latency — 8× less cross-core cache-line traffic).

---

## 4. Verification Plan

1. **Unit Tests (`tests/unit/txn_mvcc_test.cpp` & `tests/unit/cooperative_scheduler_test.cpp`):**
   - **4A tests:**
     - Verify existing `TxnMvccTest.PipelinedThreeStageCommitOverlapsAndCoalescesSyncWal` and all fail-stop WAL poisoning / SSI / ChangeStream / DDL barrier tests pass unchanged.
     - Add `TxnMvccTest.DecoupledWalSyncEliminatesConvoyAndPreservesOutOfOrderFailStop`: verifies (a) already-synced batches bypass `wal_sync_mu_` lock-free while a subsequent `SyncWAL()` is paused inside `BeforeWalSyncHook` (proving `wal_sync_mu_` is NOT held across `SyncWAL()`), (b) out-of-order Stage-2 failure (Batch 2 fails `SyncWAL()` ahead of Batch 1) propagates `wal_sync_fail_status_` to Batch 1 so Batch 1 never publishes unsynced writes and neither hangs nor issues a redundant `SyncWAL()`, and (c) hookless multi-thread `sync_wal=true` stress achieves strong coalescing (`wal_sync_calls < total_txns`) with exact `wal_sync_calls + coalesced_wal_syncs == total_batches` and `max_batch_size == 1` edge case safety.
   - **4B tests:**
     - Verify all existing `CooperativeSchedulerTest.*` direct-handoff / wakeup-suppression / reconfigure / stress tests pass unchanged.
     - Add `CooperativeSchedulerTest.OlapTasksDoNotSpinAndConcurrentSpinnersAreBounded`: verifies (a) pure `L2_OLAP` / `L1_INTERACTIVE` tasks do not trigger `SpinForHandoff` (`direct_handoffs == 0`), (b) on high `compute_cores` (e.g., 12 cores), excess idle cores park cleanly instead of all spinning, and (c) `SpinTimer` enforces `spin_before_park_us` bounds accurately.
2. **Sanitizers & Layer Checks:**
   - Default, **ASan+UBSan**, and **TSan** builds (0 warnings under `-Wall -Wextra -Wpedantic`, 0 data races) on `rocksql_storage_txn_tests`, `rocksql_execution_tests`, `rocksql_server_wire_tests`, and key `rocksql_integration_tests` (`GroupCommit*`, `Mvcc*`, `Ssi*`, `PgStatActivity*`).
   - `python3 scripts/check_layer_deps.py` (0 SCCs).
3. **`-O3` OLTP + Wire + OLAP Benchmarks & Profiles:**
   - `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'oltp/' --compare benchmarks/baselines/opt-scheduler-oltp.json --save opt-oltp-wal-sched`
   - `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-single-fd-spill.json` (verify 0 OLAP regressions)
   - `python3 benchmarks/bench.py profile macro 'oltp/pk_update_sync_wal_8t' --scale quick --duration 2`
   - `python3 benchmarks/bench.py profile macro 'oltp/pk_point_select_8t' --scale quick --duration 2`
   - `python3 benchmarks/bench.py profile macro 'oltp/pk_update_async_wal_8t' --scale quick --duration 2`
   - Confirm `pk_update_sync_wal_8t` scaling jumps sharply (`~6.5×–7.5×`), `p50` drops from `~8.2 ms` → `~4.3–4.7 ms`, `1t` has 0 regression, and `SpinForHandoff` + clock sampling CPU collapses across OLTP workloads.
