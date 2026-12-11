# RockSQL 4A + 4B Implementation Plan: Cross-Platform Sync WAL Group Commit & Scheduler Handoff

**Date:** 2026-12-11
**Spec:** `docs/superpowers/specs/2026-12-11-oltp-sync-wal-and-scheduler-handoff-design.md`
**Branch:** `main` (local granular conventional commits; do NOT push to `origin`)

---

## Task Breakdown & Commit Boundaries

### Task 1 — 4A: `TxnManager` Stage-2 Lock Decoupling & Cross-Platform Adaptive Sync Coalescing
- **Files:**
  - `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`:
    - Add `#include <chrono>` (`txn_manager.hpp`) and `#include <thread>` (`txn_manager.cpp`).
    - Replace plain `uint64_t synced_ts_` with atomic `synced_ts_`, `wal_sync_cv_`, `wal_sync_in_progress_`, `wal_sync_failed_`, `wal_sync_fail_status_`, `in_flight_dml_commits_`, EMA adaptive coalescing fields (`ema_wal_sync_us_`, `last_synced_wave_txns_`, `last_sync_complete_tp_`, `has_completed_wal_sync_`, `adaptive_stage1_delay_us_`, `adaptive_target_wave_txns_`), and `has_test_hooks_` (updated under `test_hook_mu_` in both hook setters).
    - Decouple `wal_sync_mu_` from `engine_->SyncWAL()`: lock-free fast path (`synced_ts_.load(acquire) >= max_ts`), strict check ordering (`synced_ts_ >= max_ts` -> `wal_sync_failed_` propagating `sync_status = wal_sync_fail_status_` -> `wal_sync_poisoned_fast_` -> `wal_sync_in_progress_` waiting on `wal_sync_cv_` wrapped in `ScopedBlockingWait` + `ScopedWaitEvent("WAL", "WalSyncWait")`), unlock `wal_sync_mu_` across `SyncWAL()` + `InvokeBeforeWalSyncHook()`, and measure `engine_->SyncWAL()` wall time for EWMA.
    - Update `ExecuteLargeTxnChunkedCommit`, `ExecuteBarrierDdlCommit`, and `TryAdvanceIdleWatermarkForGc` with atomic `synced_ts_` stores, `assert(!wal_sync_in_progress_)`, and `wal_sync_mu_ -> publish_mu_` rollback-poison symmetry.
    - Implement EMA-scaled adaptive coalescing (`kAdaptiveMinSyncUs = 300`, `kAdaptiveMaxDelayUs = 200`, `budget_us = min(ema / 16, 200)`): `ScopedInFlightDmlGuard` strictly on non-barrier/non-force_solo DML commits after read-only fast path, Stage-1 early-sealing window + matching `AcquireLeadershipOrWait` wakeup threshold (safe when `max_batch_size == 1`), and Stage-2 straggler grace gated on `unsynced_txns < last_synced_wave_txns_` and `!force_solo`.
  - `tests/unit/txn_mvcc_test.cpp`:
    - Add `TxnMvccTest.DecoupledWalSyncEliminatesConvoyAndPreservesOutOfOrderFailStop` covering lock-free bypass during active `SyncWAL()`, out-of-order Batch 2 failure propagation to Batch 1, `max_batch_size == 1`, and hookless multi-thread coalescing parity.
- **Verification:** `rocksql_storage_txn_tests --gtest_filter='TxnMvccTest.*'`, `rocksql_integration_tests --gtest_filter='GroupCommit*:Mvcc*:Ssi*'`, ASan+UBSan + TSan on `TxnMvccTest.*`, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(txn): decouple WAL sync mutex and add adaptive sync coalescing`

### Task 2 — 4B: `CooperativeScheduler` Cross-Platform Spin Timing, Bounded Spinners, & OLTP-Only Gate
- **Files:**
  - `src/common/cooperative_scheduler.hpp`, `src/common/cooperative_scheduler.cpp`:
    - Unify cross-platform `CpuPause()` (`__asm__ __volatile__("isb" ::: "memory")` on GCC/Clang ARM64, `__isb(_ARM64_BARRIER_SY)` with `<intrin.h>` on MSVC `_M_ARM64`, `_mm_pause()` on x86/x64, `std::this_thread::yield()` fallback; zero `#ifdef __APPLE__`).
    - Implement `SpinTimer` (`CNTVCT_EL0`/`CNTFRQ_EL0` with `> 0` and overflow guard on GCC/Clang ARM64, transparent `steady_clock` fallback on x86_64/other), deferred `Start()` after 16-iter initial fast-poll burst (preserving exact `CANCELLED` return vs `Withdraw` protocol), `kPauseItersPerClockCheck = 64`, and strided `slow_hints_` polling (`kSlowHintCheckStride = 8`) keeping entry/exit Dekker `seq_cst` unchanged.
    - Add `MaxConcurrentSpinners(compute_cores)` (`min(compute_cores, min(max(2, compute_cores/3), 4))`) and `HasSpinnerSlotAvailable()` checked in both Stage 1 (before `lk.unlock()`) and `SpinForHandoff()` entry (before publishing `spinning_mask`).
    - Restrict `spun_this_idle_cycle = (finish_tier != WorkloadTier::L0_OLTP)` in `GeneralWorkerLoop` so `L1`/`L2`/`L0_TXN_CONTROL` and demoted tasks park immediately at 0% CPU.
  - `tests/unit/cooperative_scheduler_test.cpp`:
    - Add `CooperativeSchedulerTest.OlapTasksDoNotSpinAndConcurrentSpinnersAreBounded`.
- **Verification:** `rocksql_storage_txn_tests --gtest_filter='CooperativeSchedulerTest.*'`, `rocksql_server_wire_tests`, `rocksql_integration_tests --gtest_filter='PgStatActivity*'`, ASan+UBSan + TSan on `CooperativeSchedulerTest.*`, 0 warnings, `scripts/check_layer_deps.py`.
- **Commit:** `perf(scheduler): bound handoff spinners, gate OLTP spin, and optimize cross-platform spin timer`

### Task 3 — `-O3` OLTP/OLAP Benchmarks, Profiling, Final Whole-Branch Review, & Docs Sync
- Build `build-bench` (`-O3`, 0 warnings).
- Run `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'oltp/' --compare benchmarks/baselines/opt-scheduler-oltp.json --save opt-oltp-wal-sched`.
- Run `python3 benchmarks/bench.py run --suite macro --scale quick --filter 'olap/' --compare benchmarks/baselines/opt-olap-single-fd-spill.json` (confirm 0 OLAP regressions).
- Profile `oltp/pk_update_sync_wal_8t`, `oltp/pk_point_select_8t`, and `oltp/pk_update_async_wal_8t` (`--duration 2`).
- Run Final Whole-Branch Review (`research`, `pro`) across both implementation commits.
- Sync `docs/transactions-and-concurrency.md`, `docs/htap-governance-and-scheduling.md`, and mark spec `Status: Implemented (2026-12-11)`, commit (`docs(oltp): sync txn and scheduler docs for adaptive WAL sync and handoff`), remove temporary `.superpowers/sdd/` directory.
