// =============================================================================
// common/scheduler_internal.hpp — Private Thread-Binding State for Scheduler
// =============================================================================
//
// Strictly private to `src/common/{cooperative_scheduler,scheduler_workers}.cpp`
// (enforced by `scripts/check_layer_deps.py` Rules 2d & 2ac). Never included
// by `cooperative_scheduler.hpp`, upper layers, or tests.
//
// Declares the trivial per-OS-thread `WorkerTlsState` struct and its accessor
// (`scheduler_detail::TlsState()`), keeping the single `thread_local` instance
// confined strictly to `cooperative_scheduler.cpp` (zero TLS allowlist growth).
// =============================================================================

#pragma once

#include "common/cooperative_scheduler.hpp"

namespace rocksql::scheduler_detail {

// Per-OS-thread scheduler binding. Kept as a single trivial `thread_local`
// struct so both pool worker threads and off-pool callers (e.g. embedded
// `RunParallel` callers) share one recursion guard with zero dynamic TLS.
struct WorkerTlsState {
  CooperativeScheduler* scheduler = nullptr;
  WorkloadTier current_tier = WorkloadTier::L0_OLTP;
  bool holding_token = false;
  bool is_l0_control_reserved = false;
  bool in_parallel_worker = false;
};

// Returns the calling OS thread's scheduler TLS binding (defined in
// `common/cooperative_scheduler.cpp`).
[[nodiscard]] WorkerTlsState& TlsState() noexcept;

// RAII binder installed at the top of each `CooperativeScheduler` worker loop.
struct ScopedWorkerTlsGuard {
  WorkerTlsState prev{};

  ScopedWorkerTlsGuard(CooperativeScheduler* sched, bool is_control) noexcept
      : prev(TlsState()) {
    WorkerTlsState& tls = TlsState();
    tls.scheduler = sched;
    tls.current_tier = is_control ? WorkloadTier::L0_TXN_CONTROL
                                  : WorkloadTier::L0_OLTP;
    tls.holding_token = false;
    tls.is_l0_control_reserved = is_control;
    tls.in_parallel_worker = false;
  }

  ~ScopedWorkerTlsGuard() noexcept { TlsState() = prev; }

  ScopedWorkerTlsGuard(const ScopedWorkerTlsGuard&) = delete;
  ScopedWorkerTlsGuard& operator=(const ScopedWorkerTlsGuard&) = delete;
};

}  // namespace rocksql::scheduler_detail
