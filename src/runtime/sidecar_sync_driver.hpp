#pragma once

// =============================================================================
// runtime/sidecar_sync_driver.hpp — Shared Sidecar Sync & Task Drain Driver
// =============================================================================
//
// Encapsulates the cooperative background-task concurrency primitives shared
// across RockSQL's asynchronous sidecar managers (`ColumnarManager`,
// `VectorIndexManager`, and `TextIndexManager`):
//
//   1. Lossless coalesced `WakeSync()` using a total-order (`seq_cst`) Dekker
//      handshake (`sync_requested_` + `sync_scheduled_`) on `L1_INTERACTIVE`,
//      with zero heap allocations when a sync pass is already scheduled.
//   2. Coalesced `ScheduleCompactionIfIdle()` scheduling on `L2_OLAP`
//      (`compaction_scheduled_`), guaranteeing at most one background compaction
//      pass in flight per sidecar manager.
//   3. Ad-hoc tracked background task submission (`TrySubmitBackgroundTask()`)
//      for subsystem-specific work such as single-flight cold-index reload.
//   4. Deterministic, idempotent `StopAndDrain()` shutdown barrier serializing
//      `stopped_ = true` under `task_mu_` and waiting until every in-flight
//      sync, compaction, and reload task finishes cleanly.
//
// Layer Boundary Invariant:
//   Lives strictly inside `src/runtime/` (`rocksql_common`): depends ONLY on
//   `runtime/cooperative_scheduler.hpp` and standard C++20 headers (zero
//   `storage/`, `txn/`, `catalog/`, or domain-sidecar includes).
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>

#include "runtime/cooperative_scheduler.hpp"

namespace rocksql {

class SidecarSyncDriver {
 public:
  // Constructs a cooperative driver bound to `scheduler` (may be `nullptr` in
  // synchronous unit-test setups). `sync_fn` and `compact_fn` are stored once
  // at construction so coalesced `WakeSync()` calls on the OLTP commit path
  // perform zero heap allocations.
  SidecarSyncDriver(CooperativeScheduler* scheduler, uint64_t sync_fair_key,
                    uint64_t compaction_fair_key, std::function<void()> sync_fn,
                    std::function<void(uint64_t)> compact_fn) noexcept;

  // Drains any remaining background tasks before destruction.
  ~SidecarSyncDriver() noexcept;

  SidecarSyncDriver(const SidecarSyncDriver&) = delete;
  SidecarSyncDriver& operator=(const SidecarSyncDriver&) = delete;
  SidecarSyncDriver(SidecarSyncDriver&&) = delete;
  SidecarSyncDriver& operator=(SidecarSyncDriver&&) = delete;

  // Coalesced, non-blocking wake-up scheduling a cooperative `L1_INTERACTIVE`
  // sync loop (`sync_fn_`). Zero-overhead no-op when `!has_active_work` or the
  // driver is stopped. Uses total-order `seq_cst` Dekker ordering so a wake
  // arriving concurrently with `RunSyncLoop()` exit is never lost.
  void WakeSync(bool has_active_work) noexcept;

  // Schedules at most one coalesced `L2_OLAP` compaction task invoking
  // `compact_fn_(safe_gc_ts)`. Returns `true` iff a new task was accepted by
  // `CooperativeScheduler` (returns `false` if already scheduled, stopped, or
  // no scheduler is attached).
  bool ScheduleCompactionIfIdle(uint64_t safe_gc_ts) noexcept;

  // Submits an ad-hoc background task (e.g., cold-index reload) tracked under
  // the same `in_flight_tasks_` shutdown barrier as sync and compaction.
  // Returns `false` if stopped, no scheduler is attached, or submission was
  // rejected.
  [[nodiscard]] bool TrySubmitBackgroundTask(
      WorkloadTier tier, std::function<void()> task, uint64_t fair_key,
      bool bypass_queue_cap = true) noexcept;

  // Marks the driver stopped under `task_mu_` so no new background tasks can
  // start, then blocks on `task_cv_` until all in-flight tasks complete.
  // Idempotent and safe to call from both `Stop()` and destructors.
  void StopAndDrain() noexcept;

  // Returns `true` once `StopAndDrain()` has initiated shutdown.
  [[nodiscard]] bool IsStopped() const noexcept {
    return stopped_.load(std::memory_order_acquire);
  }

  // Exposes the read-only `stopped_` flag for cooperative cancellation checks
  // passed down into batch-apply loops (e.g., `ColumnarReplica::ApplyEvents`).
  [[nodiscard]] const std::atomic<bool>& stopped_flag() const noexcept {
    return stopped_;
  }

  // Returns the underlying `CooperativeScheduler` (may be `nullptr`).
  [[nodiscard]] CooperativeScheduler* scheduler() const noexcept {
    return scheduler_;
  }

 private:
  void RunSyncLoop() noexcept;
  void RunCompactionPass(uint64_t safe_gc_ts) noexcept;

  [[nodiscard]] bool TryEnterBackgroundTask() noexcept;
  void ExitBackgroundTask() noexcept;

  CooperativeScheduler* scheduler_ = nullptr;
  uint64_t sync_fair_key_ = 0;
  uint64_t compaction_fair_key_ = 0;
  std::function<void()> sync_fn_;
  std::function<void(uint64_t)> compact_fn_;

  std::atomic<bool> stopped_{false};
  std::atomic<bool> sync_scheduled_{false};
  std::atomic<bool> sync_requested_{false};
  std::atomic<bool> compaction_scheduled_{false};

  mutable std::mutex task_mu_;
  std::condition_variable task_cv_;
  uint32_t in_flight_tasks_ = 0;
};

}  // namespace rocksql
