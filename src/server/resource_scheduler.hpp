#pragma once

// =============================================================================
// server/resource_scheduler.hpp — Unified Database Concurrency & Maintenance
//                                 Coordinator
// =============================================================================
//
// Owns and coordinates all execution pools and periodic background maintenance
// threads for a single `Database` instance:
//   - `ConcurrencyPolicy`: resolved, overflow-safe sizing policy shared across
//     the scheduler and server configuration.
//   - `CooperativeScheduler`: single unified core-aligned MLFQ scheduler
//     serving intra-query parallel pipelines/gathers, background `AUTO-ANALYZE`
//     at `WorkloadTier::L2_OLAP`, and (once wire cutover lands) wire sessions.
//   - Background Maintenance Loops: periodic MVCC GC (`gc_thread_`) and
//     `AUTO-ANALYZE` (`auto_analyze_thread_`) with cooperative shutdown flags
//     (`gc_cancel_requested_`, `auto_analyze_stop_`) and serialized manual
//     trigger hooks (`RunGcSerialized`, `RunAutoAnalyzeSerialized`,
//     `RunGcNow`, `RunAutoAnalyzeNow`).
//
// Strict Lifecycle & TSan Ordering Invariants:
//   1. Constructor constructs `CooperativeScheduler` (`lazy_start = true`) ONLY
//      — it does NOT spawn OS worker threads, `gc_thread_`, or
//      `auto_analyze_thread_`.
//   2. `Database::Open()` emits `spdlog::info("database_opened ...")` strictly
//      BEFORE calling `StartMaintenance(...)` so `spdlog`'s default logger
//      initialization happens-before `pthread_create` (TSan clean).
//   3. `CreateWorkerPool(...)` remains temporarily available for `PgServer`
//      until wire-layer cutover onto `CooperativeScheduler`.
//   4. `Stop()` signals cooperative cancel/stop flags and joins
//      `auto_analyze_thread_` and `gc_thread_` strictly BEFORE calling
//      `scheduler_->Stop()`, so an active `L2_OLAP` `AUTO-ANALYZE` task always
//      observes `auto_analyze_stop_` and completes cleanly before the scheduler
//      tears down. `Stop()` is idempotent and called from both `~Database()`
//      and `~ResourceScheduler()`.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "common/config.hpp"
#include "common/cooperative_scheduler.hpp"
#include "server/concurrency_policy.hpp"

namespace rocksql {

class WorkerPool;

// Consistent observability snapshot of resolved concurrency budgets, live
// `CooperativeScheduler` counters, and background maintenance worker state.
struct ResourceSchedulerSnapshot {
  ConcurrencyPolicy policy;
  CooperativeSchedulerStats scheduler_stats;
  bool gc_thread_running = false;
  bool auto_analyze_thread_running = false;
};

class ResourceScheduler {
 public:
  // Constructs `CooperativeScheduler` (`lazy_start = true`) from `policy`.
  // Does NOT spawn background maintenance threads until `StartMaintenance()`.
  ResourceScheduler(const DbConfig& config, ConcurrencyPolicy policy);

  // Calls `Stop()` idempotently.
  ~ResourceScheduler();

  ResourceScheduler(const ResourceScheduler&) = delete;
  ResourceScheduler& operator=(const ResourceScheduler&) = delete;
  ResourceScheduler(ResourceScheduler&&) = delete;
  ResourceScheduler& operator=(ResourceScheduler&&) = delete;

  // Registers periodic maintenance callbacks and spawns `gc_thread_` (when
  // `policy_.gc_interval_ms > 0`) and `auto_analyze_thread_` (when
  // `policy_.auto_analyze_interval_ms > 0`). No-op if already started or
  // stopped.
  void StartMaintenance(std::function<void()> gc_tick_fn,
                        std::function<void()> auto_analyze_tick_fn);

  // Executes `fn` serialized against periodic background GC sweeps under
  // `gc_run_mu_`.
  template <typename Fn>
  decltype(auto) RunGcSerialized(Fn&& fn) {
    std::lock_guard<std::mutex> lock(gc_run_mu_);
    return std::forward<Fn>(fn)();
  }

  // Executes `fn` serialized against periodic background `AUTO-ANALYZE` passes
  // under `auto_analyze_run_mu_`.
  template <typename Fn>
  decltype(auto) RunAutoAnalyzeSerialized(Fn&& fn) {
    std::lock_guard<std::mutex> lock(auto_analyze_run_mu_);
    return std::forward<Fn>(fn)();
  }

  // Synchronously triggers the registered GC callback once under `gc_run_mu_`.
  void RunGcNow();

  // Synchronously triggers the registered `AUTO-ANALYZE` callback once under
  // `auto_analyze_run_mu_`.
  void RunAutoAnalyzeNow();

  // Signals cooperative shutdown flags, joins `auto_analyze_thread_` and
  // `gc_thread_`, and then stops `CooperativeScheduler`. Idempotent.
  void Stop();

  // Lazily constructs an adaptive `WorkerPool` sized via
  // `ConcurrencyPolicy::Resolve(config_, 0, override_core, override_max)`.
  [[nodiscard]] std::unique_ptr<WorkerPool> CreateWorkerPool(
      uint32_t override_core = 0, uint32_t override_max = 0) const;

  [[nodiscard]] CooperativeScheduler* scheduler() const noexcept {
    return scheduler_.get();
  }
  [[nodiscard]] const ConcurrencyPolicy& policy() const noexcept {
    return policy_;
  }
  [[nodiscard]] std::atomic<bool>* gc_cancel_flag() noexcept {
    return &gc_cancel_requested_;
  }
  [[nodiscard]] const std::atomic<bool>* auto_analyze_stop_flag()
      const noexcept {
    return &auto_analyze_stop_;
  }

  [[nodiscard]] ResourceSchedulerSnapshot GetSnapshot() const noexcept;

 private:
  void GcLoop();
  void AutoAnalyzeLoop();

  void StopGcThread();
  void StopAutoAnalyzeThread();

  DbConfig config_;
  ConcurrencyPolicy policy_;

  std::unique_ptr<CooperativeScheduler> scheduler_;

  // Serializes `StartMaintenance()` and `Stop()` transitions.
  mutable std::mutex lifecycle_mu_;
  bool maintenance_started_ = false;
  bool stopped_ = false;

  // Background GC loop synchronization & cooperative RocksDB compaction cancel.
  std::mutex gc_cv_mu_;
  std::condition_variable gc_cv_;
  bool gc_stop_ = false;
  std::atomic<bool> gc_cancel_requested_{false};
  std::mutex gc_run_mu_;
  std::function<void()> gc_tick_fn_;
  std::thread gc_thread_;
  std::atomic<bool> gc_thread_running_{false};

  // Background `AUTO-ANALYZE` loop synchronization & cooperative stop flag.
  std::mutex auto_analyze_cv_mu_;
  std::condition_variable auto_analyze_cv_;
  std::atomic<bool> auto_analyze_stop_{false};
  std::mutex auto_analyze_run_mu_;
  std::function<void()> auto_analyze_tick_fn_;
  std::thread auto_analyze_thread_;
  std::atomic<bool> auto_analyze_thread_running_{false};
};

}  // namespace rocksql
