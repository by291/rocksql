#pragma once

// =============================================================================
// server/resource_scheduler.hpp — Unified Database Concurrency & Maintenance
//                                 Coordinator
// =============================================================================
//
// Owns and coordinates the single execution scheduler and periodic background
// maintenance threads for a `Database` instance:
//   - `ConcurrencyPolicy`: resolved, overflow-safe sizing policy shared across
//     the scheduler, `PgServer`, and read-only `SHOW` GUCs.
//   - `CooperativeScheduler`: single unified core-aligned MLFQ scheduler
//     serving wire sessions (`PgServer` borrows it directly), intra-query
//     parallel pipelines/gathers, and background `AUTO-ANALYZE` at
//     `WorkloadTier::L2_OLAP`.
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
//   3. `PgServer` borrows `scheduler()` directly and calls
//      `ReconfigureLimits(...)` (if explicit non-zero server overrides were
//      supplied) followed by `scheduler()->EnsureStarted()`. `PgServer::Stop()`
//      NEVER calls `scheduler_->Stop()`.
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

#include "common/base/config.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/concurrency_policy.hpp"

namespace rocksql {

// Consistent observability snapshot of resolved concurrency budgets, live
// `CooperativeScheduler` counters, and background maintenance worker state.
struct ResourceSchedulerSnapshot {
  ConcurrencyPolicy policy;
  CooperativeSchedulerStats scheduler_stats;
  bool gc_thread_running = false;
  bool auto_analyze_thread_running = false;
  bool partition_maintenance_thread_running = false;
  bool append_only_maintenance_thread_running = false;
  bool cagg_refresh_thread_running = false;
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
  // `policy_.gc_interval_ms > 0`), `auto_analyze_thread_` (when
  // `policy_.auto_analyze_interval_ms > 0`), `health_thread_` (when
  // `config_.health_log_interval_ms > 0`), and `partition_maint_thread_` (when
  // `policy_.partition_maintenance_interval_ms > 0`). No-op if already started
  // or stopped.
  void StartMaintenance(std::function<void()> gc_tick_fn,
                        std::function<void()> auto_analyze_tick_fn,
                        std::function<void()> health_tick_fn = {},
                        std::function<void()> partition_maint_tick_fn = {},
                        std::function<void()> append_only_maint_tick_fn = {},
                        std::function<void()> cagg_refresh_tick_fn = {});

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

  // Executes `fn` serialized against periodic background partition lifecycle
  // passes under `partition_maint_run_mu_`.
  template <typename Fn>
  decltype(auto) RunPartitionMaintenanceSerialized(Fn&& fn) {
    std::lock_guard<std::mutex> lock(partition_maint_run_mu_);
    return std::forward<Fn>(fn)();
  }

  // Executes `fn` serialized against periodic background `APPEND_ONLY`
  // staging-flush / compaction passes under `append_only_maint_run_mu_`.
  template <typename Fn>
  decltype(auto) RunAppendOnlyMaintenanceSerialized(Fn&& fn) {
    std::lock_guard<std::mutex> lock(append_only_maint_run_mu_);
    return std::forward<Fn>(fn)();
  }

  // Executes `fn` serialized against periodic background Continuous Aggregate
  // refresh passes under `cagg_refresh_run_mu_`.
  template <typename Fn>
  decltype(auto) RunCaggRefreshSerialized(Fn&& fn) {
    std::lock_guard<std::mutex> lock(cagg_refresh_run_mu_);
    return std::forward<Fn>(fn)();
  }

  // Synchronously triggers the registered GC callback once under `gc_run_mu_`.
  void RunGcNow();

  // Synchronously triggers the registered `AUTO-ANALYZE` callback once under
  // `auto_analyze_run_mu_`, dispatched onto `CooperativeScheduler` at
  // `WorkloadTier::L2_OLAP`.
  void RunAutoAnalyzeNow();

  // Synchronously triggers the registered partition lifecycle callback once
  // under `partition_maint_run_mu_`, dispatched onto `CooperativeScheduler` at
  // `WorkloadTier::L2_OLAP`.
  void RunPartitionMaintenanceNow();

  // Synchronously triggers the registered `APPEND_ONLY` maintenance callback
  // once under `append_only_maint_run_mu_`, dispatched onto
  // `CooperativeScheduler` at `WorkloadTier::L2_OLAP`.
  void RunAppendOnlyMaintenanceNow();

  // Synchronously triggers the registered Continuous Aggregate refresh
  // callback once under `cagg_refresh_run_mu_`, dispatched onto
  // `CooperativeScheduler` at `WorkloadTier::L2_OLAP`.
  void RunCaggRefreshNow();

  // Live-updates the background Continuous Aggregate refresh polling cadence
  // (`0` pauses background polling; `> 0` wakes or lazily starts
  // `cagg_refresh_thread_`).
  void SetCaggRefreshIntervalMs(uint64_t interval_ms);

  // Live-updates the shared `CooperativeScheduler` limits and stored policy
  // snapshot (used when `PgServer::Start()` applies explicit non-zero
  // `worker_threads` / `max_worker_threads` overrides).
  void ReconfigureLimits(const ConcurrencyPolicy& updated_policy);

  // Signals cooperative shutdown flags, joins `auto_analyze_thread_` and
  // `gc_thread_`, and then stops `CooperativeScheduler`. Idempotent.
  void Stop();

  [[nodiscard]] CooperativeScheduler* scheduler() const noexcept {
    return scheduler_.get();
  }
  [[nodiscard]] ConcurrencyPolicy policy() const noexcept;
  [[nodiscard]] std::atomic<bool>* gc_cancel_flag() noexcept {
    return &gc_cancel_requested_;
  }
  [[nodiscard]] const std::atomic<bool>* auto_analyze_stop_flag()
      const noexcept {
    return &auto_analyze_stop_;
  }
  [[nodiscard]] const std::atomic<bool>* partition_maintenance_stop_flag()
      const noexcept {
    return &partition_maint_stop_;
  }
  [[nodiscard]] const std::atomic<bool>* append_only_maintenance_stop_flag()
      const noexcept {
    return &append_only_maint_stop_;
  }
  [[nodiscard]] const std::atomic<bool>* cagg_refresh_stop_flag()
      const noexcept {
    return &cagg_refresh_stop_;
  }

  [[nodiscard]] ResourceSchedulerSnapshot GetSnapshot() const noexcept;

 private:
  void GcLoop();
  void AutoAnalyzeLoop();
  void HealthLoop();
  void PartitionMaintenanceLoop();
  void AppendOnlyMaintenanceLoop();
  void CaggRefreshLoop();

  void StopGcThread();
  void StopAutoAnalyzeThread();
  void StopHealthThread();
  void StopPartitionMaintenanceThread();
  void StopAppendOnlyMaintenanceThread();
  void StopCaggRefreshThread();

  DbConfig config_;

  // Guards reads/updates of `policy_` across `ReconfigureLimits()` and
  // `GetSnapshot()` / `policy()`.
  mutable std::mutex policy_mu_;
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

  // Background active-only `health_summary` timer loop synchronization.
  std::mutex health_cv_mu_;
  std::condition_variable health_cv_;
  bool health_stop_ = false;
  std::function<void()> health_tick_fn_;
  std::thread health_thread_;

  // Background `PartitionLifecycleWorker` loop synchronization & stop flag.
  std::mutex partition_maint_cv_mu_;
  std::condition_variable partition_maint_cv_;
  std::atomic<bool> partition_maint_stop_{false};
  std::mutex partition_maint_run_mu_;
  std::function<void()> partition_maint_tick_fn_;
  std::thread partition_maint_thread_;
  std::atomic<bool> partition_maint_thread_running_{false};

  // Background `AppendOnlyStorageManager` maintenance loop synchronization &
  // cooperative stop flag.
  std::mutex append_only_maint_cv_mu_;
  std::condition_variable append_only_maint_cv_;
  std::atomic<bool> append_only_maint_stop_{false};
  std::mutex append_only_maint_run_mu_;
  std::function<void()> append_only_maint_tick_fn_;
  std::thread append_only_maint_thread_;
  std::atomic<bool> append_only_maint_thread_running_{false};

  // Background `ContinuousAggManager` refresh loop synchronization, live
  // interval override (`rocksql.cagg_refresh_interval_ms`), & stop flag.
  std::mutex cagg_refresh_cv_mu_;
  std::condition_variable cagg_refresh_cv_;
  std::atomic<bool> cagg_refresh_stop_{false};
  std::atomic<uint64_t> cagg_refresh_interval_ms_{0};
  uint64_t cagg_refresh_interval_gen_ = 0;
  std::mutex cagg_refresh_run_mu_;
  std::function<void()> cagg_refresh_tick_fn_;
  std::thread cagg_refresh_thread_;
  std::atomic<bool> cagg_refresh_thread_running_{false};
};

}  // namespace rocksql
