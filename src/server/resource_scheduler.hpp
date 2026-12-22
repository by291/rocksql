#pragma once

// =============================================================================
// server/resource_scheduler.hpp — Unified Database Concurrency & Maintenance
//                                 Coordinator
// =============================================================================
//
// Owns and coordinates the single execution scheduler and periodic background
// maintenance loops for a `Database` instance using at most 2 OS maintenance
// threads (down from 6):
//   - `CooperativeScheduler`: single unified core-aligned MLFQ scheduler
//     serving wire sessions (`PgServer` borrows it directly), intra-query
//     parallel pipelines/gathers, and background `L2_OLAP` maintenance tasks.
//   - Dedicated GC thread (`gc_thread_`): kept separate so embedded `DbConfig`
//     defaults (`gc_interval_ms = 30000`) never eagerly wake the
//     `CooperativeScheduler` worker pool while idle and RocksDB compactions
//     never compete with user OLAP for `olap_max_cores`.
//   - Single timer-wheel coordinator thread (`maint_coord_thread_`): multiplexes
//     the 5 non-GC periodic tasks declared in `MaintenanceTaskId` via one
//     `tasks_` array of `PeriodicTaskSlot`s:
//       * `HEALTH_SUMMARY` runs inline on `maint_coord_thread_`.
//       * `AUTO_ANALYZE`, `PARTITION_MAINT`, `APPEND_ONLY_MAINT`, and
//         `CAGG_REFRESH` are dispatched asynchronously onto
//         `CooperativeScheduler` at `WorkloadTier::L2_OLAP` with atomic
//         `in_flight` coalescing so a slow task never head-of-line blocks
//         other timers or overlaps with itself.
//
// Lock Hierarchy (strict acyclic order — never invert):
//   1. `lifecycle_mu_` (outermost): serializes `StartMaintenance()`,
//      `SetCaggRefreshIntervalMs()`, and `Stop()`. May nest `policy_mu_`,
//      `maint_coord_mu_`, `gc_cv_mu_`, and `async_drain_mu_`, and in `Stop()`
//      joins `maint_coord_thread_` and `gc_thread_` before calling
//      `scheduler_->Stop()`. NEVER acquired by `MaintCoordinatorLoop()`,
//      `GcLoop()`, async `L2_OLAP` task lambdas, `Run*Now()`,
//      `Run*Serialized()`, `policy()`, `ReconfigureLimits()`, or
//      `GetSnapshot()`.
//   2. `policy_mu_`: strict leaf guarding `policy_`.
//   3. `gc_cv_mu_`: strict leaf guarding `gc_stop_` and `gc_cv_`; always
//      released strictly before acquiring `gc_run_mu_`.
//   4. `gc_run_mu_`: serializes `GcLoop()`, `RunGcNow()`, and
//      `RunGcSerialized()`.
//   5. `maint_coord_mu_`: strict leaf guarding `maint_stop_`,
//      `maint_coord_gen_`, and `tasks_[i].next_due`; NEVER held while invoking
//      `tick_fn`, calling `scheduler_->TrySubmit()`, locking `slot.run_mu`, or
//      locking `async_drain_mu_`.
//   6. `tasks_[i].run_mu`: per-task execution mutex serializing periodic async
//      `L2_OLAP` passes, inline `HEALTH_SUMMARY`, `RunNow(id)`, and
//      `RunSerialized(id, fn)`. Periodic async `L2_OLAP` lambdas acquire
//      `slot.run_mu` with `std::try_to_lock` so an overlapping tick skips
//      immediately instead of blocking an `L2_OLAP` compute token behind a
//      concurrent `SubmitAndWaitL2(id)` (prevents `olap_max_cores == 1`
//      deadlock).
//   7. `async_drain_mu_`: strict leaf paired with `async_drain_cv_` for
//      draining `active_async_l2_tasks_ == 0` during `Stop()`. Async workers
//      notify `async_drain_cv_` strictly outside `async_drain_mu_` after
//      releasing and re-acquiring it on the `1 -> 0` transition; lifetime is
//      guaranteed because `Stop()` joins all worker threads in
//      `scheduler_->Stop()` strictly before returning or destroying `*this`.
//
// Strict Lifecycle & TSan Ordering Invariants:
//   1. Constructor constructs `CooperativeScheduler` (`lazy_start = true`) ONLY
//      — it does NOT spawn OS worker threads, `gc_thread_`, or
//      `maint_coord_thread_`.
//   2. `Database::Open()` emits `spdlog::info("database_opened ...")` strictly
//      BEFORE calling `StartMaintenance(...)` so `spdlog`'s default logger
//      initialization happens-before `pthread_create` (TSan clean).
//   3. `PgServer` borrows `scheduler()` directly and calls
//      `ReconfigureLimits(...)` (if explicit non-zero server overrides were
//      supplied) followed by `scheduler()->EnsureStarted()`. `PgServer::Stop()`
//      NEVER calls `scheduler_->Stop()`.
//   4. `Stop()` drain barrier (under `lifecycle_mu_`):
//        a. Signal `maint_stop_`, all `tasks_[i].stop_flag`, `gc_stop_`, and
//           `gc_cancel_requested_`, then notify `maint_coord_cv_` and `gc_cv_`.
//        b. Join `maint_coord_thread_` first (guaranteeing zero new async
//           `L2_OLAP` submissions or increments to `active_async_l2_tasks_`).
//        c. Wait on `async_drain_cv_` under `ScopedBlockingWait` until
//           `active_async_l2_tasks_ == 0`.
//        d. Join `gc_thread_`.
//        e. Call `scheduler_->Stop()` strictly last.
//      `Stop()` is idempotent and called from both `~Database()` and
//      `~ResourceScheduler()`.
// =============================================================================

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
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

// Identifiers for the periodic maintenance tasks multiplexed onto
// `ResourceScheduler`'s timer-wheel coordinator thread.
enum class MaintenanceTaskId : uint8_t {
  AUTO_ANALYZE = 0,
  HEALTH_SUMMARY = 1,
  PARTITION_MAINT = 2,
  APPEND_ONLY_MAINT = 3,
  CAGG_REFRESH = 4,
  kCount = 5,
};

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
  // `policy_.gc_interval_ms > 0`) and `maint_coord_thread_` (when at least one
  // of the 5 non-GC periodic intervals is `> 0` with a registered callback).
  // No-op if already started or stopped.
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

  // Executes `fn` serialized against periodic and manual executions of `id`
  // under `tasks_[id].run_mu`.
  //
  // Precondition: `id < MaintenanceTaskId::kCount` (checked via `assert`).
  template <typename Fn>
  decltype(auto) RunSerialized(MaintenanceTaskId id, Fn&& fn) {
    const size_t idx = ToIndex(id);
    assert(idx < kPeriodicTaskCount);
    std::lock_guard<std::mutex> lock(tasks_[idx].run_mu);
    return std::forward<Fn>(fn)();
  }

  // Executes `fn` serialized against periodic background `AUTO-ANALYZE` passes.
  template <typename Fn>
  decltype(auto) RunAutoAnalyzeSerialized(Fn&& fn) {
    return RunSerialized(MaintenanceTaskId::AUTO_ANALYZE, std::forward<Fn>(fn));
  }

  // Executes `fn` serialized against periodic background partition lifecycle
  // passes.
  template <typename Fn>
  decltype(auto) RunPartitionMaintenanceSerialized(Fn&& fn) {
    return RunSerialized(MaintenanceTaskId::PARTITION_MAINT,
                         std::forward<Fn>(fn));
  }

  // Executes `fn` serialized against periodic background `APPEND_ONLY`
  // staging-flush / compaction passes.
  template <typename Fn>
  decltype(auto) RunAppendOnlyMaintenanceSerialized(Fn&& fn) {
    return RunSerialized(MaintenanceTaskId::APPEND_ONLY_MAINT,
                         std::forward<Fn>(fn));
  }

  // Executes `fn` serialized against periodic background Continuous Aggregate
  // refresh passes.
  template <typename Fn>
  decltype(auto) RunCaggRefreshSerialized(Fn&& fn) {
    return RunSerialized(MaintenanceTaskId::CAGG_REFRESH, std::forward<Fn>(fn));
  }

  // Synchronously triggers the registered GC callback once under `gc_run_mu_`.
  void RunGcNow();

  // Synchronously triggers the registered callback for `id` once under
  // `tasks_[id].run_mu`. `L2_OLAP` tasks are submitted via `SubmitAndWaitL2()`;
  // `HEALTH_SUMMARY` runs inline.
  void RunNow(MaintenanceTaskId id);

  // Synchronously triggers the registered `AUTO-ANALYZE` callback once at
  // `WorkloadTier::L2_OLAP`.
  void RunAutoAnalyzeNow() { RunNow(MaintenanceTaskId::AUTO_ANALYZE); }

  // Synchronously triggers the registered partition lifecycle callback once at
  // `WorkloadTier::L2_OLAP`.
  void RunPartitionMaintenanceNow() {
    RunNow(MaintenanceTaskId::PARTITION_MAINT);
  }

  // Synchronously triggers the registered `APPEND_ONLY` maintenance callback
  // once at `WorkloadTier::L2_OLAP`.
  void RunAppendOnlyMaintenanceNow() {
    RunNow(MaintenanceTaskId::APPEND_ONLY_MAINT);
  }

  // Synchronously triggers the registered Continuous Aggregate refresh
  // callback once at `WorkloadTier::L2_OLAP`.
  void RunCaggRefreshNow() { RunNow(MaintenanceTaskId::CAGG_REFRESH); }

  // Live-updates the background Continuous Aggregate refresh polling cadence
  // (`0` pauses background polling; `> 0` wakes or lazily starts
  // `maint_coord_thread_`).
  void SetCaggRefreshIntervalMs(uint64_t interval_ms);

  // Live-updates the shared `CooperativeScheduler` limits and stored policy
  // snapshot (used when `PgServer::Start()` applies explicit non-zero
  // `worker_threads` / `max_worker_threads` overrides).
  void ReconfigureLimits(const ConcurrencyPolicy& updated_policy);

  // Signals cooperative shutdown flags, joins `maint_coord_thread_`, drains
  // all in-flight async `L2_OLAP` maintenance tasks, joins `gc_thread_`, and
  // finally stops `CooperativeScheduler`. Idempotent.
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
    return &tasks_[ToIndex(MaintenanceTaskId::AUTO_ANALYZE)].stop_flag;
  }
  [[nodiscard]] const std::atomic<bool>* partition_maintenance_stop_flag()
      const noexcept {
    return &tasks_[ToIndex(MaintenanceTaskId::PARTITION_MAINT)].stop_flag;
  }
  [[nodiscard]] const std::atomic<bool>* append_only_maintenance_stop_flag()
      const noexcept {
    return &tasks_[ToIndex(MaintenanceTaskId::APPEND_ONLY_MAINT)].stop_flag;
  }
  [[nodiscard]] const std::atomic<bool>* cagg_refresh_stop_flag()
      const noexcept {
    return &tasks_[ToIndex(MaintenanceTaskId::CAGG_REFRESH)].stop_flag;
  }

  [[nodiscard]] ResourceSchedulerSnapshot GetSnapshot() const noexcept;

 private:
  static constexpr size_t kPeriodicTaskCount =
      static_cast<size_t>(MaintenanceTaskId::kCount);

  struct PeriodicTaskSlot {
    const char* name = "";
    uint64_t fair_key = 0;
    bool dispatch_on_l2_olap = false;
    std::function<void()> tick_fn;
    std::atomic<bool> has_tick_fn{false};
    std::atomic<uint64_t> interval_ms{0};
    std::atomic<bool> in_flight{false};
    std::atomic<bool> stop_flag{false};
    std::mutex run_mu;
    std::chrono::steady_clock::time_point next_due{};
  };

  [[nodiscard]] static constexpr size_t ToIndex(MaintenanceTaskId id) noexcept {
    return static_cast<size_t>(id);
  }

  [[nodiscard]] bool IsTaskRunning(MaintenanceTaskId id) const noexcept;

  void GcLoop();
  void MaintCoordinatorLoop();
  void TryDispatchAsyncL2(MaintenanceTaskId id);
  void RunInlineWithGuard(MaintenanceTaskId id);
  void SubmitAndWaitL2(MaintenanceTaskId id);
  void DecrementAsyncL2Task() noexcept;
  void DrainAsyncL2Tasks();

  DbConfig config_;

  // Guards reads/updates of `policy_` across `ReconfigureLimits()`,
  // `SetCaggRefreshIntervalMs()`, `StartMaintenance()`, `GetSnapshot()`, and
  // `policy()`.
  mutable std::mutex policy_mu_;
  ConcurrencyPolicy policy_;

  std::unique_ptr<CooperativeScheduler> scheduler_;

  // Outermost lifecycle mutex serializing `StartMaintenance()`,
  // `SetCaggRefreshIntervalMs()`, and `Stop()`.
  mutable std::mutex lifecycle_mu_;
  bool maintenance_started_ = false;
  bool stopped_ = false;

  // Dedicated background GC loop synchronization & cooperative RocksDB
  // compaction cancel flag.
  std::mutex gc_cv_mu_;
  std::condition_variable gc_cv_;
  bool gc_stop_ = false;
  std::atomic<bool> gc_cancel_requested_{false};
  std::mutex gc_run_mu_;
  std::function<void()> gc_tick_fn_;
  std::thread gc_thread_;
  std::atomic<bool> gc_thread_running_{false};

  // Declarative periodic task slots multiplexed onto `maint_coord_thread_`.
  std::array<PeriodicTaskSlot, kPeriodicTaskCount> tasks_{};

  // Single timer-wheel coordinator thread synchronization.
  std::mutex maint_coord_mu_;
  std::condition_variable maint_coord_cv_;
  bool maint_stop_ = false;
  uint64_t maint_coord_gen_ = 0;
  std::thread maint_coord_thread_;
  std::atomic<bool> maint_coord_running_{false};

  // Shutdown drain barrier for in-flight async `L2_OLAP` periodic tasks.
  std::mutex async_drain_mu_;
  std::condition_variable async_drain_cv_;
  std::atomic<uint64_t> active_async_l2_tasks_{0};
};

}  // namespace rocksql
