#pragma once

// =============================================================================
// server/resource_scheduler.hpp — Unified Database Concurrency & Maintenance
//                                 Coordinator
// =============================================================================
//
// Owns and coordinates all execution pools, admission control, and periodic
// background maintenance threads for a single `Database` instance:
//   - `ConcurrencyPolicy`: resolved, overflow-safe sizing policy shared with
//     `PgServer`'s lazily created `WorkerPool`.
//   - `ParallelExecutor`: dedicated intra-query morsel-parallel thread pool.
//   - `OlapAdmissionGate`: HTAP analytical concurrency gate protecting OLTP
//     latency headroom.
//   - Background Maintenance Loops: periodic MVCC GC (`gc_thread_`) and
//     `AUTO-ANALYZE` (`auto_analyze_thread_`) with cooperative shutdown flags
//     (`gc_cancel_requested_`, `auto_analyze_stop_`) and serialized manual
//     trigger hooks (`RunGcSerialized`, `RunAutoAnalyzeSerialized`,
//     `RunGcNow`, `RunAutoAnalyzeNow`).
//
// Strict Lifecycle & TSan Ordering Invariants:
//   1. Constructor constructs `ParallelExecutor` and `OlapAdmissionGate` ONLY —
//      it does NOT spawn `gc_thread_` or `auto_analyze_thread_`, and it NEVER
//      spawns a `WorkerPool`.
//   2. `Database::Open()` emits `spdlog::info("database_opened ...")` strictly
//      BEFORE calling `StartMaintenance(...)` so `spdlog`'s default logger
//      initialization happens-before `pthread_create` (TSan clean).
//   3. `CreateWorkerPool(...)` lazily constructs an eager-start `WorkerPool`
//      when `PgServer::Start()` begins serving wire connections, keeping
//      embedded `Database::Open()` free of unnecessary wire worker threads and
//      preserving `PgServer`'s pre-`Start()` all-zero `WorkerPoolStats`.
//   4. `Stop()` stops `ParallelExecutor`, sets cooperative cancel/stop flags,
//      and joins both maintenance threads strictly BEFORE `Database` tears
//      down `catalog_`, `session_registry_`, `txn_manager_`, `memory_pool_`,
//      and `engine_`. `Stop()` is idempotent and called from both `~Database()`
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
#include "server/concurrency_policy.hpp"

namespace rocksql {

class OlapAdmissionGate;
class ParallelExecutor;
class WorkerPool;

// Consistent observability snapshot of resolved concurrency budgets, live OLAP
// admission counters, and background maintenance worker state.
struct ResourceSchedulerSnapshot {
  ConcurrencyPolicy policy;
  uint32_t parallel_executor_threads = 0;
  uint32_t olap_active_count = 0;
  uint32_t olap_waiting_count = 0;
  uint64_t olap_total_admitted = 0;
  uint64_t olap_total_waited = 0;
  uint64_t olap_total_rejected = 0;
  bool gc_thread_running = false;
  bool auto_analyze_thread_running = false;
};

class ResourceScheduler {
 public:
  // Constructs `ParallelExecutor` and `OlapAdmissionGate` from `policy`.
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

  // Stops `ParallelExecutor`, signals cooperative shutdown flags, and joins
  // `auto_analyze_thread_` and `gc_thread_`. Idempotent.
  void Stop();

  // Lazily constructs an adaptive `WorkerPool` sized via
  // `ConcurrencyPolicy::Resolve(config_, 0, override_core, override_max)`.
  [[nodiscard]] std::unique_ptr<WorkerPool> CreateWorkerPool(
      uint32_t override_core = 0, uint32_t override_max = 0) const;

  [[nodiscard]] ParallelExecutor* parallel_executor() const noexcept {
    return parallel_executor_.get();
  }
  [[nodiscard]] OlapAdmissionGate* olap_gate() const noexcept {
    return olap_gate_.get();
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

  std::unique_ptr<ParallelExecutor> parallel_executor_;
  std::unique_ptr<OlapAdmissionGate> olap_gate_;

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
