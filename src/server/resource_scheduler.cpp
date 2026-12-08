// =============================================================================
// server/resource_scheduler.cpp — Unified Database Concurrency & Maintenance
//                                 Coordinator Implementation
// =============================================================================

#include "server/resource_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>

#include "execution/olap_admission_gate.hpp"
#include "execution/parallel_executor.hpp"
#include "server/worker_pool.hpp"

namespace rocksql {
namespace {

// Cap `wait_for` duration to 365 days so extreme interval values near
// `UINT64_MAX` cannot overflow `steady_clock::duration` inside libc++/libstdc++.
constexpr uint64_t kMaxMaintenanceWaitIntervalMs =
    uint64_t{365} * 24 * 3600 * 1000;

}  // namespace

ResourceScheduler::ResourceScheduler(const DbConfig& config,
                                     ConcurrencyPolicy policy)
    : config_(config),
      policy_(policy),
      parallel_executor_(
          std::make_unique<ParallelExecutor>(policy_.parallel_query_threads)),
      olap_gate_(std::make_unique<OlapAdmissionGate>(
          policy_.max_concurrent_olap, policy_.max_olap_waiters)) {}

ResourceScheduler::~ResourceScheduler() { Stop(); }

void ResourceScheduler::StartMaintenance(
    std::function<void()> gc_tick_fn,
    std::function<void()> auto_analyze_tick_fn) {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (stopped_ || maintenance_started_) {
    return;
  }

  gc_tick_fn_ = std::move(gc_tick_fn);
  auto_analyze_tick_fn_ = std::move(auto_analyze_tick_fn);
  maintenance_started_ = true;

  if (policy_.gc_interval_ms > 0 && gc_tick_fn_) {
    gc_thread_running_.store(true, std::memory_order_release);
    gc_thread_ = std::thread([this]() { GcLoop(); });
  }

  if (policy_.auto_analyze_interval_ms > 0 && auto_analyze_tick_fn_) {
    auto_analyze_thread_running_.store(true, std::memory_order_release);
    auto_analyze_thread_ = std::thread([this]() { AutoAnalyzeLoop(); });
  }
}

void ResourceScheduler::RunGcNow() {
  std::lock_guard<std::mutex> lock(gc_run_mu_);
  if (gc_tick_fn_) {
    gc_tick_fn_();
  }
}

void ResourceScheduler::RunAutoAnalyzeNow() {
  std::lock_guard<std::mutex> lock(auto_analyze_run_mu_);
  if (auto_analyze_tick_fn_) {
    auto_analyze_tick_fn_();
  }
}

void ResourceScheduler::Stop() {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (stopped_) {
    return;
  }
  stopped_ = true;

  // Signal both maintenance threads to cancel/stop upfront so an in-flight
  // RocksDB compaction and `AUTO-ANALYZE` abort concurrently during shutdown.
  {
    std::lock_guard<std::mutex> aa_lock(auto_analyze_cv_mu_);
    auto_analyze_stop_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> gc_lock(gc_cv_mu_);
    gc_stop_ = true;
    gc_cancel_requested_.store(true, std::memory_order_release);
  }
  auto_analyze_cv_.notify_all();
  gc_cv_.notify_all();

  // Stop the intra-query parallel worker pool first so no helper threads remain
  // active before maintenance threads and database subsystems tear down.
  if (parallel_executor_ != nullptr) {
    parallel_executor_->Stop();
  }

  StopAutoAnalyzeThread();
  StopGcThread();
}

std::unique_ptr<WorkerPool> ResourceScheduler::CreateWorkerPool(
    uint32_t override_core, uint32_t override_max) const {
  const ConcurrencyPolicy effective = ConcurrencyPolicy::Resolve(
      config_, /*hw_threads=*/0, override_core, override_max);

  return std::make_unique<WorkerPool>(WorkerPoolConfig{
      .core_threads = effective.core_worker_threads,
      .max_threads = effective.max_worker_threads,
      .reserved_high_threads = effective.reserved_high_threads,
      .idle_shrink_timeout_ms = effective.worker_idle_shrink_ms,
      .max_queued_tasks = effective.max_queued_tasks,
  });
}

ResourceSchedulerSnapshot ResourceScheduler::GetSnapshot() const noexcept {
  ResourceSchedulerSnapshot snap;
  snap.policy = policy_;

  if (parallel_executor_ != nullptr) {
    snap.parallel_executor_threads = parallel_executor_->thread_count();
  }

  if (olap_gate_ != nullptr) {
    snap.olap_active_count = olap_gate_->active_count();
    snap.olap_waiting_count = olap_gate_->waiting_count();
    snap.olap_total_admitted = olap_gate_->total_admitted();
    snap.olap_total_waited = olap_gate_->total_waited();
    snap.olap_total_rejected = olap_gate_->total_rejected();
  }

  snap.gc_thread_running = gc_thread_running_.load(std::memory_order_acquire);
  snap.auto_analyze_thread_running =
      auto_analyze_thread_running_.load(std::memory_order_acquire);
  return snap;
}

void ResourceScheduler::GcLoop() {
  const auto interval = std::chrono::milliseconds(
      std::min(policy_.gc_interval_ms, kMaxMaintenanceWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(gc_cv_mu_);
      if (gc_cv_.wait_for(lock, interval, [this]() { return gc_stop_; })) {
        break;
      }
    }

    // Release `gc_cv_mu_` strictly before acquiring `gc_run_mu_` so
    // `StopGcThread()` can never deadlock waiting on an active sweep.
    RunGcNow();
  }

  gc_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::AutoAnalyzeLoop() {
  const auto interval = std::chrono::milliseconds(std::min(
      policy_.auto_analyze_interval_ms, kMaxMaintenanceWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(auto_analyze_cv_mu_);
      if (auto_analyze_cv_.wait_for(lock, interval, [this]() {
            return auto_analyze_stop_.load(std::memory_order_acquire);
          })) {
        break;
      }
    }

    // Release `auto_analyze_cv_mu_` strictly before acquiring
    // `auto_analyze_run_mu_` so `StopAutoAnalyzeThread()` never deadlocks.
    RunAutoAnalyzeNow();
  }

  auto_analyze_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::StopGcThread() {
  {
    std::lock_guard<std::mutex> lock(gc_cv_mu_);
    gc_stop_ = true;
    gc_cancel_requested_.store(true, std::memory_order_release);
  }

  // Wake any sleeping `wait_for` immediately without holding `gc_run_mu_`,
  // avoiding any lock-order cycle with `GcLoop()` -> `RunGcNow()`.
  gc_cv_.notify_all();

  if (gc_thread_.joinable()) {
    gc_thread_.join();
  }
  gc_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::StopAutoAnalyzeThread() {
  {
    std::lock_guard<std::mutex> lock(auto_analyze_cv_mu_);
    auto_analyze_stop_.store(true, std::memory_order_release);
  }

  auto_analyze_cv_.notify_all();

  if (auto_analyze_thread_.joinable()) {
    auto_analyze_thread_.join();
  }
  auto_analyze_thread_running_.store(false, std::memory_order_release);
}

}  // namespace rocksql
