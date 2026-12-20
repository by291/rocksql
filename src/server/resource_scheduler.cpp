// =============================================================================
// server/resource_scheduler.cpp — Unified Database Concurrency & Maintenance
//                                 Coordinator Implementation
// =============================================================================

#include "server/resource_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <utility>

#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"

namespace rocksql {
namespace {

// Cap `wait_for` duration to 365 days so extreme interval values near
// `UINT64_MAX` cannot overflow `steady_clock::duration` inside libc++/libstdc++.
constexpr uint64_t kMaxMaintenanceWaitIntervalMs =
    uint64_t{365} * 24 * 3600 * 1000;

CooperativeSchedulerConfig BuildSchedulerConfig(
    const ConcurrencyPolicy& policy) noexcept {
  return CooperativeSchedulerConfig{
      .compute_cores = policy.compute_cores,
      .max_threads = policy.max_threads,
      .olap_max_cores = policy.olap_max_cores,
      .interactive_max_cores = policy.interactive_max_cores,
      .l0_control_reserved_threads = policy.l0_control_reserved_threads,
      .max_queued_tasks = policy.max_queued_tasks,
      .idle_shrink_timeout_ms = policy.worker_idle_shrink_ms,
      .lazy_start = true,
  };
}

}  // namespace

ResourceScheduler::ResourceScheduler(const DbConfig& config,
                                     ConcurrencyPolicy policy)
    : config_(config),
      policy_(policy),
      scheduler_(std::make_unique<CooperativeScheduler>(
          BuildSchedulerConfig(policy_))) {}

ResourceScheduler::~ResourceScheduler() {
  Stop();
}

void ResourceScheduler::StartMaintenance(
    std::function<void()> gc_tick_fn,
    std::function<void()> auto_analyze_tick_fn,
    std::function<void()> health_tick_fn,
    std::function<void()> partition_maint_tick_fn,
    std::function<void()> append_only_maint_tick_fn,
    std::function<void()> cagg_refresh_tick_fn) {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (stopped_ || maintenance_started_) {
    return;
  }

  gc_tick_fn_ = std::move(gc_tick_fn);
  auto_analyze_tick_fn_ = std::move(auto_analyze_tick_fn);
  health_tick_fn_ = std::move(health_tick_fn);
  partition_maint_tick_fn_ = std::move(partition_maint_tick_fn);
  append_only_maint_tick_fn_ = std::move(append_only_maint_tick_fn);
  cagg_refresh_tick_fn_ = std::move(cagg_refresh_tick_fn);
  maintenance_started_ = true;

  const ConcurrencyPolicy cur_policy = policy();
  cagg_refresh_interval_ms_.store(cur_policy.cagg_refresh_interval_ms,
                                  std::memory_order_release);
  if (cur_policy.gc_interval_ms > 0 && gc_tick_fn_) {
    gc_thread_running_.store(true, std::memory_order_release);
    gc_thread_ = std::thread([this]() { GcLoop(); });
  }

  if (cur_policy.auto_analyze_interval_ms > 0 && auto_analyze_tick_fn_) {
    auto_analyze_thread_running_.store(true, std::memory_order_release);
    auto_analyze_thread_ = std::thread([this]() { AutoAnalyzeLoop(); });
  }

  if (config_.health_log_interval_ms > 0 && health_tick_fn_) {
    health_thread_ = std::thread([this]() { HealthLoop(); });
  }

  if (cur_policy.partition_maintenance_interval_ms > 0 &&
      partition_maint_tick_fn_) {
    partition_maint_thread_running_.store(true, std::memory_order_release);
    partition_maint_thread_ =
        std::thread([this]() { PartitionMaintenanceLoop(); });
  }

  if (cur_policy.append_only_maintenance_interval_ms > 0 &&
      append_only_maint_tick_fn_) {
    append_only_maint_thread_running_.store(true, std::memory_order_release);
    append_only_maint_thread_ =
        std::thread([this]() { AppendOnlyMaintenanceLoop(); });
  }

  if (cur_policy.cagg_refresh_interval_ms > 0 && cagg_refresh_tick_fn_) {
    cagg_refresh_thread_running_.store(true, std::memory_order_release);
    cagg_refresh_thread_ = std::thread([this]() { CaggRefreshLoop(); });
  }
}

void ResourceScheduler::RunGcNow() {
  std::lock_guard<std::mutex> lock(gc_run_mu_);
  if (gc_tick_fn_) {
    gc_tick_fn_();
  }
}

void ResourceScheduler::RunAutoAnalyzeNow() {
  std::unique_lock<std::mutex> lock(auto_analyze_run_mu_);
  if (!auto_analyze_tick_fn_ ||
      auto_analyze_stop_.load(std::memory_order_acquire)) {
    return;
  }

  if (scheduler_ == nullptr || scheduler_->IsStopping()) {
    return;
  }

  // Dispatch onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` so
  // background `AUTO-ANALYZE` runs strictly inside `olap_max_cores` and yields
  // cooperatively to waiting `L0_OLTP` queries while keeping
  // `auto_analyze_thread_` a lightweight periodic timer thread.
  struct AutoAnalyzeCompletion {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };
  auto completion = std::make_shared<AutoAnalyzeCompletion>();
  const uint64_t fair_key = scheduler_->NextFairKey();

  const auto submit_st = scheduler_->TrySubmit(
      WorkloadTier::L2_OLAP,
      [this, completion]() {
        struct DoneGuard {
          std::shared_ptr<AutoAnalyzeCompletion> st;
          ~DoneGuard() noexcept {
            std::lock_guard<std::mutex> lk(st->mu);
            st->done = true;
            st->cv.notify_all();
          }
        } guard{completion};

        if (!auto_analyze_stop_.load(std::memory_order_acquire)) {
          auto_analyze_tick_fn_();
        }
      },
      fair_key, /*bypass_queue_cap=*/true);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const bool stopping =
        auto_analyze_stop_.load(std::memory_order_acquire) ||
        submit_st == CooperativeScheduler::SubmitStatus::STOPPING;
    lock.unlock();
    if (!stopping) {
      RSQL_LOG_EVERY_N_MS(
          GOVERNANCE, WARN, 5000, "auto_analyze_submit_dropped",
          KV("reason",
             submit_st == CooperativeScheduler::SubmitStatus::QUEUE_FULL
                 ? "queue_full"
                 : "rejected"));
    }
    return;
  }

  std::unique_lock<std::mutex> lk(completion->mu);
  while (!completion->done) {
    lk.unlock();
    {
      ScopedBlockingWait blocking_wait;
      lk.lock();
      completion->cv.wait(lk, [&]() { return completion->done; });
      lk.unlock();
    }
    lk.lock();
  }
}

void ResourceScheduler::RunPartitionMaintenanceNow() {
  std::unique_lock<std::mutex> lock(partition_maint_run_mu_);
  if (!partition_maint_tick_fn_ ||
      partition_maint_stop_.load(std::memory_order_acquire)) {
    return;
  }

  if (scheduler_ == nullptr || scheduler_->IsStopping()) {
    return;
  }

  // Dispatch onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` so
  // background partition lookahead & TTL reclamation execute strictly within
  // `olap_max_cores` without starving `L0_OLTP` traffic.
  struct PartitionMaintCompletion {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };
  auto completion = std::make_shared<PartitionMaintCompletion>();
  const uint64_t fair_key = scheduler_->NextFairKey();

  const auto submit_st = scheduler_->TrySubmit(
      WorkloadTier::L2_OLAP,
      [this, completion]() {
        struct DoneGuard {
          std::shared_ptr<PartitionMaintCompletion> st;
          ~DoneGuard() noexcept {
            std::lock_guard<std::mutex> lk(st->mu);
            st->done = true;
            st->cv.notify_all();
          }
        } guard{completion};

        if (!partition_maint_stop_.load(std::memory_order_acquire)) {
          partition_maint_tick_fn_();
        }
      },
      fair_key, /*bypass_queue_cap=*/true);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const bool stopping =
        partition_maint_stop_.load(std::memory_order_acquire) ||
        submit_st == CooperativeScheduler::SubmitStatus::STOPPING;
    lock.unlock();
    if (!stopping) {
      RSQL_LOG_EVERY_N_MS(
          GOVERNANCE, WARN, 5000, "partition_maintenance_submit_dropped",
          KV("reason",
             submit_st == CooperativeScheduler::SubmitStatus::QUEUE_FULL
                 ? "queue_full"
                 : "rejected"));
    }
    return;
  }

  std::unique_lock<std::mutex> lk(completion->mu);
  while (!completion->done) {
    lk.unlock();
    {
      ScopedBlockingWait blocking_wait;
      lk.lock();
      completion->cv.wait(lk, [&]() { return completion->done; });
      lk.unlock();
    }
    lk.lock();
  }
}

void ResourceScheduler::RunAppendOnlyMaintenanceNow() {
  std::unique_lock<std::mutex> lock(append_only_maint_run_mu_);
  if (!append_only_maint_tick_fn_ ||
      append_only_maint_stop_.load(std::memory_order_acquire)) {
    return;
  }

  if (scheduler_ == nullptr || scheduler_->IsStopping()) {
    return;
  }

  struct AppendOnlyMaintCompletion {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };
  auto completion = std::make_shared<AppendOnlyMaintCompletion>();
  const uint64_t fair_key = scheduler_->NextFairKey();

  const auto submit_st = scheduler_->TrySubmit(
      WorkloadTier::L2_OLAP,
      [this, completion]() {
        struct DoneGuard {
          std::shared_ptr<AppendOnlyMaintCompletion> st;
          ~DoneGuard() noexcept {
            std::lock_guard<std::mutex> lk(st->mu);
            st->done = true;
            st->cv.notify_all();
          }
        } guard{completion};

        if (!append_only_maint_stop_.load(std::memory_order_acquire)) {
          append_only_maint_tick_fn_();
        }
      },
      fair_key, /*bypass_queue_cap=*/true);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const bool stopping =
        append_only_maint_stop_.load(std::memory_order_acquire) ||
        submit_st == CooperativeScheduler::SubmitStatus::STOPPING;
    lock.unlock();
    if (!stopping) {
      RSQL_LOG_EVERY_N_MS(
          GOVERNANCE, WARN, 5000, "append_only_maintenance_submit_dropped",
          KV("reason",
             submit_st == CooperativeScheduler::SubmitStatus::QUEUE_FULL
                 ? "queue_full"
                 : "rejected"));
    }
    return;
  }

  std::unique_lock<std::mutex> lk(completion->mu);
  while (!completion->done) {
    lk.unlock();
    {
      ScopedBlockingWait blocking_wait;
      lk.lock();
      completion->cv.wait(lk, [&]() { return completion->done; });
      lk.unlock();
    }
    lk.lock();
  }
}

void ResourceScheduler::RunCaggRefreshNow() {
  std::unique_lock<std::mutex> lock(cagg_refresh_run_mu_);
  if (!cagg_refresh_tick_fn_ ||
      cagg_refresh_stop_.load(std::memory_order_acquire)) {
    return;
  }

  if (scheduler_ == nullptr || scheduler_->IsStopping()) {
    return;
  }

  struct CaggRefreshCompletion {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };
  auto completion = std::make_shared<CaggRefreshCompletion>();
  const uint64_t fair_key = scheduler_->NextFairKey();

  const auto submit_st = scheduler_->TrySubmit(
      WorkloadTier::L2_OLAP,
      [this, completion]() {
        struct DoneGuard {
          std::shared_ptr<CaggRefreshCompletion> st;
          ~DoneGuard() noexcept {
            std::lock_guard<std::mutex> lk(st->mu);
            st->done = true;
            st->cv.notify_all();
          }
        } guard{completion};

        if (!cagg_refresh_stop_.load(std::memory_order_acquire)) {
          cagg_refresh_tick_fn_();
        }
      },
      fair_key, /*bypass_queue_cap=*/true);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const bool stopping =
        cagg_refresh_stop_.load(std::memory_order_acquire) ||
        submit_st == CooperativeScheduler::SubmitStatus::STOPPING;
    lock.unlock();
    if (!stopping) {
      RSQL_LOG_EVERY_N_MS(
          GOVERNANCE, WARN, 5000, "cagg_refresh_submit_dropped",
          KV("reason",
             submit_st == CooperativeScheduler::SubmitStatus::QUEUE_FULL
                 ? "queue_full"
                 : "rejected"));
    }
    return;
  }

  std::unique_lock<std::mutex> lk(completion->mu);
  while (!completion->done) {
    lk.unlock();
    {
      ScopedBlockingWait blocking_wait;
      lk.lock();
      completion->cv.wait(lk, [&]() { return completion->done; });
      lk.unlock();
    }
    lk.lock();
  }
}

void ResourceScheduler::SetCaggRefreshIntervalMs(uint64_t interval_ms) {
  std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
  {
    std::lock_guard<std::mutex> p_lk(policy_mu_);
    policy_.cagg_refresh_interval_ms = interval_ms;
  }
  {
    std::lock_guard<std::mutex> cv_lk(cagg_refresh_cv_mu_);
    cagg_refresh_interval_ms_.store(interval_ms, std::memory_order_release);
    ++cagg_refresh_interval_gen_;
  }
  cagg_refresh_cv_.notify_all();

  if (interval_ms > 0 && maintenance_started_ && !stopped_ &&
      cagg_refresh_tick_fn_ && !cagg_refresh_thread_.joinable()) {
    cagg_refresh_thread_running_.store(true, std::memory_order_release);
    cagg_refresh_thread_ = std::thread([this]() { CaggRefreshLoop(); });
  }
}

void ResourceScheduler::ReconfigureLimits(
    const ConcurrencyPolicy& updated_policy) {
  {
    std::lock_guard<std::mutex> lock(policy_mu_);
    policy_.compute_cores = updated_policy.compute_cores;
    policy_.max_threads = updated_policy.max_threads;
    policy_.olap_max_cores = updated_policy.olap_max_cores;
    policy_.interactive_max_cores = updated_policy.interactive_max_cores;
    policy_.l0_control_reserved_threads =
        updated_policy.l0_control_reserved_threads;
    policy_.max_queued_tasks = updated_policy.max_queued_tasks;
    policy_.worker_idle_shrink_ms = updated_policy.worker_idle_shrink_ms;
  }

  if (scheduler_ != nullptr) {
    scheduler_->ReconfigureLimits(BuildSchedulerConfig(updated_policy));
  }
}

void ResourceScheduler::Stop() {
  std::lock_guard<std::mutex> lock(lifecycle_mu_);
  if (stopped_) {
    return;
  }
  stopped_ = true;

  // Signal all maintenance threads to cancel/stop upfront so an in-flight
  // RocksDB compaction, `AUTO-ANALYZE`, and health heartbeat abort concurrently
  // during shutdown.
  {
    std::lock_guard<std::mutex> aa_lock(auto_analyze_cv_mu_);
    auto_analyze_stop_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> gc_lock(gc_cv_mu_);
    gc_stop_ = true;
    gc_cancel_requested_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> h_lock(health_cv_mu_);
    health_stop_ = true;
  }
  {
    std::lock_guard<std::mutex> pm_lock(partition_maint_cv_mu_);
    partition_maint_stop_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> ao_lock(append_only_maint_cv_mu_);
    append_only_maint_stop_.store(true, std::memory_order_release);
  }
  {
    std::lock_guard<std::mutex> cg_lock(cagg_refresh_cv_mu_);
    cagg_refresh_stop_.store(true, std::memory_order_release);
  }
  auto_analyze_cv_.notify_all();
  gc_cv_.notify_all();
  health_cv_.notify_all();
  partition_maint_cv_.notify_all();
  append_only_maint_cv_.notify_all();
  cagg_refresh_cv_.notify_all();

  // Join all background maintenance threads strictly BEFORE stopping
  // `scheduler_` so any active `L2_OLAP` task observes its stop flag and
  // completes cleanly before worker threads tear down.
  StopHealthThread();
  StopCaggRefreshThread();
  StopAppendOnlyMaintenanceThread();
  StopPartitionMaintenanceThread();
  StopAutoAnalyzeThread();
  StopGcThread();

  if (scheduler_ != nullptr) {
    scheduler_->Stop();
  }
}

ConcurrencyPolicy ResourceScheduler::policy() const noexcept {
  std::lock_guard<std::mutex> lock(policy_mu_);
  return policy_;
}

ResourceSchedulerSnapshot ResourceScheduler::GetSnapshot() const noexcept {
  ResourceSchedulerSnapshot snap;
  snap.policy = policy();

  if (scheduler_ != nullptr) {
    snap.scheduler_stats = scheduler_->GetStats();
  }

  snap.gc_thread_running = gc_thread_running_.load(std::memory_order_acquire);
  snap.auto_analyze_thread_running =
      auto_analyze_thread_running_.load(std::memory_order_acquire);
  snap.partition_maintenance_thread_running =
      partition_maint_thread_running_.load(std::memory_order_acquire);
  snap.append_only_maintenance_thread_running =
      append_only_maint_thread_running_.load(std::memory_order_acquire);
  snap.cagg_refresh_thread_running =
      cagg_refresh_thread_running_.load(std::memory_order_acquire);
  return snap;
}

void ResourceScheduler::GcLoop() {
  const auto interval = std::chrono::milliseconds(
      std::min(policy().gc_interval_ms, kMaxMaintenanceWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(gc_cv_mu_);
      if (gc_cv_.wait_for(lock, interval, [this]() { return gc_stop_; })) {
        break;
      }
    }

    // Release `gc_cv_mu_` strictly before acquiring `gc_run_mu_` so
    // `StopGcThread()` can never deadlock waiting on an active sweep.
    try {
      RunGcNow();
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "gc"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "gc"), KV("msg", "unknown exception"));
    }
  }

  gc_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::AutoAnalyzeLoop() {
  const auto interval = std::chrono::milliseconds(std::min(
      policy().auto_analyze_interval_ms, kMaxMaintenanceWaitIntervalMs));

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
    try {
      RunAutoAnalyzeNow();
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "auto_analyze"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "auto_analyze"), KV("msg", "unknown exception"));
    }
  }

  auto_analyze_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::HealthLoop() {
  const auto interval = std::chrono::milliseconds(
      std::min(config_.health_log_interval_ms, kMaxMaintenanceWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(health_cv_mu_);
      if (health_cv_.wait_for(lock, interval,
                              [this]() { return health_stop_; })) {
        break;
      }
    }

    try {
      if (health_tick_fn_) {
        health_tick_fn_();
      }
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "health"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "health"), KV("msg", "unknown exception"));
    }
  }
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

void ResourceScheduler::StopHealthThread() {
  {
    std::lock_guard<std::mutex> lock(health_cv_mu_);
    health_stop_ = true;
  }

  health_cv_.notify_all();

  if (health_thread_.joinable()) {
    health_thread_.join();
  }
}

void ResourceScheduler::PartitionMaintenanceLoop() {
  const auto interval = std::chrono::milliseconds(std::min(
      policy().partition_maintenance_interval_ms, kMaxMaintenanceWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(partition_maint_cv_mu_);
      if (partition_maint_cv_.wait_for(lock, interval, [this]() {
            return partition_maint_stop_.load(std::memory_order_acquire);
          })) {
        break;
      }
    }

    // Release `partition_maint_cv_mu_` strictly before acquiring
    // `partition_maint_run_mu_` so `StopPartitionMaintenanceThread()` never
    // deadlocks.
    try {
      RunPartitionMaintenanceNow();
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "partition_maintenance"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "partition_maintenance"),
               KV("msg", "unknown exception"));
    }
  }

  partition_maint_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::StopPartitionMaintenanceThread() {
  {
    std::lock_guard<std::mutex> lock(partition_maint_cv_mu_);
    partition_maint_stop_.store(true, std::memory_order_release);
  }

  partition_maint_cv_.notify_all();

  if (partition_maint_thread_.joinable()) {
    partition_maint_thread_.join();
  }
  partition_maint_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::AppendOnlyMaintenanceLoop() {
  const auto interval = std::chrono::milliseconds(std::min(
      policy().append_only_maintenance_interval_ms,
      kMaxMaintenanceWaitIntervalMs));

  while (true) {
    {
      std::unique_lock<std::mutex> lock(append_only_maint_cv_mu_);
      if (append_only_maint_cv_.wait_for(lock, interval, [this]() {
            return append_only_maint_stop_.load(std::memory_order_acquire);
          })) {
        break;
      }
    }

    try {
      RunAppendOnlyMaintenanceNow();
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "append_only_maintenance"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "append_only_maintenance"),
               KV("msg", "unknown exception"));
    }
  }

  append_only_maint_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::StopAppendOnlyMaintenanceThread() {
  {
    std::lock_guard<std::mutex> lock(append_only_maint_cv_mu_);
    append_only_maint_stop_.store(true, std::memory_order_release);
  }

  append_only_maint_cv_.notify_all();

  if (append_only_maint_thread_.joinable()) {
    append_only_maint_thread_.join();
  }
  append_only_maint_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::CaggRefreshLoop() {
  while (true) {
    bool should_run = false;
    {
      std::unique_lock<std::mutex> lock(cagg_refresh_cv_mu_);
      const uint64_t interval_ms =
          cagg_refresh_interval_ms_.load(std::memory_order_acquire);
      const uint64_t seen_gen = cagg_refresh_interval_gen_;
      if (interval_ms == 0) {
        cagg_refresh_cv_.wait(lock, [this, seen_gen]() {
          return cagg_refresh_stop_.load(std::memory_order_acquire) ||
                 cagg_refresh_interval_gen_ != seen_gen;
        });
        if (cagg_refresh_stop_.load(std::memory_order_acquire)) {
          break;
        }
        continue;
      }

      const auto interval = std::chrono::milliseconds(
          std::min(interval_ms, kMaxMaintenanceWaitIntervalMs));
      const bool woke_early =
          cagg_refresh_cv_.wait_for(lock, interval, [this, seen_gen]() {
            return cagg_refresh_stop_.load(std::memory_order_acquire) ||
                   cagg_refresh_interval_gen_ != seen_gen;
          });
      if (cagg_refresh_stop_.load(std::memory_order_acquire)) {
        break;
      }
      should_run = !woke_early;
    }

    if (!should_run) {
      continue;
    }

    try {
      RunCaggRefreshNow();
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "cagg_refresh"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
               KV("loop", "cagg_refresh"), KV("msg", "unknown exception"));
    }
  }

  cagg_refresh_thread_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::StopCaggRefreshThread() {
  {
    std::lock_guard<std::mutex> lock(cagg_refresh_cv_mu_);
    cagg_refresh_stop_.store(true, std::memory_order_release);
  }

  cagg_refresh_cv_.notify_all();

  if (cagg_refresh_thread_.joinable()) {
    cagg_refresh_thread_.join();
  }
  cagg_refresh_thread_running_.store(false, std::memory_order_release);
}

}  // namespace rocksql
