// =============================================================================
// server/resource_scheduler.cpp — Unified Database Concurrency & Maintenance
//                                 Coordinator Implementation
// =============================================================================

#include "server/resource_scheduler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <utility>

#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/logging.hpp"

namespace rocksql {
namespace {

// Cap wait duration to 365 days so extreme interval values near `UINT64_MAX`
// cannot overflow `steady_clock::duration` inside libc++/libstdc++.
constexpr uint64_t kMaxMaintenanceWaitIntervalMs =
    uint64_t{365} * 24 * 3600 * 1000;

struct TaskDescriptor {
  const char* name;
  bool dispatch_on_l2_olap;
};

constexpr std::array<TaskDescriptor,
                     static_cast<size_t>(MaintenanceTaskId::kCount)>
    kTaskDescriptors{{
        {"auto_analyze", true},
        {"health", false},
        {"partition_maintenance", true},
        {"append_only_maintenance", true},
        {"cagg_refresh", true},
    }};

static_assert(static_cast<size_t>(MaintenanceTaskId::AUTO_ANALYZE) == 0);
static_assert(static_cast<size_t>(MaintenanceTaskId::HEALTH_SUMMARY) == 1);
static_assert(static_cast<size_t>(MaintenanceTaskId::PARTITION_MAINT) == 2);
static_assert(static_cast<size_t>(MaintenanceTaskId::APPEND_ONLY_MAINT) == 3);
static_assert(static_cast<size_t>(MaintenanceTaskId::CAGG_REFRESH) == 4);
static_assert(static_cast<size_t>(MaintenanceTaskId::kCount) == 5);

std::chrono::milliseconds ClampMaintenanceInterval(
    uint64_t interval_ms) noexcept {
  return std::chrono::milliseconds(
      std::min(interval_ms, kMaxMaintenanceWaitIntervalMs));
}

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

// Emits a per-task throttled warning when an `L2_OLAP` maintenance submission
// is dropped outside shutdown.
void LogSubmitDropped(MaintenanceTaskId id,
                      CooperativeScheduler::SubmitStatus submit_st) {
  const char* reason =
      submit_st == CooperativeScheduler::SubmitStatus::QUEUE_FULL ? "queue_full"
                                                                  : "rejected";
  switch (id) {
    case MaintenanceTaskId::AUTO_ANALYZE:
      RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "auto_analyze_submit_dropped",
                          KV("reason", reason));
      break;
    case MaintenanceTaskId::PARTITION_MAINT:
      RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000,
                          "partition_maintenance_submit_dropped",
                          KV("reason", reason));
      break;
    case MaintenanceTaskId::APPEND_ONLY_MAINT:
      RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000,
                          "append_only_maintenance_submit_dropped",
                          KV("reason", reason));
      break;
    case MaintenanceTaskId::CAGG_REFRESH:
      RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "cagg_refresh_submit_dropped",
                          KV("reason", reason));
      break;
    case MaintenanceTaskId::HEALTH_SUMMARY:
    case MaintenanceTaskId::kCount:
      break;
  }
}

}  // namespace

ResourceScheduler::ResourceScheduler(const DbConfig& config,
                                     ConcurrencyPolicy policy)
    : config_(config),
      policy_(policy),
      scheduler_(std::make_unique<CooperativeScheduler>(
          BuildSchedulerConfig(policy_))) {
  for (size_t i = 0; i < kPeriodicTaskCount; ++i) {
    tasks_[i].name = kTaskDescriptors[i].name;
    tasks_[i].dispatch_on_l2_olap = kTaskDescriptors[i].dispatch_on_l2_olap;
    if (tasks_[i].dispatch_on_l2_olap && scheduler_ != nullptr) {
      tasks_[i].fair_key = scheduler_->NextFairKey();
    }
  }
}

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
  maintenance_started_ = true;

  const ConcurrencyPolicy cur_policy = policy();
  const std::array<uint64_t, kPeriodicTaskCount> intervals{{
      cur_policy.auto_analyze_interval_ms,
      config_.health_log_interval_ms,
      cur_policy.partition_maintenance_interval_ms,
      cur_policy.append_only_maintenance_interval_ms,
      cur_policy.cagg_refresh_interval_ms,
  }};
  std::array<std::function<void()>, kPeriodicTaskCount> tick_fns{{
      std::move(auto_analyze_tick_fn),
      std::move(health_tick_fn),
      std::move(partition_maint_tick_fn),
      std::move(append_only_maint_tick_fn),
      std::move(cagg_refresh_tick_fn),
  }};

  const auto now = std::chrono::steady_clock::now();
  bool any_periodic_enabled = false;
  {
    std::lock_guard<std::mutex> coord_lk(maint_coord_mu_);
    for (size_t i = 0; i < kPeriodicTaskCount; ++i) {
      auto& slot = tasks_[i];
      slot.tick_fn = std::move(tick_fns[i]);
      const bool has_fn = static_cast<bool>(slot.tick_fn);
      slot.has_tick_fn.store(has_fn, std::memory_order_release);
      slot.interval_ms.store(intervals[i], std::memory_order_release);
      if (has_fn && intervals[i] > 0) {
        slot.next_due = now + ClampMaintenanceInterval(intervals[i]);
        any_periodic_enabled = true;
      }
    }
  }

  if (cur_policy.gc_interval_ms > 0 && gc_tick_fn_) {
    gc_thread_running_.store(true, std::memory_order_release);
    gc_thread_ = std::thread([this]() { GcLoop(); });
  }

  if (any_periodic_enabled) {
    maint_coord_running_.store(true, std::memory_order_release);
    maint_coord_thread_ = std::thread([this]() { MaintCoordinatorLoop(); });
  }
}

void ResourceScheduler::RunGcNow() {
  std::lock_guard<std::mutex> lock(gc_run_mu_);
  if (gc_tick_fn_) {
    gc_tick_fn_();
  }
}

void ResourceScheduler::RunNow(MaintenanceTaskId id) {
  const size_t idx = ToIndex(id);
  if (idx >= kPeriodicTaskCount) {
    return;
  }

  if (tasks_[idx].dispatch_on_l2_olap) {
    SubmitAndWaitL2(id);
  } else {
    RunInlineWithGuard(id);
  }
}

void ResourceScheduler::SetCaggRefreshIntervalMs(uint64_t interval_ms) {
  std::lock_guard<std::mutex> lifecycle_lk(lifecycle_mu_);
  {
    std::lock_guard<std::mutex> p_lk(policy_mu_);
    policy_.cagg_refresh_interval_ms = interval_ms;
  }

  auto& slot = tasks_[ToIndex(MaintenanceTaskId::CAGG_REFRESH)];
  {
    std::lock_guard<std::mutex> coord_lk(maint_coord_mu_);
    slot.interval_ms.store(interval_ms, std::memory_order_release);
    if (interval_ms > 0) {
      slot.next_due = std::chrono::steady_clock::now() +
                      ClampMaintenanceInterval(interval_ms);
    }
    ++maint_coord_gen_;
  }
  maint_coord_cv_.notify_all();

  if (interval_ms > 0 && maintenance_started_ && !stopped_ &&
      slot.has_tick_fn.load(std::memory_order_acquire) &&
      !maint_coord_thread_.joinable()) {
    maint_coord_running_.store(true, std::memory_order_release);
    maint_coord_thread_ = std::thread([this]() { MaintCoordinatorLoop(); });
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

  // Step 1: Signal coordinator, all periodic task stop flags, and GC upfront
  // so in-flight compactions and `L2_OLAP` maintenance passes abort together.
  {
    std::lock_guard<std::mutex> coord_lk(maint_coord_mu_);
    maint_stop_ = true;
    for (auto& slot : tasks_) {
      slot.stop_flag.store(true, std::memory_order_release);
    }
  }
  {
    std::lock_guard<std::mutex> gc_lock(gc_cv_mu_);
    gc_stop_ = true;
    gc_cancel_requested_.store(true, std::memory_order_release);
  }
  maint_coord_cv_.notify_all();
  gc_cv_.notify_all();

  // Step 2: Join `maint_coord_thread_` first so no new async `L2_OLAP` task can
  // be submitted or increment `active_async_l2_tasks_` after this barrier.
  if (maint_coord_thread_.joinable()) {
    maint_coord_thread_.join();
  }
  maint_coord_running_.store(false, std::memory_order_release);

  // Step 3: Drain every already-accepted async `L2_OLAP` periodic task before
  // tearing down `scheduler_`.
  DrainAsyncL2Tasks();

  // Step 4: Join dedicated GC thread.
  if (gc_thread_.joinable()) {
    gc_thread_.join();
  }
  gc_thread_running_.store(false, std::memory_order_release);

  // Step 5: Stop `CooperativeScheduler` strictly last so worker threads finish
  // any pending `DoneGuard` notifications before `*this` can be destroyed.
  if (scheduler_ != nullptr) {
    scheduler_->Stop();
  }
}

ConcurrencyPolicy ResourceScheduler::policy() const noexcept {
  std::lock_guard<std::mutex> lock(policy_mu_);
  return policy_;
}

bool ResourceScheduler::IsTaskRunning(MaintenanceTaskId id) const noexcept {
  const auto& slot = tasks_[ToIndex(id)];
  return maint_coord_running_.load(std::memory_order_acquire) &&
         slot.has_tick_fn.load(std::memory_order_acquire) &&
         slot.interval_ms.load(std::memory_order_acquire) > 0;
}

ResourceSchedulerSnapshot ResourceScheduler::GetSnapshot() const noexcept {
  ResourceSchedulerSnapshot snap;
  snap.policy = policy();

  if (scheduler_ != nullptr) {
    snap.scheduler_stats = scheduler_->GetStats();
  }

  snap.gc_thread_running = gc_thread_running_.load(std::memory_order_acquire);
  snap.auto_analyze_thread_running =
      IsTaskRunning(MaintenanceTaskId::AUTO_ANALYZE);
  snap.partition_maintenance_thread_running =
      IsTaskRunning(MaintenanceTaskId::PARTITION_MAINT);
  snap.append_only_maintenance_thread_running =
      IsTaskRunning(MaintenanceTaskId::APPEND_ONLY_MAINT);
  snap.cagg_refresh_thread_running =
      IsTaskRunning(MaintenanceTaskId::CAGG_REFRESH);
  return snap;
}

void ResourceScheduler::GcLoop() {
  const auto interval = ClampMaintenanceInterval(policy().gc_interval_ms);

  while (true) {
    {
      std::unique_lock<std::mutex> lock(gc_cv_mu_);
      if (gc_cv_.wait_for(lock, interval, [this]() { return gc_stop_; })) {
        break;
      }
    }

    // Release `gc_cv_mu_` strictly before acquiring `gc_run_mu_` so `Stop()`
    // can never deadlock waiting on an active sweep.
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

void ResourceScheduler::MaintCoordinatorLoop() {
  while (true) {
    std::array<bool, kPeriodicTaskCount> due{};
    bool has_due = false;

    {
      std::unique_lock<std::mutex> lock(maint_coord_mu_);
      const uint64_t seen_gen = maint_coord_gen_;

      // Find the earliest deadline across all enabled periodic slots.
      bool has_enabled = false;
      std::chrono::steady_clock::time_point earliest_due{};
      for (size_t i = 0; i < kPeriodicTaskCount; ++i) {
        const auto& slot = tasks_[i];
        if (!slot.has_tick_fn.load(std::memory_order_acquire)) {
          continue;
        }
        if (slot.interval_ms.load(std::memory_order_acquire) == 0) {
          continue;
        }
        if (!has_enabled || slot.next_due < earliest_due) {
          has_enabled = true;
          earliest_due = slot.next_due;
        }
      }

      if (maint_stop_) {
        break;
      }

      if (!has_enabled) {
        maint_coord_cv_.wait(lock, [this, seen_gen]() {
          return maint_stop_ || maint_coord_gen_ != seen_gen;
        });
        if (maint_stop_) {
          break;
        }
        continue;
      }

      const bool woke_early =
          maint_coord_cv_.wait_until(lock, earliest_due, [this, seen_gen]() {
            return maint_stop_ || maint_coord_gen_ != seen_gen;
          });
      if (maint_stop_) {
        break;
      }
      if (woke_early) {
        // A task interval changed dynamically; recompute the earliest deadline.
        continue;
      }

      const auto now = std::chrono::steady_clock::now();
      for (size_t i = 0; i < kPeriodicTaskCount; ++i) {
        auto& slot = tasks_[i];
        if (!slot.has_tick_fn.load(std::memory_order_acquire)) {
          continue;
        }
        const uint64_t interval_ms =
            slot.interval_ms.load(std::memory_order_acquire);
        if (interval_ms == 0) {
          continue;
        }
        if (slot.next_due <= now) {
          due[i] = true;
          has_due = true;
          slot.next_due = now + ClampMaintenanceInterval(interval_ms);
        }
      }
    }

    if (!has_due) {
      continue;
    }

    // Dispatch outside `maint_coord_mu_` so neither `TrySubmit()` nor inline
    // `HEALTH_SUMMARY` blocks dynamic interval updates or `Stop()`.
    for (size_t i = 0; i < kPeriodicTaskCount; ++i) {
      if (!due[i]) {
        continue;
      }
      auto& slot = tasks_[i];
      if (slot.stop_flag.load(std::memory_order_acquire)) {
        break;
      }
      if (slot.interval_ms.load(std::memory_order_acquire) == 0) {
        continue;
      }

      const auto id = static_cast<MaintenanceTaskId>(i);
      if (slot.dispatch_on_l2_olap) {
        TryDispatchAsyncL2(id);
      } else {
        RunInlineWithGuard(id);
      }
    }
  }

  maint_coord_running_.store(false, std::memory_order_release);
}

void ResourceScheduler::TryDispatchAsyncL2(MaintenanceTaskId id) {
  auto& slot = tasks_[ToIndex(id)];

  // Coalesce overlapping timer ticks for the same task slot.
  if (slot.in_flight.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  if (slot.stop_flag.load(std::memory_order_acquire) ||
      !slot.has_tick_fn.load(std::memory_order_acquire) ||
      scheduler_ == nullptr || scheduler_->IsStopping()) {
    slot.in_flight.store(false, std::memory_order_release);
    return;
  }

  active_async_l2_tasks_.fetch_add(1, std::memory_order_acq_rel);

  const auto submit_st = scheduler_->TrySubmit(
      WorkloadTier::L2_OLAP,
      [this, id]() {
        auto& task_slot = tasks_[ToIndex(id)];
        struct DoneGuard {
          ResourceScheduler* self;
          PeriodicTaskSlot* slot;
          ~DoneGuard() noexcept {
            // Clear `in_flight` before decrementing `active_async_l2_tasks_`
            // so `Stop()`'s drain barrier observes both transitions.
            slot->in_flight.store(false, std::memory_order_release);
            self->DecrementAsyncL2Task();
          }
        } guard{this, &task_slot};

        if (task_slot.stop_flag.load(std::memory_order_acquire)) {
          return;
        }

        // Skip non-blockingly when a manual `RunNow()` / `RunSerialized()` call
        // already owns `run_mu`, preventing an `L2_OLAP` worker from holding a
        // compute token while waiting behind `SubmitAndWaitL2()`.
        std::unique_lock<std::mutex> run_lk(task_slot.run_mu, std::try_to_lock);
        if (!run_lk.owns_lock()) {
          return;
        }

        if (task_slot.stop_flag.load(std::memory_order_acquire) ||
            !task_slot.tick_fn) {
          return;
        }

        try {
          task_slot.tick_fn();
        } catch (const std::exception& ex) {
          RSQL_LOG(
              OPS, ERROR, "maintenance_loop_uncaught_exception",
              KV("loop", task_slot.name),
              KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
        } catch (...) {
          RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
                   KV("loop", task_slot.name), KV("msg", "unknown exception"));
        }
      },
      slot.fair_key, /*bypass_queue_cap=*/true);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    slot.in_flight.store(false, std::memory_order_release);
    DecrementAsyncL2Task();

    const bool stopping =
        slot.stop_flag.load(std::memory_order_acquire) ||
        submit_st == CooperativeScheduler::SubmitStatus::STOPPING;
    if (!stopping) {
      LogSubmitDropped(id, submit_st);
    }
  }
}

void ResourceScheduler::RunInlineWithGuard(MaintenanceTaskId id) {
  auto& slot = tasks_[ToIndex(id)];
  if (!slot.has_tick_fn.load(std::memory_order_acquire) ||
      slot.stop_flag.load(std::memory_order_acquire)) {
    return;
  }

  std::unique_lock<std::mutex> run_lk(slot.run_mu);
  if (!slot.tick_fn || slot.stop_flag.load(std::memory_order_acquire)) {
    return;
  }

  try {
    slot.tick_fn();
  } catch (const std::exception& ex) {
    RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
             KV("loop", slot.name),
             KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
  } catch (...) {
    RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception",
             KV("loop", slot.name), KV("msg", "unknown exception"));
  }
}

void ResourceScheduler::SubmitAndWaitL2(MaintenanceTaskId id) {
  auto& slot = tasks_[ToIndex(id)];
  std::unique_lock<std::mutex> lock(slot.run_mu);
  if (!slot.tick_fn || slot.stop_flag.load(std::memory_order_acquire)) {
    return;
  }

  if (scheduler_ == nullptr || scheduler_->IsStopping()) {
    return;
  }

  // Dispatch onto `CooperativeScheduler` at `WorkloadTier::L2_OLAP` so
  // background maintenance executes strictly inside `olap_max_cores` and
  // yields cooperatively to waiting `L0_OLTP` queries.
  struct CompletionState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
  };
  auto completion = std::make_shared<CompletionState>();

  const auto submit_st = scheduler_->TrySubmit(
      WorkloadTier::L2_OLAP,
      [this, id, completion]() {
        auto& task_slot = tasks_[ToIndex(id)];
        struct DoneGuard {
          std::shared_ptr<CompletionState> st;
          ~DoneGuard() noexcept {
            std::lock_guard<std::mutex> lk(st->mu);
            st->done = true;
            st->cv.notify_all();
          }
        } guard{completion};

        if (!task_slot.stop_flag.load(std::memory_order_acquire)) {
          task_slot.tick_fn();
        }
      },
      slot.fair_key, /*bypass_queue_cap=*/true);

  if (submit_st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    const bool stopping =
        slot.stop_flag.load(std::memory_order_acquire) ||
        submit_st == CooperativeScheduler::SubmitStatus::STOPPING;
    lock.unlock();
    if (!stopping) {
      LogSubmitDropped(id, submit_st);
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

void ResourceScheduler::DecrementAsyncL2Task() noexcept {
  if (active_async_l2_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    // Acquire and release `async_drain_mu_` after the `1 -> 0` transition so
    // `DrainAsyncL2Tasks()` cannot miss a wakeup between checking the predicate
    // and entering `wait()`, then notify strictly outside `async_drain_mu_`.
    { std::lock_guard<std::mutex> lk(async_drain_mu_); }
    async_drain_cv_.notify_all();
  }
}

void ResourceScheduler::DrainAsyncL2Tasks() {
  if (active_async_l2_tasks_.load(std::memory_order_acquire) == 0) {
    return;
  }

  ScopedBlockingWait blocking_wait;
  std::unique_lock<std::mutex> lk(async_drain_mu_);
  async_drain_cv_.wait(lk, [this]() {
    return active_async_l2_tasks_.load(std::memory_order_acquire) == 0;
  });
}

}  // namespace rocksql
