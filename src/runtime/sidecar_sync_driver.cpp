// =============================================================================
// runtime/sidecar_sync_driver.cpp — Shared Sidecar Sync & Task Drain Driver
// =============================================================================

#include "runtime/sidecar_sync_driver.hpp"

#include <utility>

namespace rocksql {

SidecarSyncDriver::SidecarSyncDriver(
    CooperativeScheduler* scheduler, uint64_t sync_fair_key,
    uint64_t compaction_fair_key, std::function<void()> sync_fn,
    std::function<void(uint64_t)> compact_fn) noexcept
    : scheduler_(scheduler),
      sync_fair_key_(sync_fair_key),
      compaction_fair_key_(compaction_fair_key),
      sync_fn_(std::move(sync_fn)),
      compact_fn_(std::move(compact_fn)) {}

SidecarSyncDriver::~SidecarSyncDriver() noexcept {
  StopAndDrain();
}

void SidecarSyncDriver::WakeSync(bool has_active_work) noexcept {
  if (!has_active_work || stopped_.load(std::memory_order_acquire)) {
    return;
  }

  // Record `sync_requested_` strictly BEFORE attempting to claim
  // `sync_scheduled_` (both `seq_cst`). Paired with `RunSyncLoop()`'s `seq_cst`
  // clear of `sync_scheduled_` followed by `seq_cst` load of `sync_requested_`,
  // this Dekker fence prevents ARM64/x86-TSO StoreLoad reordering from ever
  // losing a concurrent commit wakeup.
  sync_requested_.store(true, std::memory_order_seq_cst);

  if (scheduler_ == nullptr || scheduler_->IsStopping()) {
    return;
  }

  if (!sync_scheduled_.exchange(true, std::memory_order_seq_cst)) {
    if (!TryEnterBackgroundTask()) {
      sync_scheduled_.store(false, std::memory_order_seq_cst);
      return;
    }

    const auto st = scheduler_->TrySubmit(
        WorkloadTier::L1_INTERACTIVE, [this]() { RunSyncLoop(); },
        sync_fair_key_,
        /*bypass_queue_cap=*/true);
    if (st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
      sync_scheduled_.store(false, std::memory_order_seq_cst);
      ExitBackgroundTask();
    }
  }
}

bool SidecarSyncDriver::ScheduleCompactionIfIdle(uint64_t safe_gc_ts) noexcept {
  if (stopped_.load(std::memory_order_acquire) || scheduler_ == nullptr ||
      scheduler_->IsStopping()) {
    return false;
  }

  if (!compaction_scheduled_.exchange(true, std::memory_order_seq_cst)) {
    if (!TryEnterBackgroundTask()) {
      compaction_scheduled_.store(false, std::memory_order_seq_cst);
      return false;
    }

    const auto st = scheduler_->TrySubmit(
        WorkloadTier::L2_OLAP,
        [this, safe_gc_ts]() { RunCompactionPass(safe_gc_ts); },
        compaction_fair_key_, /*bypass_queue_cap=*/true);
    if (st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
      compaction_scheduled_.store(false, std::memory_order_seq_cst);
      ExitBackgroundTask();
      return false;
    }
    return true;
  }

  return false;
}

bool SidecarSyncDriver::TrySubmitBackgroundTask(
    WorkloadTier tier, std::function<void()> task, uint64_t fair_key,
    bool bypass_queue_cap) noexcept {
  if (!task || stopped_.load(std::memory_order_acquire) ||
      scheduler_ == nullptr || scheduler_->IsStopping()) {
    return false;
  }

  if (!TryEnterBackgroundTask()) {
    return false;
  }

  const auto st = scheduler_->TrySubmit(
      tier,
      [this, fn = std::move(task)]() mutable {
        struct TaskGuard {
          SidecarSyncDriver* self;
          ~TaskGuard() noexcept { self->ExitBackgroundTask(); }
        } guard{this};

        if (!stopped_.load(std::memory_order_acquire)) {
          fn();
        }
      },
      fair_key, bypass_queue_cap);
  if (st != CooperativeScheduler::SubmitStatus::ACCEPTED) {
    ExitBackgroundTask();
    return false;
  }

  return true;
}

void SidecarSyncDriver::StopAndDrain() noexcept {
  // Serialize `stopped_ = true` under `task_mu_` so any concurrent
  // `TryEnterBackgroundTask()` either observes `stopped_ == true` and refuses
  // entry, or incremented `in_flight_tasks_` strictly before we wait below.
  std::unique_lock<std::mutex> lock(task_mu_);
  stopped_.store(true, std::memory_order_release);
  task_cv_.wait(lock, [this]() { return in_flight_tasks_ == 0; });
}

void SidecarSyncDriver::RunSyncLoop() noexcept {
  struct TaskGuard {
    SidecarSyncDriver* self;
    ~TaskGuard() noexcept { self->ExitBackgroundTask(); }
  } guard{this};

  while (true) {
    while (!stopped_.load(std::memory_order_acquire) &&
           sync_requested_.exchange(false, std::memory_order_seq_cst)) {
      if (sync_fn_) {
        sync_fn_();
      }
    }

    // Total-order Dekker clear + re-check: if a producer set `sync_requested_`
    // right before we cleared `sync_scheduled_`, re-claim `sync_scheduled_`
    // inline and drain the follow-up wake without another scheduler hop.
    sync_scheduled_.store(false, std::memory_order_seq_cst);

    if (!stopped_.load(std::memory_order_acquire) &&
        sync_requested_.load(std::memory_order_seq_cst) &&
        !sync_scheduled_.exchange(true, std::memory_order_seq_cst)) {
      continue;
    }

    break;
  }
}

void SidecarSyncDriver::RunCompactionPass(uint64_t safe_gc_ts) noexcept {
  struct TaskGuard {
    SidecarSyncDriver* self;
    ~TaskGuard() noexcept {
      self->compaction_scheduled_.store(false, std::memory_order_seq_cst);
      self->ExitBackgroundTask();
    }
  } guard{this};

  if (stopped_.load(std::memory_order_acquire)) {
    return;
  }

  if (compact_fn_) {
    compact_fn_(safe_gc_ts);
  }
}

bool SidecarSyncDriver::TryEnterBackgroundTask() noexcept {
  std::lock_guard<std::mutex> lock(task_mu_);
  if (stopped_.load(std::memory_order_acquire)) {
    return false;
  }
  ++in_flight_tasks_;
  return true;
}

void SidecarSyncDriver::ExitBackgroundTask() noexcept {
  std::lock_guard<std::mutex> lock(task_mu_);
  if (in_flight_tasks_ > 0) {
    --in_flight_tasks_;
  }
  if (in_flight_tasks_ == 0) {
    task_cv_.notify_all();
  }
}

}  // namespace rocksql
