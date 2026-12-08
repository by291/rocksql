// =============================================================================
// common/cooperative_scheduler.cpp — Unified Core-Aligned MLFQ Scheduler
// =============================================================================
//
// Implements `rocksql::CooperativeScheduler` with strict lock-hierarchy,
// non-blocking blocking-wait exit, zero-wait thread reaping, and cache-line-
// aligned cooperative yield signaling.
// =============================================================================

#include "common/cooperative_scheduler.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "common/blocking_wait_scope.hpp"
#include "common/session_activity.hpp"

namespace rocksql {
namespace {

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

thread_local WorkerTlsState g_tls_state{};

// RAII binder installed at the top of each `CooperativeScheduler` worker loop.
struct ScopedWorkerTlsGuard {
  WorkerTlsState prev{};

  ScopedWorkerTlsGuard(CooperativeScheduler* sched, bool is_control) noexcept
      : prev(g_tls_state) {
    g_tls_state.scheduler = sched;
    g_tls_state.current_tier = is_control ? WorkloadTier::L0_TXN_CONTROL
                                          : WorkloadTier::L0_OLTP;
    g_tls_state.holding_token = false;
    g_tls_state.is_l0_control_reserved = is_control;
    g_tls_state.in_parallel_worker = false;
  }

  ~ScopedWorkerTlsGuard() noexcept { g_tls_state = prev; }

  ScopedWorkerTlsGuard(const ScopedWorkerTlsGuard&) = delete;
  ScopedWorkerTlsGuard& operator=(const ScopedWorkerTlsGuard&) = delete;
};

// RAII recursion guard preventing nested `RunParallel()` calls from re-entering
// the scheduler queue and self-deadlocking.
struct ScopedParallelWorkerGuard {
  bool prev = false;

  ScopedParallelWorkerGuard() noexcept : prev(g_tls_state.in_parallel_worker) {
    g_tls_state.in_parallel_worker = true;
  }

  ~ScopedParallelWorkerGuard() noexcept {
    g_tls_state.in_parallel_worker = prev;
  }

  ScopedParallelWorkerGuard(const ScopedParallelWorkerGuard&) = delete;
  ScopedParallelWorkerGuard& operator=(const ScopedParallelWorkerGuard&) =
      delete;
};

// Shared synchronization block for one `RunParallel` batch. Heap-allocated via
// `std::shared_ptr` so helper threads finishing as `done_cv` wakes the caller
// never touch a destroyed stack frame.
struct ParallelTaskGroup {
  const std::function<Status(uint32_t)>* worker_fn = nullptr;
  const std::function<Status()>* check_cancelled = nullptr;
  uint32_t total_workers = 0;

  std::atomic<uint32_t> next_worker_id{1};
  std::atomic<bool> failed{false};

  std::mutex err_mu;
  Status first_error = Status::Ok();

  std::mutex done_mu;
  std::condition_variable done_cv;
  uint32_t remaining_tasks = 0;

  void RecordFailure(Status st) {
    {
      std::lock_guard<std::mutex> lk(err_mu);
      if (first_error.ok()) {
        first_error = std::move(st);
      }
    }
    failed.store(true, std::memory_order_release);
  }

  void RunWorkerSlot(uint32_t worker_id) {
    if (failed.load(std::memory_order_acquire)) {
      return;
    }

    if (check_cancelled != nullptr && *check_cancelled) {
      if (Status cancel_st = (*check_cancelled)(); !cancel_st.ok()) {
        RecordFailure(std::move(cancel_st));
        return;
      }
    }

    try {
      Status st = (*worker_fn)(worker_id);
      if (!st.ok()) {
        RecordFailure(std::move(st));
      }
    } catch (const std::exception& ex) {
      RecordFailure(Status::Error(
          SqlState::INTERNAL_ERROR,
          std::string("CooperativeScheduler worker threw exception: ") +
              ex.what()));
    } catch (...) {
      RecordFailure(Status::Error(
          SqlState::INTERNAL_ERROR,
          "CooperativeScheduler worker threw unknown exception"));
    }
  }
};

std::chrono::milliseconds ResolveIdleTimeout(uint64_t timeout_ms) noexcept {
  // Clamp to a 100-year upper bound so `steady_clock::now() + timeout` inside
  // `wait_for` cannot overflow `int64_t` nanoseconds on extreme configs.
  constexpr uint64_t kMaxTimeoutMs = uint64_t{100} * 365 * 24 * 3600 * 1000;
  return std::chrono::milliseconds(std::min(timeout_ms, kMaxTimeoutMs));
}

}  // namespace

// -----------------------------------------------------------------------------
// WorkloadTier Helpers
// -----------------------------------------------------------------------------

const char* WorkloadTierName(WorkloadTier tier) noexcept {
  switch (tier) {
    case WorkloadTier::L0_TXN_CONTROL:
      return "L0_TXN_CONTROL";
    case WorkloadTier::L0_OLTP:
      return "L0_OLTP";
    case WorkloadTier::L1_INTERACTIVE:
      return "L1_INTERACTIVE";
    case WorkloadTier::L2_OLAP:
      return "L2_OLAP";
  }
  return "L0_OLTP";
}

// -----------------------------------------------------------------------------
// FairRing (Per-Query DRR Round-Robin Queue)
// -----------------------------------------------------------------------------

void CooperativeScheduler::FairRing::Push(uint64_t fair_key,
                                          std::function<void()> task) {
  for (FairSlot& slot : active_slots) {
    if (slot.fair_key == fair_key) {
      slot.tasks.push_back(std::move(task));
      ++queued_count;
      return;
    }
  }

  FairSlot slot;
  slot.fair_key = fair_key;
  slot.tasks.push_back(std::move(task));
  active_slots.push_back(std::move(slot));
  ++queued_count;
}

bool CooperativeScheduler::FairRing::Pop(std::function<void()>* out_task) {
  if (queued_count == 0 || active_slots.empty()) {
    return false;
  }

  if (rr_cursor >= active_slots.size()) {
    rr_cursor = 0;
  }

  const size_t n = active_slots.size();
  for (size_t probe = 0; probe < n; ++probe) {
    const size_t idx = (rr_cursor + probe) % active_slots.size();
    FairSlot& slot = active_slots[idx];
    if (slot.tasks.empty()) {
      continue;
    }

    *out_task = std::move(slot.tasks.front());
    slot.tasks.pop_front();
    --queued_count;

    if (slot.tasks.empty()) {
      active_slots.erase(active_slots.begin() +
                         static_cast<std::ptrdiff_t>(idx));
      if (!active_slots.empty()) {
        rr_cursor = idx % active_slots.size();
      } else {
        rr_cursor = 0;
      }
    } else {
      rr_cursor = (idx + 1) % active_slots.size();
    }
    return true;
  }

  return false;
}

// -----------------------------------------------------------------------------
// Configuration Resolution & Lifecycle
// -----------------------------------------------------------------------------

CooperativeScheduler::ResolvedLimits CooperativeScheduler::ResolveConfig(
    const CooperativeSchedulerConfig& cfg) noexcept {
  ResolvedLimits out;

  const uint32_t hw = std::thread::hardware_concurrency();
  out.compute_cores =
      (cfg.compute_cores > 0) ? cfg.compute_cores : std::max<uint32_t>(4u, hw);

  if (cfg.max_threads > 0) {
    out.max_threads = std::max(cfg.max_threads, out.compute_cores);
  } else {
    const uint64_t scaled = uint64_t{out.compute_cores} * 8u;
    out.max_threads = static_cast<uint32_t>(std::min<uint64_t>(
        std::max<uint64_t>(scaled, 64u), std::numeric_limits<uint32_t>::max()));
  }

  const uint32_t default_olap = std::max<uint32_t>(1u, out.compute_cores / 2u);
  out.olap_max_cores =
      (cfg.olap_max_cores > 0)
          ? std::clamp<uint32_t>(cfg.olap_max_cores, 1u, out.compute_cores)
          : std::clamp<uint32_t>(default_olap, 1u, out.compute_cores);

  const uint32_t default_interactive = std::max<uint32_t>(
      out.olap_max_cores, (out.compute_cores * 3u + 3u) / 4u);
  out.interactive_max_cores =
      (cfg.interactive_max_cores > 0)
          ? std::clamp<uint32_t>(cfg.interactive_max_cores, out.olap_max_cores,
                                 out.compute_cores)
          : std::clamp<uint32_t>(default_interactive, out.olap_max_cores,
                                 out.compute_cores);

  out.l0_control_reserved_threads =
      (cfg.l0_control_reserved_threads > 0)
          ? cfg.l0_control_reserved_threads
          : std::max<uint32_t>(2u, out.compute_cores / 2u);

  // Control lane elastic blocking compensation scales up to 4x reserved slots,
  // saturating cleanly on 32-bit overflow.
  const uint64_t ctrl_cap = uint64_t{out.l0_control_reserved_threads} * 4u;
  out.control_max_threads = static_cast<uint32_t>(
      std::min<uint64_t>(ctrl_cap, std::numeric_limits<uint32_t>::max()));

  out.max_queued_tasks =
      (cfg.max_queued_tasks > 0) ? cfg.max_queued_tasks : 4096u;
  out.idle_shrink_timeout = ResolveIdleTimeout(cfg.idle_shrink_timeout_ms);
  return out;
}

CooperativeScheduler::CooperativeScheduler(CooperativeSchedulerConfig cfg) {
  const ResolvedLimits lim = ResolveConfig(cfg);
  compute_cores_ = lim.compute_cores;
  max_threads_ = lim.max_threads;
  olap_max_cores_ = lim.olap_max_cores;
  interactive_max_cores_ = lim.interactive_max_cores;
  l0_control_reserved_threads_ = lim.l0_control_reserved_threads;
  control_max_threads_ = lim.control_max_threads;
  max_queued_tasks_ = lim.max_queued_tasks;
  idle_shrink_timeout_ = lim.idle_shrink_timeout;

  SyncHotCountersLocked();

  if (!cfg.lazy_start) {
    EnsureStarted();
  }
}

CooperativeScheduler::~CooperativeScheduler() { Stop(); }

void CooperativeScheduler::EnsureStarted() {
  std::vector<SpawnTicket> tickets;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_ || started_) {
      return;
    }
    ReserveInitialCoreThreadsLocked(&tickets);
  }

  for (const SpawnTicket& ticket : tickets) {
    if (!FinishSpawnWorker(ticket)) {
      Stop();
      throw std::system_error(
          std::make_error_code(std::errc::resource_unavailable_try_again),
          "CooperativeScheduler failed to spawn permanent core thread");
    }
  }
}

void CooperativeScheduler::Stop() {
  std::lock_guard<std::mutex> stop_lk(stop_mu_);
  if (stopped_) {
    return;
  }

  {
    std::unique_lock<std::mutex> lk(mu_);
    stopping_ = true;
    stopping_atomic_.store(true, std::memory_order_release);

    // Wait for any in-flight spawns or worker-side reaps started before
    // `stopping_ = true` so `workers_` contains every live or retiring handle.
    lifecycle_cv_.wait(lk, [this]() {
      return pending_spawns_ == 0 && pending_reaps_ == 0;
    });
    exited_worker_ids_.clear();
  }

  // Wake all sleeping workers AND all cooperatively yielded workers so every
  // thread unwinds and drains queued tasks cleanly.
  general_cv_.notify_all();
  control_cv_.notify_all();
  resume_cv_.notify_all();

  std::list<WorkerSlot> to_join;
  {
    std::lock_guard<std::mutex> tlk(threads_mu_);
    to_join.swap(workers_);
  }

  for (WorkerSlot& slot : to_join) {
    if (slot.thread.joinable()) {
      slot.thread.join();
    }
  }

  stopped_ = true;
}

void CooperativeScheduler::ReconfigureLimits(
    const CooperativeSchedulerConfig& cfg) {
  const ResolvedLimits lim = ResolveConfig(cfg);
  std::vector<SpawnTicket> new_core_tickets;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_) {
      return;
    }

    compute_cores_ = lim.compute_cores;
    max_threads_ = lim.max_threads;
    olap_max_cores_ = lim.olap_max_cores;
    interactive_max_cores_ = lim.interactive_max_cores;
    l0_control_reserved_threads_ = lim.l0_control_reserved_threads;
    control_max_threads_ = lim.control_max_threads;
    max_queued_tasks_ = lim.max_queued_tasks;
    idle_shrink_timeout_ = lim.idle_shrink_timeout;

    SyncHotCountersLocked();

    if (started_ && live_core_threads_ < compute_cores_) {
      const uint32_t needed = compute_cores_ - live_core_threads_;
      new_core_tickets.reserve(needed);
      while (live_core_threads_ < compute_cores_) {
        new_core_tickets.push_back(ReserveWorkerSlotLocked(
            /*is_control=*/false, /*is_core=*/true,
            /*count_as_elastic=*/false));
      }
    }
  }

  for (const SpawnTicket& ticket : new_core_tickets) {
    (void)FinishSpawnWorker(ticket);
  }

  general_cv_.notify_all();
  control_cv_.notify_all();
  resume_cv_.notify_all();
}

// -----------------------------------------------------------------------------
// Static / Lock-Free Queries & Stats
// -----------------------------------------------------------------------------

bool CooperativeScheduler::InParallelWorker() noexcept {
  return g_tls_state.in_parallel_worker;
}

uint32_t CooperativeScheduler::RecommendedParallelWorkers(
    WorkloadTier tier, uint32_t requested_max) const noexcept {
  (void)tier;
  const uint32_t olap_cap = std::max<uint32_t>(
      1u, hot_state_.olap_max_cores.load(std::memory_order_relaxed));
  if (requested_max <= 1u) {
    return 1u;
  }
  return std::min(requested_max, olap_cap);
}

bool CooperativeScheduler::IsOverCoreCapFast(
    WorkloadTier current_tier) const noexcept {
  if (current_tier < WorkloadTier::L1_INTERACTIVE) {
    return false;
  }

  const uint32_t active_compute =
      hot_state_.active_compute.load(std::memory_order_relaxed);
  const uint32_t compute_cores =
      hot_state_.compute_cores.load(std::memory_order_relaxed);
  if (active_compute > compute_cores) {
    return true;
  }

  const uint32_t active_l2 =
      hot_state_.active_l2.load(std::memory_order_relaxed);
  if (current_tier == WorkloadTier::L2_OLAP) {
    const uint32_t olap_max =
        hot_state_.olap_max_cores.load(std::memory_order_relaxed);
    return active_l2 > olap_max;
  }

  const uint32_t active_l1 =
      hot_state_.active_l1.load(std::memory_order_relaxed);
  const uint32_t interactive_max =
      hot_state_.interactive_max_cores.load(std::memory_order_relaxed);
  return (active_l1 + active_l2) > interactive_max;
}

bool CooperativeScheduler::ShouldYieldFast(
    WorkloadTier current_tier) const noexcept {
  if (current_tier < WorkloadTier::L1_INTERACTIVE) {
    return false;
  }

  if (hot_state_.l0_waiting_count.load(std::memory_order_relaxed) > 0u) {
    return true;
  }

  return IsOverCoreCapFast(current_tier);
}

void CooperativeScheduler::SyncCurrentThreadTier(
    WorkloadTier target_tier) noexcept {
  // Thread-local fast path: off-pool threads or already-synced workers pay
  // zero atomics and zero mutex acquisitions.
  if (g_tls_state.scheduler != this || !g_tls_state.holding_token ||
      g_tls_state.current_tier >= target_tier) {
    return;
  }

  std::lock_guard<std::mutex> lk(mu_);
  SyncThreadTierLocked(target_tier);
}

CooperativeSchedulerStats CooperativeScheduler::GetStats() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return CooperativeSchedulerStats{
      .compute_cores = compute_cores_,
      .olap_max_cores = olap_max_cores_,
      .interactive_max_cores = interactive_max_cores_,
      .max_threads = max_threads_,
      .l0_control_reserved_threads = l0_control_reserved_threads_,
      .active_compute_threads = active_compute_,
      .active_l1_threads = active_l1_,
      .active_l2_threads = active_l2_,
      .blocked_threads = blocked_general_threads_ + blocked_control_threads_,
      .live_os_threads = general_threads_ + control_threads_,
      .peak_os_threads = peak_os_threads_,
      .l0_control_queued = static_cast<uint64_t>(l0_control_queue_.size()),
      .l0_oltp_queued = static_cast<uint64_t>(l0_oltp_queue_.size()),
      .l1_queued = static_cast<uint64_t>(l1_ring_.queued_count),
      .l2_queued = static_cast<uint64_t>(l2_ring_.queued_count),
      .demotions_l0_to_l1 = demotions_l0_to_l1_,
      .demotions_l1_to_l2 = demotions_l1_to_l2_,
      .cooperative_yields = cooperative_yields_,
      .rejected_submissions = rejected_submissions_,
      .elastic_spawns = elastic_spawns_,
      .idle_retirements = idle_retirements_,
  };
}

// -----------------------------------------------------------------------------
// Submission & Parallel Execution APIs
// -----------------------------------------------------------------------------

CooperativeScheduler::SubmitStatus CooperativeScheduler::TrySubmit(
    WorkloadTier tier, std::function<void()> task, uint64_t fair_key,
    bool bypass_queue_cap) {
  // Note: `ReapExitedThreads()` is intentionally NOT invoked here so
  // non-blocking callers (e.g., Asio `io_thread_`) never stall on
  // `std::thread::join()`. Retired elastic threads are reaped on worker ticks
  // and in `Stop()`.
  std::vector<SpawnTicket> core_tickets;
  bool notify_general = false;
  bool notify_control = false;
  SpawnTicket elastic_ticket;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_) {
      // Leave `task` alive until after `lk` unlocks so user destructors never
      // execute while holding `mu_`.
      return SubmitStatus::STOPPING;
    }

    const bool bypass =
        bypass_queue_cap || (tier == WorkloadTier::L0_TXN_CONTROL);
    if (!bypass && TotalQueuedLocked() >= max_queued_tasks_) {
      ++rejected_submissions_;
      return SubmitStatus::QUEUE_FULL;
    }

    if (!started_) {
      ReserveInitialCoreThreadsLocked(&core_tickets);
    }

    switch (tier) {
      case WorkloadTier::L0_TXN_CONTROL:
        l0_control_queue_.push_back(std::move(task));
        break;
      case WorkloadTier::L0_OLTP:
        l0_oltp_queue_.push_back(std::move(task));
        break;
      case WorkloadTier::L1_INTERACTIVE:
        l1_ring_.Push(fair_key, std::move(task));
        break;
      case WorkloadTier::L2_OLAP:
        l2_ring_.Push(fair_key, std::move(task));
        break;
    }

    SyncHotCountersLocked();

    if (core_tickets.empty()) {
      const bool general_saturated = PlanGeneralWakeOrSpawnLocked(
          /*allow_spawn=*/true, &notify_general, &elastic_ticket);
      if (tier == WorkloadTier::L0_TXN_CONTROL && general_saturated &&
          !elastic_ticket.active) {
        PlanControlWakeOrSpawnLocked(/*allow_spawn=*/true, &notify_control,
                                     &elastic_ticket);
      }
    }
  }

  // Strictly outside `mu_`: construct any reserved core/elastic OS threads and
  // notify condition variables.
  for (const SpawnTicket& ticket : core_tickets) {
    (void)FinishSpawnWorker(ticket);
  }
  if (notify_general) {
    general_cv_.notify_one();
  }
  if (notify_control) {
    control_cv_.notify_one();
  }
  if (elastic_ticket.active) {
    (void)FinishSpawnWorker(elastic_ticket);
  }

  return SubmitStatus::ACCEPTED;
}

bool CooperativeScheduler::SubmitAsync(WorkloadTier tier, uint64_t fair_key,
                                       std::function<void()> task) {
  if (!task) {
    return false;
  }

  auto wrapped = [fn = std::move(task)]() mutable {
    ScopedParallelWorkerGuard guard;
    fn();
  };

  return TrySubmit(tier, std::move(wrapped), fair_key,
                   /*bypass_queue_cap=*/true) == SubmitStatus::ACCEPTED;
}

Status CooperativeScheduler::RunParallel(
    uint32_t requested_workers, WorkloadTier tier,
    const std::function<Status()>& check_cancelled,
    const std::function<Status(uint32_t worker_id)>& worker_fn) {
  if (requested_workers == 0) {
    return Status::Ok();
  }

  if (requested_workers == 1 || InParallelWorker()) {
    ScopedParallelWorkerGuard guard;
    return worker_fn(0);
  }

  auto group = std::make_shared<ParallelTaskGroup>();
  group->worker_fn = &worker_fn;
  group->check_cancelled = &check_cancelled;
  group->total_workers = requested_workers;
  const uint32_t helper_count = requested_workers - 1;

  const uint64_t fair_key = NextFairKey();
  const bool caller_on_pool = (g_tls_state.scheduler == this);

  std::vector<SpawnTicket> spawn_tickets;
  uint32_t effective_helpers = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stopping_) {
      // Compute how many spare (idle or spawnable) worker threads can actually
      // service queued helper callbacks without stranding `done_cv`:
      //   - On a 1-core pool where the caller already holds the sole compute
      //     token, running inline avoids an unnecessary elastic spawn.
      //   - When `general_threads_ >= max_threads_` and every other general
      //     thread is busy/blocked/yielded (`avail == 0`), `spare_workers == 0`,
      //     preventing self-deadlock under tight `max_threads` ceilings or
      //     concurrent `RunParallel` callers.
      uint32_t spare_workers = 0;
      if (caller_on_pool && compute_cores_ <= 1u &&
          tier != WorkloadTier::L0_TXN_CONTROL) {
        spare_workers = 0u;
      } else if (!started_) {
        spare_workers = compute_cores_;
      } else {
        const uint32_t general_avail = AvailableGeneralLocked();
        const uint32_t general_spawnable =
            (max_threads_ > general_threads_)
                ? (max_threads_ - general_threads_)
                : 0u;
        spare_workers = general_avail + general_spawnable;
        if (tier == WorkloadTier::L0_TXN_CONTROL) {
          const uint32_t ctrl_avail = AvailableControlLocked();
          const uint32_t ctrl_spawnable =
              (control_max_threads_ > control_threads_)
                  ? (control_max_threads_ - control_threads_)
                  : 0u;
          spare_workers += ctrl_avail + ctrl_spawnable;
        }
      }

      effective_helpers = std::min(helper_count, spare_workers);
      if (effective_helpers > 0u) {
        group->remaining_tasks = effective_helpers;
        if (!started_) {
          ReserveInitialCoreThreadsLocked(&spawn_tickets);
        }

        for (uint32_t i = 0; i < effective_helpers; ++i) {
          auto helper = [group]() {
            ScopedParallelWorkerGuard guard;
            const uint32_t wid =
                group->next_worker_id.fetch_add(1, std::memory_order_acq_rel);
            if (wid < group->total_workers) {
              group->RunWorkerSlot(wid);
            }

            std::lock_guard<std::mutex> done_lk(group->done_mu);
            --group->remaining_tasks;
            if (group->remaining_tasks == 0) {
              group->done_cv.notify_one();
            }
          };

          switch (tier) {
            case WorkloadTier::L0_TXN_CONTROL:
              l0_control_queue_.push_back(std::move(helper));
              break;
            case WorkloadTier::L0_OLTP:
              l0_oltp_queue_.push_back(std::move(helper));
              break;
            case WorkloadTier::L1_INTERACTIVE:
              l1_ring_.Push(fair_key, std::move(helper));
              break;
            case WorkloadTier::L2_OLAP:
              l2_ring_.Push(fair_key, std::move(helper));
              break;
          }
        }

        SyncHotCountersLocked();

        // If permanent core threads were already started and some are blocked
        // or yielded, spawn elastic general threads up to eligible demand.
        if (spawn_tickets.empty()) {
          const size_t eligible = EligibleGeneralDemandLocked();
          const uint32_t avail = AvailableGeneralLocked();
          if (eligible > avail) {
            size_t deficit = eligible - avail;
            while (deficit > 0 && general_threads_ < max_threads_) {
              spawn_tickets.push_back(ReserveWorkerSlotLocked(
                  /*is_control=*/false, /*is_core=*/false,
                  /*count_as_elastic=*/true));
              --deficit;
            }
          }
        }
      }
    }
  }

  if (effective_helpers == 0u) {
    // Scheduler is stopping or has zero spare worker capacity: execute every
    // requested worker inline on the calling thread deterministically.
    ScopedParallelWorkerGuard guard;
    for (uint32_t wid = 0; wid < requested_workers; ++wid) {
      group->RunWorkerSlot(wid);
      if (group->failed.load(std::memory_order_acquire)) {
        break;
      }
    }
    return group->first_error;
  }

  for (const SpawnTicket& ticket : spawn_tickets) {
    (void)FinishSpawnWorker(ticket);
  }

  general_cv_.notify_all();
  if (tier == WorkloadTier::L0_TXN_CONTROL) {
    control_cv_.notify_all();
  }

  {
    ScopedParallelWorkerGuard guard;

    // Calling thread always participates as worker 0 and opportunistically
    // drains unclaimed slots if pool threads are saturated.
    group->RunWorkerSlot(0);

    while (!group->failed.load(std::memory_order_acquire)) {
      const uint32_t wid =
          group->next_worker_id.fetch_add(1, std::memory_order_acq_rel);
      if (wid >= group->total_workers) {
        break;
      }
      group->RunWorkerSlot(wid);
    }
  }

  // Wait for every enqueued helper callback to finish before returning.
  // Bracket the wait in `ScopedBlockingWait` strictly outside `done_mu` so
  // `CooperativeScheduler::mu_` never nests inside `done_mu` and the
  // coordinator releases its compute token while helpers finish.
  {
    std::unique_lock<std::mutex> done_lk(group->done_mu);
    if (group->remaining_tasks > 0) {
      done_lk.unlock();
      {
        ScopedBlockingWait blocking_wait;
        done_lk.lock();
        group->done_cv.wait(done_lk,
                            [&]() { return group->remaining_tasks == 0; });
        done_lk.unlock();
      }
    }
  }

  return group->first_error;
}

// -----------------------------------------------------------------------------
// Runtime Demotion & Cooperative Yield
// -----------------------------------------------------------------------------

void CooperativeScheduler::OnThreadTierDemoted(WorkloadTier old_tier,
                                               WorkloadTier new_tier) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (old_tier < WorkloadTier::L1_INTERACTIVE &&
      new_tier >= WorkloadTier::L1_INTERACTIVE) {
    ++demotions_l0_to_l1_;
  }
  if (old_tier < WorkloadTier::L2_OLAP && new_tier == WorkloadTier::L2_OLAP) {
    ++demotions_l1_to_l2_;
  }

  if (g_tls_state.scheduler == this && g_tls_state.holding_token) {
    SyncThreadTierLocked(new_tier);
  }
}

void CooperativeScheduler::YieldIfHigherPriorityWaiting(
    WorkloadTier current_tier, SessionActivity* activity,
    const std::atomic<bool>* cancel_flag) {
  // Off-pool threads (e.g. embedded callers outside the scheduler) hold no
  // compute token to yield.
  if (g_tls_state.scheduler != this || !g_tls_state.holding_token) {
    return;
  }

  auto is_cancelled = [activity, cancel_flag]() noexcept -> bool {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_acquire)) {
      return true;
    }
    if (activity != nullptr && !activity->CheckCancelled().ok()) {
      return true;
    }
    return false;
  };

  const bool is_control = g_tls_state.is_l0_control_reserved;
  WorkloadTier effective_tier = current_tier;
  bool notify_general = false;
  bool notify_control = false;
  SpawnTicket spawn_ticket;

  {
    std::lock_guard<std::mutex> lk(mu_);
    SyncThreadTierLocked(current_tier);
    effective_tier = g_tls_state.current_tier;

    if (stopping_ || is_cancelled() || !ShouldYieldLocked(effective_tier)) {
      return;
    }

    // Deadlock-prevention safeguard under tight `max_threads == compute_cores`:
    // if `l0_oltp_queue_` is non-empty, parking the sole remaining runnable
    // general thread with zero available idle threads and zero spawn headroom
    // would strand `l0_oltp_queue_` forever.
    if (!is_control && !l0_oltp_queue_.empty() && general_running_ <= 1u &&
        AvailableGeneralLocked() == 0u && general_threads_ >= max_threads_) {
      return;
    }

    // Release our compute token before parking.
    g_tls_state.holding_token = false;
    assert(active_compute_ > 0u);
    --active_compute_;
    DecrementTierCounterLocked(effective_tier);

    if (is_control) {
      assert(control_running_ > 0u);
      --control_running_;
      ++yielded_control_threads_;
    } else {
      assert(general_running_ > 0u);
      --general_running_;
      ++yielded_general_threads_;
    }

    if (effective_tier == WorkloadTier::L1_INTERACTIVE) {
      ++yielded_l1_threads_;
    } else if (effective_tier == WorkloadTier::L2_OLAP) {
      ++yielded_l2_threads_;
    }

    ++cooperative_yields_;
    SyncHotCountersLocked();

    // Wake an idle worker or spawn an elastic compensation worker strictly
    // outside `mu_` so queued `L0` work immediately takes our freed token.
    const bool general_saturated = PlanGeneralWakeOrSpawnLocked(
        /*allow_spawn=*/!stopping_, &notify_general, &spawn_ticket);
    if (!l0_control_queue_.empty() && general_saturated &&
        !spawn_ticket.active) {
      PlanControlWakeOrSpawnLocked(/*allow_spawn=*/!stopping_, &notify_control,
                                   &spawn_ticket);
    }
  }

  // Publish `("CPU", "OlapThrottle")` BEFORE waking higher-priority work so
  // observers see the wait event immediately while we are parked.
  ScopedWaitEvent wait_event(activity, "CPU", "OlapThrottle");

  if (notify_general) {
    general_cv_.notify_one();
  }
  if (notify_control) {
    control_cv_.notify_one();
  }
  if (spawn_ticket.active) {
    (void)FinishSpawnWorker(spawn_ticket);
  }

  {
    std::unique_lock<std::mutex> lk(mu_);
    auto can_wake = [&]() {
      if (stopping_ || is_cancelled()) {
        return true;
      }
      // Stranding-prevention invariant: any in-flight spawn already holds a
      // slot in `general_threads_` / `control_threads_`, so
      // `Available*Locked() == 0u` guarantees zero idle and zero spawning
      // threads — whether due to `max_threads_` or any `FinishSpawnWorker`
      // rollback.
      if (!is_control && general_running_ == 0u &&
          AvailableGeneralLocked() == 0u) {
        if (!l0_oltp_queue_.empty() ||
            (!l0_control_queue_.empty() && control_running_ == 0u &&
             AvailableControlLocked() == 0u)) {
          return true;
        }
      }
      if (is_control && !l0_control_queue_.empty() && control_running_ == 0u &&
          AvailableControlLocked() == 0u) {
        return true;
      }
      return CanResumeLocked(effective_tier);
    };

    if (cancel_flag != nullptr || activity != nullptr) {
      while (!can_wake()) {
        resume_cv_.wait_for(lk, std::chrono::milliseconds(2), can_wake);
      }
    } else {
      resume_cv_.wait(lk, can_wake);
    }

    // Re-acquire our compute token atomically under `mu_`.
    if (effective_tier == WorkloadTier::L1_INTERACTIVE) {
      assert(yielded_l1_threads_ > 0u);
      --yielded_l1_threads_;
    } else if (effective_tier == WorkloadTier::L2_OLAP) {
      assert(yielded_l2_threads_ > 0u);
      --yielded_l2_threads_;
    }

    if (is_control) {
      assert(yielded_control_threads_ > 0u);
      --yielded_control_threads_;
      ++control_running_;
    } else {
      assert(yielded_general_threads_ > 0u);
      --yielded_general_threads_;
      ++general_running_;
    }

    ++active_compute_;
    IncrementTierCounterLocked(effective_tier);
    g_tls_state.holding_token = true;
    SyncHotCountersLocked();
  }
}

// -----------------------------------------------------------------------------
// ScopedBlockingWait Hooks (Non-Blocking Exit Guarantee)
// -----------------------------------------------------------------------------

void CooperativeScheduler::OnEnterBlocking(void* ctx) noexcept {
  auto* self = static_cast<CooperativeScheduler*>(ctx);
  if (self != nullptr) {
    self->HandleEnterBlocking();
  }
}

void CooperativeScheduler::OnExitBlocking(void* ctx) noexcept {
  auto* self = static_cast<CooperativeScheduler*>(ctx);
  if (self != nullptr) {
    self->HandleExitBlocking();
  }
}

void CooperativeScheduler::HandleEnterBlocking() noexcept {
  if (g_tls_state.scheduler != this || !g_tls_state.holding_token) {
    return;
  }

  const bool is_control = g_tls_state.is_l0_control_reserved;
  const WorkloadTier tier = g_tls_state.current_tier;
  bool notify_general = false;
  bool notify_control = false;
  bool notify_resume = false;
  SpawnTicket spawn_ticket;

  {
    std::lock_guard<std::mutex> lk(mu_);
    g_tls_state.holding_token = false;
    assert(active_compute_ > 0u);
    --active_compute_;
    DecrementTierCounterLocked(tier);

    if (is_control) {
      assert(control_running_ > 0u);
      --control_running_;
      ++blocked_control_threads_;

      if (!l0_control_queue_.empty()) {
        PlanControlWakeOrSpawnLocked(/*allow_spawn=*/!stopping_,
                                     &notify_control, &spawn_ticket);
      }

      // Blocking on a control-lane worker also releases a shared
      // `active_compute_` token. When no control worker was woken/spawned (or
      // extra compute headroom remains for general-lane queues), wake or
      // elastically spawn a general worker so queued `L0_OLTP`/`L1`/`L2` tasks
      // are never stranded while control threads wait on locks or I/O.
      const bool has_general_queue_work =
          !l0_oltp_queue_.empty() || !l1_ring_.Empty() || !l2_ring_.Empty();
      if (!spawn_ticket.active && HasEligibleGeneralTaskLocked() &&
          (!notify_control ||
           (has_general_queue_work &&
            (active_compute_ + 1u) < compute_cores_))) {
        (void)PlanGeneralWakeOrSpawnLocked(/*allow_spawn=*/!stopping_,
                                           &notify_general, &spawn_ticket);
      }
    } else {
      assert(general_running_ > 0u);
      --general_running_;
      ++blocked_general_threads_;

      if (TotalQueuedLocked() > 0) {
        const bool general_saturated = PlanGeneralWakeOrSpawnLocked(
            /*allow_spawn=*/!stopping_, &notify_general, &spawn_ticket);
        if (general_saturated && !l0_control_queue_.empty() &&
            !spawn_ticket.active) {
          PlanControlWakeOrSpawnLocked(/*allow_spawn=*/!stopping_,
                                       &notify_control, &spawn_ticket);
        }
      }
    }

    SyncHotCountersLocked();
    notify_resume = ShouldWakeYieldedLocked();
  }

  // Wake waiters and spawn any elastic worker strictly after unlocking `mu_`.
  if (notify_general) {
    general_cv_.notify_one();
  }
  if (notify_control) {
    control_cv_.notify_one();
  }
  if (notify_resume) {
    resume_cv_.notify_all();
  }
  if (spawn_ticket.active) {
    (void)FinishSpawnWorker(spawn_ticket);
  }
}

void CooperativeScheduler::HandleExitBlocking() noexcept {
  // CRITICAL LOCK-ORDER INVARIANT:
  // Engine wait sites (`LockManager`, `SsiManager`, `SessionActivity`) destroy
  // `ScopedBlockingWait` while STILL HOLDING their external wait mutexes.
  // Therefore `HandleExitBlocking` MUST remain strictly non-blocking: it ONLY
  // updates counters under leaf `mu_` and returns immediately, NEVER parking
  // on `resume_cv_`. Any brief overcommit is caught at the very next lock-free
  // `ShouldYieldFast()` / `YieldIfHigherPriorityWaiting()` boundary.
  if (g_tls_state.scheduler != this || g_tls_state.holding_token) {
    return;
  }

  const bool is_control = g_tls_state.is_l0_control_reserved;
  const WorkloadTier tier = g_tls_state.current_tier;

  std::lock_guard<std::mutex> lk(mu_);
  if (is_control) {
    assert(blocked_control_threads_ > 0u);
    --blocked_control_threads_;
    ++control_running_;
  } else {
    assert(blocked_general_threads_ > 0u);
    --blocked_general_threads_;
    ++general_running_;
  }

  ++active_compute_;
  IncrementTierCounterLocked(tier);
  g_tls_state.holding_token = true;
  SyncHotCountersLocked();
}

// -----------------------------------------------------------------------------
// Internal Accounting, Eligibility & Elastic Spawn Planning (Under `mu_`)
// -----------------------------------------------------------------------------

void CooperativeScheduler::SyncHotCountersLocked() noexcept {
  const uint64_t l0_waiting =
      static_cast<uint64_t>(l0_control_queue_.size() + l0_oltp_queue_.size());
  const uint32_t clamped_l0 = static_cast<uint32_t>(
      std::min<uint64_t>(l0_waiting, std::numeric_limits<uint32_t>::max()));

  hot_state_.l0_waiting_count.store(clamped_l0, std::memory_order_relaxed);
  hot_state_.active_compute.store(active_compute_, std::memory_order_relaxed);
  hot_state_.active_l1.store(active_l1_, std::memory_order_relaxed);
  hot_state_.active_l2.store(active_l2_, std::memory_order_relaxed);
  hot_state_.compute_cores.store(compute_cores_, std::memory_order_relaxed);
  hot_state_.interactive_max_cores.store(interactive_max_cores_,
                                         std::memory_order_relaxed);
  hot_state_.olap_max_cores.store(olap_max_cores_, std::memory_order_relaxed);
}

void CooperativeScheduler::IncrementTierCounterLocked(
    WorkloadTier tier) noexcept {
  if (tier == WorkloadTier::L1_INTERACTIVE) {
    ++active_l1_;
  } else if (tier == WorkloadTier::L2_OLAP) {
    ++active_l2_;
  }
}

void CooperativeScheduler::DecrementTierCounterLocked(
    WorkloadTier tier) noexcept {
  if (tier == WorkloadTier::L1_INTERACTIVE) {
    assert(active_l1_ > 0u);
    --active_l1_;
  } else if (tier == WorkloadTier::L2_OLAP) {
    assert(active_l2_ > 0u);
    --active_l2_;
  }
}

void CooperativeScheduler::SyncThreadTierLocked(
    WorkloadTier target_tier) noexcept {
  const WorkloadTier cur = g_tls_state.current_tier;
  if (target_tier <= cur) {
    return;
  }
  DecrementTierCounterLocked(cur);
  IncrementTierCounterLocked(target_tier);
  g_tls_state.current_tier = target_tier;
  SyncHotCountersLocked();
}

size_t CooperativeScheduler::TotalQueuedLocked() const noexcept {
  return l0_control_queue_.size() + l0_oltp_queue_.size() +
         l1_ring_.queued_count + l2_ring_.queued_count;
}

uint32_t CooperativeScheduler::AvailableGeneralLocked() const noexcept {
  const uint32_t busy =
      general_running_ + blocked_general_threads_ + yielded_general_threads_;
  assert(busy <= general_threads_);
  return general_threads_ - busy;
}

uint32_t CooperativeScheduler::AvailableControlLocked() const noexcept {
  const uint32_t busy =
      control_running_ + blocked_control_threads_ + yielded_control_threads_;
  assert(busy <= control_threads_);
  return control_threads_ - busy;
}

size_t CooperativeScheduler::EligibleGeneralDemandLocked() const noexcept {
  if (active_compute_ >= compute_cores_) {
    return 0;
  }

  const size_t compute_headroom =
      static_cast<size_t>(compute_cores_ - active_compute_);
  const size_t l0_queued = l0_control_queue_.size() + l0_oltp_queue_.size();
  if (l0_queued > 0) {
    return std::min(compute_headroom, l0_queued);
  }

  const uint32_t l1_l2_claimed =
      active_l1_ + active_l2_ + yielded_l1_threads_ + yielded_l2_threads_;
  const size_t l1_headroom = (l1_l2_claimed < interactive_max_cores_)
                                 ? static_cast<size_t>(interactive_max_cores_ -
                                                       l1_l2_claimed)
                                 : 0;
  const size_t l1_runnable = std::min(l1_headroom, l1_ring_.queued_count);

  const uint32_t l2_claimed = active_l2_ + yielded_l2_threads_;
  const size_t l2_headroom =
      (l2_claimed < olap_max_cores_)
          ? static_cast<size_t>(olap_max_cores_ - l2_claimed)
          : 0;
  const size_t l2_runnable = std::min(l2_headroom, l2_ring_.queued_count);

  return std::min(compute_headroom, l1_runnable + l2_runnable);
}

bool CooperativeScheduler::HasEligibleGeneralTaskLocked() const noexcept {
  if (stopping_) {
    return TotalQueuedLocked() > 0;
  }
  return EligibleGeneralDemandLocked() > 0;
}

bool CooperativeScheduler::ShouldYieldLocked(WorkloadTier tier) const noexcept {
  if (tier < WorkloadTier::L1_INTERACTIVE) {
    return false;
  }
  if (!l0_control_queue_.empty() || !l0_oltp_queue_.empty()) {
    return true;
  }
  if (active_compute_ > compute_cores_) {
    return true;
  }
  if (tier == WorkloadTier::L2_OLAP) {
    return active_l2_ > olap_max_cores_;
  }
  return (active_l1_ + active_l2_) > interactive_max_cores_;
}

bool CooperativeScheduler::CanResumeLocked(WorkloadTier tier) const noexcept {
  if (tier < WorkloadTier::L1_INTERACTIVE) {
    return true;
  }
  if (!l0_control_queue_.empty() || !l0_oltp_queue_.empty()) {
    return false;
  }
  if (active_compute_ >= compute_cores_) {
    return false;
  }
  if (tier == WorkloadTier::L2_OLAP) {
    return active_l2_ < olap_max_cores_;
  }
  return (active_l1_ + active_l2_) < interactive_max_cores_;
}

bool CooperativeScheduler::ShouldWakeYieldedLocked() const noexcept {
  const uint32_t yielded_total =
      yielded_general_threads_ + yielded_control_threads_;
  if (yielded_total == 0u) {
    return false;
  }

  // Normal wake: higher-priority `L0` queues drained and compute tokens are
  // available for yielded `L1`/`L2` workers.
  if (l0_control_queue_.empty() && l0_oltp_queue_.empty() &&
      active_compute_ < compute_cores_) {
    return true;
  }

  // Stranding-prevention wake (exact mirror of `YieldIfHigherPriorityWaiting`
  // `can_wake()`): because in-flight spawns already hold a slot in
  // `general_threads_` / `control_threads_`, `Available*Locked() == 0u`
  // guarantees zero idle and zero spawning workers (whether capped at
  // `max_threads_` or after any `FinishSpawnWorker` failure rollback).
  if (yielded_general_threads_ > 0u && general_running_ == 0u &&
      AvailableGeneralLocked() == 0u) {
    if (!l0_oltp_queue_.empty() ||
        (!l0_control_queue_.empty() && control_running_ == 0u &&
         AvailableControlLocked() == 0u)) {
      return true;
    }
  }
  if (yielded_control_threads_ > 0u && !l0_control_queue_.empty() &&
      control_running_ == 0u && AvailableControlLocked() == 0u) {
    return true;
  }

  return false;
}

bool CooperativeScheduler::TryPopGeneralTaskLocked(
    std::function<void()>* out_task, WorkloadTier* out_tier) {
  if (stopping_) {
    if (!l0_control_queue_.empty()) {
      *out_task = std::move(l0_control_queue_.front());
      l0_control_queue_.pop_front();
      *out_tier = WorkloadTier::L0_TXN_CONTROL;
      return true;
    }
    if (!l0_oltp_queue_.empty()) {
      *out_task = std::move(l0_oltp_queue_.front());
      l0_oltp_queue_.pop_front();
      *out_tier = WorkloadTier::L0_OLTP;
      return true;
    }
    if (l1_ring_.Pop(out_task)) {
      *out_tier = WorkloadTier::L1_INTERACTIVE;
      return true;
    }
    if (l2_ring_.Pop(out_task)) {
      *out_tier = WorkloadTier::L2_OLAP;
      return true;
    }
    return false;
  }

  if (active_compute_ >= compute_cores_) {
    return false;
  }

  if (!l0_control_queue_.empty()) {
    *out_task = std::move(l0_control_queue_.front());
    l0_control_queue_.pop_front();
    *out_tier = WorkloadTier::L0_TXN_CONTROL;
    return true;
  }

  if (!l0_oltp_queue_.empty()) {
    *out_task = std::move(l0_oltp_queue_.front());
    l0_oltp_queue_.pop_front();
    *out_tier = WorkloadTier::L0_OLTP;
    return true;
  }

  // `l0_waiting_count == 0`: admit `L1_INTERACTIVE` or `L2_OLAP` strictly
  // within their core caps while reserving room for already-yielded tasks.
  const uint32_t l1_l2_claimed =
      active_l1_ + active_l2_ + yielded_l1_threads_ + yielded_l2_threads_;
  if (!l1_ring_.Empty() && l1_l2_claimed < interactive_max_cores_) {
    if (l1_ring_.Pop(out_task)) {
      *out_tier = WorkloadTier::L1_INTERACTIVE;
      return true;
    }
  }

  const uint32_t l2_claimed = active_l2_ + yielded_l2_threads_;
  if (!l2_ring_.Empty() && l2_claimed < olap_max_cores_) {
    if (l2_ring_.Pop(out_task)) {
      *out_tier = WorkloadTier::L2_OLAP;
      return true;
    }
  }

  return false;
}

void CooperativeScheduler::ReserveInitialCoreThreadsLocked(
    std::vector<SpawnTicket>* out_tickets) {
  started_ = true;
  out_tickets->reserve(compute_cores_);
  while (live_core_threads_ < compute_cores_) {
    out_tickets->push_back(ReserveWorkerSlotLocked(
        /*is_control=*/false, /*is_core=*/true,
        /*count_as_elastic=*/false));
  }
}

bool CooperativeScheduler::PlanGeneralWakeOrSpawnLocked(
    bool allow_spawn, bool* notify_general,
    SpawnTicket* spawn_ticket) noexcept {
  if (active_compute_ >= compute_cores_) {
    // All `compute_cores_` slots are busy; allow `L0_TXN_CONTROL` to spill to
    // the isolated control-reserved lane immediately.
    return true;
  }

  const size_t eligible = EligibleGeneralDemandLocked();
  if (eligible == 0) {
    return false;
  }

  const uint32_t avail = AvailableGeneralLocked();
  if (avail < eligible) {
    if (sleeping_general_workers_ > 0u) {
      *notify_general = true;
    }
    if (allow_spawn && general_threads_ < max_threads_) {
      *spawn_ticket = ReserveWorkerSlotLocked(
          /*is_control=*/false, /*is_core=*/false,
          /*count_as_elastic=*/true);
      return false;
    }
    // General lane hit `max_threads_` (or cannot spawn) with zero available
    // unblocked threads; allow `L0_TXN_CONTROL` to spill to control lane.
    return avail == 0u;
  }

  if (sleeping_general_workers_ > 0u) {
    *notify_general = true;
  }
  return false;
}

void CooperativeScheduler::PlanControlWakeOrSpawnLocked(
    bool allow_spawn, bool* notify_control,
    SpawnTicket* spawn_ticket) noexcept {
  if (l0_control_queue_.empty() ||
      control_running_ >= l0_control_reserved_threads_) {
    return;
  }

  const size_t desired_add = std::min<size_t>(
      static_cast<size_t>(l0_control_reserved_threads_ - control_running_),
      l0_control_queue_.size());
  const uint32_t avail = AvailableControlLocked();

  if (avail < desired_add) {
    if (sleeping_control_workers_ > 0u) {
      *notify_control = true;
    }
    // Elastic blocking compensation on the control lane: scales up to
    // `l0_control_reserved_threads_ * 4u` when control threads block in
    // `ScopedBlockingWait`.
    if (allow_spawn && control_threads_ < control_max_threads_) {
      *spawn_ticket = ReserveWorkerSlotLocked(
          /*is_control=*/true, /*is_core=*/false,
          /*count_as_elastic=*/true);
    }
  } else if (avail > 0u && sleeping_control_workers_ > 0u) {
    *notify_control = true;
  }
}

CooperativeScheduler::SpawnTicket CooperativeScheduler::ReserveWorkerSlotLocked(
    bool is_control, bool is_core, bool count_as_elastic) noexcept {
  SpawnTicket ticket;
  ticket.worker_id = next_worker_id_++;
  ticket.is_control = is_control;
  ticket.is_core = is_core;
  ticket.prev_peak = peak_os_threads_;
  ticket.active = true;

  if (is_control) {
    ++control_threads_;
  } else {
    ++general_threads_;
    if (is_core) {
      ++live_core_threads_;
    }
  }
  if (count_as_elastic) {
    ++elastic_spawns_;
  }
  ++pending_spawns_;

  const uint32_t live = general_threads_ + control_threads_;
  if (live > peak_os_threads_) {
    peak_os_threads_ = live;
  }
  ticket.reserved_peak = live;
  return ticket;
}

// -----------------------------------------------------------------------------
// Thread Spawning & Worker-Side Zero-Wait Reaping
// -----------------------------------------------------------------------------

bool CooperativeScheduler::FinishSpawnWorker(
    const SpawnTicket& ticket) noexcept {
  if (!ticket.active) {
    return false;
  }

  bool spawn_ok = false;
  try {
    // Pre-allocate the 1-element `std::list<WorkerSlot>` node BEFORE creating
    // `std::thread`, then splice into `workers_` via unconditionally `noexcept`
    // `std::list::splice` so OOM can never strand an OS thread handle.
    std::list<WorkerSlot> staged(1);
    staged.front().id = ticket.worker_id;
    if (ticket.is_control) {
      staged.front().thread = std::thread(
          &CooperativeScheduler::ControlWorkerLoop, this, ticket.worker_id);
    } else {
      staged.front().thread = std::thread(
          &CooperativeScheduler::GeneralWorkerLoop, this, ticket.worker_id,
          ticket.is_core);
    }

    {
      std::lock_guard<std::mutex> tlk(threads_mu_);
      workers_.splice(workers_.end(), staged);
    }
    spawn_ok = true;
  } catch (const std::bad_alloc&) {
    spawn_ok = false;
  } catch (const std::system_error&) {
    spawn_ok = false;
  } catch (...) {
    spawn_ok = false;
  }

  bool notify_lifecycle = false;
  bool notify_resume = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!spawn_ok) {
      if (ticket.is_control) {
        --control_threads_;
      } else {
        --general_threads_;
        if (ticket.is_core && live_core_threads_ > 0u) {
          --live_core_threads_;
        }
      }
      if (!ticket.is_core && elastic_spawns_ > 0) {
        --elastic_spawns_;
      }
      if (peak_os_threads_ == ticket.reserved_peak &&
          ticket.prev_peak < ticket.reserved_peak) {
        peak_os_threads_ =
            std::max(ticket.prev_peak, general_threads_ + control_threads_);
      }
      // If elastic thread creation failed (on either the general or control
      // lane) while yielded workers were waiting for a worker to drain queued
      // `L0` tasks, wake `resume_cv_` symmetrically with `can_wake()`.
      notify_resume = ShouldWakeYieldedLocked();
    }

    assert(pending_spawns_ > 0u);
    --pending_spawns_;
    if (stopping_ && pending_spawns_ == 0u && pending_reaps_ == 0u) {
      notify_lifecycle = true;
    }
  }

  if (notify_resume) {
    resume_cv_.notify_all();
  }
  if (notify_lifecycle) {
    lifecycle_cv_.notify_all();
  }
  return spawn_ok;
}

void CooperativeScheduler::ReapExitedThreads() {
  std::vector<uint64_t> exited_ids;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_ || exited_worker_ids_.empty()) {
      return;
    }
    exited_ids.swap(exited_worker_ids_);
    ++pending_reaps_;
  }

  std::vector<uint64_t> unfound_ids;
  struct ReapGuard {
    CooperativeScheduler* sched;
    std::vector<uint64_t>* unfound;
    ~ReapGuard() {
      bool notify_lifecycle = false;
      {
        std::lock_guard<std::mutex> lk(sched->mu_);
        if (unfound != nullptr && !unfound->empty() && !sched->stopping_) {
          sched->exited_worker_ids_.insert(sched->exited_worker_ids_.end(),
                                           unfound->begin(), unfound->end());
        }
        assert(sched->pending_reaps_ > 0u);
        --sched->pending_reaps_;
        if (sched->stopping_ && sched->pending_spawns_ == 0u &&
            sched->pending_reaps_ == 0u) {
          notify_lifecycle = true;
        }
      }
      if (notify_lifecycle) {
        sched->lifecycle_cv_.notify_all();
      }
    }
  } reap_guard{this, &unfound_ids};

  std::vector<WorkerSlot> to_join;
  unfound_ids.reserve(exited_ids.size());
  to_join.reserve(exited_ids.size());

  {
    const std::thread::id self_id = std::this_thread::get_id();
    std::lock_guard<std::mutex> tlk(threads_mu_);
    for (const uint64_t id : exited_ids) {
      bool found = false;
      for (auto it = workers_.begin(); it != workers_.end(); ++it) {
        if (it->id == id) {
          if (it->thread.get_id() == self_id) {
            break;
          }
          to_join.push_back(std::move(*it));
          workers_.erase(it);
          found = true;
          break;
        }
      }
      if (!found) {
        unfound_ids.push_back(id);
      }
    }
  }

  // Always join strictly outside both `mu_` and `threads_mu_`.
  for (WorkerSlot& slot : to_join) {
    if (slot.thread.joinable()) {
      slot.thread.join();
    }
  }
}

// -----------------------------------------------------------------------------
// Worker Loops
// -----------------------------------------------------------------------------

void CooperativeScheduler::GeneralWorkerLoop(uint64_t worker_id, bool is_core) {
  ScopedWorkerTlsGuard tls_guard(this, /*is_control=*/false);
  ScopedBlockingWaitHooks hooks_guard(BlockingWaitHooks{
      &CooperativeScheduler::OnEnterBlocking,
      &CooperativeScheduler::OnExitBlocking,
      this,
  });

  auto pred = [this]() {
    if (stopping_) {
      return true;
    }
    return HasEligibleGeneralTaskLocked();
  };

  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    bool woke_ready = true;
    const bool stay_permanent = is_core && (live_core_threads_ <= compute_cores_);
    if (!pred()) {
      ++sleeping_general_workers_;
      if (stay_permanent) {
        general_cv_.wait(lk, pred);
      } else {
        woke_ready = general_cv_.wait_for(lk, idle_shrink_timeout_, pred);
      }
      --sleeping_general_workers_;
    }

    if (!woke_ready && !stopping_ &&
        (!is_core || live_core_threads_ > compute_cores_)) {
      --general_threads_;
      if (is_core) {
        --live_core_threads_;
      }
      ++idle_retirements_;
      exited_worker_ids_.push_back(worker_id);
      return;
    }

    if (stopping_ && TotalQueuedLocked() == 0) {
      --general_threads_;
      if (is_core && live_core_threads_ > 0u) {
        --live_core_threads_;
      }
      return;
    }

    std::function<void()> task;
    WorkloadTier tier = WorkloadTier::L0_OLTP;
    if (!TryPopGeneralTaskLocked(&task, &tier)) {
      continue;
    }

    ++general_running_;
    ++active_compute_;
    IncrementTierCounterLocked(tier);
    g_tls_state.current_tier = tier;
    g_tls_state.holding_token = true;
    SyncHotCountersLocked();

    const bool wake_resume_on_l0_drain =
        (yielded_general_threads_ + yielded_control_threads_) > 0u &&
        l0_control_queue_.empty() && l0_oltp_queue_.empty() &&
        active_compute_ < compute_cores_;

    lk.unlock();

    if (wake_resume_on_l0_drain) {
      resume_cv_.notify_all();
    }

    // Move `task` into an inner block inside `try` so both execution and
    // destruction of user captures occur outside `mu_` and uncaught exceptions
    // never leak compute/tier tokens.
    try {
      std::function<void()> local_task = std::move(task);
      if (local_task) {
        local_task();
      }
    } catch (...) {
    }

    lk.lock();
    const WorkloadTier finish_tier = g_tls_state.current_tier;
    g_tls_state.holding_token = false;
    g_tls_state.current_tier = WorkloadTier::L0_OLTP;

    assert(general_running_ > 0u);
    assert(active_compute_ > 0u);
    --general_running_;
    --active_compute_;
    DecrementTierCounterLocked(finish_tier);
    SyncHotCountersLocked();

    const bool notify_resume = ShouldWakeYieldedLocked();
    const bool need_reap = !stopping_ && !exited_worker_ids_.empty();
    if (notify_resume || need_reap) {
      lk.unlock();
      if (notify_resume) {
        resume_cv_.notify_all();
      }
      if (need_reap) {
        ReapExitedThreads();
      }
      lk.lock();
    }
  }
}

void CooperativeScheduler::ControlWorkerLoop(uint64_t worker_id) {
  ScopedWorkerTlsGuard tls_guard(this, /*is_control=*/true);
  ScopedBlockingWaitHooks hooks_guard(BlockingWaitHooks{
      &CooperativeScheduler::OnEnterBlocking,
      &CooperativeScheduler::OnExitBlocking,
      this,
  });

  auto pred = [this]() {
    if (stopping_) {
      return true;
    }
    return !l0_control_queue_.empty() &&
           control_running_ < l0_control_reserved_threads_;
  };

  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    bool woke_ready = true;
    if (!pred()) {
      ++sleeping_control_workers_;
      woke_ready = control_cv_.wait_for(lk, idle_shrink_timeout_, pred);
      --sleeping_control_workers_;
    }

    if (!woke_ready && !stopping_) {
      --control_threads_;
      ++idle_retirements_;
      exited_worker_ids_.push_back(worker_id);
      return;
    }

    if (stopping_ && l0_control_queue_.empty()) {
      --control_threads_;
      return;
    }

    if (l0_control_queue_.empty()) {
      continue;
    }
    if (!stopping_ && control_running_ >= l0_control_reserved_threads_) {
      continue;
    }

    std::function<void()> task = std::move(l0_control_queue_.front());
    l0_control_queue_.pop_front();
    ++control_running_;
    ++active_compute_;
    g_tls_state.current_tier = WorkloadTier::L0_TXN_CONTROL;
    g_tls_state.holding_token = true;
    SyncHotCountersLocked();

    lk.unlock();

    try {
      std::function<void()> local_task = std::move(task);
      if (local_task) {
        local_task();
      }
    } catch (...) {
    }

    lk.lock();
    const WorkloadTier finish_tier = g_tls_state.current_tier;
    g_tls_state.holding_token = false;
    g_tls_state.current_tier = WorkloadTier::L0_TXN_CONTROL;

    assert(control_running_ > 0u);
    assert(active_compute_ > 0u);
    --control_running_;
    --active_compute_;
    DecrementTierCounterLocked(finish_tier);
    SyncHotCountersLocked();

    const bool notify_resume = ShouldWakeYieldedLocked();
    bool notify_general = false;
    SpawnTicket spawn_ticket;

    // Control workers only pop `l0_control_queue_` on their next loop
    // iteration. When releasing `active_compute_` opens compute headroom for
    // general-lane work (and all existing general workers may be sleeping or
    // blocked inside `ScopedBlockingWait`), wake or elastically spawn a
    // general worker so queued `L0_OLTP`/`L1`/`L2` work is never stranded.
    const bool control_will_self_drain =
        !l0_control_queue_.empty() &&
        control_running_ < l0_control_reserved_threads_;
    const bool has_general_queue_work =
        !l0_oltp_queue_.empty() || !l1_ring_.Empty() || !l2_ring_.Empty();
    if (HasEligibleGeneralTaskLocked() &&
        (!control_will_self_drain ||
         (has_general_queue_work &&
          (active_compute_ + 1u) < compute_cores_))) {
      (void)PlanGeneralWakeOrSpawnLocked(/*allow_spawn=*/!stopping_,
                                         &notify_general, &spawn_ticket);
    }

    const bool need_reap = !stopping_ && !exited_worker_ids_.empty();

    if (notify_resume || notify_general || spawn_ticket.active || need_reap) {
      lk.unlock();
      if (notify_resume) {
        resume_cv_.notify_all();
      }
      if (notify_general) {
        general_cv_.notify_one();
      }
      if (spawn_ticket.active) {
        (void)FinishSpawnWorker(spawn_ticket);
      }
      if (need_reap) {
        ReapExitedThreads();
      }
      lk.lock();
    }
  }
}

}  // namespace rocksql
