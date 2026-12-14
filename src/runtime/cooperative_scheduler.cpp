// =============================================================================
// runtime/cooperative_scheduler.cpp — MLFQ Scheduler API, Lifecycle & Yield
// =============================================================================
//
// Implements:
//   - Per-OS-thread `WorkerTlsState` storage (`g_tls_state`, sole `thread_local`
//     owner inside the scheduler subsystem).
//   - `WorkloadTier` naming, `FairRing` DRR queue, configuration resolution &
//     lifecycle, lock-free telemetry, task submission & `RunParallel`.
//   - Runtime demotion, cooperative yield, and `ScopedBlockingWait` hooks.
// =============================================================================

#include "runtime/cooperative_scheduler.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/scheduler_internal.hpp"

namespace rocksql {
namespace {

thread_local scheduler_detail::WorkerTlsState g_tls_state{};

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

  // Caller diagnostic correlation context propagated to every parallel helper
  // worker without extra heap allocations.
  LogContext log_ctx{};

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
      RecordFailure(
          Status::Error(SqlState::INTERNAL_ERROR,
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

namespace scheduler_detail {

WorkerTlsState& TlsState() noexcept {
  return g_tls_state;
}

}  // namespace scheduler_detail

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
  out.spin_before_park_us =
      std::min<uint32_t>(cfg.spin_before_park_us, kMaxSpinBeforeParkUs);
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
  spin_before_park_us_ = lim.spin_before_park_us;
  idle_shrink_timeout_ = lim.idle_shrink_timeout;

  SyncColdConfigLocked();
  SyncSlowPathHintsLocked();

  if (!cfg.lazy_start) {
    EnsureStarted();
  }
}

CooperativeScheduler::~CooperativeScheduler() {
  Stop();
}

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
    slow_hints_.stopping.store(true, std::memory_order_seq_cst);

    // Wait for any in-flight spawns or worker-side reaps started before
    // `stopping_ = true` so `workers_` contains every live or retiring handle.
    lifecycle_cv_.wait(
        lk, [this]() { return pending_spawns_ == 0 && pending_reaps_ == 0; });
    exited_worker_ids_.clear();
    slow_hints_.exited_workers_pending.store(0u, std::memory_order_seq_cst);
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
    spin_before_park_us_ = lim.spin_before_park_us;
    idle_shrink_timeout_ = lim.idle_shrink_timeout;

    SyncColdConfigLocked();
    SyncSlowPathHintsLocked();
    // Publish the epoch increment after `SyncColdConfigLocked()` so woken
    // workers observe updated limits and re-evaluate `stay_permanent`.
    cold_config_.reconfigure_epoch.fetch_add(1, std::memory_order_seq_cst);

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

  RSQL_LOG(GOVERNANCE, INFO, "scheduler_limits_reconfigured",
           KV("compute_cores", lim.compute_cores),
           KV("olap_max_cores", lim.olap_max_cores),
           KV("interactive_max_cores", lim.interactive_max_cores),
           KV("max_threads", lim.max_threads),
           KV("max_queued_tasks", lim.max_queued_tasks));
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
      1u, cold_config_.olap_max_cores.load(std::memory_order_relaxed));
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
      handoff_hot_.active_compute.load(std::memory_order_relaxed);
  const uint32_t compute_cores =
      cold_config_.compute_cores.load(std::memory_order_relaxed);
  if (active_compute > compute_cores) {
    return true;
  }

  const uint32_t active_l2 =
      slow_hints_.active_l2.load(std::memory_order_relaxed);
  if (current_tier == WorkloadTier::L2_OLAP) {
    const uint32_t olap_max =
        cold_config_.olap_max_cores.load(std::memory_order_relaxed);
    return active_l2 > olap_max;
  }

  const uint32_t active_l1 =
      slow_hints_.active_l1.load(std::memory_order_relaxed);
  const uint32_t interactive_max =
      cold_config_.interactive_max_cores.load(std::memory_order_relaxed);
  return (active_l1 + active_l2) > interactive_max;
}

bool CooperativeScheduler::ShouldYieldFast(
    WorkloadTier current_tier) const noexcept {
  if (current_tier < WorkloadTier::L1_INTERACTIVE) {
    return false;
  }

  if (slow_hints_.l0_waiting_count.load(std::memory_order_relaxed) > 0u) {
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
  uint64_t total_direct_handoffs = 0;
  for (const CoreWorkerSlot& slot : handoff_slots_) {
    total_direct_handoffs +=
        slot.direct_handoffs.load(std::memory_order_relaxed);
  }
  return CooperativeSchedulerStats{
      .compute_cores = compute_cores_,
      .olap_max_cores = olap_max_cores_,
      .interactive_max_cores = interactive_max_cores_,
      .max_threads = max_threads_,
      .l0_control_reserved_threads = l0_control_reserved_threads_,
      .active_compute_threads =
          handoff_hot_.active_compute.load(std::memory_order_acquire),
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
      .direct_handoffs = total_direct_handoffs,
      .wakeup_suppressions = wakeup_suppressions_,
  };
}

uint32_t CooperativeScheduler::SpinningWorkersForTest() const noexcept {
  return static_cast<uint32_t>(std::popcount(
      handoff_hot_.spinning_mask.load(std::memory_order_acquire)));
}

// -----------------------------------------------------------------------------
// Submission & Parallel Execution APIs
// -----------------------------------------------------------------------------

CooperativeScheduler::SubmitStatus CooperativeScheduler::TrySubmit(
    WorkloadTier tier, std::function<void()> task, uint64_t fair_key,
    bool bypass_queue_cap) {
  // Lock-free `L0_OLTP` direct handoff fast path: bypasses `mu_` and
  // `general_cv_` when the pool is running, no `L0` slow-path queues are
  // waiting, queue backpressure permits admission, and a core slot is spinning.
  if (tier == WorkloadTier::L0_OLTP &&
      slow_hints_.started.load(std::memory_order_acquire) &&
      !slow_hints_.stopping.load(std::memory_order_acquire) &&
      slow_hints_.l0_waiting_count.load(std::memory_order_acquire) == 0u &&
      (bypass_queue_cap ||
       slow_hints_.total_queued.load(std::memory_order_acquire) <
           cold_config_.max_queued_tasks.load(std::memory_order_acquire))) {
    if (TryDirectHandoffL0Oltp(&task)) {
      return SubmitStatus::ACCEPTED;
    }
  }

  // Note: `ReapExitedThreads()` is intentionally NOT invoked here so
  // non-blocking callers (e.g., Asio `io_thread_`) never stall on
  // `std::thread::join()`. Retired elastic threads are reaped on worker ticks
  // and in `Stop()`.
  std::vector<SpawnTicket> core_tickets;
  bool notify_general = false;
  bool notify_control = false;
  SpawnTicket elastic_ticket;
  bool queue_full = false;
  size_t queued_snap = 0;
  size_t max_queued_snap = 0;
  bool saturated_general = false;
  uint32_t gen_threads_snap = 0;
  uint32_t max_threads_snap = 0;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_) {
      // Leave `task` alive until after `lk` unlocks so user destructors never
      // execute while holding `mu_`.
      return SubmitStatus::STOPPING;
    }

    const bool bypass =
        bypass_queue_cap || (tier == WorkloadTier::L0_TXN_CONTROL);
    const size_t cur_queued = TotalQueuedLocked();
    if (!bypass && cur_queued >= max_queued_tasks_) {
      ++rejected_submissions_;
      queue_full = true;
      queued_snap = cur_queued;
      max_queued_snap = max_queued_tasks_;
    } else {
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

      SyncSlowPathHintsLocked();

      if (core_tickets.empty()) {
        const bool general_saturated = PlanGeneralWakeOrSpawnLocked(
            /*allow_spawn=*/true, &notify_general, &elastic_ticket);
        if (general_saturated && !elastic_ticket.active && !notify_general &&
            general_threads_ >= max_threads_) {
          saturated_general = true;
          gen_threads_snap = general_threads_;
          max_threads_snap = max_threads_;
        }
        if (tier == WorkloadTier::L0_TXN_CONTROL && general_saturated &&
            !elastic_ticket.active) {
          PlanControlWakeOrSpawnLocked(/*allow_spawn=*/true, &notify_control,
                                       &elastic_ticket);
        }
      }
    }
  }

  if (queue_full) {
    RecordFlightEvent(LogComp::GOVERNANCE, FlightEvent::SCHED_QUEUE_FULL,
                      static_cast<int64_t>(tier),
                      static_cast<int64_t>(queued_snap),
                      static_cast<int64_t>(max_queued_snap));
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "scheduler_queue_full",
                        KV("tier", WorkloadTierName(tier)),
                        KV("queued", queued_snap),
                        KV("max_queued", max_queued_snap));
    return SubmitStatus::QUEUE_FULL;
  }

  if (saturated_general) {
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000,
                        "scheduler_max_threads_saturated",
                        KV("lane", "general"), KV("threads", gen_threads_snap),
                        KV("max_threads", max_threads_snap));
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

  const LogContext parent_log_ctx = CurrentLogContext();
  auto wrapped = [fn = std::move(task), parent_log_ctx]() mutable {
    ScopedParallelWorkerGuard guard;
    ScopedLogContext log_ctx_guard(parent_log_ctx);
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
  group->log_ctx = CurrentLogContext();
  const uint32_t helper_count = requested_workers - 1;

  const uint64_t fair_key = NextFairKey();
  const bool caller_on_pool = (g_tls_state.scheduler == this);

  std::vector<SpawnTicket> spawn_tickets;
  uint32_t effective_helpers = 0;
  bool notify_general_all = false;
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
            ScopedLogContext log_ctx_guard(group->log_ctx);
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
              l0_control_queue_.emplace_back(std::move(helper));
              break;
            case WorkloadTier::L0_OLTP:
              l0_oltp_queue_.emplace_back(std::move(helper));
              break;
            case WorkloadTier::L1_INTERACTIVE:
              l1_ring_.Push(fair_key, std::move(helper));
              break;
            case WorkloadTier::L2_OLAP:
              l2_ring_.Push(fair_key, std::move(helper));
              break;
          }
        }

        SyncSlowPathHintsLocked();

        // Spinner-aware wake suppression: `SyncSlowPathHintsLocked()` already
        // published `slow_eligible_count` / `slow_tier_runnable_count` with
        // `seq_cst`; reading `active_compute` (`seq_cst` inside
        // `EligibleGeneralDemandLocked`) and `spinning_mask` (`seq_cst`)
        // completes the Dekker handshake against entering/leaving spinners.
        const size_t eligible = EligibleGeneralDemandLocked();
        const size_t spinners = static_cast<size_t>(std::popcount(
            handoff_hot_.spinning_mask.load(std::memory_order_seq_cst)));
        if (sleeping_general_workers_ > 0u) {
          if (eligible > spinners) {
            notify_general_all = true;
          } else {
            ++wakeup_suppressions_;
          }
        }

        // If permanent core threads were already started and some are blocked
        // or yielded, spawn elastic general threads up to eligible demand.
        if (spawn_tickets.empty()) {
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

  if (notify_general_all) {
    general_cv_.notify_all();
  }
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
    const uint32_t general_running =
        handoff_hot_.general_running.load(std::memory_order_acquire);
    if (!is_control && !l0_oltp_queue_.empty() && general_running <= 1u &&
        AvailableGeneralWithRunningLocked(general_running) == 0u &&
        general_threads_ >= max_threads_) {
      return;
    }

    // Release our compute token before parking.
    g_tls_state.holding_token = false;
    DecrementTierCounterLocked(effective_tier);

    if (is_control) {
      assert(control_running_ > 0u);
      --control_running_;
      ++yielded_control_threads_;
    } else {
      // Decrement `general_running` BEFORE incrementing
      // `yielded_general_threads_` so `running + blocked + yielded <=
      // general_threads_` holds at every single instruction.
      const uint32_t prev_running =
          handoff_hot_.general_running.fetch_sub(1, std::memory_order_release);
      assert(prev_running > 0u);
      (void)prev_running;
      ++yielded_general_threads_;
    }

    // Release the compute token with `seq_cst` strictly before
    // `SyncSlowPathHintsLocked()` and `PlanGeneralWakeOrSpawnLocked()` so
    // Dekker handshakes see both the freed token and updated queue/yield hints.
    const uint32_t prev_active =
        handoff_hot_.active_compute.fetch_sub(1, std::memory_order_seq_cst);
    assert(prev_active > 0u);
    (void)prev_active;

    if (effective_tier == WorkloadTier::L1_INTERACTIVE) {
      ++yielded_l1_threads_;
    } else if (effective_tier == WorkloadTier::L2_OLAP) {
      ++yielded_l2_threads_;
    }

    ++cooperative_yields_;
    SyncSlowPathHintsLocked();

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
    // `can_wake` must remain strictly pure (side-effect-free) because
    // `while (!can_wake()) resume_cv_.wait_for(lk, 2ms, can_wake)` invokes
    // `can_wake()` twice on wakeup.
    auto can_wake = [&]() {
      if (stopping_ || is_cancelled()) {
        return true;
      }
      const uint32_t general_running =
          handoff_hot_.general_running.load(std::memory_order_acquire);
      if (IsStrandingPreventionTriggeredLocked(is_control, general_running)) {
        return true;
      }
      return CanResumeLocked(effective_tier);
    };

    bool stranding_wake = false;
    uint32_t wake_gen_threads = 0;
    uint32_t wake_max_threads = 0;

    for (;;) {
      if (cancel_flag != nullptr || activity != nullptr) {
        while (!can_wake()) {
          resume_cv_.wait_for(lk, std::chrono::milliseconds(2), can_wake);
        }
      } else {
        resume_cv_.wait(lk, can_wake);
      }

      const uint32_t general_running =
          handoff_hot_.general_running.load(std::memory_order_acquire);
      if (stopping_ || is_cancelled()) {
        handoff_hot_.active_compute.fetch_add(1, std::memory_order_acq_rel);
        break;
      }
      if (IsStrandingPreventionTriggeredLocked(is_control, general_running)) {
        stranding_wake = true;
        wake_gen_threads = general_threads_;
        wake_max_threads = max_threads_;
        handoff_hot_.active_compute.fetch_add(1, std::memory_order_acq_rel);
        break;
      }
      if (TryAcquireComputeToken(compute_cores_)) {
        break;
      }
    }

    // Re-acquire our compute token and counters under `mu_`.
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
      // Always decrement `yielded_general_threads_` before incrementing
      // `general_running` so `busy <= general_threads_` holds at every
      // instruction.
      assert(yielded_general_threads_ > 0u);
      --yielded_general_threads_;
      handoff_hot_.general_running.fetch_add(1, std::memory_order_release);
    }

    IncrementTierCounterLocked(effective_tier);
    g_tls_state.holding_token = true;
    SyncSlowPathHintsLocked();
    lk.unlock();

    if (stranding_wake) {
      RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "scheduler_stranding_wake",
                          KV("tier", WorkloadTierName(effective_tier)),
                          KV("general_threads", wake_gen_threads),
                          KV("max_threads", wake_max_threads));
    }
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
    DecrementTierCounterLocked(tier);

    if (is_control) {
      assert(control_running_ > 0u);
      --control_running_;
      ++blocked_control_threads_;
    } else {
      // Decrement `general_running` BEFORE incrementing
      // `blocked_general_threads_` so `running + blocked + yielded <=
      // general_threads_` holds at every single instruction.
      const uint32_t prev_running =
          handoff_hot_.general_running.fetch_sub(1, std::memory_order_release);
      assert(prev_running > 0u);
      (void)prev_running;
      ++blocked_general_threads_;
    }

    // Release the compute token with `seq_cst` and publish slow-path hints
    // strictly BEFORE `PlanGeneralWakeOrSpawnLocked()` so Dekker handshakes
    // see updated `slow_eligible_count` / `slow_tier_runnable_count` before
    // reading `spinning_mask`.
    const uint32_t prev_active =
        handoff_hot_.active_compute.fetch_sub(1, std::memory_order_seq_cst);
    assert(prev_active > 0u);
    (void)prev_active;
    SyncSlowPathHintsLocked();

    if (is_control) {
      if (!l0_control_queue_.empty()) {
        PlanControlWakeOrSpawnLocked(/*allow_spawn=*/!stopping_,
                                     &notify_control, &spawn_ticket);
      }

      // Blocking on a control-lane worker also releases a shared
      // `active_compute` token. When no control worker was woken/spawned (or
      // extra compute headroom remains for general-lane queues), wake or
      // elastically spawn a general worker so queued `L0_OLTP`/`L1`/`L2` tasks
      // are never stranded while control threads wait on locks or I/O.
      const bool has_general_queue_work =
          !l0_oltp_queue_.empty() || !l1_ring_.Empty() || !l2_ring_.Empty();
      if (!spawn_ticket.active && HasEligibleGeneralTaskLocked() &&
          (!notify_control ||
           (has_general_queue_work &&
            (handoff_hot_.active_compute.load(std::memory_order_acquire) + 1u) <
                compute_cores_))) {
        (void)PlanGeneralWakeOrSpawnLocked(/*allow_spawn=*/!stopping_,
                                           &notify_general, &spawn_ticket);
      }
    } else {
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
    // Decrement `blocked_general_threads_` strictly before incrementing
    // `general_running` so `running + blocked + yielded <= general_threads_`
    // holds at every single instruction.
    assert(blocked_general_threads_ > 0u);
    --blocked_general_threads_;
    handoff_hot_.general_running.fetch_add(1, std::memory_order_release);
  }

  handoff_hot_.active_compute.fetch_add(1, std::memory_order_acq_rel);
  IncrementTierCounterLocked(tier);
  g_tls_state.holding_token = true;
  SyncSlowPathHintsLocked();
}

}  // namespace rocksql
