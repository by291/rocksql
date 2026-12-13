// =============================================================================
// runtime/resource/cooperative_scheduler.cpp — Unified Core-Aligned MLFQ Scheduler
// =============================================================================
//
// Implements `rocksql::CooperativeScheduler` with strict lock-hierarchy,
// non-blocking blocking-wait exit, zero-wait thread reaping, and cache-line-
// aligned cooperative yield signaling.
// =============================================================================

#include "runtime/resource/cooperative_scheduler.hpp"

#include <algorithm>
#include <bit>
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
#include <system_error>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/logging.hpp"
#include "runtime/observability/session_activity.hpp"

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

// Architecture-specific spin-wait pause hint that avoids pipeline speculation
// penalties and memory-order clear storms during bounded direct-handoff spins.
// On both Apple Silicon and Linux ARM64 servers (Neoverse/Ampere), `yield` is
// a 1-cycle NOP whereas `isb` provides a ~10-25 cycle pause across GCC/Clang
// and MSVC (`__isb`).
inline void CpuPause() noexcept {
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  __asm__ __volatile__("isb" ::: "memory");
#elif defined(_M_ARM64)
  __isb(_ARM64_BARRIER_SY);
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

// Cap simultaneous spinning workers so idle excess cores on 14..128-core hosts
// park cleanly instead of burning full `spin_before_park_us` loops while
// `TryDirectHandoffL0Oltp` packs handoffs onto the lowest spinning slots.
// Capping at 8 absorbs 8-way concurrent OLTP bursts without slow-path fallbacks
// while still keeping excess cores parked on 12..128-core servers.
inline uint32_t MaxConcurrentSpinners(uint32_t compute_cores) noexcept {
  constexpr uint32_t kMaxSpinnersCap = 8u;
  const uint32_t scaled = std::max(4u, (compute_cores * 2u) / 3u);
  return std::min(compute_cores, std::min(scaled, kMaxSpinnersCap));
}

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
inline uint64_t ReadCntFrqHz() noexcept {
  static const uint64_t kFreq = []() noexcept -> uint64_t {
    uint64_t freq = 0;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(freq));
    return freq;
  }();
  return kFreq;
}

inline uint64_t ReadCntVct() noexcept {
  uint64_t val = 0;
  __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(val));
  return val;
}
#endif

// Stack-local spin deadline timer with lazy, idempotent `Start()`.
// Uses the ARM64 architectural virtual counter (`CNTVCT_EL0` / `CNTFRQ_EL0`)
// on both Linux ARM64 and macOS ARM64 (~1 ns, zero syscall/vDSO overhead),
// falling back transparently to `std::chrono::steady_clock` on x86_64,
// other architectures, or if `CNTFRQ_EL0` reports 0 / an out-of-range rate.
struct SpinTimer {
  explicit SpinTimer(uint32_t spin_us) noexcept : spin_us_(spin_us) {}

  void Start() noexcept {
    if (started_) {
      return;
    }
    started_ = true;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    const uint64_t freq = ReadCntFrqHz();
    const uint64_t max_us = std::max<uint64_t>(uint64_t{spin_us_}, 1000ULL);
    const bool use_hw =
        (freq > 0u) &&
        (freq <= (std::numeric_limits<uint64_t>::max() - 999'999ULL) / max_us);
    if (use_hw) {
      use_hw_counter_ = true;
      start_ticks_ = ReadCntVct();
      budget_ticks_ = (uint64_t{spin_us_} * freq + 999'999ULL) / 1'000'000ULL;
      return;
    }
#endif
    deadline_ = std::chrono::steady_clock::now() +
                std::chrono::microseconds(spin_us_);
  }

  [[nodiscard]] bool Expired() const noexcept {
    assert(started_);
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    if (use_hw_counter_) {
      return (ReadCntVct() - start_ticks_) >= budget_ticks_;
    }
#endif
    return std::chrono::steady_clock::now() >= deadline_;
  }

 private:
  uint32_t spin_us_ = 0;
  bool started_ = false;
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  bool use_hw_counter_ = false;
  uint64_t start_ticks_ = 0;
  uint64_t budget_ticks_ = 0;
#endif
  std::chrono::steady_clock::time_point deadline_{};
};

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
    slow_hints_.stopping.store(true, std::memory_order_seq_cst);

    // Wait for any in-flight spawns or worker-side reaps started before
    // `stopping_ = true` so `workers_` contains every live or retiring handle.
    lifecycle_cv_.wait(lk, [this]() {
      return pending_spawns_ == 0 && pending_reaps_ == 0;
    });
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
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "scheduler_max_threads_saturated",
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

// -----------------------------------------------------------------------------
// Internal Accounting, Eligibility & Elastic Spawn Planning (Under `mu_`)
// -----------------------------------------------------------------------------

bool CooperativeScheduler::TryAcquireComputeToken(uint32_t limit) noexcept {
  uint32_t cur = handoff_hot_.active_compute.load(std::memory_order_acquire);
  while (cur < limit) {
    if (handoff_hot_.active_compute.compare_exchange_weak(
            cur, cur + 1u, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

bool CooperativeScheduler::HasSpinnerSlotAvailable() const noexcept {
  const uint32_t compute_limit =
      cold_config_.compute_cores.load(std::memory_order_acquire);
  const uint32_t max_spinners = MaxConcurrentSpinners(compute_limit);
  const uint64_t cur_mask =
      handoff_hot_.spinning_mask.load(std::memory_order_relaxed);
  return static_cast<uint32_t>(std::popcount(cur_mask)) < max_spinners;
}

bool CooperativeScheduler::TryDirectHandoffL0Oltp(
    std::function<void()>* task) noexcept {
  if (task == nullptr) {
    return false;
  }

  // Zero-write hint check before attempting any atomic RMW on `spinning_mask`.
  const uint32_t compute_limit =
      cold_config_.compute_cores.load(std::memory_order_acquire);
  if (handoff_hot_.active_compute.load(std::memory_order_relaxed) >=
      compute_limit) {
    return false;
  }

  // Claim the lowest-index spinning core slot so steady-state `L0_OLTP` packs
  // onto hot cores `0..K-1` while unused cores stay parked.
  uint64_t mask = handoff_hot_.spinning_mask.load(std::memory_order_acquire);
  uint32_t slot_idx = kNoHandoffSlot;
  while (mask != 0u) {
    const uint32_t candidate = static_cast<uint32_t>(std::countr_zero(mask));
    const uint64_t bit = uint64_t{1} << candidate;
    if (handoff_hot_.spinning_mask.compare_exchange_weak(
            mask, mask & ~bit, std::memory_order_seq_cst,
            std::memory_order_acquire)) {
      slot_idx = candidate;
      break;
    }
  }
  if (slot_idx >= kMaxHandoffSlots) {
    return false;
  }

  CoreWorkerSlot& slot = handoff_slots_[slot_idx];

  // Re-check `stopping` and `l0_waiting_count` with `seq_cst` strictly after
  // claiming the spin bit to close `Stop()` and `L0_TXN_CONTROL`
  // priority-inversion races, then acquire a compute token before touching
  // `general_running` or `slot.task`.
  if (slow_hints_.stopping.load(std::memory_order_seq_cst) ||
      slow_hints_.l0_waiting_count.load(std::memory_order_seq_cst) > 0u ||
      !TryAcquireComputeToken(
          cold_config_.compute_cores.load(std::memory_order_acquire))) {
    slot.state.store(static_cast<uint8_t>(HandoffSlotState::CANCELLED),
                     std::memory_order_release);
    return false;
  }

  // Publish `general_running` with `release` strictly before `READY` so
  // `HandleEnterBlocking()` / `AvailableGeneralLocked()` never observe the
  // worker executing a task while `general_running` excludes it.
  handoff_hot_.general_running.fetch_add(1, std::memory_order_release);
  slot.task = std::move(*task);
  slot.state.store(static_cast<uint8_t>(HandoffSlotState::READY),
                   std::memory_order_release);

  // Total-order Dekker check against slow-path wake suppression: if a
  // concurrent slow-path producer suppressed `notify_one()` relying on our
  // stolen spinner before we cleared its bit with `seq_cst`, wake one sleeping
  // worker now.
  if (slow_hints_.slow_eligible_count.load(std::memory_order_seq_cst) > 0u) {
    general_cv_.notify_one();
  }
  return true;
}

CooperativeScheduler::HandoffResult CooperativeScheduler::SpinForHandoff(
    uint32_t slot_idx, uint32_t local_reconfig_epoch,
    std::function<void()>* out_task) noexcept {
  assert(slot_idx < kMaxHandoffSlots);
  assert(out_task != nullptr);

  const uint32_t spin_us =
      cold_config_.spin_before_park_us.load(std::memory_order_acquire);
  if (spin_us == 0u || !HasSpinnerSlotAvailable()) {
    return HandoffResult::FALLBACK_TO_SLOW_PATH;
  }

  CoreWorkerSlot& slot = handoff_slots_[slot_idx];
  const uint64_t bit = uint64_t{1} << slot_idx;

  auto has_slow_work = [this](std::memory_order mo) noexcept -> bool {
    if (slow_hints_.slow_eligible_count.load(mo) > 0u) {
      return true;
    }
    if (slow_hints_.slow_tier_runnable_count.load(mo) == 0u) {
      return false;
    }
    const std::memory_order compute_mo = (mo == std::memory_order_seq_cst)
                                             ? std::memory_order_seq_cst
                                             : std::memory_order_relaxed;
    return handoff_hot_.active_compute.load(compute_mo) <
           cold_config_.compute_cores.load(std::memory_order_acquire);
  };

  auto consume_ready_slot = [&]() noexcept -> HandoffResult {
    *out_task = std::move(slot.task);
    slot.task = nullptr;
    slot.state.store(static_cast<uint8_t>(HandoffSlotState::IDLE),
                     std::memory_order_relaxed);
    slot.direct_handoffs.fetch_add(1, std::memory_order_relaxed);
    g_tls_state.current_tier = WorkloadTier::L0_OLTP;
    g_tls_state.holding_token = true;
    return HandoffResult::GOT_TASK;
  };

  auto publish_and_dekker_check = [&]() noexcept -> bool {
    slot.state.store(static_cast<uint8_t>(HandoffSlotState::SPINNING),
                     std::memory_order_relaxed);
    // Publish `spinning_mask` bit with `seq_cst` strictly before reading
    // slow-path hints so either a concurrent slow-path producer sees our bit
    // and suppresses its CV wakeup or we observe its hint store and withdraw.
    handoff_hot_.spinning_mask.fetch_or(bit, std::memory_order_seq_cst);
    return !slow_hints_.stopping.load(std::memory_order_seq_cst) &&
           !has_slow_work(std::memory_order_seq_cst) &&
           cold_config_.reconfigure_epoch.load(std::memory_order_seq_cst) ==
               local_reconfig_epoch;
  };

  auto should_withdraw_relaxed = [&]() noexcept -> bool {
    return slow_hints_.stopping.load(std::memory_order_relaxed) ||
           has_slow_work(std::memory_order_relaxed) ||
           cold_config_.reconfigure_epoch.load(std::memory_order_relaxed) !=
               local_reconfig_epoch;
  };

  SpinTimer timer(spin_us);

  if (publish_and_dekker_check()) {
    constexpr uint32_t kInitialFastPollIters = 16u;
    constexpr uint32_t kPauseItersPerClockCheck = 64u;
    constexpr uint32_t kSlowHintCheckStride = 8u;
    static_assert((kSlowHintCheckStride & (kSlowHintCheckStride - 1u)) == 0u,
                  "kSlowHintCheckStride must be a power of two");

    enum class BurstOutcome : uint8_t {
      CONTINUE = 0,
      GOT_TASK = 1,
      RETURN_SLOW_PATH = 2,
      WITHDRAW = 3,
    };

    // Shared inner poll burst: polls `slot.state` on every iteration for
    // sub-15ns handoff latency and checks `slow_hints_` every 8 iterations
    // (`(iter & 7u) == 7u`) to cut cross-core cache-line traffic.
    auto run_poll_burst = [&](uint32_t iters) noexcept -> BurstOutcome {
      for (uint32_t iter = 0; iter < iters; ++iter) {
        const uint8_t st = slot.state.load(std::memory_order_acquire);
        if (st == static_cast<uint8_t>(HandoffSlotState::READY)) {
          return BurstOutcome::GOT_TASK;
        }
        if (st == static_cast<uint8_t>(HandoffSlotState::CANCELLED)) {
          // Producer already cleared `bit` before writing `CANCELLED`;
          // reset to `IDLE` and only re-publish if no slow work/stop raced
          // and the spin deadline has not elapsed. Never fall into `Withdraw`
          // without first re-publishing `bit`.
          slot.state.store(static_cast<uint8_t>(HandoffSlotState::IDLE),
                           std::memory_order_relaxed);
          timer.Start();
          if (slow_hints_.stopping.load(std::memory_order_seq_cst) ||
              has_slow_work(std::memory_order_seq_cst) ||
              slow_hints_.l0_waiting_count.load(std::memory_order_seq_cst) >
                  0u ||
              cold_config_.reconfigure_epoch.load(std::memory_order_seq_cst) !=
                  local_reconfig_epoch ||
              timer.Expired()) {
            return BurstOutcome::RETURN_SLOW_PATH;
          }
          if (!publish_and_dekker_check()) {
            return BurstOutcome::WITHDRAW;
          }
          continue;
        }

        if ((iter & (kSlowHintCheckStride - 1u)) ==
                (kSlowHintCheckStride - 1u) &&
            should_withdraw_relaxed()) {
          return BurstOutcome::WITHDRAW;
        }
        CpuPause();
      }
      return BurstOutcome::CONTINUE;
    };

    // Phase 1: Clock-free initial fast-poll burst so immediate back-to-back
    // `L0_OLTP` handoffs execute 0 clock reads on every OS and architecture.
    BurstOutcome outcome = run_poll_burst(kInitialFastPollIters);
    if (outcome == BurstOutcome::GOT_TASK) {
      return consume_ready_slot();
    }
    if (outcome == BurstOutcome::RETURN_SLOW_PATH) {
      return HandoffResult::FALLBACK_TO_SLOW_PATH;
    }

    // Phase 2: Timed spin loop sampling `timer.Expired()` once per 64 pauses.
    if (outcome == BurstOutcome::CONTINUE) {
      timer.Start();
      while (!timer.Expired()) {
        outcome = run_poll_burst(kPauseItersPerClockCheck);
        if (outcome == BurstOutcome::GOT_TASK) {
          return consume_ready_slot();
        }
        if (outcome == BurstOutcome::RETURN_SLOW_PATH) {
          return HandoffResult::FALLBACK_TO_SLOW_PATH;
        }
        if (outcome == BurstOutcome::WITHDRAW) {
          break;
        }
      }
    }
  }

  // Withdraw: reclaim ownership of `bit` with `seq_cst`. If `(prev_mask & bit)
  // == 0`, a producer already claimed `bit` and is guaranteed to publish
  // `READY` or `CANCELLED` within nanoseconds; wait so accepted tasks drain.
  const uint64_t prev_mask =
      handoff_hot_.spinning_mask.fetch_and(~bit, std::memory_order_seq_cst);
  if ((prev_mask & bit) != 0u) {
    slot.state.store(static_cast<uint8_t>(HandoffSlotState::IDLE),
                     std::memory_order_relaxed);
    return HandoffResult::FALLBACK_TO_SLOW_PATH;
  }

  for (;;) {
    const uint8_t st = slot.state.load(std::memory_order_acquire);
    if (st == static_cast<uint8_t>(HandoffSlotState::READY)) {
      return consume_ready_slot();
    }
    if (st == static_cast<uint8_t>(HandoffSlotState::CANCELLED)) {
      slot.state.store(static_cast<uint8_t>(HandoffSlotState::IDLE),
                       std::memory_order_relaxed);
      return HandoffResult::FALLBACK_TO_SLOW_PATH;
    }
    CpuPause();
  }
}

void CooperativeScheduler::SyncColdConfigLocked() noexcept {
  cold_config_.compute_cores.store(compute_cores_, std::memory_order_release);
  cold_config_.interactive_max_cores.store(interactive_max_cores_,
                                           std::memory_order_release);
  cold_config_.olap_max_cores.store(olap_max_cores_, std::memory_order_release);
  cold_config_.max_queued_tasks.store(max_queued_tasks_,
                                      std::memory_order_release);
  cold_config_.spin_before_park_us.store(spin_before_park_us_,
                                         std::memory_order_release);
}

void CooperativeScheduler::SyncSlowPathHintsLocked() noexcept {
  auto clamp_u32 = [](size_t v) noexcept -> uint32_t {
    return static_cast<uint32_t>(
        std::min<size_t>(v, std::numeric_limits<uint32_t>::max()));
  };

  const uint32_t l0_waiting =
      clamp_u32(l0_control_queue_.size() + l0_oltp_queue_.size());
  const uint32_t total_queued = clamp_u32(TotalQueuedLocked());
  const uint32_t slow_tier_runnable = clamp_u32(TierRunnableDemandLocked());
  const uint32_t slow_eligible = clamp_u32(EligibleGeneralDemandLocked());

  // Publish coordination hints with `seq_cst` so every slow-path <->
  // lock-free fast-path Dekker handshake observes a total order.
  slow_hints_.l0_waiting_count.store(l0_waiting, std::memory_order_seq_cst);
  slow_hints_.total_queued.store(total_queued, std::memory_order_seq_cst);
  slow_hints_.slow_tier_runnable_count.store(slow_tier_runnable,
                                             std::memory_order_seq_cst);
  slow_hints_.slow_eligible_count.store(slow_eligible,
                                        std::memory_order_seq_cst);
  slow_hints_.active_l1.store(active_l1_, std::memory_order_relaxed);
  slow_hints_.active_l2.store(active_l2_, std::memory_order_relaxed);
  slow_hints_.yielded_total.store(
      yielded_general_threads_ + yielded_control_threads_,
      std::memory_order_seq_cst);
  slow_hints_.exited_workers_pending.store(
      exited_worker_ids_.empty() ? 0u : 1u, std::memory_order_seq_cst);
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
  SyncSlowPathHintsLocked();
}

uint32_t CooperativeScheduler::AllocateHandoffSlotLocked() noexcept {
  if (allocated_handoff_slots_mask_ == ~uint64_t{0}) {
    return kNoHandoffSlot;
  }
  const uint32_t idx =
      static_cast<uint32_t>(std::countr_one(allocated_handoff_slots_mask_));
  if (idx >= kMaxHandoffSlots) {
    return kNoHandoffSlot;
  }
  allocated_handoff_slots_mask_ |= (uint64_t{1} << idx);
  assert((handoff_hot_.spinning_mask.load(std::memory_order_relaxed) &
          (uint64_t{1} << idx)) == 0u);
  handoff_slots_[idx].state.store(static_cast<uint8_t>(HandoffSlotState::IDLE),
                                  std::memory_order_relaxed);
  return idx;
}

void CooperativeScheduler::ReleaseHandoffSlotLocked(
    uint32_t slot_idx) noexcept {
  if (slot_idx >= kMaxHandoffSlots) {
    return;
  }
  const uint64_t bit = uint64_t{1} << slot_idx;
  assert((allocated_handoff_slots_mask_ & bit) != 0u);
  assert((handoff_hot_.spinning_mask.load(std::memory_order_relaxed) & bit) ==
         0u);
  handoff_slots_[slot_idx].state.store(
      static_cast<uint8_t>(HandoffSlotState::IDLE), std::memory_order_relaxed);
  allocated_handoff_slots_mask_ &= ~bit;
}

size_t CooperativeScheduler::TotalQueuedLocked() const noexcept {
  return l0_control_queue_.size() + l0_oltp_queue_.size() +
         l1_ring_.queued_count + l2_ring_.queued_count;
}

size_t CooperativeScheduler::TierRunnableDemandLocked() const noexcept {
  const size_t l0_queued = l0_control_queue_.size() + l0_oltp_queue_.size();
  if (l0_queued > 0) {
    return l0_queued;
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

  return l1_runnable + l2_runnable;
}

uint32_t CooperativeScheduler::AvailableGeneralWithRunningLocked(
    uint32_t running) const noexcept {
  const uint32_t busy =
      running + blocked_general_threads_ + yielded_general_threads_;
  assert(busy <= general_threads_);
  return general_threads_ - busy;
}

uint32_t CooperativeScheduler::AvailableGeneralLocked() const noexcept {
  return AvailableGeneralWithRunningLocked(
      handoff_hot_.general_running.load(std::memory_order_acquire));
}

uint32_t CooperativeScheduler::AvailableControlLocked() const noexcept {
  const uint32_t busy =
      control_running_ + blocked_control_threads_ + yielded_control_threads_;
  assert(busy <= control_threads_);
  return control_threads_ - busy;
}

size_t CooperativeScheduler::EligibleGeneralDemandLocked(
    uint32_t active_compute) const noexcept {
  if (active_compute >= compute_cores_) {
    return 0;
  }

  const size_t compute_headroom =
      static_cast<size_t>(compute_cores_ - active_compute);
  return std::min(compute_headroom, TierRunnableDemandLocked());
}

size_t CooperativeScheduler::EligibleGeneralDemandLocked() const noexcept {
  return EligibleGeneralDemandLocked(
      handoff_hot_.active_compute.load(std::memory_order_seq_cst));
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
  if (handoff_hot_.active_compute.load(std::memory_order_acquire) >
      compute_cores_) {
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
  // Load `active_compute` with `seq_cst` to pair with fast-finish's `seq_cst`
  // decrement before checking `yielded_total`.
  if (handoff_hot_.active_compute.load(std::memory_order_seq_cst) >=
      compute_cores_) {
    return false;
  }
  if (tier == WorkloadTier::L2_OLAP) {
    return active_l2_ < olap_max_cores_;
  }
  return (active_l1_ + active_l2_) < interactive_max_cores_;
}

bool CooperativeScheduler::IsStrandingPreventionTriggeredLocked(
    bool is_control, uint32_t general_running) const noexcept {
  // Any in-flight spawn already holds a slot in `general_threads_` /
  // `control_threads_`, so `Available*Locked() == 0u` guarantees zero idle and
  // zero spawning threads (whether capped at `max_threads_` or after any
  // `FinishSpawnWorker` failure rollback).
  if (!is_control) {
    return general_running == 0u &&
           AvailableGeneralWithRunningLocked(general_running) == 0u &&
           (!l0_oltp_queue_.empty() ||
            (!l0_control_queue_.empty() && control_running_ == 0u &&
             AvailableControlLocked() == 0u));
  }
  return !l0_control_queue_.empty() && control_running_ == 0u &&
         AvailableControlLocked() == 0u;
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
      handoff_hot_.active_compute.load(std::memory_order_seq_cst) <
          compute_cores_) {
    return true;
  }

  const uint32_t general_running =
      handoff_hot_.general_running.load(std::memory_order_acquire);
  if (yielded_general_threads_ > 0u &&
      IsStrandingPreventionTriggeredLocked(/*is_control=*/false,
                                           general_running)) {
    return true;
  }
  if (yielded_control_threads_ > 0u &&
      IsStrandingPreventionTriggeredLocked(/*is_control=*/true,
                                           general_running)) {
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
    } else if (!l0_oltp_queue_.empty()) {
      *out_task = std::move(l0_oltp_queue_.front());
      l0_oltp_queue_.pop_front();
      *out_tier = WorkloadTier::L0_OLTP;
    } else if (l1_ring_.Pop(out_task)) {
      *out_tier = WorkloadTier::L1_INTERACTIVE;
    } else if (l2_ring_.Pop(out_task)) {
      *out_tier = WorkloadTier::L2_OLAP;
    } else {
      return false;
    }
    handoff_hot_.active_compute.fetch_add(1, std::memory_order_acq_rel);
    handoff_hot_.general_running.fetch_add(1, std::memory_order_release);
    return true;
  }

  WorkloadTier eligible_tier = WorkloadTier::L0_OLTP;
  if (!l0_control_queue_.empty()) {
    eligible_tier = WorkloadTier::L0_TXN_CONTROL;
  } else if (!l0_oltp_queue_.empty()) {
    eligible_tier = WorkloadTier::L0_OLTP;
  } else {
    // `l0_waiting_count == 0`: admit `L1_INTERACTIVE` or `L2_OLAP` strictly
    // within their core caps while reserving room for already-yielded tasks.
    const uint32_t l1_l2_claimed =
        active_l1_ + active_l2_ + yielded_l1_threads_ + yielded_l2_threads_;
    const uint32_t l2_claimed = active_l2_ + yielded_l2_threads_;
    if (!l1_ring_.Empty() && l1_l2_claimed < interactive_max_cores_) {
      eligible_tier = WorkloadTier::L1_INTERACTIVE;
    } else if (!l2_ring_.Empty() && l2_claimed < olap_max_cores_) {
      eligible_tier = WorkloadTier::L2_OLAP;
    } else {
      return false;
    }
  }

  // Acquire the compute token BEFORE popping so a concurrent fast-path
  // `L0_OLTP` handoff taking the last core never leaves a popped task orphaned.
  if (!TryAcquireComputeToken(compute_cores_)) {
    return false;
  }

  switch (eligible_tier) {
    case WorkloadTier::L0_TXN_CONTROL:
      *out_task = std::move(l0_control_queue_.front());
      l0_control_queue_.pop_front();
      break;
    case WorkloadTier::L0_OLTP:
      *out_task = std::move(l0_oltp_queue_.front());
      l0_oltp_queue_.pop_front();
      break;
    case WorkloadTier::L1_INTERACTIVE: {
      const bool popped = l1_ring_.Pop(out_task);
      assert(popped);
      (void)popped;
      break;
    }
    case WorkloadTier::L2_OLAP: {
      const bool popped = l2_ring_.Pop(out_task);
      assert(popped);
      (void)popped;
      break;
    }
  }

  *out_tier = eligible_tier;
  handoff_hot_.general_running.fetch_add(1, std::memory_order_release);
  return true;
}

void CooperativeScheduler::ReserveInitialCoreThreadsLocked(
    std::vector<SpawnTicket>* out_tickets) {
  started_ = true;
  slow_hints_.started.store(true, std::memory_order_release);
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
  // Single-snapshot read of `active_compute` ensures saturation detection and
  // `EligibleGeneralDemandLocked(active_compute)` cannot diverge across calls.
  const uint32_t active_compute =
      handoff_hot_.active_compute.load(std::memory_order_seq_cst);
  if (active_compute >= compute_cores_) {
    // All `compute_cores_` slots are busy; allow `L0_TXN_CONTROL` to spill to
    // the isolated control-reserved lane immediately.
    return true;
  }

  const size_t eligible = EligibleGeneralDemandLocked(active_compute);
  if (eligible == 0) {
    return false;
  }

  // Spinner-aware wake suppression: `SyncSlowPathHintsLocked()` already
  // published `slow_eligible_count` / `slow_tier_runnable_count` (`seq_cst`)
  // before `PlanGeneralWakeOrSpawnLocked()`, so loading `spinning_mask` with
  // `seq_cst` completes the Dekker handshake with entering/leaving spinners.
  const size_t spinners = static_cast<size_t>(std::popcount(
      handoff_hot_.spinning_mask.load(std::memory_order_seq_cst)));
  if (sleeping_general_workers_ > 0u) {
    if (eligible > spinners) {
      *notify_general = true;
    } else {
      ++wakeup_suppressions_;
    }
  }

  const uint32_t avail = AvailableGeneralLocked();
  if (avail < eligible) {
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
  ticket.handoff_slot_idx =
      (!is_control && is_core) ? AllocateHandoffSlotLocked() : kNoHandoffSlot;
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
  char spawn_err_buf[256] = {};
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
          ticket.is_core, ticket.handoff_slot_idx);
    }

    {
      std::lock_guard<std::mutex> tlk(threads_mu_);
      workers_.splice(workers_.end(), staged);
    }
    spawn_ok = true;
  } catch (const std::bad_alloc& ex) {
    spawn_ok = false;
    std::snprintf(spawn_err_buf, sizeof(spawn_err_buf), "%s",
                  ex.what() != nullptr ? ex.what() : "std::bad_alloc");
  } catch (const std::system_error& ex) {
    spawn_ok = false;
    std::snprintf(spawn_err_buf, sizeof(spawn_err_buf), "%s",
                  ex.what() != nullptr ? ex.what() : "std::system_error");
  } catch (const std::exception& ex) {
    spawn_ok = false;
    std::snprintf(spawn_err_buf, sizeof(spawn_err_buf), "%s",
                  ex.what() != nullptr ? ex.what() : "std::exception");
  } catch (...) {
    spawn_ok = false;
    std::snprintf(spawn_err_buf, sizeof(spawn_err_buf), "%s",
                  "unknown exception");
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
        if (ticket.is_core) {
          if (live_core_threads_ > 0u) {
            --live_core_threads_;
          }
          ReleaseHandoffSlotLocked(ticket.handoff_slot_idx);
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

  // Emit OS thread creation failure diagnostics strictly outside `mu_` and
  // `threads_mu_`, rate-limited so transient `EAGAIN`/`ENOMEM` storms cannot
  // flood the emergency sink.
  if (!spawn_ok) {
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, ERROR, 1000, "scheduler_thread_spawn_failed",
                        KV("is_control", ticket.is_control),
                        KV("is_core", ticket.is_core),
                        KV("msg", static_cast<const char*>(spawn_err_buf)));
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
    slow_hints_.exited_workers_pending.store(0u, std::memory_order_seq_cst);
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
          sched->slow_hints_.exited_workers_pending.store(
              sched->exited_worker_ids_.empty() ? 0u : 1u,
              std::memory_order_seq_cst);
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

void CooperativeScheduler::GeneralWorkerLoop(uint64_t worker_id, bool is_core,
                                             uint32_t handoff_slot_idx) {
  ScopedWorkerTlsGuard tls_guard(this, /*is_control=*/false);
  ScopedBlockingWaitHooks hooks_guard(BlockingWaitHooks{
      &CooperativeScheduler::OnEnterBlocking,
      &CooperativeScheduler::OnExitBlocking,
      this,
  });

  std::unique_lock<std::mutex> lk(mu_);
  uint32_t local_reconfig_epoch =
      cold_config_.reconfigure_epoch.load(std::memory_order_relaxed);
  // Start `true` so initial `lazy_start = false` core threads and reconfig/
  // spurious wakeups park immediately at 0% CPU without an idle spin storm.
  bool spun_this_idle_cycle = true;

  auto pred = [this, &local_reconfig_epoch]() {
    if (stopping_) {
      return true;
    }
    if (cold_config_.reconfigure_epoch.load(std::memory_order_relaxed) !=
        local_reconfig_epoch) {
      return true;
    }
    return HasEligibleGeneralTaskLocked();
  };

  for (;;) {
    std::function<void()> task;
    bool stay_permanent = false;

    // Stage 1: Acquire a task under `mu_` (or via single-shot idle direct-
    // handoff spin when transitioning idle after executing work), leaving `lk`
    // unlocked on break.
    for (;;) {
      bool woke_ready = true;
      stay_permanent = is_core && (live_core_threads_ <= compute_cores_);
      if (!pred()) {
        if (stay_permanent && handoff_slot_idx < kMaxHandoffSlots &&
            !spun_this_idle_cycle &&
            cold_config_.spin_before_park_us.load(std::memory_order_relaxed) >
                0u &&
            HasSpinnerSlotAvailable()) {
          spun_this_idle_cycle = true;
          lk.unlock();
          if (SpinForHandoff(handoff_slot_idx, local_reconfig_epoch, &task) ==
              HandoffResult::GOT_TASK) {
            break;
          }
          lk.lock();
          continue;
        }

        // Once a worker parks on `general_cv_`, reconfig or spurious wakeups
        // must re-park directly without entering a fresh idle spin cycle.
        spun_this_idle_cycle = true;
        ++sleeping_general_workers_;
        if (stay_permanent) {
          general_cv_.wait(lk, pred);
        } else {
          woke_ready = general_cv_.wait_for(lk, idle_shrink_timeout_, pred);
        }
        --sleeping_general_workers_;
      }

      // Refresh `local_reconfig_epoch` immediately on wakeup without treating a
      // `ReconfigureLimits()` notification as an idle retirement timeout;
      // excess core workers re-evaluate `stay_permanent` on the next iteration.
      const uint32_t cur_epoch =
          cold_config_.reconfigure_epoch.load(std::memory_order_relaxed);
      if (cur_epoch != local_reconfig_epoch) {
        local_reconfig_epoch = cur_epoch;
        continue;
      }

      if (!woke_ready && !stopping_ &&
          (!is_core || live_core_threads_ > compute_cores_)) {
        --general_threads_;
        if (is_core) {
          --live_core_threads_;
        }
        ReleaseHandoffSlotLocked(handoff_slot_idx);
        ++idle_retirements_;
        exited_worker_ids_.push_back(worker_id);
        slow_hints_.exited_workers_pending.store(1u,
                                                 std::memory_order_seq_cst);
        return;
      }

      if (stopping_ && TotalQueuedLocked() == 0) {
        --general_threads_;
        if (is_core && live_core_threads_ > 0u) {
          --live_core_threads_;
        }
        ReleaseHandoffSlotLocked(handoff_slot_idx);
        return;
      }

      WorkloadTier tier = WorkloadTier::L0_OLTP;
      if (!TryPopGeneralTaskLocked(&task, &tier)) {
        continue;
      }

      IncrementTierCounterLocked(tier);
      g_tls_state.current_tier = tier;
      g_tls_state.holding_token = true;
      SyncSlowPathHintsLocked();

      const bool wake_resume_on_l0_drain =
          (yielded_general_threads_ + yielded_control_threads_) > 0u &&
          l0_control_queue_.empty() && l0_oltp_queue_.empty() &&
          handoff_hot_.active_compute.load(std::memory_order_acquire) <
              compute_cores_;

      lk.unlock();

      if (wake_resume_on_l0_drain) {
        resume_cv_.notify_all();
      }
      break;
    }

    // Stage 2: Execute `task` outside `mu_` and chain directly into Fast-Finish
    // + `SpinForHandoff` when steady-state `L0_OLTP` requires no slow-path
    // coordination.
    auto release_general_tokens = [this]() noexcept {
      g_tls_state.holding_token = false;
      g_tls_state.current_tier = WorkloadTier::L0_OLTP;

      const uint32_t prev_running =
          handoff_hot_.general_running.fetch_sub(1, std::memory_order_release);
      assert(prev_running > 0u);
      (void)prev_running;
      const uint32_t prev_active =
          handoff_hot_.active_compute.fetch_sub(1, std::memory_order_seq_cst);
      assert(prev_active > 0u);
      (void)prev_active;
    };

    for (;;) {
      // Move `task` into an inner block inside `try` so both execution and
      // destruction of user captures occur outside `mu_` and uncaught
      // exceptions never leak compute/tier tokens.
      try {
        std::function<void()> local_task = std::move(task);
        if (local_task) {
          local_task();
        }
      } catch (const std::exception& ex) {
        RSQL_LOG(GOVERNANCE, ERROR, "scheduler_task_uncaught_exception",
                 KV("worker_id", worker_id), KV("lane", "general"),
                 KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
      } catch (...) {
        RSQL_LOG(GOVERNANCE, ERROR, "scheduler_task_uncaught_exception",
                 KV("worker_id", worker_id), KV("lane", "general"),
                 KV("msg", "unknown exception"));
      }

      const WorkloadTier finish_tier = g_tls_state.current_tier;
      // Only `L0_OLTP` tasks arm the 1-shot direct-handoff spin; `L1`, `L2`,
      // `L0_TXN_CONTROL`, and mid-flight demoted tasks park immediately at 0%
      // CPU once their work drains.
      spun_this_idle_cycle = (finish_tier != WorkloadTier::L0_OLTP);
      const bool can_fast_finish =
          (handoff_slot_idx < kMaxHandoffSlots) && stay_permanent &&
          (finish_tier == WorkloadTier::L0_OLTP) &&
          (cold_config_.spin_before_park_us.load(std::memory_order_relaxed) >
           0u) &&
          !slow_hints_.stopping.load(std::memory_order_acquire) &&
          (cold_config_.reconfigure_epoch.load(std::memory_order_acquire) ==
           local_reconfig_epoch) &&
          (slow_hints_.slow_tier_runnable_count.load(
               std::memory_order_acquire) == 0u) &&
          (slow_hints_.yielded_total.load(std::memory_order_acquire) == 0u) &&
          (slow_hints_.exited_workers_pending.load(
               std::memory_order_acquire) == 0u);

      bool need_slow_token_release = true;
      if (can_fast_finish) {
        release_general_tokens();

        // Total-order Dekker re-checks after `seq_cst` token release: if
        // yielded workers, slow-path runnable work (note: capped `L1`/`L2`
        // backlogs keep `slow_tier_runnable_count == 0`), stopping, or pending
        // thread reaps appeared concurrently, fall back to `mu_` slow path.
        const bool dekker_slow_path =
            (slow_hints_.yielded_total.load(std::memory_order_seq_cst) > 0u) ||
            (slow_hints_.slow_tier_runnable_count.load(
                 std::memory_order_seq_cst) > 0u) ||
            slow_hints_.stopping.load(std::memory_order_seq_cst) ||
            (slow_hints_.exited_workers_pending.load(
                 std::memory_order_seq_cst) > 0u);
        if (!dekker_slow_path) {
          spun_this_idle_cycle = true;
          task = nullptr;
          if (SpinForHandoff(handoff_slot_idx, local_reconfig_epoch, &task) ==
              HandoffResult::GOT_TASK) {
            continue;
          }
        }
        need_slow_token_release = false;
      }

      lk.lock();
      if (need_slow_token_release) {
        release_general_tokens();
        DecrementTierCounterLocked(finish_tier);
      }
      SyncSlowPathHintsLocked();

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
      break;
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
      slow_hints_.exited_workers_pending.store(1u, std::memory_order_seq_cst);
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
    handoff_hot_.active_compute.fetch_add(1, std::memory_order_acq_rel);
    g_tls_state.current_tier = WorkloadTier::L0_TXN_CONTROL;
    g_tls_state.holding_token = true;
    SyncSlowPathHintsLocked();

    lk.unlock();

    try {
      std::function<void()> local_task = std::move(task);
      if (local_task) {
        local_task();
      }
    } catch (const std::exception& ex) {
      RSQL_LOG(GOVERNANCE, ERROR, "scheduler_task_uncaught_exception",
               KV("worker_id", worker_id), KV("lane", "control"),
               KV("msg", ex.what() != nullptr ? ex.what() : "std::exception"));
    } catch (...) {
      RSQL_LOG(GOVERNANCE, ERROR, "scheduler_task_uncaught_exception",
               KV("worker_id", worker_id), KV("lane", "control"),
               KV("msg", "unknown exception"));
    }

    lk.lock();
    const WorkloadTier finish_tier = g_tls_state.current_tier;
    g_tls_state.holding_token = false;
    g_tls_state.current_tier = WorkloadTier::L0_TXN_CONTROL;

    assert(control_running_ > 0u);
    --control_running_;
    const uint32_t prev_active =
        handoff_hot_.active_compute.fetch_sub(1, std::memory_order_seq_cst);
    assert(prev_active > 0u);
    (void)prev_active;
    DecrementTierCounterLocked(finish_tier);
    SyncSlowPathHintsLocked();

    const bool notify_resume = ShouldWakeYieldedLocked();
    bool notify_general = false;
    SpawnTicket spawn_ticket;

    // Control workers only pop `l0_control_queue_` on their next loop
    // iteration. When releasing `active_compute` opens compute headroom for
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
          (handoff_hot_.active_compute.load(std::memory_order_acquire) + 1u) <
              compute_cores_))) {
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
