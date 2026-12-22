#pragma once

// =============================================================================
// runtime/cooperative_scheduler.hpp — Unified Core-Aligned MLFQ Scheduler
// =============================================================================
//
// Single-pool, core-aligned cooperative Multi-Level Feedback Queue (MLFQ)
// scheduler shared by wire sessions, intra-query parallel pipelines/gathers,
// and background maintenance (`AUTO-ANALYZE`).
//
// Layering Invariant:
//   Lives strictly inside `rocksql_common` with ZERO `storage/`, `txn/`,
//   `execution/`, `server/`, or `<asio/...>` includes so every engine layer
//   consumes one unified scheduler without introducing dependency cycles.
//
// Scheduling & Isolation Model:
//   - Four priority tiers:
//       1. `L0_TXN_CONTROL`: transaction lifecycle (`COMMIT`, `ROLLBACK`,
//          `SAVEPOINT`, teardown/abort); always bypasses `max_queued_tasks`
//          and owns an isolated reserved lane with elastic blocking
//          compensation (ceiling `max_threads + l0_control_reserved * 4`).
//       2. `L0_OLTP`: default query entry; eligible up to 100% of
//          `compute_cores`.
//       3. `L1_INTERACTIVE`: mid-flight demoted queries; capped at
//          `interactive_max_cores` (`<= 75%` of `compute_cores`) and yields
//          cooperatively whenever `L0` work waits or caps are exceeded.
//       4. `L2_OLAP`: heavy analytical queries and `AUTO-ANALYZE`; hard-capped
//          at `olap_max_cores` (default `max(1, compute_cores / 2)`), scheduled
//          via per-`fair_key` round-robin DRR rings, and yields cooperatively.
//   - Blocking wait compensation (`ScopedBlockingWait` via
//     `common/obs/blocking_wait_scope.hpp`): every scheduler worker installs
//     thread-local blocking hooks so lock/SSI/WAL/`pg_sleep`/`RunParallel`
//     waits release their compute token and spawn bounded elastic compensation
//     threads.
//
// Lock-Hierarchy & Deadlock-Freedom Guarantees:
//   1. `mu_` is a strict leaf mutex relative to all external engine locks
//      (`LockManager`, `SsiManager`, `SessionActivity`): while holding `mu_`,
//      the scheduler NEVER executes user tasks, NEVER destroys user captures,
//      NEVER constructs `std::thread`, NEVER calls `std::thread::join()`, and
//      NEVER acquires `threads_mu_`.
//   2. `OnExitBlocking` is strictly non-blocking: it adjusts counters under
//      `mu_` and returns immediately without parking on `resume_cv_` while a
//      caller wait mutex may be held. Any brief post-wait overcommit is
//      immediately throttled at the next `ShouldYieldFast()` /
//      `YieldIfHigherPriorityWaiting()` boundary.
//   3. Zero detached threads and non-blocking `TrySubmit`: retired elastic
//      threads are reaped exclusively on worker loop ticks between tasks and
//      in `Stop()`, never on `TrySubmit()` callers (e.g., Asio I/O reactor).
// =============================================================================

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <thread>
#include <vector>

#include "common/base/small_function.hpp"
#include "common/base/status.hpp"

namespace rocksql {

class SessionActivity;

// Priority tier for tasks dispatched through `CooperativeScheduler`.
enum class WorkloadTier : uint8_t {
  L0_TXN_CONTROL = 0,  // Transaction control & abort cleanup; bypasses cap
  L0_OLTP = 1,         // Default query entry; up to 100% of compute_cores
  L1_INTERACTIVE = 2,  // Demoted interactive queries; <= interactive_max_cores
  L2_OLAP = 3,         // Heavy OLAP & AUTO-ANALYZE; <= olap_max_cores
};

// Returns the static canonical name string for `pg_stat_activity.workload_tier`.
[[nodiscard]] const char* WorkloadTierName(WorkloadTier tier) noexcept;

// Configuration parameters for `CooperativeScheduler`. Zero values select
// deterministic hardware-aligned defaults.
struct CooperativeSchedulerConfig {
  // Concurrent non-blocked compute budget (`0` => `max(4u, hw_threads)`).
  uint32_t compute_cores = 0;

  // Hard ceiling on general OS threads (`core + elastic compensation`).
  // `0` => `min(max(compute_cores * 8u, 64u), UINT32_MAX)`. Clamped `>= compute_cores`.
  uint32_t max_threads = 0;

  // Hard ceiling on concurrent `L2_OLAP` compute threads and intra-query
  // parallel fanout. `0` => `max(1u, compute_cores / 2u)`. Clamped `[1, compute_cores]`.
  uint32_t olap_max_cores = 0;

  // Ceiling on concurrent `L1_INTERACTIVE + L2_OLAP` compute threads.
  // `0` => `max(olap_max_cores, (compute_cores * 3u + 3u) / 4u)`.
  // Clamped `[olap_max_cores, compute_cores]`.
  uint32_t interactive_max_cores = 0;

  // Concurrent active ceiling on the isolated `L0_TXN_CONTROL` lane when
  // general workers are saturated. Elastic blocking compensation on the control
  // lane scales up to `l0_control_reserved_threads * 4u` OS threads.
  // `0` => `max(2u, compute_cores / 2u)`.
  uint32_t l0_control_reserved_threads = 0;

  // Backpressure ceiling on total queued tasks before non-bypass submissions
  // return `SubmitStatus::QUEUE_FULL`. `0` => `4096`.
  uint32_t max_queued_tasks = 4096;

  // Idle timeout before elastic compensation/control OS threads retire cleanly.
  uint64_t idle_shrink_timeout_ms = 30'000;

  // When `true`, zero OS worker threads are spawned until the first
  // `EnsureStarted()`, `TrySubmit()`, `SubmitAsync()`, or `RunParallel()` call.
  bool lazy_start = true;

  // Bounded spin duration (microseconds) before a permanent core worker parks
  // on `general_cv_`. `0` disables direct-handoff spinning completely.
  // Clamped to `[0, 1000]` in `ResolveConfig()`.
  uint32_t spin_before_park_us = 40;
};

// Point-in-time live telemetry snapshot exported to diagnostics and
// `pg_catalog.rocksql_scheduler_stats`.
struct CooperativeSchedulerStats {
  uint32_t compute_cores = 0;
  uint32_t olap_max_cores = 0;
  uint32_t interactive_max_cores = 0;
  uint32_t max_threads = 0;
  uint32_t l0_control_reserved_threads = 0;

  uint32_t active_compute_threads = 0;
  uint32_t active_l1_threads = 0;
  uint32_t active_l2_threads = 0;
  uint32_t blocked_threads = 0;
  uint32_t live_os_threads = 0;
  uint32_t peak_os_threads = 0;

  uint64_t l0_control_queued = 0;
  uint64_t l0_oltp_queued = 0;
  uint64_t l1_queued = 0;
  uint64_t l2_queued = 0;

  uint64_t demotions_l0_to_l1 = 0;
  uint64_t demotions_l1_to_l2 = 0;
  uint64_t cooperative_yields = 0;
  uint64_t rejected_submissions = 0;

  uint64_t elastic_spawns = 0;
  uint64_t idle_retirements = 0;

  uint64_t direct_handoffs = 0;
  uint64_t wakeup_suppressions = 0;
};

class CooperativeScheduler {
 public:
  enum class SubmitStatus : uint8_t {
    ACCEPTED = 0,
    QUEUE_FULL = 1,
    STOPPING = 2,
  };

  explicit CooperativeScheduler(CooperativeSchedulerConfig cfg = {});
  ~CooperativeScheduler();

  CooperativeScheduler(const CooperativeScheduler&) = delete;
  CooperativeScheduler& operator=(const CooperativeScheduler&) = delete;
  CooperativeScheduler(CooperativeScheduler&&) = delete;
  CooperativeScheduler& operator=(CooperativeScheduler&&) = delete;

  // Lazily launches the permanent `compute_cores` worker threads if not yet
  // started and not stopping. Safe to invoke concurrently and repeatedly.
  void EnsureStarted();

  // Stops accepting new submissions, wakes all sleeping and cooperatively
  // yielded workers, drains all already-accepted tasks, and joins every OS
  // worker thread. Idempotent.
  void Stop();

  // Lock-free check returning true once `Stop()` has commenced.
  [[nodiscard]] bool IsStopping() const noexcept {
    return slow_hints_.stopping.load(std::memory_order_acquire);
  }

  // Live-updates concurrency limits (`compute_cores`, `max_threads`,
  // `olap_max_cores`, `interactive_max_cores`, `l0_control_reserved_threads`,
  // `max_queued_tasks`, `idle_shrink_timeout_ms`, `spin_before_park_us`),
  // spawning any additional permanent core threads strictly outside `mu_` if
  // already started.
  void ReconfigureLimits(const CooperativeSchedulerConfig& cfg);

  // Move-only inline-buffered task callable (zero heap allocation for
  // captures `<= 64` bytes with nothrow move construction).
  using Task = SmallFunction<void(), 64>;

  // Enqueues `task` onto the requested MLFQ tier without ever constructing or
  // joining OS threads under `mu_` and without ever blocking on thread joins.
  // `fair_key` groups `L1_INTERACTIVE` / `L2_OLAP` tasks into round-robin DRR
  // slots. `L0_TXN_CONTROL` and `bypass_queue_cap == true` bypass
  // `max_queued_tasks`.
  [[nodiscard]] SubmitStatus TrySubmit(WorkloadTier tier, Task task,
                                       uint64_t fair_key = 0,
                                       bool bypass_queue_cap = false);

  // Enqueues a non-blocking parallel helper task at `tier` under `fair_key`,
  // bypassing the normal queue cap for already-admitted queries and running
  // with `InParallelWorker() == true`. Returns `false` if `!task` or stopping.
  [[nodiscard]] bool SubmitAsync(WorkloadTier tier, uint64_t fair_key,
                                 Task task);

  // Executes `worker_fn(worker_id)` across `[0, requested_workers)` with
  // caller-participates dispatch (`worker_id = 0`) and `ScopedBlockingWait`
  // around helper completion. Falls back inline if `requested_workers <= 1`,
  // `InParallelWorker()`, or `IsStopping()`.
  [[nodiscard]] Status RunParallel(
      uint32_t requested_workers, WorkloadTier tier,
      const std::function<Status()>& check_cancelled,
      const std::function<Status(uint32_t worker_id)>& worker_fn);

  // Allocates a unique monotonic DRR scheduling key for a query stage or gather.
  [[nodiscard]] uint64_t NextFairKey() noexcept {
    return next_fair_key_.fetch_add(1, std::memory_order_relaxed);
  }

  // Returns `true` iff the current thread is already inside a `RunParallel()`
  // or `SubmitAsync()` parallel worker scope.
  [[nodiscard]] static bool InParallelWorker() noexcept;

  // Clamps requested parallel fanout to `[1, min(requested_max, olap_max_cores)]`
  // across all workload tiers so analytical fanout never saturates `L0_OLTP`
  // headroom on stage 1.
  [[nodiscard]] uint32_t RecommendedParallelWorkers(
      WorkloadTier tier, uint32_t requested_max) const noexcept;

  // Lock-free hot-path yield probe paying only relaxed atomic loads.
  // Returns `false` for `L0_TXN_CONTROL` / `L0_OLTP`, and returns `true` for
  // `L1_INTERACTIVE` / `L2_OLAP` whenever `L0` work is waiting or
  // `compute_cores` / `interactive_max_cores` / `olap_max_cores` is exceeded.
  [[nodiscard]] bool ShouldYieldFast(WorkloadTier current_tier) const noexcept;

  // Lock-free check returning `true` iff `current_tier` (`L1_INTERACTIVE` or
  // `L2_OLAP`) or total `active_compute` is actively above its hard core cap.
  [[nodiscard]] bool IsOverCoreCapFast(
      WorkloadTier current_tier) const noexcept;

  // Fast-path sync for sibling parallel workers sharing a demoted
  // `QueryExecutionBudget`: transfers this worker thread's compute-token
  // accounting up to `target_tier` without double-counting query-level
  // demotion telemetry. Pure thread-local no-op when off-pool or already synced.
  void SyncCurrentThreadTier(WorkloadTier target_tier) noexcept;

  // Cooperatively releases this worker's compute token and parks on
  // `resume_cv_` until higher-priority `L0` work drains and tier caps allow
  // resumption (or `Stop()` / `cancel_flag` / `activity` cancellation fires).
  // Records `("CPU", "OlapThrottle")` on `activity` while parked. Safe no-op on
  // off-pool threads.
  void YieldIfHigherPriorityWaiting(
      WorkloadTier current_tier, SessionActivity* activity = nullptr,
      const std::atomic<bool>* cancel_flag = nullptr);

  // Updates demotion telemetry and, if called on an active worker thread of
  // this scheduler, atomically transfers the thread's compute token accounting
  // to `new_tier`.
  void OnThreadTierDemoted(WorkloadTier old_tier,
                           WorkloadTier new_tier) noexcept;

  // Returns a consistent telemetry snapshot of active limits, threads, queues,
  // and cumulative counters.
  [[nodiscard]] CooperativeSchedulerStats GetStats() const noexcept;

  // Test-only lock-free snapshot of currently spinning core worker count.
  [[nodiscard]] uint32_t SpinningWorkersForTest() const noexcept;

 private:
  static constexpr uint32_t kMaxHandoffSlots = 64;
  static constexpr uint32_t kNoHandoffSlot = UINT32_MAX;
  static constexpr size_t kSlotAlignment =
      128;  // Isolates both 64B L1 and 128B Apple Silicon L2 lines
  static constexpr uint32_t kMaxSpinBeforeParkUs = 1000;

  struct FairSlot {
    uint64_t fair_key = 0;
    std::deque<Task> tasks;
  };

  struct FairRing {
    std::vector<FairSlot> active_slots;
    size_t rr_cursor = 0;
    size_t queued_count = 0;

    void Push(uint64_t fair_key, Task task);
    bool Pop(Task* out_task);
    [[nodiscard]] bool Empty() const noexcept { return queued_count == 0; }
  };

  struct WorkerSlot {
    uint64_t id = 0;
    std::thread thread;
  };

  struct SpawnTicket {
    uint64_t worker_id = 0;
    bool is_control = false;
    bool is_core = false;
    uint32_t handoff_slot_idx = kNoHandoffSlot;
    uint32_t prev_peak = 0;
    uint32_t reserved_peak = 0;
    bool active = false;
  };

  // 1. Read-mostly config limits: written ONLY in ctor and `ReconfigureLimits()`.
  //    Stays in Shared (S) MESI state on every core during steady-state OLTP.
  struct alignas(64) ColdConfigAtomics {
    std::atomic<uint32_t> compute_cores{4};
    std::atomic<uint32_t> interactive_max_cores{3};
    std::atomic<uint32_t> olap_max_cores{2};
    std::atomic<uint32_t> max_queued_tasks{4096};
    std::atomic<uint32_t> spin_before_park_us{40};
    std::atomic<uint32_t> reconfigure_epoch{0};
  };

  // 2. Slow-path & MLFQ coordination hints: written ONLY under `mu_` (or `Stop()`).
  //    Stays 100% Read-Only (Shared MESI state) during steady-state `L0_OLTP`.
  //    `SyncSlowPathHintsLocked()` publishes coordination counters with
  //    `seq_cst` so slow-path <-> lock-free fast-path Dekker handshakes are
  //    total-order.
  struct alignas(64) SlowPathHintAtomics {
    std::atomic<uint32_t> l0_waiting_count{
        0};  // l0_control + l0_oltp queued (seq_cst)
    std::atomic<uint32_t> total_queued{0};  // all 4 queues (seq_cst)
    std::atomic<uint32_t> slow_tier_runnable_count{
        0};  // L0 + cap-eligible L1/L2 ignoring compute_cores (seq_cst)
    std::atomic<uint32_t> slow_eligible_count{
        0};  // EligibleGeneralDemandLocked() (seq_cst)
    std::atomic<uint32_t> active_l1{0};  // relaxed mirror for ShouldYieldFast
    std::atomic<uint32_t> active_l2{0};  // relaxed mirror for ShouldYieldFast
    std::atomic<uint32_t> yielded_total{
        0};  // yielded_general + yielded_control (seq_cst)
    std::atomic<uint32_t> exited_workers_pending{
        0};  // 1 iff !exited_worker_ids_.empty() (seq_cst)
    std::atomic<bool> started{false};
    std::atomic<bool> stopping{false};  // seq_cst on Stop()
  };

  // 3. Hot `L0_OLTP` handoff coordination line: the ONLY shared modified
  //    cache line on the lock-free `L0_OLTP` fast path.
  struct alignas(64) HandoffHotAtomics {
    std::atomic<uint64_t> spinning_mask{
        0};  // bit i == 1 iff core slot i is spinning
    std::atomic<uint32_t> active_compute{
        0};  // authoritative compute-token count
    std::atomic<uint32_t> general_running{
        0};  // authoritative running general workers
  };

  enum class HandoffSlotState : uint8_t {
    IDLE = 0,  // Not spinning / executing task (bit in spinning_mask == 0)
    SPINNING =
        1,      // Waiting for handoff (bit == 1, or producer just claimed bit)
    READY = 2,  // Producer wrote `task` & published with release
    CANCELLED = 3,  // Producer claimed bit but aborted (token full / stopping)
  };

  enum class HandoffResult : uint8_t {
    GOT_TASK = 0,
    FALLBACK_TO_SLOW_PATH = 1,
  };

  // 4. Per-core-worker isolated direct handoff slot (64 * 128B = 8 KiB).
  struct alignas(kSlotAlignment) CoreWorkerSlot {
    std::atomic<uint8_t> state{static_cast<uint8_t>(HandoffSlotState::IDLE)};
    std::atomic<uint64_t> direct_handoffs{
        0};  // Per-slot counter, summed in GetStats()
    Task task;
  };
  static_assert(sizeof(CoreWorkerSlot) == kSlotAlignment,
                "CoreWorkerSlot must fit within a single 128B cache line");

  struct ResolvedLimits {
    uint32_t compute_cores = 4;
    uint32_t max_threads = 64;
    uint32_t olap_max_cores = 2;
    uint32_t interactive_max_cores = 3;
    uint32_t l0_control_reserved_threads = 2;
    uint32_t control_max_threads = 8;
    uint32_t max_queued_tasks = 4096;
    uint32_t spin_before_park_us = 40;
    std::chrono::milliseconds idle_shrink_timeout{30'000};
  };

  [[nodiscard]] static ResolvedLimits ResolveConfig(
      const CooperativeSchedulerConfig& cfg) noexcept;

  static void OnEnterBlocking(void* ctx) noexcept;
  static void OnExitBlocking(void* ctx) noexcept;

  void HandleEnterBlocking() noexcept;
  void HandleExitBlocking() noexcept;

  [[nodiscard]] bool TryAcquireComputeToken(uint32_t limit) noexcept;
  [[nodiscard]] bool HasSpinnerSlotAvailable() const noexcept;
  [[nodiscard]] bool TryDirectHandoffL0Oltp(Task* task) noexcept;
  [[nodiscard]] HandoffResult SpinForHandoff(uint32_t slot_idx,
                                             uint32_t local_reconfig_epoch,
                                             Task* out_task) noexcept;
  void SyncColdConfigLocked() noexcept;
  void SyncSlowPathHintsLocked() noexcept;
  void IncrementTierCounterLocked(WorkloadTier tier) noexcept;
  void DecrementTierCounterLocked(WorkloadTier tier) noexcept;
  void SyncThreadTierLocked(WorkloadTier target_tier) noexcept;
  [[nodiscard]] uint32_t AllocateHandoffSlotLocked() noexcept;
  void ReleaseHandoffSlotLocked(uint32_t slot_idx) noexcept;

  [[nodiscard]] size_t TotalQueuedLocked() const noexcept;
  [[nodiscard]] size_t TierRunnableDemandLocked() const noexcept;
  [[nodiscard]] uint32_t AvailableGeneralWithRunningLocked(
      uint32_t running) const noexcept;
  [[nodiscard]] uint32_t AvailableGeneralLocked() const noexcept;
  [[nodiscard]] uint32_t AvailableControlLocked() const noexcept;
  [[nodiscard]] size_t EligibleGeneralDemandLocked(
      uint32_t active_compute) const noexcept;
  [[nodiscard]] size_t EligibleGeneralDemandLocked() const noexcept;
  [[nodiscard]] bool HasEligibleGeneralTaskLocked() const noexcept;
  [[nodiscard]] bool ShouldYieldLocked(WorkloadTier tier) const noexcept;
  [[nodiscard]] bool CanResumeLocked(WorkloadTier tier) const noexcept;
  [[nodiscard]] bool IsStrandingPreventionTriggeredLocked(
      bool is_control, uint32_t general_running) const noexcept;
  [[nodiscard]] bool ShouldWakeYieldedLocked() const noexcept;
  [[nodiscard]] bool TryPopGeneralTaskLocked(Task* out_task,
                                             WorkloadTier* out_tier);

  void ReserveInitialCoreThreadsLocked(std::vector<SpawnTicket>* out_tickets);
  bool PlanGeneralWakeOrSpawnLocked(bool allow_spawn, bool* notify_general,
                                    SpawnTicket* spawn_ticket) noexcept;
  void PlanControlWakeOrSpawnLocked(bool allow_spawn, bool* notify_control,
                                    SpawnTicket* spawn_ticket) noexcept;
  SpawnTicket ReserveWorkerSlotLocked(bool is_control, bool is_core,
                                      bool count_as_elastic) noexcept;

  bool FinishSpawnWorker(const SpawnTicket& ticket) noexcept;
  void ReapExitedThreads();

  void GeneralWorkerLoop(uint64_t worker_id, bool is_core,
                         uint32_t handoff_slot_idx);
  void ControlWorkerLoop(uint64_t worker_id);

  // Cache-line-isolated state groups (`cold_config_` and `slow_hints_` stay
  // read-only in Shared MESI state during steady-state `L0_OLTP`;
  // `handoff_hot_` sits at a dedicated 128B boundary before `handoff_slots_`).
  ColdConfigAtomics cold_config_;
  SlowPathHintAtomics slow_hints_;
  HandoffHotAtomics handoff_hot_;
  std::array<CoreWorkerSlot, kMaxHandoffSlots> handoff_slots_{};

  std::atomic<uint64_t> next_fair_key_{1};

  // Serializes `Stop()` calls so concurrent/repeated callers wait until every
  // worker thread has joined.
  std::mutex stop_mu_;
  bool stopped_ = false;

  // Strict leaf mutex protecting queues, limits, and active/blocked/yielded
  // counters. Never held while spawning/joining threads, running user tasks,
  // destroying user captures, or locking `threads_mu_`.
  mutable std::mutex mu_;
  std::condition_variable general_cv_;
  std::condition_variable control_cv_;
  std::condition_variable resume_cv_;
  std::condition_variable lifecycle_cv_;

  uint32_t compute_cores_ = 4;
  uint32_t max_threads_ = 64;
  uint32_t olap_max_cores_ = 2;
  uint32_t interactive_max_cores_ = 3;
  uint32_t l0_control_reserved_threads_ = 2;
  uint32_t control_max_threads_ = 8;
  uint32_t max_queued_tasks_ = 4096;
  uint32_t spin_before_park_us_ = 40;
  std::chrono::milliseconds idle_shrink_timeout_{30'000};

  std::deque<Task> l0_control_queue_;
  std::deque<Task> l0_oltp_queue_;
  FairRing l1_ring_;
  FairRing l2_ring_;

  bool started_ = false;
  bool stopping_ = false;
  uint64_t next_worker_id_ = 1;
  uint32_t live_core_threads_ = 0;
  uint64_t allocated_handoff_slots_mask_ = 0;

  uint32_t general_threads_ = 0;
  uint32_t control_threads_ = 0;
  uint32_t control_running_ = 0;
  uint32_t active_l1_ = 0;
  uint32_t active_l2_ = 0;
  uint32_t blocked_general_threads_ = 0;
  uint32_t blocked_control_threads_ = 0;
  uint32_t yielded_general_threads_ = 0;
  uint32_t yielded_control_threads_ = 0;
  uint32_t yielded_l1_threads_ = 0;
  uint32_t yielded_l2_threads_ = 0;
  uint32_t sleeping_general_workers_ = 0;
  uint32_t sleeping_control_workers_ = 0;
  uint32_t pending_spawns_ = 0;
  uint32_t pending_reaps_ = 0;

  uint32_t peak_os_threads_ = 0;
  uint64_t demotions_l0_to_l1_ = 0;
  uint64_t demotions_l1_to_l2_ = 0;
  uint64_t cooperative_yields_ = 0;
  uint64_t rejected_submissions_ = 0;
  uint64_t elastic_spawns_ = 0;
  uint64_t idle_retirements_ = 0;
  uint64_t wakeup_suppressions_ = 0;
  std::vector<uint64_t> exited_worker_ids_;

  // Separate leaf mutex strictly for registering/extracting `std::thread`
  // handles. Never nested with `mu_`, and `join()` always runs outside both.
  std::mutex threads_mu_;
  std::list<WorkerSlot> workers_;
};

}  // namespace rocksql
