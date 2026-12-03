#pragma once

// =============================================================================
// server/wire/worker_pool.hpp — Blocking-Aware Adaptive Worker Pool
// =============================================================================
//
// Replaces fixed-size thread pools for `PgServer` query offload so synchronous
// engine waits (`LockManager`, `SharedGate`, `SsiManager::AcquireSafeSnapshot`,
// `SessionActivity::SleepUntilInterruptible`) cannot exhaust all worker threads
// and deadlock lock-holding transactions.
//
// Scheduling & Isolation Model:
//   - Permanent `core_threads` stay alive until `Stop()`, ensuring zero spawn
//     churn on uncontended workloads.
//   - When workers enter `ScopedBlockingWait`, elastic compensation threads
//     lazily spawn up to `max_threads` to keep non-blocked capacity near
//     `core_threads`, then automatically retire after `idle_shrink_timeout_ms`.
//   - `Priority::HIGH` (`IN_TXN` / `FAILED_TXN` continuations) always dequeues
//     ahead of `Priority::NORMAL` (`IDLE` commands) on general workers AND has
//     access to lazily spawned `reserved_high_threads` that `NORMAL` tasks
//     can never consume — preserving active transaction progress even under full
//     `max_threads` `IDLE` saturation (hard ceiling: `max_threads +
//     reserved_high_threads`, Option 1).
//
// Lock-Hierarchy & Lifetime Guarantees:
//   - `mu_` is a strict leaf mutex relative to all engine wait mutexes
//     (`SharedGate::State::mu`, `LockManager::State::mu`,
//     `SsiManager::State::mu`, `SessionActivity::mu_`): while holding `mu_`,
//     `WorkerPool` NEVER runs user tasks, NEVER constructs `std::thread`,
//     NEVER calls `std::thread::join()`, and NEVER acquires `threads_mu_`.
//   - Zero detached threads: every spawned thread handle is tracked under
//     `threads_mu_` and explicitly joined in `ReapExitedThreads()` (called
//     from `Submit()` and `Stop()`) or in `Stop()`.
// =============================================================================

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <mutex>
#include <thread>
#include <vector>

namespace rocksql {

struct WorkerPoolConfig {
  // Baseline active compute threads (never idle-exit until Stop()).
  // 0 auto-selects `max(4u, hardware_concurrency)`.
  uint32_t core_threads = 0;

  // Hard ceiling on general worker threads (core + compensation).
  // 0 auto-selects `max(core_threads * 8u, 64u)`. Clamped to `>= core_threads`.
  uint32_t max_threads = 0;

  // Lazily spawned threads strictly reserved for `Priority::HIGH` tasks
  // (`IN_TXN` / `FAILED_TXN` active-transaction continuations) when general
  // workers are saturated. 0 auto-selects `max(2u, core_threads / 2u)`.
  uint32_t reserved_high_threads = 0;

  // Idle timeout before an extra compensation or reserved thread retires
  // cleanly back toward `core_threads`. Default 30,000 ms (30s).
  uint64_t idle_shrink_timeout_ms = 30000;
};

struct WorkerPoolStats {
  uint32_t core_threads = 0;
  uint32_t max_threads = 0;
  uint32_t reserved_high_threads = 0;
  uint32_t current_threads = 0;         // Live general + reserved threads
  uint32_t active_running_threads = 0;  // Currently executing non-blocked tasks
  uint32_t blocked_threads = 0;         // Currently inside ScopedBlockingWait
  uint32_t peak_threads = 0;            // High-water mark of live threads
  uint64_t normal_dispatches = 0;       // Tasks started from normal_queue_
  uint64_t high_dispatches = 0;         // Tasks started from high_queue_
  uint64_t compensation_spawns = 0;     // Elastic general threads spawned
  uint64_t reserved_spawns = 0;         // Elastic reserved-high threads spawned
  uint64_t idle_retirements = 0;        // Extra threads retired after idle timeout
};

class WorkerPool {
 public:
  enum class Priority {
    NORMAL,  // IDLE session commands (auto-commit queries, BEGIN, admin reads)
    HIGH,    // IN_TXN / FAILED_TXN continuations (UPDATE, SELECT, COMMIT, etc.)
  };

  explicit WorkerPool(WorkerPoolConfig config = {});
  ~WorkerPool();  // Calls Stop()

  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;
  WorkerPool(WorkerPool&&) = delete;
  WorkerPool& operator=(WorkerPool&&) = delete;

  // Submits a callable for execution at the requested priority.
  // Returns false only if called after Stop() has begun draining.
  bool Submit(Priority priority, std::function<void()> task);

  // Drains all already-submitted tasks to completion and joins every worker
  // thread (core, compensation, and reserved). Idempotent.
  void Stop();

  [[nodiscard]] uint32_t core_threads() const noexcept;
  [[nodiscard]] uint32_t max_threads() const noexcept;
  [[nodiscard]] uint32_t reserved_high_threads() const noexcept;
  [[nodiscard]] WorkerPoolStats GetStats() const noexcept;

 private:
  struct WorkerContext {
    WorkerPool* pool = nullptr;
    bool is_reserved = false;
  };

  struct WorkerSlot {
    uint64_t id = 0;
    std::thread thread;
  };

  struct SpawnTicket {
    uint64_t worker_id = 0;
    bool is_reserved = false;
    bool is_core = false;
    uint32_t prev_peak = 0;
    uint32_t reserved_peak = 0;
    bool active = false;
  };

  static void OnEnterBlocking(void* ctx) noexcept;
  static void OnExitBlocking(void* ctx) noexcept;

  void HandleEnterBlocking(bool is_reserved) noexcept;
  void HandleExitBlocking(bool is_reserved) noexcept;

  // Plans wakeup or compensation spawn for the general lane under `mu_`.
  // Returns `true` when general compute capacity is full (`>= core_threads_`)
  // or capped at `max_threads_` without enough unblocked threads to handle
  // queued demand, signaling that `Priority::HIGH` should spill to reserved.
  bool PlanGeneralWakeOrSpawnLocked(bool allow_spawn, bool* notify_general,
                                    SpawnTicket* spawn_ticket) noexcept;

  // Plans wakeup or lazy spawn for the isolated `Priority::HIGH` reserved
  // lane under `mu_`.
  void PlanReservedHighWakeOrSpawnLocked(bool allow_spawn, bool* notify_reserved,
                                         SpawnTicket* spawn_ticket) noexcept;

  // Reserves thread capacity and counters under `mu_` so concurrent stats
  // checks immediately observe the pending worker and total live threads never
  // breach `max_threads_ + reserved_high_threads_`.
  SpawnTicket ReserveWorkerSlotLocked(bool is_reserved, bool is_core,
                                      bool count_as_elastic) noexcept;

  // Pre-allocates a staged `std::list<WorkerSlot>` node before constructing
  // `std::thread` outside `mu_`, moves it into `workers_` via `noexcept`
  // `std::list::splice` under `threads_mu_`, and releases `pending_spawns_`.
  // On `std::bad_alloc` or `std::system_error`, rolls back the reserved slot
  // counters cleanly under `mu_` with zero OS thread created.
  bool FinishSpawnWorker(const SpawnTicket& ticket) noexcept;

  // Joins and removes worker handles whose OS threads already exited on idle
  // timeout. Called strictly outside engine wait mutexes (`Submit()` / `Stop()`).
  void ReapExitedThreads();

  void GeneralWorkerLoop(uint64_t worker_id, bool is_core);
  void ReservedWorkerLoop(uint64_t worker_id);

  const uint32_t core_threads_;
  const uint32_t max_threads_;
  const uint32_t reserved_high_threads_;
  const std::chrono::milliseconds idle_shrink_timeout_;

  // Serializes Stop() calls so concurrent or repeated Stop() callers block
  // until every worker thread has actually finished joining.
  std::mutex stop_mu_;
  bool stopped_ = false;

  // Strict leaf mutex protecting queues, thread/running/blocked counts, and
  // lifecycle coordinates. Never nested with `threads_mu_` or engine locks.
  mutable std::mutex mu_;
  std::condition_variable general_cv_;
  std::condition_variable reserved_cv_;
  std::condition_variable lifecycle_cv_;

  std::deque<std::function<void()>> high_queue_;
  std::deque<std::function<void()>> normal_queue_;

  bool stopping_ = false;
  uint64_t next_worker_id_ = 1;
  uint32_t general_threads_ = 0;
  uint32_t reserved_threads_ = 0;
  uint32_t general_running_ = 0;
  uint32_t reserved_running_ = 0;
  uint32_t blocked_general_threads_ = 0;
  uint32_t blocked_reserved_threads_ = 0;
  uint32_t sleeping_general_workers_ = 0;
  uint32_t sleeping_reserved_workers_ = 0;
  uint32_t pending_spawns_ = 0;
  uint32_t pending_reaps_ = 0;

  uint32_t peak_threads_ = 0;
  uint64_t normal_dispatches_ = 0;
  uint64_t high_dispatches_ = 0;
  uint64_t compensation_spawns_ = 0;
  uint64_t reserved_spawns_ = 0;
  uint64_t idle_retirements_ = 0;
  std::vector<uint64_t> exited_worker_ids_;

  // Separate leaf mutex strictly for registering/extracting `std::thread`
  // handles. Never acquired while holding `mu_`, and `join()` is always
  // invoked after unlocking `threads_mu_`.
  // Stored in `std::list` so `FinishSpawnWorker()` can pre-allocate the node
  // before `std::thread` construction and move it in via unconditionally
  // `noexcept`, allocation-free `std::list::splice`.
  std::mutex threads_mu_;
  std::list<WorkerSlot> workers_;
};

}  // namespace rocksql
