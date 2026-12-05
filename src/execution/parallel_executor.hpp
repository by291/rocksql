#pragma once

// =============================================================================
// execution/parallel_executor.hpp — Intra-Query Morsel Parallel Worker Pool
// =============================================================================
//
// Dedicated fixed-size worker thread pool owned by `Database` for intra-query
// morsel-driven parallel pipeline execution (`Pipeline::ExecuteParallel`).
//
// Isolation & Deadlock-Freedom Invariants:
//   1. Strictly separate from `PgServer::WorkerPool` so intra-query parallelism
//      never starves `Priority::HIGH` connection continuations.
//   2. Caller-participates (help-execute) dispatch: the invoking query thread
//      always runs `worker_id = 0` and opportunistically claims remaining
//      unclaimed worker slots if pool threads are busy on other sessions.
//   3. A `thread_local` recursion guard guarantees pool threads never enqueue
//      nested parallel tasks back into the same pool (eliminating pool
//      self-deadlock unconditionally).
//   4. Every parallel batch owns its synchronization state via
//      `std::shared_ptr<TaskGroup>` and decrements `remaining_tasks` + signals
//      `done_cv` strictly under `done_mu`, guaranteeing zero stack-CV
//      use-after-free and zero dangling access to caller state after
//      `RunParallel()` returns.
// =============================================================================

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "common/status.hpp"

namespace rocksql {

struct ExecContext;

class ParallelExecutor {
 public:
  // Spawns `num_threads` background worker threads. When `num_threads == 0`,
  // auto-selects `clamp(hardware_concurrency, 2, 8)`.
  explicit ParallelExecutor(uint32_t num_threads = 0);

  // Stops the pool and joins all background worker threads cleanly.
  ~ParallelExecutor() noexcept;

  ParallelExecutor(const ParallelExecutor&) = delete;
  ParallelExecutor& operator=(const ParallelExecutor&) = delete;
  ParallelExecutor(ParallelExecutor&&) = delete;
  ParallelExecutor& operator=(ParallelExecutor&&) = delete;

  // Idempotently stops accepting new background dispatches, drains any already
  // enqueued helper tasks, and joins all worker threads.
  void Stop() noexcept;

  // Returns the number of background worker threads in this pool.
  [[nodiscard]] uint32_t thread_count() const noexcept { return num_threads_; }

  // Maximum concurrent workers for a single query stage (calling thread +
  // background pool threads).
  [[nodiscard]] uint32_t max_concurrency() const noexcept {
    return num_threads_ + 1;
  }

  // Returns true iff the current thread is already executing inside a
  // `ParallelExecutor::RunParallel` scope.
  [[nodiscard]] static bool InParallelWorker() noexcept;

  // Allocates a unique non-zero fair-scheduling key identifying a query stage,
  // DAG execution, or streaming Gather group so background pool threads
  // interleave tasks across concurrent queries in round-robin order instead of
  // FIFO head-of-line blocking.
  [[nodiscard]] uint64_t NextFairKey() noexcept;

  // Enqueues a single non-blocking task under `fair_key` onto the DRR
  // fair-share scheduler ring, capturing the caller's `TimeZoneSpec*`,
  // `ScopedCatalogTxnView` txn ID, and `search_path` for propagation onto the
  // executing worker thread.
  //
  // Deadlock-Freedom Contract:
  //   The task executes inside `ScopedParallelWorkerGuard`
  //   (`InParallelWorker() == true`) and MUST NOT block waiting on another
  //   `ParallelExecutor` task. Returns `false` if the pool is stopping/stopped
  //   so callers can fall back to inline execution deterministically.
  [[nodiscard]] bool SubmitAsync(uint64_t fair_key,
                                 std::function<void()> task);

  // Executes `worker_fn(worker_id)` across `requested_workers` logical workers
  // (`worker_id` in `[0, requested_workers)`), blocking until EVERY dispatched
  // helper thread has exited `worker_fn`.
  //
  // Semantics:
  //   - If `requested_workers <= 1`, the pool is stopped, or the calling thread
  //     is already inside a `RunParallel` scope, executes `worker_fn(0)` inline.
  //   - Each `worker_id` is executed at most once; on first error or
  //     cooperative cancellation (`exec_ctx->CheckCancelled()`), latches the
  //     first non-OK `Status`, skips unclaimed worker IDs, waits for all active
  //     helpers to unwind, and returns the latched `Status`.
  [[nodiscard]] Status RunParallel(
      uint32_t requested_workers, const ExecContext* exec_ctx,
      const std::function<Status(uint32_t worker_id)>& worker_fn);

 private:
  // Per-query FIFO task bucket participating in the pool's round-robin fair
  // scheduling ring (`active_slots_`).
  struct FairSlot {
    uint64_t fair_key = 0;
    std::deque<std::function<void()>> tasks;
  };

  void EnqueueLocked(uint64_t fair_key, std::function<void()> task);
  [[nodiscard]] bool PopNextFairTaskLocked(std::function<void()>* out_task);
  void WorkerLoop();

  uint32_t num_threads_ = 0;
  std::atomic<uint64_t> next_fair_key_{1};

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::vector<FairSlot> active_slots_;
  size_t rr_cursor_ = 0;
  size_t queued_task_count_ = 0;
  bool stopping_ = false;
  bool stopped_ = false;

  std::vector<std::thread> workers_;
};

}  // namespace rocksql
