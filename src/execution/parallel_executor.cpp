// =============================================================================
// execution/parallel_executor.cpp — Intra-Query Morsel Parallel Worker Pool
// =============================================================================

#include "execution/parallel_executor.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/timezone.hpp"
#include "execution/exec_context.hpp"

namespace rocksql {
namespace {

thread_local bool g_in_parallel_worker = false;

// RAII guard preventing nested `RunParallel()` calls inside worker threads
// (or the calling thread while actively participating as worker 0).
struct ScopedParallelWorkerGuard {
  bool prev = false;
  ScopedParallelWorkerGuard() noexcept : prev(g_in_parallel_worker) {
    g_in_parallel_worker = true;
  }
  ~ScopedParallelWorkerGuard() noexcept { g_in_parallel_worker = prev; }

  ScopedParallelWorkerGuard(const ScopedParallelWorkerGuard&) = delete;
  ScopedParallelWorkerGuard& operator=(const ScopedParallelWorkerGuard&) =
      delete;
};

// Shared synchronization block for one `RunParallel` invocation.
// Heap-allocated via `std::shared_ptr` so helper threads finishing right as
// `done_cv` wakes the caller never touch a destroyed stack frame.
struct TaskGroup {
  const std::function<Status(uint32_t)>* worker_fn = nullptr;
  const ExecContext* exec_ctx = nullptr;
  uint32_t total_workers = 0;

  // Coordinator thread-local execution context propagated to helper threads
  // so timezone-sensitive functions/casts, `search_path` lookups, and
  // uncommitted per-transaction catalog overlays behave identically across all
  // morsels. Safe because `RunParallel()` waits for all helpers via `done_cv`
  // before returning to the coordinator's RAII scope guards.
  const TimeZoneSpec* timezone = nullptr;
  uint64_t catalog_txn_id = 0;
  std::vector<std::string> search_path;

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

    if (exec_ctx != nullptr) {
      if (Status cancel_st = exec_ctx->CheckCancelled(); !cancel_st.ok()) {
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
          std::string("ParallelExecutor worker threw exception: ") +
              ex.what()));
    } catch (...) {
      RecordFailure(Status::Error(
          SqlState::INTERNAL_ERROR,
          "ParallelExecutor worker threw unknown exception"));
    }
  }
};

uint32_t ResolveThreadCount(uint32_t requested) noexcept {
  if (requested > 0) {
    return std::clamp<uint32_t>(requested, 1, 64);
  }
  const uint32_t hw = std::thread::hardware_concurrency();
  return std::clamp<uint32_t>(hw == 0 ? 4u : hw, 2u, 8u);
}

}  // namespace

ParallelExecutor::ParallelExecutor(uint32_t num_threads)
    : num_threads_(ResolveThreadCount(num_threads)) {
  workers_.reserve(num_threads_);
  for (uint32_t i = 0; i < num_threads_; ++i) {
    workers_.emplace_back([this]() { WorkerLoop(); });
  }
}

ParallelExecutor::~ParallelExecutor() noexcept { Stop(); }

void ParallelExecutor::Stop() noexcept {
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (stopped_) {
      return;
    }
    stopping_ = true;
  }

  queue_cv_.notify_all();

  for (std::thread& t : workers_) {
    if (t.joinable()) {
      t.join();
    }
  }
  workers_.clear();

  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    stopped_ = true;
  }
}

bool ParallelExecutor::InParallelWorker() noexcept {
  return g_in_parallel_worker;
}

Status ParallelExecutor::RunParallel(
    uint32_t requested_workers, const ExecContext* exec_ctx,
    const std::function<Status(uint32_t worker_id)>& worker_fn) {
  if (requested_workers == 0) {
    return Status::Ok();
  }

  if (requested_workers == 1 || g_in_parallel_worker) {
    ScopedParallelWorkerGuard guard;
    return worker_fn(0);
  }

  auto group = std::make_shared<TaskGroup>();
  group->worker_fn = &worker_fn;
  group->exec_ctx = exec_ctx;
  group->total_workers = requested_workers;
  group->timezone = CurrentTimeZone();
  group->catalog_txn_id = ScopedCatalogTxnView::CurrentTxnId();
  group->search_path = ScopedSearchPath::Current();
  const uint32_t helper_count = requested_workers - 1;
  group->remaining_tasks = helper_count;

  bool enqueued = false;
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (!stopping_ && !stopped_) {
      for (uint32_t i = 0; i < helper_count; ++i) {
        queue_.emplace_back([group]() {
          ScopedParallelWorkerGuard guard;
          ScopedTimeZone tz_guard(group->timezone);
          ScopedCatalogTxnView cat_guard(group->catalog_txn_id);
          ScopedSearchPath sp_guard(group->search_path);
          const uint32_t wid =
              group->next_worker_id.fetch_add(1, std::memory_order_acq_rel);
          if (wid < group->total_workers) {
            group->RunWorkerSlot(wid);
          }

          // Decrement and notify strictly under `done_mu` so the waiting caller
          // can never miss a wakeup or destroy `TaskGroup` prematurely.
          std::lock_guard<std::mutex> done_lk(group->done_mu);
          --group->remaining_tasks;
          if (group->remaining_tasks == 0) {
            group->done_cv.notify_one();
          }
        });
      }
      enqueued = true;
    }
  }

  if (!enqueued) {
    // Pool is shutting down: execute every requested worker inline on the
    // calling thread so callers observe deterministic completion.
    ScopedParallelWorkerGuard guard;
    for (uint32_t wid = 0; wid < requested_workers; ++wid) {
      group->RunWorkerSlot(wid);
      if (group->failed.load(std::memory_order_acquire)) {
        break;
      }
    }
    return group->first_error;
  }

  queue_cv_.notify_all();

  {
    ScopedParallelWorkerGuard guard;

    // Calling thread always participates as worker 0 and helps drain any
    // unclaimed slots when pool threads are saturated by concurrent sessions.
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

  // Wait unconditionally under `done_mu` until every enqueued helper callback
  // has returned from `RunWorkerSlot` and decremented `remaining_tasks`.
  {
    std::unique_lock<std::mutex> done_lk(group->done_mu);
    group->done_cv.wait(done_lk,
                        [&]() { return group->remaining_tasks == 0; });
  }

  return group->first_error;
}

void ParallelExecutor::WorkerLoop() {
  while (true) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lk(queue_mu_);
      queue_cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) {
        // `stopping_ == true` and queue is fully drained.
        return;
      }
      task = std::move(queue_.front());
      queue_.pop_front();
    }

    if (task) {
      task();
    }
  }
}

}  // namespace rocksql
