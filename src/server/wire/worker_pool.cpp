// =============================================================================
// server/wire/worker_pool.cpp — Blocking-Aware Adaptive Worker Pool Implementation
// =============================================================================
//
// Implements `rocksql::WorkerPool` with strict lock-hierarchy discipline:
//   1. Leaf `mu_`: `OnEnterBlocking` and `OnExitBlocking` execute while an
//      engine wait mutex (`LockManager::State::mu`,
//      `SsiManager::State::mu`, or `SessionActivity::mu_`) is held. Therefore
//      `mu_` is a strict leaf mutex: while holding `mu_`, we never execute user
//      callbacks, never destroy user captures, never construct `std::thread`,
//      never call `std::thread::join()`, and never lock `threads_mu_`.
//   2. Deferred thread reaping off `io_thread_`: Retiring workers push their
//      `worker_id` into `exited_worker_ids_` under `mu_` and exit. Joining
//      those handles is deferred strictly to `ReapExitedThreads()` invoked by
//      peer worker threads between tasks and by `Stop()` — NEVER from
//      `Submit()` (which executes on the single-threaded Asio `io_thread_`
//      reactor) and NEVER from `OnEnterBlocking` (which runs under engine wait
//      mutexes).
//   3. Bounded NORMAL queue backpressure: `TrySubmit(NORMAL, ...)` rejects new
//      submissions immediately with `SubmitStatus::QUEUE_FULL` once
//      `high_queue_.size() + normal_queue_.size() >= max_queued_tasks_`, while
//      `Priority::HIGH` bypasses the cap so active transactions and teardown
//      aborts can always drain and release locks.
//   4. Zero detached threads & OOM-safe handle tracking: `workers_` is a
//      `std::list<WorkerSlot>` so `FinishSpawnWorker()` pre-allocates each list
//      node before constructing `std::thread` and moves it into `workers_` via
//      unconditionally `noexcept` `std::list::splice`, eliminating any
//      allocation failure after OS thread creation. `Stop()` drains
//      `pending_spawns_` and `pending_reaps_` before splicing and joining every
//      remaining handle.
// =============================================================================

#include "server/wire/worker_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <list>
#include <mutex>
#include <new>
#include <system_error>
#include <utility>

#include "common/blocking_wait_scope.hpp"

namespace rocksql {
namespace {

uint32_t ResolveCoreThreads(uint32_t requested) noexcept {
  if (requested > 0) {
    return requested;
  }
  const unsigned hw = std::thread::hardware_concurrency();
  return std::max<uint32_t>(4u, hw);
}

uint32_t ResolveMaxThreads(uint32_t requested, uint32_t core_threads) noexcept {
  if (requested > 0) {
    return std::max(requested, core_threads);
  }
  const uint64_t scaled = uint64_t{core_threads} * 8u;
  return static_cast<uint32_t>(
      std::min<uint64_t>(std::max<uint64_t>(scaled, 64u), UINT32_MAX));
}

uint32_t ResolveReservedHighThreads(uint32_t requested,
                                    uint32_t core_threads) noexcept {
  if (requested > 0) {
    return requested;
  }
  return std::max<uint32_t>(2u, core_threads / 2u);
}

std::chrono::milliseconds ResolveIdleTimeout(uint64_t timeout_ms) noexcept {
  // Clamp to a 100-year upper bound so `steady_clock::now() + timeout` inside
  // `wait_for` cannot overflow `int64_t` nanoseconds on caller extremes.
  constexpr uint64_t kMaxTimeoutMs = uint64_t{100} * 365 * 24 * 3600 * 1000;
  return std::chrono::milliseconds(std::min(timeout_ms, kMaxTimeoutMs));
}

size_t ResolveMaxQueuedTasks(size_t requested) noexcept {
  return (requested > 0) ? requested : size_t{4096};
}

}  // namespace

WorkerPool::WorkerPool(WorkerPoolConfig config)
    : core_threads_(ResolveCoreThreads(config.core_threads)),
      max_threads_(ResolveMaxThreads(config.max_threads, core_threads_)),
      reserved_high_threads_(
          ResolveReservedHighThreads(config.reserved_high_threads,
                                     core_threads_)),
      idle_shrink_timeout_(
          ResolveIdleTimeout(config.idle_shrink_timeout_ms)),
      max_queued_tasks_(ResolveMaxQueuedTasks(config.max_queued_tasks)) {
  // Launch permanent core threads. Each slot is reserved under `mu_` first, and
  // `FinishSpawnWorker()` pre-allocates a 1-element `std::list<WorkerSlot>`
  // before constructing `std::thread` outside `mu_` so OOM or thread-creation
  // failure leaves zero leaked OS threads and `Stop()` cleanly joins any
  // already-started core threads.
  for (uint32_t i = 0; i < core_threads_; ++i) {
    SpawnTicket ticket;
    {
      std::lock_guard<std::mutex> lk(mu_);
      ticket = ReserveWorkerSlotLocked(/*is_reserved=*/false, /*is_core=*/true,
                                       /*count_as_elastic=*/false);
    }
    if (!FinishSpawnWorker(ticket)) {
      Stop();
      throw std::system_error(
          std::make_error_code(std::errc::resource_unavailable_try_again),
          "WorkerPool failed to spawn core thread");
    }
  }
}

WorkerPool::~WorkerPool() {
  Stop();
}

uint32_t WorkerPool::core_threads() const noexcept {
  return core_threads_;
}

uint32_t WorkerPool::max_threads() const noexcept {
  return max_threads_;
}

uint32_t WorkerPool::reserved_high_threads() const noexcept {
  return reserved_high_threads_;
}

size_t WorkerPool::max_queued_tasks() const noexcept {
  return max_queued_tasks_;
}

WorkerPoolStats WorkerPool::GetStats() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return WorkerPoolStats{
      .core_threads = core_threads_,
      .max_threads = max_threads_,
      .reserved_high_threads = reserved_high_threads_,
      .current_threads = general_threads_ + reserved_threads_,
      .active_running_threads = general_running_ + reserved_running_,
      .blocked_threads = blocked_general_threads_ + blocked_reserved_threads_,
      .peak_threads = peak_threads_,
      .normal_dispatches = normal_dispatches_,
      .high_dispatches = high_dispatches_,
      .compensation_spawns = compensation_spawns_,
      .reserved_spawns = reserved_spawns_,
      .idle_retirements = idle_retirements_,
      .rejected_submissions = rejected_submissions_,
  };
}

WorkerPool::SubmitStatus WorkerPool::TrySubmit(Priority priority,
                                               std::function<void()> task) {
  // Note: `ReapExitedThreads()` is intentionally NOT invoked here because
  // `TrySubmit()` runs directly on the single-threaded Asio `io_thread_`
  // reactor, which must never block on `std::thread::join()`. Exited elastic
  // workers are reaped asynchronously by peer worker threads between tasks and
  // by `Stop()`.
  bool notify_general = false;
  bool notify_reserved = false;
  SpawnTicket spawn_ticket;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stopping_) {
      // Leave `task` untouched until `lk` is released so its destructor never
      // runs while holding `WorkerPool::mu_`.
      return SubmitStatus::STOPPING;
    }

    if (priority == Priority::NORMAL &&
        (high_queue_.size() + normal_queue_.size()) >= max_queued_tasks_) {
      // Shed excess `IDLE` workload immediately with backpressure while
      // letting `Priority::HIGH` bypass the cap so active transactions and
      // teardown aborts never deadlock.
      ++rejected_submissions_;
      return SubmitStatus::QUEUE_FULL;
    }

    if (priority == Priority::HIGH) {
      high_queue_.push_back(std::move(task));
    } else {
      normal_queue_.push_back(std::move(task));
    }

    const bool general_saturated = PlanGeneralWakeOrSpawnLocked(
        /*allow_spawn=*/true, &notify_general, &spawn_ticket);

    if (priority == Priority::HIGH && general_saturated &&
        !spawn_ticket.active) {
      PlanReservedHighWakeOrSpawnLocked(
          /*allow_spawn=*/true, &notify_reserved, &spawn_ticket);
    }
  }

  // Condition-variable notifications and `std::thread` construction strictly
  // happen after releasing `mu_` so waiters don't immediately block on `mu_`
  // and OS thread spawning never holds the leaf mutex.
  if (notify_general) {
    general_cv_.notify_one();
  }
  if (notify_reserved) {
    reserved_cv_.notify_one();
  }
  if (spawn_ticket.active) {
    (void)FinishSpawnWorker(spawn_ticket);
  }

  return SubmitStatus::ACCEPTED;
}

bool WorkerPool::Submit(Priority priority, std::function<void()> task) {
  return TrySubmit(priority, std::move(task)) == SubmitStatus::ACCEPTED;
}

void WorkerPool::Stop() {
  std::lock_guard<std::mutex> stop_lk(stop_mu_);
  if (stopped_) {
    return;
  }

  {
    std::unique_lock<std::mutex> lk(mu_);
    stopping_ = true;

    // Wait for any in-flight `Submit()` / `OnEnterBlocking()` thread spawns and
    // `ReapExitedThreads()` joins that started before `stopping_ = true` so
    // `workers_` holds every remaining live or retiring handle when we drain.
    lifecycle_cv_.wait(lk, [this]() {
      return pending_spawns_ == 0 && pending_reaps_ == 0;
    });
    exited_worker_ids_.clear();
  }

  // Wake all general and reserved workers; with `stopping_ == true`, workers
  // ignore the `general_running_ < core_threads_` throttle and drain all
  // already-submitted tasks before exiting.
  general_cv_.notify_all();
  reserved_cv_.notify_all();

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

void WorkerPool::OnEnterBlocking(void* ctx) noexcept {
  auto* worker = static_cast<WorkerContext*>(ctx);
  if (worker != nullptr && worker->pool != nullptr) {
    worker->pool->HandleEnterBlocking(worker->is_reserved);
  }
}

void WorkerPool::OnExitBlocking(void* ctx) noexcept {
  auto* worker = static_cast<WorkerContext*>(ctx);
  if (worker != nullptr && worker->pool != nullptr) {
    worker->pool->HandleExitBlocking(worker->is_reserved);
  }
}

void WorkerPool::HandleEnterBlocking(bool is_reserved) noexcept {
  bool notify_general = false;
  bool notify_reserved = false;
  SpawnTicket spawn_ticket;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!is_reserved) {
      assert(general_running_ > 0);
      --general_running_;
      ++blocked_general_threads_;

      if (!high_queue_.empty() || !normal_queue_.empty()) {
        const bool general_saturated = PlanGeneralWakeOrSpawnLocked(
            /*allow_spawn=*/!stopping_, &notify_general, &spawn_ticket);
        if (general_saturated && !high_queue_.empty() && !spawn_ticket.active) {
          PlanReservedHighWakeOrSpawnLocked(
              /*allow_spawn=*/!stopping_, &notify_reserved, &spawn_ticket);
        }
      }
    } else {
      assert(reserved_running_ > 0);
      --reserved_running_;
      ++blocked_reserved_threads_;

      if (!high_queue_.empty()) {
        PlanReservedHighWakeOrSpawnLocked(
            /*allow_spawn=*/!stopping_, &notify_reserved, &spawn_ticket);
      }
    }
  }

  // Wake waiters and spawn any elastic worker strictly after unlocking `mu_`;
  // never call `join()` here because engine wait mutexes may still be held.
  if (notify_general) {
    general_cv_.notify_one();
  }
  if (notify_reserved) {
    reserved_cv_.notify_one();
  }
  if (spawn_ticket.active) {
    (void)FinishSpawnWorker(spawn_ticket);
  }
}

void WorkerPool::HandleExitBlocking(bool is_reserved) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (!is_reserved) {
    assert(blocked_general_threads_ > 0);
    --blocked_general_threads_;
    ++general_running_;
  } else {
    assert(blocked_reserved_threads_ > 0);
    --blocked_reserved_threads_;
    ++reserved_running_;
  }
}

bool WorkerPool::PlanGeneralWakeOrSpawnLocked(
    bool allow_spawn, bool* notify_general, SpawnTicket* spawn_ticket) noexcept {
  if (general_running_ >= core_threads_) {
    // All `core_threads_` compute slots are currently executing unblocked
    // tasks; let `Priority::HIGH` spill into the reserved lane immediately.
    return true;
  }

  assert(blocked_general_threads_ + general_running_ <= general_threads_);
  const uint32_t available_general =
      general_threads_ - blocked_general_threads_ - general_running_;
  const size_t queued_total = high_queue_.size() + normal_queue_.size();
  const size_t desired_general = std::min<size_t>(
      core_threads_, static_cast<size_t>(general_running_) + queued_total);

  if (static_cast<size_t>(general_running_) + available_general <
      desired_general) {
    if (sleeping_general_workers_ > 0) {
      *notify_general = true;
    }
    if (allow_spawn && general_threads_ < max_threads_) {
      *spawn_ticket = ReserveWorkerSlotLocked(
          /*is_reserved=*/false, /*is_core=*/false,
          /*count_as_elastic=*/true);
      return false;
    }
    // General lane hit its `max_threads_` hard ceiling (or cannot spawn) while
    // short of unblocked capacity; `Priority::HIGH` should use reserved lane.
    return true;
  }

  if (sleeping_general_workers_ > 0) {
    *notify_general = true;
  }
  return false;
}

void WorkerPool::PlanReservedHighWakeOrSpawnLocked(
    bool allow_spawn, bool* notify_reserved,
    SpawnTicket* spawn_ticket) noexcept {
  assert(blocked_reserved_threads_ + reserved_running_ <= reserved_threads_);
  const uint32_t available_reserved =
      reserved_threads_ - blocked_reserved_threads_ - reserved_running_;
  const size_t desired_reserved = std::min<size_t>(
      reserved_high_threads_,
      static_cast<size_t>(reserved_running_) + high_queue_.size());

  if (static_cast<size_t>(reserved_running_) + available_reserved <
      desired_reserved) {
    if (sleeping_reserved_workers_ > 0) {
      *notify_reserved = true;
    }
    if (allow_spawn && reserved_threads_ < reserved_high_threads_) {
      *spawn_ticket = ReserveWorkerSlotLocked(
          /*is_reserved=*/true, /*is_core=*/false,
          /*count_as_elastic=*/true);
    }
  } else if (available_reserved > 0 && sleeping_reserved_workers_ > 0) {
    *notify_reserved = true;
  }
}

WorkerPool::SpawnTicket WorkerPool::ReserveWorkerSlotLocked(
    bool is_reserved, bool is_core, bool count_as_elastic) noexcept {
  SpawnTicket ticket;
  ticket.worker_id = next_worker_id_++;
  ticket.is_reserved = is_reserved;
  ticket.is_core = is_core;
  ticket.prev_peak = peak_threads_;
  ticket.active = true;

  if (is_reserved) {
    ++reserved_threads_;
    if (count_as_elastic) {
      ++reserved_spawns_;
    }
  } else {
    ++general_threads_;
    if (count_as_elastic) {
      ++compensation_spawns_;
    }
  }
  ++pending_spawns_;

  const uint32_t live = general_threads_ + reserved_threads_;
  if (live > peak_threads_) {
    peak_threads_ = live;
  }
  ticket.reserved_peak = live;
  return ticket;
}

bool WorkerPool::FinishSpawnWorker(const SpawnTicket& ticket) noexcept {
  if (!ticket.active) {
    return false;
  }

  bool spawn_ok = false;
  try {
    // Pre-allocate the 1-element `std::list<WorkerSlot>` node BEFORE
    // constructing `std::thread`: if `std::bad_alloc` or `std::system_error`
    // throws, zero OS threads are created and the reserved slot rolls back
    // cleanly under `mu_`.
    std::list<WorkerSlot> staged(1);
    staged.front().id = ticket.worker_id;
    if (ticket.is_reserved) {
      staged.front().thread =
          std::thread(&WorkerPool::ReservedWorkerLoop, this, ticket.worker_id);
    } else {
      staged.front().thread = std::thread(&WorkerPool::GeneralWorkerLoop, this,
                                          ticket.worker_id, ticket.is_core);
    }

    // Move the pre-allocated node into `workers_` under `threads_mu_` via
    // `std::list::splice`, which is unconditionally `noexcept` and
    // allocation-free — guaranteeing OOM can never occur after OS thread spawn.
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
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!spawn_ok) {
      if (ticket.is_reserved) {
        --reserved_threads_;
        if (!ticket.is_core) {
          --reserved_spawns_;
        }
      } else {
        --general_threads_;
        if (!ticket.is_core) {
          --compensation_spawns_;
        }
      }
      if (peak_threads_ == ticket.reserved_peak &&
          ticket.prev_peak < ticket.reserved_peak) {
        peak_threads_ =
            std::max(ticket.prev_peak, general_threads_ + reserved_threads_);
      }
    }

    assert(pending_spawns_ > 0);
    --pending_spawns_;
    if (stopping_ && pending_spawns_ == 0 && pending_reaps_ == 0) {
      notify_lifecycle = true;
    }
  }

  if (notify_lifecycle) {
    lifecycle_cv_.notify_all();
  }
  return spawn_ok;
}

void WorkerPool::ReapExitedThreads() {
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
    WorkerPool* pool;
    std::vector<uint64_t>* unfound;
    ~ReapGuard() {
      bool notify_lifecycle = false;
      {
        std::lock_guard<std::mutex> lk(pool->mu_);
        if (unfound != nullptr && !unfound->empty() && !pool->stopping_) {
          pool->exited_worker_ids_.insert(pool->exited_worker_ids_.end(),
                                          unfound->begin(), unfound->end());
        }
        assert(pool->pending_reaps_ > 0);
        --pool->pending_reaps_;
        if (pool->stopping_ && pool->pending_spawns_ == 0 &&
            pool->pending_reaps_ == 0) {
          notify_lifecycle = true;
        }
      }
      if (notify_lifecycle) {
        pool->lifecycle_cv_.notify_all();
      }
    }
  } reap_guard{this, &unfound_ids};

  std::vector<WorkerSlot> to_join;
  // Reserve both vectors before locking `threads_mu_` and mutating `workers_`
  // so neither `push_back` can throw `std::bad_alloc` after moving joinable
  // thread handles out of `workers_`.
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
            // Belt-and-suspenders guard: a running worker thread must never
            // attempt to `join()` itself; re-queue the id for another thread.
            break;
          }
          to_join.push_back(std::move(*it));
          workers_.erase(it);
          found = true;
          break;
        }
      }
      if (!found) {
        // Rare race: a retiring thread exited before its spawner finished
        // `workers_.splice`. Re-queue under `mu_` so a peer worker or `Stop()`
        // still joins it.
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

void WorkerPool::GeneralWorkerLoop(uint64_t worker_id, bool is_core) {
  WorkerContext ctx{this, /*is_reserved=*/false};
  ScopedBlockingWaitHooks hooks_guard(BlockingWaitHooks{
      &WorkerPool::OnEnterBlocking,
      &WorkerPool::OnExitBlocking,
      &ctx,
  });

  auto pred = [this]() {
    if (stopping_) {
      // Ignore `general_running_ < core_threads_` throttle on shutdown so
      // queued work drains completely without deadlocking `Stop()`.
      return true;
    }
    return (!high_queue_.empty() || !normal_queue_.empty()) &&
           general_running_ < core_threads_;
  };

  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    bool woke_ready = true;
    if (!pred()) {
      ++sleeping_general_workers_;
      if (is_core) {
        general_cv_.wait(lk, pred);
      } else {
        woke_ready = general_cv_.wait_for(lk, idle_shrink_timeout_, pred);
      }
      --sleeping_general_workers_;
    }

    // Re-check `stopping_` and `pred` under `mu_` before retiring so an idle
    // wakeup racing with `Submit()` or `Stop()` never strands a queued task.
    if (!woke_ready && !stopping_) {
      --general_threads_;
      ++idle_retirements_;
      exited_worker_ids_.push_back(worker_id);
      return;
    }

    if (stopping_ && high_queue_.empty() && normal_queue_.empty()) {
      --general_threads_;
      return;
    }

    std::function<void()> task;
    if (!high_queue_.empty() &&
        (stopping_ || general_running_ < core_threads_)) {
      task = std::move(high_queue_.front());
      high_queue_.pop_front();
      ++high_dispatches_;
      ++general_running_;
    } else if (!normal_queue_.empty() &&
               (stopping_ || general_running_ < core_threads_)) {
      task = std::move(normal_queue_.front());
      normal_queue_.pop_front();
      ++normal_dispatches_;
      ++general_running_;
    } else {
      continue;
    }

    lk.unlock();

    // Move `task` into an inner block inside `try` so both invocation and
    // destruction of user captures execute outside `mu_` and uncaught
    // exceptions can never leak `general_running_` or kill the worker thread.
    try {
      std::function<void()> local_task = std::move(task);
      if (local_task) {
        local_task();
      }
    } catch (...) {
    }

    lk.lock();
    assert(general_running_ > 0);
    --general_running_;

    // Reap any elastic workers that retired on idle timeout strictly on a
    // worker thread between tasks (outside `mu_` and `threads_mu_`) so the
    // Asio `io_thread_` reactor never blocks in `Submit()`.
    if (!stopping_ && !exited_worker_ids_.empty()) {
      lk.unlock();
      ReapExitedThreads();
      lk.lock();
    }
  }
}

void WorkerPool::ReservedWorkerLoop(uint64_t worker_id) {
  WorkerContext ctx{this, /*is_reserved=*/true};
  ScopedBlockingWaitHooks hooks_guard(BlockingWaitHooks{
      &WorkerPool::OnEnterBlocking,
      &WorkerPool::OnExitBlocking,
      &ctx,
  });

  auto pred = [this]() { return stopping_ || !high_queue_.empty(); };

  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    bool woke_ready = true;
    if (!pred()) {
      ++sleeping_reserved_workers_;
      woke_ready = reserved_cv_.wait_for(lk, idle_shrink_timeout_, pred);
      --sleeping_reserved_workers_;
    }

    // Re-check `stopping_` and `high_queue_` under `mu_` before retiring so
    // an idle timeout racing with `Submit(HIGH)` never strands a HIGH task.
    if (!woke_ready && !stopping_) {
      --reserved_threads_;
      ++idle_retirements_;
      exited_worker_ids_.push_back(worker_id);
      return;
    }

    if (stopping_ && high_queue_.empty()) {
      --reserved_threads_;
      return;
    }

    // Reserved high-priority threads strictly isolate to `high_queue_` and
    // never touch `normal_queue_`.
    if (high_queue_.empty()) {
      continue;
    }

    std::function<void()> task = std::move(high_queue_.front());
    high_queue_.pop_front();
    ++high_dispatches_;
    ++reserved_running_;

    lk.unlock();

    try {
      std::function<void()> local_task = std::move(task);
      if (local_task) {
        local_task();
      }
    } catch (...) {
    }

    lk.lock();
    assert(reserved_running_ > 0);
    --reserved_running_;

    // Reap retired elastic workers between tasks off `io_thread_`.
    if (!stopping_ && !exited_worker_ids_.empty()) {
      lk.unlock();
      ReapExitedThreads();
      lk.lock();
    }
  }
}

}  // namespace rocksql
