#pragma once

// =============================================================================
// common/shared_gate.hpp — Thread-Agnostic, Interruptible Reader-Writer Lock
// =============================================================================
//
// Implements lock/unlock and shared lock/unlock operations (`lock`, `unlock`,
// `lock_shared`, `unlock_shared`) compatible with `std::unique_lock` and
// `std::shared_lock`, plus zero-polling interruptible acquisition methods
// (`LockSharedInterruptible` and `LockExclusiveInterruptible`) integrated with
// `SessionActivity`.
//
// Why This Matters for Coroutine + Worker Pool Execution:
//   In PostgreSQL explicit transactions (`BEGIN ... COMMIT`), a `Session`
//   acquires a shared schema lock (`Catalog::AcquireSchemaSharedLock()`) on one
//   worker-pool thread and may release it on a different worker-pool thread (or
//   on the I/O reactor thread upon abrupt client disconnect). POSIX
//   `pthread_rwlock_t` (used by `libstdc++`'s `std::shared_mutex` on Linux)
//   treats cross-thread unlock as undefined behavior; `SharedGate` only ever
//   locks its internal `std::mutex` momentarily around counter updates, making
//   cross-thread handoff 100% standard-compliant and writer-starvation-free.
//
// Zero-Polling Interruptible Waits & Lifetime Safety:
//   Synchronization state (`mu`, `cv`, counters) lives inside `struct State`
//   held via `std::shared_ptr<State> state_`. Interruptible lock waiters
//   register a `ScopedWaitCancelCallback` on `SessionActivity` capturing a
//   `std::weak_ptr<State>` BEFORE acquiring `state_->mu`:
//     1. Zero Dangling Pointers: Even if a `SharedGate` is destroyed just as a
//        delayed cancel callback fires, `weak.lock()` safely yields `nullptr`.
//     2. Zero Nested Locks: `activity->mu_` and `state_->mu` are NEVER held
//        simultaneously (no lock-ordering cycle possible).
//     3. Zero Polling & Zero Lost Wakeups: Under `state_->mu`, the waiter
//        checks `activity->CheckCancelled()` before calling `cv.wait` (when no
//        statement deadline is armed) or `cv.wait_until(deadline)` (when a
//        `statement_timeout` is active). Any concurrent `RequestCancel()` or
//        `RequestTerminate()` sets atomic `cancel_reason_` BEFORE invoking the
//        registered callback to lock `state_->mu` and call `cv.notify_all()`.
// =============================================================================

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include "common/session_activity.hpp"
#include "common/status.hpp"

namespace rocksql {

class SharedGate {
 public:
  SharedGate() : state_(std::make_shared<State>()) {}
  ~SharedGate() = default;

  SharedGate(const SharedGate&) = delete;
  SharedGate& operator=(const SharedGate&) = delete;
  SharedGate(SharedGate&&) = delete;
  SharedGate& operator=(SharedGate&&) = delete;

  // Acquires shared (reader) access. Blocks while a writer holds the gate or
  // is waiting (preventing DDL writer starvation under continuous reads).
  void lock_shared() {
    std::unique_lock<std::mutex> lk(state_->mu);
    state_->cv.wait(lk, [this]() {
      return !state_->writer_active && state_->waiting_writers == 0;
    });
    ++state_->active_readers;
  }

  // Acquires shared (reader) access with zero-polling cooperative cancellation
  // and `statement_timeout` enforcement via `activity`. Falls back to
  // `lock_shared()` when `activity == nullptr`.
  [[nodiscard]] Status LockSharedInterruptible(SessionActivity* activity) {
    if (activity == nullptr) {
      lock_shared();
      return Status::Ok();
    }

    // Register wakeup hook BEFORE locking `state_->mu` so `activity->mu_` and
    // `state_->mu` are strictly non-nested.
    ScopedWaitCancelCallback wait_guard(
        activity, [weak = std::weak_ptr<State>(state_)]() {
          if (auto s = weak.lock()) {
            std::lock_guard<std::mutex> g(s->mu);
            s->cv.notify_all();
          }
        });

    std::unique_lock<std::mutex> lk(state_->mu);
    while (true) {
      // Check cancellation BEFORE checking lock availability so an already
      // cancelled/timed-out/terminated query never enters the gate.
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
      if (!state_->writer_active && state_->waiting_writers == 0) {
        ++state_->active_readers;
        return Status::Ok();
      }

      const int64_t deadline_ns = activity->StatementDeadlineNs();
      auto wake_pred = [this, activity]() {
        return (!state_->writer_active && state_->waiting_writers == 0) ||
               !activity->CheckCancelled().ok();
      };

      if (deadline_ns == 0) {
        state_->cv.wait(lk, wake_pred);
      } else {
        const auto deadline_tp = std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::nanoseconds(deadline_ns)));
        state_->cv.wait_until(lk, deadline_tp, wake_pred);
      }
    }
  }

  // Releases shared (reader) access. Safe to call from any thread.
  void unlock_shared() {
    bool notify_writers = false;
    {
      std::unique_lock<std::mutex> lk(state_->mu);
      --state_->active_readers;
      notify_writers =
          (state_->active_readers == 0 && state_->waiting_writers > 0);
    }
    if (notify_writers) {
      state_->cv.notify_all();
    }
  }

  // Acquires exclusive (writer) access once all active readers and any active
  // writer have exited.
  void lock() {
    std::unique_lock<std::mutex> lk(state_->mu);
    ++state_->waiting_writers;
    state_->cv.wait(lk, [this]() {
      return !state_->writer_active && state_->active_readers == 0;
    });
    --state_->waiting_writers;
    state_->writer_active = true;
  }

  // Acquires exclusive (writer) access with zero-polling cooperative
  // cancellation and `statement_timeout` enforcement via `activity`. Falls back
  // to `lock()` when `activity == nullptr`.
  [[nodiscard]] Status LockExclusiveInterruptible(SessionActivity* activity) {
    if (activity == nullptr) {
      lock();
      return Status::Ok();
    }

    // Register wakeup hook BEFORE locking `state_->mu` (never nest locks).
    ScopedWaitCancelCallback wait_guard(
        activity, [weak = std::weak_ptr<State>(state_)]() {
          if (auto s = weak.lock()) {
            std::lock_guard<std::mutex> g(s->mu);
            s->cv.notify_all();
          }
        });

    std::unique_lock<std::mutex> lk(state_->mu);
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }

    ++state_->waiting_writers;
    while (true) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        // Leave the waiting-writer queue cleanly and wake waiting readers so
        // cancelling a blocked writer never starves subsequent readers!
        --state_->waiting_writers;
        lk.unlock();
        state_->cv.notify_all();
        return st;
      }
      if (!state_->writer_active && state_->active_readers == 0) {
        --state_->waiting_writers;
        state_->writer_active = true;
        return Status::Ok();
      }

      const int64_t deadline_ns = activity->StatementDeadlineNs();
      auto wake_pred = [this, activity]() {
        return (!state_->writer_active && state_->active_readers == 0) ||
               !activity->CheckCancelled().ok();
      };

      if (deadline_ns == 0) {
        state_->cv.wait(lk, wake_pred);
      } else {
        const auto deadline_tp = std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::nanoseconds(deadline_ns)));
        state_->cv.wait_until(lk, deadline_tp, wake_pred);
      }
    }
  }

  // Releases exclusive (writer) access. Safe to call from any thread.
  void unlock() {
    {
      std::unique_lock<std::mutex> lk(state_->mu);
      state_->writer_active = false;
    }
    state_->cv.notify_all();
  }

 private:
  struct State {
    std::mutex mu;
    std::condition_variable cv;
    size_t active_readers = 0;
    size_t waiting_writers = 0;
    bool writer_active = false;
  };

  std::shared_ptr<State> state_;
};

}  // namespace rocksql
