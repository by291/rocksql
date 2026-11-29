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

#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>

#include "common/blocking_wait_scope.hpp"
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

    // Guard with the exact negation of the wait predicate so uncontended
    // shared acquisitions never construct `ScopedBlockingWait` or invoke hooks.
    if (state_->writer_active || state_->waiting_writers > 0) {
      ScopedBlockingWait blocking_wait;
      state_->cv.wait(lk, [this]() {
        return !state_->writer_active && state_->waiting_writers == 0;
      });
    }

    ++state_->active_readers;
  }

  // Acquires shared (reader) access with zero-polling cooperative cancellation,
  // `statement_timeout`, and `lock_timeout_ms` enforcement. Delegates to
  // `lock_shared()` ONLY when both `activity == nullptr` and
  // `lock_timeout_ms == 0`.
  [[nodiscard]] Status LockSharedInterruptible(SessionActivity* activity,
                                               uint64_t lock_timeout_ms = 0) {
    if (activity == nullptr && lock_timeout_ms == 0) {
      lock_shared();
      return Status::Ok();
    }

    // Arm lock_timeout deadline once before entering the wait so spurious or
    // writer-triggered wakeups never reset the caller's remaining wait budget.
    const int64_t lock_deadline_ns =
        (lock_timeout_ms > 0) ? SaturatedAddNs(NowSteadyNs(), lock_timeout_ms)
                              : 0;

    // Register wakeup hook BEFORE locking `state_->mu` so `activity->mu_` and
    // `state_->mu` are strictly non-nested. (Safe even when `activity` is
    // nullptr — `ScopedWaitCancelCallback` becomes a no-op guard.)
    ScopedWaitCancelCallback wait_guard(
        activity, [weak = std::weak_ptr<State>(state_)]() {
          if (auto s = weak.lock()) {
            {
              std::lock_guard<std::mutex> g(s->mu);
            }
            s->cv.notify_all();
          }
        });

    std::unique_lock<std::mutex> lk(state_->mu);
    while (true) {
      // Check `activity->CheckCancelled()` FIRST so termination (`57P01`), user
      // cancel (`57014`), or `statement_timeout` (`57014`) always takes
      // precedence over lock availability and `lock_timeout` (`55P03`).
      if (activity != nullptr) {
        if (Status st = activity->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      if (!state_->writer_active && state_->waiting_writers == 0) {
        ++state_->active_readers;
        return Status::Ok();
      }

      if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
        return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                             "canceling statement due to lock timeout");
      }

      const int64_t stmt_deadline_ns =
          activity != nullptr ? activity->StatementDeadlineNs() : 0;
      const int64_t wait_deadline_ns =
          MinPositiveDeadline(lock_deadline_ns, stmt_deadline_ns);

      auto wake_pred = [this, activity, lock_deadline_ns]() {
        if (!state_->writer_active && state_->waiting_writers == 0) {
          return true;
        }
        if (activity != nullptr && !activity->CheckCancelled().ok()) {
          return true;
        }
        if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
          return true;
        }
        return false;
      };

      {
        ScopedBlockingWait blocking_wait;
        if (wait_deadline_ns == 0) {
          state_->cv.wait(lk, wake_pred);
        } else {
          const auto deadline_tp = std::chrono::steady_clock::time_point(
              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::nanoseconds(wait_deadline_ns)));
          state_->cv.wait_until(lk, deadline_tp, wake_pred);
        }
      }
    }
  }

  // Releases shared (reader) access. Safe to call from any thread.
  void unlock_shared() {
    bool notify_writers = false;
    {
      std::unique_lock<std::mutex> lk(state_->mu);
      --state_->active_readers;
      // When an upgrader is waiting, the target reader count is 1 (the
      // upgrader's own preserved shared hold), NOT 0!
      notify_writers =
          (state_->active_readers == 0 && state_->waiting_writers > 0) ||
          (state_->active_readers == 1 && state_->upgrader_active);
    }
    if (notify_writers) {
      state_->cv.notify_all();
    }
  }

  // Acquires exclusive (writer) access once all active readers, any active
  // upgrader, and any active writer have exited.
  void lock() {
    std::unique_lock<std::mutex> lk(state_->mu);

    // Pre-check contention under `state_->mu` so uncontended exclusive locks
    // bypass both `waiting_writers` bookkeeping and `ScopedBlockingWait`.
    if (state_->writer_active || state_->upgrader_active ||
        state_->active_readers != 0) {
      ++state_->waiting_writers;
      {
        ScopedBlockingWait blocking_wait;
        state_->cv.wait(lk, [this]() {
          return !state_->writer_active && !state_->upgrader_active &&
                 state_->active_readers == 0;
        });
      }
      --state_->waiting_writers;
    }

    state_->writer_active = true;
  }

  // Acquires exclusive (writer) access with zero-polling cooperative
  // cancellation, `statement_timeout`, and `lock_timeout_ms` enforcement.
  // Delegates to `lock()` ONLY when both `activity == nullptr` and
  // `lock_timeout_ms == 0`.
  [[nodiscard]] Status LockExclusiveInterruptible(
      SessionActivity* activity, uint64_t lock_timeout_ms = 0) {
    if (activity == nullptr && lock_timeout_ms == 0) {
      lock();
      return Status::Ok();
    }

    const int64_t lock_deadline_ns =
        (lock_timeout_ms > 0) ? SaturatedAddNs(NowSteadyNs(), lock_timeout_ms)
                              : 0;

    // Register wakeup hook BEFORE locking `state_->mu` (never nest locks).
    ScopedWaitCancelCallback wait_guard(
        activity, [weak = std::weak_ptr<State>(state_)]() {
          if (auto s = weak.lock()) {
            {
              std::lock_guard<std::mutex> g(s->mu);
            }
            s->cv.notify_all();
          }
        });

    std::unique_lock<std::mutex> lk(state_->mu);
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    ++state_->waiting_writers;
    while (true) {
      if (activity != nullptr) {
        if (Status st = activity->CheckCancelled(); !st.ok()) {
          // Leave the waiting-writer queue cleanly and wake waiting readers so
          // cancelling a blocked writer never starves subsequent readers!
          --state_->waiting_writers;
          lk.unlock();
          state_->cv.notify_all();
          return st;
        }
      }

      if (!state_->writer_active && !state_->upgrader_active &&
          state_->active_readers == 0) {
        --state_->waiting_writers;
        state_->writer_active = true;
        return Status::Ok();
      }

      if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
        // Leave the waiting-writer queue cleanly and wake waiting readers so a
        // lock-timed-out writer never starves queued shared readers!
        --state_->waiting_writers;
        lk.unlock();
        state_->cv.notify_all();
        return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                             "canceling statement due to lock timeout");
      }

      const int64_t stmt_deadline_ns =
          activity != nullptr ? activity->StatementDeadlineNs() : 0;
      const int64_t wait_deadline_ns =
          MinPositiveDeadline(lock_deadline_ns, stmt_deadline_ns);

      auto wake_pred = [this, activity, lock_deadline_ns]() {
        if (!state_->writer_active && !state_->upgrader_active &&
            state_->active_readers == 0) {
          return true;
        }
        if (activity != nullptr && !activity->CheckCancelled().ok()) {
          return true;
        }
        if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
          return true;
        }
        return false;
      };

      {
        ScopedBlockingWait blocking_wait;
        if (wait_deadline_ns == 0) {
          state_->cv.wait(lk, wake_pred);
        } else {
          const auto deadline_tp = std::chrono::steady_clock::time_point(
              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::nanoseconds(wait_deadline_ns)));
          state_->cv.wait_until(lk, deadline_tp, wake_pred);
        }
      }
    }
  }

  // Atomically upgrades a caller-held shared lock on this `SharedGate` into an
  // exclusive lock without releasing the shared hold (preventing concurrent DDL
  // or schema mutations from interleaving mid-transaction).
  //
  // Precondition:
  //   Caller holds exactly 1 shared lock (`active_readers >= 1 && !writer_active`).
  //
  // Postcondition:
  //   - On `Status::Ok()`: caller's shared hold is atomically converted to
  //     exclusive ownership (`active_readers` decremented by 1 and
  //     `writer_active = true`). Caller MUST `.release()` its
  //     `std::shared_lock<SharedGate>` and adopt exclusive ownership via
  //     `std::unique_lock<SharedGate>(gate, std::adopt_lock)`.
  //   - On ANY error (`40P01`, `55P03`, `57014`, `57P01`): caller's shared hold
  //     is 100% preserved (`active_readers` untouched, `upgrader_active` reset,
  //     `waiting_writers` decremented, waiters notified outside `state_->mu`).
  [[nodiscard]] Status UpgradeSharedToExclusiveInterruptible(
      SessionActivity* activity, uint64_t lock_timeout_ms = 0,
      std::function<bool()> deadlock_check = {}) {
    const int64_t lock_deadline_ns =
        (lock_timeout_ms > 0) ? SaturatedAddNs(NowSteadyNs(), lock_timeout_ms)
                              : 0;

    // Register wakeup hook BEFORE locking `state_->mu` so `activity->mu_` and
    // `state_->mu` are strictly non-nested.
    ScopedWaitCancelCallback wait_guard(
        activity, [weak = std::weak_ptr<State>(state_)]() {
          if (auto s = weak.lock()) {
            {
              std::lock_guard<std::mutex> g(s->mu);
            }
            s->cv.notify_all();
          }
        });

    // Check cancellation FIRST so termination (`57P01`), user cancel (`57014`),
    // or `statement_timeout` (`57014`) always wins over lock availability,
    // deadlock detection, and `lock_timeout` (`55P03`).
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    std::unique_lock<std::mutex> lk(state_->mu);
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    assert(state_->active_readers >= 1 && !state_->writer_active);

    // Two concurrent shared holders attempting to upgrade would wait forever
    // for each other's shared hold (`active_readers` can never drop to 1).
    // Reject the second upgrader immediately with `40P01` while preserving its
    // shared lock intact.
    if (state_->upgrader_active) {
      return Status::Error(SqlState::DEADLOCK_DETECTED,
                           "deadlock detected while upgrading schema lock");
    }

    // Fast path: caller is the sole reader, so convert shared -> exclusive
    // directly with zero waiting.
    if (state_->active_readers == 1) {
      --state_->active_readers;
      state_->writer_active = true;
      return Status::Ok();
    }

    // Reserve the unique upgrader slot so incoming readers and external writers
    // yield priority while existing co-readers drain down to 1.
    state_->upgrader_active = true;
    ++state_->waiting_writers;

    auto abort_upgrade_locked = [&]() {
      state_->upgrader_active = false;
      --state_->waiting_writers;
      lk.unlock();
      state_->cv.notify_all();
    };

    while (true) {
      if (activity != nullptr) {
        if (Status st = activity->CheckCancelled(); !st.ok()) {
          abort_upgrade_locked();
          return st;
        }
      }

      if (state_->active_readers == 1) {
        --state_->active_readers;
        --state_->waiting_writers;
        state_->upgrader_active = false;
        state_->writer_active = true;
        return Status::Ok();
      }

      // Capture `wakeup_gen` BEFORE temporarily unlocking `lk` to run
      // `deadlock_check()`. If `NotifyWaiters()` fires while `lk` is unlocked,
      // `wakeup_gen != observed_gen` guarantees zero lost wakeups in `cv.wait`.
      const uint64_t observed_gen = state_->wakeup_gen;
      if (deadlock_check) {
        // Strictly unlock `state_->mu` before invoking `deadlock_check()` so
        // `SharedGate::State::mu` and `LockManager::State::mu` are never nested.
        lk.unlock();
        const bool deadlocked = deadlock_check();
        lk.lock();

        // Re-check cancellation and reader drain immediately upon re-locking
        // because co-readers or cancel state may have changed while unlocked.
        if (activity != nullptr) {
          if (Status st = activity->CheckCancelled(); !st.ok()) {
            abort_upgrade_locked();
            return st;
          }
        }
        if (state_->active_readers == 1) {
          --state_->active_readers;
          --state_->waiting_writers;
          state_->upgrader_active = false;
          state_->writer_active = true;
          return Status::Ok();
        }
        if (deadlocked) {
          abort_upgrade_locked();
          return Status::Error(
              SqlState::DEADLOCK_DETECTED,
              "deadlock detected between row lock and schema lock");
        }
      }

      if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
        abort_upgrade_locked();
        return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                             "canceling statement due to lock timeout");
      }

      const int64_t stmt_deadline_ns =
          activity != nullptr ? activity->StatementDeadlineNs() : 0;
      const int64_t wait_deadline_ns =
          MinPositiveDeadline(lock_deadline_ns, stmt_deadline_ns);

      auto wake_pred = [this, activity, lock_deadline_ns, observed_gen]() {
        if (state_->active_readers == 1) {
          return true;
        }
        if (state_->wakeup_gen != observed_gen) {
          return true;
        }
        if (activity != nullptr && !activity->CheckCancelled().ok()) {
          return true;
        }
        if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
          return true;
        }
        return false;
      };

      {
        ScopedBlockingWait blocking_wait;
        if (wait_deadline_ns == 0) {
          state_->cv.wait(lk, wake_pred);
        } else {
          const auto deadline_tp = std::chrono::steady_clock::time_point(
              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::nanoseconds(wait_deadline_ns)));
          state_->cv.wait_until(lk, deadline_tp, wake_pred);
        }
      }
    }
  }

  // Advances `wakeup_gen` under `state_->mu` and wakes all waiters outside the
  // mutex so an active `UpgradeSharedToExclusiveInterruptible` caller re-checks
  // `deadlock_check()` with zero lost wakeups.
  void NotifyWaiters() {
    {
      std::lock_guard<std::mutex> lk(state_->mu);
      ++state_->wakeup_gen;
    }
    state_->cv.notify_all();
  }

  // Returns a lifetime-safe notifier callback capturing `weak_ptr<State>` so
  // external subsystems (such as `LockManager`) can invoke `NotifyWaiters()`
  // semantics safely even during `SharedGate` teardown.
  [[nodiscard]] std::function<void()> MakeWaiterNotifier() const {
    return [weak = std::weak_ptr<State>(state_)]() {
      if (auto s = weak.lock()) {
        {
          std::lock_guard<std::mutex> lk(s->mu);
          ++s->wakeup_gen;
        }
        s->cv.notify_all();
      }
    };
  }

  // Observability helper returning true while an upgrader is blocked inside
  // `UpgradeSharedToExclusiveInterruptible`.
  [[nodiscard]] bool HasActiveUpgrader() const {
    std::lock_guard<std::mutex> lk(state_->mu);
    return state_->upgrader_active;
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
  // Adds `timeout_ms` (converted to nanoseconds) to `base_ns` with overflow
  // saturation, reserving `0` strictly for "no deadline armed".
  [[nodiscard]] static int64_t SaturatedAddNs(int64_t base_ns,
                                              uint64_t timeout_ms) noexcept {
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    const uint64_t timeout_ns =
        (timeout_ms > static_cast<uint64_t>(kMaxI64) / 1'000'000ULL)
            ? static_cast<uint64_t>(kMaxI64)
            : timeout_ms * 1'000'000ULL;
    const int64_t clamped_base = base_ns < 0 ? 0 : base_ns;
    if (clamped_base >= kMaxI64 ||
        timeout_ns >= static_cast<uint64_t>(kMaxI64 - clamped_base)) {
      return kMaxI64;
    }
    const int64_t result = clamped_base + static_cast<int64_t>(timeout_ns);
    return result <= 0 ? 1 : result;
  }

  // Returns the earlier of two positive deadlines, ignoring `0` (unarmed).
  [[nodiscard]] static int64_t MinPositiveDeadline(int64_t a_ns,
                                                   int64_t b_ns) noexcept {
    if (a_ns == 0) {
      return b_ns;
    }
    if (b_ns == 0) {
      return a_ns;
    }
    return a_ns < b_ns ? a_ns : b_ns;
  }

  struct State {
    std::mutex mu;
    std::condition_variable cv;
    size_t active_readers = 0;
    size_t waiting_writers = 0;
    bool writer_active = false;
    bool upgrader_active = false;
    uint64_t wakeup_gen = 0;
  };

  std::shared_ptr<State> state_;
};

}  // namespace rocksql
