#pragma once

// =============================================================================
// server/wire/pg_connection_internal.hpp — Private PgConnection Bridge Helpers
// =============================================================================
//
// Declares the coroutine-to-`CooperativeScheduler` handoff templates and lazy
// timer / `LISTEN / NOTIFY` wakeup primitives shared strictly between:
//   - `src/server/wire/pg_connection.cpp`
//   - `src/server/wire/pg_connection_copy_notify.cpp`
//
// Visibility & Compile-Firewall Invariant:
//   This header is STRICTLY PRIVATE to the two `pg_connection*.cpp` TUs
//   (enforced by Rule 2k and Rule 2ac in `scripts/check_layer_deps.py`).
//   Never include it from `pg_connection.hpp`, `pg_server.cpp`, or tests.
// =============================================================================

#include <asio/async_result.hpp>
#include <asio/disposition.hpp>
#include <asio/executor_work_guard.hpp>
#include <asio/post.hpp>
#include <asio/steady_timer.hpp>
#include <asio/this_coro.hpp>
#include <asio/use_awaitable.hpp>

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "common/base/scope_exit.hpp"
#include "common/base/status.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/wire/pg_connection.hpp"

namespace rocksql::wire_conn_detail {

template <typename T>
struct IsResult : std::false_type {};

template <typename T>
struct IsResult<Result<T>> : std::true_type {};

template <typename T>
constexpr bool kIsResultV = IsResult<T>::value;

[[nodiscard]] inline Status SchedulerQueueFullStatus() {
  return Status::Error(SqlState::TOO_MANY_CONNECTIONS,
                       "server worker queue is full; please retry later");
}

// Posts a completed `TaskState` or `CleanupState` back onto its captured
// reactor executor (`io_exec`), resets `state` strictly BEFORE invoking the
// completion handler (releasing `io_work` prior to coroutine resumption), and
// clears the local `exec` handle before returning so worker threads drop every
// Asio handle prior to `InflightWireTaskTracker::Leave()`.
template <typename State>
void PostTaskCompletion(std::shared_ptr<State> state) {
  auto exec = std::move(state->io_exec);
  asio::post(exec, [state = std::move(state)]() mutable {
    auto h = std::move(state->handler);
    if constexpr (requires {
                    state->ex;
                    state->value;
                  }) {
      auto ex = std::move(state->ex);
      auto val = std::move(state->value);
      state.reset();
      h(std::move(ex), std::move(val));
    } else {
      state.reset();
      h();
    }
  });
  exec = std::decay_t<decltype(exec)>{};
}

// Per-connection lazy timer state for `idle_in_transaction_session_timeout`.
// Accessed strictly on the connection's single-threaded reactor executor so
// zero locks are required. Avoids arming or cancelling `steady_timer` on idle
// connections (`idle_timeout_ms == 0`) and on active in-transaction queries
// whose deadline slides forward (`desired >= armed_deadline`).
struct IdleTimerState {
  explicit IdleTimerState(const asio::any_io_executor& exec) : timer(exec) {}

  asio::steady_timer timer;
  std::chrono::steady_clock::time_point armed_deadline =
      std::chrono::steady_clock::time_point::max();
  std::chrono::steady_clock::time_point desired_deadline =
      std::chrono::steady_clock::time_point::max();
  uint64_t timer_gen = 0;
  bool timer_armed = false;
  bool waiting_for_read = false;
  bool waiting_for_notify = false;
  bool woken_for_notify = false;
  bool timed_out = false;
  bool closed = false;
};

// Lifetime gate protecting `asio::post(exec, ...)` inside external
// `LISTEN / NOTIFY` wakeup callbacks invoked outside `NotifyMailbox::mu_`.
// `PgConnection::Serve()` clears `exec` under `mu` strictly BEFORE exiting so
// an in-flight publisher thread (e.g. an embedded `Database::CreateSession()`
// not tracked by `InflightWireTaskTracker`) can never call `asio::post()` on a
// destroyed `asio::io_context` during disconnect or `PgServer::Stop()`.
struct NotifyWakeupGate {
  std::mutex mu;
  std::optional<asio::any_io_executor> exec;
};

inline void ArmLazyIdleTimer(
    const std::shared_ptr<IdleTimerState>& state,
    const std::weak_ptr<wire_async::BufferedAsyncStream>& weak_stream) {
  if (!state || state->closed) {
    return;
  }
  const auto desired = state->desired_deadline;
  if (desired == std::chrono::steady_clock::time_point::max()) {
    return;
  }
  if (state->timer_armed && desired >= state->armed_deadline) {
    return;
  }

  // Advance `timer_gen` so any stale completion from a prior `async_wait` that
  // already raced into `io_ctx`'s queue before `expires_at()` cannot clobber
  // the newly armed timer state.
  const uint64_t gen = ++state->timer_gen;
  state->timer_armed = true;
  state->armed_deadline = desired;
  state->timer.expires_at(desired);

  std::weak_ptr<IdleTimerState> weak_state = state;
  state->timer.async_wait([weak_state, weak_stream,
                           gen](const asio::error_code& ec) {
    if (ec) {
      return;
    }
    auto s = weak_state.lock();
    if (!s || s->closed || s->timer_gen != gen) {
      return;
    }
    s->timer_armed = false;
    s->armed_deadline = std::chrono::steady_clock::time_point::max();

    const auto now = std::chrono::steady_clock::now();
    if (s->waiting_for_read &&
        s->desired_deadline != std::chrono::steady_clock::time_point::max() &&
        now >= s->desired_deadline) {
      s->timed_out = true;
      if (auto stream = weak_stream.lock()) {
        stream->CancelSocket();
      }
    } else if (s->desired_deadline !=
               std::chrono::steady_clock::time_point::max()) {
      // Connection slid its deadline forward while the prior timer was in
      // flight; re-arm for the latest `desired_deadline`.
      ArmLazyIdleTimer(s, weak_stream);
    }
  });
}

// Offloads synchronous compute/storage work `fn()` onto `scheduler` at `tier`
// (with optional DRR `fair_key` and `bypass_queue_cap`) and posts completion
// back onto the awaiting coroutine's single-threaded Asio `io_context` reactor
// (`io_exec`):
//   1. `asio::async_initiate` + `asio::post(io_exec, ...)`:
//      `scheduler.TrySubmit()` runs `fn()` on a `CooperativeScheduler` OS
//      thread; posting completion back to `io_exec` guarantees
//      `PgConnection`'s coroutine frame, `AsyncStream` socket writes, and
//      `Session` access stay strictly serialized on the reactor thread.
//   2. Single `std::shared_ptr<TaskState>` + `InflightWireTaskTracker`:
//      `TaskState` bundles `io_exec`, `io_work`, `handler`, `work`, `ex`, and
//      `value` into ONE heap allocation. Inside the worker lambda,
//      `PostTaskCompletion` moves `state` into the `io_exec` post and clears
//      all local Asio handles strictly BEFORE `leave_tracker` calls
//      `tracker->Leave()`, guaranteeing `io_ctx_` is never destroyed while a
//      worker thread still holds any `io_exec` handle.
//   3. Backpressure & shutdown handling: when `TrySubmit` returns `QUEUE_FULL`
//      for a `Status` or `Result<T>` operation, we surface a structured
//      `53300 too_many_connections` error back to the client instead of
//      dropping the TCP connection. When `STOPPING` is returned, we raise a
//      runtime error so the connection coroutine unwinds cleanly on shutdown.
template <typename Fn>
auto RunOnScheduler(CooperativeScheduler& scheduler,
                    const std::shared_ptr<InflightWireTaskTracker>& tracker,
                    const std::shared_ptr<wire_async::WireIoCounters>& counters,
                    WorkloadTier tier, uint64_t fair_key, bool bypass_queue_cap,
                    Fn fn) -> asio::awaitable<std::invoke_result_t<Fn>> {
  using Ret = std::invoke_result_t<Fn>;
  static_assert(!std::is_void_v<Ret>,
                "RunOnScheduler expects a non-void return type");
  static_assert(asio::is_disposition_v<std::exception_ptr>,
                "Asio disposition_traits<std::exception_ptr> required");

  if (counters != nullptr) {
    counters->scheduler_hops.fetch_add(1, std::memory_order_relaxed);
  }

  const auto io_exec = co_await asio::this_coro::executor;

  std::optional<Ret> result = co_await asio::async_initiate<
      decltype(asio::use_awaitable),
      void(std::exception_ptr, std::optional<Ret>)>(
      [&scheduler, tracker, tier, fair_key, bypass_queue_cap, io_exec,
       work = std::move(fn)](auto handler) mutable {
        using Exec = std::decay_t<decltype(io_exec)>;
        using Handler = std::decay_t<decltype(handler)>;
        using WorkGuard = asio::executor_work_guard<Exec>;

        struct TaskState {
          Exec io_exec;
          WorkGuard io_work;
          Handler handler;
          std::optional<Fn> work;
          std::exception_ptr ex;
          std::optional<Ret> value;

          TaskState(Exec exec, Handler h, Fn w)
              : io_exec(std::move(exec)),
                io_work(asio::make_work_guard(io_exec)),
                handler(std::move(h)),
                work(std::move(w)) {}
        };

        auto state = std::make_shared<TaskState>(
            std::move(io_exec), std::move(handler), std::move(work));

        if (tracker != nullptr) {
          tracker->Enter();
        }

        const CooperativeScheduler::SubmitStatus submit_status =
            scheduler.TrySubmit(
                tier,
                [state, tracker]() mutable {
                  ScopeExit leave_tracker([tracker]() noexcept {
                    if (tracker != nullptr) {
                      tracker->Leave();
                    }
                  });

                  try {
                    state->value.emplace((*state->work)());
                  } catch (...) {
                    state->ex = std::current_exception();
                  }
                  state->work.reset();

                  PostTaskCompletion(std::move(state));
                },
                fair_key, bypass_queue_cap);

        if (submit_status == CooperativeScheduler::SubmitStatus::QUEUE_FULL) {
          state->work.reset();
          if constexpr (std::is_same_v<Ret, Status> || kIsResultV<Ret>) {
            state->value.emplace(SchedulerQueueFullStatus());
          } else {
            state->ex = std::make_exception_ptr(
                std::runtime_error("CooperativeScheduler queue is full"));
          }
          PostTaskCompletion(std::move(state));
          if (tracker != nullptr) {
            tracker->Leave();
          }
        } else if (submit_status ==
                   CooperativeScheduler::SubmitStatus::STOPPING) {
          // Defensive fallback: if `CooperativeScheduler::Stop()` has already
          // begun, post an error back onto `io_exec` so the coroutine never
          // hangs forever.
          state->work.reset();
          state->ex = std::make_exception_ptr(
              std::runtime_error("CooperativeScheduler is stopped"));
          PostTaskCompletion(std::move(state));
          if (tracker != nullptr) {
            tracker->Leave();
          }
        }
      },
      asio::use_awaitable);

  co_return std::move(*result);
}

// Offloads a void teardown/abort action onto `scheduler` at
// `WorkloadTier::L0_TXN_CONTROL` (always bypassing queue caps) so `io_thread_`
// never blocks on `LockManager` / RocksDB / spill cleanup. Falls back
// synchronously ONLY if `CooperativeScheduler::Stop()` has already begun
// during shutdown, guaranteeing zero leaked transactions or locks.
template <typename Fn>
asio::awaitable<void> RunControlCleanupOnScheduler(
    CooperativeScheduler& scheduler,
    const std::shared_ptr<InflightWireTaskTracker>& tracker, Fn fn) {
  const auto io_exec = co_await asio::this_coro::executor;

  co_await asio::async_initiate<decltype(asio::use_awaitable), void()>(
      [&scheduler, tracker, io_exec,
       work = std::move(fn)](auto handler) mutable {
        using Exec = std::decay_t<decltype(io_exec)>;
        using Handler = std::decay_t<decltype(handler)>;
        using WorkGuard = asio::executor_work_guard<Exec>;

        struct CleanupState {
          Exec io_exec;
          WorkGuard io_work;
          Handler handler;
          std::optional<Fn> work;

          CleanupState(Exec exec, Handler h, Fn w)
              : io_exec(std::move(exec)),
                io_work(asio::make_work_guard(io_exec)),
                handler(std::move(h)),
                work(std::move(w)) {}
        };

        auto state = std::make_shared<CleanupState>(
            std::move(io_exec), std::move(handler), std::move(work));

        if (tracker != nullptr) {
          tracker->Enter();
        }

        const CooperativeScheduler::SubmitStatus submit_status =
            scheduler.TrySubmit(
                WorkloadTier::L0_TXN_CONTROL,
                [state, tracker]() mutable {
                  ScopeExit leave_tracker([tracker]() noexcept {
                    if (tracker != nullptr) {
                      tracker->Leave();
                    }
                  });

                  try {
                    (*state->work)();
                  } catch (...) {}
                  state->work.reset();

                  PostTaskCompletion(std::move(state));
                },
                /*fair_key=*/0, /*bypass_queue_cap=*/true);

        if (submit_status != CooperativeScheduler::SubmitStatus::ACCEPTED) {
          // `L0_TXN_CONTROL` bypasses queue caps, so rejection only happens
          // once `CooperativeScheduler::Stop()` has begun draining.
          try {
            (*state->work)();
          } catch (...) {}
          state->work.reset();

          PostTaskCompletion(std::move(state));
          if (tracker != nullptr) {
            tracker->Leave();
          }
        }
      },
      asio::use_awaitable);
}

}  // namespace rocksql::wire_conn_detail
