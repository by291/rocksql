// =============================================================================
// server/wire/pg_connection.cpp — Async C++20 Coroutine PostgreSQL v3 Connection
// =============================================================================
//
// Implements `PgConnection::Serve` and the per-message coroutine handlers
// declared in `server/wire/pg_connection.hpp`.
//
// Reactor / CooperativeScheduler Handoff:
//   `RunOnScheduler(scheduler_, tracker_, tier, fair_key, bypass_queue_cap, fn)`
//   bridges RockSQL's unified `CooperativeScheduler` into Asio C++20 coroutines
//   via `asio::async_initiate` + `asio::post(io_exec, ...)` so CPU- and
//   RocksDB-heavy `Session` operations (plus synchronous `LockManager` waits)
//   never stall the single-threaded network `io_context`:
//     - Explicit transaction control, `IN_TXN`/`FAILED_TXN` new statements,
//       in-transaction protocol metadata steps, and teardown/abort cleanups
//       dispatch on `WorkloadTier::L0_TXN_CONTROL` (bypasses queue caps and
//       owns elastic blocking compensation).
//     - Idle queries enter at `WorkloadTier::L0_OLTP` and obey queue
//       backpressure (`53300`).
//     - Streaming continuations (batches 2..N in Simple Query and Extended
//       Execute) dispatch at the stream's actual runtime-demoted tier
//       (`ActiveStreamWorkloadTier()` / `PortalWorkloadTier()`) with
//       `bypass_queue_cap = true` so active streams never abort mid-stream
//       with `53300` and never hijack `L0_TXN_CONTROL`.
//     - When `fn()` completes, `asio::post(io_exec, ...)` resumes the
//       connection coroutine back on the `io_context` executor for non-blocking
//       `async_write`, and `InflightWireTaskTracker::Leave()` fires strictly
//       after all Asio handles are released on the worker thread.
// =============================================================================

#include "server/wire/pg_connection.hpp"

#include <fmt/format.h>
#include <asio/async_result.hpp>
#include <asio/disposition.hpp>
#include <asio/executor_work_guard.hpp>
#include <asio/post.hpp>
#include <asio/steady_timer.hpp>
#include <asio/this_coro.hpp>
#include <asio/use_awaitable.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "common/base/scope_exit.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "notify/notification_broker.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

// Formats a frontend message type byte safely for wire error responses.
// Printable ASCII characters render as `'X'`, whereas control bytes (including
// `'\0'`) are hex-escaped as `0xNN` so a NUL byte can never corrupt the
// NUL-terminated fields inside an `ErrorResponse` ('E') frame.
std::string FormatWireMessageType(char msg_type) {
  const unsigned char byte = static_cast<unsigned char>(msg_type);
  if (byte >= 0x20 && byte <= 0x7e) {
    return fmt::format("'{}'", static_cast<char>(byte));
  }
  return fmt::format("0x{:02x}", byte);
}

// Lightweight zero-allocation classifier recognizing explicit transaction
// lifecycle commands (`COMMIT`, `ROLLBACK`, `ABORT`, `END`, `SAVEPOINT`,
// `RELEASE`) after skipping leading whitespace and SQL comments.
bool IsExplicitTxnControlSql(std::string_view sql) noexcept {
  size_t pos = 0;
  const size_t n = sql.size();

  while (pos < n) {
    const char ch = sql[pos];
    if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
        ch == '\v') {
      ++pos;
      continue;
    }
    if (ch == '-' && pos + 1 < n && sql[pos + 1] == '-') {
      pos += 2;
      while (pos < n && sql[pos] != '\n') {
        ++pos;
      }
      continue;
    }
    if (ch == '/' && pos + 1 < n && sql[pos + 1] == '*') {
      pos += 2;
      int depth = 1;
      while (pos < n && depth > 0) {
        if (sql[pos] == '/' && pos + 1 < n && sql[pos + 1] == '*') {
          ++depth;
          pos += 2;
        } else if (sql[pos] == '*' && pos + 1 < n && sql[pos + 1] == '/') {
          --depth;
          pos += 2;
        } else {
          ++pos;
        }
      }
      continue;
    }
    break;
  }

  std::array<char, 16> keyword{};
  size_t len = 0;
  while (pos < n) {
    const unsigned char c = static_cast<unsigned char>(sql[pos]);
    const bool is_alpha =
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    if (!is_alpha) {
      break;
    }
    if (len < keyword.size()) {
      keyword[len++] = text_utils::ToLowerAscii(static_cast<char>(c));
    } else {
      return false;
    }
    ++pos;
  }

  const std::string_view kw(keyword.data(), len);
  return kw == "commit" || kw == "rollback" || kw == "abort" || kw == "end" ||
         kw == "savepoint" || kw == "release";
}

template <typename T>
struct IsResult : std::false_type {};

template <typename T>
struct IsResult<Result<T>> : std::true_type {};

template <typename T>
constexpr bool kIsResultV = IsResult<T>::value;

Status SchedulerQueueFullStatus() {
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

void ArmLazyIdleTimer(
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

}  // namespace

PgConnection::PgConnection(
    std::shared_ptr<wire_async::BufferedAsyncStream> stream, uint32_t conn_id,
    std::string peer_addr, std::unique_ptr<Session> session,
    CooperativeScheduler& scheduler, const std::atomic<bool>& stop_requested,
    std::shared_ptr<InflightWireTaskTracker> inflight_tracker,
    std::shared_ptr<wire_async::WireIoCounters> io_counters) noexcept
    : stream_(std::move(stream)),
      conn_id_(conn_id),
      peer_addr_(std::move(peer_addr)),
      session_(std::move(session)),
      scheduler_(scheduler),
      stop_requested_(&stop_requested),
      inflight_tracker_(std::move(inflight_tracker)),
      io_counters_(std::move(io_counters)) {}

WorkloadTier PgConnection::CurrentTaskTier() const noexcept {
  // Sessions in `IN_TXN` or `FAILED_TXN` may already hold row locks, shared/
  // exclusive schema locks, or SSI RW-conflict state; dispatching their new
  // statements at `L0_TXN_CONTROL` bypasses queue caps so lock holders never
  // deadlock, while `QueryExecutionBudget` still starts at `L0_OLTP` and
  // demotes heavy in-transaction queries to `L1_INTERACTIVE`/`L2_OLAP` within
  // 5ms / 4,096 rows.
  return (session_ && session_->txn_state() != Session::TxnState::IDLE)
             ? WorkloadTier::L0_TXN_CONTROL
             : WorkloadTier::L0_OLTP;
}

WorkloadTier PgConnection::TaskTierForSql(std::string_view sql) const noexcept {
  if (CurrentTaskTier() == WorkloadTier::L0_TXN_CONTROL ||
      IsExplicitTxnControlSql(sql)) {
    return WorkloadTier::L0_TXN_CONTROL;
  }
  return WorkloadTier::L0_OLTP;
}

asio::awaitable<void> PgConnection::Serve(
    std::shared_ptr<wire_async::AsyncStream> stream, uint32_t backend_pid,
    uint32_t secret_key, std::string peer_addr, Database* db,
    CooperativeScheduler& scheduler, const std::atomic<bool>& stop_requested,
    std::shared_ptr<InflightWireTaskTracker> inflight_tracker,
    std::shared_ptr<wire_async::WireIoCounters> io_counters) {
  if (db == nullptr || !stream) {
    co_return;
  }

  const auto connected_at = std::chrono::steady_clock::now();
  auto buffered_stream = std::make_shared<wire_async::BufferedAsyncStream>(
      std::move(stream), io_counters);

  try {
    // 1. Startup handshake (SSLRequest/GSSENCRequest + StartupMessage, or a
    //    standalone 16-byte CancelRequest). Runs through `BufferedAsyncStream`
    //    so any pipelined frontend frames arriving in the same TCP segment
    //    immediately after StartupMessage remain buffered cleanly in
    //    `read_buf_`.
    auto startup_res =
        co_await wire_async::ReadStartupOrCancel(*buffered_stream);
    if (!startup_res.ok()) {
      RSQL_LOG(AUDIT, WARN, "client_startup_failed", KV("conn_id", backend_pid),
               KV("peer", peer_addr),
               KV("sqlstate", startup_res.status().sql_state()),
               KV("msg", startup_res.status().message()));
      if (startup_res.status().sql_state() == SqlState::FEATURE_NOT_SUPPORTED) {
        (void)co_await wire_async::SendErrorResponse(*buffered_stream,
                                                     startup_res.status());
        (void)co_await buffered_stream->Flush();
      }
      co_return;
    }

    if (stop_requested.load(std::memory_order_acquire)) {
      co_return;
    }

    if (std::holds_alternative<CancelRequestPacket>(startup_res.value())) {
      // PostgreSQL v3 specification for CancelRequest: authenticate `(pid,
      // secret_key)` silently, interrupt any active query on that backend, and
      // close the cancel connection immediately with ZERO bytes written.
      const auto& cancel = std::get<CancelRequestPacket>(startup_res.value());
      const bool matched = (db->session_registry() != nullptr)
                               ? db->session_registry()->CancelBySecret(
                                     cancel.backend_pid, cancel.secret_key)
                               : false;
      RSQL_LOG(AUDIT, INFO, "cancel_request", KV("conn_id", backend_pid),
               KV("peer", peer_addr), KV("target_pid", cancel.backend_pid),
               KV("matched", matched));
      co_return;
    }

    const StartupPacket& startup = std::get<StartupPacket>(startup_res.value());
    std::string app_name;
    if (auto it = startup.parameters.find("application_name");
        it != startup.parameters.end()) {
      app_name = it->second;
    }
    std::string startup_tz = "UTC";
    if (auto it = startup.parameters.find("TimeZone");
        it != startup.parameters.end()) {
      startup_tz = it->second;
    } else if (auto it2 = startup.parameters.find("timezone");
               it2 != startup.parameters.end()) {
      startup_tz = it2->second;
    }
    const std::string user =
        startup.user.empty() ? std::string("rocksql") : startup.user;
    const std::string database =
        startup.database.empty() ? std::string("rocksql") : startup.database;

    // Register `Session` in `SessionRegistry` BEFORE sending `BackendKeyData`
    // + `ReadyForQuery` so an immediate post-handshake `CancelRequest` or
    // `pg_stat_activity` query on another connection never races registration.
    auto session = db->CreateSession(SessionInitInfo{backend_pid, secret_key,
                                                     user, database, app_name,
                                                     peer_addr, startup_tz});

    const std::string active_tz = session->effective_timezone_name();
    if (Status st = co_await wire_async::SendStartupOk(
            *buffered_stream, backend_pid, secret_key, active_tz);
        !st.ok()) {
      RSQL_LOG(AUDIT, WARN, "client_startup_write_failed",
               KV("conn_id", backend_pid), KV("peer", peer_addr),
               KV("sqlstate", st.sql_state()), KV("msg", st.message()));
      co_return;
    }

    RSQL_LOG(AUDIT, INFO, "client_connected", KV("conn_id", backend_pid),
             KV("peer", peer_addr), KV("user", FormatSqlForLog(user, 64)),
             KV("database", FormatSqlForLog(database, 64)));

    // 2. Per-connection SQL session loop until 'X', EOF, I/O error,
    //    `idle_in_transaction_session_timeout` (`25P03`), `pg_terminate_backend`
    //    (`57P01`), or `PgServer::Stop()`.
    PgConnection conn(std::move(buffered_stream), backend_pid,
                      std::move(peer_addr), std::move(session), scheduler,
                      stop_requested, std::move(inflight_tracker),
                      std::move(io_counters));
    conn.last_reported_timezone_ = active_tz;

    const auto exec = co_await asio::this_coro::executor;
    const std::weak_ptr<wire_async::BufferedAsyncStream> weak_stream =
        conn.stream_;
    auto idle_state = std::make_shared<IdleTimerState>(exec);

    // Post `CancelSocket()` directly onto the connection's `io_context`
    // executor so external `pg_terminate_backend(pid)` wakes both an idle read
    // loop and any stalled TCP `async_write` backpressure wait immediately
    // without waiting for a wake timer or peer receive-buffer drain.
    if (conn.session_->activity()) {
      conn.session_->activity()->SetTerminateCallback([exec, weak_stream]() {
        asio::post(exec, [weak_stream]() noexcept {
          if (auto s = weak_stream.lock()) {
            s->CancelSocket();
          }
        });
      });
    }

    // Post an idle-only wakeup onto the connection's reactor executor through
    // `notify_gate` so committed `NOTIFY` / `pg_notify` messages wake an
    // `IDLE` listener parked in `WaitReadable()` and push `'A'` frames
    // immediately without ever cancelling an in-flight multi-chunk
    // `ReadMessage()` or posting onto a destroyed `io_context` after teardown.
    auto notify_gate = std::make_shared<NotifyWakeupGate>();
    notify_gate->exec = exec;
    if (auto* notify_state = conn.session_->notify_state();
        notify_state != nullptr) {
      auto mailbox = notify_state->mailbox();
      notify_state->SetWakeupCallback([notify_gate, weak_stream, idle_state,
                                       mailbox = std::move(mailbox)]() {
        std::lock_guard<std::mutex> lk(notify_gate->mu);
        if (!notify_gate->exec.has_value()) {
          return;
        }
        asio::post(
            *notify_gate->exec, [weak_stream, idle_state, mailbox]() noexcept {
              if (idle_state->closed || !idle_state->waiting_for_notify ||
                  !mailbox || !mailbox->HasPending()) {
                return;
              }
              if (auto s = weak_stream.lock()) {
                idle_state->woken_for_notify = true;
                s->CancelSocket();
              }
            });
      });
    }

    // Clear the terminate and notify callbacks, disarm `notify_gate`, and
    // cancel `idle_state->timer` BEFORE destroying `conn.session_` or
    // returning from `Serve()` so no concurrent `TerminateByPid()` or
    // `NotificationBroker::Publish()` can invoke a stale wakeup hook on a
    // destroyed `io_context`, and no 300s idle timer keeps `io_ctx_` alive
    // past connection exit. On normal exit we offload `session_.reset()` onto
    // `scheduler` (`L0_TXN_CONTROL`) so `io_thread_` never blocks on RocksDB /
    // `LockManager` / spill teardown; `cleanup_session` stays as a fallback
    // backstop if an exception unwinds the coroutine early.
    {
      ScopeExit cleanup_session([&conn, idle_state, notify_gate]() noexcept {
        idle_state->closed = true;
        idle_state->waiting_for_notify = false;
        try {
          idle_state->timer.cancel();
        } catch (...) {}
        if (conn.session_) {
          if (conn.session_->activity()) {
            conn.session_->activity()->ClearTerminateCallback();
          }
          if (conn.session_->notify_state() != nullptr) {
            conn.session_->notify_state()->ClearWakeupCallback();
          }
        }
        {
          std::lock_guard<std::mutex> lk(notify_gate->mu);
          notify_gate->exec.reset();
        }
        conn.session_.reset();
      });

      while (!stop_requested.load(std::memory_order_acquire)) {
        if (conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.EmitTerminationFatalAndAbort();
          break;
        }

        // Fast path: dispatch any already-buffered message (from `lookahead_`
        // or `read_buf_`) without flushing, touching `idle_state->timer`, or
        // wrapping `Result<FrontendMessage>` in `std::optional`.
        if (!conn.lookahead_.empty()) {
          Result<FrontendMessage> msg_res = std::move(conn.lookahead_.front());
          conn.lookahead_.pop_front();
          if (!co_await conn.DispatchMessageResult(msg_res, stop_requested)) {
            break;
          }
          continue;
        }
        if (auto buffered = conn.stream_->TryReadBufferedMessage();
            buffered.has_value()) {
          if (!co_await conn.DispatchMessageResult(*buffered, stop_requested)) {
            break;
          }
          continue;
        }

        // PostgreSQL `pq_flush()` invariant: flush all coalesced outbound
        // frames strictly BEFORE suspending on socket read so clients never
        // stall waiting for a buffered reply.
        if (Status flush_st = co_await conn.stream_->Flush(); !flush_st.ok()) {
          conn.disconnect_reason_ =
              stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                             : "io_error";
          break;
        }

        if (stop_requested.load(std::memory_order_acquire)) {
          conn.disconnect_reason_ = "shutdown";
          break;
        }
        if (conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.EmitTerminationFatalAndAbort();
          break;
        }

        // Idle async `LISTEN / NOTIFY` delivery: when the session is `IDLE`
        // with no unread bytes buffered AND holds at least one committed
        // subscription (or already-queued notification), park in a zero-byte
        // `WaitReadable()` probe BEFORE entering `ReadMessage()`. Non-listening
        // OLTP connections skip `WaitReadable()` completely for zero overhead,
        // and inbound client traffic (`IsSocketReadableNow()`) always takes
        // priority over flushing additional `'A'` frames so sustained publisher
        // floods never starve `UNLISTEN`, `Terminate`, or queries.
        if (conn.session_->txn_state() == Session::TxnState::IDLE &&
            !conn.stream_->HasBufferedInput() &&
            (conn.session_->HasActiveSubscriptions() ||
             conn.session_->HasPendingNotifications()) &&
            !conn.stream_->IsSocketReadableNow()) {
          if (conn.session_->HasPendingNotifications()) {
            if (!co_await conn.FlushPendingNotificationsIfIdle()) {
              conn.disconnect_reason_ =
                  stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                                 : "io_error";
              break;
            }
            continue;
          }

          idle_state->woken_for_notify = false;
          idle_state->waiting_for_notify = true;
          // Re-check after arming to close the window between the initial
          // `HasPendingNotifications()` check and entering `WaitReadable()`.
          if (conn.session_->HasPendingNotifications()) {
            idle_state->waiting_for_notify = false;
            if (!conn.stream_->IsSocketReadableNow()) {
              if (!co_await conn.FlushPendingNotificationsIfIdle()) {
                conn.disconnect_reason_ =
                    stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                                   : "io_error";
                break;
              }
              continue;
            }
          } else {
            const wire_async::WaitReadableStatus wait_st =
                co_await conn.stream_->WaitReadable();
            idle_state->waiting_for_notify = false;

            if (stop_requested.load(std::memory_order_acquire)) {
              conn.disconnect_reason_ = "shutdown";
              break;
            }
            if (conn.session_->activity() &&
                conn.session_->activity()->IsTerminated()) {
              co_await conn.EmitTerminationFatalAndAbort();
              break;
            }
            if (wait_st == wire_async::WaitReadableStatus::CANCELLED) {
              if (idle_state->woken_for_notify) {
                idle_state->woken_for_notify = false;
                if (!conn.stream_->IsSocketReadableNow()) {
                  if (!co_await conn.FlushPendingNotificationsIfIdle()) {
                    conn.disconnect_reason_ =
                        stop_requested.load(std::memory_order_acquire)
                            ? "shutdown"
                            : "io_error";
                    break;
                  }
                  continue;
                }
              } else {
                conn.disconnect_reason_ = "io_error";
                break;
              }
            } else if (wait_st == wire_async::WaitReadableStatus::ERROR) {
              conn.disconnect_reason_ = "io_error";
              break;
            }
          }
        }

        const uint64_t idle_timeout_ms =
            (conn.session_->txn_state() != Session::TxnState::IDLE)
                ? conn.session_->idle_in_txn_timeout_ms()
                : 0;

        if (idle_timeout_ms > 0) {
          const uint64_t clamped_ms =
              std::min(idle_timeout_ms, kMaxPgTimeoutMs);
          idle_state->desired_deadline = std::chrono::steady_clock::now() +
                                         std::chrono::milliseconds(clamped_ms);
          idle_state->waiting_for_read = true;
          ArmLazyIdleTimer(idle_state, weak_stream);
        } else {
          idle_state->desired_deadline =
              std::chrono::steady_clock::time_point::max();
          idle_state->waiting_for_read = true;
        }

        auto msg_res = co_await wire_async::ReadMessage(*conn.stream_);
        idle_state->waiting_for_read = false;
        idle_state->desired_deadline =
            std::chrono::steady_clock::time_point::max();

        // Check wake reasons in strict priority order before handling `msg_res`:
        //   1. Server shutdown (`stop_requested`)
        //   2. Administrator termination (`57P01`)
        //   3. Lazy idle-in-transaction timeout (`25P03`)
        if (stop_requested.load(std::memory_order_acquire)) {
          conn.disconnect_reason_ = "shutdown";
          break;
        }

        const bool clean_eof_or_terminate =
            msg_res.ok() &&
            (std::holds_alternative<EofMsg>(msg_res.value()) ||
             std::holds_alternative<TerminateMsg>(msg_res.value()));
        if (!clean_eof_or_terminate && conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.EmitTerminationFatalAndAbort();
          break;
        }

        if (idle_state->timed_out) {
          // Idle-in-transaction deadline elapsed: offload abort of the
          // explicit txn onto `scheduler` (releasing MVCC watermarks &
          // `LockManager` MDL/row locks), emit `FATAL 25P03` with NO
          // `ReadyForQuery`, and close the socket.
          co_await conn.OnIdleInTransactionTimeoutAsync();
          (void)co_await wire_async::SendFatalErrorResponse(
              *conn.stream_,
              Status::Error(SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
                            "terminating connection due to idle-in-transaction "
                            "timeout"));
          conn.disconnect_reason_ = "idle_in_transaction_timeout";
          break;
        }

        if (!co_await conn.DispatchMessageResult(msg_res, stop_requested)) {
          break;
        }
      }

      // Flush any buffered responses accumulated for pipelined requests
      // immediately preceding a clean `Terminate` ('X') or half-closed EOF.
      if ((conn.disconnect_reason_ == "terminate" ||
           conn.disconnect_reason_ == "eof") &&
          conn.stream_->HasBufferedOutput()) {
        (void)co_await conn.stream_->Flush();
      }

      // Offload session destruction (rollback of any open transaction, spill
      // unlink, MDL/row lock release, and SessionRegistry unregister) onto
      // `L0_TXN_CONTROL` so `io_thread_` stays strictly non-blocking.
      if (conn.session_) {
        idle_state->closed = true;
        idle_state->waiting_for_notify = false;
        if (conn.session_->activity()) {
          conn.session_->activity()->ClearTerminateCallback();
        }
        if (conn.session_->notify_state() != nullptr) {
          conn.session_->notify_state()->ClearWakeupCallback();
        }
        {
          std::lock_guard<std::mutex> lk(notify_gate->mu);
          notify_gate->exec.reset();
        }
        std::unique_ptr<Session> dying_session = std::move(conn.session_);
        co_await RunControlCleanupOnScheduler(
            scheduler, conn.inflight_tracker_,
            [&dying_session]() { dying_session.reset(); });
      }
    }

    if (stop_requested.load(std::memory_order_acquire) &&
        conn.disconnect_reason_ == "io_error") {
      conn.disconnect_reason_ = "shutdown";
    }

    const double duration_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - connected_at)
            .count();
    RSQL_LOG(AUDIT, INFO, "client_disconnected", KV("conn_id", conn.conn_id_),
             KV("peer", conn.peer_addr_), KV("reason", conn.disconnect_reason_),
             KV("duration_ms", LogFixed2{duration_ms}));
  } catch (const std::exception& ex) {
    RSQL_LOG(OPS, ERROR, "client_coroutine_error", KV("conn_id", backend_pid),
             KV("msg", ex.what()));
  }
}

void PgConnection::AppendPendingNotificationsIfIdle() {
  if (!session_ || session_->txn_state() != Session::TxnState::IDLE ||
      !session_->HasPendingNotifications()) {
    return;
  }
  const auto notifications = session_->DrainPendingNotifications();
  for (const auto& notif : notifications) {
    wire_async::AppendNotificationResponse(*stream_, notif.sender_pid,
                                           notif.channel, notif.payload);
  }
}

void PgConnection::AppendNotificationsAndReadyForQuery(char txn_status) {
  // PostgreSQL wire contract: deliver queued `NotificationResponse` ('A')
  // frames strictly when idle (`'I'`) and strictly BEFORE `ReadyForQuery` ('Z').
  if (txn_status == 'I') {
    AppendPendingNotificationsIfIdle();
  }
  wire_async::AppendReadyForQuery(*stream_, txn_status);
}

asio::awaitable<bool> PgConnection::SendNotificationsAndReadyForQuery(
    char txn_status) {
  AppendNotificationsAndReadyForQuery(txn_status);
  co_return (co_await stream_->FlushIfAboveThreshold()).ok();
}

asio::awaitable<bool> PgConnection::FlushPendingNotificationsIfIdle() {
  AppendPendingNotificationsIfIdle();
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::EmitExtendedError(const Status& err) {
  in_extended_error_ = true;
  if (!co_await SyncReportedTimeZone()) {
    co_return false;
  }
  co_return (co_await wire_async::SendErrorResponse(*stream_, err)).ok();
}

asio::awaitable<bool> PgConnection::EmitSimpleErrorAndReady(const Status& err) {
  if (!co_await SyncReportedTimeZone()) {
    co_return false;
  }
  if (!(co_await wire_async::SendErrorResponse(*stream_, err)).ok()) {
    co_return false;
  }
  co_return co_await SendNotificationsAndReadyForQuery(
      session_->TransactionStatusChar());
}

asio::awaitable<Result<FrontendMessage>> PgConnection::ReadNextMessage() {
  if (!lookahead_.empty()) {
    Result<FrontendMessage> next = std::move(lookahead_.front());
    lookahead_.pop_front();
    co_return next;
  }
  co_return co_await wire_async::ReadMessage(*stream_);
}

asio::awaitable<PgConnection::SimpleStmtOutcome> PgConnection::RunCopyInLoop(
    const copy::CopyStartInfo& info, bool is_extended) {
  auto abort_copy = [this](bool fail_in_txn,
                           std::string reason) -> asio::awaitable<void> {
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this, fail_in_txn, r = std::move(reason)]() {
          session_->AbortCopyIn(fail_in_txn, r);
        });
  };

  auto finish_copy_error =
      [this,
       is_extended](const Status& err) -> asio::awaitable<SimpleStmtOutcome> {
    if (is_extended) {
      const bool ok = co_await EmitExtendedError(err);
      co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                   : SimpleStmtOutcome::DISCONNECT;
    }
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this]() { session_->AbortSimpleQueryStream(); });
    const bool ok = co_await EmitSimpleErrorAndReady(err);
    co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                 : SimpleStmtOutcome::DISCONNECT;
  };

  // Emit `CopyInResponse` ('G') and flush immediately so the client begins
  // streaming `CopyData` ('d') frames without deadlocking.
  wire_async::AppendCopyInResponse(*stream_, info.wire_format,
                                   info.num_columns);
  if (!(co_await stream_->Flush()).ok()) {
    co_await abort_copy(/*fail_in_txn=*/false, "io_error");
    disconnect_reason_ = "io_error";
    co_return SimpleStmtOutcome::DISCONNECT;
  }

  std::optional<Status> deferred_err;

  while (true) {
    if (stop_requested_ != nullptr &&
        stop_requested_->load(std::memory_order_acquire)) {
      co_await abort_copy(/*fail_in_txn=*/false, "shutdown");
      disconnect_reason_ = "shutdown";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (session_->activity() && session_->activity()->IsTerminated()) {
      co_await abort_copy(/*fail_in_txn=*/false, "terminated");
      co_await EmitTerminationFatalAndAbort();
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    auto msg_res = co_await ReadNextMessage();
    if (!msg_res.ok()) {
      co_await abort_copy(/*fail_in_txn=*/false, "io_error");
      if (session_->activity() && session_->activity()->IsTerminated()) {
        co_await EmitTerminationFatalAndAbort();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      disconnect_reason_ = (stop_requested_ != nullptr &&
                            stop_requested_->load(std::memory_order_acquire))
                               ? "shutdown"
                               : "io_error";
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    const FrontendMessage& msg = msg_res.value();

    if (std::holds_alternative<EofMsg>(msg)) {
      co_await abort_copy(/*fail_in_txn=*/false, "eof");
      disconnect_reason_ = "eof";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (std::holds_alternative<TerminateMsg>(msg)) {
      co_await abort_copy(/*fail_in_txn=*/false, "terminate");
      disconnect_reason_ = "terminate";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (std::holds_alternative<FlushMsg>(msg)) {
      if (!(co_await stream_->Flush()).ok()) {
        co_await abort_copy(/*fail_in_txn=*/false, "io_error");
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      continue;
    }
    if (std::holds_alternative<SyncMsg>(msg)) {
      // Match PostgreSQL `copyfromparse.c`: ignore `Sync` frames that arrive
      // inside `COPY IN` mode rather than desynchronizing the wire stream.
      continue;
    }

    if (const auto* cd = std::get_if<CopyDataMsg>(&msg)) {
      if (deferred_err.has_value()) {
        // Mid-stream error already latched: drain remaining `CopyData` frames
        // until the client sends `CopyDone` ('c') or `CopyFail` ('f').
        continue;
      }
      Status feed_st = co_await RunOnScheduler(
          scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
          /*fair_key=*/0, /*bypass_queue_cap=*/true,
          [this, &cd]() { return session_->FeedCopyInChunk(cd->data); });
      if (co_await TerminateIfFatal(feed_st)) {
        co_await abort_copy(/*fail_in_txn=*/false, "terminated");
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      if (!feed_st.ok()) {
        co_await abort_copy(/*fail_in_txn=*/true, "feed_error");
        deferred_err = std::move(feed_st);
      }
      continue;
    }

    if (const auto* cf = std::get_if<CopyFailMsg>(&msg)) {
      if (!deferred_err.has_value()) {
        co_await abort_copy(/*fail_in_txn=*/true, cf->reason);
      }
      const Status err =
          deferred_err.has_value()
              ? *deferred_err
              : Status::Errorf(SqlState::QUERY_CANCELED,
                               "COPY from stdin failed: {}", cf->reason);
      co_return co_await finish_copy_error(err);
    }

    if (std::holds_alternative<CopyDoneMsg>(msg)) {
      if (deferred_err.has_value()) {
        co_return co_await finish_copy_error(*deferred_err);
      }
      auto fin_res = co_await RunOnScheduler(
          scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
          /*fair_key=*/0, /*bypass_queue_cap=*/true,
          [this]() { return session_->FinishCopyIn(); });
      if (co_await TerminateIfFatal(fin_res.status())) {
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      if (!fin_res.ok()) {
        co_return co_await finish_copy_error(fin_res.status());
      }
      if (!co_await SyncReportedTimeZone()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      wire_async::AppendCommandComplete(*stream_, fin_res.value().command_tag);
      if (!(co_await stream_->FlushIfAboveThreshold()).ok()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      co_return SimpleStmtOutcome::OK;
    }

    // Unexpected non-COPY frontend frame inside COPY IN mode.
    if (!deferred_err.has_value()) {
      co_await abort_copy(/*fail_in_txn=*/true, "protocol_violation");
    }
    co_return co_await finish_copy_error(
        Status::Error(SqlState::PROTOCOL_VIOLATION,
                      "unexpected message type during COPY from stdin"));
  }
}

asio::awaitable<PgConnection::SimpleStmtOutcome> PgConnection::RunCopyOutLoop(
    const copy::CopyStartInfo& info, bool is_extended) {
  auto abort_copy = [this](bool fail_in_txn) -> asio::awaitable<void> {
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this, fail_in_txn]() { session_->AbortCopyOut(fail_in_txn); });
  };

  auto finish_copy_error =
      [this,
       is_extended](const Status& err) -> asio::awaitable<SimpleStmtOutcome> {
    if (is_extended) {
      const bool ok = co_await EmitExtendedError(err);
      co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                   : SimpleStmtOutcome::DISCONNECT;
    }
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this]() { session_->AbortSimpleQueryStream(); });
    const bool ok = co_await EmitSimpleErrorAndReady(err);
    co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                 : SimpleStmtOutcome::DISCONNECT;
  };

  // Emit `CopyOutResponse` ('H') before streaming `CopyData` ('d') chunks.
  wire_async::AppendCopyOutResponse(*stream_, info.wire_format,
                                    info.num_columns);
  if (!(co_await stream_->Flush()).ok()) {
    co_await abort_copy(/*fail_in_txn=*/false);
    disconnect_reason_ = "io_error";
    co_return SimpleStmtOutcome::DISCONNECT;
  }

  std::string chunk_bytes;
  std::string command_tag;

  while (true) {
    if (stop_requested_ != nullptr &&
        stop_requested_->load(std::memory_order_acquire)) {
      co_await abort_copy(/*fail_in_txn=*/false);
      disconnect_reason_ = "shutdown";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (session_->activity() && session_->activity()->IsTerminated()) {
      co_await abort_copy(/*fail_in_txn=*/false);
      co_await EmitTerminationFatalAndAbort();
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    chunk_bytes.clear();
    command_tag.clear();
    auto pull_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
        /*fair_key=*/0, /*bypass_queue_cap=*/true,
        [this, &chunk_bytes, &command_tag]() {
          return session_->PullCopyOutChunk(&chunk_bytes, &command_tag);
        });
    if (co_await TerminateIfFatal(pull_res.status())) {
      co_await abort_copy(/*fail_in_txn=*/false);
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (!pull_res.ok()) {
      // Mid-stream COPY OUT error: emit `ErrorResponse` ('E') without
      // `CopyDone` ('c') per PostgreSQL v3 specification.
      co_return co_await finish_copy_error(pull_res.status());
    }

    // Split outbound payload into bounded `<= 64 KiB` `CopyData` ('d') frames
    // so wide rows never emit oversized PG v3 frames or stall TCP backpressure.
    constexpr size_t kMaxCopyDataFrameBytes = 64u * 1024u;
    for (size_t off = 0; off < chunk_bytes.size();
         off += kMaxCopyDataFrameBytes) {
      const size_t n =
          std::min(kMaxCopyDataFrameBytes, chunk_bytes.size() - off);
      wire_async::AppendCopyData(*stream_,
                                 std::string_view(chunk_bytes).substr(off, n));
      if (!(co_await stream_->Flush()).ok()) {
        co_await abort_copy(/*fail_in_txn=*/false);
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
    }

    if (pull_res.value()) {
      if (!co_await SyncReportedTimeZone()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      wire_async::AppendCopyDone(*stream_);
      wire_async::AppendCommandComplete(*stream_, command_tag);
      if (!(co_await stream_->FlushIfAboveThreshold()).ok()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      co_return SimpleStmtOutcome::OK;
    }
  }
}

asio::awaitable<PgConnection::SimpleStmtOutcome>
PgConnection::DrainSimpleStatement(const SimpleStatementStart& stmt,
                                   std::string first_wire_bytes,
                                   StreamBatchStatus first_status,
                                   bool has_pre_pulled_first_batch) {
  if (stmt.copy_start.mode == copy::CopyProtocolMode::COPY_IN) {
    co_return co_await RunCopyInLoop(stmt.copy_start, /*is_extended=*/false);
  }
  if (stmt.copy_start.mode == copy::CopyProtocolMode::COPY_OUT) {
    co_return co_await RunCopyOutLoop(stmt.copy_start, /*is_extended=*/false);
  }
  auto abort_simple_on_io_error = [this]() -> asio::awaitable<void> {
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this]() { session_->AbortSimpleQueryStream(); });
  };

  if (!stmt.is_streaming) {
    if (!co_await SyncReportedTimeZone()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (!(co_await wire_async::SendQueryResult(
              *stream_, stmt.non_streaming_result,
              session_->effective_timezone().get()))
             .ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    co_return SimpleStmtOutcome::OK;
  }

  bool sent_row_desc = false;
  if (has_pre_pulled_first_batch) {
    // First batch already succeeded inside `ExecuteSimpleQueryFirstStep`, so
    // error deferral is preserved: write `RowDescription` ('T') followed by
    // the pre-encoded first wire batch.
    if (!(co_await wire_async::SendRowDescription(*stream_, stmt.columns))
             .ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    sent_row_desc = true;

    if (!first_wire_bytes.empty()) {
      if (!(co_await wire_async::SendRawBytes(*stream_, first_wire_bytes))
               .ok()) {
        co_await abort_simple_on_io_error();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
    }

    if (first_status.finished) {
      co_return SimpleStmtOutcome::OK;
    }

    // Flush batch 1 immediately before pulling batch 2 to preserve genuine TCP
    // kernel send-buffer backpressure across multi-batch streaming queries.
    if (!(co_await stream_->Flush()).ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
  }

  // Allocate one stable DRR `fair_key` for this streaming statement so
  // demoted batches (`L1_INTERACTIVE` / `L2_OLAP`) interleave fairly against
  // concurrent analytical streams.
  const uint64_t stream_fair_key = scheduler_.NextFairKey();

  while (true) {
    wire_detail::PgWireBatchSink batch_sink;

    // Dispatch streaming continuations at the query's ACTUAL runtime workload
    // tier (`L0_OLTP`, `L1_INTERACTIVE`, or `L2_OLAP`) with
    // `bypass_queue_cap = true`:
    //   - Already-admitted streams NEVER abort mid-stream with `53300`.
    //   - Demoted streams NEVER hijack `L0_TXN_CONTROL` or starve OLTP
    //     `COMMIT`s.
    const WorkloadTier cont_tier = session_->ActiveStreamWorkloadTier();
    auto batch_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, cont_tier, stream_fair_key,
        /*bypass_queue_cap=*/true,
        [&]() { return session_->FetchNextSimpleBatch(batch_sink); });
    if (co_await TerminateIfFatal(batch_res.status())) {
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    if (!batch_res.ok()) {
      co_await abort_simple_on_io_error();
      const bool write_ok =
          co_await EmitSimpleErrorAndReady(batch_res.status());
      co_return write_ok ? SimpleStmtOutcome::HANDLED_ERROR
                         : SimpleStmtOutcome::DISCONNECT;
    }

    if (!sent_row_desc) {
      if (!(co_await wire_async::SendRowDescription(*stream_, stmt.columns))
               .ok()) {
        co_await abort_simple_on_io_error();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      sent_row_desc = true;
    }

    const std::string wire_bytes = batch_sink.TakeWireBytes();
    if (!wire_bytes.empty()) {
      if (!(co_await wire_async::SendRawBytes(*stream_, wire_bytes)).ok()) {
        co_await abort_simple_on_io_error();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
    }

    if (batch_res.value().finished) {
      co_return SimpleStmtOutcome::OK;
    }

    if (!(co_await stream_->Flush()).ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
  }
}

asio::awaitable<void> PgConnection::AbortForTerminationAsync() {
  if (!session_) {
    co_return;
  }
  co_await RunControlCleanupOnScheduler(
      scheduler_, inflight_tracker_,
      [this]() { session_->AbortForTermination(); });
}

asio::awaitable<void> PgConnection::OnIdleInTransactionTimeoutAsync() {
  if (!session_) {
    co_return;
  }
  co_await RunControlCleanupOnScheduler(
      scheduler_, inflight_tracker_,
      [this]() { session_->OnIdleInTransactionTimeout(); });
}

asio::awaitable<void> PgConnection::EmitTerminationFatalAndAbort() {
  co_await AbortForTerminationAsync();
  (void)co_await wire_async::SendFatalErrorResponse(
      *stream_,
      Status::Error(SqlState::ADMIN_SHUTDOWN,
                    "terminating connection due to administrator command"));
  disconnect_reason_ = "terminated";
}

asio::awaitable<bool> PgConnection::TerminateIfFatal(const Status& st) {
  // Check `25P03` before `IsTerminated()` because `OnIdleInTransactionTimeout`
  // also marks `SessionActivity` terminated; preserving `25P03` ensures clients
  // observe the exact idle-in-transaction SQLSTATE rather than `57P01`.
  if (st.sql_state() == SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT) {
    (void)co_await wire_async::SendFatalErrorResponse(*stream_, st);
    disconnect_reason_ = "idle_in_transaction_timeout";
    co_return true;
  }

  if (st.sql_state() == SqlState::ADMIN_SHUTDOWN ||
      (session_->activity() && session_->activity()->IsTerminated())) {
    // Emit `FATAL 57P01` with NO `ReadyForQuery` ('Z') and offload release of
    // any held explicit transaction/lock onto `scheduler_` immediately — even
    // when self-termination (`SELECT pg_terminate_backend(pg_backend_pid())`)
    // ran inside the query.
    co_await EmitTerminationFatalAndAbort();
    co_return true;
  }

  co_return false;
}

asio::awaitable<bool> PgConnection::DispatchMessageResult(
    const Result<FrontendMessage>& msg_res,
    const std::atomic<bool>& stop_requested) {
  if (!msg_res.ok()) {
    if (msg_res.status().sql_state() == SqlState::PROTOCOL_VIOLATION) {
      RSQL_LOG(SQL, WARN, "wire_protocol_error", KV("conn_id", conn_id_),
               KV("peer", peer_addr_),
               KV("sqlstate", msg_res.status().sql_state()),
               KV("msg", msg_res.status().message()));
      session_->OnProtocolError();
      if (!in_extended_error_) {
        if (!co_await EmitExtendedError(msg_res.status())) {
          disconnect_reason_ = "io_error";
          co_return false;
        }
      }
      co_return true;
    }

    disconnect_reason_ = stop_requested.load(std::memory_order_acquire)
                             ? "shutdown"
                             : "io_error";
    co_return false;
  }

  const FrontendMessage& msg = msg_res.value();

  // Always exit cleanly on EOF or Terminate, even in Extended Query error mode.
  if (std::holds_alternative<EofMsg>(msg)) {
    disconnect_reason_ = "eof";
    co_return false;
  }
  if (std::holds_alternative<TerminateMsg>(msg)) {
    disconnect_reason_ = "terminate";
    co_return false;
  }

  if (session_->activity() && session_->activity()->IsTerminated()) {
    co_await EmitTerminationFatalAndAbort();
    co_return false;
  }

  // PostgreSQL v3 pipelined Extended Query recovery: after any error in
  // Parse/Bind/Describe/Execute/Close (or 08P01 decode failure), discard all
  // subsequent Extended Query frames until Sync ('S') arrives and emits
  // ReadyForQuery ('Z') — or a Simple Query ('Q') resets the cycle.
  if (in_extended_error_) {
    if (std::holds_alternative<SyncMsg>(msg)) {
      in_extended_error_ = false;
      co_return co_await Handle(std::get<SyncMsg>(msg));
    }
    if (!std::holds_alternative<SimpleQueryMsg>(msg)) {
      co_return true;
    }
    in_extended_error_ = false;
  }

  co_return co_await std::visit(
      [this](const auto& m) -> asio::awaitable<bool> { return Handle(m); },
      msg);
}

// -----------------------------------------------------------------------------
// Per-Message Coroutine Handlers
// -----------------------------------------------------------------------------

asio::awaitable<bool> PgConnection::SyncReportedTimeZone() {
  const std::string& cur_tz = session_->effective_timezone_name();
  if (cur_tz == last_reported_timezone_) {
    co_return true;
  }
  if (!(co_await wire_async::SendParameterStatus(*stream_, "TimeZone", cur_tz))
           .ok()) {
    co_return false;
  }
  last_reported_timezone_ = cur_tz;
  co_return true;
}

asio::awaitable<bool> PgConnection::Handle(const EofMsg& /*msg*/) {
  disconnect_reason_ = "eof";
  co_return false;
}

asio::awaitable<bool> PgConnection::Handle(const TerminateMsg& /*msg*/) {
  disconnect_reason_ = "terminate";
  co_return false;
}

asio::awaitable<bool> PgConnection::Handle(const ParseMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_parse", KV("conn_id", conn_id_),
           KV("stmt", msg.stmt_name), KV("params", msg.param_oids.size()),
           KV("sql", LogSql{msg.query}));

  Status st = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return session_->Parse(msg.stmt_name, msg.query, msg.param_oids);
      });
  if (co_await TerminateIfFatal(st)) {
    co_return false;
  }
  if (!st.ok()) {
    co_return co_await EmitExtendedError(st);
  }
  co_return (co_await wire_async::SendParseComplete(*stream_)).ok();
}

asio::awaitable<bool> PgConnection::ExecuteFusedBindExecuteSync(
    const BindMsg& msg, bool with_describe) {
  if (io_counters_ != nullptr) {
    io_counters_->fused_pipeline_hops.fetch_add(1, std::memory_order_relaxed);
  }

  struct FusedBindExecResult {
    bool bind_ok = false;
    bool describe_ok = false;
    StatementDescription describe_result;
    bool execute_ok = false;
    StreamBatchStatus batch_status;
    char txn_status = 'I';
    Status error = Status::Ok();
  };

  wire_detail::PgWireBatchSink first_sink;
  uint64_t rows_fetched = 0;

  auto hop_res = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false,
      [&]() -> Result<FusedBindExecResult> {
        FusedBindExecResult out;

        // 1. Bind portal parameters.
        Status bind_st = session_->BindWithDecoder(
            msg.portal_name, msg.stmt_name,
            [&](std::span<const LogicalType> param_types,
                size_t result_column_count, const TimeZoneSpec* tz) {
              return wire_detail::DecodeBindParams(
                  param_types, result_column_count, msg.param_formats,
                  msg.param_values, msg.result_formats, tz);
            });
        if (!bind_st.ok()) {
          out.error = std::move(bind_st);
          session_->Sync();
          out.txn_status = session_->TransactionStatusChar();
          return out;
        }
        out.bind_ok = true;

        // 2. Optional `Describe('P', portal_name)`.
        if (with_describe) {
          auto desc_res = session_->DescribePortal(msg.portal_name);
          if (!desc_res.ok()) {
            out.error = std::move(desc_res).status();
            session_->Sync();
            out.txn_status = session_->TransactionStatusChar();
            return out;
          }
          out.describe_result = std::move(desc_res).value();
          out.describe_ok = true;
        }

        // 3. First bounded batch of `Execute(portal_name, max_rows = 0)`.
        auto exec_res = session_->ExecutePortalBatch(
            msg.portal_name, /*max_rows=*/0, /*is_first_batch=*/true,
            &rows_fetched, first_sink);
        if (!exec_res.ok()) {
          out.error = std::move(exec_res).status();
          session_->Sync();
          out.txn_status = session_->TransactionStatusChar();
          return out;
        }
        out.execute_ok = true;
        out.batch_status = exec_res.value();

        // 4. Complete `Sync` inside the same worker hop whenever the query
        //    finished in a single batch (or was empty).
        if (out.batch_status.finished || out.batch_status.empty_query) {
          session_->Sync();
          out.txn_status = session_->TransactionStatusChar();
        }

        return out;
      });

  // Scheduler backpressure (`53300`) or fatal error before executing `Bind`:
  // emit `ErrorResponse` + `ReadyForQuery` since the fused `Sync` was already
  // consumed from `lookahead_`.
  if (!hop_res.ok()) {
    if (co_await TerminateIfFatal(hop_res.status())) {
      co_return false;
    }
    if (!co_await SyncReportedTimeZone()) {
      co_return false;
    }
    wire_async::AppendErrorResponse(*stream_, hop_res.status());
    session_->Sync();
    in_extended_error_ = false;
    AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
    co_return (co_await stream_->FlushIfAboveThreshold()).ok();
  }

  FusedBindExecResult res = std::move(hop_res).value();
  if (co_await TerminateIfFatal(res.error)) {
    co_return false;
  }

  // Non-fatal Bind / Describe / Execute failure: emit every reply frame from
  // completed preceding steps (`'2'`, optional `'T'`/`'n'`), followed by
  // `TimeZone` sync, `ErrorResponse` ('E'), and `ReadyForQuery` ('Z').
  if (!res.error.ok()) {
    if (res.bind_ok) {
      wire_async::AppendBindComplete(*stream_);
    }
    if (res.describe_ok) {
      if (res.describe_result.returns_rows) {
        wire_async::AppendRowDescription(*stream_, res.describe_result.columns);
      } else {
        wire_async::AppendNoData(*stream_);
      }
    }
    if (!co_await SyncReportedTimeZone()) {
      co_return false;
    }
    wire_async::AppendErrorResponse(*stream_, res.error);
    in_extended_error_ = false;
    AppendNotificationsAndReadyForQuery(res.txn_status);
    co_return (co_await stream_->FlushIfAboveThreshold()).ok();
  }

  wire_async::AppendBindComplete(*stream_);
  if (res.describe_ok) {
    if (res.describe_result.returns_rows) {
      wire_async::AppendRowDescription(*stream_, res.describe_result.columns);
    } else {
      wire_async::AppendNoData(*stream_);
    }
  }

  if (res.batch_status.empty_query) {
    wire_async::AppendEmptyQueryResponse(*stream_);
    if (!co_await SyncReportedTimeZone()) {
      co_return false;
    }
    AppendNotificationsAndReadyForQuery(res.txn_status);
    co_return (co_await stream_->FlushIfAboveThreshold()).ok();
  }

  if (res.batch_status.finished) {
    // Fast single-batch completion: sync `TimeZone` strictly BEFORE the final
    // `CommandComplete` frame, then coalesce `'D'...'C'` + `'A'*` + `'Z'` into
    // `write_buf_` so the entire pipeline goes out in 1 `async_write` syscall.
    if (!co_await SyncReportedTimeZone()) {
      co_return false;
    }
    const std::string first_wire_bytes = first_sink.TakeWireBytes();
    wire_async::AppendRawBytes(*stream_, first_wire_bytes);
    AppendNotificationsAndReadyForQuery(res.txn_status);
    co_return (co_await stream_->FlushIfAboveThreshold()).ok();
  }

  // Multi-batch streaming fallback (> 4,096 rows / 64 KiB): flush batch 1
  // immediately to enforce real TCP backpressure, then stream batches 2..N at
  // the portal's demoted `PortalWorkloadTier()` with `bypass_queue_cap = true`.
  const std::string first_wire_bytes = first_sink.TakeWireBytes();
  wire_async::AppendRawBytes(*stream_, first_wire_bytes);
  if (!(co_await stream_->Flush()).ok()) {
    co_await RunControlCleanupOnScheduler(scheduler_, inflight_tracker_, [&]() {
      session_->AbortActivePortalExecute(msg.portal_name);
    });
    co_return false;
  }

  const uint64_t portal_fair_key = scheduler_.NextFairKey();
  while (true) {
    wire_detail::PgWireBatchSink sink;
    const WorkloadTier portal_tier =
        session_->PortalWorkloadTier(msg.portal_name);

    auto batch_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, portal_tier,
        portal_fair_key, /*bypass_queue_cap=*/true, [&]() {
          return session_->ExecutePortalBatch(msg.portal_name, /*max_rows=*/0,
                                              /*is_first_batch=*/false,
                                              &rows_fetched, sink);
        });

    if (co_await TerminateIfFatal(batch_res.status())) {
      co_return false;
    }
    if (!batch_res.ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      if (!co_await SyncReportedTimeZone()) {
        co_return false;
      }
      wire_async::AppendErrorResponse(*stream_, batch_res.status());
      session_->Sync();
      in_extended_error_ = false;
      AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
      co_return (co_await stream_->FlushIfAboveThreshold()).ok();
    }

    const StreamBatchStatus& status = batch_res.value();
    if (status.finished) {
      if (!co_await SyncReportedTimeZone()) {
        co_return false;
      }
    }

    const std::string wire_bytes = sink.TakeWireBytes();
    wire_async::AppendRawBytes(*stream_, wire_bytes);

    if (status.finished) {
      session_->Sync();
      AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
      co_return (co_await stream_->FlushIfAboveThreshold()).ok();
    }

    if (!(co_await stream_->Flush()).ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      co_return false;
    }
  }
}

asio::awaitable<bool> PgConnection::Handle(const BindMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_bind", KV("conn_id", conn_id_),
           KV("portal", msg.portal_name), KV("stmt", msg.stmt_name),
           KV("params", msg.param_values.size()));

  // Non-blockingly inspect up to 3 already-buffered follow-up messages to check
  // for the two canonical pipelined Extended Query sequences:
  //   Pattern A: `Bind + Execute(portal, max_rows=0) + Sync`
  //   Pattern B: `Bind + Describe('P', portal) + Execute(portal, max_rows=0) + Sync`
  // Stop peeking as soon as an error entry is buffered at `lookahead_.back()`
  // so malformed framing is never read past. Any non-matching peeked messages
  // stay untouched in `lookahead_` for normal FIFO dispatch on subsequent loop
  // iterations.
  while (lookahead_.size() < 3u &&
         (lookahead_.empty() || lookahead_.back().ok())) {
    auto next = stream_->TryReadBufferedMessage();
    if (!next.has_value()) {
      break;
    }
    lookahead_.push_back(std::move(*next));
  }

  auto matches_exec0 = [&](const Result<FrontendMessage>& entry) -> bool {
    if (!entry.ok() || !std::holds_alternative<ExecuteMsg>(entry.value())) {
      return false;
    }
    const auto& exec = std::get<ExecuteMsg>(entry.value());
    return exec.portal_name == msg.portal_name && exec.max_rows == 0;
  };
  auto matches_sync = [](const Result<FrontendMessage>& entry) -> bool {
    return entry.ok() && std::holds_alternative<SyncMsg>(entry.value());
  };
  auto matches_desc_p = [&](const Result<FrontendMessage>& entry) -> bool {
    if (!entry.ok() || !std::holds_alternative<DescribeMsg>(entry.value())) {
      return false;
    }
    const auto& desc = std::get<DescribeMsg>(entry.value());
    return desc.target == 'P' && desc.name == msg.portal_name;
  };

  if (!session_->IsPreparedStatementCopy(msg.stmt_name)) {
    if (lookahead_.size() >= 2u && matches_exec0(lookahead_[0]) &&
        matches_sync(lookahead_[1])) {
      lookahead_.pop_front();
      lookahead_.pop_front();
      co_return co_await ExecuteFusedBindExecuteSync(msg,
                                                     /*with_describe=*/false);
    }

    if (lookahead_.size() >= 3u && matches_desc_p(lookahead_[0]) &&
        matches_exec0(lookahead_[1]) && matches_sync(lookahead_[2])) {
      lookahead_.pop_front();
      lookahead_.pop_front();
      lookahead_.pop_front();
      co_return co_await ExecuteFusedBindExecuteSync(msg,
                                                     /*with_describe=*/true);
    }
  }

  Status st = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return session_->BindWithDecoder(
            msg.portal_name, msg.stmt_name,
            [&](std::span<const LogicalType> param_types,
                size_t result_column_count, const TimeZoneSpec* tz) {
              return wire_detail::DecodeBindParams(
                  param_types, result_column_count, msg.param_formats,
                  msg.param_values, msg.result_formats, tz);
            });
      });
  if (co_await TerminateIfFatal(st)) {
    co_return false;
  }
  if (!st.ok()) {
    co_return co_await EmitExtendedError(st);
  }
  co_return (co_await wire_async::SendBindComplete(*stream_)).ok();
}

asio::awaitable<bool> PgConnection::Handle(const DescribeMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_describe", KV("conn_id", conn_id_),
           KV("target", msg.target), KV("name", msg.name));

  auto desc_res = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return (msg.target == 'S') ? session_->DescribeStatement(msg.name)
                                   : session_->DescribePortal(msg.name);
      });
  if (co_await TerminateIfFatal(desc_res.status())) {
    co_return false;
  }
  if (!desc_res.ok()) {
    co_return co_await EmitExtendedError(desc_res.status());
  }

  const StatementDescription& desc = desc_res.value();
  if (msg.target == 'S' && !(co_await wire_async::SendParameterDescription(
                                 *stream_, desc.param_types))
                                .ok()) {
    co_return false;
  }

  const Status row_st =
      desc.returns_rows
          ? co_await wire_async::SendRowDescription(*stream_, desc.columns)
          : co_await wire_async::SendNoData(*stream_);
  co_return row_st.ok();
}

asio::awaitable<bool> PgConnection::Handle(const ExecuteMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_execute", KV("conn_id", conn_id_),
           KV("portal", msg.portal_name), KV("max_rows", msg.max_rows));

  if (session_->IsPortalCopy(msg.portal_name)) {
    auto start_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
        /*fair_key=*/0, /*bypass_queue_cap=*/false,
        [&]() { return session_->StartPortalCopy(msg.portal_name); });
    if (co_await TerminateIfFatal(start_res.status())) {
      co_return false;
    }
    if (!start_res.ok()) {
      co_return co_await EmitExtendedError(start_res.status());
    }
    const copy::CopyStartInfo info = start_res.value();
    const SimpleStmtOutcome outcome =
        (info.mode == copy::CopyProtocolMode::COPY_IN)
            ? co_await RunCopyInLoop(info, /*is_extended=*/true)
            : co_await RunCopyOutLoop(info, /*is_extended=*/true);
    co_return outcome != SimpleStmtOutcome::DISCONNECT;
  }

  uint64_t rows_fetched = 0;
  bool is_first_batch = true;
  const uint64_t portal_fair_key = scheduler_.NextFairKey();

  // Stream bounded wire-encoded batches from `CooperativeScheduler` -> Asio
  // `async_write` so large `Execute(max_rows=0)` or large `max_rows` fetches
  // apply genuine TCP backpressure without materializing full result sets in
  // server RAM.
  while (true) {
    wire_detail::PgWireBatchSink sink;
    const bool batch_is_first = is_first_batch;

    // Dispatch continuation batches (`!batch_is_first`) — and subsequent
    // cursor-style `Execute` calls on any already-open suspended portal
    // (`HasActivePortalStream`, whether still at `L0_OLTP` or already demoted
    // to `L1_INTERACTIVE`/`L2_OLAP`) — at `PortalWorkloadTier(msg.portal_name)`
    // with `bypass_queue_cap = true` so active cursors never abort mid-stream
    // with `53300` and never hijack `L0_TXN_CONTROL`.
    const bool active_portal_stream =
        session_->HasActivePortalStream(msg.portal_name);
    const WorkloadTier portal_tier =
        session_->PortalWorkloadTier(msg.portal_name);
    WorkloadTier dispatch_tier = CurrentTaskTier();
    bool bypass_cap = false;
    uint64_t fair_key = 0;
    if (!batch_is_first || active_portal_stream) {
      dispatch_tier = portal_tier;
      bypass_cap = true;
      fair_key = portal_fair_key;
    }

    auto batch_res =
        co_await RunOnScheduler(scheduler_, inflight_tracker_, io_counters_,
                                dispatch_tier, fair_key, bypass_cap, [&]() {
                                  return session_->ExecutePortalBatch(
                                      msg.portal_name, msg.max_rows,
                                      batch_is_first, &rows_fetched, sink);
                                });
    is_first_batch = false;

    if (co_await TerminateIfFatal(batch_res.status())) {
      co_return false;
    }
    if (!batch_res.ok()) {
      if (!batch_is_first ||
          batch_res.status().sql_state() == SqlState::TOO_MANY_CONNECTIONS) {
        co_await RunControlCleanupOnScheduler(
            scheduler_, inflight_tracker_,
            [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      }
      co_return co_await EmitExtendedError(batch_res.status());
    }

    const StreamBatchStatus& status = batch_res.value();
    if (status.empty_query) {
      co_return (co_await wire_async::SendEmptyQueryResponse(*stream_)).ok();
    }

    if (status.finished) {
      // Sync `ParameterStatus('TimeZone', ...)` strictly BEFORE flushing the
      // final `CommandComplete` frame so drivers observe the updated GUC ahead
      // of completion (matching PostgreSQL and `SimpleQueryMsg`).
      if (!co_await SyncReportedTimeZone()) {
        co_return false;
      }
    }

    const std::string wire_bytes = sink.TakeWireBytes();
    if (!wire_bytes.empty()) {
      if (!(co_await wire_async::SendRawBytes(*stream_, wire_bytes)).ok()) {
        // Client socket reset or external termination mid-stream: release any
        // open portal iterators and disarm statement activity immediately via
        // `L0_TXN_CONTROL` so backpressure can never block resource cleanup.
        co_await RunControlCleanupOnScheduler(
            scheduler_, inflight_tracker_,
            [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
        co_return false;
      }
    }

    if (status.finished) {
      co_return true;
    }

    // Flush intermediate batch immediately before pulling batch `k+1` to
    // preserve real TCP kernel send-buffer backpressure.
    if (!(co_await stream_->Flush()).ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      co_return false;
    }
  }
}

asio::awaitable<bool> PgConnection::Handle(const CloseMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_close", KV("conn_id", conn_id_),
           KV("target", msg.target), KV("name", msg.name));

  Status st = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return (msg.target == 'S') ? session_->CloseStatement(msg.name)
                                   : session_->ClosePortal(msg.name);
      });
  if (co_await TerminateIfFatal(st)) {
    co_return false;
  }
  if (!st.ok()) {
    co_return co_await EmitExtendedError(st);
  }
  co_return (co_await wire_async::SendCloseComplete(*stream_)).ok();
}

asio::awaitable<bool> PgConnection::Handle(const FlushMsg& /*msg*/) {
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const SyncMsg& /*msg*/) {
  session_->Sync();
  const char txn_status = session_->TransactionStatusChar();
  RSQL_LOG(SQL, TRACE, "wire_sync", KV("conn_id", conn_id_),
           KV("txn_state", txn_status));
  co_return co_await SendNotificationsAndReadyForQuery(txn_status);
}

asio::awaitable<bool> PgConnection::Handle(const CopyDataMsg& /*msg*/) {
  session_->OnProtocolError();
  co_return co_await EmitSimpleErrorAndReady(Status::Error(
      SqlState::PROTOCOL_VIOLATION, "unexpected CopyData outside COPY mode"));
}

asio::awaitable<bool> PgConnection::Handle(const CopyDoneMsg& /*msg*/) {
  session_->OnProtocolError();
  co_return co_await EmitSimpleErrorAndReady(Status::Error(
      SqlState::PROTOCOL_VIOLATION, "unexpected CopyDone outside COPY mode"));
}

asio::awaitable<bool> PgConnection::Handle(const CopyFailMsg& /*msg*/) {
  session_->OnProtocolError();
  co_return co_await EmitSimpleErrorAndReady(Status::Error(
      SqlState::PROTOCOL_VIOLATION, "unexpected CopyFail outside COPY mode"));
}

asio::awaitable<bool> PgConnection::Handle(const SimpleQueryMsg& msg) {
  // Single-Hop Simple Query Fusion:
  //   Parse + start statement #1 + (for streaming `SELECT`/`RETURNING`) pull
  //   and wire-encode the first bounded batch inside ONE `CooperativeScheduler`
  //   task. Single-statement OLTP point `SELECT` and DML complete in 1 hop;
  //   multi-batch large `SELECT`s and multi-statement scripts reuse the exact
  //   same `DrainSimpleStatement` flow below.
  wire_detail::PgWireBatchSink first_sink;
  auto first_res = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, TaskTierForSql(msg.query),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return session_->ExecuteSimpleQueryFirstStep(msg.query, first_sink);
      });
  if (co_await TerminateIfFatal(first_res.status())) {
    co_return false;
  }

  if (!first_res.ok()) {
    co_return co_await EmitSimpleErrorAndReady(first_res.status());
  }

  SimpleFirstStepResult first = std::move(first_res).value();
  bool has_more_statements = first.has_more_statements;

  if (first.empty_query) {
    if (!(co_await wire_async::SendEmptyQueryResponse(*stream_)).ok()) {
      co_return false;
    }
    has_more_statements = false;
  } else if (!first.done) {
    SimpleStatementStart stmt1;
    stmt1.is_streaming = first.is_streaming;
    stmt1.copy_start = first.copy_start;
    stmt1.columns = std::move(first.columns);
    stmt1.non_streaming_result = std::move(first.non_streaming_result);

    const SimpleStmtOutcome outcome = co_await DrainSimpleStatement(
        stmt1, first_sink.TakeWireBytes(), first.first_batch,
        /*has_pre_pulled_first_batch=*/true);
    if (outcome == SimpleStmtOutcome::DISCONNECT) {
      co_return false;
    }
    if (outcome == SimpleStmtOutcome::HANDLED_ERROR) {
      co_return true;
    }
  }

  // Continuation loop strictly for multi-statement Simple Query scripts
  // (`has_more_statements == true`), terminating immediately on the last
  // statement with zero trailing empty EOF hop. Uses `bypass_queue_cap = true`
  // because the client's Simple Query message is already admitted in-flight.
  while (has_more_statements) {
    auto start_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
        /*fair_key=*/0, /*bypass_queue_cap=*/true,
        [&]() { return session_->StartNextSimpleStatement(); });
    if (co_await TerminateIfFatal(start_res.status())) {
      co_return false;
    }

    if (!start_res.ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [this]() { session_->AbortSimpleQueryStream(); });
      co_return co_await EmitSimpleErrorAndReady(start_res.status());
    }

    const SimpleStatementStart& start = start_res.value();
    has_more_statements = start.has_more_statements;
    if (start.empty_query) {
      if (!(co_await wire_async::SendEmptyQueryResponse(*stream_)).ok()) {
        co_return false;
      }
      break;
    }
    if (start.done) {
      break;
    }

    const SimpleStmtOutcome outcome = co_await DrainSimpleStatement(
        start, /*first_wire_bytes=*/{}, StreamBatchStatus{},
        /*has_pre_pulled_first_batch=*/false);
    if (outcome == SimpleStmtOutcome::DISCONNECT) {
      co_return false;
    }
    if (outcome == SimpleStmtOutcome::HANDLED_ERROR) {
      co_return true;
    }
  }

  co_return co_await SendNotificationsAndReadyForQuery(
      session_->TransactionStatusChar());
}

asio::awaitable<bool> PgConnection::Handle(const UnknownMsg& msg) {
  const std::string formatted = FormatWireMessageType(msg.type);
  RSQL_LOG(SQL, WARN, "wire_unknown_message", KV("conn_id", conn_id_),
           KV("peer", peer_addr_), KV("type", formatted));

  const Status unsupported = Status::Errorf(
      SqlState::FEATURE_NOT_SUPPORTED,
      "unsupported PostgreSQL frontend message type {}", formatted);
  if (!(co_await wire_async::SendErrorResponse(*stream_, unsupported)).ok()) {
    co_return false;
  }
  co_return co_await SendNotificationsAndReadyForQuery(
      session_->TransactionStatusChar());
}

}  // namespace rocksql
