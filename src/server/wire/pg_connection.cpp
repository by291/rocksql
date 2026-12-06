// =============================================================================
// server/wire/pg_connection.cpp — Async C++20 Coroutine PostgreSQL v3 Connection
// =============================================================================
//
// Implements `PgConnection::Serve` and the per-message coroutine handlers
// declared in `server/wire/pg_connection.hpp`.
//
// Reactor / Worker Pool Handoff:
//   `RunOnWorkerPool(worker_pool_, priority, fn)` bridges RockSQL's custom
//   `WorkerPool` into Asio C++20 coroutines via `asio::async_initiate` +
//   `asio::post(io_exec, ...)` so CPU- and RocksDB-heavy `Session` operations
//   (plus synchronous `LockManager` waits) never stall the
//   single-threaded network `io_context`. Active explicit transactions
//   (`IN_TXN` / `FAILED_TXN`) dispatch at `Priority::HIGH` so lock holders can
//   always progress even when `max_worker_threads` is saturated by `IDLE`
//   waiters. When `fn()` completes, `asio::post(io_exec, ...)` resumes the
//   connection coroutine back on the `io_context` executor for non-blocking
//   `async_write`.
// =============================================================================

#include "server/wire/pg_connection.hpp"

#include <asio/as_tuple.hpp>
#include <asio/async_result.hpp>
#include <asio/disposition.hpp>
#include <asio/executor_work_guard.hpp>
#include <asio/experimental/awaitable_operators.hpp>
#include <asio/post.hpp>
#include <asio/steady_timer.hpp>
#include <asio/this_coro.hpp>
#include <asio/use_awaitable.hpp>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "common/logging.hpp"
#include "common/session_activity.hpp"
#include "common/scope_exit.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

constexpr auto kAsTuple = asio::as_tuple(asio::use_awaitable);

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

template <typename T>
struct IsResult : std::false_type {};

template <typename T>
struct IsResult<Result<T>> : std::true_type {};

template <typename T>
constexpr bool kIsResultV = IsResult<T>::value;

Status WorkerQueueFullStatus() {
  return Status::Error(
      SqlState::TOO_MANY_CONNECTIONS,
      "server worker queue is full; please retry later");
}

// Offloads synchronous compute/storage work `fn()` onto `pool` at `priority`
// and posts completion back onto the awaiting coroutine's single-threaded Asio
// `io_context` reactor (`io_exec`):
//   1. `asio::async_initiate` + `asio::post(io_exec, ...)`: `pool.TrySubmit()`
//      runs `fn()` on a `WorkerPool` OS thread; posting completion back to
//      `io_exec` guarantees `PgConnection`'s coroutine frame, `AsyncStream`
//      socket writes, and `Session` access stay strictly serialized on the
//      reactor thread.
//   2. `io_work` + `shared_handler`: `asio::make_work_guard(io_exec)` keeps
//      `io_context::run()` alive while `fn()` runs off-thread. Wrapping Asio's
//      move-only handler in `std::shared_ptr` satisfies `std::function<void()>`
//      copyability, and moving it into `asio::post` ensures handler cleanup
//      happens on `io_exec`.
//   3. Backpressure & shutdown handling: when `TrySubmit` returns `QUEUE_FULL`
//      for a `Status` or `Result<T>` operation, we surface a structured
//      `53300 too_many_connections` error back to the client instead of
//      dropping the TCP connection. When `STOPPING` is returned, we raise a
//      runtime error so the connection coroutine unwinds cleanly on shutdown.
template <typename Fn>
auto RunOnWorkerPool(WorkerPool& pool, WorkerPool::Priority priority, Fn fn)
    -> asio::awaitable<std::invoke_result_t<Fn>> {
  using Ret = std::invoke_result_t<Fn>;
  static_assert(!std::is_void_v<Ret>,
                "RunOnWorkerPool expects a non-void return type");
  static_assert(asio::is_disposition_v<std::exception_ptr>,
                "Asio disposition_traits<std::exception_ptr> required");

  const auto io_exec = co_await asio::this_coro::executor;

  std::optional<Ret> result = co_await asio::async_initiate<
      decltype(asio::use_awaitable),
      void(std::exception_ptr, std::optional<Ret>)>(
      [&pool, priority, io_exec, work = std::move(fn)](auto handler) mutable {
        auto io_work = asio::make_work_guard(io_exec);
        auto shared_handler =
            std::make_shared<decltype(handler)>(std::move(handler));
        auto task_work = std::make_shared<Fn>(std::move(work));

        const WorkerPool::SubmitStatus submit_status = pool.TrySubmit(
            priority,
            [io_exec, io_work, shared_handler, task_work]() mutable {
              std::exception_ptr ex;
              std::optional<Ret> value;
              try {
                value.emplace((*task_work)());
              } catch (...) {
                ex = std::current_exception();
              }

              // Drop captured references on the worker thread prior to hopping
              // back to `io_exec`.
              task_work.reset();

              asio::post(
                  io_exec,
                  [io_work = std::move(io_work),
                   shared_handler = std::move(shared_handler),
                   ex = std::move(ex),
                   value = std::move(value)]() mutable {
                    auto h = std::move(shared_handler);
                    (*h)(std::move(ex), std::move(value));
                  });
            });

        if (submit_status == WorkerPool::SubmitStatus::QUEUE_FULL) {
          task_work.reset();

          std::exception_ptr ex;
          std::optional<Ret> value;
          if constexpr (std::is_same_v<Ret, Status> || kIsResultV<Ret>) {
            value.emplace(WorkerQueueFullStatus());
          } else {
            ex = std::make_exception_ptr(
                std::runtime_error("WorkerPool queue is full"));
          }

          asio::post(
              io_exec,
              [io_work = std::move(io_work),
               shared_handler = std::move(shared_handler),
               ex = std::move(ex),
               value = std::move(value)]() mutable {
                auto h = std::move(shared_handler);
                (*h)(std::move(ex), std::move(value));
              });
        } else if (submit_status == WorkerPool::SubmitStatus::STOPPING) {
          // Defensive fallback: if `WorkerPool::Stop()` has already begun, post
          // an error back onto `io_exec` so the coroutine never hangs forever.
          task_work.reset();
          std::exception_ptr ex = std::make_exception_ptr(
              std::runtime_error("WorkerPool is stopped"));

          asio::post(
              io_exec,
              [io_work = std::move(io_work),
               shared_handler = std::move(shared_handler),
               ex = std::move(ex)]() mutable {
                auto h = std::move(shared_handler);
                (*h)(std::move(ex), std::optional<Ret>{});
              });
        }
      },
      asio::use_awaitable);

  co_return std::move(*result);
}

// Offloads a void teardown/abort action onto `pool` at `Priority::HIGH` so
// `io_thread_` never blocks on `LockManager` / RocksDB / spill cleanup.
// Falls back synchronously ONLY if `WorkerPool::Stop()` has already begun
// during server shutdown, guaranteeing zero leaked transactions or locks.
template <typename Fn>
asio::awaitable<void> RunHighCleanupOnWorker(WorkerPool& pool, Fn fn) {
  const auto io_exec = co_await asio::this_coro::executor;

  co_await asio::async_initiate<decltype(asio::use_awaitable), void()>(
      [&pool, io_exec, work = std::move(fn)](auto handler) mutable {
        auto io_work = asio::make_work_guard(io_exec);
        auto shared_handler =
            std::make_shared<decltype(handler)>(std::move(handler));
        auto task_work = std::make_shared<Fn>(std::move(work));

        const WorkerPool::SubmitStatus submit_status = pool.TrySubmit(
            WorkerPool::Priority::HIGH,
            [io_exec, io_work, shared_handler, task_work]() mutable {
              try {
                (*task_work)();
              } catch (...) {
              }
              task_work.reset();

              asio::post(
                  io_exec,
                  [io_work = std::move(io_work),
                   shared_handler = std::move(shared_handler)]() mutable {
                    auto h = std::move(shared_handler);
                    (*h)();
                  });
            });

        if (submit_status != WorkerPool::SubmitStatus::ACCEPTED) {
          // `Priority::HIGH` bypasses queue caps, so rejection only happens
          // once `WorkerPool::Stop()` has begun draining during shutdown.
          try {
            (*task_work)();
          } catch (...) {
          }
          task_work.reset();

          asio::post(
              io_exec,
              [io_work = std::move(io_work),
               shared_handler = std::move(shared_handler)]() mutable {
                auto h = std::move(shared_handler);
                (*h)();
              });
        }
      },
      asio::use_awaitable);
}

}  // namespace

PgConnection::PgConnection(std::shared_ptr<wire_async::AsyncStream> stream,
                           uint32_t conn_id, std::string peer_addr,
                           std::unique_ptr<Session> session,
                           WorkerPool& worker_pool) noexcept
    : stream_(std::move(stream)),
      conn_id_(conn_id),
      peer_addr_(std::move(peer_addr)),
      session_(std::move(session)),
      worker_pool_(worker_pool) {}

WorkerPool::Priority PgConnection::CurrentTaskPriority() const noexcept {
  // Sessions in `IN_TXN` or `FAILED_TXN` may already hold row locks, shared/
  // exclusive schema locks, or SSI RW-conflict state; dispatching them as
  // `HIGH` keeps lock holders moving even if `IDLE` peers saturate `max_threads`.
  return (session_ && session_->txn_state() != Session::TxnState::IDLE)
             ? WorkerPool::Priority::HIGH
             : WorkerPool::Priority::NORMAL;
}

asio::awaitable<void> PgConnection::Serve(
    std::shared_ptr<wire_async::AsyncStream> stream, uint32_t backend_pid,
    uint32_t secret_key, std::string peer_addr, Database* db,
    WorkerPool& worker_pool, const std::atomic<bool>& stop_requested) {
  if (db == nullptr || !stream) {
    co_return;
  }

  using namespace asio::experimental::awaitable_operators;

  const auto connected_at = std::chrono::steady_clock::now();

  try {
    // 1. Startup handshake (SSLRequest/GSSENCRequest + StartupMessage, or a
    //    standalone 16-byte CancelRequest).
    auto startup_res = co_await wire_async::ReadStartupOrCancel(*stream);
    if (!startup_res.ok()) {
      spdlog::warn(
          "client_startup_failed conn_id={} peer={} sqlstate={} msg=\"{}\"",
          backend_pid, peer_addr,
          SqlStateCode(startup_res.status().sql_state()),
          startup_res.status().message());
      if (startup_res.status().sql_state() == SqlState::FEATURE_NOT_SUPPORTED) {
        (void)co_await wire_async::SendErrorResponse(*stream,
                                                     startup_res.status());
      }
      co_return;
    }

    if (std::holds_alternative<CancelRequestPacket>(startup_res.value())) {
      // PostgreSQL v3 specification for CancelRequest: authenticate `(pid,
      // secret_key)` silently, interrupt any active query on that backend, and
      // close the cancel connection immediately with ZERO bytes written.
      const auto& cancel = std::get<CancelRequestPacket>(startup_res.value());
      const bool matched =
          (db->session_registry() != nullptr)
              ? db->session_registry()->CancelBySecret(cancel.backend_pid,
                                                       cancel.secret_key)
              : false;
      spdlog::info(
          "cancel_request conn_id={} peer={} target_pid={} matched={}",
          backend_pid, peer_addr, cancel.backend_pid, matched);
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
    auto session = db->CreateSession(SessionInitInfo{
        backend_pid, secret_key, user, database, app_name, peer_addr,
        startup_tz});

    const std::string active_tz = session->effective_timezone_name();
    if (Status st = co_await wire_async::SendStartupOk(*stream, backend_pid,
                                                       secret_key, active_tz);
        !st.ok()) {
      spdlog::warn(
          "client_startup_write_failed conn_id={} peer={} sqlstate={} "
          "msg=\"{}\"",
          backend_pid, peer_addr, SqlStateCode(st.sql_state()), st.message());
      co_return;
    }

    spdlog::info(
        "client_connected conn_id={} peer={} user=\"{}\" database=\"{}\"",
        backend_pid, peer_addr, FormatSqlForLog(user, 64),
        FormatSqlForLog(database, 64));

    // 2. Per-connection SQL session loop until 'X', EOF, I/O error,
    //    `idle_in_transaction_session_timeout` (`25P03`), `pg_terminate_backend`
    //    (`57P01`), or `PgServer::Stop()`.
    PgConnection conn(std::move(stream), backend_pid, std::move(peer_addr),
                      std::move(session), worker_pool);
    conn.last_reported_timezone_ = active_tz;

    const auto exec = co_await asio::this_coro::executor;
    auto wake_timer = std::make_shared<asio::steady_timer>(exec);

    // Post `wake_timer->cancel()` AND `stream->cancel()` onto the connection's
    // `io_context` executor so external `pg_terminate_backend(pid)` wakes both
    // an idle read loop and any stalled TCP `async_write` backpressure wait
    // immediately without waiting for the peer to drain its receive buffer.
    if (conn.session_->activity()) {
      std::weak_ptr<wire_async::AsyncStream> weak_stream = conn.stream_;
      conn.session_->activity()->SetTerminateCallback(
          [exec, wake_timer, weak_stream]() {
            asio::post(exec, [wake_timer, weak_stream]() noexcept {
              try {
                wake_timer->cancel();
              } catch (...) {
              }
              if (auto s = weak_stream.lock()) {
                asio::error_code ec;
                s->cancel(ec);
              }
            });
          });
    }

    // Clear the terminate callback BEFORE destroying `conn.session_` so no
    // concurrent `TerminateByPid()` can invoke a stale wakeup hook or retain
    // `wake_timer` past teardown. On normal exit we offload `session_.reset()`
    // onto `worker_pool` (`Priority::HIGH`) so `io_thread_` never blocks on
    // RocksDB / `LockManager` / spill teardown; `cleanup_session` stays as a
    // fallback backstop if an exception unwinds the coroutine early.
    {
      ScopeExit cleanup_session([&conn]() noexcept {
        if (conn.session_ && conn.session_->activity()) {
          conn.session_->activity()->ClearTerminateCallback();
        }
        conn.session_.reset();
      });

      while (!stop_requested.load(std::memory_order_acquire)) {
        if (conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.AbortForTerminationAsync();
          (void)co_await wire_async::SendFatalErrorResponse(
              *conn.stream_,
              Status::Error(
                  SqlState::ADMIN_SHUTDOWN,
                  "terminating connection due to administrator command"));
          conn.disconnect_reason_ = "terminated";
          break;
        }

        const uint64_t idle_timeout_ms =
            (conn.session_->txn_state() != Session::TxnState::IDLE)
                ? conn.session_->idle_in_txn_timeout_ms()
                : 0;

        if (idle_timeout_ms > 0) {
          const uint64_t clamped_ms =
              std::min(idle_timeout_ms, kMaxPgTimeoutMs);
          wake_timer->expires_after(std::chrono::milliseconds(clamped_ms));
        } else {
          wake_timer->expires_at(asio::steady_timer::time_point::max());
        }

        // Race the next frontend read against `wake_timer` using Asio's
        // `operator||`. Both awaitables return `as_tuple` values without
        // throwing, so whichever settles first cancels its sibling via
        // `parallel_group` before returning the winning variant index.
        auto race_res = co_await (wire_async::ReadMessage(*conn.stream_) ||
                                  wake_timer->async_wait(kAsTuple));

        if (race_res.index() == 1) {
          const asio::error_code timer_ec = std::get<0>(std::get<1>(race_res));

          if (stop_requested.load(std::memory_order_acquire)) {
            conn.disconnect_reason_ = "shutdown";
            break;
          }

          if (conn.session_->activity() &&
              conn.session_->activity()->IsTerminated()) {
            co_await conn.AbortForTerminationAsync();
            (void)co_await wire_async::SendFatalErrorResponse(
                *conn.stream_,
                Status::Error(
                    SqlState::ADMIN_SHUTDOWN,
                    "terminating connection due to administrator command"));
            conn.disconnect_reason_ = "terminated";
            break;
          }

          if (idle_timeout_ms > 0 && !timer_ec) {
            // Idle-in-transaction deadline elapsed: offload abort of the
            // explicit txn onto `worker_pool` (releasing MVCC watermarks &
            // `LockManager` MDL/row locks), emit `FATAL 25P03` with NO
            // `ReadyForQuery`, and close the socket.
            co_await conn.OnIdleInTransactionTimeoutAsync();
            (void)co_await wire_async::SendFatalErrorResponse(
                *conn.stream_,
                Status::Error(
                    SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
                    "terminating connection due to idle-in-transaction "
                    "timeout"));
            conn.disconnect_reason_ = "idle_in_transaction_timeout";
            break;
          }

          // Spurious timer cancel (neither stopped, terminated, nor expired).
          continue;
        }

        auto msg_res = std::move(std::get<0>(race_res));
        if (!msg_res.ok()) {
          if (msg_res.status().sql_state() == SqlState::PROTOCOL_VIOLATION) {
            spdlog::warn(
                "wire_protocol_error conn_id={} peer={} sqlstate={} msg=\"{}\"",
                conn.conn_id_, conn.peer_addr_,
                SqlStateCode(msg_res.status().sql_state()),
                msg_res.status().message());
            conn.session_->OnProtocolError();
            if (!conn.in_extended_error_) {
              if (!co_await conn.EmitExtendedError(msg_res.status())) {
                conn.disconnect_reason_ = "io_error";
                break;
              }
            }
            continue;
          }

          conn.disconnect_reason_ =
              stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                             : "io_error";
          break;
        }

        const FrontendMessage& msg = msg_res.value();
        if (!std::holds_alternative<EofMsg>(msg) &&
            !std::holds_alternative<TerminateMsg>(msg) &&
            conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.AbortForTerminationAsync();
          (void)co_await wire_async::SendFatalErrorResponse(
              *conn.stream_,
              Status::Error(
                  SqlState::ADMIN_SHUTDOWN,
                  "terminating connection due to administrator command"));
          conn.disconnect_reason_ = "terminated";
          break;
        }

        if (!co_await conn.DispatchMessage(msg)) {
          break;
        }
      }

      // Offload session destruction (rollback of any open transaction, spill
      // unlink, MDL/row lock release, and SessionRegistry unregister) onto a
      // HIGH-priority worker so `io_thread_` stays strictly non-blocking.
      if (conn.session_) {
        if (conn.session_->activity()) {
          conn.session_->activity()->ClearTerminateCallback();
        }
        std::unique_ptr<Session> dying_session = std::move(conn.session_);
        co_await RunHighCleanupOnWorker(
            worker_pool, [&dying_session]() { dying_session.reset(); });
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
    spdlog::info(
        "client_disconnected conn_id={} peer={} reason={} duration_ms={:.2f}",
        conn.conn_id_, conn.peer_addr_, conn.disconnect_reason_, duration_ms);
  } catch (const std::exception& ex) {
    spdlog::error("client_coroutine_error conn_id={} msg=\"{}\"", backend_pid,
                  ex.what());
  }
}

asio::awaitable<bool> PgConnection::EmitExtendedError(const Status& err) {
  in_extended_error_ = true;
  if (!co_await SyncReportedTimeZone()) {
    co_return false;
  }
  co_return (co_await wire_async::SendErrorResponse(*stream_, err)).ok();
}

asio::awaitable<bool> PgConnection::EmitSimpleErrorAndReady(
    const Status& err) {
  if (!co_await SyncReportedTimeZone()) {
    co_return false;
  }
  if (!(co_await wire_async::SendErrorResponse(*stream_, err)).ok()) {
    co_return false;
  }
  co_return (co_await wire_async::SendReadyForQuery(
                 *stream_, session_->TransactionStatusChar()))
      .ok();
}

asio::awaitable<PgConnection::SimpleStmtOutcome>
PgConnection::DrainSimpleStatement(const SimpleStatementStart& stmt,
                                   std::string first_wire_bytes,
                                   StreamBatchStatus first_status,
                                   bool has_pre_pulled_first_batch) {
  auto abort_simple_on_io_error = [this]() -> asio::awaitable<void> {
    co_await RunHighCleanupOnWorker(
        worker_pool_, [this]() { session_->AbortSimpleQueryStream(); });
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
  }

  while (true) {
    wire_detail::PgWireBatchSink batch_sink;
    // Dispatch continuation batches at `Priority::HIGH` so an in-flight stream
    // already holding autocommit MDL locks and an MVCC snapshot is never shed
    // mid-stream by `NORMAL` queue backpressure.
    auto batch_res = co_await RunOnWorkerPool(
        worker_pool_, WorkerPool::Priority::HIGH,
        [&]() { return session_->FetchNextSimpleBatch(batch_sink); });
    if (co_await TerminateIfFatal(batch_res.status())) {
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    if (!batch_res.ok()) {
      co_await abort_simple_on_io_error();
      const bool write_ok = co_await EmitSimpleErrorAndReady(batch_res.status());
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
  }
}

asio::awaitable<void> PgConnection::AbortForTerminationAsync() {
  if (!session_) {
    co_return;
  }
  co_await RunHighCleanupOnWorker(
      worker_pool_, [this]() { session_->AbortForTermination(); });
}

asio::awaitable<void> PgConnection::OnIdleInTransactionTimeoutAsync() {
  if (!session_) {
    co_return;
  }
  co_await RunHighCleanupOnWorker(
      worker_pool_, [this]() { session_->OnIdleInTransactionTimeout(); });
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
    // any held explicit transaction/lock onto `worker_pool_` immediately — even
    // when self-termination (`SELECT pg_terminate_backend(pg_backend_pid())`)
    // ran inside the query.
    co_await AbortForTerminationAsync();
    (void)co_await wire_async::SendFatalErrorResponse(
        *stream_,
        Status::Error(SqlState::ADMIN_SHUTDOWN,
                      "terminating connection due to administrator command"));
    disconnect_reason_ = "terminated";
    co_return true;
  }

  co_return false;
}

asio::awaitable<bool> PgConnection::DispatchMessage(
    const FrontendMessage& msg) {
  // Always exit cleanly on EOF or Terminate, even in Extended Query error mode.
  if (std::holds_alternative<EofMsg>(msg)) {
    disconnect_reason_ = "eof";
    co_return false;
  }
  if (std::holds_alternative<TerminateMsg>(msg)) {
    disconnect_reason_ = "terminate";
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
  if (spdlog::should_log(spdlog::level::trace)) {
    spdlog::trace("wire_parse conn_id={} stmt=\"{}\" params={} sql=\"{}\"",
                  conn_id_, msg.stmt_name, msg.param_oids.size(),
                  FormatSqlForLog(msg.query));
  }

  Status st = co_await RunOnWorkerPool(
      worker_pool_, CurrentTaskPriority(), [&]() {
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

asio::awaitable<bool> PgConnection::Handle(const BindMsg& msg) {
  spdlog::trace("wire_bind conn_id={} portal=\"{}\" stmt=\"{}\" params={}",
                conn_id_, msg.portal_name, msg.stmt_name,
                msg.param_values.size());

  Status st = co_await RunOnWorkerPool(
      worker_pool_, CurrentTaskPriority(), [&]() {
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
  spdlog::trace("wire_describe conn_id={} target={} name=\"{}\"", conn_id_,
                msg.target, msg.name);

  auto desc_res = co_await RunOnWorkerPool(
      worker_pool_, CurrentTaskPriority(), [&]() {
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
  if (msg.target == 'S' &&
      !(co_await wire_async::SendParameterDescription(*stream_,
                                                      desc.param_types))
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
  spdlog::trace("wire_execute conn_id={} portal=\"{}\" max_rows={}", conn_id_,
                msg.portal_name, msg.max_rows);

  uint64_t rows_fetched = 0;
  bool is_first_batch = true;

  // Stream bounded wire-encoded batches from `WorkerPool` -> Asio `async_write`
  // so large `Execute(max_rows=0)` or large `max_rows` fetches apply genuine
  // TCP backpressure without materializing full result sets in server RAM.
  while (true) {
    wire_detail::PgWireBatchSink sink;
    const bool batch_is_first = is_first_batch;
    // Dispatch continuation batches (`!batch_is_first`) at `Priority::HIGH` so
    // an already-started streaming `Execute` holding MDL/MVCC snapshots and
    // armed statement activity is never shed mid-stream by `NORMAL` queue caps.
    const WorkerPool::Priority prio =
        batch_is_first ? CurrentTaskPriority() : WorkerPool::Priority::HIGH;
    auto batch_res = co_await RunOnWorkerPool(
        worker_pool_, prio, [&]() {
          return session_->ExecutePortalBatch(msg.portal_name, msg.max_rows,
                                              batch_is_first, &rows_fetched,
                                              sink);
        });
    is_first_batch = false;

    if (co_await TerminateIfFatal(batch_res.status())) {
      co_return false;
    }
    if (!batch_res.ok()) {
      if (!batch_is_first ||
          batch_res.status().sql_state() == SqlState::TOO_MANY_CONNECTIONS) {
        co_await RunHighCleanupOnWorker(worker_pool_, [&]() {
          session_->AbortActivePortalExecute(msg.portal_name);
        });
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
        // `Priority::HIGH` so backpressure can never block resource cleanup.
        co_await RunHighCleanupOnWorker(worker_pool_, [&]() {
          session_->AbortActivePortalExecute(msg.portal_name);
        });
        co_return false;
      }
    }

    if (status.finished) {
      co_return true;
    }
  }
}

asio::awaitable<bool> PgConnection::Handle(const CloseMsg& msg) {
  spdlog::trace("wire_close conn_id={} target={} name=\"{}\"", conn_id_,
                msg.target, msg.name);

  Status st = co_await RunOnWorkerPool(
      worker_pool_, CurrentTaskPriority(), [&]() {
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
  // All prior responses are already flushed eagerly to `*stream_`.
  co_return true;
}

asio::awaitable<bool> PgConnection::Handle(const SyncMsg& /*msg*/) {
  session_->Sync();
  const char txn_status = session_->TransactionStatusChar();
  spdlog::trace("wire_sync conn_id={} txn_state={}", conn_id_, txn_status);
  co_return (co_await wire_async::SendReadyForQuery(*stream_, txn_status)).ok();
}

asio::awaitable<bool> PgConnection::Handle(const SimpleQueryMsg& msg) {
  // Phase 6.2 H6.2 — Single-Hop Simple Query Fusion:
  //   Parse + start statement #1 + (for streaming `SELECT`/`RETURNING`) pull
  //   and wire-encode the first bounded batch inside ONE `WorkerPool` task.
  //   Single-statement OLTP point `SELECT` and DML complete in 1 hop; multi-
  //   batch large `SELECT`s and multi-statement scripts reuse the exact same
  //   `DrainSimpleStatement` flow below.
  wire_detail::PgWireBatchSink first_sink;
  auto first_res = co_await RunOnWorkerPool(
      worker_pool_, CurrentTaskPriority(), [&]() {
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
  // statement with zero trailing empty EOF hop.
  while (has_more_statements) {
    auto start_res = co_await RunOnWorkerPool(
        worker_pool_, WorkerPool::Priority::HIGH,
        [&]() { return session_->StartNextSimpleStatement(); });
    if (co_await TerminateIfFatal(start_res.status())) {
      co_return false;
    }

    if (!start_res.ok()) {
      co_await RunHighCleanupOnWorker(
          worker_pool_, [this]() { session_->AbortSimpleQueryStream(); });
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

  co_return (co_await wire_async::SendReadyForQuery(
                 *stream_, session_->TransactionStatusChar()))
      .ok();
}

asio::awaitable<bool> PgConnection::Handle(const UnknownMsg& msg) {
  const std::string formatted = FormatWireMessageType(msg.type);
  spdlog::warn("wire_unknown_message conn_id={} peer={} type={}", conn_id_,
               peer_addr_, formatted);

  const Status unsupported = Status::Errorf(
      SqlState::FEATURE_NOT_SUPPORTED,
      "unsupported PostgreSQL frontend message type {}", formatted);
  if (!(co_await wire_async::SendErrorResponse(*stream_, unsupported)).ok()) {
    co_return false;
  }
  co_return (co_await wire_async::SendReadyForQuery(
                 *stream_, session_->TransactionStatusChar()))
      .ok();
}

}  // namespace rocksql
