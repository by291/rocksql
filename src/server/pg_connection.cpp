// =============================================================================
// server/pg_connection.cpp — Async C++20 Coroutine PostgreSQL v3 Connection
// =============================================================================
//
// Implements `PgConnection::Serve` and the per-message coroutine handlers
// declared in `server/pg_connection.hpp`.
//
// Reactor / Worker Pool Handoff:
//   `RunOnWorkerPool(worker_pool_, fn)` hops execution onto `worker_pool_` via
//   `asio::co_spawn(pool, ..., asio::use_awaitable)` so CPU- and RocksDB-heavy
//   `Session` operations never stall the single-threaded network `io_context`.
//   When `fn()` completes, Asio automatically resumes the connection coroutine
//   back on the `io_context` executor for non-blocking `async_write`.
// =============================================================================

#include "server/pg_connection.hpp"

#include <asio/as_tuple.hpp>
#include <asio/co_spawn.hpp>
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
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "common/logging.hpp"
#include "common/session_activity.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

constexpr auto kAsTuple = asio::as_tuple(asio::use_awaitable);

template <typename Fn>
class ScopeExit {
 public:
  explicit ScopeExit(Fn fn) noexcept : fn_(std::move(fn)) {}
  ~ScopeExit() { fn_(); }

  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;

 private:
  Fn fn_;
};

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

// Offloads synchronous compute/storage work `fn()` onto `pool` and resumes the
// awaiting coroutine back on its own (`io_context`) executor with the result.
// Takes `fn` by value (avoiding lazy-coroutine dangling-reference hazards) and
// stores the return value in `std::optional<Ret>` on the suspended caller
// frame so non-default-constructible types like `Result<T>` work seamlessly.
template <typename Fn>
auto RunOnWorkerPool(asio::thread_pool& pool, Fn fn)
    -> asio::awaitable<std::invoke_result_t<Fn>> {
  using Ret = std::invoke_result_t<Fn>;
  std::optional<Ret> result;
  co_await asio::co_spawn(
      pool,
      [work = std::move(fn),
       &result]() mutable -> asio::awaitable<void> {
        result.emplace(work());
        co_return;
      },
      asio::use_awaitable);
  co_return std::move(*result);
}

}  // namespace

PgConnection::PgConnection(std::shared_ptr<wire_async::AsyncStream> stream,
                           uint32_t conn_id, std::string peer_addr,
                           std::unique_ptr<Session> session,
                           asio::thread_pool& worker_pool) noexcept
    : stream_(std::move(stream)),
      conn_id_(conn_id),
      peer_addr_(std::move(peer_addr)),
      session_(std::move(session)),
      worker_pool_(worker_pool) {}

asio::awaitable<void> PgConnection::Serve(
    std::shared_ptr<wire_async::AsyncStream> stream, uint32_t backend_pid,
    uint32_t secret_key, std::string peer_addr, Database* db,
    asio::thread_pool& worker_pool, const std::atomic<bool>& stop_requested) {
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
    const std::string user =
        startup.user.empty() ? std::string("rocksql") : startup.user;
    const std::string database =
        startup.database.empty() ? std::string("rocksql") : startup.database;

    // Register `Session` in `SessionRegistry` BEFORE sending `BackendKeyData`
    // + `ReadyForQuery` so an immediate post-handshake `CancelRequest` or
    // `pg_stat_activity` query on another connection never races registration.
    auto session = db->CreateSession(SessionInitInfo{
        backend_pid, secret_key, user, database, app_name, peer_addr});

    if (Status st = co_await wire_async::SendStartupOk(*stream, backend_pid,
                                                       secret_key);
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

    const auto exec = co_await asio::this_coro::executor;
    auto wake_timer = std::make_shared<asio::steady_timer>(exec);

    // Post `wake_timer->cancel()` onto the connection's `io_context` executor
    // so external `pg_terminate_backend(pid)` wakes an idle TCP coroutine
    // immediately without waiting for the next client packet.
    if (conn.session_->activity()) {
      conn.session_->activity()->SetTerminateCallback([exec, wake_timer]() {
        asio::post(exec, [wake_timer]() noexcept {
          try {
            wake_timer->cancel();
          } catch (...) {
          }
        });
      });
    }

    // Clear the terminate callback BEFORE resetting `conn.session_` so no
    // concurrent `TerminateByPid()` can invoke a stale wakeup hook or retain
    // `wake_timer` past teardown, and any active txn/lock always unwinds cleanly.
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
          conn.session_->AbortForTermination();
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
            conn.session_->AbortForTermination();
            (void)co_await wire_async::SendFatalErrorResponse(
                *conn.stream_,
                Status::Error(
                    SqlState::ADMIN_SHUTDOWN,
                    "terminating connection due to administrator command"));
            conn.disconnect_reason_ = "terminated";
            break;
          }

          if (idle_timeout_ms > 0 && !timer_ec) {
            // Idle-in-transaction deadline elapsed: abort the explicit txn
            // immediately (releasing MVCC watermarks & `schema_lock_`), emit
            // `FATAL 25P03` with NO `ReadyForQuery`, and close the socket.
            conn.session_->OnIdleInTransactionTimeout();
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
          conn.session_->AbortForTermination();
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
  co_return (co_await wire_async::SendErrorResponse(*stream_, err)).ok();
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
    // Emit `FATAL 57P01` with NO `ReadyForQuery` ('Z') and release any held
    // explicit transaction/lock immediately — even when self-termination
    // (`SELECT pg_terminate_backend(pg_backend_pid())`) ran inside the query.
    session_->AbortForTermination();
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

  Status st = co_await RunOnWorkerPool(worker_pool_, [&]() {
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

  Status st = co_await RunOnWorkerPool(worker_pool_, [&]() {
    return session_->Bind(msg.portal_name, msg.stmt_name, msg.param_formats,
                          msg.param_values, msg.result_formats);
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

  auto desc_res = co_await RunOnWorkerPool(worker_pool_, [&]() {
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

  auto exec_res = co_await RunOnWorkerPool(worker_pool_, [&]() {
    return session_->ExecutePortal(msg.portal_name, msg.max_rows);
  });
  if (co_await TerminateIfFatal(exec_res.status())) {
    co_return false;
  }
  if (!exec_res.ok()) {
    co_return co_await EmitExtendedError(exec_res.status());
  }
  co_return (
      co_await wire_async::SendPortalExecuteResult(*stream_, exec_res.value()))
      .ok();
}

asio::awaitable<bool> PgConnection::Handle(const CloseMsg& msg) {
  spdlog::trace("wire_close conn_id={} target={} name=\"{}\"", conn_id_,
                msg.target, msg.name);

  Status st = co_await RunOnWorkerPool(worker_pool_, [&]() {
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
  auto exec_res = co_await RunOnWorkerPool(
      worker_pool_, [&]() { return session_->Execute(msg.query); });
  if (co_await TerminateIfFatal(exec_res.status())) {
    co_return false;
  }

  const char txn_status = session_->TransactionStatusChar();

  if (!exec_res.ok()) {
    // Keep the TCP session open after SQL errors so subsequent queries work
    // (including `ROLLBACK` / `COMMIT` when `ReadyForQuery` is `'E'`).
    if (!(co_await wire_async::SendErrorResponse(*stream_, exec_res.status()))
             .ok()) {
      co_return false;
    }
    co_return (co_await wire_async::SendReadyForQuery(*stream_, txn_status))
        .ok();
  }

  const std::vector<QueryResult>& results = exec_res.value();
  if (results.empty()) {
    if (!(co_await wire_async::SendEmptyQueryResponse(*stream_)).ok()) {
      co_return false;
    }
    co_return (co_await wire_async::SendReadyForQuery(*stream_, txn_status))
        .ok();
  }

  for (const QueryResult& res : results) {
    if (!(co_await wire_async::SendQueryResult(*stream_, res)).ok()) {
      co_return false;
    }
  }

  co_return (co_await wire_async::SendReadyForQuery(*stream_, txn_status)).ok();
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
