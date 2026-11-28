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

#include <asio/co_spawn.hpp>
#include <asio/use_awaitable.hpp>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "common/logging.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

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
    std::string peer_addr, Database* db, asio::thread_pool& worker_pool,
    const std::atomic<bool>& stop_requested) {
  if (db == nullptr || !stream) {
    co_return;
  }

  const auto connected_at = std::chrono::steady_clock::now();

  try {
    // 1. Startup handshake (SSLRequest/GSSENCRequest + StartupMessage).
    auto startup_res = co_await wire_async::ReadStartup(*stream);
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

    const StartupPacket& startup = startup_res.value();
    if (Status st = co_await wire_async::SendStartupOk(*stream, backend_pid);
        !st.ok()) {
      spdlog::warn(
          "client_startup_write_failed conn_id={} peer={} sqlstate={} "
          "msg=\"{}\"",
          backend_pid, peer_addr, SqlStateCode(st.sql_state()), st.message());
      co_return;
    }

    spdlog::info(
        "client_connected conn_id={} peer={} user=\"{}\" database=\"{}\"",
        backend_pid, peer_addr, FormatSqlForLog(startup.user, 64),
        FormatSqlForLog(startup.database, 64));

    // 2. Per-connection SQL session loop until 'X', EOF, I/O error, or Stop().
    PgConnection conn(std::move(stream), backend_pid, std::move(peer_addr),
                      db->CreateSession(backend_pid), worker_pool);

    while (!stop_requested.load(std::memory_order_acquire)) {
      auto msg_res = co_await wire_async::ReadMessage(*conn.stream_);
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

      if (!co_await conn.DispatchMessage(msg_res.value())) {
        break;
      }
    }

    if (stop_requested.load(std::memory_order_acquire) &&
        conn.disconnect_reason_ == "io_error") {
      conn.disconnect_reason_ = "shutdown";
    }

    // Explicitly abort/release any active transaction before logging teardown.
    conn.session_.reset();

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
