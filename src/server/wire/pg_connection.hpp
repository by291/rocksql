#pragma once

// =============================================================================
// server/wire/pg_connection.hpp — Async C++20 Coroutine PostgreSQL v3 Connection
// =============================================================================
//
// Encapsulates the full PostgreSQL v3 startup handshake and Simple/Extended
// Query message loop for a single connected client as an Asio C++20 coroutine
// (`asio::awaitable<void>`):
//   - Network reads and writes suspend non-blockingly on the Asio I/O reactor.
//   - Blocking SQL / RocksDB / catalog `Session` calls are offloaded to the
//     shared adaptive `WorkerPool` via `co_await`, keeping the I/O reactor
//     responsive while routing active explicit transactions (`IN_TXN` /
//     `FAILED_TXN`) to `Priority::HIGH` so lock holders never starve behind
//     blocked `IDLE` peers.
// =============================================================================

#include <asio/awaitable.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "server/wire/pg_wire.hpp"
#include "server/wire/pg_wire_async.hpp"
#include "server/worker_pool.hpp"

namespace rocksql {

class Database;
class Session;

class PgConnection {
 public:
  // Runs the full PostgreSQL v3 startup handshake (or silent `CancelRequest`
  // dispatch) and message loop on `stream` until `'X'` (Terminate), clean EOF,
  // I/O error, idle-in-transaction timeout (`25P03`), administrator termination
  // (`57P01`), or `stop_requested` becomes true. Offloads blocking `Session`
  // operations onto `worker_pool`.
  static asio::awaitable<void> Serve(
      std::shared_ptr<wire_async::AsyncStream> stream, uint32_t backend_pid,
      uint32_t secret_key, std::string peer_addr, Database* db,
      WorkerPool& worker_pool, const std::atomic<bool>& stop_requested);

 private:
  PgConnection(std::shared_ptr<wire_async::AsyncStream> stream,
               uint32_t conn_id, std::string peer_addr,
               std::unique_ptr<Session> session,
               WorkerPool& worker_pool) noexcept;

  // Classifies the connection's next `Session` call for `WorkerPool`:
  // active/aborted explicit transactions (`IN_TXN` / `FAILED_TXN`) may hold
  // row, schema, or SSI locks and therefore dispatch at `Priority::HIGH`.
  [[nodiscard]] WorkerPool::Priority CurrentTaskPriority() const noexcept;

  // Emits one `ErrorResponse` ('E') and enters Extended Query skip-until-Sync
  // mode; returns false iff writing to the client socket fails.
  [[nodiscard]] asio::awaitable<bool> EmitExtendedError(const Status& err);

  // Emits `TimeZone` sync, `ErrorResponse` ('E'), and `ReadyForQuery` ('Z')
  // for a Simple Query failure; returns false iff writing to the socket fails.
  [[nodiscard]] asio::awaitable<bool> EmitSimpleErrorAndReady(
      const Status& err);

  enum class SimpleStmtOutcome {
    OK,
    HANDLED_ERROR,
    DISCONNECT,
  };

  // Drains a single Simple Query statement (non-streaming result or streaming
  // `RowDescription` + batches) shared identically by statement #1 (with its
  // pre-pulled single-hop batch) and statements #2..N.
  [[nodiscard]] asio::awaitable<SimpleStmtOutcome> DrainSimpleStatement(
      const SimpleStatementStart& stmt, std::string first_wire_bytes,
      StreamBatchStatus first_status, bool has_pre_pulled_first_batch);

  // Emits `ParameterStatus('TimeZone', ...)` ('S') whenever `session_`'s
  // effective `TimeZone` changed (via `SET`, `RESET`, `ROLLBACK`, or savepoint
  // rollback), keeping wire drivers (`psql`/`psycopg`/JDBC) synchronized.
  [[nodiscard]] asio::awaitable<bool> SyncReportedTimeZone();

  // Checks after a `worker_pool_` operation whether `25P03` (idle-in-txn
  // timeout) or `57P01` / `activity_->IsTerminated()` (administrator terminate)
  // occurred. If so, offloads any open transaction abort to `worker_pool_`
  // (`Priority::HIGH`), sends a single `FATAL` `ErrorResponse` ('E') with NO
  // `ReadyForQuery`, sets `disconnect_reason_`, and returns `true` so the
  // caller terminates the connection loop.
  [[nodiscard]] asio::awaitable<bool> TerminateIfFatal(const Status& st);

  // Offloads `session_->AbortForTermination()` onto `worker_pool_` at
  // `Priority::HIGH` (with synchronous fallback only if `WorkerPool::Stop()`
  // has already begun) so `io_thread_` never blocks on lock/spill teardown.
  [[nodiscard]] asio::awaitable<void> AbortForTerminationAsync();

  // Offloads `session_->OnIdleInTransactionTimeout()` onto `worker_pool_` at
  // `Priority::HIGH` so `io_thread_` never blocks on transaction abort.
  [[nodiscard]] asio::awaitable<void> OnIdleInTransactionTimeoutAsync();

  // Returns false iff the connection loop should terminate (EOF, `'X'`, or
  // fatal socket write error).
  [[nodiscard]] asio::awaitable<bool> DispatchMessage(
      const FrontendMessage& msg);

  // Per-message coroutine handlers invoked via `std::visit`:
  [[nodiscard]] asio::awaitable<bool> Handle(const EofMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const TerminateMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const SimpleQueryMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const ParseMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const BindMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const DescribeMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const ExecuteMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const CloseMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const FlushMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const SyncMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const UnknownMsg& msg);

  std::shared_ptr<wire_async::AsyncStream> stream_;
  uint32_t conn_id_ = 0;
  std::string peer_addr_;
  std::unique_ptr<Session> session_;
  WorkerPool& worker_pool_;
  bool in_extended_error_ = false;
  std::string last_reported_timezone_ = "UTC";
  std::string_view disconnect_reason_ = "io_error";
};

}  // namespace rocksql
