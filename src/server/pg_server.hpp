#pragma once

// =============================================================================
// server/pg_server.hpp — Asio Coroutine PostgreSQL v3 Wire Protocol TCP Server
// =============================================================================
//
// Listens on a configured `(host, port)` TCP endpoint (supporting `port = 0` for
// OS-assigned ephemeral test ports via `bound_port()`) using standalone Asio
// with C++20 coroutines (`asio::awaitable`) on a dedicated I/O reactor thread
// paired with an `asio::thread_pool` for blocking SQL/RocksDB execution.
//
// Header Isolation:
//   All Asio types live behind the PIMPL `Impl` struct so callers (including
//   `main.cpp` and integration tests) never pay `<asio.hpp>` compile overhead.
//
// Shutdown Lifecycle:
//   `Stop()` posts shutdown to the I/O reactor, closes the acceptor and every
//   active client socket, joins the I/O reactor thread (waiting for all active
//   connection coroutines and their in-flight worker tasks to unwind), and
//   joins the worker pool before returning so `db_` is never accessed after
//   `Stop()`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>

#include "common/status.hpp"

namespace rocksql {

class Database;

class PgServer {
 public:
  // `worker_threads == 0` auto-selects `max(4, hardware_concurrency)`.
  // `max_connections == 0` disables the concurrent connection cap.
  PgServer(Database* db, std::string host, uint16_t port,
           uint32_t worker_threads = 0, uint32_t max_connections = 1024);
  ~PgServer();

  PgServer(const PgServer&) = delete;
  PgServer& operator=(const PgServer&) = delete;
  PgServer(PgServer&&) = delete;
  PgServer& operator=(PgServer&&) = delete;

  // Binds and listens on `(host_, port_)`, launches the worker thread pool,
  // spawns the async accept coroutine, and starts the I/O reactor thread.
  [[nodiscard]] Status Start();

  // Gracefully shuts down the listener, interrupts all active client sockets,
  // drains all connection coroutines and worker-pool tasks, and releases all
  // server resources. Idempotent.
  void Stop();

  // Runs the full PostgreSQL v3 startup + Simple/Extended Query coroutine loop
  // on a caller-owned connected socketpair/fd without opening a TCP listener.
  // Leaves `fd` open for the caller to close upon return.
  void ServeClientFdForTest(int fd, uint32_t backend_pid);

  [[nodiscard]] uint16_t bound_port() const noexcept;
  [[nodiscard]] uint32_t worker_threads() const noexcept;
  [[nodiscard]] uint32_t max_connections() const noexcept;
  [[nodiscard]] bool is_running() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rocksql
