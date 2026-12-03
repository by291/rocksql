#pragma once

// =============================================================================
// server/wire/pg_server.hpp — Asio Coroutine PostgreSQL v3 Wire Protocol TCP Server
// =============================================================================
//
// Listens on a configured `(host, port)` TCP endpoint (supporting `port = 0` for
// OS-assigned ephemeral test ports via `bound_port()`) using standalone Asio
// with C++20 coroutines (`asio::awaitable`) on a dedicated I/O reactor thread
// paired with a blocking-aware adaptive `WorkerPool` for SQL/RocksDB execution.
//
// Header Isolation:
//   All Asio types live behind the PIMPL `Impl` struct so callers (including
//   `main.cpp` and integration tests) never pay `<asio.hpp>` compile overhead.
//   `server/wire/worker_pool.hpp` has zero Asio dependencies, allowing `PgServer`
//   to expose `WorkerPoolStats` without leaking Asio into callers.
//
// Shutdown Lifecycle:
//   `Stop()` cancels all active sessions, posts shutdown to the I/O reactor to
//   close the acceptor and every active client socket, joins the I/O reactor
//   thread (waiting for all active connection coroutines and their in-flight
//   worker posts to unwind), and then calls `WorkerPool::Stop()` before
//   returning so `db_` and `io_ctx_` are never accessed after `Stop()`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>

#include "common/status.hpp"
#include "server/wire/worker_pool.hpp"

namespace rocksql {

class Database;

class PgServer {
 public:
  // `worker_threads == 0` auto-selects `max(4, hardware_concurrency)`.
  // `max_connections == 0` disables the concurrent connection cap.
  // `max_worker_threads == 0` auto-selects `max(worker_threads * 8, 64)`
  // (clamped to `>= worker_threads`).
  PgServer(Database* db, std::string host, uint16_t port,
           uint32_t worker_threads = 0, uint32_t max_connections = 1024,
           uint32_t max_worker_threads = 0);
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
  [[nodiscard]] uint32_t max_worker_threads() const noexcept;
  [[nodiscard]] uint32_t max_connections() const noexcept;
  [[nodiscard]] bool is_running() const noexcept;
  [[nodiscard]] WorkerPoolStats GetWorkerPoolStats() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rocksql
