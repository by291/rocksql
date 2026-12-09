#pragma once

// =============================================================================
// server/wire/pg_server.hpp — Asio Coroutine PostgreSQL v3 Wire Protocol TCP Server
// =============================================================================
//
// Listens on a configured `(host, port)` TCP endpoint (supporting `port = 0` for
// OS-assigned ephemeral test ports via `bound_port()`) using standalone Asio
// with C++20 coroutines (`asio::awaitable`) on a dedicated I/O reactor thread.
//
// Single-Pool Runtime Sharing:
//   `PgServer` NEVER creates a second thread pool — it borrows `Database`'s
//   single unified `CooperativeScheduler` (`db_->resource_scheduler()->scheduler()`).
//   If explicit non-zero `worker_threads` or `max_worker_threads` overrides are
//   passed, `Start()` resolves the updated `ConcurrencyPolicy` and calls
//   `ReconfigureLimits(...)` before `EnsureStarted()`.
//
// Header Isolation:
//   All Asio types live behind the PIMPL `Impl` struct so callers (including
//   `main.cpp` and integration tests) never pay `<asio.hpp>` compile overhead.
//   `common/cooperative_scheduler.hpp` has zero Asio dependencies, allowing
//   `PgServer` to expose `CooperativeSchedulerStats` cleanly.
//
// Shutdown Lifecycle:
//   `Stop()` cancels all active sessions, posts shutdown to the I/O reactor to
//   close the acceptor and every active client socket, joins the I/O reactor
//   thread (waiting for all active connection coroutines to unwind), and waits
//   for any in-flight wire tasks dispatched onto `CooperativeScheduler` to exit
//   `asio::post(...)` before destroying `io_ctx_`. `Stop()` NEVER stops
//   `Database`'s shared `CooperativeScheduler` so callers may continue using
//   `Database` or restart `PgServer` seamlessly.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>

#include "common/cooperative_scheduler.hpp"
#include "common/status.hpp"

namespace rocksql {

class Database;

// Aggregate asynchronous wire I/O and scheduler-hop counters across all
// connections served by a `PgServer` instance.
struct WireIoStats {
  uint64_t read_syscalls = 0;
  uint64_t write_syscalls = 0;
  uint64_t scheduler_hops = 0;
  uint64_t fused_pipeline_hops = 0;
};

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

  // Binds and listens on `(host_, port_)`, applies any explicit concurrency
  // overrides to `Database`'s shared `CooperativeScheduler`, ensures core
  // workers are started, spawns the async accept coroutine, and starts the
  // I/O reactor thread.
  [[nodiscard]] Status Start();

  // Gracefully shuts down the listener, interrupts all active client sockets,
  // joins `io_thread_`, and drains all in-flight wire tasks without stopping
  // `Database`'s shared `CooperativeScheduler`. Idempotent.
  void Stop();

  // Runs the full PostgreSQL v3 startup + Simple/Extended Query coroutine loop
  // on a caller-owned connected socketpair/fd using `Database`'s shared
  // `CooperativeScheduler` without opening a TCP listener. Leaves `fd` open
  // for the caller to close upon return.
  void ServeClientFdForTest(int fd, uint32_t backend_pid);

  [[nodiscard]] uint16_t bound_port() const noexcept;
  [[nodiscard]] uint32_t worker_threads() const noexcept;
  [[nodiscard]] uint32_t max_worker_threads() const noexcept;
  [[nodiscard]] uint32_t max_connections() const noexcept;
  [[nodiscard]] bool is_running() const noexcept;
  [[nodiscard]] CooperativeSchedulerStats GetSchedulerStats() const noexcept;
  [[nodiscard]] WireIoStats GetWireIoStats() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rocksql
