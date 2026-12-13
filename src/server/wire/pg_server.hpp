#pragma once

// =============================================================================
// server/wire/pg_server.hpp — Asio Coroutine PostgreSQL v3 Wire Protocol Server
// =============================================================================
//
// Listens on a configured `(host, port)` TCP endpoint (supporting `port = 0` for
// OS-assigned ephemeral test ports via `bound_port()`) and optional Unix domain
// socket directory using standalone Asio with C++20 coroutines
// (`asio::awaitable`) across N per-core I/O reactor threads (`--io-threads`).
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
//   `runtime/resource/cooperative_scheduler.hpp` has zero Asio dependencies, allowing
//   `PgServer` to expose `CooperativeSchedulerStats` cleanly.
//
// Shutdown Lifecycle:
//   `Stop()` cancels all active sessions, posts accept shutdown to Reactor 0
//   which drains accept loops before posting per-shard socket shutdown onto
//   every reactor `0..N-1` (FIFO-ordered after all in-flight handoffs), joins
//   all reactor threads, and waits for any in-flight wire tasks dispatched onto
//   `CooperativeScheduler` to exit `asio::post(...)` before destroying the
//   shard `io_context`s. `Stop()` NEVER stops `Database`'s shared
//   `CooperativeScheduler` so callers may continue using `Database` or restart
//   `PgServer` seamlessly.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>

#include "runtime/resource/cooperative_scheduler.hpp"
#include "common/base/status.hpp"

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
  // `io_threads == 0` auto-selects `clamp(hardware_concurrency / 2, 1, 4)`
  // (or inherits non-zero `DbConfig::io_threads`; clamped to `kMaxIoThreads`).
  // `unix_socket_dir` empty disables the Unix domain socket listener.
  PgServer(Database* db, std::string host, uint16_t port,
           uint32_t worker_threads = 0, uint32_t max_connections = 1024,
           uint32_t max_worker_threads = 0, uint32_t io_threads = 0,
           std::string unix_socket_dir = {});
  ~PgServer();

  PgServer(const PgServer&) = delete;
  PgServer& operator=(const PgServer&) = delete;
  PgServer(PgServer&&) = delete;
  PgServer& operator=(PgServer&&) = delete;

  // Binds and listens on `(host_, port_)`, applies any explicit concurrency
  // overrides to `Database`'s shared `CooperativeScheduler`, ensures core
  // workers are started, spawns the async accept coroutine on Reactor 0, and
  // starts all `io_threads()` I/O reactor threads.
  [[nodiscard]] Status Start();

  // Gracefully shuts down the listeners, interrupts all active client sockets
  // across every reactor shard, joins all reactor threads, and drains all
  // in-flight wire tasks without stopping `Database`'s shared
  // `CooperativeScheduler`. Idempotent.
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
  [[nodiscard]] uint32_t io_threads() const noexcept;
  [[nodiscard]] std::string unix_socket_path() const;
  [[nodiscard]] bool is_running() const noexcept;
  [[nodiscard]] CooperativeSchedulerStats GetSchedulerStats() const noexcept;
  [[nodiscard]] WireIoStats GetWireIoStats() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rocksql
