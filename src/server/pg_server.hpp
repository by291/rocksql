#pragma once

// =============================================================================
// server/pg_server.hpp — Multi-Threaded PostgreSQL v3 Wire Protocol TCP Server
// =============================================================================
//
// Listens on a configured `(host, port)` TCP endpoint (supporting `port = 0` for
// OS-assigned ephemeral test ports via `bound_port()`) and spawns a dedicated
// worker thread per client connection, each running a `Session` over `PgWire`.
//
// Shutdown Lifecycle:
//   - `AcceptLoop()` uses `poll()` over `{listen_fd_, wakeup_read_fd_}` so
//     `Stop()` wakes the acceptor immediately without busy-waiting.
//   - `Stop()` joins `accept_thread_` first (stopping new worker spawns), calls
//     `::shutdown(fd, SHUT_RDWR)` on active client sockets under `clients_mu_`
//     (never `::close()` from outside the owning worker thread, preventing fd
//     reuse races), and joins every worker thread before returning so `db_` is
//     never accessed after `Stop()`.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/status.hpp"

namespace rocksql {

class Database;

class PgServer {
 public:
  PgServer(Database* db, std::string host, uint16_t port);
  ~PgServer();

  PgServer(const PgServer&) = delete;
  PgServer& operator=(const PgServer&) = delete;
  PgServer(PgServer&&) = delete;
  PgServer& operator=(PgServer&&) = delete;

  // Binds and listens on `(host_, port_)` and launches the accept thread.
  // Retrieves the actual bound port (supporting `port_ == 0`) via `getsockname`.
  [[nodiscard]] Status Start();

  // Gracefully shuts down the listener, interrupts all active client sockets,
  // joins all worker threads, and closes server descriptors. Idempotent.
  void Stop();

  // Runs the full PostgreSQL v3 startup + Simple/Extended Query session loop on
  // a caller-owned connected socketpair/fd without opening a TCP listener.
  // Leaves `fd` open for the caller to close upon return.
  void ServeClientFdForTest(int fd, uint32_t backend_pid);

  [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }
  [[nodiscard]] bool is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
  }

 private:
  struct ClientWorker {
    int fd = -1;
    std::string peer_addr;
    std::atomic<bool> done{false};
    std::thread thread;
  };

  void AcceptLoop();
  void HandleClient(ClientWorker* worker, uint32_t backend_pid);
  void ServeClientLoop(int client_fd, uint32_t backend_pid,
                       std::string_view peer_addr);
  void ReapFinishedWorkers();
  void CloseServerDescriptors() noexcept;

  Database* db_ = nullptr;
  std::string host_;
  uint16_t port_ = 0;
  uint16_t bound_port_ = 0;

  int listen_fd_ = -1;
  int wakeup_read_fd_ = -1;
  int wakeup_write_fd_ = -1;

  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint32_t> next_backend_pid_{1000};

  std::thread accept_thread_;

  std::mutex clients_mu_;
  std::vector<std::unique_ptr<ClientWorker>> workers_;
};

}  // namespace rocksql
