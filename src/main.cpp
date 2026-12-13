// =============================================================================
// main.cpp — RockSQL Standalone PostgreSQL-Compatible Server Entry Point
// =============================================================================
//
// Parses CLI / environment / config-file options via `CLI11`
// (`ParseServerConfig`), initializes structured `spdlog` logging
// (`InitLogging`), opens the persistent RocksDB-backed `Database`, starts
// `PgServer`, and awaits `SIGINT`/`SIGTERM` for clean transactional and
// storage shutdown.
// =============================================================================

#include <errno.h>
#include <signal.h>

#include <csignal>
#include <iostream>

#include "common/base/config.hpp"
#include "common/base/scope_exit.hpp"
#include "runtime/observability/logging.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/wire/pg_server.hpp"

namespace {

// Non-SIG_IGN dummy handler installed for signals awaited via `sigwait()`.
// Never invoked asynchronously because all threads inherit the blocked mask,
// while guaranteeing the kernel queues `SIGINT`/`SIGTERM`/`SIGHUP` even when
// the parent process (e.g. `nohup` or a daemon supervisor) started
// `rocksql-server` with `SIGHUP = SIG_IGN`.
void SigwaitDummyHandler(int) noexcept {}

sigset_t BlockShutdownSignals() {
  // Broken client pipes must never crash the server process.
  std::signal(SIGPIPE, SIG_IGN);

  sigset_t wait_set;
  sigemptyset(&wait_set);
  sigaddset(&wait_set, SIGINT);
  sigaddset(&wait_set, SIGTERM);
  sigaddset(&wait_set, SIGHUP);
  // Block shutdown and log-reopen signals strictly BEFORE initializing
  // `spdlog` or spawning any database/server threads so every async logger,
  // periodic flusher, worker, and IO thread inherits this blocked mask and the
  // main thread receives signals synchronously via `sigwait()`.
  (void)pthread_sigmask(SIG_BLOCK, &wait_set, nullptr);

  // Override any inherited `SIG_IGN` disposition (common under `nohup` /
  // non-interactive supervisors) so the kernel never drops `SIGHUP`/`SIGINT`/
  // `SIGTERM` before `sigwait()` can dequeue them.
  struct sigaction sa{};
  sa.sa_handler = SigwaitDummyHandler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  (void)sigaction(SIGINT, &sa, nullptr);
  (void)sigaction(SIGTERM, &sa, nullptr);
  (void)sigaction(SIGHUP, &sa, nullptr);

  return wait_set;
}

int WaitForShutdownSignal(const sigset_t& wait_set) {
  int sig = 0;
  for (;;) {
    const int rc = sigwait(&wait_set, &sig);
    if (rc == 0) {
      return sig;
    }
    if (rc != EINTR) {
      return 0;
    }
  }
}

const char* SignalName(int signum) {
  switch (signum) {
    case SIGINT:
      return "SIGINT";
    case SIGTERM:
      return "SIGTERM";
    case SIGHUP:
      return "SIGHUP";
    default:
      return "UNKNOWN";
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  rocksql::DbConfig config;

  // 1. Parse CLI flags, ROCKSQL_* environment fallbacks, and optional --config.
  const rocksql::CliParseResult cli =
      rocksql::ParseServerConfig(argc, argv, &config);
  if (cli.status == rocksql::CliParseStatus::EXIT_OK) {
    std::cout << cli.message;
    return 0;
  }
  if (cli.status == rocksql::CliParseStatus::ERROR) {
    std::cerr << "Error: " << cli.message << "\n";
    return 1;
  }

  // 2. Block SIGINT / SIGTERM / SIGHUP strictly BEFORE `InitLogging()` so
  //    `spdlog`'s async worker and periodic flush threads inherit the blocked
  //    mask (otherwise `kill -HUP` from logrotate would terminate the server).
  const sigset_t shutdown_signals = BlockShutdownSignals();

  // 3. Initialize structured logging before opening RocksDB or sockets, and
  //    ensure async queues flush and join cleanly on every exit path.
  if (rocksql::Status log_st =
          rocksql::InitLogging(rocksql::LogConfig::FromDbConfig(config));
      !log_st.ok()) {
    std::cerr << "Error: " << log_st.message() << "\n";
    return 1;
  }
  rocksql::ScopeExit shutdown_logging_guard(
      []() noexcept { rocksql::ShutdownLogging(); });

  // 4. Open persistent RocksDB storage, MVCC manager, and catalog.
  auto db_res = rocksql::Database::Open(config);
  if (!db_res.ok()) {
    RSQL_LOG(OPS, ERROR, "database_open_failed",
             rocksql::KV("data_dir", config.data_dir),
             rocksql::KV("sqlstate", db_res.status().sql_state()),
             rocksql::KV("msg", db_res.status().message()));
    return 1;
  }
  auto db = std::move(db_res).value();

  // 4. Start PostgreSQL v3 wire TCP / optional UDS listener.
  rocksql::PgServer server(db.get(), config.host, config.port,
                           config.worker_threads, config.max_connections,
                           config.max_worker_threads, config.io_threads,
                           config.unix_socket_dir);
  if (rocksql::Status st = server.Start(); !st.ok()) {
    RSQL_LOG(OPS, ERROR, "server_start_failed", rocksql::KV("host", config.host),
             rocksql::KV("port", config.port),
             rocksql::KV("sqlstate", st.sql_state()),
             rocksql::KV("msg", st.message()));
    return 1;
  }

  RSQL_LOG(OPS, INFO, "server_started", rocksql::KV("host", config.host),
           rocksql::KV("port", server.bound_port()),
           rocksql::KV("unix_socket", server.unix_socket_path()),
           rocksql::KV("io_threads", server.io_threads()),
           rocksql::KV("data_dir", config.data_dir),
           rocksql::KV("sync_wal", config.sync_wal),
           rocksql::KV("gc_interval_ms", config.gc_interval_ms),
           rocksql::KV("log_level", config.log_level),
           rocksql::KV("log_format", config.log_format),
           rocksql::KV("log_async", config.log_async),
           rocksql::KV("slow_query_ms", config.slow_query_ms),
           rocksql::KV("health_log_interval_ms", config.health_log_interval_ms),
           rocksql::KV("worker_threads", server.worker_threads()),
           rocksql::KV("max_worker_threads", server.max_worker_threads()),
           rocksql::KV("max_connections", config.max_connections));

  // 5. Handle SIGHUP (logrotate file reopen) inline and exit cleanly on
  //    SIGINT / SIGTERM, tearing down client connections before storage.
  int sig = 0;
  for (;;) {
    sig = WaitForShutdownSignal(shutdown_signals);
    if (sig == SIGHUP) {
      if (rocksql::Status reopen_st = rocksql::ReopenLogFile();
          !reopen_st.ok()) {
        RSQL_LOG(OPS, WARN, "log_reopen_failed",
                 rocksql::KV("sqlstate", reopen_st.sql_state()),
                 rocksql::KV("msg", reopen_st.message()));
      }
      continue;
    }
    break;
  }

  RSQL_LOG(OPS, INFO, "server_stopping", rocksql::KV("reason", "signal"),
           rocksql::KV("signal", SignalName(sig)));
  server.Stop();
  db.reset();
  RSQL_LOG(OPS, INFO, "server_stopped");
  return 0;
}
