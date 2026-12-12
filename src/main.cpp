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

#include <spdlog/spdlog.h>

#include <csignal>
#include <iostream>

#include "common/config.hpp"
#include "common/logging.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/wire/pg_server.hpp"

namespace {

sigset_t BlockShutdownSignals() {
  // Broken client pipes must never crash the server process.
  std::signal(SIGPIPE, SIG_IGN);

  sigset_t wait_set;
  sigemptyset(&wait_set);
  sigaddset(&wait_set, SIGINT);
  sigaddset(&wait_set, SIGTERM);
  // Block shutdown signals before spawning any database or server threads so
  // every worker/IO thread inherits this mask and the main thread receives the
  // signal synchronously via sigwait().
  (void)pthread_sigmask(SIG_BLOCK, &wait_set, nullptr);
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

  // 2. Initialize structured logging before opening RocksDB or sockets.
  if (rocksql::Status log_st =
          rocksql::InitLogging(rocksql::LogConfig::FromDbConfig(config));
      !log_st.ok()) {
    std::cerr << "Error: " << log_st.message() << "\n";
    return 1;
  }

  const sigset_t shutdown_signals = BlockShutdownSignals();

  // 3. Open persistent RocksDB storage, MVCC manager, and catalog.
  auto db_res = rocksql::Database::Open(config);
  if (!db_res.ok()) {
    spdlog::error("database_open_failed data_dir=\"{}\" sqlstate={} msg=\"{}\"",
                  config.data_dir,
                  rocksql::SqlStateCode(db_res.status().sql_state()),
                  db_res.status().message());
    return 1;
  }
  auto db = std::move(db_res).value();

  // 4. Start PostgreSQL v3 wire TCP / optional UDS listener.
  rocksql::PgServer server(db.get(), config.host, config.port,
                           config.worker_threads, config.max_connections,
                           config.max_worker_threads, config.io_threads,
                           config.unix_socket_dir);
  if (rocksql::Status st = server.Start(); !st.ok()) {
    spdlog::error("server_start_failed host={} port={} sqlstate={} msg=\"{}\"",
                  config.host, config.port,
                  rocksql::SqlStateCode(st.sql_state()), st.message());
    return 1;
  }

  spdlog::info(
      "server_started host={} port={} unix_socket=\"{}\" io_threads={} "
      "data_dir=\"{}\" sync_wal={} gc_interval_ms={} log_level={} "
      "slow_query_ms={} worker_threads={} max_worker_threads={} "
      "max_connections={}",
      config.host, server.bound_port(), server.unix_socket_path(),
      server.io_threads(), config.data_dir, config.sync_wal,
      config.gc_interval_ms, config.log_level, config.slow_query_ms,
      server.worker_threads(), server.max_worker_threads(),
      config.max_connections);

  // 5. Wait for SIGINT / SIGTERM and tear down connections before storage.
  const int sig = WaitForShutdownSignal(shutdown_signals);

  spdlog::info("server_stopping reason=signal signal={}", SignalName(sig));
  server.Stop();
  db.reset();
  spdlog::info("server_stopped");
  if (auto logger = spdlog::default_logger()) {
    logger->flush();
  }
  return 0;
}
