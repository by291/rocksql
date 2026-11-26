// =============================================================================
// main.cpp — RockSQL Standalone PostgreSQL-Compatible Server Entry Point
// =============================================================================
//
// Parses CLI configuration (`--host`, `--port`, `--data-dir`, `--sync-wal`,
// `--gc-interval-ms`, `--help`), opens the persistent RocksDB-backed
// `Database`, starts `PgServer`, and awaits `SIGINT`/`SIGTERM` for clean
// transactional & storage shutdown.
// =============================================================================

#include <signal.h>

#include <spdlog/spdlog.h>

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>

#include "common/config.hpp"
#include "server/database.hpp"
#include "server/pg_server.hpp"

namespace {

volatile std::sig_atomic_t g_shutdown_requested = 0;

extern "C" void HandleShutdownSignal(int /*signum*/) {
  g_shutdown_requested = 1;
}

void InstallSignalHandlers() {
  // Broken client pipes must never crash the server process.
  std::signal(SIGPIPE, SIG_IGN);

  struct sigaction sa {};
  sa.sa_handler = HandleShutdownSignal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  (void)sigaction(SIGINT, &sa, nullptr);
  (void)sigaction(SIGTERM, &sa, nullptr);
}

void PrintUsage(const char* prog_name) {
  std::cout
      << "Usage: " << prog_name << " [options]\n"
      << "Options:\n"
      << "  --host <addr>           TCP bind address (default: 127.0.0.1)\n"
      << "  --port <port>           TCP listen port  (default: 15432)\n"
      << "  --data-dir <path>       RocksDB directory (default: ./rocksql_data)\n"
      << "  --sync-wal <bool>       Sync WAL on commits: true|false (default: true)\n"
      << "  --gc-interval-ms <ms>   Background MVCC GC interval in ms; 0 disables "
         "(default: 30000)\n"
      << "  -h, --help              Show this help message\n";
}

bool ParsePort(std::string_view text, uint16_t* out_port) {
  if (text.empty()) {
    return false;
  }
  unsigned long value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
    value = value * 10 + static_cast<unsigned long>(c - '0');
    if (value > std::numeric_limits<uint16_t>::max()) {
      return false;
    }
  }
  *out_port = static_cast<uint16_t>(value);
  return true;
}

bool ParseUint64(std::string_view text, uint64_t* out_val) {
  if (text.empty()) {
    return false;
  }
  uint64_t value = 0;
  for (char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
      return false;
    }
    value = value * 10 + digit;
  }
  *out_val = value;
  return true;
}

bool ParseBool(std::string_view text, bool* out_val) {
  if (text == "true" || text == "1" || text == "yes" || text == "on") {
    *out_val = true;
    return true;
  }
  if (text == "false" || text == "0" || text == "no" || text == "off") {
    *out_val = false;
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char* argv[]) {
  rocksql::DbConfig config;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);

    auto require_value = [&](std::string_view flag, std::string_view* out) {
      if (i + 1 >= argc) {
        std::cerr << "Error: missing value for " << flag << "\n";
        return false;
      }
      *out = argv[++i];
      return true;
    };

    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      return 0;
    }

    if (arg == "--host") {
      std::string_view val;
      if (!require_value(arg, &val)) return 1;
      config.host = std::string(val);
      continue;
    }

    if (arg == "--port") {
      std::string_view val;
      if (!require_value(arg, &val)) return 1;
      if (!ParsePort(val, &config.port)) {
        std::cerr << "Error: invalid port '" << val << "' (expected 0..65535)\n";
        return 1;
      }
      continue;
    }

    if (arg == "--data-dir") {
      std::string_view val;
      if (!require_value(arg, &val)) return 1;
      config.data_dir = std::string(val);
      continue;
    }

    if (arg == "--sync-wal") {
      std::string_view val;
      if (!require_value(arg, &val)) return 1;
      if (!ParseBool(val, &config.sync_wal)) {
        std::cerr << "Error: invalid --sync-wal value '" << val
                  << "' (expected true|false)\n";
        return 1;
      }
      continue;
    }

    if (arg == "--gc-interval-ms") {
      std::string_view val;
      if (!require_value(arg, &val)) return 1;
      if (!ParseUint64(val, &config.gc_interval_ms)) {
        std::cerr << "Error: invalid --gc-interval-ms value '" << val
                  << "' (expected non-negative integer)\n";
        return 1;
      }
      continue;
    }

    std::cerr << "Error: unknown argument '" << arg << "'\n";
    PrintUsage(argv[0]);
    return 1;
  }

  InstallSignalHandlers();

  auto db_res = rocksql::Database::Open(config);
  if (!db_res.ok()) {
    spdlog::error("Failed to open database at '{}': {}", config.data_dir,
                  db_res.status().message());
    return 1;
  }
  auto db = std::move(db_res).value();

  rocksql::PgServer server(db.get(), config.host, config.port);
  if (rocksql::Status st = server.Start(); !st.ok()) {
    spdlog::error("Failed to start PostgreSQL wire server: {}", st.message());
    return 1;
  }

  spdlog::info(
      "rocksql-server listening on {}:{} (data_dir='{}', sync_wal={}, "
      "gc_interval_ms={})",
      config.host, server.bound_port(), config.data_dir, config.sync_wal,
      config.gc_interval_ms);

  while (!g_shutdown_requested) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  spdlog::info("Shutdown signal received; stopping rocksql-server...");
  server.Stop();
  db.reset();
  spdlog::info("rocksql-server stopped cleanly");
  return 0;
}
