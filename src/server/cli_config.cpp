// =============================================================================
// server/cli_config.cpp — CLI11-Backed Server Configuration Parser
// =============================================================================

#include "server/cli_config.hpp"

#include <CLI/CLI.hpp>
#include <fmt/format.h>

#include <cstdint>
#include <exception>
#include <string>

#include "common/session_activity.hpp"
#include "common/text_utils.hpp"

namespace rocksql {

CliParseResult ParseServerConfig(int argc, const char* const* argv,
                                 DbConfig* out_config) {
  if (out_config == nullptr) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = "internal error: null DbConfig passed to ParseServerConfig",
    };
  }

  DbConfig cfg;

  CLI::App app{
      "RockSQL — Single-node PostgreSQL-compatible SQL database on RocksDB",
      "rocksql-server",
  };
  app.allow_config_extras(CLI::config_extras_mode::error);
  app.set_config("--config", "",
                 "Read options from an INI/TOML configuration file");

  app.add_option("--host", cfg.host, "TCP bind address")
      ->envname("ROCKSQL_HOST")
      ->capture_default_str();

  // Bind port via `uint32_t` + explicit `CLI::Range(0, 65535)` so negative or
  // out-of-range values produce clear range diagnostics.
  uint32_t port_value = cfg.port;
  app.add_option("--port", port_value, "TCP listen port (0..65535)")
      ->envname("ROCKSQL_PORT")
      ->check(CLI::Range(0u, 65535u))
      ->capture_default_str();

  app.add_option("--data-dir", cfg.data_dir, "RocksDB data directory")
      ->envname("ROCKSQL_DATA_DIR")
      ->capture_default_str();

  app.add_option("--sync-wal", cfg.sync_wal,
                 "Sync WAL on commits: true|false")
      ->envname("ROCKSQL_SYNC_WAL")
      ->capture_default_str();

  app.add_option("--gc-interval-ms", cfg.gc_interval_ms,
                 "Background MVCC GC interval in ms (0 disables)")
      ->envname("ROCKSQL_GC_INTERVAL_MS")
      ->capture_default_str();

  app.add_option("--log-level", cfg.log_level,
                 "Log verbosity: trace|debug|info|warn|error|off")
      ->envname("ROCKSQL_LOG_LEVEL")
      ->check(CLI::IsMember(
          {"trace", "debug", "info", "warn", "warning", "error", "err", "off"},
          CLI::ignore_case))
      ->capture_default_str();

  app.add_option("--log-file", cfg.log_file,
                 "Optional rotating log file path (stderr only when empty)")
      ->envname("ROCKSQL_LOG_FILE");

  app.add_option("--slow-query-ms", cfg.slow_query_ms,
                 "Slow-query warning threshold in ms (0 disables)")
      ->envname("ROCKSQL_SLOW_QUERY_MS")
      ->capture_default_str();

  app.add_option("--worker-threads", cfg.worker_threads,
                 "Query execution worker pool threads (0 = auto)")
      ->envname("ROCKSQL_WORKER_THREADS")
      ->capture_default_str();

  app.add_option("--max-connections", cfg.max_connections,
                 "Maximum concurrent client connections (0 = unlimited)")
      ->envname("ROCKSQL_MAX_CONNECTIONS")
      ->capture_default_str();

  // Timeout GUCs share PostgreSQL's `[0, kMaxPgTimeoutMs]` (`INT32_MAX` ms)
  // millisecond ceiling so CLI/TOML defaults map 1:1 into `Session` GUCs.
  app.add_option("--statement-timeout-ms", cfg.statement_timeout_ms,
                 "Default per-statement timeout in ms (0 disables)")
      ->envname("ROCKSQL_STATEMENT_TIMEOUT_MS")
      ->check(CLI::Range(uint64_t{0}, kMaxPgTimeoutMs))
      ->capture_default_str();

  app.add_option("--idle-in-transaction-timeout-ms",
                 cfg.idle_in_transaction_timeout_ms,
                 "Default idle-in-transaction timeout in ms (0 disables)")
      ->envname("ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS")
      ->check(CLI::Range(uint64_t{0}, kMaxPgTimeoutMs))
      ->capture_default_str();

  app.add_option("--lock-timeout-ms", cfg.lock_timeout_ms,
                 "Default lock wait timeout in ms (0 disables)")
      ->envname("ROCKSQL_LOCK_TIMEOUT_MS")
      ->check(CLI::Range(uint64_t{0}, kMaxPgTimeoutMs))
      ->capture_default_str();

  try {
    app.parse(argc, argv);
  } catch (const CLI::CallForHelp&) {
    return CliParseResult{
        .status = CliParseStatus::EXIT_OK,
        .message = app.help(),
    };
  } catch (const CLI::ParseError& err) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format("{}\nRun with --help for usage.", err.what()),
    };
  } catch (const std::exception& ex) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format("failed to parse CLI options: {}", ex.what()),
    };
  }

  cfg.port = static_cast<uint16_t>(port_value);

  // Normalize log level string to canonical lowercase for downstream display.
  for (char& ch : cfg.log_level) {
    ch = text_utils::ToLowerAscii(ch);
  }

  *out_config = std::move(cfg);
  return CliParseResult{.status = CliParseStatus::OK};
}

}  // namespace rocksql
