// =============================================================================
// tests/unit/logging_cli_test.cpp — Status::Errorf & CLI11 Config Unit Tests
// =============================================================================
//
// Exercises:
//   - `Status::Errorf` compile-time checked error construction.
//   - `ParseServerConfig` (`CLI11`): defaults, `--flag val` / `--flag=val`,
//     `-h`/`--help`, range & enum validation, `ROCKSQL_*` env fallbacks, and
//     `--config` INI/TOML file loading & precedence.
//   - Group commit, worker pool, txn buffer spill, work_mem/max_query_memory,
//     auto-analyze, HTAP defaults, lock escalation, wire I/O threads & UDS dir,
//     log format/component defaults, and health log interval CLI/env validation.
// =============================================================================

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/obs/logging.hpp"
#include "server/cli_config.hpp"
#include "tests/unit/logging_cli_test_helpers.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;
using namespace logging_cli_test;

// -----------------------------------------------------------------------------
// Status::Errorf
// -----------------------------------------------------------------------------

TEST(StatusFmtTest, ErrorfFormatsArgumentsAndPreservesSqlState) {
  const Status st = Status::Errorf(SqlState::UNDEFINED_TABLE,
                                   "relation \"{}.{}\" does not exist (id={})",
                                   "public", "orders", 42);
  EXPECT_FALSE(st.ok());
  EXPECT_EQ(st.sql_state(), SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(st.message(), "relation \"public.orders\" does not exist (id=42)");
}

// -----------------------------------------------------------------------------
// CLI11 Server Config Parsing
// -----------------------------------------------------------------------------

TEST(CliConfigTest, ParsesDefaultsWhenNoArgsProvided) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig cfg;
  const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.host, "127.0.0.1");
  EXPECT_EQ(cfg.port, 7654);
  EXPECT_EQ(cfg.io_threads, 0u);
  EXPECT_EQ(cfg.unix_socket_dir, "/tmp");
  EXPECT_EQ(cfg.data_dir, "./rocksql_data");
  EXPECT_TRUE(cfg.sync_wal);
  EXPECT_EQ(cfg.gc_interval_ms, 30000u);
  EXPECT_EQ(cfg.log_level, "info");
  EXPECT_TRUE(cfg.log_file.empty());
  EXPECT_EQ(cfg.slow_query_ms, 200u);
  EXPECT_EQ(cfg.worker_threads, 0u);
  EXPECT_EQ(cfg.max_worker_threads, 0u);
  EXPECT_EQ(cfg.max_connections, 1024u);
  EXPECT_EQ(cfg.statement_timeout_ms, 0u);
  EXPECT_EQ(cfg.idle_in_transaction_timeout_ms, 300000u);
  EXPECT_EQ(cfg.lock_timeout_ms, 0u);
  EXPECT_EQ(cfg.lock_escalation_threshold, 5000u);
  EXPECT_EQ(cfg.group_commit_delay_us, 0u);
  EXPECT_EQ(cfg.group_commit_max_batch_size, 64u);
  EXPECT_EQ(cfg.group_commit_max_batch_bytes, 4ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(cfg.txn_buffer_spill_bytes, 16ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(cfg.txn_max_write_bytes, 0u);
  EXPECT_EQ(cfg.txn_commit_chunk_bytes, 16ULL * 1024ULL * 1024ULL);
}

TEST(CliConfigTest, ParsesAllFlagsInSpaceAndEqualsForms) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig cfg;
  const CliParseResult res = RunCli(
      {
          "rocksql-server",
          "--host",
          "0.0.0.0",
          "--port=0",
          "--data-dir",
          "/tmp/custom_data",
          "--sync-wal",
          "false",
          "--gc-interval-ms=0",
          "--log-level",
          "WARN",
          "--log-file=/tmp/rocksql.log",
          "--slow-query-ms",
          "50",
          "--worker-threads=8",
          "--max-connections",
          "256",
          "--statement-timeout-ms",
          "1500",
          "--idle-in-transaction-timeout-ms=2147483647",
          "--lock-timeout-ms",
          "5000",
      },
      &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.host, "0.0.0.0");
  EXPECT_EQ(cfg.port, 0);
  EXPECT_EQ(cfg.data_dir, "/tmp/custom_data");
  EXPECT_FALSE(cfg.sync_wal);
  EXPECT_EQ(cfg.gc_interval_ms, 0u);
  EXPECT_EQ(cfg.log_level, "warn");
  EXPECT_EQ(cfg.log_file, "/tmp/rocksql.log");
  EXPECT_EQ(cfg.slow_query_ms, 50u);
  EXPECT_EQ(cfg.worker_threads, 8u);
  EXPECT_EQ(cfg.max_connections, 256u);
  EXPECT_EQ(cfg.statement_timeout_ms, 1500u);
  EXPECT_EQ(cfg.idle_in_transaction_timeout_ms, 2147483647u);
  EXPECT_EQ(cfg.lock_timeout_ms, 5000u);
}

TEST(CliConfigTest, HelpReturnsExitOkWithOptionDescriptions) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig cfg;
  const CliParseResult res = RunCli({"rocksql-server", "--help"}, &cfg);
  EXPECT_EQ(res.status, CliParseStatus::EXIT_OK);
  EXPECT_NE(res.message.find("--log-level"), std::string::npos);
  EXPECT_NE(res.message.find("--slow-query-ms"), std::string::npos);
  EXPECT_NE(res.message.find("--statement-timeout-ms"), std::string::npos);
  EXPECT_NE(res.message.find("--idle-in-transaction-timeout-ms"),
            std::string::npos);
  EXPECT_NE(res.message.find("--lock-timeout-ms"), std::string::npos);
  EXPECT_NE(res.message.find("--config"), std::string::npos);
}

TEST(CliConfigTest, RejectsInvalidPortLogLevelBoolAndUnknownFlags) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig cfg;

  EXPECT_EQ(RunCli({"rocksql-server", "--port", "70000"}, &cfg).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--port", "-1"}, &cfg).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--log-level", "verbose"}, &cfg).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--sync-wal", "maybe"}, &cfg).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--bogus-flag"}, &cfg).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--statement-timeout-ms", "2147483648"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--statement-timeout-ms", "-1"}, &cfg).status,
      CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--idle-in-transaction-timeout-ms",
                    "2147483648"},
                   &cfg)
                .status,
            CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--idle-in-transaction-timeout-ms", "-5"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--lock-timeout-ms", "2147483648"}, &cfg)
                .status,
            CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--lock-timeout-ms", "-1"}, &cfg).status,
            CliParseStatus::ERROR);
}

TEST(CliConfigTest, SupportsEnvFallbacksAndCliPrecedence) {
  ScopedClearRocksqlEnv clear_env;
  ScopedEnvVar env_port("ROCKSQL_PORT", "25432");
  ScopedEnvVar env_level("ROCKSQL_LOG_LEVEL", "debug");
  ScopedEnvVar env_slow("ROCKSQL_SLOW_QUERY_MS", "125");
  ScopedEnvVar env_stmt_timeout("ROCKSQL_STATEMENT_TIMEOUT_MS", "2500");
  ScopedEnvVar env_idle_timeout("ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS",
                                "6000");
  ScopedEnvVar env_lock_timeout("ROCKSQL_LOCK_TIMEOUT_MS", "3500");

  DbConfig from_env;
  ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
  EXPECT_EQ(from_env.port, 25432);
  EXPECT_EQ(from_env.log_level, "debug");
  EXPECT_EQ(from_env.slow_query_ms, 125u);
  EXPECT_EQ(from_env.statement_timeout_ms, 2500u);
  EXPECT_EQ(from_env.idle_in_transaction_timeout_ms, 6000u);
  EXPECT_EQ(from_env.lock_timeout_ms, 3500u);

  // Explicit CLI arguments override environment variables.
  DbConfig overridden;
  ASSERT_EQ(
      RunCli({"rocksql-server", "--port", "16432", "--log-level", "error",
              "--statement-timeout-ms", "750", "--lock-timeout-ms", "900"},
             &overridden)
          .status,
      CliParseStatus::OK);
  EXPECT_EQ(overridden.port, 16432);
  EXPECT_EQ(overridden.log_level, "error");
  EXPECT_EQ(overridden.slow_query_ms, 125u);
  EXPECT_EQ(overridden.statement_timeout_ms, 750u);
  EXPECT_EQ(overridden.idle_in_transaction_timeout_ms, 6000u);
  EXPECT_EQ(overridden.lock_timeout_ms, 900u);
}

TEST(CliConfigTest, LoadsTomlConfigFileAndRejectsUnknownConfigKeys) {
  ScopedClearRocksqlEnv clear_env;
  ScopedTempDir tmp("cli_toml");
  const fs::path good_cfg = tmp.path() / "rocksql.toml";
  {
    std::ofstream ofs(good_cfg);
    ofs << "host = \"127.0.0.1\"\n"
        << "port = 26432\n"
        << "sync-wal = false\n"
        << "log-level = \"debug\"\n"
        << "slow-query-ms = 75\n"
        << "statement-timeout-ms = 3000\n"
        << "idle-in-transaction-timeout-ms = 4500\n"
        << "lock-timeout-ms = 1250\n";
  }

  DbConfig cfg;
  const CliParseResult res = RunCli(
      {"rocksql-server", "--config", good_cfg.string(), "--port", "27432"},
      &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.port, 27432);
  EXPECT_FALSE(cfg.sync_wal);
  EXPECT_EQ(cfg.log_level, "debug");
  EXPECT_EQ(cfg.slow_query_ms, 75u);
  EXPECT_EQ(cfg.statement_timeout_ms, 3000u);
  EXPECT_EQ(cfg.idle_in_transaction_timeout_ms, 4500u);
  EXPECT_EQ(cfg.lock_timeout_ms, 1250u);

  // Unknown config keys must fail loudly instead of silently being ignored.
  const fs::path bad_cfg = tmp.path() / "bad.toml";
  {
    std::ofstream ofs(bad_cfg);
    ofs << "nonexistent-option = 123\n";
  }
  EXPECT_EQ(
      RunCli({"rocksql-server", "--config", bad_cfg.string()}, &cfg).status,
      CliParseStatus::ERROR);
}

TEST(CliConfigTest, ParsesGraphIndexMemoryLimitCliAndEnv) {
  ScopedClearRocksqlEnv clear_env;
  {
    DbConfig cfg;
    const CliParseResult res = RunCli(
        {"rocksql-server", "--graph-index-memory-limit", "128MiB"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.graph_index_memory_budget_bytes, 128ULL * 1024ULL * 1024ULL);
  }
  {
    ScopedEnvVar env("ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT", "64MiB");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.graph_index_memory_budget_bytes, 64ULL * 1024ULL * 1024ULL);
  }
}

TEST(CliConfigTest, ParsesSpatialIndexMemoryLimitCliAndEnv) {
  ScopedClearRocksqlEnv clear_env;
  {
    DbConfig cfg;
    const CliParseResult res = RunCli(
        {"rocksql-server", "--spatial-index-memory-limit", "128MiB"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.spatial_index_memory_budget_bytes,
              128ULL * 1024ULL * 1024ULL);
  }
  {
    ScopedEnvVar env("ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT", "64MiB");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.spatial_index_memory_budget_bytes, 64ULL * 1024ULL * 1024ULL);
  }
  {
    ScopedEnvVar env("ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT", "not-a-size");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }
}

TEST(CliConfigTest, RejectsInvalidHealthAndPartitionMaintenanceEnvVars) {
  ScopedClearRocksqlEnv clear_env;
  {
    ScopedEnvVar env("ROCKSQL_HEALTH_LOG_INTERVAL_MS", "bogus");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
  {
    ScopedEnvVar env("ROCKSQL_HEALTH_LOG_INTERVAL_MS", "86400001");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
  {
    ScopedEnvVar env("ROCKSQL_PARTITION_MAINTENANCE_INTERVAL_MS", "99999999");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
  {
    ScopedEnvVar env("ROCKSQL_PARTITION_MAINTENANCE_INTERVAL_MS", "bogus");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
}

TEST(CliConfigTest, ParsesAppendOnlyAndCaggRefreshIntervalsCliAndEnv) {
  ScopedClearRocksqlEnv clear_env;
  // Valid CLI flags (boundary values and explicit override).
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--append-only-maintenance-interval-ms",
                "2500", "--cagg-refresh-interval-ms", "15000"},
               &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.append_only_maintenance_interval_ms, 2500u);
    EXPECT_EQ(cfg.cagg_refresh_interval_ms, 15000);
  }
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--append-only-maintenance-interval-ms", "0",
                "--cagg-refresh-interval-ms", "0"},
               &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.append_only_maintenance_interval_ms, 0u);
    EXPECT_EQ(cfg.cagg_refresh_interval_ms, 0);
  }
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--append-only-maintenance-interval-ms",
                "3600000", "--cagg-refresh-interval-ms", "3600000"},
               &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.append_only_maintenance_interval_ms, 3600000u);
    EXPECT_EQ(cfg.cagg_refresh_interval_ms, kMaxCaggRefreshIntervalMs);
  }
  // Valid env vars.
  {
    ScopedEnvVar env_ao("ROCKSQL_APPEND_ONLY_MAINTENANCE_INTERVAL_MS", "4000");
    ScopedEnvVar env_cagg("ROCKSQL_CAGG_REFRESH_INTERVAL_MS", "12000");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.append_only_maintenance_interval_ms, 4000u);
    EXPECT_EQ(cfg.cagg_refresh_interval_ms, 12000);
  }
  // Out-of-range CLI flags.
  {
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server", "--append-only-maintenance-interval-ms",
                      "3600001"},
                     &cfg)
                  .status,
              CliParseStatus::ERROR);
    EXPECT_EQ(RunCli({"rocksql-server", "--append-only-maintenance-interval-ms",
                      "-1"},
                     &cfg)
                  .status,
              CliParseStatus::ERROR);
    EXPECT_EQ(
        RunCli({"rocksql-server", "--cagg-refresh-interval-ms", "3600001"},
               &cfg)
            .status,
        CliParseStatus::ERROR);
    EXPECT_EQ(
        RunCli({"rocksql-server", "--cagg-refresh-interval-ms", "-1"}, &cfg)
            .status,
        CliParseStatus::ERROR);
  }
  // Invalid / out-of-range env vars.
  {
    ScopedEnvVar env("ROCKSQL_APPEND_ONLY_MAINTENANCE_INTERVAL_MS", "3600001");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
  {
    ScopedEnvVar env("ROCKSQL_APPEND_ONLY_MAINTENANCE_INTERVAL_MS", "bogus");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
  {
    ScopedEnvVar env("ROCKSQL_CAGG_REFRESH_INTERVAL_MS", "3600001");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
  {
    ScopedEnvVar env("ROCKSQL_CAGG_REFRESH_INTERVAL_MS", "-1");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR) << res.message;
  }
}

// -----------------------------------------------------------------------------
// Group Commit Config & CLI Options
// -----------------------------------------------------------------------------

TEST(LoggingCliTest, GroupCommitDefaultsAndStructDefaults) {
  ScopedClearRocksqlEnv clear_env;

  const GroupCommitConfig gc_defaults;
  EXPECT_EQ(gc_defaults.delay_us, 0u);
  EXPECT_EQ(gc_defaults.max_batch_size, 64u);
  EXPECT_EQ(gc_defaults.max_batch_bytes, 4ULL * 1024ULL * 1024ULL);

  DbConfig cfg;
  const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.group_commit_delay_us, 0u);
  EXPECT_EQ(cfg.group_commit_max_batch_size, 64u);
  EXPECT_EQ(cfg.group_commit_max_batch_bytes, 4ULL * 1024ULL * 1024ULL);
}

TEST(LoggingCliTest, GroupCommitCliFlagsHelpAndBounds) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig help_cfg;
  const CliParseResult help_res =
      RunCli({"rocksql-server", "--help"}, &help_cfg);
  EXPECT_EQ(help_res.status, CliParseStatus::EXIT_OK);
  EXPECT_NE(help_res.message.find("--group-commit-delay-us"),
            std::string::npos);
  EXPECT_NE(help_res.message.find("--group-commit-max-batch-size"),
            std::string::npos);
  EXPECT_NE(help_res.message.find("--group-commit-max-batch-bytes"),
            std::string::npos);

  DbConfig lower_bounds;
  ASSERT_EQ(RunCli({"rocksql-server", "--group-commit-delay-us", "0",
                    "--group-commit-max-batch-size=1",
                    "--group-commit-max-batch-bytes", "1"},
                   &lower_bounds)
                .status,
            CliParseStatus::OK);
  EXPECT_EQ(lower_bounds.group_commit_delay_us, 0u);
  EXPECT_EQ(lower_bounds.group_commit_max_batch_size, 1u);
  EXPECT_EQ(lower_bounds.group_commit_max_batch_bytes, 1u);

  DbConfig upper_bounds;
  ASSERT_EQ(RunCli({"rocksql-server", "--group-commit-delay-us=1000000",
                    "--group-commit-max-batch-size", "10000",
                    "--group-commit-max-batch-bytes=1073741824"},
                   &upper_bounds)
                .status,
            CliParseStatus::OK);
  EXPECT_EQ(upper_bounds.group_commit_delay_us, 1000000u);
  EXPECT_EQ(upper_bounds.group_commit_max_batch_size, 10000u);
  EXPECT_EQ(upper_bounds.group_commit_max_batch_bytes,
            1024ULL * 1024ULL * 1024ULL);
}

TEST(LoggingCliTest, GroupCommitEnvFallbackAndCliPrecedence) {
  ScopedClearRocksqlEnv clear_env;
  ScopedEnvVar env_delay("ROCKSQL_GROUP_COMMIT_DELAY_US", "250");
  ScopedEnvVar env_batch_size("ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE", "128");
  ScopedEnvVar env_batch_bytes("ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES",
                               "8388608");

  DbConfig from_env;
  ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
  EXPECT_EQ(from_env.group_commit_delay_us, 250u);
  EXPECT_EQ(from_env.group_commit_max_batch_size, 128u);
  EXPECT_EQ(from_env.group_commit_max_batch_bytes, 8388608u);

  // Explicit CLI arguments must override environment variables.
  DbConfig overridden;
  ASSERT_EQ(RunCli({"rocksql-server", "--group-commit-delay-us", "500",
                    "--group-commit-max-batch-size=32"},
                   &overridden)
                .status,
            CliParseStatus::OK);
  EXPECT_EQ(overridden.group_commit_delay_us, 500u);
  EXPECT_EQ(overridden.group_commit_max_batch_size, 32u);
  EXPECT_EQ(overridden.group_commit_max_batch_bytes, 8388608u);
}

TEST(LoggingCliTest, GroupCommitRejectsOutOfRangeValues) {
  ScopedClearRocksqlEnv clear_env;
  DbConfig cfg;

  // delay_us must be in [0, 1000000].
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-delay-us", "1000001"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-delay-us", "-1"}, &cfg).status,
      CliParseStatus::ERROR);

  // max_batch_size must be in [1, 10000].
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-max-batch-size", "0"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-max-batch-size", "10001"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-max-batch-size", "-1"}, &cfg)
          .status,
      CliParseStatus::ERROR);

  // max_batch_bytes must be in [1, 1 GiB].
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-max-batch-bytes", "0"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-max-batch-bytes", "1073741825"},
             &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--group-commit-max-batch-bytes", "-1"}, &cfg)
          .status,
      CliParseStatus::ERROR);

  // Out-of-range environment variables must also be rejected.
  {
    ScopedEnvVar bad_env("ROCKSQL_GROUP_COMMIT_DELAY_US", "1000001");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_env("ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE", "0");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_env("ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES", "1073741825");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
}

// -----------------------------------------------------------------------------
// Max Worker Threads Config & CLI Options
// -----------------------------------------------------------------------------

TEST(LoggingCliTest, MaxWorkerThreadsDefaultsCliEnvAndBounds) {
  ScopedClearRocksqlEnv clear_env;

  // 1. Default struct and CLI parse values.
  DbConfig default_cfg;
  EXPECT_EQ(default_cfg.max_worker_threads, 0u);
  const CliParseResult default_res = RunCli({"rocksql-server"}, &default_cfg);
  ASSERT_EQ(default_res.status, CliParseStatus::OK) << default_res.message;
  EXPECT_EQ(default_cfg.max_worker_threads, 0u);

  // 2. `--help` advertises `--max-worker-threads`.
  DbConfig help_cfg;
  const CliParseResult help_res =
      RunCli({"rocksql-server", "--help"}, &help_cfg);
  EXPECT_EQ(help_res.status, CliParseStatus::EXIT_OK);
  EXPECT_NE(help_res.message.find("--max-worker-threads"), std::string::npos);

  // 3. Valid CLI bounds (`0`, `128`, `4096`) in space and equals forms.
  DbConfig zero_cfg;
  zero_cfg.max_worker_threads = 99;
  ASSERT_EQ(
      RunCli({"rocksql-server", "--max-worker-threads", "0"}, &zero_cfg).status,
      CliParseStatus::OK);
  EXPECT_EQ(zero_cfg.max_worker_threads, 0u);

  DbConfig cli_cfg;
  ASSERT_EQ(RunCli({"rocksql-server", "--max-worker-threads", "128"}, &cli_cfg)
                .status,
            CliParseStatus::OK);
  EXPECT_EQ(cli_cfg.max_worker_threads, 128u);

  DbConfig max_cfg;
  ASSERT_EQ(
      RunCli({"rocksql-server", "--max-worker-threads=4096"}, &max_cfg).status,
      CliParseStatus::OK);
  EXPECT_EQ(max_cfg.max_worker_threads, 4096u);

  // 4. `ROCKSQL_MAX_WORKER_THREADS` env fallback + CLI override precedence.
  {
    ScopedEnvVar env_max("ROCKSQL_MAX_WORKER_THREADS", "64");

    DbConfig from_env;
    ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
    EXPECT_EQ(from_env.max_worker_threads, 64u);

    DbConfig overridden;
    ASSERT_EQ(
        RunCli({"rocksql-server", "--max-worker-threads", "128"}, &overridden)
            .status,
        CliParseStatus::OK);
    EXPECT_EQ(overridden.max_worker_threads, 128u);
  }

  // 5. Out-of-range rejection (`4097`, `-1`) via both CLI and environment var.
  DbConfig bad_cfg;
  EXPECT_EQ(RunCli({"rocksql-server", "--max-worker-threads", "4097"}, &bad_cfg)
                .status,
            CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--max-worker-threads", "-1"}, &bad_cfg).status,
      CliParseStatus::ERROR);

  {
    ScopedEnvVar bad_env("ROCKSQL_MAX_WORKER_THREADS", "4097");
    EXPECT_EQ(RunCli({"rocksql-server"}, &bad_cfg).status,
              CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_env("ROCKSQL_MAX_WORKER_THREADS", "-1");
    EXPECT_EQ(RunCli({"rocksql-server"}, &bad_cfg).status,
              CliParseStatus::ERROR);
  }
}

// -----------------------------------------------------------------------------
// TxnBuffer Spill Config, CLI Options & SQLSTATE 53400
// -----------------------------------------------------------------------------

TEST(LoggingCliTest, TxnBufferConfigDefaultsHelpAndBounds) {
  ScopedClearRocksqlEnv clear_env;

  EXPECT_EQ(SqlStateCode(SqlState::CONFIGURATION_LIMIT_EXCEEDED), "53400");

  const TxnBufferConfig tb_defaults;
  EXPECT_EQ(tb_defaults.spill_bytes, 16ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(tb_defaults.max_write_bytes, 0u);
  EXPECT_EQ(tb_defaults.commit_chunk_bytes, 16ULL * 1024ULL * 1024ULL);
  EXPECT_TRUE(tb_defaults.spill_dir.empty());

  DbConfig cfg;
  const CliParseResult default_res = RunCli({"rocksql-server"}, &cfg);
  ASSERT_EQ(default_res.status, CliParseStatus::OK) << default_res.message;
  EXPECT_EQ(cfg.txn_buffer_spill_bytes, 16ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(cfg.txn_max_write_bytes, 0u);
  EXPECT_EQ(cfg.txn_commit_chunk_bytes, 16ULL * 1024ULL * 1024ULL);

  DbConfig help_cfg;
  const CliParseResult help_res =
      RunCli({"rocksql-server", "--help"}, &help_cfg);
  EXPECT_EQ(help_res.status, CliParseStatus::EXIT_OK);
  EXPECT_NE(help_res.message.find("--txn-buffer-spill-bytes"),
            std::string::npos);
  EXPECT_NE(help_res.message.find("--txn-max-write-bytes"), std::string::npos);
  EXPECT_NE(help_res.message.find("--txn-commit-chunk-bytes"),
            std::string::npos);

  // Lower bounds (0 disables spilling / hard cap; 64 KiB min commit chunk).
  constexpr uint64_t kSixtyFourKiB = 64ULL * 1024ULL;
  DbConfig lower_bounds;
  ASSERT_EQ(
      RunCli({"rocksql-server", "--txn-buffer-spill-bytes", "0",
              "--txn-max-write-bytes=0", "--txn-commit-chunk-bytes=65536"},
             &lower_bounds)
          .status,
      CliParseStatus::OK);
  EXPECT_EQ(lower_bounds.txn_buffer_spill_bytes, 0u);
  EXPECT_EQ(lower_bounds.txn_max_write_bytes, 0u);
  EXPECT_EQ(lower_bounds.txn_commit_chunk_bytes, kSixtyFourKiB);

  // Upper bounds (1 GiB spill & commit-chunk ceiling, 64 GiB hard ceiling).
  constexpr uint64_t kOneGiB = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kSixtyFourGiB = 64ULL * 1024ULL * 1024ULL * 1024ULL;
  DbConfig upper_bounds;
  ASSERT_EQ(RunCli({"rocksql-server", "--txn-buffer-spill-bytes=1073741824",
                    "--txn-max-write-bytes", "68719476736",
                    "--txn-commit-chunk-bytes", "1073741824"},
                   &upper_bounds)
                .status,
            CliParseStatus::OK);
  EXPECT_EQ(upper_bounds.txn_buffer_spill_bytes, kOneGiB);
  EXPECT_EQ(upper_bounds.txn_max_write_bytes, kSixtyFourGiB);
  EXPECT_EQ(upper_bounds.txn_commit_chunk_bytes, kOneGiB);
}

TEST(LoggingCliTest, TxnBufferConfigEnvFallbackAndCliPrecedence) {
  ScopedClearRocksqlEnv clear_env;
  ScopedEnvVar env_spill("ROCKSQL_TXN_BUFFER_SPILL_BYTES", "65536");
  ScopedEnvVar env_max("ROCKSQL_TXN_MAX_WRITE_BYTES", "1048576");
  ScopedEnvVar env_chunk("ROCKSQL_TXN_COMMIT_CHUNK_BYTES", "262144");

  DbConfig from_env;
  ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
  EXPECT_EQ(from_env.txn_buffer_spill_bytes, 65536u);
  EXPECT_EQ(from_env.txn_max_write_bytes, 1048576u);
  EXPECT_EQ(from_env.txn_commit_chunk_bytes, 262144u);

  // Explicit CLI arguments override environment variables.
  DbConfig overridden;
  ASSERT_EQ(RunCli({"rocksql-server", "--txn-buffer-spill-bytes", "32768",
                    "--txn-commit-chunk-bytes", "524288"},
                   &overridden)
                .status,
            CliParseStatus::OK);
  EXPECT_EQ(overridden.txn_buffer_spill_bytes, 32768u);
  EXPECT_EQ(overridden.txn_max_write_bytes, 1048576u);
  EXPECT_EQ(overridden.txn_commit_chunk_bytes, 524288u);
}

TEST(LoggingCliTest, TxnBufferConfigRejectsOutOfRangeValues) {
  ScopedClearRocksqlEnv clear_env;
  DbConfig cfg;

  // spill_bytes must be in [0, 1 GiB].
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-buffer-spill-bytes", "1073741825"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-buffer-spill-bytes", "-1"}, &cfg).status,
      CliParseStatus::ERROR);

  // max_write_bytes must be in [0, 64 GiB].
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-max-write-bytes", "68719476737"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-max-write-bytes", "-1"}, &cfg).status,
      CliParseStatus::ERROR);

  // commit_chunk_bytes must be in [64 KiB, 1 GiB].
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-commit-chunk-bytes", "65535"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-commit-chunk-bytes", "1073741825"}, &cfg)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--txn-commit-chunk-bytes", "-1"}, &cfg).status,
      CliParseStatus::ERROR);

  // Out-of-range environment variables must also be rejected cleanly.
  {
    ScopedEnvVar bad_env("ROCKSQL_TXN_BUFFER_SPILL_BYTES", "1073741825");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_env("ROCKSQL_TXN_MAX_WRITE_BYTES", "68719476737");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_env("ROCKSQL_TXN_COMMIT_CHUNK_BYTES", "32768");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_env("ROCKSQL_TXN_COMMIT_CHUNK_BYTES", "1073741825");
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
}

TEST(LoggingCliTest, WorkMemAndMaxQueryMemoryCliEnvAndRangeValidation) {
  ScopedClearRocksqlEnv clear_env;

  // Defaults match PostgreSQL 4 MiB work_mem and 0 (unlimited) global cap.
  DbConfig defaults;
  ASSERT_EQ(RunCli({"rocksql-server"}, &defaults).status, CliParseStatus::OK);
  EXPECT_EQ(defaults.work_mem_bytes, 4ULL * 1024ULL * 1024ULL);
  EXPECT_FALSE(defaults.work_mem_bytes_explicit);
  EXPECT_EQ(defaults.max_query_memory_bytes, 0ULL);

  // Explicit `--work-mem 4194304` matching the default still marks explicit.
  DbConfig explicit_default_wm;
  ASSERT_EQ(
      RunCli({"rocksql-server", "--work-mem", "4194304"}, &explicit_default_wm)
          .status,
      CliParseStatus::OK);
  EXPECT_EQ(explicit_default_wm.work_mem_bytes, 4ULL * 1024ULL * 1024ULL);
  EXPECT_TRUE(explicit_default_wm.work_mem_bytes_explicit);

  // Environment variables populate both knobs; CLI flags override env vars.
  {
    ScopedEnvVar env_wm("ROCKSQL_WORK_MEM", "131072");
    ScopedEnvVar env_mq("ROCKSQL_MAX_QUERY_MEMORY", "2097152");

    DbConfig from_env;
    ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
    EXPECT_EQ(from_env.work_mem_bytes, 131072ULL);
    EXPECT_TRUE(from_env.work_mem_bytes_explicit);
    EXPECT_EQ(from_env.max_query_memory_bytes, 2097152ULL);

    DbConfig overridden;
    ASSERT_EQ(RunCli({"rocksql-server", "--work-mem", "65536",
                      "--max-query-memory", "1048576"},
                     &overridden)
                  .status,
              CliParseStatus::OK);
    EXPECT_EQ(overridden.work_mem_bytes, 65536ULL);
    EXPECT_TRUE(overridden.work_mem_bytes_explicit);
    EXPECT_EQ(overridden.max_query_memory_bytes, 1048576ULL);
  }

  // TOML `--config` setting `work-mem` also marks `work_mem_bytes_explicit`.
  {
    ScopedTempDir tmp("cli_work_mem_toml");
    const fs::path wm_cfg = tmp.path() / "wm.toml";
    {
      std::ofstream ofs(wm_cfg);
      ofs << "work-mem = \"4MiB\"\n";
    }
    DbConfig from_toml;
    ASSERT_EQ(
        RunCli({"rocksql-server", "--config", wm_cfg.string()}, &from_toml)
            .status,
        CliParseStatus::OK);
    EXPECT_EQ(from_toml.work_mem_bytes, 4ULL * 1024ULL * 1024ULL);
    EXPECT_TRUE(from_toml.work_mem_bytes_explicit);
  }

  // Out-of-range CLI and env values must be rejected loudly.
  DbConfig bad;
  EXPECT_EQ(RunCli({"rocksql-server", "--work-mem", "65535"}, &bad).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--work-mem", "1073741825"}, &bad).status,
            CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--max-query-memory", "68719476737"}, &bad)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(RunCli({"rocksql-server", "--max-query-memory", "-1"}, &bad).status,
            CliParseStatus::ERROR);

  {
    ScopedEnvVar bad_wm("ROCKSQL_WORK_MEM", "1024");
    EXPECT_EQ(RunCli({"rocksql-server"}, &bad).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_mq("ROCKSQL_MAX_QUERY_MEMORY", "68719476737");
    EXPECT_EQ(RunCli({"rocksql-server"}, &bad).status, CliParseStatus::ERROR);
  }
}

TEST(LoggingCliTest, AutoAnalyzeCliEnvAndRangeValidation) {
  ScopedClearRocksqlEnv clear_env;

  // Embedded `DbConfig` defaults `auto_analyze_interval_ms` to 0 (disabled) so
  // embedded tests remain deterministic, while `rocksql-server` CLI defaults
  // to 5000ms out of the box.
  DbConfig embedded_default;
  EXPECT_EQ(embedded_default.auto_analyze_interval_ms, 0u);
  EXPECT_EQ(embedded_default.auto_analyze_threshold, 50u);
  EXPECT_DOUBLE_EQ(embedded_default.auto_analyze_scale_factor, 0.1);

  DbConfig cli_defaults;
  ASSERT_EQ(RunCli({"rocksql-server"}, &cli_defaults).status,
            CliParseStatus::OK);
  EXPECT_EQ(cli_defaults.auto_analyze_interval_ms, 5000u);
  EXPECT_EQ(cli_defaults.auto_analyze_threshold, 50u);
  EXPECT_DOUBLE_EQ(cli_defaults.auto_analyze_scale_factor, 0.1);

  // Environment variables populate all three knobs; CLI flags override env.
  {
    ScopedEnvVar env_iv("ROCKSQL_AUTO_ANALYZE_INTERVAL_MS", "250");
    ScopedEnvVar env_th("ROCKSQL_AUTO_ANALYZE_THRESHOLD", "100");
    ScopedEnvVar env_sf("ROCKSQL_AUTO_ANALYZE_SCALE_FACTOR", "0.25");

    DbConfig from_env;
    ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
    EXPECT_EQ(from_env.auto_analyze_interval_ms, 250u);
    EXPECT_EQ(from_env.auto_analyze_threshold, 100u);
    EXPECT_DOUBLE_EQ(from_env.auto_analyze_scale_factor, 0.25);

    DbConfig overridden;
    ASSERT_EQ(RunCli({"rocksql-server", "--auto-analyze-interval-ms", "0",
                      "--auto-analyze-threshold", "10",
                      "--auto-analyze-scale-factor", "0.5"},
                     &overridden)
                  .status,
              CliParseStatus::OK);
    EXPECT_EQ(overridden.auto_analyze_interval_ms, 0u);
    EXPECT_EQ(overridden.auto_analyze_threshold, 10u);
    EXPECT_DOUBLE_EQ(overridden.auto_analyze_scale_factor, 0.5);
  }

  // Out-of-range CLI and env values must be rejected cleanly.
  DbConfig bad;
  EXPECT_EQ(
      RunCli({"rocksql-server", "--auto-analyze-interval-ms", "3600001"}, &bad)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--auto-analyze-threshold", "0"}, &bad).status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--auto-analyze-scale-factor", "-0.01"}, &bad)
          .status,
      CliParseStatus::ERROR);
  EXPECT_EQ(
      RunCli({"rocksql-server", "--auto-analyze-scale-factor", "10.1"}, &bad)
          .status,
      CliParseStatus::ERROR);

  {
    ScopedEnvVar bad_iv("ROCKSQL_AUTO_ANALYZE_INTERVAL_MS", "3600001");
    EXPECT_EQ(RunCli({"rocksql-server"}, &bad).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_sf("ROCKSQL_AUTO_ANALYZE_SCALE_FACTOR", "nan");
    EXPECT_EQ(RunCli({"rocksql-server"}, &bad).status, CliParseStatus::ERROR);
  }
}

// -----------------------------------------------------------------------------
// Out-of-the-Box HTAP CLI Governance, Precedence & Validator Coverage
// -----------------------------------------------------------------------------

TEST(CliConfigHtapDefaults,
     BareCliEnablesSafeMemoryTimeoutRateAndSpillDefaults) {
  ScopedClearRocksqlEnv clear_env;

  constexpr uint64_t k512MiB = 512ULL * 1024ULL * 1024ULL;
  constexpr uint64_t k144GiB = 144ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t k100MiB = 100ULL * 1024ULL * 1024ULL;
  constexpr uint64_t k4GiB = 4ULL * 1024ULL * 1024ULL * 1024ULL;

  DbConfig cfg;
  const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_GE(cfg.total_memory_budget_bytes, k512MiB);
  EXPECT_LE(cfg.total_memory_budget_bytes, k144GiB);
  EXPECT_EQ(cfg.idle_in_transaction_timeout_ms, 300000ULL);
  EXPECT_EQ(cfg.rocksdb_rate_limit_bytes_per_sec, k100MiB);
  EXPECT_EQ(cfg.temp_file_limit_bytes, k4GiB);
}

TEST(CliConfigHtapDefaults,
     ExplicitSubKnobWithoutTotalBudgetSuppressesAutoBudget) {
  ScopedClearRocksqlEnv clear_env;

  constexpr uint64_t k64MiB = 64ULL * 1024ULL * 1024ULL;

  DbConfig cfg_mq;
  const CliParseResult res_mq =
      RunCli({"rocksql-server", "--max-query-memory=64MiB"}, &cfg_mq);
  ASSERT_EQ(res_mq.status, CliParseStatus::OK) << res_mq.message;
  EXPECT_EQ(cfg_mq.total_memory_budget_bytes, 0ULL);
  EXPECT_EQ(cfg_mq.max_query_memory_bytes, k64MiB);

  DbConfig cfg_bc;
  const CliParseResult res_bc =
      RunCli({"rocksql-server", "--block-cache-bytes=16MiB"}, &cfg_bc);
  ASSERT_EQ(res_bc.status, CliParseStatus::OK) << res_bc.message;
  EXPECT_EQ(cfg_bc.total_memory_budget_bytes, 0ULL);
  EXPECT_EQ(cfg_bc.block_cache_bytes, 16ULL * 1024ULL * 1024ULL);
  EXPECT_TRUE(cfg_bc.block_cache_bytes_explicit);

  DbConfig cfg_wbm;
  const CliParseResult res_wbm = RunCli(
      {"rocksql-server", "--rocksdb-write-buffer-bytes=16MiB"}, &cfg_wbm);
  ASSERT_EQ(res_wbm.status, CliParseStatus::OK) << res_wbm.message;
  EXPECT_EQ(cfg_wbm.total_memory_budget_bytes, 0ULL);
  EXPECT_EQ(cfg_wbm.rocksdb_write_buffer_bytes, 16ULL * 1024ULL * 1024ULL);
  EXPECT_TRUE(cfg_wbm.rocksdb_write_buffer_bytes_explicit);
}

TEST(CliConfigHtapDefaults, ExplicitTotalBudgetRetainsExplicitMaxQueryMemory) {
  ScopedClearRocksqlEnv clear_env;

  constexpr uint64_t k1GiB = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t k64MiB = 64ULL * 1024ULL * 1024ULL;

  DbConfig cfg;
  const CliParseResult res =
      RunCli({"rocksql-server", "--total-memory-budget=1GiB",
              "--max-query-memory=64MiB"},
             &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.total_memory_budget_bytes, k1GiB);
  EXPECT_EQ(cfg.max_query_memory_bytes, k64MiB);
}

TEST(CliConfigHtapDefaults, ExplicitZeroDisablesAutoDefaults) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig cfg;
  const CliParseResult res =
      RunCli({"rocksql-server", "--total-memory-budget=0",
              "--idle-in-transaction-timeout-ms=0",
              "--rocksdb-rate-limit-bytes-per-sec=0", "--temp-file-limit=0"},
             &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.total_memory_budget_bytes, 0ULL);
  EXPECT_EQ(cfg.idle_in_transaction_timeout_ms, 0ULL);
  EXPECT_EQ(cfg.rocksdb_rate_limit_bytes_per_sec, 0ULL);
  EXPECT_EQ(cfg.temp_file_limit_bytes, 0ULL);
}

TEST(CliConfigHtapDefaults, InvalidCheckedEnvVarsFailStartup) {
  ScopedClearRocksqlEnv clear_env;

  const std::vector<std::pair<std::string, std::string>> invalid_envs = {
      {"ROCKSQL_PORT", "99999"},
      {"ROCKSQL_LOG_LEVEL", "bogus"},
      {"ROCKSQL_STATEMENT_TIMEOUT_MS", "-1"},
      {"ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS", "60s"},
      {"ROCKSQL_LOCK_TIMEOUT_MS", "abc"},
      {"ROCKSQL_TEMP_FILE_LIMIT", "bad"},
      {"ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC", "bad"},
      {"ROCKSQL_SPILL_IO_LIMIT_BYTES_PER_SEC", "bad"},
      {"ROCKSQL_SPILL_COMPRESSION", "brotli"},
      {"ROCKSQL_OLAP_MAX_CORES", "999"},
      {"ROCKSQL_MAX_PARALLEL_WORKERS_PER_GATHER", "999"},
  };

  for (const auto& [env_name, bad_val] : invalid_envs) {
    ScopedEnvVar bad_env(env_name, bad_val.c_str());
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR)
        << "Expected ERROR for " << env_name << "=" << bad_val;
  }
}

TEST(CliConfigHtapDefaults, NewParallelAndSpillFlagsParseCleanly) {
  ScopedClearRocksqlEnv clear_env;

  DbConfig cfg;
  const CliParseResult res =
      RunCli({"rocksql-server", "--olap-max-cores=6",
              "--max-parallel-workers-per-gather=4",
              "--enable-runtime-filter=false", "--spill-compression=zstd",
              "--temp-file-limit=2GiB", "--spill-io-limit-bytes-per-sec=50MiB",
              "--rocksdb-rate-limit-bytes-per-sec=200MiB"},
             &cfg);
  ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
  EXPECT_EQ(cfg.olap_max_cores, 6u);
  EXPECT_EQ(cfg.max_parallel_workers_per_gather, 4u);
  EXPECT_FALSE(cfg.enable_runtime_filter);
  EXPECT_EQ(cfg.default_spill_compression, SpillCompressionCodec::ZSTD);
  EXPECT_EQ(cfg.temp_file_limit_bytes, 2ULL * 1024ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(cfg.spill_io_limit_bytes_per_sec, 50ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(cfg.rocksdb_rate_limit_bytes_per_sec, 200ULL * 1024ULL * 1024ULL);
}

TEST(CliConfigHtapDefaults, OlapMaxCoresFlagAndLegacyFlagRejection) {
  ScopedClearRocksqlEnv clear_env;

  // `--olap-max-cores` accepts `[0, 64]` via CLI and `ROCKSQL_OLAP_MAX_CORES`.
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--olap-max-cores=0"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.olap_max_cores, 0u);
  }

  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--olap-max-cores=4"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.olap_max_cores, 4u);
  }

  {
    ScopedEnvVar env_olap("ROCKSQL_OLAP_MAX_CORES", "64");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.olap_max_cores, 64u);
  }

  // Out-of-range CLI and env values fail startup.
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--olap-max-cores=65"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }

  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--olap-max-cores=-1"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }

  {
    ScopedEnvVar bad_env("ROCKSQL_OLAP_MAX_CORES", "99");
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }

  // Retired legacy knobs MUST be rejected as unknown flags (no aliases).
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--max-concurrent-olap-queries=2"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }

  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--parallel-query-threads=4"}, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }
}

TEST(LoggingCliTest, LockEscalationThresholdDefaultsEnvAndBounds) {
  ScopedClearRocksqlEnv clear_env;

  const LockManagerConfig lm_defaults;
  EXPECT_EQ(lm_defaults.row_lock_escalation_threshold, 5000u);

  {
    DbConfig help_cfg;
    const CliParseResult help_res =
        RunCli({"rocksql-server", "--help"}, &help_cfg);
    EXPECT_EQ(help_res.status, CliParseStatus::EXIT_OK);
    EXPECT_NE(help_res.message.find("--lock-escalation-threshold"),
              std::string::npos);
  }

  // `0` disables escalation; upper bound `10'000'000` is accepted.
  {
    DbConfig cfg;
    ASSERT_EQ(RunCli({"rocksql-server", "--lock-escalation-threshold=0"}, &cfg)
                  .status,
              CliParseStatus::OK);
    EXPECT_EQ(cfg.lock_escalation_threshold, 0u);
  }

  {
    DbConfig cfg;
    ASSERT_EQ(
        RunCli({"rocksql-server", "--lock-escalation-threshold", "10000000"},
               &cfg)
            .status,
        CliParseStatus::OK);
    EXPECT_EQ(cfg.lock_escalation_threshold, 10000000u);
  }

  // Env fallback and CLI override precedence.
  {
    ScopedEnvVar env_thresh("ROCKSQL_LOCK_ESCALATION_THRESHOLD", "12345");
    DbConfig cfg;
    ASSERT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::OK);
    EXPECT_EQ(cfg.lock_escalation_threshold, 12345u);

    DbConfig overridden;
    ASSERT_EQ(RunCli({"rocksql-server", "--lock-escalation-threshold=250"},
                     &overridden)
                  .status,
              CliParseStatus::OK);
    EXPECT_EQ(overridden.lock_escalation_threshold, 250u);
  }

  // Out-of-range CLI and env values fail startup.
  {
    DbConfig cfg;
    EXPECT_EQ(
        RunCli({"rocksql-server", "--lock-escalation-threshold", "10000001"},
               &cfg)
            .status,
        CliParseStatus::ERROR);
    EXPECT_EQ(RunCli({"rocksql-server", "--lock-escalation-threshold=-1"}, &cfg)
                  .status,
              CliParseStatus::ERROR);
  }

  {
    ScopedEnvVar bad_env("ROCKSQL_LOCK_ESCALATION_THRESHOLD", "10000001");
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
}

// -----------------------------------------------------------------------------
// Wire I/O Threads & Unix Domain Socket Directory Config & CLI Options
// -----------------------------------------------------------------------------

TEST(LoggingCliTest, WireIoThreadsAndUnixSocketDirParsing) {
  ScopedClearRocksqlEnv clear_env;

  // `--help` advertises `--io-threads` and `--unix-socket-dir`.
  {
    DbConfig help_cfg;
    const CliParseResult help_res =
        RunCli({"rocksql-server", "--help"}, &help_cfg);
    EXPECT_EQ(help_res.status, CliParseStatus::EXIT_OK);
    EXPECT_NE(help_res.message.find("--io-threads"), std::string::npos);
    EXPECT_NE(help_res.message.find("--unix-socket-dir"), std::string::npos);
  }

  // Defaults via `ParseServerConfig`: port 7654, io_threads 0, UDS "/tmp".
  {
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.port, 7654);
    EXPECT_EQ(cfg.io_threads, 0u);
    EXPECT_EQ(cfg.unix_socket_dir, "/tmp");
  }

  // Explicit CLI flags override defaults.
  {
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server", "--io-threads", "4",
                                       "--unix-socket-dir", "/var/run/rsql"},
                                      &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.io_threads, 4u);
    EXPECT_EQ(cfg.unix_socket_dir, "/var/run/rsql");
  }

  // Upper bound `kMaxIoThreads` (64) is accepted; `0` is accepted.
  {
    DbConfig cfg;
    ASSERT_EQ(RunCli({"rocksql-server", "--io-threads=64"}, &cfg).status,
              CliParseStatus::OK);
    EXPECT_EQ(cfg.io_threads, 64u);

    ASSERT_EQ(RunCli({"rocksql-server", "--io-threads", "0"}, &cfg).status,
              CliParseStatus::OK);
    EXPECT_EQ(cfg.io_threads, 0u);
  }

  // Empty `--unix-socket-dir ""` disables UDS listener.
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--unix-socket-dir", ""}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_TRUE(cfg.unix_socket_dir.empty());
  }

  // Out-of-range `--io-threads` fails with ERROR.
  {
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server", "--io-threads", "65"}, &cfg).status,
              CliParseStatus::ERROR);
    EXPECT_EQ(RunCli({"rocksql-server", "--io-threads", "-1"}, &cfg).status,
              CliParseStatus::ERROR);
  }

  // Environment variable `ROCKSQL_IO_THREADS` bounds and CLI override.
  {
    ScopedEnvVar env_io("ROCKSQL_IO_THREADS", "8");
    DbConfig from_env;
    ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
    EXPECT_EQ(from_env.io_threads, 8u);

    DbConfig overridden;
    ASSERT_EQ(
        RunCli({"rocksql-server", "--io-threads", "2"}, &overridden).status,
        CliParseStatus::OK);
    EXPECT_EQ(overridden.io_threads, 2u);
  }

  {
    ScopedEnvVar bad_env("ROCKSQL_IO_THREADS", "999");
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }

  {
    ScopedEnvVar bad_env("ROCKSQL_IO_THREADS", "-1");
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }

  // Environment variable `ROCKSQL_UNIX_SOCKET_DIR` non-empty, empty (disables
  // UDS), and CLI override.
  {
    ScopedEnvVar env_uds("ROCKSQL_UNIX_SOCKET_DIR", "/var/run/rocksql");
    DbConfig from_env;
    ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
    EXPECT_EQ(from_env.unix_socket_dir, "/var/run/rocksql");

    DbConfig overridden;
    ASSERT_EQ(
        RunCli({"rocksql-server", "--unix-socket-dir", ""}, &overridden).status,
        CliParseStatus::OK);
    EXPECT_TRUE(overridden.unix_socket_dir.empty());
  }

  {
    ScopedEnvVar empty_uds("ROCKSQL_UNIX_SOCKET_DIR", "");
    DbConfig cfg;
    ASSERT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::OK);
    EXPECT_TRUE(cfg.unix_socket_dir.empty());
  }
}

// -----------------------------------------------------------------------------
// Logging Format, Components, Async Defaults & Health Interval CLI Options
// -----------------------------------------------------------------------------

TEST(LoggingCliTest, LogFormatLogComponentsAndStandaloneAsyncDefaults) {
  ScopedClearRocksqlEnv clear_env;

  // Embedded `DbConfig{}` defaults to synchronous TEXT logging with no
  // component overrides so unit tests stay deterministic.
  const DbConfig embedded_defaults;
  EXPECT_EQ(embedded_defaults.log_format, "text");
  EXPECT_TRUE(embedded_defaults.log_components.empty());
  EXPECT_FALSE(embedded_defaults.log_async);

  // Standalone CLI defaults to `log_async = true` and `log_format = "text"`.
  {
    DbConfig cfg;
    const CliParseResult res = RunCli({"rocksql-server"}, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_TRUE(cfg.log_async);
    EXPECT_EQ(cfg.log_format, "text");
    EXPECT_TRUE(cfg.log_components.empty());
  }

  // CLI flags parse and normalize `--log-format`, `--log-components`, and
  // `--log-level=critical`.
  {
    DbConfig cfg;
    const CliParseResult res =
        RunCli({"rocksql-server", "--log-level", "CRITICAL", "--log-format",
                "JSON", "--log-components", "columnar=debug,txn=trace"},
               &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.log_level, "critical");
    EXPECT_EQ(cfg.log_format, "json");
    EXPECT_EQ(cfg.log_components, "columnar=debug,txn=trace");

    const LogConfig lc = LogConfig::FromDbConfig(cfg);
    EXPECT_EQ(lc.format, LogFormat::JSON);
    EXPECT_EQ(lc.component_levels, "columnar=debug,txn=trace");
    EXPECT_TRUE(lc.async_mode);
  }

  // Env fallbacks and CLI precedence.
  {
    ScopedEnvVar env_fmt("ROCKSQL_LOG_FORMAT", "json");
    ScopedEnvVar env_comps("ROCKSQL_LOG_COMPONENTS", "ops=warn,sql=debug");

    DbConfig from_env;
    ASSERT_EQ(RunCli({"rocksql-server"}, &from_env).status, CliParseStatus::OK);
    EXPECT_EQ(from_env.log_format, "json");
    EXPECT_EQ(from_env.log_components, "ops=warn,sql=debug");

    DbConfig overridden;
    ASSERT_EQ(RunCli({"rocksql-server", "--log-format", "text",
                      "--log-components", "txn=warn"},
                     &overridden)
                  .status,
              CliParseStatus::OK);
    EXPECT_EQ(overridden.log_format, "text");
    EXPECT_EQ(overridden.log_components, "txn=warn");
  }

  // Invalid format or component specs fail fast (both CLI and env).
  {
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server", "--log-format", "xml"}, &cfg).status,
              CliParseStatus::ERROR);
    EXPECT_EQ(
        RunCli({"rocksql-server", "--log-components", "bogus=debug"}, &cfg)
            .status,
        CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_fmt("ROCKSQL_LOG_FORMAT", "yaml");
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
  {
    ScopedEnvVar bad_comps("ROCKSQL_LOG_COMPONENTS", "columnar=loud");
    DbConfig cfg;
    EXPECT_EQ(RunCli({"rocksql-server"}, &cfg).status, CliParseStatus::ERROR);
  }
}

TEST(LoggingCliTest, HealthLogIntervalDefaultsCliEnvAndBounds) {
  // Embedded DbConfig default disables the background health timer thread.
  DbConfig embedded;
  EXPECT_EQ(embedded.health_log_interval_ms, 0u);

  // Standalone CLI defaults to 60s.
  {
    const char* argv[] = {"rocksql-server"};
    DbConfig cfg;
    const CliParseResult res = ParseServerConfig(1, argv, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.health_log_interval_ms, 60000u);
  }

  // CLI override and env fallback.
  {
    const char* argv[] = {"rocksql-server", "--health-log-interval-ms",
                          "15000"};
    DbConfig cfg;
    const CliParseResult res = ParseServerConfig(3, argv, &cfg);
    ASSERT_EQ(res.status, CliParseStatus::OK) << res.message;
    EXPECT_EQ(cfg.health_log_interval_ms, 15000u);
  }

  // Out-of-range value (> 86400000 ms) rejected cleanly.
  {
    const char* argv[] = {"rocksql-server", "--health-log-interval-ms",
                          "86400001"};
    DbConfig cfg;
    const CliParseResult res = ParseServerConfig(3, argv, &cfg);
    EXPECT_EQ(res.status, CliParseStatus::ERROR);
  }
}

}  // namespace
}  // namespace rocksql
