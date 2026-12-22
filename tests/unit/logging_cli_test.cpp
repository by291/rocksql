// =============================================================================
// tests/unit/logging_cli_test.cpp — Unit Tests for Logging, CLI11, and fmt
// =============================================================================
//
// Exercises:
//   - `Status::Errorf` compile-time checked error construction
//   - `ParseServerConfig` (`CLI11`): defaults, `--flag val` / `--flag=val`,
//     `-h`/`--help`, range & enum validation, `ROCKSQL_*` env fallbacks, and
//     `--config` INI/TOML file loading & precedence
//   - `ParseLogLevel`, `FormatSqlForLog` (newline collapsing + UTF-8 safe
//     truncation), and `InitLogging` (rotating file sink + unwritable path
//     error handling without escaping exceptions)
//   - Live structured log emission across `Database::Open`, DDL, `ANALYZE`,
//     `VACUUM`, Simple/Extended query completion, slow-query warnings,
//     client SQL errors (`DEBUG`), and MVCC `40001` conflicts (`WARN`).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/scope_exit.hpp"
#include "common/base/status.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"
#include "common/types/jsonb_utils.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/change_stream.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

// RAII helper ensuring logging runtime resets cleanly back to default sync mode
// after tests that call `InitLogging()` with custom files or async pools.
class ScopedLoggingReset {
 public:
  ScopedLoggingReset() = default;
  ~ScopedLoggingReset() {
    ShutdownLogging();
    LogConfig cfg;
    cfg.level = "info";
    cfg.async_mode = false;
    (void)InitLogging(cfg);
  }
};

// RAII helper temporarily setting an environment variable and cleaning it up.
class ScopedEnvVar {
 public:
  ScopedEnvVar(std::string name, const char* value) : name_(std::move(name)) {
    const char* existing = std::getenv(name_.c_str());
    if (existing != nullptr) {
      had_prev_ = true;
      prev_value_ = existing;
    }
    if (value != nullptr) {
      ::setenv(name_.c_str(), value, 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }

  ~ScopedEnvVar() {
    if (had_prev_) {
      ::setenv(name_.c_str(), prev_value_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_prev_ = false;
  std::string prev_value_;
};

// RAII helper clearing all `ROCKSQL_*` env vars so CLI tests stay hermetic
// regardless of ambient shell configuration.
class ScopedClearRocksqlEnv {
 public:
  ScopedClearRocksqlEnv()
      : host_("ROCKSQL_HOST", nullptr),
        port_("ROCKSQL_PORT", nullptr),
        dir_("ROCKSQL_DATA_DIR", nullptr),
        wal_("ROCKSQL_SYNC_WAL", nullptr),
        gc_("ROCKSQL_GC_INTERVAL_MS", nullptr),
        level_("ROCKSQL_LOG_LEVEL", nullptr),
        file_("ROCKSQL_LOG_FILE", nullptr),
        log_format_("ROCKSQL_LOG_FORMAT", nullptr),
        log_components_("ROCKSQL_LOG_COMPONENTS", nullptr),
        slow_("ROCKSQL_SLOW_QUERY_MS", nullptr),
        health_log_interval_("ROCKSQL_HEALTH_LOG_INTERVAL_MS", nullptr),
        workers_("ROCKSQL_WORKER_THREADS", nullptr),
        max_workers_("ROCKSQL_MAX_WORKER_THREADS", nullptr),
        io_threads_("ROCKSQL_IO_THREADS", nullptr),
        unix_socket_dir_("ROCKSQL_UNIX_SOCKET_DIR", nullptr),
        max_conns_("ROCKSQL_MAX_CONNECTIONS", nullptr),
        stmt_timeout_("ROCKSQL_STATEMENT_TIMEOUT_MS", nullptr),
        idle_in_txn_timeout_("ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS", nullptr),
        lock_timeout_("ROCKSQL_LOCK_TIMEOUT_MS", nullptr),
        lock_escalation_threshold_("ROCKSQL_LOCK_ESCALATION_THRESHOLD",
                                   nullptr),
        gc_delay_us_("ROCKSQL_GROUP_COMMIT_DELAY_US", nullptr),
        gc_max_batch_size_("ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE", nullptr),
        gc_max_batch_bytes_("ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES", nullptr),
        txn_spill_bytes_("ROCKSQL_TXN_BUFFER_SPILL_BYTES", nullptr),
        txn_max_write_bytes_("ROCKSQL_TXN_MAX_WRITE_BYTES", nullptr),
        txn_commit_chunk_bytes_("ROCKSQL_TXN_COMMIT_CHUNK_BYTES", nullptr),
        work_mem_("ROCKSQL_WORK_MEM", nullptr),
        max_query_memory_("ROCKSQL_MAX_QUERY_MEMORY", nullptr),
        total_memory_budget_("ROCKSQL_TOTAL_MEMORY_BUDGET", nullptr),
        graph_index_memory_limit_("ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT", nullptr),
        spatial_index_memory_limit_("ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT",
                                    nullptr),
        auto_analyze_interval_("ROCKSQL_AUTO_ANALYZE_INTERVAL_MS", nullptr),
        partition_maint_interval_("ROCKSQL_PARTITION_MAINTENANCE_INTERVAL_MS",
                                  nullptr),
        append_only_maint_interval_(
            "ROCKSQL_APPEND_ONLY_MAINTENANCE_INTERVAL_MS", nullptr),
        cagg_refresh_interval_("ROCKSQL_CAGG_REFRESH_INTERVAL_MS", nullptr),
        auto_analyze_threshold_("ROCKSQL_AUTO_ANALYZE_THRESHOLD", nullptr),
        auto_analyze_scale_("ROCKSQL_AUTO_ANALYZE_SCALE_FACTOR", nullptr),
        block_cache_bytes_("ROCKSQL_BLOCK_CACHE_BYTES", nullptr),
        write_buffer_bytes_("ROCKSQL_ROCKSDB_WRITE_BUFFER_BYTES", nullptr),
        bg_jobs_("ROCKSQL_ROCKSDB_BACKGROUND_JOBS", nullptr),
        rate_limit_("ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC", nullptr),
        olap_max_cores_("ROCKSQL_OLAP_MAX_CORES", nullptr),
        max_parallel_workers_("ROCKSQL_MAX_PARALLEL_WORKERS_PER_GATHER",
                              nullptr),
        enable_rf_("ROCKSQL_ENABLE_RUNTIME_FILTER", nullptr),
        spill_comp_("ROCKSQL_SPILL_COMPRESSION", nullptr),
        temp_file_limit_("ROCKSQL_TEMP_FILE_LIMIT", nullptr),
        spill_io_limit_("ROCKSQL_SPILL_IO_LIMIT_BYTES_PER_SEC", nullptr) {}

 private:
  ScopedEnvVar host_;
  ScopedEnvVar port_;
  ScopedEnvVar dir_;
  ScopedEnvVar wal_;
  ScopedEnvVar gc_;
  ScopedEnvVar level_;
  ScopedEnvVar file_;
  ScopedEnvVar log_format_;
  ScopedEnvVar log_components_;
  ScopedEnvVar slow_;
  ScopedEnvVar health_log_interval_;
  ScopedEnvVar workers_;
  ScopedEnvVar max_workers_;
  ScopedEnvVar io_threads_;
  ScopedEnvVar unix_socket_dir_;
  ScopedEnvVar max_conns_;
  ScopedEnvVar stmt_timeout_;
  ScopedEnvVar idle_in_txn_timeout_;
  ScopedEnvVar lock_timeout_;
  ScopedEnvVar lock_escalation_threshold_;
  ScopedEnvVar gc_delay_us_;
  ScopedEnvVar gc_max_batch_size_;
  ScopedEnvVar gc_max_batch_bytes_;
  ScopedEnvVar txn_spill_bytes_;
  ScopedEnvVar txn_max_write_bytes_;
  ScopedEnvVar txn_commit_chunk_bytes_;
  ScopedEnvVar work_mem_;
  ScopedEnvVar max_query_memory_;
  ScopedEnvVar total_memory_budget_;
  ScopedEnvVar graph_index_memory_limit_;
  ScopedEnvVar spatial_index_memory_limit_;
  ScopedEnvVar auto_analyze_interval_;
  ScopedEnvVar partition_maint_interval_;
  ScopedEnvVar append_only_maint_interval_;
  ScopedEnvVar cagg_refresh_interval_;
  ScopedEnvVar auto_analyze_threshold_;
  ScopedEnvVar auto_analyze_scale_;
  ScopedEnvVar block_cache_bytes_;
  ScopedEnvVar write_buffer_bytes_;
  ScopedEnvVar bg_jobs_;
  ScopedEnvVar rate_limit_;
  ScopedEnvVar olap_max_cores_;
  ScopedEnvVar max_parallel_workers_;
  ScopedEnvVar enable_rf_;
  ScopedEnvVar spill_comp_;
  ScopedEnvVar temp_file_limit_;
  ScopedEnvVar spill_io_limit_;
};

// RAII helper creating and cleaning up a unique temporary directory per test.
class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string& suffix) {
    path_ = fs::temp_directory_path() / ("rocksql_p0_test_" + suffix);
    fs::remove_all(path_);
    fs::create_directories(path_);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }

  const fs::path& path() const { return path_; }

 private:
  fs::path path_;
};

CliParseResult RunCli(const std::vector<std::string>& args, DbConfig* cfg) {
  std::vector<const char*> argv;
  argv.reserve(args.size());
  for (const std::string& s : args) {
    argv.push_back(s.c_str());
  }
  return ParseServerConfig(static_cast<int>(argv.size()), argv.data(), cfg);
}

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
// Logging Utilities & Initialization
// -----------------------------------------------------------------------------

TEST(LoggingTest, ParsesLogLevelsCaseInsensitively) {
  EXPECT_EQ(ParseLogLevel("TRACE").value(), LogLevel::TRACE);
  EXPECT_EQ(ParseLogLevel("debug").value(), LogLevel::DEBUG);
  EXPECT_EQ(ParseLogLevel("Info").value(), LogLevel::INFO);
  EXPECT_EQ(ParseLogLevel("WARN").value(), LogLevel::WARN);
  EXPECT_EQ(ParseLogLevel("warning").value(), LogLevel::WARN);
  EXPECT_EQ(ParseLogLevel("ERROR").value(), LogLevel::ERROR);
  EXPECT_EQ(ParseLogLevel("err").value(), LogLevel::ERROR);
  EXPECT_EQ(ParseLogLevel("OFF").value(), LogLevel::OFF);

  auto bad = ParseLogLevel("verbose");
  EXPECT_FALSE(bad.ok());
  EXPECT_EQ(bad.status().sql_state(), SqlState::INVALID_TEXT_REPRESENTATION);
}

TEST(LoggingTest, FormatSqlForLogCollapsesNewlinesAndTruncatesUtf8Safely) {
  EXPECT_EQ(FormatSqlForLog("  SELECT   1,\n\t2\r\nFROM   t  "),
            "SELECT 1, 2 FROM t");

  // Exact `max_len` followed only by trailing whitespace must NOT truncate.
  EXPECT_EQ(FormatSqlForLog("SELECT 123   \r\n", 10), "SELECT 123");

  // ASCII truncation appends "...".
  EXPECT_EQ(FormatSqlForLog("SELECT 1234567890", 10), "SELECT 123...");

  // UTF-8 Chinese characters (3 bytes each) must never be split mid-codepoint.
  const std::string utf8_sql = "SELECT '你好世界测试'";
  // "SELECT '" is 8 bytes; "你" is bytes 8..10; cutting at 10 bytes must drop
  // the incomplete "你" leading/continuation bytes cleanly.
  const std::string truncated = FormatSqlForLog(utf8_sql, 10);
  EXPECT_EQ(truncated, "SELECT '...");
}

TEST(LoggingTest, InitLoggingWritesRotatingFileAndHandlesBadPathsCleanly) {
  ScopedLoggingReset reset_guard;
  ScopedTempDir tmp("log_file");

  // Unwritable path (file under a regular file -> ENOTDIR) must return a Status
  // error without letting `spdlog::spdlog_ex` escape.
  const fs::path blocking_file = tmp.path() / "not_a_dir";
  {
    std::ofstream ofs(blocking_file);
    ofs << "blocker";
  }

  LogConfig bad_cfg;
  bad_cfg.level = "info";
  bad_cfg.file_path = (blocking_file / "rocksql.log").string();
  const Status bad_st = InitLogging(bad_cfg);
  EXPECT_FALSE(bad_st.ok());
  EXPECT_EQ(bad_st.sql_state(), SqlState::INTERNAL_ERROR);

  // Valid file path writes WARN messages immediately via flush_on(warn).
  LogConfig good_cfg;
  good_cfg.level = "info";
  good_cfg.file_path = (tmp.path() / "rocksql.log").string();
  ASSERT_TRUE(InitLogging(good_cfg).ok());

  RSQL_LOG(OPS, WARN, "p0_rotating_sink_probe", KV("key", 42));
  FlushLogging();

  std::ifstream ifs(good_cfg.file_path);
  std::ostringstream contents;
  contents << ifs.rdbuf();
  EXPECT_NE(contents.str().find("[ops] p0_rotating_sink_probe key=42"),
            std::string::npos);
}

// -----------------------------------------------------------------------------
// Live Engine Observability Events
// -----------------------------------------------------------------------------

TEST(LoggingTest, EmitsStructuredDatabaseDdlSlowQueryAndConflictLogs) {
  ScopedLogCapture capture(LogLevel::DEBUG, LogFormat::TEXT);
  ScopedTempDir tmp("engine_logs");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.slow_query_ms =
      1;  // 1 ms threshold to exercise slow_query deterministically.

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession(/*conn_id=*/42);
  auto s2 = db->CreateSession(/*conn_id=*/43);

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE items (id INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO items VALUES (1, 10), (2, 20)").ok());
  ASSERT_TRUE(s1->Execute("ANALYZE items").ok());
  ASSERT_TRUE(s1->Execute("VACUUM").ok());

  // Syntax error (`42601`) must log at DEBUG, NOT WARN.
  auto bad_sql = s1->Execute("SELEC broken");
  EXPECT_FALSE(bad_sql.ok());
  EXPECT_EQ(bad_sql.status().sql_state(), SqlState::SYNTAX_ERROR);

  // Trigger a deterministic MVCC write-write conflict (`40001`), which MUST
  // log at WARN. Under pessimistic row locking, `s1` commits first (releasing
  // the row lock on id=1), and `s2`'s subsequent REPEATABLE READ UPDATE fails
  // immediately with `40001`.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(s2->Execute("BEGIN").ok());
  ASSERT_TRUE(s1->Execute("UPDATE items SET v = 11 WHERE id = 1").ok());
  ASSERT_TRUE(s1->Execute("COMMIT").ok());
  auto conflict = s2->Execute("UPDATE items SET v = 12 WHERE id = 1");
  EXPECT_FALSE(conflict.ok());
  EXPECT_EQ(conflict.status().sql_state(), SqlState::SERIALIZATION_FAILURE);
  ASSERT_TRUE(s2->Execute("ROLLBACK").ok());

  // Exercise Extended Query protocol logging (success + 08P01 bind error).
  ASSERT_TRUE(
      s1->Parse("st1", "SELECT id, v FROM items WHERE id = $1", {23}).ok());
  const Status bad_bind = s1->BindText("p_bad", "st1", {});
  EXPECT_FALSE(bad_bind.ok());
  EXPECT_EQ(bad_bind.sql_state(), SqlState::PROTOCOL_VIOLATION);

  ASSERT_TRUE(s1->BindText("p1", "st1", {std::string("1")}).ok());
  auto portal_res = s1->ExecutePortal("p1", 0);
  ASSERT_TRUE(portal_res.ok()) << portal_res.status().message();

  // Exercise slow-query warning with a small 3-way cross-join (~576k rows)
  // that reliably exceeds 1 ms even under optimized (-O2/RelWithDebInfo) builds
  // while still completing well under 100 ms in Debug builds.
  ASSERT_TRUE(s1->Execute("CREATE TABLE nums (n INT PRIMARY KEY)").ok());
  {
    std::string insert_sql = "INSERT INTO nums VALUES ";
    for (int i = 1; i <= 120; ++i) {
      if (i > 1)
        insert_sql += ", ";
      insert_sql += "(" + std::to_string(i) + ")";
    }
    ASSERT_TRUE(s1->Execute(insert_sql).ok());
  }
  ASSERT_TRUE(s1->Execute("SELECT COUNT(*) FROM nums a CROSS JOIN nums b "
                          "CROSS JOIN (SELECT n FROM nums WHERE n <= 40) c")
                  .ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [ops] database_opened"), std::string::npos);
  EXPECT_NE(logs.find("work_mem_bytes=4194304"), std::string::npos);
  EXPECT_NE(logs.find("[info] [audit]"), std::string::npos);
  EXPECT_NE(logs.find("ddl_create_table conn_id=42"), std::string::npos);
  EXPECT_NE(logs.find("analyze_complete conn_id=42"), std::string::npos);
  EXPECT_NE(logs.find("mvcc_gc trigger=\"vacuum\""), std::string::npos);
  EXPECT_NE(logs.find("query_complete protocol=\"simple\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("query_complete protocol=\"extended\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("query_error protocol=\"simple\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("sqlstate=\"42601\""), std::string::npos);
  EXPECT_NE(logs.find("[warn] [sql]"), std::string::npos);
  EXPECT_NE(logs.find("query_error protocol=\"simple\" conn_id=43"),
            std::string::npos);
  EXPECT_NE(logs.find("sqlstate=\"40001\""), std::string::npos);
  EXPECT_NE(logs.find("query_error protocol=\"extended_bind\" conn_id=42"),
            std::string::npos);
  EXPECT_NE(logs.find("sqlstate=\"08P01\""), std::string::npos);
  EXPECT_NE(logs.find("slow_query protocol=\"simple\" conn_id=42"),
            std::string::npos);
}

TEST(LoggingTest, EmitsValidNdjsonAcrossLiveEngineLifecycle) {
  ScopedLogCapture capture(LogLevel::DEBUG, LogFormat::JSON);
  ScopedTempDir tmp("engine_json_logs");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.slow_query_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession(/*conn_id=*/99);
  ASSERT_TRUE(
      s1->Execute("CREATE TABLE t (id INT PRIMARY KEY, note TEXT)").ok());
  ASSERT_TRUE(
      s1->Execute("INSERT INTO t VALUES (1, 'hello \"quoted\"\nworld')").ok());
  ASSERT_TRUE(s1->Execute("ANALYZE t").ok());
  ASSERT_TRUE(s1->Execute("VACUUM").ok());

  const std::vector<std::string> lines = capture.Lines();
  ASSERT_FALSE(lines.empty());

  bool saw_db_open = false;
  bool saw_ddl = false;
  bool saw_analyze = false;
  bool saw_gc = false;

  for (const std::string& line : lines) {
    auto bin_res = jsonb::ParseTextToBinary(line);
    ASSERT_TRUE(bin_res.ok())
        << "invalid NDJSON emitted by live engine: " << line
        << " err: " << bin_res.status().message();
    const std::string& bin = bin_res.value();

    ASSERT_TRUE(jsonb::BinaryGetField(bin, "ts").has_value());
    ASSERT_TRUE(jsonb::BinaryGetField(bin, "level").has_value());
    ASSERT_TRUE(jsonb::BinaryGetField(bin, "tid").has_value());
    ASSERT_TRUE(jsonb::BinaryGetField(bin, "comp").has_value());
    auto ev_field = jsonb::BinaryGetField(bin, "event");
    ASSERT_TRUE(ev_field.has_value());

    const std::string ev = jsonb::FormatBinaryToText(*ev_field);
    if (ev == "\"database_opened\"")
      saw_db_open = true;
    if (ev == "\"ddl_create_table\"")
      saw_ddl = true;
    if (ev == "\"analyze_complete\"")
      saw_analyze = true;
    if (ev == "\"mvcc_gc\"")
      saw_gc = true;
  }

  EXPECT_TRUE(saw_db_open);
  EXPECT_TRUE(saw_ddl);
  EXPECT_TRUE(saw_analyze);
  EXPECT_TRUE(saw_gc);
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
// Structured Logging v2 Core Tests
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ParsesLogCompFormatAndComponentOverrides) {
  EXPECT_EQ(ParseLogLevel("CRITICAL").value(), LogLevel::CRITICAL);
  EXPECT_EQ(ParseLogLevel("crit").value(), LogLevel::CRITICAL);

  EXPECT_EQ(ParseLogComp("OPS").value(), LogComp::OPS);
  EXPECT_EQ(ParseLogComp("audit").value(), LogComp::AUDIT);
  EXPECT_EQ(ParseLogComp("sql").value(), LogComp::SQL);
  EXPECT_EQ(ParseLogComp("storage").value(), LogComp::STORAGE);
  EXPECT_EQ(ParseLogComp("txn").value(), LogComp::TXN);
  EXPECT_EQ(ParseLogComp("columnar").value(), LogComp::COLUMNAR);
  EXPECT_EQ(ParseLogComp("governance").value(), LogComp::GOVERNANCE);
  EXPECT_EQ(ParseLogComp("exec").value(), LogComp::EXEC);
  EXPECT_EQ(ParseLogComp("optimizer").value(), LogComp::OPTIMIZER);
  EXPECT_FALSE(ParseLogComp("unknown_comp").ok());

  EXPECT_EQ(ParseLogFormat("TEXT").value(), LogFormat::TEXT);
  EXPECT_EQ(ParseLogFormat(" json ").value(), LogFormat::JSON);
  EXPECT_FALSE(ParseLogFormat("yaml").ok());

  // Empty spec yields empty override list cleanly.
  auto empty_res = ParseComponentLogLevels("   ");
  ASSERT_TRUE(empty_res.ok());
  EXPECT_TRUE(empty_res.value().empty());

  // Valid mixed overrides including `default` / `inherit` clear tokens.
  auto valid_res = ParseComponentLogLevels(
      "columnar=debug, TXN = trace , ops=default, sql=inherit");
  ASSERT_TRUE(valid_res.ok()) << valid_res.status().message();
  ASSERT_EQ(valid_res.value().size(), 4u);
  EXPECT_EQ(valid_res.value()[0].comp, LogComp::COLUMNAR);
  EXPECT_EQ(valid_res.value()[0].level, LogLevel::DEBUG);
  EXPECT_EQ(valid_res.value()[1].comp, LogComp::TXN);
  EXPECT_EQ(valid_res.value()[1].level, LogLevel::TRACE);
  EXPECT_EQ(valid_res.value()[2].comp, LogComp::OPS);
  EXPECT_FALSE(valid_res.value()[2].level.has_value());
  EXPECT_EQ(valid_res.value()[3].comp, LogComp::SQL);
  EXPECT_FALSE(valid_res.value()[3].level.has_value());

  // Malformed specs fail with SQLSTATE 22023.
  for (std::string_view bad :
       {"columnar", "=debug", "columnar=", "bad=debug", "columnar=verbose",
        "columnar=debug,", ",columnar=debug"}) {
    auto res = ParseComponentLogLevels(bad);
    EXPECT_FALSE(res.ok()) << "expected failure for: " << bad;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }
}

TEST(LoggingV2Test, ComponentLevelFilteringInheritanceAndLazyEvaluation) {
  ScopedLogCapture cap(LogLevel::INFO, LogFormat::TEXT,
                       "columnar=debug,txn=warn");

  EXPECT_EQ(GetGlobalLogLevel(), LogLevel::INFO);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::OPS), LogLevel::INFO);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::DEBUG);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::TXN), LogLevel::WARN);

  // Disabled call sites must NOT evaluate argument expressions.
  int evaluated = 0;
  auto side_effect = [&]() -> int {
    ++evaluated;
    return 7;
  };
  RSQL_LOG(OPS, DEBUG, "filtered_ops_debug", KV("v", side_effect()));
  RSQL_LOG(TXN, INFO, "filtered_txn_info", KV("v", side_effect()));
  EXPECT_EQ(evaluated, 0);

  // Overridden component emits DEBUG even though global is INFO.
  RSQL_LOG(COLUMNAR, DEBUG, "columnar_debug_hit", KV("v", side_effect()));
  EXPECT_EQ(evaluated, 1);

  // Changing global level updates inheriting components without clobbering
  // explicit per-component overrides.
  SetGlobalLogLevel(LogLevel::WARN);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::OPS), LogLevel::WARN);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::DEBUG);

  ResetComponentLogLevel(LogComp::COLUMNAR);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::WARN);

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 1u);
  EXPECT_EQ(lines[0], "[debug] [columnar] columnar_debug_hit v=7");
}

TEST(LoggingV2Test, StructuredTextAndJsonSerializationEscapesAndValidatesJson) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const double inf_val = std::numeric_limits<double>::infinity();
  const double neg_inf_val = -std::numeric_limits<double>::infinity();
  const std::optional<int> opt_present = 99;
  const std::optional<int> opt_empty = std::nullopt;
  const char* null_cstr = nullptr;
  const std::string tricky = "line1\n\t\"quoted\"\\slash";

  // 1. Verify logfmt TEXT serialization.
  {
    ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::TEXT);
    RSQL_LOG(STORAGE, WARN, "codec_probe", KV("flag", true), KV("neg", -42),
             KV("ch", 'P'), KV("ms", LogFixed2{12.345}), KV("nan_v", nan_val),
             KV("inf_v", inf_val), KV("ninf_v", neg_inf_val),
             KV("opt_ok", opt_present), KV("opt_nil", opt_empty),
             KV("nil_str", null_cstr),
             KV("sqlstate", SqlState::SERIALIZATION_FAILURE), KV("msg", tricky),
             KV("sql", LogSql{"SELECT '你好世界测试'", 10}));

    const std::vector<std::string> lines = cap.Lines();
    ASSERT_EQ(lines.size(), 1u);
    const std::string& line = lines[0];
    EXPECT_EQ(line.find('\n'), std::string::npos);
    EXPECT_NE(line.find("[warn] [storage] codec_probe"), std::string::npos);
    EXPECT_NE(line.find("flag=true"), std::string::npos);
    EXPECT_NE(line.find("neg=-42"), std::string::npos);
    EXPECT_NE(line.find("ch=\"P\""), std::string::npos);
    EXPECT_NE(line.find("ms=12.35"), std::string::npos);
    EXPECT_NE(line.find("nan_v=nan"), std::string::npos);
    EXPECT_NE(line.find("inf_v=inf"), std::string::npos);
    EXPECT_NE(line.find("ninf_v=-inf"), std::string::npos);
    EXPECT_NE(line.find("opt_ok=99"), std::string::npos);
    EXPECT_NE(line.find("opt_nil=null"), std::string::npos);
    EXPECT_NE(line.find("nil_str=\"\""), std::string::npos);
    EXPECT_NE(line.find("sqlstate=\"40001\""), std::string::npos);
    EXPECT_NE(line.find("msg=\"line1 \\\"quoted\\\"\\\\slash\""),
              std::string::npos);
    EXPECT_NE(line.find("sql=\"SELECT '...\""), std::string::npos);
  }

  // 2. Verify flat RFC 8259 NDJSON serialization via `simdjson`-backed JSONB.
  {
    ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::JSON);
    RSQL_LOG(TXN, ERROR, "json_probe", KV("ok", false), KV("count", 123u),
             KV("ms", LogFixed2{3.5}), KV("nan_v", nan_val),
             KV("inf_v", inf_val), KV("ninf_v", neg_inf_val),
             KV("opt_nil", opt_empty), KV("msg", tricky),
             KV("sql", LogSql{"SELECT \"a\"\nFROM t"}));

    const std::vector<std::string> lines = cap.Lines();
    ASSERT_EQ(lines.size(), 1u);
    const std::string& json_line = lines[0];
    EXPECT_EQ(json_line.find('\n'), std::string::npos);

    auto bin_res = jsonb::ParseTextToBinary(json_line);
    ASSERT_TRUE(bin_res.ok()) << "invalid JSON line: " << json_line
                              << " err: " << bin_res.status().message();
    const std::string& bin = bin_res.value();

    auto get_text = [&](std::string_view key) -> std::string {
      auto field = jsonb::BinaryGetField(bin, key);
      EXPECT_TRUE(field.has_value()) << "missing JSON key: " << key;
      return field.has_value() ? jsonb::FormatBinaryToText(*field) : "";
    };

    EXPECT_EQ(get_text("level"), "\"error\"");
    EXPECT_EQ(get_text("comp"), "\"txn\"");
    EXPECT_EQ(get_text("event"), "\"json_probe\"");
    EXPECT_EQ(get_text("ok"), "false");
    EXPECT_EQ(get_text("count"), "123");
    EXPECT_EQ(get_text("ms"), "3.50");
    EXPECT_EQ(get_text("nan_v"), "\"NaN\"");
    EXPECT_EQ(get_text("inf_v"), "\"Infinity\"");
    EXPECT_EQ(get_text("ninf_v"), "\"-Infinity\"");
    EXPECT_EQ(get_text("opt_nil"), "null");
    EXPECT_EQ(get_text("msg"), "\"line1 \\\"quoted\\\"\\\\slash\"");
    EXPECT_EQ(get_text("sql"), "\"SELECT \\\"a\\\" FROM t\"");
    EXPECT_TRUE(jsonb::BinaryGetField(bin, "ts").has_value());
    EXPECT_TRUE(jsonb::BinaryGetField(bin, "tid").has_value());
  }
}

TEST(LoggingV2Test, ScopedLogContextAttachesAndDeduplicatesKeys) {
  ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::JSON);

  {
    const uint64_t qid = NextQueryId();
    EXPECT_GT(qid, 0u);

    ScopedLogContext outer(LogContext{
        .conn_id = 1001,
        .txn_id = 55,
        .query_id = qid,
        .workload_tier = "L0_OLTP",
    });

    RSQL_LOG(EXEC, INFO, "with_context", KV("rows", 10));

    // In-place updates propagate immediately.
    ScopedLogContext::SetTxnId(77);
    ScopedLogContext::SetWorkloadTier("L2_OLAP");
    RSQL_LOG(EXEC, INFO, "after_demote");

    // Explicit `KV("conn_id", ...)` overrides TLS without emitting duplicate
    // `"conn_id"` keys in JSON.
    RSQL_LOG(EXEC, INFO, "explicit_override", KV("conn_id", 2002u));
  }

  // Outside scope, context is restored cleanly to zero.
  EXPECT_EQ(CurrentLogContext().conn_id, 0u);
  EXPECT_EQ(CurrentLogContext().txn_id, 0u);
  EXPECT_EQ(CurrentLogContext().query_id, 0u);
  EXPECT_EQ(CurrentLogContext().workload_tier, nullptr);

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 3u);

  // Verify line 0 carries all 4 correlation fields.
  auto bin0 = jsonb::ParseTextToBinary(lines[0]);
  ASSERT_TRUE(bin0.ok()) << lines[0];
  EXPECT_EQ(jsonb::FormatBinaryToText(
                *jsonb::BinaryGetField(bin0.value(), "conn_id")),
            "1001");
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin0.value(), "txn_id")),
      "55");
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin0.value(), "tier")),
      "\"L0_OLTP\"");

  // Verify line 1 reflects updated txn_id & tier.
  auto bin1 = jsonb::ParseTextToBinary(lines[1]);
  ASSERT_TRUE(bin1.ok()) << lines[1];
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin1.value(), "txn_id")),
      "77");
  EXPECT_EQ(
      jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin1.value(), "tier")),
      "\"L2_OLAP\"");

  // Verify line 2 contains `"conn_id"` exactly once with overridden value 2002.
  const size_t first_pos = lines[2].find("\"conn_id\":");
  ASSERT_NE(first_pos, std::string::npos);
  EXPECT_EQ(lines[2].find("\"conn_id\":", first_pos + 1), std::string::npos);
  auto bin2 = jsonb::ParseTextToBinary(lines[2]);
  ASSERT_TRUE(bin2.ok()) << lines[2];
  EXPECT_EQ(jsonb::FormatBinaryToText(
                *jsonb::BinaryGetField(bin2.value(), "conn_id")),
            "2002");
}

TEST(LoggingV2Test, RateLimiterLogOnceAndLogIfErrorWorkDeterministically) {
  // Deterministic `TryAcquireAt` test (zero sleeps).
  LogRateLimiter rl;
  uint64_t suppressed = 999;
  EXPECT_TRUE(rl.TryAcquireAt(1'000'000'000LL, 1000, &suppressed));
  EXPECT_EQ(suppressed, 0u);

  for (int i = 0; i < 5; ++i) {
    EXPECT_FALSE(rl.TryAcquireAt(1'000'000'000LL + (i + 1) * 100'000'000LL,
                                 1000, &suppressed));
  }

  EXPECT_TRUE(rl.TryAcquireAt(2'100'000'000LL, 1000, &suppressed));
  EXPECT_EQ(suppressed, 5u);

  // Macro integration: `RSQL_LOG_EVERY_N_MS`, `RSQL_LOG_ONCE`, `LogIfError`.
  ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::TEXT);

  for (int i = 0; i < 10; ++i) {
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 60000, "storm_warn", KV("i", i));
    RSQL_LOG_ONCE(OPTIMIZER, WARN, "once_warn", KV("i", i));
  }

  LogIfError(LogComp::STORAGE, LogLevel::WARN, "ok_ignored", Status::Ok());
  LogIfError(LogComp::STORAGE, LogLevel::WARN, "cleanup_failed",
             Status::Error(SqlState::INTERNAL_ERROR, "disk io err"),
             KV("path", "/tmp/x.spill"));

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_NE(lines[0].find("[warn] [governance] storm_warn i=0"),
            std::string::npos);
  EXPECT_NE(lines[1].find("[warn] [optimizer] once_warn i=0"),
            std::string::npos);
  EXPECT_NE(lines[2].find("[warn] [storage] cleanup_failed sqlstate=\"XX000\" "
                          "msg=\"disk io err\" path=\"/tmp/x.spill\""),
            std::string::npos);
}

TEST(LoggingV2Test, DualTrackAsyncJsonPipelineEmergencyFlushAndShutdown) {
  ScopedLoggingReset reset_guard;
  ScopedTempDir tmp("async_json_logs");
  const fs::path log_path = tmp.path() / "server.jsonl";

  LogConfig cfg;
  cfg.level = "info";
  cfg.file_path = log_path.string();
  cfg.format = LogFormat::JSON;
  cfg.component_levels = "columnar=debug";
  cfg.async_mode = true;
  cfg.async_queue_size = 256;
  cfg.flush_interval_sec = 1;

  ASSERT_TRUE(InitLogging(cfg).ok());

  const LogStatsSnapshot before = GetLogStats();
  EXPECT_TRUE(before.async_mode);
  EXPECT_EQ(before.async_queue_size, 256u);

  // `ERROR` bypasses the async queue synchronously with immediate flush, so it
  // must already be readable on disk BEFORE `ShutdownLogging()` or `FlushLogging()`.
  RSQL_LOG(TXN, ERROR, "wal_sync_poisoned_probe", KV("first_ts", 100u));
  {
    std::ifstream ifs(log_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    EXPECT_NE(oss.str().find("wal_sync_poisoned_probe"), std::string::npos);
  }

  // `INFO` and overridden `COLUMNAR` `DEBUG` go through the async pipeline.
  RSQL_LOG(OPS, INFO, "async_info_probe", KV("step", 1));
  RSQL_LOG(COLUMNAR, DEBUG, "async_col_debug_probe", KV("rows", 42));
  RSQL_LOG(OPS, DEBUG, "filtered_out_debug");

  // `ShutdownLogging()` must drain and flush the async queue cleanly and be
  // safe to invoke repeatedly.
  ShutdownLogging();
  ShutdownLogging();

  // Re-initialize in sync mode to verify repeated `InitLogging()` + teardown
  // stays clean under sanitizers.
  LogConfig sync_cfg;
  sync_cfg.level = "info";
  sync_cfg.async_mode = false;
  ASSERT_TRUE(InitLogging(sync_cfg).ok());

  std::ifstream ifs(log_path);
  std::vector<std::string> file_lines;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      file_lines.push_back(line);
    }
  }

  ASSERT_EQ(file_lines.size(), 3u);
  for (const std::string& json_line : file_lines) {
    auto bin_res = jsonb::ParseTextToBinary(json_line);
    ASSERT_TRUE(bin_res.ok()) << "invalid NDJSON in log file: " << json_line
                              << " err: " << bin_res.status().message();
  }

  const std::string joined =
      file_lines[0] + "\n" + file_lines[1] + "\n" + file_lines[2];
  EXPECT_NE(joined.find("\"event\":\"wal_sync_poisoned_probe\""),
            std::string::npos);
  EXPECT_NE(joined.find("\"event\":\"async_info_probe\""), std::string::npos);
  EXPECT_NE(joined.find("\"event\":\"async_col_debug_probe\""),
            std::string::npos);
  EXPECT_EQ(joined.find("filtered_out_debug"), std::string::npos);
}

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

TEST(LoggingV2Test,
     PropagatesLogContextAcrossSchedulerRunParallelAndSubmitAsync) {
  CooperativeSchedulerConfig sched_cfg;
  sched_cfg.compute_cores = 4;
  sched_cfg.olap_max_cores = 4;
  sched_cfg.lazy_start = false;
  CooperativeScheduler sched(sched_cfg);

  ScopedLogCapture cap(LogLevel::DEBUG, LogFormat::JSON);

  const uint64_t qid = NextQueryId();
  {
    ScopedLogContext parent_guard(LogContext{
        .conn_id = 707,
        .txn_id = 888,
        .query_id = qid,
        .workload_tier = "L2_OLAP",
    });

    // 1. `RunParallel` propagates parent `LogContext` to all 4 workers.
    Status par_st = sched.RunParallel(
        4, WorkloadTier::L2_OLAP, []() { return Status::Ok(); },
        [](uint32_t worker_id) {
          RSQL_LOG(EXEC, DEBUG, "parallel_worker_tick", KV("wid", worker_id));
          return Status::Ok();
        });
    ASSERT_TRUE(par_st.ok()) << par_st.message();

    // 2. `SubmitAsync` propagates parent `LogContext` to the async helper.
    std::promise<void> async_done;
    auto fut = async_done.get_future();
    ASSERT_TRUE(sched.SubmitAsync(WorkloadTier::L1_INTERACTIVE,
                                  sched.NextFairKey(), [&async_done]() {
                                    RSQL_LOG(EXEC, DEBUG, "submit_async_tick");
                                    async_done.set_value();
                                  }));
    fut.wait();
  }

  sched.Stop();

  const std::vector<std::string> lines = cap.Lines();
  ASSERT_EQ(lines.size(), 5u);
  for (const std::string& line : lines) {
    auto bin = jsonb::ParseTextToBinary(line);
    ASSERT_TRUE(bin.ok()) << line;
    EXPECT_EQ(jsonb::FormatBinaryToText(
                  *jsonb::BinaryGetField(bin.value(), "conn_id")),
              "707")
        << line;
    EXPECT_EQ(jsonb::FormatBinaryToText(
                  *jsonb::BinaryGetField(bin.value(), "txn_id")),
              "888")
        << line;
    EXPECT_EQ(
        jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin.value(), "qid")),
        std::to_string(qid))
        << line;
    EXPECT_EQ(
        jsonb::FormatBinaryToText(*jsonb::BinaryGetField(bin.value(), "tier")),
        "\"L2_OLAP\"")
        << line;
  }
}

// -----------------------------------------------------------------------------
// Milestone 2: Unified SqlStateLogLevel & Operational Query Error Elevation
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     SqlStateLogLevelClassifiesOperationalInternalAndClientErrors) {
  // Internal invariant failures always map to ERROR.
  EXPECT_EQ(SqlStateLogLevel(SqlState::INTERNAL_ERROR), LogLevel::ERROR);

  // All 12 operational/resource/contention/timeout/protocol SQLSTATEs map to WARN.
  constexpr SqlState kWarnStates[] = {
      SqlState::SERIALIZATION_FAILURE,
      SqlState::DEADLOCK_DETECTED,
      SqlState::DISK_FULL,
      SqlState::OUT_OF_MEMORY,
      SqlState::TOO_MANY_CONNECTIONS,
      SqlState::CONFIGURATION_LIMIT_EXCEEDED,
      SqlState::LOCK_NOT_AVAILABLE,
      SqlState::QUERY_CANCELED,
      SqlState::ADMIN_SHUTDOWN,
      SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
      SqlState::PROTOCOL_VIOLATION,
      SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED,
  };
  for (const SqlState st : kWarnStates) {
    EXPECT_EQ(SqlStateLogLevel(st), LogLevel::WARN)
        << "expected WARN for SQLSTATE " << SqlStateCode(st);
  }

  // Client syntax, binding, constraint, conversion, and unsupported errors map
  // to DEBUG so routine application mistakes do not flood production logs.
  constexpr SqlState kDebugStates[] = {
      SqlState::OK,
      SqlState::SYNTAX_ERROR,
      SqlState::UNDEFINED_TABLE,
      SqlState::UNDEFINED_COLUMN,
      SqlState::UNIQUE_VIOLATION,
      SqlState::FOREIGN_KEY_VIOLATION,
      SqlState::CHECK_VIOLATION,
      SqlState::DIVISION_BY_ZERO,
      SqlState::INVALID_TEXT_REPRESENTATION,
      SqlState::IN_FAILED_SQL_TRANSACTION,
      SqlState::FEATURE_NOT_SUPPORTED,
  };
  for (const SqlState st : kDebugStates) {
    EXPECT_EQ(SqlStateLogLevel(st), LogLevel::DEBUG)
        << "expected DEBUG for SQLSTATE " << SqlStateCode(st);
  }
}

TEST(LoggingV2Test, SessionLogsOperationalErrorsAtWarnUnderDefaultInfo) {
  ScopedTempDir tmp("m2_sqlstate_warn");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.max_query_memory_bytes = 256u * 1024u;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto s1 = db->CreateSession(/*conn_id=*/101);
  auto s2 = db->CreateSession(/*conn_id=*/102);

  ASSERT_TRUE(
      s1->Execute("CREATE TABLE ops_err (id INT PRIMARY KEY, pad TEXT)").ok());
  ASSERT_TRUE(s1->Execute("INSERT INTO ops_err "
                          "SELECT g, repeat('X', 2000) || g::TEXT "
                          "FROM generate_series(1, 250) AS g")
                  .ok());

  // Capture at default production INFO verbosity (DEBUG client errors filtered).
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Client syntax error (42601) must stay at DEBUG and NOT appear at INFO.
  auto syn_res = s1->Execute("SELEC broken_syntax");
  ASSERT_FALSE(syn_res.ok());
  EXPECT_EQ(syn_res.status().sql_state(), SqlState::SYNTAX_ERROR);

  // 2. Query OOM (53200) must surface at WARN under default INFO.
  auto oom_res = s1->Execute(
      "SELECT 1 WHERE (SELECT ARRAY(SELECT pad FROM ops_err)) IS NOT NULL");
  ASSERT_FALSE(oom_res.ok());
  EXPECT_EQ(oom_res.status().sql_state(), SqlState::OUT_OF_MEMORY)
      << oom_res.status().message();

  // 3. Row lock contention NOWAIT (55P03) must surface at WARN under default INFO.
  ASSERT_TRUE(s1->Execute("BEGIN").ok());
  ASSERT_TRUE(
      s1->Execute("SELECT id FROM ops_err WHERE id = 1 FOR UPDATE").ok());
  auto lock_res =
      s2->Execute("SELECT id FROM ops_err WHERE id = 1 FOR UPDATE NOWAIT");
  ASSERT_FALSE(lock_res.ok());
  EXPECT_EQ(lock_res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE)
      << lock_res.status().message();
  ASSERT_TRUE(s1->Execute("ROLLBACK").ok());

  std::vector<std::string> sql_lines;
  for (const std::string& line : capture.Lines()) {
    if (line.find("[sql]") != std::string::npos) {
      sql_lines.push_back(line);
    }
  }
  ASSERT_EQ(sql_lines.size(), 2u) << capture.Joined();

  // Both operational errors must appear at WARN under default INFO, while the
  // client syntax error (42601) is completely filtered out.
  EXPECT_EQ(capture.Joined().find("sqlstate=\"42601\""), std::string::npos);
  EXPECT_EQ(sql_lines[0].find("[warn] [sql] "), 0u) << sql_lines[0];
  EXPECT_NE(sql_lines[0].find("query_error protocol=\"simple\" conn_id=101"),
            std::string::npos)
      << sql_lines[0];
  EXPECT_NE(sql_lines[0].find("sqlstate=\"53200\""), std::string::npos)
      << sql_lines[0];

  EXPECT_EQ(sql_lines[1].find("[warn] [sql] "), 0u) << sql_lines[1];
  EXPECT_NE(sql_lines[1].find("query_error protocol=\"simple\" conn_id=102"),
            std::string::npos)
      << sql_lines[1];
  EXPECT_NE(sql_lines[1].find("sqlstate=\"55P03\""), std::string::npos)
      << sql_lines[1];
}

// -----------------------------------------------------------------------------
// Milestone 2: RocksDB Tee Logger & EventListener Bridge
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     RocksDbTeeLoggerPreservesNativeLogAndEventListenerEmitsFlushLogs) {
  ScopedTempDir tmp("m2_rocksdb_bridge");
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT, "storage=debug");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession(/*conn_id=*/201);
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE rdb_ev (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO rdb_ev VALUES (1, 'alpha'), (2, 'beta')")
          .ok());

  // VACUUM invokes `RocksEngine::CompactData()`, flushing dirty memtables into
  // L0 SSTs and triggering `RocksEventListener::OnFlushCompleted`.
  ASSERT_TRUE(sess->Execute("VACUUM").ok());

  // Native `<data_dir>/LOG` must be preserved by `TeeRocksLogger` and contain
  // RocksDB's startup header/options dump.
  const fs::path native_log = fs::path(cfg.data_dir) / "LOG";
  ASSERT_TRUE(fs::exists(native_log)) << native_log;
  EXPECT_GT(fs::file_size(native_log), 0u);

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[debug] [storage] rocksdb_flush_completed"),
            std::string::npos)
      << logs;
  // RocksDB `InfoLogLevel::HEADER_LEVEL` (value 5) must NEVER be misclassified
  // as `CRITICAL` during startup header emission.
  EXPECT_EQ(logs.find("[critical]"), std::string::npos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 2: WAL Fail-Stop Poisoning, Scheduler & MemoryPool Diagnostics
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, TxnManagerLogsWriteBatchFailureAndWalSyncPoisonedCritical) {
  ScopedTempDir tmp("m2_wal_poison");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = true;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  auto sess = db->CreateSession(/*conn_id=*/301);
  ASSERT_TRUE(sess->Execute("CREATE TABLE wal_t (id INT PRIMARY KEY)").ok());

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Stage 1 WriteBatch failure must log ERROR without poisoning TxnManager.
  db->txn_manager()->SetBeforeWriteBatchHookForTest([](size_t) -> Status {
    return Status::Error(SqlState::DISK_FULL, "injected stage1 write failure");
  });
  auto wb_fail = sess->Execute("INSERT INTO wal_t VALUES (1)");
  db->txn_manager()->SetBeforeWriteBatchHookForTest(nullptr);
  ASSERT_FALSE(wb_fail.ok());
  EXPECT_EQ(wb_fail.status().sql_state(), SqlState::DISK_FULL);

  // Subsequent write still succeeds because Stage 1 failure unwound cleanly.
  ASSERT_TRUE(sess->Execute("INSERT INTO wal_t VALUES (1)").ok());

  // 2. Stage 2 SyncWAL failure must poison TxnManager fail-stop and emit
  //    CRITICAL `wal_sync_poisoned` outside core commit mutexes (exactly once).
  db->txn_manager()->SetBeforeWalSyncHookForTest([](uint64_t) -> Status {
    return Status::Error(SqlState::DISK_FULL, "injected wal sync failure");
  });
  auto wal_fail = sess->Execute("INSERT INTO wal_t VALUES (2)");
  db->txn_manager()->SetBeforeWalSyncHookForTest(nullptr);
  ASSERT_FALSE(wal_fail.ok());
  EXPECT_EQ(wal_fail.status().sql_state(), SqlState::DISK_FULL);

  // A subsequent write fails immediately without re-emitting CRITICAL.
  auto after_poison = sess->Execute("INSERT INTO wal_t VALUES (3)");
  ASSERT_FALSE(after_poison.ok());

  const std::vector<std::string> lines = capture.Lines();
  size_t wb_err_count = 0;
  size_t poison_crit_count = 0;
  for (const std::string& line : lines) {
    if (line.find("[error] [txn]") != std::string::npos &&
        line.find("group_commit_write_batch_failed") != std::string::npos &&
        line.find("injected stage1 write failure") != std::string::npos) {
      ++wb_err_count;
    }
    if (line.find("[critical] [txn]") != std::string::npos &&
        line.find("wal_sync_poisoned") != std::string::npos &&
        line.find("source=\"group_commit\"") != std::string::npos &&
        line.find("injected wal sync failure") != std::string::npos) {
      ++poison_crit_count;
    }
  }
  EXPECT_EQ(wb_err_count, 1u) << capture.Joined();
  EXPECT_EQ(poison_crit_count, 1u) << capture.Joined();
}

TEST(LoggingV2Test,
     SchedulerLogsUncaughtTaskExceptionOnGeneralAndControlLanes) {
  CooperativeSchedulerConfig sched_cfg;
  sched_cfg.compute_cores = 1;
  sched_cfg.olap_max_cores = 1;
  sched_cfg.l0_control_reserved_threads = 1;
  sched_cfg.lazy_start = false;
  CooperativeScheduler sched(sched_cfg);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // Occupy the single general worker so the `L0_TXN_CONTROL` task must run on
  // the dedicated control lane, exercising both `GeneralWorkerLoop` and
  // `ControlWorkerLoop` uncaught-exception handlers deterministically.
  std::promise<void> general_started;
  std::promise<void> release_general;
  std::promise<void> control_started;
  auto release_fut = release_general.get_future();

  ASSERT_TRUE(sched.SubmitAsync(WorkloadTier::L1_INTERACTIVE,
                                sched.NextFairKey(),
                                [&general_started, &release_fut]() {
                                  general_started.set_value();
                                  release_fut.wait();
                                  throw std::runtime_error("boom general lane");
                                }));

  general_started.get_future().wait();

  ASSERT_TRUE(sched.SubmitAsync(WorkloadTier::L0_TXN_CONTROL,
                                sched.NextFairKey(), [&control_started]() {
                                  control_started.set_value();
                                  throw std::runtime_error("boom control lane");
                                }));

  control_started.get_future().wait();
  release_general.set_value();

  // `Stop()` drains all queued tasks and joins worker threads deterministically.
  sched.Stop();

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[error] [governance] scheduler_task_uncaught_exception"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("lane=\"general\" msg=\"boom general lane\""),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("lane=\"control\" msg=\"boom control lane\""),
            std::string::npos)
      << logs;
}

TEST(LoggingV2Test, RootMemoryPoolElasticCacheExceptionRollsBackAndLogsError) {
  constexpr uint64_t kMiB = 1ULL << 20;
  RootMemoryPool pool(/*global_limit_bytes=*/128u * kMiB);
  pool.SetElasticCacheThrottleForTest(std::chrono::milliseconds(0));

  std::atomic<bool> should_throw{false};
  ElasticCacheConfig ecfg;
  ecfg.min_cache_bytes = 16u * kMiB;
  ecfg.max_cache_bytes = 64u * kMiB;
  ecfg.shared_budget_bytes = 64u * kMiB;
  ecfg.resize_fn = [&should_throw](size_t) {
    if (should_throw.load(std::memory_order_acquire)) {
      throw std::runtime_error("injected elastic cache resize failure");
    }
  };
  pool.SetElasticCacheHook(std::move(ecfg));
  ASSERT_EQ(pool.CurrentElasticCacheBytes(), 64u * kMiB);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);
  should_throw.store(true, std::memory_order_release);

  // Reserving 32 MiB drops target cache from 64 MiB -> 32 MiB (>= hysteresis),
  // invoking `resize_fn`. The exception must be caught inside `noexcept`
  // `MaybeAdjustElasticCache()`, rolling back `CurrentElasticCacheBytes()` to
  // 64 MiB and logging ERROR outside `elastic_mu_`.
  ASSERT_TRUE(pool.TryReserve(32u * kMiB, MemoryClass::STANDARD,
                              /*is_spillable=*/true));
  EXPECT_EQ(pool.CurrentElasticCacheBytes(), 64u * kMiB);

  // Release without triggering another throw.
  should_throw.store(false, std::memory_order_release);
  pool.Release(32u * kMiB, MemoryPoolKind::OLAP_SPILLABLE);
  pool.ClearElasticCacheHook();

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[error] [governance] elastic_cache_resize_exception"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("old_bytes=67108864 target_bytes=33554432"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("injected elastic cache resize failure"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 2: Columnar PAX Corruption vs. Self-Healing Rebuild Diagnostics
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ColumnarRecoverOnOpenLogsCorruptPaxErrorBeforeFullRebuild) {
  ScopedTempDir tmp("m2_pax_corrupt");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  // Phase 1: Create a columnar-replicated table, insert rows, flush a durable
  // `.pax` segment to disk, and close the database cleanly.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    auto sess = db->CreateSession(/*conn_id=*/401);
    ASSERT_TRUE(
        sess->Execute("CREATE TABLE pax_corrupt_t (id INT PRIMARY KEY, v TEXT) "
                      "WITH (columnar_mode = 'replica')")
            .ok());
    ASSERT_TRUE(sess->Execute("INSERT INTO pax_corrupt_t VALUES "
                              "(1, 'alpha'), (2, 'beta'), (3, 'gamma')")
                    .ok());
    ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  }

  // Phase 2: Locate the persisted `.pax` file under `<data_dir>/columnar/` and
  // corrupt a byte near the footer to break XXH3 checksum validation.
  fs::path pax_file;
  const fs::path col_root = fs::path(cfg.data_dir) / "columnar";
  ASSERT_TRUE(fs::exists(col_root)) << col_root;
  for (const auto& entry : fs::recursive_directory_iterator(col_root)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pax") {
      pax_file = entry.path();
      break;
    }
  }
  ASSERT_FALSE(pax_file.empty()) << "expected at least one flushed .pax file";

  {
    std::fstream fs_io(pax_file,
                       std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(fs_io.is_open()) << pax_file;
    fs_io.seekg(0, std::ios::end);
    const std::streamoff sz = fs_io.tellg();
    ASSERT_GT(sz, 16);
    const std::streamoff target_pos = sz - 12;
    fs_io.seekg(target_pos, std::ios::beg);
    char byte = 0;
    fs_io.read(&byte, 1);
    byte ^= static_cast<char>(0xFF);
    fs_io.seekp(target_pos, std::ios::beg);
    fs_io.write(&byte, 1);
    fs_io.flush();
    ASSERT_TRUE(fs_io.good());
  }

  // Phase 3: Reopen database at default INFO. `RecoverOnOpen` must emit
  // `ERROR columnar_recovery_corrupt_replica_dir` strictly BEFORE self-healing
  // via `INFO columnar_recovery_full_rebuild`, and all 3 rows remain readable.
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);
  auto reopen_res = Database::Open(cfg);
  ASSERT_TRUE(reopen_res.ok()) << reopen_res.status().message();
  auto reopened = std::move(reopen_res).value();

  auto sess2 = reopened->CreateSession(/*conn_id=*/402);
  auto cnt_res = sess2->Execute("SELECT COUNT(*) FROM pax_corrupt_t");
  ASSERT_TRUE(cnt_res.ok()) << cnt_res.status().message();
  ASSERT_EQ(cnt_res.value().size(), 1u);
  ASSERT_EQ(cnt_res.value()[0].rows.size(), 1u);
  EXPECT_EQ(cnt_res.value()[0].rows[0][0].GetInt8(), 3);

  const std::string logs = capture.Joined();
  const size_t err_pos =
      logs.find("[error] [columnar] columnar_recovery_corrupt_replica_dir");
  const size_t rebuild_pos =
      logs.find("[info] [columnar] columnar_recovery_full_rebuild");
  ASSERT_NE(err_pos, std::string::npos) << logs;
  ASSERT_NE(rebuild_pos, std::string::npos) << logs;
  EXPECT_LT(err_pos, rebuild_pos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: Startup Recovery & Phased Shutdown Visibility
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, EmitsStartupRecoveryAndPhasedShutdownLogs) {
  ScopedTempDir tmp("m3_lifecycle");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();
    auto sess = db->CreateSession(/*conn_id=*/501);
    ASSERT_TRUE(sess->Execute("CREATE TABLE lc_t (id INT PRIMARY KEY)").ok());
  }

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [storage] rocksdb_opened"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [ops] catalog_recovered"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [ops] database_opened"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [ops] database_closed"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("scheduler_ms="), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_flush_ms="), std::string::npos) << logs;
  EXPECT_NE(logs.find("total_ms="), std::string::npos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: LockManager, SSI & ChangeStream Concurrency Diagnostics
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, LockManagerLogsDeadlockTimeoutAndEscalationOutsideLocks) {
  LockManagerConfig lm_cfg;
  lm_cfg.row_lock_escalation_threshold = 3;
  LockManager lm(lm_cfg);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Row-to-table escalation (3 row locks on table_id=7).
  ASSERT_TRUE(lm.Acquire(10, 1001, 7, "k1", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  ASSERT_TRUE(lm.Acquire(10, 1001, 7, "k2", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  ASSERT_TRUE(lm.Acquire(10, 1001, 7, "k3", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  lm.ReleaseAll(10);

  // 2. Lock timeout (`55P03`) emits `WARN lock_timeout`.
  ASSERT_TRUE(lm.Acquire(20, 2001, 8, "row_a", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  auto to_res = lm.Acquire(21, 2002, 8, "row_a", RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                           /*lock_timeout_ms=*/20);
  ASSERT_FALSE(to_res.ok());
  EXPECT_EQ(to_res.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

  // 3. Deadlock (`40P01`) emits `WARN deadlock_detected`.
  ASSERT_TRUE(lm.Acquire(21, 2002, 8, "row_b", RowLockMode::EXCLUSIVE,
                         LockWaitPolicy::BLOCK)
                  .ok());
  std::promise<void> waiter_started;
  std::thread t2([&]() {
    waiter_started.set_value();
    (void)lm.Acquire(21, 2002, 8, "row_a", RowLockMode::EXCLUSIVE,
                     LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                     /*lock_timeout_ms=*/2000);
  });
  waiter_started.get_future().wait();
  // Wait briefly until txn 21 enters the wait queue on `row_a`.
  for (int i = 0; i < 100 && !lm.HasWaiterForHolder(20); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  auto dl_res = lm.Acquire(20, 2001, 8, "row_b", RowLockMode::EXCLUSIVE,
                           LockWaitPolicy::BLOCK, /*activity=*/nullptr,
                           /*lock_timeout_ms=*/2000);
  ASSERT_FALSE(dl_res.ok());
  EXPECT_EQ(dl_res.status().sql_state(), SqlState::DEADLOCK_DETECTED);

  lm.ReleaseAll(20);
  t2.join();
  lm.ReleaseAll(21);

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [txn] lock_escalated txn_id=10 table_id=7"),
            std::string::npos)
      << logs;
  EXPECT_NE(
      logs.find("[warn] [txn] lock_timeout txn_id=21 pid=2002 table_id=8"),
      std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [txn] deadlock_detected victim_txn_id=20"),
            std::string::npos)
      << logs;
}

TEST(LoggingV2Test, ChangeStreamLogsOversizedResetAndResyncRequired) {
  ChangeStreamConfig cs_cfg;
  cs_cfg.max_ring_bytes = 256;
  cs_cfg.max_ring_batches = 4;
  ChangeStream cs(cs_cfg, []() { return uint64_t{10}; });
  auto sub = cs.Subscribe({1});

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  ChangeBatch huge;
  huge.min_commit_ts = 11;
  huge.max_commit_ts = 11;
  ChangeEvent ev;
  ev.table_id = 1;
  ev.commit_ts = 11;
  ev.logical_pk = "k";
  ev.row_payload = std::string(512, 'Z');
  huge.events.push_back(std::move(ev));
  cs.Publish(std::move(huge));

  std::vector<ChangeBatch> polled;
  uint64_t resync_ts = 0;
  EXPECT_EQ(cs.Poll(&sub, /*timeout_ms=*/0, &polled, &resync_ts),
            ChangePollStatus::RESYNC_REQUIRED);

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[warn] [txn] change_stream_oversized_reset"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [txn] change_stream_resync_required"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: MemoryPool, SpillEngine & CooperativeScheduler Governance Logs
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     GovernanceLogsElasticResizeSpillQuotaAndSchedulerQueueFull) {
  constexpr uint64_t kMiB = 1ULL << 20;
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. RootMemoryPool: normal elastic cache resize emits INFO; spillable
  //    STANDARD probe returns false silently (no WARN spam); non-spillable
  //    exhaustion emits WARN.
  {
    RootMemoryPool pool(/*global_limit_bytes=*/64u * kMiB);
    pool.SetElasticCacheThrottleForTest(std::chrono::milliseconds(0));
    ElasticCacheConfig ecfg;
    ecfg.min_cache_bytes = 16u * kMiB;
    ecfg.max_cache_bytes = 64u * kMiB;
    ecfg.shared_budget_bytes = 64u * kMiB;
    ecfg.resize_fn = [](size_t) {
    };
    pool.SetElasticCacheHook(std::move(ecfg));

    ASSERT_TRUE(pool.TryReserve(32u * kMiB, MemoryClass::STANDARD,
                                /*is_spillable=*/true));
    // Spillable probe exceeding remaining cap must NOT spam WARN.
    EXPECT_FALSE(pool.TryReserve(64u * kMiB, MemoryClass::STANDARD,
                                 /*is_spillable=*/true));
    EXPECT_EQ(capture.Joined().find("memory_pool_exhausted"),
              std::string::npos);

    // Non-spillable exhaustion emits WARN.
    EXPECT_FALSE(pool.TryReserve(64u * kMiB, MemoryClass::STANDARD,
                                 /*is_spillable=*/false));
    pool.Release(32u * kMiB, MemoryPoolKind::OLAP_SPILLABLE);
    pool.ClearElasticCacheHook();
  }

  // 2. SpillEngine quota breach emits WARN `spill_quota_exceeded`.
  {
    ScopedTempDir tmp("m3_spill_quota");
    SpillEngineConfig scfg;
    scfg.spill_dir = tmp.path().string();
    scfg.max_disk_bytes = 64u;
    SpillEngine spill(scfg);
    Status qst = spill.TryReserveDiskBytes(128u);
    ASSERT_FALSE(qst.ok());
    EXPECT_EQ(qst.sql_state(), SqlState::DISK_FULL);
  }

  // 3. CooperativeScheduler QUEUE_FULL & ReconfigureLimits logs.
  {
    CooperativeSchedulerConfig ccfg;
    ccfg.compute_cores = 1;
    ccfg.olap_max_cores = 1;
    ccfg.max_threads = 1;
    ccfg.max_queued_tasks = 1;
    ccfg.lazy_start = false;
    CooperativeScheduler sched(ccfg);

    std::promise<void> running;
    std::promise<void> release;
    auto release_fut = release.get_future();
    ASSERT_EQ(sched.TrySubmit(
                  WorkloadTier::L1_INTERACTIVE,
                  [&running, &release_fut]() {
                    running.set_value();
                    release_fut.wait();
                  },
                  sched.NextFairKey()),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    running.get_future().wait();

    ASSERT_EQ(sched.TrySubmit(
                  WorkloadTier::L1_INTERACTIVE, []() {}, sched.NextFairKey()),
              CooperativeScheduler::SubmitStatus::ACCEPTED);
    EXPECT_EQ(sched.TrySubmit(
                  WorkloadTier::L1_INTERACTIVE, []() {}, sched.NextFairKey()),
              CooperativeScheduler::SubmitStatus::QUEUE_FULL);

    ccfg.max_queued_tasks = 8;
    sched.ReconfigureLimits(ccfg);
    release.set_value();
    sched.Stop();
  }

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [governance] elastic_cache_resized"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [governance] memory_pool_exhausted"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [storage] spill_quota_exceeded"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[warn] [governance] scheduler_queue_full"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("[info] [governance] scheduler_limits_reconfigured"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: Columnar Replica Lifecycle Logs
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ColumnarLifecycleLogsBackfillActivateFlushAndDisable) {
  ScopedTempDir tmp("m3_col_lifecycle");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/601);

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE col_lc (id INT PRIMARY KEY, v TEXT)").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO col_lc VALUES (1, 'a'), (2, 'b')").ok());

  ScopedLogCapture capture(LogLevel::DEBUG, LogFormat::TEXT);

  // Enable columnar replica via online backfill -> backfill_started/complete +
  // replica_activated (prebuilt=true).
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE col_lc SET (columnar_mode = 'replica')").ok());

  // Insert post-activation row and force flush -> columnar_delta_flushed.
  ASSERT_TRUE(sess->Execute("INSERT INTO col_lc VALUES (3, 'c')").ok());
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  // TRUNCATE -> retires old replica and activates fresh replacement replica
  // (prebuilt=false).
  ASSERT_TRUE(sess->Execute("TRUNCATE TABLE col_lc").ok());
  ASSERT_TRUE(db->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());

  // Disable columnar replica -> columnar_replica_disabled.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE col_lc SET (columnar_mode = 'none')").ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("[info] [columnar]"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_backfill_started"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_backfill_complete"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_replica_activated"), std::string::npos) << logs;
  EXPECT_NE(logs.find("prebuilt=true"), std::string::npos) << logs;
  EXPECT_NE(logs.find("prebuilt=false"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_delta_flushed"), std::string::npos) << logs;
  EXPECT_NE(logs.find("columnar_replica_disabled"), std::string::npos) << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: DDL, MDL & Admin Audit Trail Logs
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, DdlAlterTableViewsSchemasTruncateAndAdminBackendAuditLogs) {
  ScopedTempDir tmp("m3_ddl_admin_audit");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/701);

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  ASSERT_TRUE(sess->Execute("CREATE SCHEMA audit_s1").ok());
  ASSERT_TRUE(sess->Execute("ALTER SCHEMA audit_s1 RENAME TO audit_s2").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TYPE audit_s2.pair_t AS (a INT, b TEXT)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE audit_s2.t (id INT PRIMARY KEY, v INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO audit_s2.t VALUES (1, 10), (2, 20)").ok());

  // Instant metadata-only ALTER TABLE ADD COLUMN.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t ADD COLUMN tag TEXT DEFAULT 'ok'")
          .ok());

  // Full-rewrite ALTER TABLE ALTER COLUMN TYPE.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t ALTER COLUMN v TYPE BIGINT").ok());

  // Columnar replica toggle audit.
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t SET (columnar_mode = 'replica')")
          .ok());
  ASSERT_TRUE(
      sess->Execute("ALTER TABLE audit_s2.t SET (columnar_mode = 'none')")
          .ok());

  // Views, extended stats, CTAS, TRUNCATE, DROP TABLE, DROP SCHEMA CASCADE.
  ASSERT_TRUE(
      sess->Execute("CREATE VIEW audit_s2.v1 AS SELECT id, v FROM audit_s2.t")
          .ok());
  ASSERT_TRUE(sess->Execute("ALTER VIEW audit_s2.v1 RENAME TO v2").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE STATISTICS audit_s2.st1 ON id, v FROM audit_s2.t")
          .ok());
  ASSERT_TRUE(sess->Execute("DROP STATISTICS audit_s2.st1").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE audit_s2.ctas_t AS SELECT id FROM audit_s2.t")
          .ok());
  ASSERT_TRUE(sess->Execute("TRUNCATE TABLE audit_s2.ctas_t").ok());
  ASSERT_TRUE(sess->Execute("DROP VIEW audit_s2.v2").ok());
  ASSERT_TRUE(sess->Execute("DROP TABLE audit_s2.ctas_t").ok());
  ASSERT_TRUE(sess->Execute("DROP SCHEMA audit_s2 CASCADE").ok());

  // Admin backend cancel/terminate audit (targeting nonexistent PID is safe and
  // still logged with found=false).
  ASSERT_TRUE(sess->Execute("SELECT pg_cancel_backend(999999)").ok());
  ASSERT_TRUE(sess->Execute("SELECT pg_terminate_backend(999999)").ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("ddl_create_schema"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_schema"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_type"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_table"), std::string::npos) << logs;
  EXPECT_NE(logs.find("mode=\"instant\""), std::string::npos) << logs;
  EXPECT_NE(logs.find("mode=\"full_rewrite\""), std::string::npos) << logs;
  EXPECT_NE(logs.find("rows_rewritten=2"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_columnar_replica"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_view"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_alter_view"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_statistics"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_statistics"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_create_table_as"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_truncate"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_view"), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_table"), std::string::npos) << logs;
  EXPECT_NE(logs.find("tables=\"audit_s2.ctas_t\""), std::string::npos) << logs;
  EXPECT_NE(logs.find("ddl_drop_schema"), std::string::npos) << logs;
  EXPECT_NE(logs.find("dropped_tables=1"), std::string::npos) << logs;
  EXPECT_NE(logs.find("admin_cancel_backend target_pid=999999 found=false"),
            std::string::npos)
      << logs;
  EXPECT_NE(logs.find("admin_terminate_backend target_pid=999999 found=false"),
            std::string::npos)
      << logs;
}

// -----------------------------------------------------------------------------
// Milestone 3: Runtime Log GUCs, ReopenLogFile, rocksql_log_stats & Heartbeat
// -----------------------------------------------------------------------------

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

TEST(LoggingV2Test, RuntimeLogGucsLogMinDurationGlobalAdminAndLogStatsView) {
  ScopedTempDir tmp("m3_log_gucs");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.slow_query_ms = 0;
  cfg.log_level = "info";
  cfg.log_components = "";

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/801);

  // Ensure process-global log levels restore cleanly after the test.
  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  auto show_single = [&](const std::string& guc) -> std::string {
    auto r = sess->Execute("SHOW " + guc);
    EXPECT_TRUE(r.ok()) << guc << ": " << r.status().message();
    if (!r.ok() || r.value().empty() || r.value()[0].rows.empty()) {
      return {};
    }
    return r.value()[0].rows[0][0].GetText();
  };

  // 1. `log_min_duration_statement`: starts at -1 when slow_query_ms == 0.
  EXPECT_EQ(show_single("log_min_duration_statement"), "-1");
  ASSERT_TRUE(sess->Execute("SET log_min_duration_statement = 0").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "0");

  capture.Clear();
  ASSERT_TRUE(sess->Execute("SELECT 1").ok());
  EXPECT_NE(capture.Joined().find("slow_query"), std::string::npos)
      << capture.Joined();

  // `SET LOCAL` inside BEGIN ... ROLLBACK reverts cleanly.
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(sess->Execute("SET LOCAL log_min_duration_statement = -1").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "-1");
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "0");

  // Invalid negative threshold rejected with 22023.
  auto bad_dur = sess->Execute("SET log_min_duration_statement = -5");
  ASSERT_FALSE(bad_dur.ok());
  EXPECT_EQ(bad_dur.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 2. `rocksql.log_level` & `rocksql.log_components` (`GLOBAL_ADMIN`).
  ASSERT_TRUE(sess->Execute("SET rocksql.log_level = 'debug'").ok());
  EXPECT_EQ(show_single("rocksql.log_level"), "debug");
  EXPECT_EQ(GetGlobalLogLevel(), LogLevel::DEBUG);

  ASSERT_TRUE(
      sess->Execute("SET rocksql.log_components = 'txn=trace,columnar=warn'")
          .ok());
  EXPECT_EQ(show_single("rocksql.log_components"), "txn=trace,columnar=warn");
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::TXN), LogLevel::TRACE);
  EXPECT_EQ(GetEffectiveLogLevel(LogComp::COLUMNAR), LogLevel::WARN);

  // `SET LOCAL` on GLOBAL_ADMIN MUST be rejected with 55P02 BOTH outside and
  // inside a transaction block.
  auto local_outside = sess->Execute("SET LOCAL rocksql.log_level = 'warn'");
  ASSERT_FALSE(local_outside.ok());
  EXPECT_EQ(local_outside.status().sql_state(),
            SqlState::CANT_CHANGE_RUNTIME_PARAM);

  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  auto local_inside =
      sess->Execute("SET LOCAL rocksql.log_components = 'ops=debug'");
  ASSERT_FALSE(local_inside.ok());
  EXPECT_EQ(local_inside.status().sql_state(),
            SqlState::CANT_CHANGE_RUNTIME_PARAM);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());

  // `RESET ALL` resets USERSET `log_min_duration_statement` to `-1` while
  // preserving process-global `rocksql.log_level` and `rocksql.log_components`.
  ASSERT_TRUE(sess->Execute("RESET ALL").ok());
  EXPECT_EQ(show_single("log_min_duration_statement"), "-1");
  EXPECT_EQ(show_single("rocksql.log_level"), "debug");
  EXPECT_EQ(show_single("rocksql.log_components"), "txn=trace,columnar=warn");

  // 3. `pg_catalog.rocksql_log_stats` live single-row view.
  auto view_res = sess->Execute(
      "SELECT global_level, format, component_levels, async_mode, "
      "async_queue_size, dropped_messages, emitted_info "
      "FROM pg_catalog.rocksql_log_stats");
  ASSERT_TRUE(view_res.ok()) << view_res.status().message();
  ASSERT_EQ(view_res.value().size(), 1u);
  ASSERT_EQ(view_res.value()[0].rows.size(), 1u);
  const auto& row = view_res.value()[0].rows[0];
  EXPECT_EQ(row[0].GetText(), "debug");
  EXPECT_EQ(row[2].GetText(), "txn=trace,columnar=warn");
  EXPECT_GT(row[6].GetInt8(), 0);

  // Explicit `RESET` restores startup `DbConfig` defaults.
  ASSERT_TRUE(sess->Execute("RESET rocksql.log_level").ok());
  ASSERT_TRUE(sess->Execute("RESET rocksql.log_components").ok());
  EXPECT_EQ(show_single("rocksql.log_level"), "info");
  EXPECT_EQ(show_single("rocksql.log_components"), "");
}

TEST(LoggingV2Test, ReopenLogFilePreservesRuntimeLevelsAfterLogrotateRename) {
  ScopedTempDir tmp("m3_reopen_log");
  const std::filesystem::path log_path = tmp.path() / "server.log";
  const std::filesystem::path rotated_path = tmp.path() / "server.log.1";

  ScopeExit restore_levels([]() noexcept {
    SetGlobalLogLevel(LogLevel::INFO);
    ResetAllComponentLogLevels();
  });

  LogConfig cfg;
  cfg.level = "info";
  cfg.file_path = log_path.string();
  cfg.format = LogFormat::JSON;
  cfg.async_mode = true;
  cfg.async_queue_size = 1024;
  cfg.flush_interval_sec = 0;

  ASSERT_TRUE(InitLogging(cfg).ok());

  // Live-tune global & component levels after startup, then write before rotate.
  SetGlobalLogLevel(LogLevel::DEBUG);
  ASSERT_TRUE(ApplyComponentLogLevels("txn=trace").ok());
  RSQL_LOG(OPS, INFO, "before_rotate_marker");
  FlushLogging();

  // Simulate external `logrotate` renaming the active log file.
  std::filesystem::rename(log_path, rotated_path);
  ASSERT_FALSE(std::filesystem::exists(log_path));

  ASSERT_TRUE(ReopenLogFile().ok());
  EXPECT_EQ(GetGlobalLogLevel(), LogLevel::DEBUG);
  EXPECT_EQ(FormatComponentLogLevels(), "txn=trace");

  RSQL_LOG(OPS, DEBUG, "after_rotate_debug_marker");
  FlushLogging();
  ShutdownLogging();

  // Verify the newly opened file exists and contains both `log_reopened` and
  // the post-rotate DEBUG event (proving runtime level survived reopen).
  ASSERT_TRUE(std::filesystem::exists(log_path));
  std::ifstream ifs(log_path);
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      std::istreambuf_iterator<char>());
  EXPECT_NE(content.find("\"event\":\"log_reopened\""), std::string::npos)
      << content;
  EXPECT_NE(content.find("\"event\":\"after_rotate_debug_marker\""),
            std::string::npos)
      << content;
}

TEST(LoggingV2Test, HealthSummarySkipsIdleAndEmitsWhenActiveOrForced) {
  ScopedTempDir tmp("m3_health_summary");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.health_log_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT);

  // 1. Completely idle database (0 sessions, 0 new commits, 0 backlog) skips.
  EXPECT_FALSE(db->EmitHealthSummaryNow(/*force=*/false));
  EXPECT_TRUE(capture.Lines().empty()) << capture.Joined();

  // 2. Forced tick emits complete health_summary snapshot.
  EXPECT_TRUE(db->EmitHealthSummaryNow(/*force=*/true));
  const std::string forced_logs = capture.Joined();
  EXPECT_NE(forced_logs.find("[info] [ops] health_summary"), std::string::npos)
      << forced_logs;
  EXPECT_NE(forced_logs.find("active_conns=0"), std::string::npos)
      << forced_logs;
  EXPECT_NE(forced_logs.find("mem_used_bytes="), std::string::npos)
      << forced_logs;
  EXPECT_NE(forced_logs.find("l0_files="), std::string::npos) << forced_logs;
  EXPECT_NE(forced_logs.find("gc_ts_lag="), std::string::npos) << forced_logs;
  EXPECT_NE(forced_logs.find("dropped_logs="), std::string::npos)
      << forced_logs;

  // 3. Opening a session makes `EmitHealthSummaryNow(false)` emit actively.
  capture.Clear();
  auto sess = db->CreateSession(/*conn_id=*/802);
  EXPECT_TRUE(db->EmitHealthSummaryNow(/*force=*/false));
  EXPECT_NE(capture.Joined().find("active_conns=1"), std::string::npos)
      << capture.Joined();
}

// -----------------------------------------------------------------------------
// Milestone 4: Lock-Free Sharded Flight Recorder, CRITICAL Dump & SQL Export
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     FlightRecorderConcurrentStressWrapAroundAndCriticalAutoDump) {
  ClearFlightRecorderForTest();

  constexpr int kWriters = 8;
  constexpr int kEventsPerWriter = 500;
  std::atomic<bool> stop_readers{false};

  std::vector<std::thread> readers;
  readers.reserve(2);
  for (int r = 0; r < 2; ++r) {
    readers.emplace_back([&]() {
      while (!stop_readers.load(std::memory_order_acquire)) {
        const auto snap = SnapshotFlightRecorder(32);
        for (const FlightRecord& rec : snap) {
          EXPECT_NE(rec.seq, 0u);
        }
      }
    });
  }

  std::vector<std::thread> writers;
  writers.reserve(kWriters);
  for (int w = 0; w < kWriters; ++w) {
    writers.emplace_back([w]() {
      LogContext ctx;
      ctx.conn_id = static_cast<uint32_t>(900 + w);
      ctx.txn_id = static_cast<uint64_t>(1000 + w);
      ctx.query_id = static_cast<uint64_t>(2000 + w);
      ScopedLogContext guard(ctx);

      for (int i = 0; i < kEventsPerWriter; ++i) {
        RecordFlightEvent(LogComp::EXEC, FlightEvent::OP_SPILL_START, w, i,
                          w * 1000 + i);
      }
    });
  }

  for (auto& t : writers) {
    t.join();
  }
  stop_readers.store(true, std::memory_order_release);
  for (auto& t : readers) {
    t.join();
  }

  const auto snap = SnapshotFlightRecorder(64);
  ASSERT_EQ(snap.size(), 64u);
  for (size_t i = 1; i < snap.size(); ++i) {
    EXPECT_GE(snap[i - 1].ts_ns, snap[i].ts_ns);
  }

  // Verify `CRITICAL` triggers automatic Flight Recorder dump without recursion
  // in both TEXT and JSON formats.
  {
    ScopedLogCapture capture(LogLevel::CRITICAL, LogFormat::TEXT);
    RSQL_LOG(TXN, CRITICAL, "flight_recorder_critical_probe", KV("code", 77));
    const std::string logs = capture.Joined();
    EXPECT_NE(logs.find("[critical] [txn] flight_recorder_critical_probe"),
              std::string::npos)
        << logs;
    EXPECT_NE(logs.find("[error] [ops] flight_recorder_dump_begin"),
              std::string::npos)
        << logs;
    EXPECT_NE(logs.find("[error] [ops] flight_recorder_event"),
              std::string::npos)
        << logs;
    EXPECT_NE(logs.find("ev=\"op_spill_start\""), std::string::npos) << logs;
    EXPECT_NE(logs.find("[error] [ops] flight_recorder_dump_end"),
              std::string::npos)
        << logs;
  }

  {
    ScopedLogCapture capture(LogLevel::CRITICAL, LogFormat::JSON);
    RSQL_LOG(TXN, CRITICAL, "flight_recorder_critical_json_probe");
    const std::vector<std::string> lines = capture.Lines();
    ASSERT_GT(lines.size(), 3u);
    for (const std::string& ln : lines) {
      auto parsed = jsonb::ParseTextToBinary(ln);
      EXPECT_TRUE(parsed.ok()) << ln << " -> " << parsed.status().message();
    }
  }
}

TEST(LoggingV2Test, FlightRecorderSqlDumpDiagnosticsAndVirtualViewLockFree) {
  ClearFlightRecorderForTest();
  ScopedTempDir tmp("m4_flight_sql");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/910);

  // `Database::Open` recorded `db_open`; record one extra known event.
  RecordFlightEvent(LogComp::OPTIMIZER, FlightEvent::JOIN_GOO_FALLBACK, 24, 1,
                    999);

  // 1. Default 0-arg `rocksql_dump_diagnostics()`.
  auto dump0 = sess->Execute("SELECT rocksql_dump_diagnostics()");
  ASSERT_TRUE(dump0.ok()) << dump0.status().message();
  ASSERT_EQ(dump0.value()[0].rows.size(), 1u);
  const std::string text0 = dump0.value()[0].rows[0][0].GetText();
  EXPECT_NE(text0.find("=== RockSQL Diagnostics Dump ==="), std::string::npos)
      << text0;
  EXPECT_NE(text0.find("db_open"), std::string::npos) << text0;
  EXPECT_NE(text0.find("join_goo_fallback"), std::string::npos) << text0;

  // 2. Bounded 1-arg `rocksql_dump_diagnostics(1)`.
  auto dump1 = sess->Execute("SELECT rocksql_dump_diagnostics(1)");
  ASSERT_TRUE(dump1.ok()) << dump1.status().message();
  EXPECT_NE(
      dump1.value()[0].rows[0][0].GetText().find("flight_recorder_events=1"),
      std::string::npos);

  // 3. Explicit NULL returns NULL; non-positive returns 22023.
  auto dump_null = sess->Execute("SELECT rocksql_dump_diagnostics(NULL)");
  ASSERT_TRUE(dump_null.ok()) << dump_null.status().message();
  EXPECT_TRUE(dump_null.value()[0].rows[0][0].IsNull());

  auto dump_bad = sess->Execute("SELECT rocksql_dump_diagnostics(0)");
  ASSERT_FALSE(dump_bad.ok());
  EXPECT_EQ(dump_bad.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // 4. Structured 11-column virtual view `pg_catalog.rocksql_flight_recorder`.
  auto view_res = sess->Execute(
      "SELECT seq, ts, tid, comp, event, conn_id, txn_id, query_id, "
      "arg0, arg1, arg2 FROM pg_catalog.rocksql_flight_recorder "
      "WHERE event = 'join_goo_fallback'");
  ASSERT_TRUE(view_res.ok()) << view_res.status().message();
  ASSERT_EQ(view_res.value()[0].rows.size(), 1u);
  const auto& row = view_res.value()[0].rows[0];
  EXPECT_EQ(row[3].GetText(), "optimizer");
  EXPECT_EQ(row[4].GetText(), "join_goo_fallback");
  EXPECT_EQ(row[8].GetInt8(), 24);
  EXPECT_EQ(row[9].GetInt8(), 1);
  EXPECT_EQ(row[10].GetInt8(), 999);
}

// -----------------------------------------------------------------------------
// Milestone 4: Execution Engine Diagnostics (AQE, Spill, Skew)
// -----------------------------------------------------------------------------

TEST(LoggingV2Test, ExecutionDiagnosticsLogsAqeEmptyBuildAndOperatorSpills) {
  ClearFlightRecorderForTest();
  ScopedTempDir tmp("m4_exec_diag");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/920);

  ASSERT_TRUE(sess->Execute("CREATE TABLE exec_big (k INT, pad TEXT)").ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE exec_empty (k INT)").ok());
  // Insert ~1200 rows with wide payload so 64kB work_mem triggers spill
  // deterministically in < 20ms.
  ASSERT_TRUE(sess->Execute("INSERT INTO exec_big "
                            "SELECT g % 50, repeat('x', 200) "
                            "FROM generate_series(1, 1200) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE exec_big").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE exec_empty").ok());

  ASSERT_TRUE(sess->Execute("SET work_mem = '64kB'").ok());
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 0").ok());
  ASSERT_TRUE(sess->Execute("SET enable_nestloop = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_mergejoin = off").ok());
  ASSERT_TRUE(sess->Execute("SET enable_inlj = off").ok());

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT, "exec=debug");

  // 1. AQE-1 empty build skip (`INNER JOIN` against 0-row build table).
  ASSERT_TRUE(sess->Execute("SELECT count(*) FROM exec_big b "
                            "JOIN exec_empty e ON b.k = e.k")
                  .ok());

  // 2. External sort spill (no LIMIT so planner uses full Sort, not TopN).
  ASSERT_TRUE(
      sess->Execute("SELECT k, pad FROM exec_big ORDER BY pad, k").ok());

  // 3. HashAgg spill (wide group keys exceeding 64kB).
  ASSERT_TRUE(sess->Execute("SELECT pad || CAST(k AS TEXT), count(*) "
                            "FROM exec_big GROUP BY pad || CAST(k AS TEXT)")
                  .ok());

  // 4. Window spill (carry wide `pad` column into the partition store).
  ASSERT_TRUE(sess->Execute("SELECT k, pad, count(*) OVER (ORDER BY k) "
                            "FROM exec_big")
                  .ok());

  // 5. HashJoin spill (build carries wide `pad` exceeding 64kB).
  ASSERT_TRUE(
      sess->Execute(
              "SELECT count(*) FROM exec_big a "
              "JOIN exec_big b ON a.k = b.k WHERE a.pad <> '' AND b.pad <> ''")
          .ok());

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("aqe_empty_build_skip"), std::string::npos) << logs;
  EXPECT_NE(logs.find("sort_spill_started"), std::string::npos) << logs;
  EXPECT_NE(logs.find("window_spill_started"), std::string::npos) << logs;
  EXPECT_NE(logs.find("hash_join_spill_started"), std::string::npos) << logs;

  // Verify Flight Recorder captured execution events as well.
  const auto snap = SnapshotFlightRecorder(128);
  bool saw_spill = false;
  bool saw_aqe = false;
  for (const FlightRecord& r : snap) {
    if (r.event == FlightEvent::OP_SPILL_START) {
      saw_spill = true;
    }
    if (r.event == FlightEvent::AQE_EMPTY_BUILD_SKIP) {
      saw_aqe = true;
    }
  }
  EXPECT_TRUE(saw_aqe);
  EXPECT_TRUE(saw_spill);
}

// -----------------------------------------------------------------------------
// Milestone 4: Optimizer & Plan Cache Diagnostics (GOO, Stats, Plan Cache, PSP)
// -----------------------------------------------------------------------------

TEST(LoggingV2Test,
     OptimizerDiagnosticsLogsGooFallbackMissingStatsAndPlanCache) {
  ClearFlightRecorderForTest();
  ScopedTempDir tmp("m4_opt_diag");

  DbConfig cfg;
  cfg.data_dir = (tmp.path() / "db").string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession(/*conn_id=*/925);

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE opt_nostats (k INT PRIMARY KEY, v INT)")
          .ok());
  ASSERT_TRUE(sess->Execute("CREATE TABLE opt_j (id INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE opt_pc (k INT PRIMARY KEY, v INT)").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO opt_pc "
                            "SELECT g, g FROM generate_series(1, 20) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE opt_pc").ok());

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE opt_psp (k INT PRIMARY KEY, skew_col INT)")
          .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE INDEX idx_opt_psp_skew ON opt_psp (skew_col)")
          .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO opt_psp "
                            "SELECT g, CASE WHEN g <= 90 THEN 1 ELSE g END "
                            "FROM generate_series(1, 100) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE opt_psp").ok());

  ScopedLogCapture capture(LogLevel::INFO, LogFormat::TEXT, "optimizer=debug");

  // 1. Missing statistics fallback (`opt_nostats` has never been ANALYZEd).
  ASSERT_TRUE(
      sess->Execute("SELECT count(*) FROM opt_nostats WHERE v > 0").ok());

  // 2. 21-way join exceeds `kMaxDphypNodes (20)` -> GOO + Linearized DP.
  std::string join_sql = "SELECT count(*) FROM opt_j t0";
  for (int i = 1; i <= 20; ++i) {
    join_sql += " JOIN opt_j t" + std::to_string(i) + " ON t" +
                std::to_string(i - 1) + ".id = t" + std::to_string(i) + ".id";
  }
  ASSERT_TRUE(sess->Execute(join_sql).ok());

  // 3. Generic vs Custom mode decision (6 executions via Extended Protocol) +
  //    DDL invalidation.
  ASSERT_TRUE(
      sess->Parse("q_pc", "SELECT count(*) FROM opt_pc WHERE v > $1", {}).ok());
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(sess->BindText("p_pc", "q_pc", {"5"}).ok());
    ASSERT_TRUE(sess->ExecutePortal("p_pc", 0).ok());
    sess->Sync();
  }
  ASSERT_TRUE(sess->Execute("ALTER TABLE opt_pc ADD COLUMN extra INT").ok());
  ASSERT_TRUE(sess->BindText("p_pc", "q_pc", {"5"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_pc", 0).ok());
  sess->Sync();

  // 4. PSP bucket classification, miss, and hit on skewed indexed column.
  ASSERT_TRUE(sess->Parse("q_psp",
                          "SELECT count(*) FROM opt_psp WHERE skew_col = $1",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_psp", "q_psp", {"1"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_psp", 0).ok());
  sess->Sync();
  ASSERT_TRUE(sess->BindText("p_psp", "q_psp", {"1"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("p_psp", 0).ok());
  sess->Sync();

  const std::string logs = capture.Joined();
  EXPECT_NE(logs.find("cost_model_missing_stats_fallback"), std::string::npos)
      << logs;
  EXPECT_NE(logs.find("join_order_goo_fallback"), std::string::npos) << logs;
  EXPECT_NE(logs.find("plan_cache_mode_decision"), std::string::npos) << logs;
  EXPECT_NE(logs.find("plan_cache_invalidated"), std::string::npos) << logs;
  EXPECT_NE(logs.find("psp_bucket_classified"), std::string::npos) << logs;
  EXPECT_NE(logs.find("psp_cache_miss"), std::string::npos) << logs;
  EXPECT_NE(logs.find("psp_cache_hit"), std::string::npos) << logs;

  // Verify Flight Recorder captured both `join_goo_fallback` and
  // `plan_cache_invalidate`.
  const auto snap = SnapshotFlightRecorder(128);
  bool saw_goo = false;
  bool saw_inval = false;
  for (const FlightRecord& r : snap) {
    if (r.event == FlightEvent::JOIN_GOO_FALLBACK) {
      saw_goo = true;
    }
    if (r.event == FlightEvent::PLAN_CACHE_INVALIDATE) {
      saw_inval = true;
    }
  }
  EXPECT_TRUE(saw_goo);
  EXPECT_TRUE(saw_inval);
}

}  // namespace
}  // namespace rocksql
