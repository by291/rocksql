#pragma once

// =============================================================================
// tests/unit/logging_cli_test_helpers.hpp — Shared Logging & CLI Test Helpers
// =============================================================================
//
// Provides RAII logging reset, environment-variable isolation (`ScopedEnvVar`,
// `ScopedClearRocksqlEnv`), temp-dir guards, and CLI11 invocation helpers
// shared across:
//   - `tests/unit/logging_cli_test.cpp`
//   - `tests/unit/logging_core_test.cpp`
//   - `tests/unit/logging_diagnostics_test.cpp`
//
// Strictly free of `<asio/...>` includes to satisfy
// `rocksql_engine_unit_tests` layer isolation.
// =============================================================================

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/obs/logging.hpp"
#include "server/cli_config.hpp"
#include "tests/common/test_db_fixture.hpp"

namespace rocksql::logging_cli_test {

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
  explicit ScopedTempDir(const std::string& suffix)
      : dir_("rocksql_logging_cli_" + suffix) {
    EXPECT_TRUE(dir_.CreateDir());
  }

  const fs::path& path() const { return dir_.path(); }

 private:
  test::ScopedTempDir dir_;
};

inline CliParseResult RunCli(const std::vector<std::string>& args,
                             DbConfig* cfg) {
  std::vector<const char*> argv;
  argv.reserve(args.size());
  for (const std::string& s : args) {
    argv.push_back(s.c_str());
  }
  return ParseServerConfig(static_cast<int>(argv.size()), argv.data(), cfg);
}

}  // namespace rocksql::logging_cli_test
