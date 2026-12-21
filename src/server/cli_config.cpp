// =============================================================================
// server/cli_config.cpp — CLI11-Backed Server Configuration Parser
// =============================================================================

#include "server/cli_config.hpp"

#include <fmt/format.h>
#include <unistd.h>
#include <CLI/CLI.hpp>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <limits>
#include <string>

#include "common/base/text_utils.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {
namespace {

constexpr uint64_t kCliMinAutoMemoryBudgetBytes = 512ULL * 1024ULL * 1024ULL;
constexpr uint64_t kCliDefaultIdleInTxnTimeoutMs = 300000ULL;
constexpr uint64_t kCliDefaultRocksDbRateLimitBytesPerSec =
    100ULL * 1024ULL * 1024ULL;
constexpr uint64_t kCliDefaultTempFileLimitBytes =
    4ULL * 1024ULL * 1024ULL * 1024ULL;

uint64_t AutoDetectTotalMemoryBudgetBytes() noexcept {
  const uint64_t phys = DetectHostPhysicalMemoryBytes();
  if (phys == 0u) {
    return kCliMinAutoMemoryBudgetBytes;
  }
  return std::clamp<uint64_t>(phys / 2u, kCliMinAutoMemoryBudgetBytes,
                              kMaxTotalMemoryBudgetBytes);
}

// CLI11's `_process_env()` skips `add_result()` silently when an environment
// variable fails an attached validator (e.g. `CLI::Range`), leaving
// `opt->count() == 0` and falling back to the default without diagnostics.
// Check that any non-empty range-checked env var was either consumed or
// overridden by CLI/`--config`, failing loudly on out-of-range values.
CliParseResult ValidateUnconsumedEnvVars(
    std::initializer_list<const CLI::Option*> opts) {
  for (const CLI::Option* opt : opts) {
    if (opt == nullptr || opt->count() > 0) {
      continue;
    }
    const std::string env_name = opt->get_envname();
    if (env_name.empty()) {
      continue;
    }
    const char* raw_val = std::getenv(env_name.c_str());
    if (raw_val != nullptr && raw_val[0] != '\0') {
      return CliParseResult{
          .status = CliParseStatus::ERROR,
          .message = fmt::format(
              "Invalid value '{}' for environment variable {} ({})\n"
              "Run with --help for usage.",
              raw_val, env_name, opt->get_name()),
      };
    }
  }
  return CliParseResult{.status = CliParseStatus::OK};
}

}  // namespace

uint64_t DetectHostPhysicalMemoryBytes() noexcept {
#if defined(__APPLE__)
  uint64_t mem_bytes = 0;
  size_t len = sizeof(mem_bytes);
  if (::sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 &&
      len == sizeof(mem_bytes) && mem_bytes > 0u) {
    return mem_bytes;
  }
#endif
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long page_size = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    const uint64_t p = static_cast<uint64_t>(pages);
    const uint64_t ps = static_cast<uint64_t>(page_size);
    if (p <= std::numeric_limits<uint64_t>::max() / ps) {
      return p * ps;
    }
  }
#endif
  return 0u;
}

CliParseResult ParseServerConfig(int argc, const char* const* argv,
                                 DbConfig* out_config) {
  if (out_config == nullptr) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = "internal error: null DbConfig passed to ParseServerConfig",
    };
  }

  DbConfig cfg;

  // Standalone `rocksql-server` CLI applies safe out-of-the-box HTAP
  // governance defaults before parsing CLI/env/`--config` overrides (all remain
  // `0` in embedded `DbConfig{}` so C++ unit tests stay deterministic).
  cfg.total_memory_budget_bytes = AutoDetectTotalMemoryBudgetBytes();
  cfg.idle_in_transaction_timeout_ms = kCliDefaultIdleInTxnTimeoutMs;
  cfg.rocksdb_rate_limit_bytes_per_sec = kCliDefaultRocksDbRateLimitBytesPerSec;
  cfg.temp_file_limit_bytes = kCliDefaultTempFileLimitBytes;
  cfg.auto_analyze_interval_ms = 5000;
  cfg.partition_maintenance_interval_ms = 10000;
  cfg.append_only_maintenance_interval_ms = 1000;
  cfg.cagg_refresh_interval_ms = kDefaultCaggRefreshIntervalMs;
  cfg.unix_socket_dir = "/tmp";
  cfg.log_async = true;
  cfg.health_log_interval_ms = 60000;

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
  CLI::Option* opt_port =
      app.add_option("--port", port_value, "TCP listen port (0..65535)")
          ->envname("ROCKSQL_PORT")
          ->check(CLI::Range(0u, 65535u))
          ->capture_default_str();

  CLI::Option* opt_io_threads =
      app.add_option("--io-threads", cfg.io_threads,
                     "Number of Asio network I/O reactor threads (0 = auto, "
                     "range 0..64)")
          ->envname("ROCKSQL_IO_THREADS")
          ->check(CLI::Range(uint32_t{0}, kMaxIoThreads))
          ->capture_default_str();

  CLI::Option* opt_unix_socket_dir =
      app.add_option("--unix-socket-dir", cfg.unix_socket_dir,
                     "Directory for Unix domain socket listener (empty "
                     "disables UDS)")
          ->envname("ROCKSQL_UNIX_SOCKET_DIR")
          ->capture_default_str();

  app.add_option("--data-dir", cfg.data_dir, "RocksDB data directory")
      ->envname("ROCKSQL_DATA_DIR")
      ->capture_default_str();

  app.add_option("--sync-wal", cfg.sync_wal, "Sync WAL on commits: true|false")
      ->envname("ROCKSQL_SYNC_WAL")
      ->capture_default_str();

  app.add_option("--gc-interval-ms", cfg.gc_interval_ms,
                 "Background MVCC GC interval in ms (0 disables)")
      ->envname("ROCKSQL_GC_INTERVAL_MS")
      ->capture_default_str();

  CLI::Option* opt_log_level =
      app.add_option("--log-level", cfg.log_level,
                     "Log verbosity: trace|debug|info|warn|error|critical|off")
          ->envname("ROCKSQL_LOG_LEVEL")
          ->check(CLI::IsMember({"trace", "debug", "info", "warn", "warning",
                                 "error", "err", "critical", "crit", "off"},
                                CLI::ignore_case))
          ->capture_default_str();

  app.add_option("--log-file", cfg.log_file,
                 "Optional rotating log file path (stderr only when empty)")
      ->envname("ROCKSQL_LOG_FILE");

  CLI::Option* opt_log_format =
      app.add_option("--log-format", cfg.log_format,
                     "Structured log output format: text|json")
          ->envname("ROCKSQL_LOG_FORMAT")
          ->check(CLI::IsMember({"text", "json"}, CLI::ignore_case))
          ->capture_default_str();

  app.add_option("--log-components", cfg.log_components,
                 "Comma-separated per-component log level overrides "
                 "(e.g. columnar=debug,txn=trace)")
      ->envname("ROCKSQL_LOG_COMPONENTS");

  app.add_option("--slow-query-ms", cfg.slow_query_ms,
                 "Slow-query warning threshold in ms (0 disables)")
      ->envname("ROCKSQL_SLOW_QUERY_MS")
      ->capture_default_str();

  constexpr uint64_t kMaxHealthLogIntervalMs = 86'400'000ULL;
  CLI::Option* opt_health_log_interval =
      app.add_option("--health-log-interval-ms", cfg.health_log_interval_ms,
                     "Active-only health_summary log interval in ms "
                     "(0 disables, max 86400000)")
          ->envname("ROCKSQL_HEALTH_LOG_INTERVAL_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxHealthLogIntervalMs))
          ->capture_default_str();

  app.add_option("--worker-threads", cfg.worker_threads,
                 "Query execution worker pool threads (0 = auto)")
      ->envname("ROCKSQL_WORKER_THREADS")
      ->capture_default_str();

  // Cap `--max-worker-threads` to [0, 4096] so misconfigured deployments fail
  // fast instead of spawning runaway OS thread counts under lock contention
  // (`0` auto-selects `max(worker_threads * 8, 64)`).
  constexpr uint32_t kMaxWorkerThreadsCeiling = 4096U;
  CLI::Option* opt_max_worker_threads =
      app.add_option("--max-worker-threads", cfg.max_worker_threads,
                     "Max general worker pool threads including compensation "
                     "(0 = auto)")
          ->envname("ROCKSQL_MAX_WORKER_THREADS")
          ->check(CLI::Range(uint32_t{0}, kMaxWorkerThreadsCeiling))
          ->capture_default_str();

  app.add_option("--max-connections", cfg.max_connections,
                 "Maximum concurrent client connections (0 = unlimited)")
      ->envname("ROCKSQL_MAX_CONNECTIONS")
      ->capture_default_str();

  // Timeout GUCs share PostgreSQL's `[0, kMaxPgTimeoutMs]` (`INT32_MAX` ms)
  // millisecond ceiling so CLI/TOML defaults map 1:1 into `Session` GUCs.
  CLI::Option* opt_statement_timeout =
      app.add_option("--statement-timeout-ms", cfg.statement_timeout_ms,
                     "Default per-statement timeout in ms (0 disables)")
          ->envname("ROCKSQL_STATEMENT_TIMEOUT_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxPgTimeoutMs))
          ->capture_default_str();

  CLI::Option* opt_idle_in_txn_timeout =
      app.add_option(
             "--idle-in-transaction-timeout-ms",
             cfg.idle_in_transaction_timeout_ms,
             "Default idle-in-transaction timeout in ms (default 300000, "
             "0 disables)")
          ->envname("ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxPgTimeoutMs))
          ->capture_default_str();

  CLI::Option* opt_lock_timeout =
      app.add_option("--lock-timeout-ms", cfg.lock_timeout_ms,
                     "Default lock wait timeout in ms (0 disables)")
          ->envname("ROCKSQL_LOCK_TIMEOUT_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxPgTimeoutMs))
          ->capture_default_str();

  CLI::Option* opt_lock_escalation_threshold =
      app.add_option(
             "--lock-escalation-threshold", cfg.lock_escalation_threshold,
             "Per-(txn, table) row-lock count before non-blocking row-to-table "
             "escalation (0 disables, max 10000000)")
          ->envname("ROCKSQL_LOCK_ESCALATION_THRESHOLD")
          ->check(CLI::Range(uint64_t{0}, kMaxLockEscalationThreshold))
          ->capture_default_str();

  // Group-commit bounds keep WAL batching responsive and memory-bounded:
  //   - delay_us in [0, 1_000_000]: caps single-commit coalescing wait at 1 s.
  //   - max_batch_size in [1, 10_000]: prevents degenerate 0-sized batches or
  //     unbounded leader validation loops.
  //   - max_batch_bytes in [1, 1 GiB]: caps merged WriteBatch memory footprint
  //     while still allowing single oversized transactions to commit solo.
  constexpr uint64_t kMaxGroupCommitDelayUs = 1000000ULL;
  constexpr uint32_t kMaxGroupCommitBatchSize = 10000U;
  constexpr uint64_t kMaxGroupCommitBatchBytes = 1024ULL * 1024ULL * 1024ULL;

  CLI::Option* opt_gc_delay =
      app.add_option("--group-commit-delay-us", cfg.group_commit_delay_us,
                     "Leader coalescing wait window in us (0 = no wait)")
          ->envname("ROCKSQL_GROUP_COMMIT_DELAY_US")
          ->check(CLI::Range(uint64_t{0}, kMaxGroupCommitDelayUs))
          ->capture_default_str();

  CLI::Option* opt_gc_batch_size =
      app.add_option("--group-commit-max-batch-size",
                     cfg.group_commit_max_batch_size,
                     "Max DML transactions coalesced into one WriteBatch")
          ->envname("ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE")
          ->check(CLI::Range(uint32_t{1}, kMaxGroupCommitBatchSize))
          ->capture_default_str();

  CLI::Option* opt_gc_batch_bytes =
      app.add_option("--group-commit-max-batch-bytes",
                     cfg.group_commit_max_batch_bytes,
                     "Soft byte limit per coalesced WriteBatch")
          ->envname("ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{1}, kMaxGroupCommitBatchBytes))
          ->capture_default_str();

  // Per-transaction memory governance bounds:
  //   - txn_buffer_spill_bytes in [0, 1 GiB]: 0 disables automatic spill;
  //     default 16 MiB bounds resident heap while avoiding temp-file syscalls
  //     on small transactions.
  //   - txn_max_write_bytes in [0, 64 GiB]: 0 (default) disables the hard
  //     write cap so large transactions stream in bounded chunks; any explicit
  //     non-zero value enforces SQLSTATE 53400.
  //   - txn_commit_chunk_bytes in [64 KiB, 1 GiB]: target WriteBatch chunk
  //     ceiling for large streaming DML & DDL commits (default 16 MiB).
  constexpr uint64_t kMaxTxnBufferSpillBytes = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kMaxTxnMaxWriteBytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;

  CLI::Option* opt_txn_spill_bytes =
      app.add_option("--txn-buffer-spill-bytes", cfg.txn_buffer_spill_bytes,
                     "Per-txn resident buffer threshold before spilling to "
                     "disk (0 disables)")
          ->envname("ROCKSQL_TXN_BUFFER_SPILL_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxTxnBufferSpillBytes))
          ->capture_default_str();

  CLI::Option* opt_txn_max_write_bytes =
      app.add_option("--txn-max-write-bytes", cfg.txn_max_write_bytes,
                     "Hard per-txn active write payload limit in bytes "
                     "(0 disables)")
          ->envname("ROCKSQL_TXN_MAX_WRITE_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxTxnMaxWriteBytes))
          ->capture_default_str();

  CLI::Option* opt_txn_commit_chunk_bytes =
      app.add_option("--txn-commit-chunk-bytes", cfg.txn_commit_chunk_bytes,
                     "Target per-chunk WriteBatch byte limit for large "
                     "streaming commits (64KiB..1GiB)")
          ->envname("ROCKSQL_TXN_COMMIT_CHUNK_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(kMinTxnCommitChunkBytes, kMaxTxnCommitChunkBytes))
          ->capture_default_str();

  // Query-operator memory governance bounds:
  //   - work_mem_bytes in [64 KiB, 1 GiB]: per-operator memory budget before
  //     spilling `Sort` / `Distinct` / `HashAgg` / `HashJoin` to disk.
  //   - max_query_memory_bytes in [0, 64 GiB]: optional instance-wide ceiling
  //     across all concurrent sessions (0 = unlimited).
  CLI::Option* opt_work_mem =
      app.add_option("--work-mem", cfg.work_mem_bytes,
                     "Default per-operator work_mem in bytes (64KiB..1GiB)")
          ->envname("ROCKSQL_WORK_MEM")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(kMinWorkMemBytes, kMaxWorkMemBytes))
          ->capture_default_str();

  CLI::Option* opt_max_query_memory =
      app.add_option("--max-query-memory", cfg.max_query_memory_bytes,
                     "Instance-wide resident query memory limit in bytes "
                     "(0 = unlimited)")
          ->envname("ROCKSQL_MAX_QUERY_MEMORY")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxQueryMemoryBytes))
          ->capture_default_str();

  CLI::Option* opt_total_memory_budget =
      app.add_option(
             "--total-memory-budget", cfg.total_memory_budget_bytes,
             "Unified instance memory budget coordinating RocksDB "
             "caches and query memory (default RAM/2 in 512MiB..144GiB, "
             "0 = independent knobs, explicit range 32MiB..144GiB)")
          ->envname("ROCKSQL_TOTAL_MEMORY_BUDGET")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxTotalMemoryBudgetBytes))
          ->capture_default_str();

  CLI::Option* opt_graph_index_memory_limit =
      app.add_option(
             "--graph-index-memory-limit", cfg.graph_index_memory_budget_bytes,
             "Memory sub-cap for resident native CSR/CSC graph indexes in "
             "bytes (0 = auto 25% of OLAP memory budget / unlimited)")
          ->envname("ROCKSQL_GRAPH_INDEX_MEMORY_LIMIT")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxTotalMemoryBudgetBytes))
          ->capture_default_str();

  CLI::Option* opt_spatial_index_memory_limit =
      app.add_option(
             "--spatial-index-memory-limit",
             cfg.spatial_index_memory_budget_bytes,
             "Memory sub-cap for resident native STR-Tree spatial indexes in "
             "bytes (0 = auto 25% of OLAP memory budget / unlimited)")
          ->envname("ROCKSQL_SPATIAL_INDEX_MEMORY_LIMIT")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxTotalMemoryBudgetBytes))
          ->capture_default_str();

  // Standalone `rocksql-server` enables background `AUTO-ANALYZE` by default
  // (`5000` ms polling interval; `0` disables).
  constexpr uint64_t kMaxAutoAnalyzeIntervalMs = 3600000;
  constexpr uint64_t kMaxAutoAnalyzeThreshold = 100000000;

  CLI::Option* opt_auto_analyze_interval =
      app.add_option("--auto-analyze-interval-ms", cfg.auto_analyze_interval_ms,
                     "Background AUTO-ANALYZE polling interval in ms "
                     "(0 disables)")
          ->envname("ROCKSQL_AUTO_ANALYZE_INTERVAL_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxAutoAnalyzeIntervalMs))
          ->capture_default_str();

  CLI::Option* opt_partition_maint_interval =
      app.add_option("--partition-maintenance-interval-ms",
                     cfg.partition_maintenance_interval_ms,
                     "Background partition lifecycle maintenance polling "
                     "interval in ms (0 disables)")
          ->envname("ROCKSQL_PARTITION_MAINTENANCE_INTERVAL_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxAutoAnalyzeIntervalMs))
          ->capture_default_str();

  CLI::Option* opt_append_only_maint_interval =
      app.add_option("--append-only-maintenance-interval-ms",
                     cfg.append_only_maintenance_interval_ms,
                     "Background APPEND_ONLY (PAX) maintenance polling "
                     "interval in ms (0 disables)")
          ->envname("ROCKSQL_APPEND_ONLY_MAINTENANCE_INTERVAL_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxAutoAnalyzeIntervalMs))
          ->capture_default_str();

  CLI::Option* opt_cagg_refresh_interval =
      app.add_option("--cagg-refresh-interval-ms", cfg.cagg_refresh_interval_ms,
                     "Background continuous aggregate refresh polling "
                     "interval in ms (0 disables)")
          ->envname("ROCKSQL_CAGG_REFRESH_INTERVAL_MS")
          ->check(CLI::Range(int64_t{0}, kMaxCaggRefreshIntervalMs))
          ->capture_default_str();

  CLI::Option* opt_auto_analyze_threshold =
      app.add_option("--auto-analyze-threshold", cfg.auto_analyze_threshold,
                     "Minimum committed row modifications before AUTO-ANALYZE")
          ->envname("ROCKSQL_AUTO_ANALYZE_THRESHOLD")
          ->check(CLI::Range(uint64_t{1}, kMaxAutoAnalyzeThreshold))
          ->capture_default_str();

  CLI::Option* opt_auto_analyze_scale =
      app.add_option("--auto-analyze-scale-factor",
                     cfg.auto_analyze_scale_factor,
                     "Fraction of table rows added to AUTO-ANALYZE threshold")
          ->envname("ROCKSQL_AUTO_ANALYZE_SCALE_FACTOR")
          ->check(CLI::Range(0.0, 10.0))
          ->capture_default_str();

  // HTAP storage cache, write-buffer, background job, and OLAP concurrency
  // isolation knobs.
  CLI::Option* opt_block_cache_bytes =
      app.add_option("--block-cache-bytes", cfg.block_cache_bytes,
                     "RocksDB shared LRU block cache budget in bytes "
                     "(0 = 128MiB default, range 1MiB..64GiB)")
          ->envname("ROCKSQL_BLOCK_CACHE_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxBlockCacheBytes))
          ->capture_default_str();

  CLI::Option* opt_rocksdb_write_buffer_bytes =
      app.add_option("--rocksdb-write-buffer-bytes",
                     cfg.rocksdb_write_buffer_bytes,
                     "RocksDB shared WriteBufferManager budget in bytes "
                     "(0 = 64MiB default, range 4MiB..16GiB)")
          ->envname("ROCKSQL_ROCKSDB_WRITE_BUFFER_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxRocksDbWriteBufferBytes))
          ->capture_default_str();

  CLI::Option* opt_rocksdb_background_jobs =
      app.add_option("--rocksdb-background-jobs",
                     cfg.rocksdb_max_background_jobs,
                     "RocksDB background flush/compaction jobs (0 = auto)")
          ->envname("ROCKSQL_ROCKSDB_BACKGROUND_JOBS")
          ->check(CLI::Range(uint32_t{0}, kMaxRocksDbBackgroundJobs))
          ->capture_default_str();

  CLI::Option* opt_rocksdb_rate_limit =
      app.add_option("--rocksdb-rate-limit-bytes-per-sec",
                     cfg.rocksdb_rate_limit_bytes_per_sec,
                     "RocksDB background flush/compaction write rate limit in "
                     "bytes/sec (default 100MiB, 0 disables)")
          ->envname("ROCKSQL_ROCKSDB_RATE_LIMIT_BYTES_PER_SEC")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxRocksDbRateLimitBytesPerSec))
          ->capture_default_str();

  CLI::Option* opt_olap_max_cores =
      app.add_option("--olap-max-cores", cfg.olap_max_cores,
                     "Hard compute-core cap for L2_OLAP queries, AUTO-ANALYZE, "
                     "and parallel fanout (0 = auto, range 0..64)")
          ->envname("ROCKSQL_OLAP_MAX_CORES")
          ->check(CLI::Range(uint32_t{0}, kMaxOlapMaxCoresCeiling))
          ->capture_default_str();

  CLI::Option* opt_max_parallel_workers_per_gather =
      app.add_option("--max-parallel-workers-per-gather",
                     cfg.max_parallel_workers_per_gather,
                     "Default session max_parallel_workers_per_gather "
                     "(range 0..64)")
          ->envname("ROCKSQL_MAX_PARALLEL_WORKERS_PER_GATHER")
          ->check(CLI::Range(uint32_t{0}, kMaxParallelWorkersPerGather))
          ->capture_default_str();

  app.add_option("--enable-runtime-filter", cfg.enable_runtime_filter,
                 "Enable runtime filter pushdown by default: true|false")
      ->envname("ROCKSQL_ENABLE_RUNTIME_FILTER")
      ->capture_default_str();

  std::string spill_compression_str =
      std::string(SpillCompressionCodecName(cfg.default_spill_compression));
  CLI::Option* opt_spill_compression =
      app.add_option("--spill-compression", spill_compression_str,
                     "Default spill compression codec: lz4|zstd|none|off")
          ->envname("ROCKSQL_SPILL_COMPRESSION")
          ->check(
              CLI::IsMember({"none", "off", "lz4", "zstd"}, CLI::ignore_case))
          ->capture_default_str();

  CLI::Option* opt_temp_file_limit =
      app.add_option("--temp-file-limit", cfg.temp_file_limit_bytes,
                     "Max cumulative temporary spill disk bytes across "
                     "queries and txns (default 4GiB, 0 = unlimited, "
                     "max 1TiB)")
          ->envname("ROCKSQL_TEMP_FILE_LIMIT")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxTempFileLimitBytes))
          ->capture_default_str();

  CLI::Option* opt_spill_io_limit =
      app.add_option("--spill-io-limit-bytes-per-sec",
                     cfg.spill_io_limit_bytes_per_sec,
                     "Write rate limit for spill files in bytes/sec "
                     "(0 = unlimited, max 10GiB/s)")
          ->envname("ROCKSQL_SPILL_IO_LIMIT_BYTES_PER_SEC")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{0}, kMaxSpillIoLimitBytesPerSec))
          ->capture_default_str();

  // Sandboxed server-side COPY file directory & Excel `.xlsx` size ceiling.
  app.add_option("--copy-dir", cfg.copy_allowed_dir,
                 "Allowed root directory for server-side COPY TO/FROM file "
                 "paths (empty disables server-side file COPY; STDIN/STDOUT "
                 "wire COPY is always enabled)")
      ->envname("ROCKSQL_COPY_DIR")
      ->capture_default_str();

  CLI::Option* opt_copy_max_xlsx_bytes =
      app.add_option("--copy-max-xlsx-bytes", cfg.copy_max_xlsx_bytes,
                     "Maximum staged Excel .xlsx COPY payload / XML bytes "
                     "(default 128MiB, range 1MiB..4GiB)")
          ->envname("ROCKSQL_COPY_MAX_XLSX_BYTES")
          ->transform(CLI::AsSizeValue(false))
          ->check(CLI::Range(uint64_t{1024ULL * 1024ULL}, kMaxCopyMaxXlsxBytes))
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

  CliParseResult env_check =
      ValidateUnconsumedEnvVars({opt_port,
                                 opt_io_threads,
                                 opt_log_level,
                                 opt_log_format,
                                 opt_health_log_interval,
                                 opt_max_worker_threads,
                                 opt_statement_timeout,
                                 opt_idle_in_txn_timeout,
                                 opt_lock_timeout,
                                 opt_lock_escalation_threshold,
                                 opt_gc_delay,
                                 opt_gc_batch_size,
                                 opt_gc_batch_bytes,
                                 opt_txn_spill_bytes,
                                 opt_txn_max_write_bytes,
                                 opt_txn_commit_chunk_bytes,
                                 opt_work_mem,
                                 opt_max_query_memory,
                                 opt_total_memory_budget,
                                 opt_graph_index_memory_limit,
                                 opt_spatial_index_memory_limit,
                                 opt_auto_analyze_interval,
                                 opt_partition_maint_interval,
                                 opt_append_only_maint_interval,
                                 opt_cagg_refresh_interval,
                                 opt_auto_analyze_threshold,
                                 opt_auto_analyze_scale,
                                 opt_block_cache_bytes,
                                 opt_rocksdb_write_buffer_bytes,
                                 opt_rocksdb_background_jobs,
                                 opt_rocksdb_rate_limit,
                                 opt_olap_max_cores,
                                 opt_max_parallel_workers_per_gather,
                                 opt_spill_compression,
                                 opt_temp_file_limit,
                                 opt_spill_io_limit,
                                 opt_copy_max_xlsx_bytes});
  if (env_check.status != CliParseStatus::OK) {
    return env_check;
  }

  // `CLI11::_process_env()` skips empty environment variable values, leaving
  // `opt_unix_socket_dir->count() == 0` when `ROCKSQL_UNIX_SOCKET_DIR=""`.
  // Check explicitly so an empty env var disables the UDS listener cleanly.
  if (opt_unix_socket_dir->count() == 0) {
    const char* uds_env = std::getenv("ROCKSQL_UNIX_SOCKET_DIR");
    if (uds_env != nullptr && uds_env[0] == '\0') {
      cfg.unix_socket_dir.clear();
    }
  }

  // Suppress the auto `RAM/2` total-memory budget whenever the user explicitly
  // supplies manual sub-budgets (`--block-cache-bytes`,
  // `--rocksdb-write-buffer-bytes`, or `--max-query-memory`) without
  // specifying `--total-memory-budget`, so standalone sub-knob tuning is never
  // rejected against an implicit host-RAM default.
  const bool manual_sub_budget_set =
      (opt_block_cache_bytes->count() > 0 ||
       opt_rocksdb_write_buffer_bytes->count() > 0 ||
       opt_max_query_memory->count() > 0);
  if (opt_total_memory_budget->count() == 0 && manual_sub_budget_set) {
    cfg.total_memory_budget_bytes = 0;
  }

  // Enforce non-zero lower bounds for storage cache & write-buffer budgets
  // while still accepting `0` as "use default".
  if (cfg.block_cache_bytes != 0 &&
      cfg.block_cache_bytes < kMinBlockCacheBytes) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format("--block-cache-bytes must be 0 or in [{}, {}].\n"
                               "Run with --help for usage.",
                               kMinBlockCacheBytes, kMaxBlockCacheBytes),
    };
  }

  if (cfg.rocksdb_write_buffer_bytes != 0 &&
      cfg.rocksdb_write_buffer_bytes < kMinRocksDbWriteBufferBytes) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format(
            "--rocksdb-write-buffer-bytes must be 0 or in [{}, {}].\n"
            "Run with --help for usage.",
            kMinRocksDbWriteBufferBytes, kMaxRocksDbWriteBufferBytes),
    };
  }

  if (cfg.total_memory_budget_bytes != 0 &&
      cfg.total_memory_budget_bytes < kMinTotalMemoryBudgetBytes) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message =
            fmt::format("--total-memory-budget must be 0 or in [{}, {}].\n"
                        "Run with --help for usage.",
                        kMinTotalMemoryBudgetBytes, kMaxTotalMemoryBudgetBytes),
    };
  }

  auto codec_res = ParseSpillCompressionCodec(spill_compression_str);
  if (!codec_res.ok()) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format("{}\nRun with --help for usage.",
                               codec_res.status().message()),
    };
  }
  cfg.default_spill_compression = codec_res.value();

  // Record explicit CLI/env/config overrides so `Database::Open()` preserves
  // user-chosen storage and query memory budgets even when they happen to match
  // the default.
  cfg.block_cache_bytes_explicit =
      (opt_block_cache_bytes->count() > 0 && cfg.block_cache_bytes != 0);
  cfg.rocksdb_write_buffer_bytes_explicit =
      (opt_rocksdb_write_buffer_bytes->count() > 0 &&
       cfg.rocksdb_write_buffer_bytes != 0);
  cfg.work_mem_bytes_explicit = (opt_work_mem->count() > 0);

  // `CLI::Range(0.0, 10.0)` allows IEEE-754 NaN because NaN comparisons return
  // false; explicitly reject non-finite scale factors here.
  if (!std::isfinite(cfg.auto_analyze_scale_factor) ||
      cfg.auto_analyze_scale_factor < 0.0 ||
      cfg.auto_analyze_scale_factor > 10.0) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message =
            "--auto-analyze-scale-factor must be a finite number in "
            "[0.0, 10.0].\nRun with --help for usage.",
    };
  }

  cfg.port = static_cast<uint16_t>(port_value);

  // Normalize log level and format strings to canonical lowercase, and validate
  // any per-component override specification upfront so typos fail fast.
  for (char& ch : cfg.log_level) {
    ch = text_utils::ToLowerAscii(ch);
  }
  for (char& ch : cfg.log_format) {
    ch = text_utils::ToLowerAscii(ch);
  }

  if (auto comp_res = ParseComponentLogLevels(cfg.log_components);
      !comp_res.ok()) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format("{}\nRun with --help for usage.",
                               comp_res.status().message()),
    };
  }

  *out_config = std::move(cfg);
  return CliParseResult{.status = CliParseStatus::OK};
}

}  // namespace rocksql
