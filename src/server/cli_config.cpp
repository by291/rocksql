// =============================================================================
// server/cli_config.cpp — CLI11-Backed Server Configuration Parser
// =============================================================================

#include "server/cli_config.hpp"

#include <CLI/CLI.hpp>
#include <fmt/format.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <string>

#include "common/session_activity.hpp"
#include "common/text_utils.hpp"

namespace rocksql {
namespace {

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
          ->check(CLI::Range(uint64_t{1}, kMaxGroupCommitBatchBytes))
          ->capture_default_str();

  // Per-transaction memory governance bounds:
  //   - txn_buffer_spill_bytes in [0, 1 GiB]: 0 disables automatic spill;
  //     default 16 MiB bounds resident heap while avoiding temp-file syscalls
  //     on small transactions.
  //   - txn_max_write_bytes in [0, 64 GiB]: 0 disables hard write cap;
  //     default 256 MiB protects disk and commit-time WriteBatch assembly.
  constexpr uint64_t kMaxTxnBufferSpillBytes = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kMaxTxnMaxWriteBytes =
      64ULL * 1024ULL * 1024ULL * 1024ULL;

  CLI::Option* opt_txn_spill_bytes =
      app.add_option("--txn-buffer-spill-bytes", cfg.txn_buffer_spill_bytes,
                     "Per-txn resident buffer threshold before spilling to "
                     "disk (0 disables)")
          ->envname("ROCKSQL_TXN_BUFFER_SPILL_BYTES")
          ->check(CLI::Range(uint64_t{0}, kMaxTxnBufferSpillBytes))
          ->capture_default_str();

  CLI::Option* opt_txn_max_write_bytes =
      app.add_option("--txn-max-write-bytes", cfg.txn_max_write_bytes,
                     "Hard per-txn active write payload limit in bytes "
                     "(0 disables)")
          ->envname("ROCKSQL_TXN_MAX_WRITE_BYTES")
          ->check(CLI::Range(uint64_t{0}, kMaxTxnMaxWriteBytes))
          ->capture_default_str();

  // Query-operator memory governance bounds:
  //   - work_mem_bytes in [64 KiB, 1 GiB]: per-operator memory budget before
  //     spilling `Sort` / `Distinct` / `HashAgg` / `HashJoin` to disk.
  //   - max_query_memory_bytes in [0, 64 GiB]: optional instance-wide ceiling
  //     across all concurrent sessions (0 = unlimited).
  constexpr uint64_t kMaxQueryMemoryCeiling =
      64ULL * 1024ULL * 1024ULL * 1024ULL;

  CLI::Option* opt_work_mem =
      app.add_option("--work-mem", cfg.work_mem_bytes,
                     "Default per-operator work_mem in bytes (64KiB..1GiB)")
          ->envname("ROCKSQL_WORK_MEM")
          ->check(CLI::Range(kMinWorkMemBytes, kMaxWorkMemBytes))
          ->capture_default_str();

  CLI::Option* opt_max_query_memory =
      app.add_option("--max-query-memory", cfg.max_query_memory_bytes,
                     "Instance-wide resident query memory limit in bytes "
                     "(0 = unlimited)")
          ->envname("ROCKSQL_MAX_QUERY_MEMORY")
          ->check(CLI::Range(uint64_t{0}, kMaxQueryMemoryCeiling))
          ->capture_default_str();

  CLI::Option* opt_total_memory_budget =
      app.add_option("--total-memory-budget", cfg.total_memory_budget_bytes,
                     "Unified instance memory budget in bytes coordinating "
                     "RocksDB caches and query memory (0 = independent knobs, "
                     "range 32MiB..256GiB)")
          ->envname("ROCKSQL_TOTAL_MEMORY_BUDGET")
          ->check(CLI::Range(uint64_t{0}, kMaxTotalMemoryBudgetBytes))
          ->capture_default_str();

  // Standalone `rocksql-server` enables background `AUTO-ANALYZE` by default
  // (`5000` ms polling interval; `0` disables).
  cfg.auto_analyze_interval_ms = 5000;
  constexpr uint64_t kMaxAutoAnalyzeIntervalMs = 3600000;
  constexpr uint64_t kMaxAutoAnalyzeThreshold = 100000000;

  CLI::Option* opt_auto_analyze_interval =
      app.add_option("--auto-analyze-interval-ms", cfg.auto_analyze_interval_ms,
                     "Background AUTO-ANALYZE polling interval in ms "
                     "(0 disables)")
          ->envname("ROCKSQL_AUTO_ANALYZE_INTERVAL_MS")
          ->check(CLI::Range(uint64_t{0}, kMaxAutoAnalyzeIntervalMs))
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
  // isolation knobs (Phase 6.1).
  CLI::Option* opt_block_cache_bytes =
      app.add_option("--block-cache-bytes", cfg.block_cache_bytes,
                     "RocksDB shared LRU block cache budget in bytes "
                     "(0 = 128MiB default, range 1MiB..64GiB)")
          ->envname("ROCKSQL_BLOCK_CACHE_BYTES")
          ->check(CLI::Range(uint64_t{0}, kMaxBlockCacheBytes))
          ->capture_default_str();

  CLI::Option* opt_rocksdb_write_buffer_bytes =
      app.add_option("--rocksdb-write-buffer-bytes",
                     cfg.rocksdb_write_buffer_bytes,
                     "RocksDB shared WriteBufferManager budget in bytes "
                     "(0 = 64MiB default, range 4MiB..16GiB)")
          ->envname("ROCKSQL_ROCKSDB_WRITE_BUFFER_BYTES")
          ->check(CLI::Range(uint64_t{0}, kMaxRocksDbWriteBufferBytes))
          ->capture_default_str();

  CLI::Option* opt_rocksdb_background_jobs =
      app.add_option("--rocksdb-background-jobs",
                     cfg.rocksdb_max_background_jobs,
                     "RocksDB background flush/compaction jobs (0 = auto)")
          ->envname("ROCKSQL_ROCKSDB_BACKGROUND_JOBS")
          ->check(CLI::Range(uint32_t{0}, kMaxRocksDbBackgroundJobs))
          ->capture_default_str();

  CLI::Option* opt_max_concurrent_olap =
      app.add_option("--max-concurrent-olap-queries",
                     cfg.max_concurrent_olap_queries,
                     "Max concurrent heavy OLAP queries across all sessions "
                     "(0 = auto)")
          ->envname("ROCKSQL_MAX_CONCURRENT_OLAP_QUERIES")
          ->check(CLI::Range(uint32_t{0}, kMaxConcurrentOlapQueriesCeiling))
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

  const CliParseResult env_check = ValidateUnconsumedEnvVars(
      {opt_max_worker_threads, opt_gc_delay, opt_gc_batch_size,
       opt_gc_batch_bytes, opt_txn_spill_bytes, opt_txn_max_write_bytes,
       opt_work_mem, opt_max_query_memory, opt_total_memory_budget,
       opt_auto_analyze_interval, opt_auto_analyze_threshold,
       opt_auto_analyze_scale, opt_block_cache_bytes,
       opt_rocksdb_write_buffer_bytes, opt_rocksdb_background_jobs,
       opt_max_concurrent_olap});
  if (env_check.status != CliParseStatus::OK) {
    return env_check;
  }

  // Enforce non-zero lower bounds for storage cache & write-buffer budgets
  // while still accepting `0` as "use default".
  if (cfg.block_cache_bytes != 0 &&
      cfg.block_cache_bytes < kMinBlockCacheBytes) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = fmt::format(
            "--block-cache-bytes must be 0 or in [{}, {}].\n"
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
        .message = fmt::format(
            "--total-memory-budget must be 0 or in [{}, {}].\n"
            "Run with --help for usage.",
            kMinTotalMemoryBudgetBytes, kMaxTotalMemoryBudgetBytes),
    };
  }

  // Record explicit non-zero CLI/env overrides so `Database::Open()` preserves
  // user-chosen storage budgets even when they happen to match the default.
  cfg.block_cache_bytes_explicit =
      (opt_block_cache_bytes->count() > 0 && cfg.block_cache_bytes != 0);
  cfg.rocksdb_write_buffer_bytes_explicit =
      (opt_rocksdb_write_buffer_bytes->count() > 0 &&
       cfg.rocksdb_write_buffer_bytes != 0);

  // `CLI::Range(0.0, 10.0)` allows IEEE-754 NaN because NaN comparisons return
  // false; explicitly reject non-finite scale factors here.
  if (!std::isfinite(cfg.auto_analyze_scale_factor) ||
      cfg.auto_analyze_scale_factor < 0.0 ||
      cfg.auto_analyze_scale_factor > 10.0) {
    return CliParseResult{
        .status = CliParseStatus::ERROR,
        .message = "--auto-analyze-scale-factor must be a finite number in "
                   "[0.0, 10.0].\nRun with --help for usage.",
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
