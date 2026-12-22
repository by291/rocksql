#pragma once

// =============================================================================
// benchmarks/macro/macro_harness.hpp — Embedded C++ Macro Benchmark Harness
// =============================================================================
//
// Core utilities shared by all Layer 2 embedded macro benchmark suites
// (`workload_oltp.cpp`, `workload_olap.cpp`, `workload_htap.cpp`) and the
// `rocksql_bench_macro` CLI entrypoint (`main.cpp`):
//   - Scale & resource-profile configuration (`DbConfig` builder honoring
//     `full` unthrottled vs. `safe` throttled limits)
//   - Async-signal-safe `SIGINT`/`SIGTERM` handler paired with an RAII
//     cancellation watcher guard calling `SessionRegistry::CancelAllForShutdown`
//   - Suite data-directory lifecycle (`ScopedTempDir`) and schema/scale
//     fingerprint validation (`.bench_fingerprint`) for `--reuse-data`
//   - `EXPLAIN (ANALYZE, BUFFERS)` telemetry extractor (`pax_bytes`,
//     storage reads, I/O wait, cache hit ratio, peak memory, top-5 ops)
//   - Summary statistics (`median`, `mean`, `p50`, `p95`, `p99`, `stddev`, `cv_pct`)
//     and Schema-compatible JSON writer (`{"suite_layer":"macro","results":[...]}`)
// =============================================================================

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"

namespace rocksql {

class Database;
class Session;

// Dataset and runtime scale tiers for Layer 2 macro workloads.
enum class BenchScale {
  QUICK,
  STANDARD,
  LARGE,
};

// Host resource governance profile for macro benchmarks:
//   - `FULL`: Unthrottled peak throughput using `RAM / 2` and all hardware
//     cores (`rocksdb_rate_limit_bytes_per_sec = 0`).
//   - `SAFE`: Throttled background profile capping CPU cores, RocksDB
//     compaction rate (`200 MiB/s`), and memory (`<= min(2 GiB, RAM / 4)`).
enum class ResourceProfile {
  FULL,
  SAFE,
};

// Parsed CLI configuration passed to macro benchmark suites.
struct MacroOptions {
  std::string suite = "all";
  BenchScale scale = BenchScale::STANDARD;
  std::string filter;
  std::string storage = "both";
  int warmup = -1;
  int runs = -1;
  uint32_t threads = 0;
  std::string data_dir;
  bool reuse_data = false;
  bool explain = false;
  double steady_seconds = 0.0;
  ResourceProfile resource_profile = ResourceProfile::FULL;
  uint32_t max_cores = 0;
  uint64_t max_memory_mb = 0;
  std::string json_out;
  std::string sql_dir;
};

// Per-operator runtime telemetry row extracted from `EXPLAIN (ANALYZE, BUFFERS)`.
struct ExplainOpStat {
  std::string op;
  double time_ms = 0.0;
  uint64_t rows = 0;
};

// Aggregated statistics and counters for one macro benchmark case.
struct MacroBenchResult {
  std::string id;
  std::string suite;
  std::string unit;
  std::string primary_metric;
  bool lower_is_better = false;
  double median = 0.0;
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double min = 0.0;
  double max = 0.0;
  double stddev = 0.0;
  double cv_pct = 0.0;
  uint64_t iterations = 0;
  std::map<std::string, double> counters;
  std::vector<ExplainOpStat> explain_top_ops;
};

// Aggregated numeric summary computed from raw measurement samples.
struct SummaryStats {
  double median = 0.0;
  double mean = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double min = 0.0;
  double max = 0.0;
  double stddev = 0.0;
  double cv_pct = 0.0;
  uint64_t iterations = 0;
};

// RAII temporary directory removed unconditionally on scope exit.
class ScopedTempDir {
 public:
  explicit ScopedTempDir(std::string_view prefix);
  ~ScopedTempDir();

  ScopedTempDir(const ScopedTempDir&) = delete;
  ScopedTempDir& operator=(const ScopedTempDir&) = delete;
  ScopedTempDir(ScopedTempDir&&) = delete;
  ScopedTempDir& operator=(ScopedTempDir&&) = delete;

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }
  [[nodiscard]] std::string PathString() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

// RAII guard binding an active `Database*` to the async-signal cancellation
// watcher and stopping the watcher strictly before `Database` destroys.
class ScopedSignalCancelGuard {
 public:
  explicit ScopedSignalCancelGuard(Database* active_db);
  ~ScopedSignalCancelGuard();

  ScopedSignalCancelGuard(const ScopedSignalCancelGuard&) = delete;
  ScopedSignalCancelGuard& operator=(const ScopedSignalCancelGuard&) = delete;
  ScopedSignalCancelGuard(ScopedSignalCancelGuard&&) = delete;
  ScopedSignalCancelGuard& operator=(ScopedSignalCancelGuard&&) = delete;
};

// Canonical lowercase string labels for scale and resource profile enums.
[[nodiscard]] std::string BenchScaleName(BenchScale scale);
[[nodiscard]] std::string ResourceProfileName(ResourceProfile profile);

// Scale-dependent warmup/run defaults when CLI overrides are negative.
[[nodiscard]] int EffectiveWarmup(const MacroOptions& opts) noexcept;
[[nodiscard]] int EffectiveRuns(const MacroOptions& opts) noexcept;

// Effective worker thread cap honoring `opts.max_cores` and `ResourceProfile`.
// Returns 0 when unconstrained in `FULL` mode with `max_cores == 0`.
[[nodiscard]] uint32_t EffectiveMaxCores(const MacroOptions& opts) noexcept;

// Returns `true` if `filter_regex` is empty or matches `id` via `std::regex_search`.
[[nodiscard]] bool MatchesFilter(std::string_view id,
                                 std::string_view filter_regex);

// Resolves the per-suite RocksDB directory (`<data_dir>/<suite_name>` when
// `opts.data_dir` is non-empty, else `<scoped_temp>/<suite_name>`).
[[nodiscard]] std::string ResolveSuiteDataDir(
    const MacroOptions& opts, std::string_view suite_name,
    std::unique_ptr<ScopedTempDir>* owned_temp);

// Constructs a `DbConfig` configured according to `opts.resource_profile`,
// `opts.scale`, `opts.max_cores`, `opts.max_memory_mb`, and `sync_wal`.
[[nodiscard]] DbConfig BuildBenchDbConfig(const MacroOptions& opts,
                                          const std::string& data_dir,
                                          bool sync_wal);

// Installs `SIGINT`/`SIGTERM` handlers and attaches/replaces the cancellation
// watcher for `active_db` (pass `nullptr` to install signal handlers only).
void InstallSignalHandlers(Database* active_db);

// Detaches any active `Database*` and joins the cancellation watcher thread.
void ClearSignalDatabase();

// Returns `true` once `SIGINT` or `SIGTERM` has requested benchmark stop.
[[nodiscard]] bool IsStopRequested() noexcept;

// Returns the POSIX signal number captured on stop (0 if none yet).
[[nodiscard]] int StopSignalNumber() noexcept;

// Checks whether `dir/.bench_fingerprint` exists and exactly matches
// `fingerprint`. If missing or mismatched, removes `dir`, recreates an empty
// `dir`, and returns `false` so callers perform a clean reload.
[[nodiscard]] bool CheckOrInitDataFingerprint(const std::string& dir,
                                              std::string_view fingerprint);

// Persists `fingerprint` into `dir/.bench_fingerprint` after load completes.
void WriteDataFingerprint(const std::string& dir, std::string_view fingerprint);

// Computes distribution summary statistics over `samples`.
[[nodiscard]] SummaryStats ComputeStats(std::vector<double> samples);

// Copies `SummaryStats` fields onto `out`.
void ApplySummaryStats(const SummaryStats& stats, MacroBenchResult* out);

// Parses `EXPLAIN (ANALYZE, BUFFERS)` output lines into aggregate counters
// (`pax_bytes`, `storage_read_bytes`, `io_wait_ms`, `cache_hit_ratio`,
// `peak_mem_bytes`, plus `spill_bytes` when non-zero) and top-5 operators
// sorted descending by `time_ms`.
void ParseExplainTelemetry(std::string_view explain_text,
                           std::map<std::string, double>* counters,
                           std::vector<ExplainOpStat>* top_ops);

// Serializes macro benchmark results to `path` in canonical Layer 2 JSON format:
// `{"suite_layer": "macro", "results": [...]}`.
void WriteMacroJson(const std::string& path, const MacroOptions& opts,
                    const std::vector<MacroBenchResult>& results);

// Executes `sql` on `sess` and throws `std::runtime_error` formatted with
// `context`, SQLSTATE, and error message on failure.
void ExecSqlOrThrow(Session* sess, std::string_view sql,
                    std::string_view context);

// Workload suite entrypoints.
void RunOltpSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);
void RunOlapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);
void RunHtapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out);

}  // namespace rocksql
