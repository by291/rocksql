// =============================================================================
// benchmarks/macro/main.cpp — CLI Entrypoint for Layer 2 Embedded Benchmarks
// =============================================================================
//
// Parses benchmark options via `CLI11`, enforces async-signal-safe shutdown
// via `InstallSignalHandlers`, runs selected Layer 2 suites (`oltp`, `olap`,
// `htap`, `all`), prints a concise summary table to stdout, optionally emits
// `{"suite_layer":"macro","results":[...]}` JSON via `--json-out`, and exits
// non-zero on errors, parity failures, or signal interruption.
// =============================================================================

#include "macro_harness.hpp"

#include <CLI/CLI.hpp>

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/logging.hpp"

#ifndef ROCKSQL_BENCH_SQL_DIR
#define ROCKSQL_BENCH_SQL_DIR "benchmarks/macro/sql"
#endif

// -----------------------------------------------------------------------------
// Temporary Task 4 No-Op Stubs
// Removed by Task 5 when `workload_olap.cpp` and `workload_htap.cpp` are linked.
// -----------------------------------------------------------------------------
namespace rocksql {

void RunOlapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out) {
  (void)opts;
  (void)out;
}

void RunHtapSuite(const MacroOptions& opts, std::vector<MacroBenchResult>* out) {
  (void)opts;
  (void)out;
}

}  // namespace rocksql

namespace {

std::string ToLowerAscii(std::string s) {
  for (char& ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

rocksql::BenchScale ParseScaleOrThrow(const std::string& raw) {
  const std::string lower = ToLowerAscii(raw);
  if (lower == "quick") {
    return rocksql::BenchScale::QUICK;
  }
  if (lower == "standard") {
    return rocksql::BenchScale::STANDARD;
  }
  if (lower == "large") {
    return rocksql::BenchScale::LARGE;
  }
  throw std::invalid_argument("Invalid --scale: " + raw);
}

rocksql::ResourceProfile ParseResourceProfileOrThrow(const std::string& raw) {
  const std::string lower = ToLowerAscii(raw);
  if (lower == "full") {
    return rocksql::ResourceProfile::FULL;
  }
  if (lower == "safe") {
    return rocksql::ResourceProfile::SAFE;
  }
  throw std::invalid_argument("Invalid --resource-profile: " + raw);
}

void PrintSummaryTable(const std::vector<rocksql::MacroBenchResult>& results) {
  if (results.empty()) {
    std::cout << "No matching macro benchmarks executed.\n";
    return;
  }

  std::cout << std::left << std::setw(36) << "Benchmark" << std::right
            << std::setw(12) << "Primary" << std::setw(8) << "Unit"
            << std::setw(9) << "CV%" << std::setw(11) << "P99(ms)"
            << std::setw(8) << "Errors" << "\n";
  std::cout << std::string(84, '-') << "\n";

  std::cout << std::fixed << std::setprecision(2);
  for (const auto& r : results) {
    const double primary_val =
        (r.primary_metric == "median") ? r.median : r.mean;
    const auto p99_it = r.counters.find("p99_ms");
    const double p99_val = (p99_it != r.counters.end()) ? p99_it->second : r.p99;
    const auto err_it = r.counters.find("error_count");
    const uint64_t err_cnt =
        (err_it != r.counters.end()) ? static_cast<uint64_t>(err_it->second) : 0u;

    std::cout << std::left << std::setw(36) << r.id << std::right
              << std::setw(12) << primary_val << std::setw(8) << r.unit
              << std::setw(8) << r.cv_pct << "%" << std::setw(11) << p99_val
              << std::setw(8) << err_cnt << "\n";
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  rocksql::MacroOptions opts;
  opts.sql_dir = ROCKSQL_BENCH_SQL_DIR;

  std::string scale_str = "standard";
  std::string profile_str = "full";
  bool safe_flag = false;
  int warmup_arg = -1;
  int runs_arg = -1;

  CLI::App app{
      "RockSQL Layer 2 Embedded Macro Benchmark Runner",
      "rocksql_bench_macro",
  };

  app.add_option("--suite", opts.suite,
                 "Workload suite to execute: oltp|olap|htap|all")
      ->check(CLI::IsMember({"oltp", "olap", "htap", "all"}, CLI::ignore_case))
      ->capture_default_str();

  app.add_option("--scale", scale_str, "Scale tier: quick|standard|large")
      ->check(CLI::IsMember({"quick", "standard", "large"}, CLI::ignore_case))
      ->capture_default_str();

  app.add_option("--filter", opts.filter,
                 "Optional regex filter matched against benchmark IDs");

  app.add_option("--storage", opts.storage,
                 "OLAP scan storage engines: row|columnar|both")
      ->check(CLI::IsMember({"row", "columnar", "both"}, CLI::ignore_case))
      ->capture_default_str();

  CLI::Option* opt_warmup =
      app.add_option("--warmup", warmup_arg,
                     "Warmup count/budget override (default: scale preset)")
          ->check(CLI::NonNegativeNumber);

  CLI::Option* opt_runs =
      app.add_option("--runs", runs_arg,
                     "Measured iterations/epochs (default: 3/5/7 by scale)")
          ->check(CLI::PositiveNumber);

  app.add_option("--threads", opts.threads,
                 "Worker thread override for OLTP/HTAP (0 = case default)")
      ->check(CLI::Range(0u, 256u))
      ->capture_default_str();

  app.add_option("--data-dir", opts.data_dir,
                 "Persistent DB root directory (empty = scoped temp dir)");

  app.add_flag("--reuse-data", opts.reuse_data,
               "Reuse preloaded <data-dir>/<suite> if .bench_fingerprint matches");

  app.add_flag("--explain,!--no-explain", opts.explain,
               "Capture EXPLAIN (ANALYZE, BUFFERS) telemetry outside timed runs");

  app.add_option("--steady-seconds", opts.steady_seconds,
                 "Loop matched benchmark continuously for S seconds (profiling)")
      ->check(CLI::Range(0.0, 86400.0))
      ->capture_default_str();

  app.add_option("--resource-profile", profile_str,
                 "Host resource governance profile: full|safe")
      ->check(CLI::IsMember({"full", "safe"}, CLI::ignore_case))
      ->capture_default_str();

  app.add_flag("--safe", safe_flag,
               "Shorthand for --resource-profile safe");

  app.add_option("--max-cores", opts.max_cores,
                 "Worker core clamp (0 = profile default)")
      ->check(CLI::Range(0u, 256u))
      ->capture_default_str();

  app.add_option("--max-memory-mb", opts.max_memory_mb,
                 "Total memory budget in MiB (0 = profile default)")
      ->capture_default_str();

  app.add_option("--json-out", opts.json_out,
                 "Output path for Layer 2 Macro JSON results");

  app.add_option("--sql-dir", opts.sql_dir,
                 "Directory containing external OLAP .sql queries")
      ->capture_default_str();

  try {
    app.parse(argc, argv);
  } catch (const CLI::CallForHelp& h) {
    return app.exit(h);
  } catch (const CLI::ParseError& e) {
    return app.exit(e);
  }

  opts.suite = ToLowerAscii(opts.suite);
  opts.storage = ToLowerAscii(opts.storage);
  opts.scale = ParseScaleOrThrow(scale_str);
  opts.resource_profile =
      safe_flag ? rocksql::ResourceProfile::SAFE
                : ParseResourceProfileOrThrow(profile_str);
  if (opt_warmup->count() > 0) {
    opts.warmup = warmup_arg;
  }
  if (opt_runs->count() > 0) {
    opts.runs = runs_arg;
  }

  if (!opts.filter.empty()) {
    try {
      std::regex re_check(opts.filter);
      (void)re_check;
    } catch (const std::regex_error& err) {
      std::cerr << "Invalid --filter regex '" << opts.filter
                << "': " << err.what() << "\n";
      return 1;
    }
  }

  rocksql::LogConfig log_cfg;
  log_cfg.level = "error";
  if (rocksql::Status log_st = rocksql::InitLogging(log_cfg); !log_st.ok()) {
    std::cerr << "Failed to initialize logging: " << log_st.message() << "\n";
    return 1;
  }

  rocksql::InstallSignalHandlers(nullptr);

  std::vector<rocksql::MacroBenchResult> results;
  try {
    if (opts.suite == "oltp" || opts.suite == "all") {
      rocksql::RunOltpSuite(opts, &results);
    }
    if (!rocksql::IsStopRequested() &&
        (opts.suite == "olap" || opts.suite == "all")) {
      rocksql::RunOlapSuite(opts, &results);
    }
    if (!rocksql::IsStopRequested() &&
        (opts.suite == "htap" || opts.suite == "all")) {
      rocksql::RunHtapSuite(opts, &results);
    }
  } catch (const std::exception& ex) {
    std::cerr << "Macro benchmark failed: " << ex.what() << "\n";
    return 1;
  }

  if (rocksql::IsStopRequested()) {
    const int sig = rocksql::StopSignalNumber();
    std::cerr << "Interrupted by signal " << sig << "; exiting cleanly.\n";
    return 128 + (sig > 0 ? sig : SIGINT);
  }

  PrintSummaryTable(results);

  if (!opts.json_out.empty()) {
    try {
      rocksql::WriteMacroJson(opts.json_out, opts, results);
    } catch (const std::exception& ex) {
      std::cerr << "Failed to write JSON output: " << ex.what() << "\n";
      return 1;
    }
  }

  bool any_failure = false;
  for (const auto& r : results) {
    if (const auto it = r.counters.find("error_count");
        it != r.counters.end() && it->second > 0.0) {
      std::cerr << "Case '" << r.id << "' recorded error_count=" << it->second
                << "\n";
      any_failure = true;
    }
    if (const auto it = r.counters.find("parity_failed");
        it != r.counters.end() && it->second > 0.0) {
      std::cerr << "Case '" << r.id << "' recorded parity_failed=" << it->second
                << "\n";
      any_failure = true;
    }
  }

  return any_failure ? 1 : 0;
}
