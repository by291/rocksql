// =============================================================================
// benchmarks/macro/macro_harness.cpp — Embedded C++ Macro Benchmark Harness
// =============================================================================

#include "macro_harness.hpp"

#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "server/cli_config.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// Async-signal-safe termination flags written strictly from `HandleMacroSignal`.
std::atomic<bool> g_stop_requested{false};
std::atomic<int> g_stop_signal{0};
static_assert(std::atomic<bool>::is_always_lock_free,
              "g_stop_requested must be lock-free for async-signal safety");
static_assert(std::atomic<int>::is_always_lock_free,
              "g_stop_signal must be lock-free for async-signal safety");

extern "C" void HandleMacroSignal(int signum) {
  g_stop_signal.store(signum, std::memory_order_relaxed);
  g_stop_requested.store(true, std::memory_order_release);
}

// Coordinates the lightweight background cancellation watcher thread that
// bridges the async-signal-safe `g_stop_requested` flag to
// `SessionRegistry::CancelAllForShutdown()` without holding mutexes in the
// signal handler itself.
struct SignalWatcherState {
  std::once_flag install_once;
  std::mutex mu;
  std::condition_variable cv;
  Database* active_db = nullptr;
  bool stop_watcher = false;
  bool cancelled_active_db = false;
  std::thread watcher;
};

SignalWatcherState& GetSignalWatcher() {
  static SignalWatcherState state;
  return state;
}

void WatcherLoop() {
  SignalWatcherState& st = GetSignalWatcher();
  while (true) {
    Database* db_to_cancel = nullptr;
    {
      std::unique_lock<std::mutex> lk(st.mu);
      st.cv.wait_for(lk, std::chrono::milliseconds(10), [&]() {
        return st.stop_watcher ||
               (g_stop_requested.load(std::memory_order_acquire) &&
                !st.cancelled_active_db);
      });
      if (st.stop_watcher) {
        return;
      }
      if (g_stop_requested.load(std::memory_order_acquire)) {
        if (st.active_db != nullptr && !st.cancelled_active_db) {
          st.cancelled_active_db = true;
          db_to_cancel = st.active_db;
        }
      }
    }

    if (db_to_cancel != nullptr &&
        db_to_cancel->session_registry() != nullptr) {
      db_to_cancel->session_registry()->CancelAllForShutdown();
    }
  }
}

void EnsureSignalHandlersInstalledOnce() {
  SignalWatcherState& st = GetSignalWatcher();
  std::call_once(st.install_once, []() {
    std::signal(SIGPIPE, SIG_IGN);

    struct sigaction sa{};
    sa.sa_handler = HandleMacroSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    (void)::sigaction(SIGINT, &sa, nullptr);
    (void)::sigaction(SIGTERM, &sa, nullptr);
  });
}

std::string_view TrimView(std::string_view sv) noexcept {
  while (!sv.empty() &&
         std::isspace(static_cast<unsigned char>(sv.front())) != 0) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         std::isspace(static_cast<unsigned char>(sv.back())) != 0) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool ParseUintAfter(std::string_view text, std::string_view key,
                    uint64_t* out) noexcept {
  const size_t pos = text.find(key);
  if (pos == std::string_view::npos) {
    return false;
  }
  size_t cur = pos + key.size();
  while (cur < text.size() && text[cur] == ' ') {
    ++cur;
  }
  const char* begin = text.data() + cur;
  const char* end = text.data() + text.size();
  uint64_t val = 0;
  const auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr == begin) {
    return false;
  }
  *out = val;
  return true;
}

bool ParseDoubleAfter(std::string_view text, std::string_view key,
                      double* out) noexcept {
  const size_t pos = text.find(key);
  if (pos == std::string_view::npos) {
    return false;
  }
  size_t cur = pos + key.size();
  while (cur < text.size() && text[cur] == ' ') {
    ++cur;
  }
  const size_t start = cur;
  while (cur < text.size() &&
         ((text[cur] >= '0' && text[cur] <= '9') || text[cur] == '.' ||
          text[cur] == '-' || text[cur] == '+')) {
    ++cur;
  }
  if (cur == start) {
    return false;
  }
  std::string num_str(text.substr(start, cur - start));
  char* end_ptr = nullptr;
  const double parsed = std::strtod(num_str.c_str(), &end_ptr);
  if (end_ptr == num_str.c_str() || !std::isfinite(parsed)) {
    return false;
  }
  *out = parsed;
  return true;
}

bool StartsWithIgnoreCase(std::string_view sv,
                          std::string_view prefix) noexcept {
  if (sv.size() < prefix.size()) {
    return false;
  }
  for (size_t i = 0; i < prefix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(sv[i])) !=
        std::tolower(static_cast<unsigned char>(prefix[i]))) {
      return false;
    }
  }
  return true;
}

bool ParseSizeBytesAfter(std::string_view text, std::string_view key,
                         uint64_t* out_bytes) noexcept {
  const size_t pos = text.find(key);
  if (pos == std::string_view::npos) {
    return false;
  }
  size_t cur = pos + key.size();
  while (cur < text.size() && text[cur] == ' ') {
    ++cur;
  }
  const size_t start = cur;
  while (cur < text.size() &&
         ((text[cur] >= '0' && text[cur] <= '9') || text[cur] == '.')) {
    ++cur;
  }
  if (cur == start) {
    return false;
  }
  std::string num_str(text.substr(start, cur - start));
  char* end_ptr = nullptr;
  const double val = std::strtod(num_str.c_str(), &end_ptr);
  if (end_ptr == num_str.c_str() || !std::isfinite(val) || val < 0.0) {
    return false;
  }

  const std::string_view tail = text.substr(cur);
  double mult = 1.0;
  if (StartsWithIgnoreCase(tail, "GB") || StartsWithIgnoreCase(tail, "GiB")) {
    mult = static_cast<double>(kGiB);
  } else if (StartsWithIgnoreCase(tail, "MB") ||
             StartsWithIgnoreCase(tail, "MiB")) {
    mult = static_cast<double>(kMiB);
  } else if (StartsWithIgnoreCase(tail, "kB") ||
             StartsWithIgnoreCase(tail, "KiB")) {
    mult = static_cast<double>(kKiB);
  }
  *out_bytes = static_cast<uint64_t>(std::llround(val * mult));
  return true;
}

double SanitizeFinite(double v) noexcept {
  return std::isfinite(v) ? v : 0.0;
}

std::string EscapeJsonString(std::string_view sv) {
  std::string out;
  out.reserve(sv.size() + 8);
  for (unsigned char ch : sv) {
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// ScopedTempDir & ScopedSignalCancelGuard
// -----------------------------------------------------------------------------

ScopedTempDir::ScopedTempDir(std::string_view prefix) {
  static std::atomic<uint64_t> seq{0};
  const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed) + 1u;
  path_ = fs::temp_directory_path() /
          (std::string(prefix) + "_" +
           std::to_string(static_cast<uint64_t>(::getpid())) + "_" +
           std::to_string(id));
  std::error_code ec;
  fs::remove_all(path_, ec);
  fs::create_directories(path_, ec);
}

ScopedTempDir::~ScopedTempDir() {
  if (!path_.empty()) {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
}

ScopedSignalCancelGuard::ScopedSignalCancelGuard(Database* active_db) {
  InstallSignalHandlers(active_db);
}

ScopedSignalCancelGuard::~ScopedSignalCancelGuard() {
  ClearSignalDatabase();
}

// -----------------------------------------------------------------------------
// Option & Path Helpers
// -----------------------------------------------------------------------------

std::string BenchScaleName(BenchScale scale) {
  switch (scale) {
    case BenchScale::QUICK:
      return "quick";
    case BenchScale::STANDARD:
      return "standard";
    case BenchScale::LARGE:
      return "large";
  }
  return "standard";
}

std::string ResourceProfileName(ResourceProfile profile) {
  switch (profile) {
    case ResourceProfile::FULL:
      return "full";
    case ResourceProfile::SAFE:
      return "safe";
  }
  return "full";
}

int EffectiveWarmup(const MacroOptions& opts) noexcept {
  if (opts.warmup >= 0) {
    return opts.warmup;
  }
  return (opts.scale == BenchScale::QUICK) ? 1 : 2;
}

int EffectiveRuns(const MacroOptions& opts) noexcept {
  if (opts.runs >= 0) {
    return std::max(1, opts.runs);
  }
  switch (opts.scale) {
    case BenchScale::QUICK:
      return 3;
    case BenchScale::STANDARD:
      return 5;
    case BenchScale::LARGE:
      return 7;
  }
  return 5;
}

uint32_t EffectiveMaxCores(const MacroOptions& opts) noexcept {
  if (opts.resource_profile == ResourceProfile::SAFE) {
    if (opts.max_cores > 0) {
      return opts.max_cores;
    }
    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    return std::clamp<uint32_t>(hw / 2u, 2u, 8u);
  }
  return opts.max_cores;
}

bool MatchesFilter(std::string_view id, std::string_view filter_regex) {
  if (filter_regex.empty()) {
    return true;
  }
  std::regex re(filter_regex.begin(), filter_regex.end());
  return std::regex_search(id.begin(), id.end(), re);
}

std::string ResolveSuiteDataDir(const MacroOptions& opts,
                                std::string_view suite_name,
                                std::unique_ptr<ScopedTempDir>* owned_temp) {
  if (!opts.data_dir.empty()) {
    return (fs::path(opts.data_dir) / std::string(suite_name)).string();
  }
  *owned_temp = std::make_unique<ScopedTempDir>("rocksql_bench_" +
                                                std::string(suite_name));
  return ((*owned_temp)->path() / std::string(suite_name)).string();
}

// -----------------------------------------------------------------------------
// DbConfig Resource Profile Builder
// -----------------------------------------------------------------------------

DbConfig BuildBenchDbConfig(const MacroOptions& opts,
                            const std::string& data_dir, bool sync_wal) {
  DbConfig cfg;
  cfg.data_dir = data_dir;
  cfg.sync_wal = sync_wal;
  cfg.log_level = "error";
  cfg.slow_query_ms = 0;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.statement_timeout_ms =
      (opts.scale == BenchScale::LARGE) ? 180000ULL : 60000ULL;

  const uint64_t host_ram = DetectHostPhysicalMemoryBytes();
  const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());

  if (opts.resource_profile == ResourceProfile::FULL) {
    if (opts.max_memory_mb > 0) {
      cfg.total_memory_budget_bytes = std::clamp<uint64_t>(
          opts.max_memory_mb * kMiB, kMinTotalMemoryBudgetBytes,
          kMaxTotalMemoryBudgetBytes);
    } else if (host_ram > 0) {
      cfg.total_memory_budget_bytes = std::clamp<uint64_t>(
          host_ram / 2ULL, 512ULL * kMiB, kMaxTotalMemoryBudgetBytes);
    } else {
      cfg.total_memory_budget_bytes = 512ULL * kMiB;
    }

    cfg.rocksdb_rate_limit_bytes_per_sec = 0;
    cfg.worker_threads = opts.max_cores;  // 0 = auto max(4, hw_threads)
    cfg.olap_max_cores = 0;               // 0 = auto max(1, compute_cores / 2)
    cfg.temp_file_limit_bytes = 8ULL * kGiB;
  } else {
    const uint32_t safe_cores = (opts.max_cores > 0)
                                    ? opts.max_cores
                                    : std::clamp<uint32_t>(hw / 2u, 2u, 8u);
    cfg.worker_threads = safe_cores;
    cfg.olap_max_cores = std::max<uint32_t>(1u, safe_cores / 2u);
    cfg.max_parallel_workers_per_gather =
        std::max<uint32_t>(1u, safe_cores / 2u);
    cfg.rocksdb_max_background_jobs = std::min<uint32_t>(4u, safe_cores);

    constexpr uint64_t kTwoGiB = 2ULL * kGiB;
    if (opts.max_memory_mb > 0) {
      cfg.total_memory_budget_bytes = std::clamp<uint64_t>(
          opts.max_memory_mb * kMiB, kMinTotalMemoryBudgetBytes,
          kMaxTotalMemoryBudgetBytes);
    } else {
      const uint64_t raw_safe_mem =
          (host_ram > 0) ? std::min<uint64_t>(kTwoGiB, host_ram / 4ULL)
                         : (512ULL * kMiB);
      cfg.total_memory_budget_bytes = std::clamp<uint64_t>(
          raw_safe_mem, kMinTotalMemoryBudgetBytes, kMaxTotalMemoryBudgetBytes);
    }

    cfg.rocksdb_rate_limit_bytes_per_sec = 200ULL * kMiB;
    cfg.temp_file_limit_bytes = 2ULL * kGiB;
  }

  return cfg;
}

// -----------------------------------------------------------------------------
// Async-Signal-Safe Signal Handling & Cancellation Watcher
// -----------------------------------------------------------------------------

void InstallSignalHandlers(Database* active_db) {
  EnsureSignalHandlersInstalledOnce();

  // Always stop any prior watcher cleanly before switching `active_db`.
  ClearSignalDatabase();

  if (active_db == nullptr) {
    return;
  }

  SignalWatcherState& st = GetSignalWatcher();
  {
    std::lock_guard<std::mutex> lk(st.mu);
    st.active_db = active_db;
    st.stop_watcher = false;
    st.cancelled_active_db = false;
  }
  st.watcher = std::thread(WatcherLoop);
}

void ClearSignalDatabase() {
  SignalWatcherState& st = GetSignalWatcher();
  std::thread to_join;
  {
    std::lock_guard<std::mutex> lk(st.mu);
    st.active_db = nullptr;
    st.stop_watcher = true;
    st.cv.notify_all();
    to_join = std::move(st.watcher);
  }
  if (to_join.joinable()) {
    to_join.join();
  }
}

bool IsStopRequested() noexcept {
  return g_stop_requested.load(std::memory_order_acquire);
}

int StopSignalNumber() noexcept {
  if (!g_stop_requested.load(std::memory_order_acquire)) {
    return 0;
  }
  return g_stop_signal.load(std::memory_order_acquire);
}

// -----------------------------------------------------------------------------
// Data Cache Fingerprint Validation
// -----------------------------------------------------------------------------

bool CheckOrInitDataFingerprint(const std::string& dir,
                                std::string_view fingerprint) {
  const fs::path dir_path(dir);
  const fs::path fp_path = dir_path / ".bench_fingerprint";
  const std::string_view expected = TrimView(fingerprint);

  std::error_code ec;
  if (!expected.empty() && fs::exists(fp_path, ec) &&
      fs::is_regular_file(fp_path, ec)) {
    std::ifstream ifs(fp_path, std::ios::in | std::ios::binary);
    if (ifs.is_open()) {
      std::ostringstream oss;
      oss << ifs.rdbuf();
      const std::string actual = oss.str();
      if (TrimView(actual) == expected) {
        return true;
      }
    }
  }

  // Missing or stale fingerprint: remove directory contents so the caller
  // loads into a clean RocksDB instance.
  fs::remove_all(dir_path, ec);
  fs::create_directories(dir_path, ec);
  return false;
}

void WriteDataFingerprint(const std::string& dir,
                          std::string_view fingerprint) {
  const fs::path dir_path(dir);
  std::error_code ec;
  fs::create_directories(dir_path, ec);

  const fs::path fp_path = dir_path / ".bench_fingerprint";
  std::ofstream ofs(fp_path,
                    std::ios::out | std::ios::trunc | std::ios::binary);
  ofs << fingerprint << '\n';
  ofs.flush();
}

// -----------------------------------------------------------------------------
// Summary Statistics & EXPLAIN (ANALYZE, BUFFERS) Telemetry Parser
// -----------------------------------------------------------------------------

SummaryStats ComputeStats(std::vector<double> samples) {
  SummaryStats out;
  if (samples.empty()) {
    return out;
  }

  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  out.iterations = static_cast<uint64_t>(n);
  out.min = samples.front();
  out.max = samples.back();

  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  out.mean = sum / static_cast<double>(n);

  if ((n % 2u) == 1u) {
    out.median = samples[n / 2u];
  } else {
    out.median = 0.5 * (samples[n / 2u - 1u] + samples[n / 2u]);
  }
  out.p50 = out.median;

  auto pct = [&](double q) -> double {
    const size_t rank =
        static_cast<size_t>(std::ceil(q * static_cast<double>(n)));
    const size_t idx = (rank == 0u) ? 0u : std::min(n - 1u, rank - 1u);
    return samples[idx];
  };
  out.p95 = pct(0.95);
  out.p99 = pct(0.99);

  if (n > 1u) {
    double sq_diff_sum = 0.0;
    for (double v : samples) {
      const double d = v - out.mean;
      sq_diff_sum += d * d;
    }
    out.stddev = std::sqrt(sq_diff_sum / static_cast<double>(n - 1u));
  } else {
    out.stddev = 0.0;
  }

  out.cv_pct = (out.mean > 0.0) ? ((out.stddev / out.mean) * 100.0) : 0.0;
  return out;
}

void ApplySummaryStats(const SummaryStats& stats, MacroBenchResult* out) {
  if (out == nullptr) {
    return;
  }
  out->median = stats.median;
  out->mean = stats.mean;
  out->p50 = stats.p50;
  out->p95 = stats.p95;
  out->p99 = stats.p99;
  out->min = stats.min;
  out->max = stats.max;
  out->stddev = stats.stddev;
  out->cv_pct = stats.cv_pct;
  out->iterations = stats.iterations;
}

void ParseExplainTelemetry(std::string_view explain_text,
                           std::map<std::string, double>* counters,
                           std::vector<ExplainOpStat>* top_ops) {
  uint64_t total_pax_bytes = 0;
  uint64_t total_storage_read_bytes = 0;
  uint64_t total_cache_hits = 0;
  uint64_t total_cache_misses = 0;
  double total_io_wait_ms = 0.0;
  uint64_t peak_mem_bytes = 0;
  uint64_t total_spill_bytes = 0;
  std::vector<ExplainOpStat> ops;

  size_t line_start = 0;
  while (line_start <= explain_text.size()) {
    const size_t line_end = explain_text.find('\n', line_start);
    const std::string_view raw_line =
        (line_end == std::string_view::npos)
            ? explain_text.substr(line_start)
            : explain_text.substr(line_start, line_end - line_start);
    if (line_end == std::string_view::npos) {
      line_start = explain_text.size() + 1;
    } else {
      line_start = line_end + 1;
    }

    const std::string_view line = TrimView(raw_line);
    if (line.empty()) {
      continue;
    }

    // 1. Columnar PAX bytes (`pax_bytes=<uint64>`).
    uint64_t pax_bytes = 0;
    if (ParseUintAfter(line, "pax_bytes=", &pax_bytes)) {
      total_pax_bytes += pax_bytes;
    }

    // 2. Storage buffer telemetry (`(storage: cache_hit=... cache_miss=... read=...)`).
    const size_t stg_pos = line.find("(storage:");
    if (stg_pos != std::string_view::npos) {
      const size_t stg_end = line.find(')', stg_pos);
      const std::string_view stg_slice =
          (stg_end == std::string_view::npos)
              ? line.substr(stg_pos)
              : line.substr(stg_pos, stg_end - stg_pos + 1);

      uint64_t read_bytes = 0;
      if (ParseSizeBytesAfter(stg_slice, "read=", &read_bytes)) {
        total_storage_read_bytes += read_bytes;
      }

      uint64_t hits = 0;
      if (ParseUintAfter(stg_slice, "cache_hit=", &hits) ||
          ParseUintAfter(stg_slice, "hits=", &hits)) {
        total_cache_hits += hits;
      }

      uint64_t misses = 0;
      if (ParseUintAfter(stg_slice, "cache_miss=", &misses) ||
          ParseUintAfter(stg_slice, "misses=", &misses)) {
        total_cache_misses += misses;
      }
    }

    // 3. CPU / I/O wait telemetry (`(cpu=...ms io=...ms lock=...ms)`).
    const size_t cpu_pos = line.find("(cpu=");
    if (cpu_pos != std::string_view::npos) {
      const size_t cpu_end = line.find(')', cpu_pos);
      const std::string_view cpu_slice =
          (cpu_end == std::string_view::npos)
              ? line.substr(cpu_pos)
              : line.substr(cpu_pos, cpu_end - cpu_pos + 1);
      double io_ms = 0.0;
      if (ParseDoubleAfter(cpu_slice, " io=", &io_ms)) {
        total_io_wait_ms += io_ms;
      }
    } else {
      double io_ms = 0.0;
      if (ParseDoubleAfter(line, "io_wait=", &io_ms)) {
        total_io_wait_ms += io_ms;
      }
    }

    // 4. Operator memory & spill telemetry (`(memory=... spill=...)`).
    const size_t mem_pos = line.find("(memory=");
    if (mem_pos != std::string_view::npos) {
      const size_t mem_end = line.find(')', mem_pos);
      const std::string_view mem_slice =
          (mem_end == std::string_view::npos)
              ? line.substr(mem_pos)
              : line.substr(mem_pos, mem_end - mem_pos + 1);
      uint64_t mem_bytes = 0;
      if (ParseSizeBytesAfter(mem_slice, "memory=", &mem_bytes)) {
        peak_mem_bytes = std::max(peak_mem_bytes, mem_bytes);
      }
      uint64_t spill_bytes = 0;
      if (ParseSizeBytesAfter(mem_slice, "spill=", &spill_bytes)) {
        total_spill_bytes += spill_bytes;
      }
    }

    // 5. Per-operator `(actual rows=... time=...ms)` / `(actual time=... rows=...)`.
    const size_t act_pos = line.find("(actual ");
    if (act_pos != std::string_view::npos) {
      const size_t act_end = line.find(')', act_pos);
      const std::string_view act_slice =
          (act_end == std::string_view::npos)
              ? line.substr(act_pos)
              : line.substr(act_pos, act_end - act_pos + 1);

      double time_ms = 0.0;
      uint64_t rows = 0;
      (void)ParseDoubleAfter(act_slice, "time=", &time_ms);
      (void)ParseUintAfter(act_slice, "rows=", &rows);

      std::string_view op_sv = line;
      if (op_sv.starts_with("-> ")) {
        op_sv.remove_prefix(3);
      }
      size_t op_end = op_sv.find(" (cost=");
      if (op_end == std::string_view::npos) {
        op_end = op_sv.find(" (actual ");
      }
      if (op_end != std::string_view::npos) {
        op_sv = op_sv.substr(0, op_end);
      }
      op_sv = TrimView(op_sv);
      if (!op_sv.empty()) {
        ops.push_back(ExplainOpStat{
            .op = std::string(op_sv),
            .time_ms = time_ms,
            .rows = rows,
        });
      }
    }
  }

  if (counters != nullptr) {
    (*counters)["pax_bytes"] = static_cast<double>(total_pax_bytes);
    (*counters)["storage_read_bytes"] =
        static_cast<double>(total_storage_read_bytes);
    (*counters)["io_wait_ms"] = total_io_wait_ms;
    (*counters)["peak_mem_bytes"] = static_cast<double>(peak_mem_bytes);
    if (total_spill_bytes > 0) {
      (*counters)["spill_bytes"] = static_cast<double>(total_spill_bytes);
    }
    const uint64_t total_lookups = total_cache_hits + total_cache_misses;
    (*counters)["cache_hit_ratio"] =
        (total_lookups > 0) ? (static_cast<double>(total_cache_hits) /
                               static_cast<double>(total_lookups))
                            : 0.0;
  }

  if (top_ops != nullptr) {
    std::stable_sort(ops.begin(), ops.end(),
                     [](const ExplainOpStat& a, const ExplainOpStat& b) {
                       return a.time_ms > b.time_ms;
                     });
    if (ops.size() > 5u) {
      ops.resize(5u);
    }
    *top_ops = std::move(ops);
  }
}

// -----------------------------------------------------------------------------
// Macro JSON Serializer
// -----------------------------------------------------------------------------

void WriteMacroJson(const std::string& path, const MacroOptions& opts,
                    const std::vector<MacroBenchResult>& results) {
  (void)opts;
  const fs::path out_path(path);
  if (out_path.has_parent_path()) {
    std::error_code ec;
    fs::create_directories(out_path.parent_path(), ec);
  }

  std::ofstream ofs(out_path,
                    std::ios::out | std::ios::trunc | std::ios::binary);
  if (!ofs.is_open()) {
    throw std::runtime_error("Failed to open --json-out path for writing: " +
                             path);
  }

  ofs << std::fixed << std::setprecision(6);
  ofs << "{\n"
      << "  \"suite_layer\": \"macro\",\n"
      << "  \"results\": [\n";

  for (size_t i = 0; i < results.size(); ++i) {
    const MacroBenchResult& r = results[i];
    ofs << "    {\n"
        << "      \"id\": \"" << EscapeJsonString(r.id) << "\",\n"
        << "      \"suite\": \"" << EscapeJsonString(r.suite) << "\",\n"
        << "      \"unit\": \"" << EscapeJsonString(r.unit) << "\",\n"
        << "      \"primary_metric\": \"" << EscapeJsonString(r.primary_metric)
        << "\",\n"
        << "      \"lower_is_better\": "
        << (r.lower_is_better ? "true" : "false") << ",\n"
        << "      \"stats\": {\n"
        << "        \"median\": " << SanitizeFinite(r.median) << ",\n"
        << "        \"mean\": " << SanitizeFinite(r.mean) << ",\n"
        << "        \"p50\": " << SanitizeFinite(r.p50) << ",\n"
        << "        \"p95\": " << SanitizeFinite(r.p95) << ",\n"
        << "        \"p99\": " << SanitizeFinite(r.p99) << ",\n"
        << "        \"min\": " << SanitizeFinite(r.min) << ",\n"
        << "        \"max\": " << SanitizeFinite(r.max) << ",\n"
        << "        \"stddev\": " << SanitizeFinite(r.stddev) << ",\n"
        << "        \"cv_pct\": " << SanitizeFinite(r.cv_pct) << ",\n"
        << "        \"iterations\": " << r.iterations << "\n"
        << "      },\n"
        << "      \"counters\": {";

    if (!r.counters.empty()) {
      ofs << '\n';
      size_t c_idx = 0;
      for (const auto& [k, v] : r.counters) {
        ofs << "        \"" << EscapeJsonString(k)
            << "\": " << SanitizeFinite(v);
        if (++c_idx < r.counters.size()) {
          ofs << ',';
        }
        ofs << '\n';
      }
      ofs << "      },\n";
    } else {
      ofs << "},\n";
    }

    ofs << "      \"explain_top_ops\": [";
    if (!r.explain_top_ops.empty()) {
      ofs << '\n';
      for (size_t op_idx = 0; op_idx < r.explain_top_ops.size(); ++op_idx) {
        const ExplainOpStat& op = r.explain_top_ops[op_idx];
        ofs << "        {\"op\": \"" << EscapeJsonString(op.op)
            << "\", \"time_ms\": " << SanitizeFinite(op.time_ms)
            << ", \"rows\": " << op.rows << "}";
        if (op_idx + 1u < r.explain_top_ops.size()) {
          ofs << ',';
        }
        ofs << '\n';
      }
      ofs << "      ]\n";
    } else {
      ofs << "]\n";
    }

    ofs << "    }";
    if (i + 1u < results.size()) {
      ofs << ',';
    }
    ofs << '\n';
  }

  ofs << "  ]\n"
      << "}\n";
  ofs.flush();
  if (!ofs.good()) {
    throw std::runtime_error("Failed writing --json-out file: " + path);
  }
}

void ExecSqlOrThrow(Session* sess, std::string_view sql,
                    std::string_view context) {
  auto res = sess->Execute(sql);
  if (!res.ok()) {
    throw std::runtime_error(
        std::string(context) + ": [" +
        std::string(SqlStateCode(res.status().sql_state())) + "] " +
        std::string(res.status().message()));
  }
}

}  // namespace rocksql
