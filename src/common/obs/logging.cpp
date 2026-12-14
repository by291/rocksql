// =============================================================================
// common/obs/logging.cpp — Structured Logging v2 Runtime, Context & Formatters
// =============================================================================

#include "common/obs/logging.hpp"

#include "common/obs/flight_recorder.hpp"

#include <spdlog/async.h>
#include <spdlog/async_logger.h>
#include <spdlog/details/os.h>
#include <spdlog/details/thread_pool.h>
#include <spdlog/formatter.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/text_utils.hpp"

namespace rocksql {

namespace detail {

// Effective per-component minimum log level table read lock-free by
// `ShouldLog(comp, level)` on every `RSQL_LOG*` call site.
std::array<std::atomic<uint8_t>, kLogCompCount> g_effective_comp_levels = {
    static_cast<uint8_t>(LogLevel::INFO), static_cast<uint8_t>(LogLevel::INFO),
    static_cast<uint8_t>(LogLevel::INFO), static_cast<uint8_t>(LogLevel::INFO),
    static_cast<uint8_t>(LogLevel::INFO), static_cast<uint8_t>(LogLevel::INFO),
    static_cast<uint8_t>(LogLevel::INFO), static_cast<uint8_t>(LogLevel::INFO),
    static_cast<uint8_t>(LogLevel::INFO),
};

}  // namespace detail

namespace {

// Unified single-line logfmt prefix carrying millisecond timestamp, colorized
// severity level, OS thread id, and structured payload.
constexpr const char* kTextLogPattern =
    "[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [t:%t] %v";

// Sentinel value in `g_comp_overrides` meaning "inherit `g_global_level`".
constexpr uint8_t kInheritGlobalLevel = 0xFFu;

// Purely diagnostic thread-local correlation metadata (confined strictly to
// `common/obs/logging.cpp` per `scripts/check_layer_deps.py` Rule 2n; never alters
// SQL query semantics or execution behavior).
thread_local LogContext g_tls_log_context{};

// Re-entrancy guard preventing `CRITICAL` Flight Recorder auto-dumps from ever
// recursing back into themselves.
thread_local bool g_in_critical_dump = false;

// Monotonic process-wide query correlation ID generator (starts at 1 so `0`
// unambiguously means "no active query").
std::atomic<uint64_t> g_next_query_id{1};

// Cumulative emitted structured log counts indexed by `LogLevel` (`0..5`).
std::array<std::atomic<uint64_t>, kLogEmittedLevelCount> g_emitted_counts{};

// Monotonic cumulative async overrun drops preserved across `ReopenLogFile()`
// (`SIGHUP`) and runtime swaps so `pg_catalog.rocksql_log_stats` never resets
// its drop counter when a new `thread_pool` replaces an old one.
std::atomic<uint64_t> g_retired_dropped_async_messages{0};

// Protects `g_global_level`, `g_comp_overrides`, and updates to
// `detail::g_effective_comp_levels`.
std::mutex g_config_mu;
LogLevel g_global_level = LogLevel::INFO;
std::array<uint8_t, kLogCompCount> g_comp_overrides = {
    kInheritGlobalLevel, kInheritGlobalLevel, kInheritGlobalLevel,
    kInheritGlobalLevel, kInheritGlobalLevel, kInheritGlobalLevel,
    kInheritGlobalLevel, kInheritGlobalLevel, kInheritGlobalLevel,
};

// Sink and pipeline parameters remembered on the active `LoggingRuntime` so
// `ReopenLogFile()` can rebuild the rotating file sink on `SIGHUP` while
// leaving live runtime-tuned verbosity levels untouched.
struct ActiveSinkConfig {
  std::string file_path;
  size_t max_file_bytes = 50u * 1024u * 1024u;
  size_t max_files = 5;
  LogFormat format = LogFormat::TEXT;
  bool async_mode = false;
  size_t async_queue_size = 8192;
  uint32_t flush_interval_sec = 2;
};

// Lossless internal conversions between RockSQL `LogLevel` and
// `spdlog::level::level_enum`, kept strictly private to `logging.cpp` so no
// downstream translation unit ever includes `<spdlog/...>`.
[[nodiscard]] constexpr LogLevel ToLogLevel(
    spdlog::level::level_enum lvl) noexcept {
  switch (lvl) {
    case spdlog::level::trace:
      return LogLevel::TRACE;
    case spdlog::level::debug:
      return LogLevel::DEBUG;
    case spdlog::level::info:
      return LogLevel::INFO;
    case spdlog::level::warn:
      return LogLevel::WARN;
    case spdlog::level::err:
      return LogLevel::ERROR;
    case spdlog::level::critical:
      return LogLevel::CRITICAL;
    case spdlog::level::off:
    default:
      return LogLevel::OFF;
  }
}

[[nodiscard]] constexpr spdlog::level::level_enum ToSpdlogLevel(
    LogLevel lvl) noexcept {
  switch (lvl) {
    case LogLevel::TRACE:
      return spdlog::level::trace;
    case LogLevel::DEBUG:
      return spdlog::level::debug;
    case LogLevel::INFO:
      return spdlog::level::info;
    case LogLevel::WARN:
      return spdlog::level::warn;
    case LogLevel::ERROR:
      return spdlog::level::err;
    case LogLevel::CRITICAL:
      return spdlog::level::critical;
    case LogLevel::OFF:
    default:
      return spdlog::level::off;
  }
}

// Active logging runtime replaced atomically under `g_runtime_mu` by
// `InitLogging()` / `ReopenLogFile()` / `ShutdownLogging()`. Readers copy the
// `shared_ptr` under `g_runtime_mu` and immediately unlock before formatting
// or invoking sinks.
struct LoggingRuntime {
  std::shared_ptr<spdlog::details::thread_pool> thread_pool;
  std::shared_ptr<spdlog::logger> normal_logger;
  std::shared_ptr<spdlog::logger> emergency_logger;
  ActiveSinkConfig sink_cfg;
  LogFormat format = LogFormat::TEXT;
  size_t async_queue_size = 0;
  bool async_mode = false;
};

// Shared in-memory capture state owned by an active `ScopedLogCapture`.
struct CaptureState {
  mutable std::mutex mu;
  std::vector<std::string> lines;
  LogFormat format = LogFormat::TEXT;
};

// Leaf mutex guarding reads/swaps of `g_runtime` and `g_active_capture`. Never
// held while formatting messages or writing to spdlog sinks.
std::mutex g_runtime_mu;
std::shared_ptr<LoggingRuntime> g_runtime;
std::shared_ptr<CaptureState> g_active_capture;

// Formats a `system_clock::time_point` as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
void AppendUtcIsoTimestamp(fmt::memory_buffer& out,
                           std::chrono::system_clock::time_point tp) {
  const auto epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            tp.time_since_epoch())
                            .count();
  std::time_t secs = static_cast<std::time_t>(epoch_ms / 1000);
  int64_t ms = epoch_ms % 1000;
  if (ms < 0) {
    --secs;
    ms += 1000;
  }

  std::tm utc_tm{};
  ::gmtime_r(&secs, &utc_tm);
  fmt::format_to(std::back_inserter(out),
                 "{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}.{:03d}Z",
                 utc_tm.tm_year + 1900, utc_tm.tm_mon + 1, utc_tm.tm_mday,
                 utc_tm.tm_hour, utc_tm.tm_min, utc_tm.tm_sec,
                 static_cast<int>(ms));
}

// Custom `spdlog::formatter` wrapping pre-serialized JSON key/value bodies into
// complete single-line RFC 8259 JSON objects (`{"ts":...,"level":...,"tid":...,<body>}\n`).
class JsonEnvelopeFormatter final : public spdlog::formatter {
 public:
  void format(const spdlog::details::log_msg& msg,
              spdlog::memory_buf_t& dest) override {
    fmt::memory_buffer ts_buf;
    AppendUtcIsoTimestamp(ts_buf, msg.time);

    const char* lvl_name = LogLevelName(ToLogLevel(msg.level));
    fmt::format_to(std::back_inserter(dest),
                   "{{\"ts\":\"{}\",\"level\":\"{}\",\"tid\":{},",
                   std::string_view(ts_buf.data(), ts_buf.size()), lvl_name,
                   msg.thread_id);
    dest.append(msg.payload.data(), msg.payload.data() + msg.payload.size());
    dest.push_back('}');
    dest.push_back('\n');
  }

  std::unique_ptr<spdlog::formatter> clone() const override {
    return std::make_unique<JsonEnvelopeFormatter>();
  }
};

// Returns true for ASCII whitespace or control bytes (`<= 0x20` or `0x7F`)
// that should be collapsed into a single space inside single-line logs.
bool IsLogWhitespaceOrControl(unsigned char ch) noexcept {
  return ch <= 0x20u || ch == 0x7Fu;
}

std::string_view TrimAsciiWhitespace(std::string_view sv) noexcept {
  while (!sv.empty() &&
         IsLogWhitespaceOrControl(static_cast<unsigned char>(sv.front()))) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         IsLogWhitespaceOrControl(static_cast<unsigned char>(sv.back()))) {
    sv.remove_suffix(1);
  }
  return sv;
}

// Collapses whitespace/control bytes and truncates cleanly on a UTF-8
// codepoint boundary into `out` (appending `"..."` when truncated).
void SanitizeSingleLineUtf8(fmt::memory_buffer& out, std::string_view input,
                            size_t max_len) {
  bool pending_space = false;
  bool truncated = false;

  for (char i : input) {
    const unsigned char byte = static_cast<unsigned char>(i);

    if (IsLogWhitespaceOrControl(byte)) {
      if (out.size() > 0) {
        pending_space = true;
      }
      continue;
    }

    // Materialize a single collapsed space only when another non-whitespace
    // byte follows, so trailing whitespace after exact-`max_len` input never
    // triggers false truncation.
    const size_t needed = pending_space ? 2u : 1u;
    if (out.size() + needed > max_len) {
      truncated = true;
      break;
    }

    if (pending_space) {
      out.push_back(' ');
      pending_space = false;
    }

    out.push_back(static_cast<char>(byte));
  }

  if (!truncated) {
    return;
  }

  // Never leave a partial multi-byte UTF-8 sequence when truncating on a byte
  // boundary: drop any trailing UTF-8 continuation bytes (`10xxxxxx`) and an
  // incomplete leading byte (`11xxxxxx`) whose codepoint did not fit.
  if (out.size() > 0 &&
      (static_cast<unsigned char>(out[out.size() - 1]) & 0x80u) != 0u) {
    size_t lead = out.size() - 1;
    while (lead > 0 &&
           (static_cast<unsigned char>(out[lead]) & 0xC0u) == 0x80u) {
      --lead;
    }

    const unsigned char lead_byte = static_cast<unsigned char>(out[lead]);
    size_t expected_len = 1;
    if ((lead_byte & 0xE0u) == 0xC0u) {
      expected_len = 2;
    } else if ((lead_byte & 0xF0u) == 0xE0u) {
      expected_len = 3;
    } else if ((lead_byte & 0xF8u) == 0xF0u) {
      expected_len = 4;
    }

    if (out.size() - lead < expected_len) {
      out.resize(lead);
    }
  }

  while (out.size() > 0 && out[out.size() - 1] == ' ') {
    out.resize(out.size() - 1);
  }

  out.push_back('.');
  out.push_back('.');
  out.push_back('.');
}

// Recomputes `detail::g_effective_comp_levels` from `g_global_level` and
// `g_comp_overrides`. Caller MUST hold `g_config_mu`.
void RefreshEffectiveLevelsLocked() noexcept {
  const uint8_t global_u8 = static_cast<uint8_t>(g_global_level);
  for (size_t i = 0; i < kLogCompCount; ++i) {
    const uint8_t eff = (g_comp_overrides[i] == kInheritGlobalLevel)
                            ? global_u8
                            : g_comp_overrides[i];
    detail::g_effective_comp_levels[i].store(eff, std::memory_order_relaxed);
  }
}

// Builds a sinkless synchronous logger installed into `spdlog`'s global
// registry during `ShutdownLogging()` so `spdlog` drops its reference to any
// prior `async_logger` / `thread_pool`.
std::shared_ptr<spdlog::logger> CreateNullFallbackLogger() {
  auto sink = std::make_shared<spdlog::sinks::null_sink_mt>();
  auto logger = std::make_shared<spdlog::logger>("rocksql_null", sink);
  logger->set_level(spdlog::level::off);
  return logger;
}

// Builds a default synchronous TEXT stderr runtime for callers (e.g. unit
// tests) that emit `RSQL_LOG` without calling `InitLogging()` explicitly.
std::shared_ptr<LoggingRuntime> BuildDefaultSyncRuntime() {
  auto rt = std::make_shared<LoggingRuntime>();
  rt->format = LogFormat::TEXT;
  rt->async_mode = false;
  rt->async_queue_size = 0;

  std::vector<spdlog::sink_ptr> sinks;
  sinks.push_back(std::make_shared<spdlog::sinks::stderr_color_sink_mt>());

  rt->normal_logger =
      std::make_shared<spdlog::logger>("rocksql", sinks.begin(), sinks.end());
  rt->normal_logger->set_pattern(kTextLogPattern);
  rt->normal_logger->set_level(spdlog::level::trace);
  rt->normal_logger->flush_on(spdlog::level::warn);

  rt->emergency_logger = std::make_shared<spdlog::logger>(
      "rocksql_emergency", sinks.begin(), sinks.end());
  rt->emergency_logger->set_pattern(kTextLogPattern);
  rt->emergency_logger->set_level(spdlog::level::trace);
  rt->emergency_logger->flush_on(spdlog::level::trace);

  return rt;
}

// Flushes and destroys a retired `LoggingRuntime` strictly outside
// `g_runtime_mu` so async worker threads drain and join cleanly.
void TeardownRuntimeOutsideLock(
    std::shared_ptr<LoggingRuntime> old_rt) noexcept {
  if (!old_rt) {
    return;
  }
  try {
    if (old_rt->normal_logger) {
      old_rt->normal_logger->flush();
    }
    if (old_rt->emergency_logger) {
      old_rt->emergency_logger->flush();
    }
  } catch (...) {}
  // Drop loggers before the thread_pool so the thread_pool destructor joins
  // deterministically once no logger retains a weak/shared reference to it.
  // Accumulate overrun drops before releasing `thread_pool` so `GetLogStats()`
  // remains strictly monotonic across `SIGHUP` log reopens.
  old_rt->normal_logger.reset();
  old_rt->emergency_logger.reset();
  if (old_rt->thread_pool) {
    const uint64_t dropped =
        static_cast<uint64_t>(old_rt->thread_pool->overrun_counter());
    if (dropped > 0) {
      g_retired_dropped_async_messages.fetch_add(dropped,
                                                 std::memory_order_relaxed);
    }
  }
  old_rt->thread_pool.reset();
  old_rt.reset();
}

// Constructs a complete `LoggingRuntime` from `sink_cfg` strictly outside
// `g_runtime_mu` so filesystem or sink creation errors leave any currently
// active runtime untouched.
Result<std::shared_ptr<LoggingRuntime>> BuildLoggingRuntime(
    const ActiveSinkConfig& sink_cfg) {
  std::shared_ptr<LoggingRuntime> new_rt;
  try {
    new_rt = std::make_shared<LoggingRuntime>();
    new_rt->sink_cfg = sink_cfg;
    new_rt->format = sink_cfg.format;
    new_rt->async_mode = sink_cfg.async_mode;
    new_rt->async_queue_size =
        sink_cfg.async_mode ? std::max<size_t>(sink_cfg.async_queue_size, 64u)
                            : 0u;

    std::vector<spdlog::sink_ptr> sinks;
    if (sink_cfg.format == LogFormat::JSON) {
      // Plain stderr sink guarantees zero ANSI escape sequences in NDJSON.
      sinks.push_back(std::make_shared<spdlog::sinks::stderr_sink_mt>());
    } else {
      sinks.push_back(std::make_shared<spdlog::sinks::stderr_color_sink_mt>());
    }

    if (!sink_cfg.file_path.empty()) {
      const size_t max_bytes = (sink_cfg.max_file_bytes > 0)
                                   ? sink_cfg.max_file_bytes
                                   : (1024u * 1024u);
      const size_t max_files = std::max<size_t>(sink_cfg.max_files, 1u);

      sinks.push_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
          sink_cfg.file_path, max_bytes, max_files));
    }

    auto apply_formatter = [fmt_mode = sink_cfg.format](spdlog::logger& lg) {
      if (fmt_mode == LogFormat::JSON) {
        lg.set_formatter(std::make_unique<JsonEnvelopeFormatter>());
      } else {
        lg.set_pattern(kTextLogPattern);
      }
    };

    if (sink_cfg.async_mode) {
      new_rt->thread_pool = std::make_shared<spdlog::details::thread_pool>(
          new_rt->async_queue_size, /*thread_count=*/1u);
      new_rt->normal_logger = std::make_shared<spdlog::async_logger>(
          "rocksql", sinks.begin(), sinks.end(), new_rt->thread_pool,
          spdlog::async_overflow_policy::overrun_oldest);
    } else {
      new_rt->normal_logger = std::make_shared<spdlog::logger>(
          "rocksql", sinks.begin(), sinks.end());
    }

    apply_formatter(*new_rt->normal_logger);
    new_rt->normal_logger->set_level(spdlog::level::trace);
    new_rt->normal_logger->flush_on(spdlog::level::warn);

    // Emergency logger is always synchronous and flushes immediately on every
    // `ERROR` / `CRITICAL` record so fatal diagnostics survive abrupt exit.
    new_rt->emergency_logger = std::make_shared<spdlog::logger>(
        "rocksql_emergency", sinks.begin(), sinks.end());
    apply_formatter(*new_rt->emergency_logger);
    new_rt->emergency_logger->set_level(spdlog::level::trace);
    new_rt->emergency_logger->flush_on(spdlog::level::trace);
  } catch (const std::exception& ex) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to initialize logging (file='{}'): {}",
                          sink_cfg.file_path, ex.what());
  }

  return new_rt;
}

}  // namespace

// -----------------------------------------------------------------------------
// Canonical Names & Parsers
// -----------------------------------------------------------------------------

const char* LogCompName(LogComp comp) noexcept {
  switch (comp) {
    case LogComp::OPS:
      return "ops";
    case LogComp::AUDIT:
      return "audit";
    case LogComp::SQL:
      return "sql";
    case LogComp::STORAGE:
      return "storage";
    case LogComp::TXN:
      return "txn";
    case LogComp::COLUMNAR:
      return "columnar";
    case LogComp::GOVERNANCE:
      return "governance";
    case LogComp::EXEC:
      return "exec";
    case LogComp::OPTIMIZER:
      return "optimizer";
    case LogComp::kCount:
    default:
      return "ops";
  }
}

const char* LogLevelName(LogLevel level) noexcept {
  switch (level) {
    case LogLevel::TRACE:
      return "trace";
    case LogLevel::DEBUG:
      return "debug";
    case LogLevel::INFO:
      return "info";
    case LogLevel::WARN:
      return "warn";
    case LogLevel::ERROR:
      return "error";
    case LogLevel::CRITICAL:
      return "critical";
    case LogLevel::OFF:
    default:
      return "off";
  }
}

const char* LogFormatName(LogFormat format) noexcept {
  switch (format) {
    case LogFormat::TEXT:
      return "text";
    case LogFormat::JSON:
      return "json";
    default:
      return "text";
  }
}

Result<LogLevel> ParseLogLevel(std::string_view level_str) {
  const std::string_view trimmed = TrimAsciiWhitespace(level_str);
  std::string lower;
  lower.reserve(trimmed.size());
  for (char ch : trimmed) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }

  if (lower == "trace") {
    return LogLevel::TRACE;
  }
  if (lower == "debug") {
    return LogLevel::DEBUG;
  }
  if (lower == "info") {
    return LogLevel::INFO;
  }
  if (lower == "warn" || lower == "warning") {
    return LogLevel::WARN;
  }
  if (lower == "error" || lower == "err") {
    return LogLevel::ERROR;
  }
  if (lower == "critical" || lower == "crit") {
    return LogLevel::CRITICAL;
  }
  if (lower == "off") {
    return LogLevel::OFF;
  }

  return Status::Errorf(SqlState::INVALID_TEXT_REPRESENTATION,
                        "invalid log level '{}'; expected "
                        "trace|debug|info|warn|error|critical|off",
                        level_str);
}

Result<LogComp> ParseLogComp(std::string_view comp_str) {
  const std::string_view trimmed = TrimAsciiWhitespace(comp_str);
  std::string lower;
  lower.reserve(trimmed.size());
  for (char ch : trimmed) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }

  if (lower == "ops") {
    return LogComp::OPS;
  }
  if (lower == "audit") {
    return LogComp::AUDIT;
  }
  if (lower == "sql") {
    return LogComp::SQL;
  }
  if (lower == "storage") {
    return LogComp::STORAGE;
  }
  if (lower == "txn") {
    return LogComp::TXN;
  }
  if (lower == "columnar") {
    return LogComp::COLUMNAR;
  }
  if (lower == "governance") {
    return LogComp::GOVERNANCE;
  }
  if (lower == "exec") {
    return LogComp::EXEC;
  }
  if (lower == "optimizer") {
    return LogComp::OPTIMIZER;
  }

  return Status::Errorf(
      SqlState::INVALID_PARAMETER_VALUE,
      "invalid log component '{}'; expected "
      "ops|audit|sql|storage|txn|columnar|governance|exec|optimizer",
      comp_str);
}

Result<LogFormat> ParseLogFormat(std::string_view format_str) {
  const std::string_view trimmed = TrimAsciiWhitespace(format_str);
  std::string lower;
  lower.reserve(trimmed.size());
  for (char ch : trimmed) {
    lower.push_back(text_utils::ToLowerAscii(ch));
  }

  if (lower == "text") {
    return LogFormat::TEXT;
  }
  if (lower == "json") {
    return LogFormat::JSON;
  }

  return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                        "invalid log format '{}'; expected text|json",
                        format_str);
}

Result<std::vector<ComponentLevelOverride>> ParseComponentLogLevels(
    std::string_view spec) {
  std::vector<ComponentLevelOverride> overrides;
  const std::string_view trimmed_all = TrimAsciiWhitespace(spec);
  if (trimmed_all.empty()) {
    return overrides;
  }

  size_t pos = 0;
  while (pos <= trimmed_all.size()) {
    const size_t comma = trimmed_all.find(',', pos);
    const std::string_view raw_item =
        (comma == std::string_view::npos)
            ? trimmed_all.substr(pos)
            : trimmed_all.substr(pos, comma - pos);
    const std::string_view item = TrimAsciiWhitespace(raw_item);
    if (item.empty()) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "empty entry in log_components '{}'; expected comp=level pairs",
          spec);
    }

    const size_t eq = item.find('=');
    if (eq == std::string_view::npos || eq == 0 || eq + 1 >= item.size()) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "invalid log_components entry '{}'; expected comp=level", item);
    }

    const std::string_view comp_part = TrimAsciiWhitespace(item.substr(0, eq));
    const std::string_view lvl_part = TrimAsciiWhitespace(item.substr(eq + 1));

    auto comp_res = ParseLogComp(comp_part);
    if (!comp_res.ok()) {
      return comp_res.status();
    }

    std::string lvl_lower;
    lvl_lower.reserve(lvl_part.size());
    for (char ch : lvl_part) {
      lvl_lower.push_back(text_utils::ToLowerAscii(ch));
    }

    ComponentLevelOverride ov;
    ov.comp = comp_res.value();
    if (lvl_lower == "default" || lvl_lower == "inherit") {
      ov.level = std::nullopt;
    } else {
      auto lvl_res = ParseLogLevel(lvl_part);
      if (!lvl_res.ok()) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid level '{}' for log component '{}'",
                              lvl_part, comp_part);
      }
      ov.level = lvl_res.value();
    }

    overrides.push_back(ov);

    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }

  return overrides;
}

// -----------------------------------------------------------------------------
// Runtime Verbosity Control
// -----------------------------------------------------------------------------

void SetGlobalLogLevel(LogLevel level) noexcept {
  std::lock_guard<std::mutex> lk(g_config_mu);
  g_global_level = level;
  RefreshEffectiveLevelsLocked();
}

void SetComponentLogLevel(LogComp comp, LogLevel level) noexcept {
  const size_t idx = static_cast<size_t>(comp);
  if (idx >= kLogCompCount) {
    return;
  }
  std::lock_guard<std::mutex> lk(g_config_mu);
  g_comp_overrides[idx] = static_cast<uint8_t>(level);
  RefreshEffectiveLevelsLocked();
}

void ResetComponentLogLevel(LogComp comp) noexcept {
  const size_t idx = static_cast<size_t>(comp);
  if (idx >= kLogCompCount) {
    return;
  }
  std::lock_guard<std::mutex> lk(g_config_mu);
  g_comp_overrides[idx] = kInheritGlobalLevel;
  RefreshEffectiveLevelsLocked();
}

void ResetAllComponentLogLevels() noexcept {
  std::lock_guard<std::mutex> lk(g_config_mu);
  g_comp_overrides.fill(kInheritGlobalLevel);
  RefreshEffectiveLevelsLocked();
}

Status ApplyComponentLogLevels(std::string_view spec) {
  auto parsed_res = ParseComponentLogLevels(spec);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }

  std::lock_guard<std::mutex> lk(g_config_mu);
  g_comp_overrides.fill(kInheritGlobalLevel);
  for (const ComponentLevelOverride& ov : parsed_res.value()) {
    const size_t idx = static_cast<size_t>(ov.comp);
    g_comp_overrides[idx] = ov.level.has_value()
                                ? static_cast<uint8_t>(*ov.level)
                                : kInheritGlobalLevel;
  }
  RefreshEffectiveLevelsLocked();
  return Status::Ok();
}

std::string FormatComponentLogLevels() {
  std::array<uint8_t, kLogCompCount> snapshot{};
  {
    std::lock_guard<std::mutex> lk(g_config_mu);
    snapshot = g_comp_overrides;
  }

  std::string out;
  for (size_t i = 0; i < kLogCompCount; ++i) {
    if (snapshot[i] == kInheritGlobalLevel) {
      continue;
    }
    if (!out.empty()) {
      out.push_back(',');
    }
    out.append(LogCompName(static_cast<LogComp>(i)));
    out.push_back('=');
    out.append(LogLevelName(static_cast<LogLevel>(snapshot[i])));
  }
  return out;
}

LogLevel GetGlobalLogLevel() noexcept {
  std::lock_guard<std::mutex> lk(g_config_mu);
  return g_global_level;
}

LogFormat GetLogFormat() noexcept {
  std::lock_guard<std::mutex> lk(g_runtime_mu);
  if (g_runtime != nullptr) {
    return g_runtime->format;
  }
  return LogFormat::TEXT;
}

LogLevel GetEffectiveLogLevel(LogComp comp) noexcept {
  const size_t idx = static_cast<size_t>(comp);
  if (idx >= kLogCompCount) {
    return LogLevel::OFF;
  }
  return static_cast<LogLevel>(
      detail::g_effective_comp_levels[idx].load(std::memory_order_relaxed));
}

// -----------------------------------------------------------------------------
// Correlation Context (`LogContext` / `ScopedLogContext`)
// -----------------------------------------------------------------------------

LogContext CurrentLogContext() noexcept {
  return g_tls_log_context;
}

uint64_t NextQueryId() noexcept {
  return g_next_query_id.fetch_add(1, std::memory_order_relaxed);
}

ScopedLogContext::ScopedLogContext(const LogContext& ctx) noexcept
    : prev_(g_tls_log_context) {
  g_tls_log_context = ctx;
}

ScopedLogContext::~ScopedLogContext() noexcept {
  g_tls_log_context = prev_;
}

void ScopedLogContext::SetTxnId(uint64_t txn_id) noexcept {
  g_tls_log_context.txn_id = txn_id;
}

void ScopedLogContext::SetWorkloadTier(const char* tier) noexcept {
  g_tls_log_context.workload_tier = tier;
}

// -----------------------------------------------------------------------------
// String Sanitization & Escaping
// -----------------------------------------------------------------------------

std::string FormatSqlForLog(std::string_view sql, size_t max_len) {
  fmt::memory_buffer clean;
  SanitizeSingleLineUtf8(clean, sql, max_len);
  return std::string(clean.data(), clean.size());
}

void AppendQuotedLogValue(fmt::memory_buffer& out, std::string_view input,
                          size_t max_len) {
  fmt::memory_buffer clean;
  SanitizeSingleLineUtf8(clean, input, max_len);

  for (char ch : clean) {
    if (ch == '\\' || ch == '"') {
      out.push_back('\\');
    }
    out.push_back(ch);
  }
}

std::string QuoteLogValue(std::string_view input, size_t max_len) {
  fmt::memory_buffer out;
  AppendQuotedLogValue(out, input, max_len);
  return std::string(out.data(), out.size());
}

// -----------------------------------------------------------------------------
// Lock-Free Rate Limiter
// -----------------------------------------------------------------------------

bool LogRateLimiter::TryAcquire(uint64_t interval_ms,
                                uint64_t* out_suppressed) noexcept {
  const int64_t raw_ns =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const int64_t now_ns = (raw_ns <= 0) ? 1 : raw_ns;
  return TryAcquireAt(now_ns, interval_ms, out_suppressed);
}

bool LogRateLimiter::TryAcquireAt(int64_t now_ns, uint64_t interval_ms,
                                  uint64_t* out_suppressed) noexcept {
  if (now_ns <= 0) {
    now_ns = 1;
  }

  const int64_t interval_ns =
      (interval_ms > static_cast<uint64_t>(INT64_MAX / 1'000'000LL))
          ? INT64_MAX
          : static_cast<int64_t>(interval_ms) * 1'000'000LL;

  int64_t prev = last_emit_ns_.load(std::memory_order_relaxed);
  if (prev != 0 && (now_ns - prev) < interval_ns) {
    suppressed_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  if (last_emit_ns_.compare_exchange_strong(
          prev, now_ns, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    const uint64_t count = suppressed_.exchange(0, std::memory_order_acq_rel);
    if (out_suppressed != nullptr) {
      *out_suppressed = count;
    }
    return true;
  }

  suppressed_.fetch_add(1, std::memory_order_relaxed);
  return false;
}

// -----------------------------------------------------------------------------
// Runtime Lifecycle (`InitLogging` / `FlushLogging` / `ShutdownLogging`)
// -----------------------------------------------------------------------------

Status InitLogging(const LogConfig& config) {
  auto level_res = ParseLogLevel(config.level);
  if (!level_res.ok()) {
    return level_res.status();
  }
  const LogLevel global_level = level_res.value();

  auto overrides_res = ParseComponentLogLevels(config.component_levels);
  if (!overrides_res.ok()) {
    return overrides_res.status();
  }

  ActiveSinkConfig sink_cfg;
  sink_cfg.file_path = config.file_path;
  sink_cfg.max_file_bytes = config.max_file_bytes;
  sink_cfg.max_files = config.max_files;
  sink_cfg.format = config.format;
  sink_cfg.async_mode = config.async_mode;
  sink_cfg.async_queue_size = config.async_queue_size;
  sink_cfg.flush_interval_sec = config.flush_interval_sec;

  auto rt_res = BuildLoggingRuntime(sink_cfg);
  if (!rt_res.ok()) {
    return rt_res.status();
  }
  std::shared_ptr<LoggingRuntime> new_rt = std::move(rt_res).value();

  // Stop any previous periodic flusher before swapping loggers so `spdlog`'s
  // periodic worker thread never races teardown of the previous runtime.
  spdlog::flush_every(std::chrono::seconds(0));

  // Commit global + per-component verbosity atomically.
  {
    std::lock_guard<std::mutex> lk(g_config_mu);
    g_global_level = global_level;
    g_comp_overrides.fill(kInheritGlobalLevel);
    for (const ComponentLevelOverride& ov : overrides_res.value()) {
      const size_t idx = static_cast<size_t>(ov.comp);
      g_comp_overrides[idx] = ov.level.has_value()
                                  ? static_cast<uint8_t>(*ov.level)
                                  : kInheritGlobalLevel;
    }
    RefreshEffectiveLevelsLocked();
  }

  std::shared_ptr<LoggingRuntime> old_rt;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    old_rt = std::move(g_runtime);
    g_runtime = new_rt;
  }

  // Register `normal_logger` as spdlog's default logger so `flush_every`
  // flushes it automatically and any old default logger reference is dropped.
  spdlog::set_default_logger(new_rt->normal_logger);

  if (new_rt->async_mode && config.flush_interval_sec > 0) {
    spdlog::flush_every(std::chrono::seconds(config.flush_interval_sec));
  }

  TeardownRuntimeOutsideLock(std::move(old_rt));
  return Status::Ok();
}

Status ReopenLogFile() {
  ActiveSinkConfig sink_cfg;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    if (!g_runtime || g_runtime->sink_cfg.file_path.empty()) {
      return Status::Ok();
    }
    sink_cfg = g_runtime->sink_cfg;
  }

  auto rt_res = BuildLoggingRuntime(sink_cfg);
  if (!rt_res.ok()) {
    return rt_res.status();
  }
  std::shared_ptr<LoggingRuntime> new_rt = std::move(rt_res).value();

  // Stop periodic flushing before swapping so the flusher never races old
  // runtime teardown, while leaving live `g_global_level` and
  // `g_comp_overrides` completely intact.
  spdlog::flush_every(std::chrono::seconds(0));

  std::shared_ptr<LoggingRuntime> old_rt;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    old_rt = std::move(g_runtime);
    g_runtime = new_rt;
  }

  spdlog::set_default_logger(new_rt->normal_logger);

  if (new_rt->async_mode && sink_cfg.flush_interval_sec > 0) {
    spdlog::flush_every(std::chrono::seconds(sink_cfg.flush_interval_sec));
  }

  TeardownRuntimeOutsideLock(std::move(old_rt));

  RecordFlightEvent(LogComp::OPS, FlightEvent::LOG_REOPEN);
  RSQL_LOG(OPS, INFO, "log_reopened", KV("file_path", sink_cfg.file_path));
  FlushLogging();
  return Status::Ok();
}

void FlushLogging() noexcept {
  std::shared_ptr<LoggingRuntime> rt;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    rt = g_runtime;
  }

  if (!rt) {
    return;
  }

  try {
    if (rt->normal_logger) {
      rt->normal_logger->flush();
    }
    if (rt->emergency_logger) {
      rt->emergency_logger->flush();
    }
  } catch (...) {}
}

void ShutdownLogging() noexcept {
  try {
    spdlog::flush_every(std::chrono::seconds(0));
  } catch (...) {}

  std::shared_ptr<LoggingRuntime> old_rt;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    old_rt = std::move(g_runtime);
  }

  // Replace spdlog's global default logger so the registry drops its own
  // `shared_ptr` to `old_rt->normal_logger` before we join the async pool.
  try {
    spdlog::set_default_logger(CreateNullFallbackLogger());
  } catch (...) {}

  TeardownRuntimeOutsideLock(std::move(old_rt));
}

LogStatsSnapshot GetLogStats() noexcept {
  LogStatsSnapshot snap;
  for (size_t i = 0; i < kLogEmittedLevelCount; ++i) {
    snap.emitted_by_level[i] =
        g_emitted_counts[i].load(std::memory_order_relaxed);
  }

  std::shared_ptr<LoggingRuntime> rt;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    rt = g_runtime;
  }

  snap.dropped_async_messages =
      g_retired_dropped_async_messages.load(std::memory_order_relaxed);
  if (rt) {
    snap.async_mode = rt->async_mode;
    snap.async_queue_size = rt->async_queue_size;
    if (rt->thread_pool) {
      snap.dropped_async_messages +=
          static_cast<uint64_t>(rt->thread_pool->overrun_counter());
    }
  }

  return snap;
}

// -----------------------------------------------------------------------------
// Structured Serialization & Dispatch (`detail::*`)
// -----------------------------------------------------------------------------

namespace detail {

LogFormat ActiveLogFormat() noexcept {
  std::lock_guard<std::mutex> lk(g_runtime_mu);
  if (g_active_capture != nullptr) {
    return g_active_capture->format;
  }
  if (g_runtime != nullptr) {
    return g_runtime->format;
  }
  return LogFormat::TEXT;
}

void AppendEventHeader(fmt::memory_buffer& out, LogComp comp,
                       std::string_view event, uint8_t caller_corr_mask,
                       LogFormat format) {
  const LogContext ctx = CurrentLogContext();
  const char* comp_name = LogCompName(comp);

  if (format == LogFormat::JSON) {
    AppendLiteral(out, "\"comp\":\"");
    AppendLiteral(out, comp_name);
    out.push_back('"');

    if (ctx.conn_id != 0 && (caller_corr_mask & kHasConnId) == 0u) {
      fmt::format_to(std::back_inserter(out), ",\"conn_id\":{}", ctx.conn_id);
    }
    if (ctx.txn_id != 0 && (caller_corr_mask & kHasTxnId) == 0u) {
      fmt::format_to(std::back_inserter(out), ",\"txn_id\":{}", ctx.txn_id);
    }
    if (ctx.query_id != 0 && (caller_corr_mask & kHasQueryId) == 0u) {
      fmt::format_to(std::back_inserter(out), ",\"qid\":{}", ctx.query_id);
    }
    if (ctx.workload_tier != nullptr && ctx.workload_tier[0] != '\0' &&
        (caller_corr_mask & kHasTier) == 0u) {
      AppendLiteral(out, ",\"tier\":");
      AppendQuotedString(out, ctx.workload_tier, 64);
    }

    AppendLiteral(out, ",\"event\":");
    AppendQuotedString(out, event, 128);
    return;
  }

  // TEXT (logfmt) header: `[comp] [conn_id=... txn_id=... qid=... tier="..."] <event>`
  out.push_back('[');
  AppendLiteral(out, comp_name);
  out.push_back(']');

  if (ctx.conn_id != 0 && (caller_corr_mask & kHasConnId) == 0u) {
    fmt::format_to(std::back_inserter(out), " conn_id={}", ctx.conn_id);
  }
  if (ctx.txn_id != 0 && (caller_corr_mask & kHasTxnId) == 0u) {
    fmt::format_to(std::back_inserter(out), " txn_id={}", ctx.txn_id);
  }
  if (ctx.query_id != 0 && (caller_corr_mask & kHasQueryId) == 0u) {
    fmt::format_to(std::back_inserter(out), " qid={}", ctx.query_id);
  }
  if (ctx.workload_tier != nullptr && ctx.workload_tier[0] != '\0' &&
      (caller_corr_mask & kHasTier) == 0u) {
    AppendLiteral(out, " tier=");
    AppendQuotedString(out, ctx.workload_tier, 64);
  }

  out.push_back(' ');
  AppendLiteral(out, event);
}

void DumpFlightRecorderOnCritical() noexcept {
  if (g_in_critical_dump) {
    return;
  }

  struct DumpGuard {
    DumpGuard() noexcept { g_in_critical_dump = true; }
    ~DumpGuard() noexcept { g_in_critical_dump = false; }
  } guard;

  try {
    constexpr size_t kCriticalDumpLimit = 64;
    const std::vector<FlightRecord> records =
        SnapshotFlightRecorder(kCriticalDumpLimit);

    // Emit via `EmitStructuredLog` at `LogLevel::ERROR` (bypassing level
    // filtering so `--log-level=critical` still preserves crash causality) so
    // records flush synchronously via `emergency_logger` AND remain visible to
    // `ScopedLogCapture` in unit tests in both TEXT and JSON formats.
    detail::EmitStructuredLog(LogComp::OPS, LogLevel::ERROR,
                              "flight_recorder_dump_begin",
                              KV("events", records.size()));
    for (const FlightRecord& r : records) {
      detail::EmitStructuredLog(
          LogComp::OPS, LogLevel::ERROR, "flight_recorder_event",
          KV("shard", static_cast<uint32_t>(r.shard_id)), KV("seq", r.seq),
          KV("ts_ns", r.ts_ns), KV("ev_tid", r.tid),
          KV("ev_comp", LogCompName(r.comp)),
          KV("ev", FlightEventName(r.event)), KV("ev_conn", r.conn_id),
          KV("ev_txn", r.txn_id), KV("ev_qid", r.query_id), KV("arg0", r.arg0),
          KV("arg1", r.arg1), KV("arg2", r.arg2));
    }
    detail::EmitStructuredLog(LogComp::OPS, LogLevel::ERROR,
                              "flight_recorder_dump_end",
                              KV("events", records.size()));
  } catch (...) {}
}

void DispatchFormattedLog(LogComp comp, LogLevel level,
                          std::string_view formatted_body,
                          LogFormat formatted_as) noexcept {
  const size_t lvl_idx = static_cast<size_t>(level);
  if (lvl_idx < kLogEmittedLevelCount) {
    g_emitted_counts[lvl_idx].fetch_add(1, std::memory_order_relaxed);
  }

  std::shared_ptr<LoggingRuntime> rt;
  std::shared_ptr<CaptureState> cap;
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    cap = g_active_capture;
    if (!cap) {
      if (!g_runtime) {
        g_runtime = BuildDefaultSyncRuntime();
      }
      rt = g_runtime;
    }
  }

  try {
    // 1. In-memory test capture path (`ScopedLogCapture`).
    if (cap) {
      fmt::memory_buffer line;
      if (cap->format == LogFormat::JSON) {
        fmt::memory_buffer ts_buf;
        AppendUtcIsoTimestamp(ts_buf, std::chrono::system_clock::now());
        fmt::format_to(std::back_inserter(line),
                       "{{\"ts\":\"{}\",\"level\":\"{}\",\"tid\":{},",
                       std::string_view(ts_buf.data(), ts_buf.size()),
                       LogLevelName(level), spdlog::details::os::thread_id());
        if (formatted_as == LogFormat::JSON) {
          AppendLiteral(line, formatted_body);
        } else {
          AppendLiteral(line, "\"comp\":\"");
          AppendLiteral(line, LogCompName(comp));
          AppendLiteral(line, "\",\"msg\":");
          AppendQuotedString(line, formatted_body, 1024);
        }
        line.push_back('}');
      } else {
        fmt::format_to(std::back_inserter(line), "[{}] ", LogLevelName(level));
        AppendLiteral(line, formatted_body);
      }

      {
        std::lock_guard<std::mutex> cap_lk(cap->mu);
        cap->lines.emplace_back(line.data(), line.size());
      }
      if (level == LogLevel::CRITICAL) {
        DumpFlightRecorderOnCritical();
      }
      return;
    }

    if (!rt) {
      return;
    }

    // Defensive fallback if `InitLogging()` flipped format concurrently between
    // `ActiveLogFormat()` and `DispatchFormattedLog()`: wrap into valid JSON.
    fmt::memory_buffer fallback_buf;
    std::string_view payload = formatted_body;
    if (rt->format == LogFormat::JSON && formatted_as != LogFormat::JSON) {
      AppendLiteral(fallback_buf, "\"comp\":\"");
      AppendLiteral(fallback_buf, LogCompName(comp));
      AppendLiteral(fallback_buf, "\",\"msg\":");
      AppendQuotedString(fallback_buf, formatted_body, 1024);
      payload = std::string_view(fallback_buf.data(), fallback_buf.size());
    }

    const spdlog::level::level_enum spd_lvl = ToSpdlogLevel(level);
    if (level >= LogLevel::ERROR && rt->emergency_logger) {
      // Synchronous emergency bypass: writes and flushes before returning.
      rt->emergency_logger->log(spd_lvl, payload);
    } else if (rt->normal_logger) {
      rt->normal_logger->log(spd_lvl, payload);
    }

    if (level == LogLevel::CRITICAL) {
      DumpFlightRecorderOnCritical();
    }
  } catch (...) {}
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Hermetic Test Capture (`ScopedLogCapture`)
// -----------------------------------------------------------------------------

struct ScopedLogCapture::Impl {
  std::shared_ptr<CaptureState> state;
  std::shared_ptr<CaptureState> prev_capture;
  LogLevel prev_global_level = LogLevel::INFO;
  std::array<uint8_t, kLogCompCount> prev_comp_overrides{};
};

ScopedLogCapture::ScopedLogCapture(LogCaptureOptions opts)
    : impl_(std::make_unique<Impl>()) {
  impl_->state = std::make_shared<CaptureState>();
  impl_->state->format = opts.format;

  auto parsed_overrides = ParseComponentLogLevels(opts.component_levels);

  // Save and override verbosity atomically.
  {
    std::lock_guard<std::mutex> lk(g_config_mu);
    impl_->prev_global_level = g_global_level;
    impl_->prev_comp_overrides = g_comp_overrides;

    g_global_level = opts.min_level;
    g_comp_overrides.fill(kInheritGlobalLevel);
    if (parsed_overrides.ok()) {
      for (const ComponentLevelOverride& ov : parsed_overrides.value()) {
        const size_t idx = static_cast<size_t>(ov.comp);
        g_comp_overrides[idx] = ov.level.has_value()
                                    ? static_cast<uint8_t>(*ov.level)
                                    : kInheritGlobalLevel;
      }
    }
    RefreshEffectiveLevelsLocked();
  }

  // Install active capture buffer (supporting nested `ScopedLogCapture`).
  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    impl_->prev_capture = std::move(g_active_capture);
    g_active_capture = impl_->state;
  }
}

ScopedLogCapture::ScopedLogCapture(LogLevel min_level, LogFormat format,
                                   std::string_view component_levels)
    : ScopedLogCapture(LogCaptureOptions{
          .min_level = min_level,
          .format = format,
          .component_levels = component_levels,
      }) {}

ScopedLogCapture::~ScopedLogCapture() {
  if (!impl_) {
    return;
  }

  {
    std::lock_guard<std::mutex> lk(g_runtime_mu);
    g_active_capture = std::move(impl_->prev_capture);
  }

  {
    std::lock_guard<std::mutex> lk(g_config_mu);
    g_global_level = impl_->prev_global_level;
    g_comp_overrides = impl_->prev_comp_overrides;
    RefreshEffectiveLevelsLocked();
  }
}

std::vector<std::string> ScopedLogCapture::Lines() const {
  if (!impl_ || !impl_->state) {
    return {};
  }
  std::lock_guard<std::mutex> lk(impl_->state->mu);
  return impl_->state->lines;
}

std::string ScopedLogCapture::Joined() const {
  const std::vector<std::string> lines = Lines();
  std::string out;
  for (const std::string& line : lines) {
    out += line;
    out.push_back('\n');
  }
  return out;
}

void ScopedLogCapture::Clear() {
  if (!impl_ || !impl_->state) {
    return;
  }
  std::lock_guard<std::mutex> lk(impl_->state->mu);
  impl_->state->lines.clear();
}

}  // namespace rocksql
