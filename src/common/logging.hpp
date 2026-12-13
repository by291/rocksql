#pragma once

// =============================================================================
// common/logging.hpp — Structured Logging v2, Correlation Context & Rate Limits
// =============================================================================
//
// Provides RockSQL's engine-wide structured logging subsystem strictly inside
// `rocksql_common` (preserving the acyclic CMake static library DAG):
//   - Component-scoped verbosity (`LogComp`) backed by a lock-free atomic level
//     table (`ShouldLog()` costs one `relaxed` atomic load when disabled).
//   - Typed structured logging (`event` + `KV(key, value)`) serialized directly
//     into a stack `fmt::memory_buffer` as either single-line logfmt (`TEXT`)
//     or flat RFC 8259 NDJSON (`JSON`), with automatic string sanitization and
//     UTF-8-safe truncation.
//   - Thread-local diagnostic correlation (`LogContext` / `ScopedLogContext`:
//     `conn_id`, `txn_id`, `qid`, `tier`) automatically injected and
//     deduplicated against explicit caller fields.
//   - Dual-track runtime pipeline: bounded `spdlog::async_logger`
//     (`overrun_oldest` + drop accounting + periodic flush) for `TRACE..WARN`
//     in standalone servers, synchronous immediate-flush bypass for
//     `ERROR`/`CRITICAL`, and zero-background-thread synchronous default in
//     embedded `DbConfig{}` and unit tests.
//   - Per-callsite lock-free rate limiting (`LogRateLimiter`,
//     `RSQL_LOG_EVERY_N_MS`, `RSQL_LOG_ONCE`), non-swallowing `LogIfError()`,
//     and hermetic in-memory test capture (`ScopedLogCapture`).
//
// Layering Invariant:
//   Must NEVER include `cooperative_scheduler.hpp`, `<spdlog/spdlog.h>`, or
//   any higher domain module header so all 214+ translation units compile fast
//   and cleanly with zero cycles.
// =============================================================================

#include <fmt/format.h>
#include <spdlog/common.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// 1. Components, Levels & Output Formats
// -----------------------------------------------------------------------------

// Logical engine components supporting independent verbosity overrides.
enum class LogComp : uint8_t {
  OPS = 0,    // "ops"        — server/DB lifecycle, config, recovery, heartbeat
  AUDIT = 1,  // "audit"      — DDL, connections, pg_cancel/terminate_backend
  SQL = 2,    // "sql"        — slow queries, query_complete/error, wire traces
  STORAGE = 3,  // "storage"    — RocksDB bridge, WAL, SpillEngine
  TXN = 4,  // "txn"        — group commit, locks, SSI, MVCC GC, ChangeStream
  COLUMNAR = 5,  // "columnar"   — PAX backfill, sync, resync, flush, compaction
  GOVERNANCE =
      6,     // "governance" — RootMemoryPool, elastic cache, scheduler, stats
  EXEC = 7,  // "exec"       — AQE, parallel gather/DAG, operator spill/skew
  OPTIMIZER =
      8,  // "optimizer"  — DPhyp fallback, rewrite convergence, PSP, cost
  kCount = 9,
};

inline constexpr size_t kLogCompCount = static_cast<size_t>(LogComp::kCount);

// Structured log severity levels mapped 1:1 to `spdlog::level::level_enum`.
enum class LogLevel : uint8_t {
  TRACE = 0,
  DEBUG = 1,
  INFO = 2,
  WARN = 3,
  ERROR = 4,
  CRITICAL = 5,
  OFF = 6,
};

inline constexpr size_t kLogEmittedLevelCount =
    static_cast<size_t>(LogLevel::OFF);

// Structured log wire/file encoding selected via `--log-format`.
enum class LogFormat : uint8_t {
  TEXT = 0,  // Single-line human-readable logfmt (default)
  JSON = 1,  // Flat RFC 8259 NDJSON (zero ANSI escape codes)
};

// Parsed per-component verbosity override (`level == std::nullopt` clears an
// explicit override back to inheriting the global log level).
struct ComponentLevelOverride {
  LogComp comp = LogComp::OPS;
  std::optional<LogLevel> level;
};

// Canonical lowercase names for `LogComp` and `LogLevel`.
[[nodiscard]] const char* LogCompName(LogComp comp) noexcept;
[[nodiscard]] const char* LogLevelName(LogLevel level) noexcept;
[[nodiscard]] const char* LogFormatName(LogFormat format) noexcept;

// Lossless conversions between RockSQL `LogLevel` and `spdlog::level_enum`.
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

// Classifies every PostgreSQL SQLSTATE into its canonical server log severity.
//
// Severity policy:
//   - `ERROR`: Internal engine invariants/bugs (`XX000`).
//   - `WARN`:  Operational pressure, concurrency contention, cancellations,
//              timeouts, resource limits, sequence exhaustion, or protocol
//              violations that operators need visible at default `INFO`.
//   - `DEBUG`: Normal client/application mistakes (syntax, missing objects,
//              constraint violations, invalid input) so user typos never
//              flood production server logs.
//
// Exhaustiveness invariant: intentionally omits `default:` so `-Wswitch`
// forces every future `SqlState` enumerator to be classified deliberately.
[[nodiscard]] constexpr LogLevel SqlStateLogLevel(SqlState state) noexcept {
  switch (state) {
    // Internal engine invariant failures -> ERROR.
    case SqlState::INTERNAL_ERROR:
      return LogLevel::ERROR;

    // Operational pressure, resource limits, contention, timeouts, protocol
    // violations, and sequence exhaustion -> WARN (visible at default INFO).
    case SqlState::SERIALIZATION_FAILURE:
    case SqlState::DEADLOCK_DETECTED:
    case SqlState::DISK_FULL:
    case SqlState::OUT_OF_MEMORY:
    case SqlState::TOO_MANY_CONNECTIONS:
    case SqlState::CONFIGURATION_LIMIT_EXCEEDED:
    case SqlState::LOCK_NOT_AVAILABLE:
    case SqlState::QUERY_CANCELED:
    case SqlState::ADMIN_SHUTDOWN:
    case SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT:
    case SqlState::PROTOCOL_VIOLATION:
    case SqlState::IO_ERROR:
    case SqlState::INSUFFICIENT_PRIVILEGE:
    case SqlState::SEQUENCE_GENERATOR_LIMIT_EXCEEDED:
      return LogLevel::WARN;

    // Normal client/application errors (syntax, schema/binding, constraints,
    // data conversion, transaction state misuse, unsupported features) -> DEBUG.
    case SqlState::OK:
    case SqlState::SYNTAX_ERROR:
    case SqlState::UNDEFINED_TABLE:
    case SqlState::DUPLICATE_PREPARED_STATEMENT:
    case SqlState::DUPLICATE_SCHEMA:
    case SqlState::DUPLICATE_TABLE:
    case SqlState::INVALID_COLUMN_REFERENCE:
    case SqlState::INVALID_TABLE_DEFINITION:
    case SqlState::WINDOWING_ERROR:
    case SqlState::DUPLICATE_COLUMN:
    case SqlState::AMBIGUOUS_COLUMN:
    case SqlState::UNDEFINED_COLUMN:
    case SqlState::UNDEFINED_OBJECT:
    case SqlState::DUPLICATE_OBJECT:
    case SqlState::DUPLICATE_ALIAS:
    case SqlState::AMBIGUOUS_FUNCTION:
    case SqlState::GROUPING_ERROR:
    case SqlState::DATATYPE_MISMATCH:
    case SqlState::WRONG_OBJECT_TYPE:
    case SqlState::INVALID_FOREIGN_KEY:
    case SqlState::UNDEFINED_FUNCTION:
    case SqlState::GENERATED_ALWAYS:
    case SqlState::RESERVED_NAME:
    case SqlState::INDETERMINATE_DATATYPE:
    case SqlState::INVALID_RECURSION:
    case SqlState::INVALID_SCHEMA_NAME:
    case SqlState::CARDINALITY_VIOLATION:
    case SqlState::DATA_EXCEPTION:
    case SqlState::BAD_COPY_FILE_FORMAT:
    case SqlState::NOT_NULL_VIOLATION:
    case SqlState::FOREIGN_KEY_VIOLATION:
    case SqlState::UNIQUE_VIOLATION:
    case SqlState::CHECK_VIOLATION:
    case SqlState::NUMERIC_OUT_OF_RANGE:
    case SqlState::NULL_VALUE_NOT_ALLOWED:
    case SqlState::INVALID_DATETIME_FORMAT:
    case SqlState::DATETIME_FIELD_OVERFLOW:
    case SqlState::SUBSTRING_ERROR:
    case SqlState::DIVISION_BY_ZERO:
    case SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE:
    case SqlState::INVALID_ARGUMENT_FOR_NTH_VALUE:
    case SqlState::INVALID_REGULAR_EXPRESSION:
    case SqlState::INVALID_ARGUMENT_FOR_LOGARITHM:
    case SqlState::INVALID_ARGUMENT_FOR_POWER_FUNCTION:
    case SqlState::INVALID_ARGUMENT_FOR_NTILE:
    case SqlState::INVALID_PARAMETER_VALUE:
    case SqlState::ARRAY_SUBSCRIPT_ERROR:
    case SqlState::INVALID_TEXT_REPRESENTATION:
    case SqlState::UNTRANSLATABLE_CHARACTER:
    case SqlState::DEPENDENT_OBJECTS_STILL_EXIST:
    case SqlState::ACTIVE_SQL_TRANSACTION:
    case SqlState::READ_ONLY_SQL_TRANSACTION:
    case SqlState::NO_ACTIVE_SQL_TRANSACTION:
    case SqlState::IN_FAILED_SQL_TRANSACTION:
    case SqlState::INVALID_SQL_STATEMENT_NAME:
    case SqlState::INVALID_CURSOR_NAME:
    case SqlState::INVALID_SAVEPOINT_SPECIFICATION:
    case SqlState::PROGRAM_LIMIT_EXCEEDED:
    case SqlState::STATEMENT_TOO_COMPLEX:
    case SqlState::OBJECT_NOT_IN_PREREQUISITE_STATE:
    case SqlState::CANT_CHANGE_RUNTIME_PARAM:
    case SqlState::FEATURE_NOT_SUPPORTED:
      return LogLevel::DEBUG;
  }

  return LogLevel::ERROR;
}

// Parses a textual severity name (case-insensitive: `trace`, `debug`, `info`,
// `warn`/`warning`, `error`/`err`, `critical`/`crit`, `off`) into
// `spdlog::level::level_enum`.
[[nodiscard]] Result<spdlog::level::level_enum> ParseLogLevel(
    std::string_view level_str);

// Parses a component name (`ops`, `audit`, `sql`, `storage`, `txn`, `columnar`,
// `governance`, `exec`, `optimizer`, case-insensitive).
[[nodiscard]] Result<LogComp> ParseLogComp(std::string_view comp_str);

// Parses an output format name (`text` or `json`, case-insensitive).
[[nodiscard]] Result<LogFormat> ParseLogFormat(std::string_view format_str);

// Parses a comma-separated component override specification such as
// `"columnar=debug,txn=trace,ops=default"`. Empty/whitespace-only input returns
// an empty vector. Invalid components, syntax, or levels return SQLSTATE 22023.
[[nodiscard]] Result<std::vector<ComponentLevelOverride>>
ParseComponentLogLevels(std::string_view spec);

// -----------------------------------------------------------------------------
// 2. Configuration & Runtime Lifecycle
// -----------------------------------------------------------------------------

// Configuration parameters controlling RockSQL's structured logging runtime.
struct LogConfig {
  // Minimum global severity level (`trace`, `debug`, `info`, `warn`, `error`,
  // `critical`, `off`).
  std::string level = "info";

  // Optional filesystem path for an additional rotating file sink. When empty,
  // only the stderr sink is registered.
  std::string file_path;

  // Rotation limits used when `file_path` is non-empty (50 MiB × 5 files).
  size_t max_file_bytes = 50u * 1024u * 1024u;
  size_t max_files = 5;

  // Output encoding (`TEXT` logfmt vs. `JSON` RFC 8259 NDJSON).
  LogFormat format = LogFormat::TEXT;

  // Optional comma-separated per-component verbosity overrides applied on top
  // of `level` (e.g. `"columnar=debug,txn=trace"`).
  std::string component_levels;

  // When `true`, `TRACE..WARN` records dispatch through a bounded
  // `spdlog::async_logger` (`overrun_oldest` policy + periodic flush) while
  // `ERROR`/`CRITICAL` bypass synchronously with immediate flush. When `false`
  // (embedded `DbConfig{}` default), all records dispatch synchronously with
  // zero background logger threads.
  bool async_mode = false;

  // Bounded MPSC ring capacity (number of queued log messages) when
  // `async_mode == true`.
  size_t async_queue_size = 8192;

  // Periodic flush interval in seconds when `async_mode == true` (`0` disables
  // periodic background flushing).
  uint32_t flush_interval_sec = 2;

  // Convenience constructor projecting logging knobs directly from `DbConfig`.
  // Invalid `cfg.log_format` values fall back to `LogFormat::TEXT` (CLI parsing
  // validates `cfg.log_format` upfront before `InitLogging()`).
  static LogConfig FromDbConfig(const DbConfig& cfg) {
    LogConfig out;
    out.level = cfg.log_level;
    out.file_path = cfg.log_file;
    if (auto fmt_res = ParseLogFormat(cfg.log_format); fmt_res.ok()) {
      out.format = fmt_res.value();
    }
    out.component_levels = cfg.log_components;
    out.async_mode = cfg.log_async;
    return out;
  }
};

// Point-in-time snapshot of logging subsystem counters for telemetry & tests.
struct LogStatsSnapshot {
  std::array<uint64_t, kLogEmittedLevelCount> emitted_by_level{};
  uint64_t dropped_async_messages = 0;
  size_t async_queue_size = 0;
  bool async_mode = false;
};

// Configures and installs RockSQL's structured logging runtime. Safe to call
// repeatedly (cleanly drains and destroys any previous async thread pool before
// activating the new runtime). Never throws across engine boundaries.
[[nodiscard]] Status InitLogging(const LogConfig& config);

// Flushes the active normal and emergency loggers synchronously (no-op if not
// yet initialized or already shut down).
void FlushLogging() noexcept;

// Stops periodic flushing, drains and flushes any queued asynchronous log
// records, joins the async logger worker thread, and resets runtime state.
// Safe to invoke multiple times (idempotent).
void ShutdownLogging() noexcept;

// Reopens the active rotating log file sink in place (for `SIGHUP` logrotate
// integration) without reverting live runtime-tuned global or per-component log
// levels. No-op returning `Ok()` when logging only to stderr.
[[nodiscard]] Status ReopenLogFile();

// Returns cumulative emitted log counts by severity and async overrun drops.
[[nodiscard]] LogStatsSnapshot GetLogStats() noexcept;

// Returns the active logging output format (`TEXT` or `JSON`).
[[nodiscard]] LogFormat GetLogFormat() noexcept;

// Runtime verbosity control (thread-safe; designed for M3 GUC integration and
// targeted diagnostics without restarting the server).
void SetGlobalLogLevel(LogLevel level) noexcept;
void SetComponentLogLevel(LogComp comp, LogLevel level) noexcept;
void ResetComponentLogLevel(LogComp comp) noexcept;
void ResetAllComponentLogLevels() noexcept;
[[nodiscard]] Status ApplyComponentLogLevels(std::string_view spec);
[[nodiscard]] std::string FormatComponentLogLevels();
[[nodiscard]] LogLevel GetGlobalLogLevel() noexcept;
[[nodiscard]] LogLevel GetEffectiveLogLevel(LogComp comp) noexcept;

// -----------------------------------------------------------------------------
// 3. Fast-Path Atomic Level Check
// -----------------------------------------------------------------------------

namespace detail {

// Effective resolved minimum level per component (written under `g_config_mu`,
// read lock-free with `memory_order_relaxed` on every `RSQL_LOG` check).
extern std::array<std::atomic<uint8_t>, kLogCompCount> g_effective_comp_levels;

}  // namespace detail

// Lock-free hot-path verbosity filter paying one relaxed atomic load (< 1 ns).
[[nodiscard]] inline bool ShouldLog(LogComp comp, LogLevel level) noexcept {
  if (level == LogLevel::OFF) {
    return false;
  }

  const size_t idx = static_cast<size_t>(comp);
  if (idx >= kLogCompCount) {
    return false;
  }

  const uint8_t min_lvl =
      detail::g_effective_comp_levels[idx].load(std::memory_order_relaxed);
  return min_lvl != static_cast<uint8_t>(LogLevel::OFF) &&
         static_cast<uint8_t>(level) >= min_lvl;
}

// -----------------------------------------------------------------------------
// 4. Thread-Local Diagnostic Correlation Context
// -----------------------------------------------------------------------------

// Lightweight 32-byte POD correlation metadata carried on the current execution
// thread (confined strictly to `src/common/logging.cpp` per Rule 2n) and
// propagated by value across `CooperativeScheduler::SubmitAsync` /
// `RunParallel`. Purely diagnostic — never influences SQL execution semantics.
struct LogContext {
  uint32_t conn_id = 0;
  uint64_t txn_id = 0;
  uint64_t query_id = 0;
  const char* workload_tier = nullptr;  // Static literal (e.g. "L0_OLTP")
};

// Returns a snapshot of the calling thread's active correlation context.
[[nodiscard]] LogContext CurrentLogContext() noexcept;

// Allocates a process-wide monotonically increasing query correlation ID (>= 1).
[[nodiscard]] uint64_t NextQueryId() noexcept;

// RAII guard installing `ctx` on the current thread and restoring the previous
// `LogContext` upon destruction. Supports nesting across internal helper calls.
class ScopedLogContext {
 public:
  explicit ScopedLogContext(const LogContext& ctx) noexcept;
  ~ScopedLogContext() noexcept;

  ScopedLogContext(const ScopedLogContext&) = delete;
  ScopedLogContext& operator=(const ScopedLogContext&) = delete;

  // Updates mutable fields of the currently active thread-local context in
  // place (e.g. on transaction begin/commit/abort or MLFQ tier demotion).
  static void SetTxnId(uint64_t txn_id) noexcept;
  static void SetWorkloadTier(const char* tier) noexcept;

 private:
  LogContext prev_;
};

// -----------------------------------------------------------------------------
// 5. String Sanitization & Safe Structured Field Escaping
// -----------------------------------------------------------------------------

// Formats arbitrary SQL text into a compact single-line excerpt:
//   - Strips leading/trailing ASCII whitespace and control bytes.
//   - Collapses internal runs of whitespace / `\r` / `\n` / `\t` / control
//     bytes into a single ASCII space.
//   - Truncates cleanly to at most `max_len` bytes on a UTF-8 codepoint
//     boundary and appends `"..."` when truncated.
[[nodiscard]] std::string FormatSqlForLog(std::string_view sql,
                                          size_t max_len = 256);

// Sanitizes and escapes arbitrary text for double-quoted logfmt and RFC 8259
// JSON string values: collapses ASCII whitespace/control bytes into a single
// space, escapes `\` -> `\\` and `"` -> `\"`, and truncates UTF-8-safely to
// `max_len` raw/collapsed bytes (appending `"..."` when truncated).
[[nodiscard]] std::string QuoteLogValue(std::string_view input,
                                        size_t max_len = 512);

// Appends the escaped body of `QuoteLogValue(input, max_len)` directly into
// `out` (without surrounding quotes) with zero intermediate `std::string`
// allocation.
void AppendQuotedLogValue(fmt::memory_buffer& out, std::string_view input,
                          size_t max_len = 512);

// -----------------------------------------------------------------------------
// 6. Typed Key-Value Structured Fields (`KV`, `LogFixed2`, `LogSql`)
// -----------------------------------------------------------------------------

template <typename T>
struct LogField {
  std::string_view key;
  const T& value;
};

// Explicit 2-decimal fixed floating-point wrapper (e.g., elapsed_ms).
struct LogFixed2 {
  double value = 0.0;
};

// Explicit SQL field wrapper applying `FormatSqlForLog` truncation limits
// (default 256 bytes) plus quote/backslash escaping.
struct LogSql {
  std::string_view sql;
  size_t max_len = 256;
};

// Constructs a typed structured log field for `RSQL_LOG(...)`.
template <typename T>
[[nodiscard]] constexpr LogField<T> KV(std::string_view key,
                                       const T& value) noexcept {
  return LogField<T>{key, value};
}

// -----------------------------------------------------------------------------
// 7. Lock-Free Per-Callsite Rate Limiter
// -----------------------------------------------------------------------------

// Lock-free steady-clock rate limiter embedded as a `static` local inside
// `RSQL_LOG_EVERY_N_MS`. Tracks suppressed invocations between emissions so
// callers automatically report `suppressed=N` when the window reopens.
class LogRateLimiter {
 public:
  LogRateLimiter() noexcept = default;

  // Returns `true` if at least `interval_ms` milliseconds have elapsed since
  // the previous permitted emission (or on the very first call). On `true`,
  // `*out_suppressed` receives the number of calls suppressed since the prior
  // emission.
  [[nodiscard]] bool TryAcquire(uint64_t interval_ms,
                                uint64_t* out_suppressed) noexcept;

  // Deterministic overload accepting an explicit monotonic timestamp in
  // nanoseconds (`>= 1`) for sleep-free unit testing.
  [[nodiscard]] bool TryAcquireAt(int64_t now_ns, uint64_t interval_ms,
                                  uint64_t* out_suppressed) noexcept;

 private:
  std::atomic<int64_t> last_emit_ns_{0};
  std::atomic<uint64_t> suppressed_{0};
};

// -----------------------------------------------------------------------------
// 8. Hermetic In-Memory Test Capture (`ScopedLogCapture`)
// -----------------------------------------------------------------------------

struct LogCaptureOptions {
  LogLevel min_level = LogLevel::DEBUG;
  LogFormat format = LogFormat::TEXT;
  std::string_view component_levels;  // Optional "comp=level,..." overrides
};

// RAII test fixture redirecting all structured v2 logs into an in-memory
// vector with temporary global/component verbosity and format overrides.
// Restores exact prior verbosity and sink routing on destruction.
class ScopedLogCapture {
 public:
  explicit ScopedLogCapture(LogCaptureOptions opts = {});
  ScopedLogCapture(LogLevel min_level, LogFormat format = LogFormat::TEXT,
                   std::string_view component_levels = {});
  ~ScopedLogCapture();

  ScopedLogCapture(const ScopedLogCapture&) = delete;
  ScopedLogCapture& operator=(const ScopedLogCapture&) = delete;

  [[nodiscard]] std::vector<std::string> Lines() const;
  [[nodiscard]] std::string Joined() const;
  void Clear();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// -----------------------------------------------------------------------------
// 9. Internal Stack-Buffer Serializer & Dispatch Plumbing
// -----------------------------------------------------------------------------

namespace detail {

// Bitmask recording which correlation keys the caller explicitly passed via
// `KV(...)` so automatic `LogContext` injection never emits duplicate keys.
enum CorrelationKeyMask : uint8_t {
  kHasConnId = 1u << 0,
  kHasTxnId = 1u << 1,
  kHasQueryId = 1u << 2,
  kHasTier = 1u << 3,
};

[[nodiscard]] inline uint8_t KeyCorrelationBit(std::string_view key) noexcept {
  if (key == "conn_id") {
    return kHasConnId;
  }
  if (key == "txn_id") {
    return kHasTxnId;
  }
  if (key == "qid") {
    return kHasQueryId;
  }
  if (key == "tier") {
    return kHasTier;
  }
  return 0u;
}

template <typename... Ts>
[[nodiscard]] inline uint8_t CollectCallerCorrelationMask(
    const LogField<Ts>&... fields) noexcept {
  uint8_t mask = 0u;
  ((mask |= KeyCorrelationBit(fields.key)), ...);
  return mask;
}

inline void AppendLiteral(fmt::memory_buffer& out, std::string_view sv) {
  out.append(sv.data(), sv.data() + sv.size());
}

inline void AppendQuotedString(fmt::memory_buffer& out, std::string_view sv,
                               size_t max_len = 512) {
  out.push_back('"');
  AppendQuotedLogValue(out, sv, max_len);
  out.push_back('"');
}

inline void AppendSingleChar(fmt::memory_buffer& out, char ch) {
  const unsigned char u = static_cast<unsigned char>(ch);
  out.push_back('"');
  if (ch == '\\' || ch == '"') {
    out.push_back('\\');
    out.push_back(ch);
  } else if (u >= 0x20u && u < 0x7Fu) {
    out.push_back(ch);
  } else {
    fmt::format_to(std::back_inserter(out), "0x{:02x}", u);
  }
  out.push_back('"');
}

inline void AppendFloatValue(fmt::memory_buffer& out, double val,
                             bool fixed_two, LogFormat format) {
  if (!std::isfinite(val)) {
    const std::string_view token =
        std::isnan(val) ? "NaN" : (val > 0.0 ? "Infinity" : "-Infinity");
    if (format == LogFormat::JSON) {
      out.push_back('"');
      AppendLiteral(out, token);
      out.push_back('"');
    } else {
      const std::string_view text_tok =
          std::isnan(val) ? "nan" : (val > 0.0 ? "inf" : "-inf");
      AppendLiteral(out, text_tok);
    }
    return;
  }

  // Normalize negative zero (`-0.0`) so logs never emit `-0` or `-0.00`.
  if (val == 0.0) {
    val = 0.0;
  }

  if (fixed_two) {
    fmt::format_to(std::back_inserter(out), "{:.2f}", val);
  } else {
    fmt::format_to(std::back_inserter(out), "{}", val);
  }
}

template <typename T>
struct IsStdOptional : std::false_type {};

template <typename U>
struct IsStdOptional<std::optional<U>> : std::true_type {};

// Serializes a single typed value into `out` according to `format`.
template <typename T>
inline void AppendFieldValue(fmt::memory_buffer& out, const T& value,
                             LogFormat format) {
  using DecayT = std::decay_t<T>;

  if constexpr (std::is_same_v<DecayT, bool>) {
    AppendLiteral(out, value ? "true" : "false");
  } else if constexpr (std::is_same_v<DecayT, char>) {
    AppendSingleChar(out, value);
  } else if constexpr (std::is_integral_v<DecayT>) {
    fmt::format_to(std::back_inserter(out), "{}", value);
  } else if constexpr (std::is_floating_point_v<DecayT>) {
    AppendFloatValue(out, static_cast<double>(value), /*fixed_two=*/false,
                     format);
  } else if constexpr (std::is_same_v<DecayT, LogFixed2>) {
    AppendFloatValue(out, value.value, /*fixed_two=*/true, format);
  } else if constexpr (std::is_same_v<DecayT, LogSql>) {
    AppendQuotedString(out, value.sql, value.max_len);
  } else if constexpr (std::is_same_v<DecayT, SqlState>) {
    AppendQuotedString(out, SqlStateCode(value), 16);
  } else if constexpr (std::is_same_v<DecayT, std::string_view> ||
                       std::is_same_v<DecayT, std::string>) {
    AppendQuotedString(out, std::string_view(value));
  } else if constexpr (std::is_same_v<DecayT, const char*> ||
                       std::is_same_v<DecayT, char*>) {
    AppendQuotedString(
        out, value != nullptr ? std::string_view(value) : std::string_view{});
  } else if constexpr (IsStdOptional<DecayT>::value) {
    if (value.has_value()) {
      AppendFieldValue(out, *value, format);
    } else {
      AppendLiteral(out, "null");
    }
  } else {
    fmt::memory_buffer tmp;
    fmt::format_to(std::back_inserter(tmp), "{}", value);
    AppendQuotedString(out, std::string_view(tmp.data(), tmp.size()));
  }
}

template <typename T>
inline void AppendKeyValue(fmt::memory_buffer& out, const LogField<T>& field,
                           LogFormat format) {
  if (format == LogFormat::JSON) {
    out.push_back(',');
    AppendQuotedString(out, field.key, 128);
    out.push_back(':');
    AppendFieldValue(out, field.value, format);
  } else {
    out.push_back(' ');
    AppendLiteral(out, field.key);
    out.push_back('=');
    AppendFieldValue(out, field.value, format);
  }
}

// Snapshots the active output format (honoring any active `ScopedLogCapture`).
[[nodiscard]] LogFormat ActiveLogFormat() noexcept;

// Emits a pre-serialized log body (TEXT payload or JSON key/value body without
// outer `{}` / timestamp / level envelope) through the active runtime or
// capture buffer.
void DispatchFormattedLog(LogComp comp, LogLevel level,
                          std::string_view formatted_body,
                          LogFormat formatted_as) noexcept;

// Formats the header prefix (`comp`, deduplicated `LogContext` fields, `event`)
// into `out` according to `format`.
void AppendEventHeader(fmt::memory_buffer& out, LogComp comp,
                       std::string_view event, uint8_t caller_corr_mask,
                       LogFormat format);

template <typename... Ts>
inline void EmitStructuredLog(LogComp comp, LogLevel level,
                              std::string_view event,
                              const LogField<Ts>&... fields) noexcept {
  try {
    const LogFormat format = ActiveLogFormat();
    const uint8_t caller_mask = CollectCallerCorrelationMask(fields...);

    fmt::memory_buffer buf;
    AppendEventHeader(buf, comp, event, caller_mask, format);
    (AppendKeyValue(buf, fields, format), ...);

    DispatchFormattedLog(comp, level, std::string_view(buf.data(), buf.size()),
                         format);
  } catch (...) {
    // Logging must never throw across engine module boundaries.
  }
}

template <typename... Ts>
inline void EmitStructuredLogRateLimited(
    LogComp comp, LogLevel level, std::string_view event, uint64_t suppressed,
    const LogField<Ts>&... fields) noexcept {
  if (suppressed > 0u) {
    EmitStructuredLog(comp, level, event, fields...,
                      KV("suppressed", suppressed));
  } else {
    EmitStructuredLog(comp, level, event, fields...);
  }
}

}  // namespace detail

// -----------------------------------------------------------------------------
// 10. Public Structured Logging Macros & `LogIfError` Helper
// -----------------------------------------------------------------------------

// Core structured log macro. When `(comp, level)` is filtered out, pays one
// relaxed atomic load and skips evaluating all `KV(...)` argument expressions.
#define RSQL_LOG(comp, level, event, ...)                                      \
  do {                                                                         \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp,                         \
                             ::rocksql::LogLevel::level)) {                    \
      ::rocksql::detail::EmitStructuredLog(::rocksql::LogComp::comp,           \
                                           ::rocksql::LogLevel::level,         \
                                           (event)__VA_OPT__(, ) __VA_ARGS__); \
    }                                                                          \
  } while (false)

// Runtime-level structured log macro for dynamic severity routing (e.g.,
// `Session::LogQueryError` mapping `SqlState` to `DEBUG`/`WARN`/`ERROR`).
#define RSQL_LOG_LEVEL(comp, level_expr, event, ...)                           \
  do {                                                                         \
    const ::rocksql::LogLevel rsql_dyn_lvl_ = (level_expr);                    \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp, rsql_dyn_lvl_)) {       \
      ::rocksql::detail::EmitStructuredLog(::rocksql::LogComp::comp,           \
                                           rsql_dyn_lvl_,                      \
                                           (event)__VA_OPT__(, ) __VA_ARGS__); \
    }                                                                          \
  } while (false)

// Rate-limited structured log macro (lock-free per-callsite steady_clock
// limiter). Appends `suppressed=N` automatically whenever `N > 0`.
#define RSQL_LOG_EVERY_N_MS(comp, level, interval_ms, event, ...)          \
  do {                                                                     \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp,                     \
                             ::rocksql::LogLevel::level)) {                \
      static ::rocksql::LogRateLimiter rsql_log_rl_;                       \
      uint64_t rsql_log_suppressed_ = 0;                                   \
      if (rsql_log_rl_.TryAcquire((interval_ms), &rsql_log_suppressed_)) { \
        ::rocksql::detail::EmitStructuredLogRateLimited(                   \
            ::rocksql::LogComp::comp, ::rocksql::LogLevel::level, (event), \
            rsql_log_suppressed_ __VA_OPT__(, ) __VA_ARGS__);              \
      }                                                                    \
    }                                                                      \
  } while (false)

// Fire-once structured log macro per process lifetime.
#define RSQL_LOG_ONCE(comp, level, event, ...)                                 \
  do {                                                                         \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp,                         \
                             ::rocksql::LogLevel::level)) {                    \
      static ::std::atomic<bool> rsql_log_once_fired_{false};                  \
      if (!rsql_log_once_fired_.exchange(true, ::std::memory_order_acq_rel)) { \
        ::rocksql::detail::EmitStructuredLog(                                  \
            ::rocksql::LogComp::comp, ::rocksql::LogLevel::level,              \
            (event)__VA_OPT__(, ) __VA_ARGS__);                                \
      }                                                                        \
    }                                                                          \
  } while (false)

// Logs non-OK `Status` values on best-effort cleanup/teardown paths without
// silently discarding errors via `(void)`.
template <typename... Ts>
inline void LogIfError(LogComp comp, LogLevel level, std::string_view event,
                       const Status& st, const LogField<Ts>&... extra_fields) {
  if (!st.ok() && ShouldLog(comp, level)) {
    detail::EmitStructuredLog(comp, level, event,
                              KV("sqlstate", st.sql_state()),
                              KV("msg", st.message()), extra_fields...);
  }
}

}  // namespace rocksql
