# Milestone 1 Design: Logging Infrastructure v2 & Full Legacy Migration (`rocksql_common` + 12 Call-Site Files)

- **Date**: 2026-12-12
- **Status**: Draft (Pending Approval)
- **Roadmap Ref**: Milestone 1 of [`docs/roadmaps/logging-and-diagnostics-roadmap.md`](../../roadmaps/logging-and-diagnostics-roadmap.md)
- **Target Scope**: `rocksql_common` (v2 logging core + `ScopedLogContext` + `CooperativeScheduler`/`QueryExecutionBudget` propagation), `cli_config`, `Session` context wiring, full migration of all 71 existing `spdlog::*` call sites across 12 `.cpp` files, `scripts/check_layer_deps.py` guardrails, and unit tests.

---

## 1. Intent & Why

RockSQL currently relies on 71 raw `spdlog::info/warn/...` calls against a single synchronous global logger (`src/common/logging.{hpp,cpp}`). Before closing the subsystem logging gaps in Milestones 2–4, Milestone 1 replaces this flat setup with a permanent, production-grade logging foundation and migrates all 71 existing call sites in one clean cutover (no temporary legacy compatibility layer):

1. **Enforces true structured logging** (`event` + typed `KV(k, v)`) so both human-readable logfmt (`text`) and flat RFC 8259 NDJSON (`json`) are first-class, with mandatory string escaping built into the API.
2. **Isolates per-component verbosity** (`LogComp`) so operators can enable `DEBUG` for `columnar` or `txn` without being drowned by per-query SQL logs, at `< 1 ns` disabled-path overhead.
3. **Automatically correlates deep-engine logs** (`conn_id`, `txn_id`, `qid`, `tier`) via thread-local `ScopedLogContext` without threading session/txn IDs through 20 call frames or allocating on the 320k QPS OLTP hot path.
4. **Never backpressures Asio I/O reactors or `L0_OLTP` workers**, while guaranteeing that `ERROR`/`CRITICAL` logs flush synchronously to disk before a crash or `SIGKILL`.
5. **Provides built-in rate limiting, silent-swallow replacement (`LogIfError`), deterministic test capture (`ScopedLogCapture`), and a compile/CI firewall banning raw `spdlog::*` calls** outside `src/common/logging.cpp`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Typed structured logging API (`RSQL_LOG`, `RSQL_LOG_EVERY_N_MS`, `RSQL_LOG_ONCE`, `LogIfError`) with stack formatting (`fmt::memory_buffer`, zero heap allocation on typical lines).
- 9 compile-time `LogComp` components with lock-free atomic per-component level filtering and global-inheritance overrides (`--log-components "columnar=debug,txn=trace"`).
- `thread_local LogContext` (confined to `src/common/logging.cpp`) + RAII `ScopedLogContext` wired at `Session` entry points and inherited by value (POD, zero heap allocation) across `CooperativeScheduler::SubmitAsync` and `RunParallel`.
- Dual-track runtime pipeline in standalone `rocksql-server`: bounded `spdlog::async_logger` (`overrun_oldest` + drop counter + periodic `flush_every`) for `TRACE..WARN`, plus synchronous immediate-flush bypass for `ERROR`/`CRITICAL`.
- Deterministic synchronous default (zero extra background threads) in embedded `DbConfig{}` and C++ tests.
- Strict `--log-format=text|json` support across 100% of server logs (zero legacy unformatted lines).
- Complete migration of all **71 existing `spdlog::*` call sites** across 12 `.cpp` files to `RSQL_LOG(...)` (and `src/main.cpp` `ShutdownLogging()` RAII cleanup).
- `scripts/check_layer_deps.py` updates: add `common/logging.cpp` to Rule 2n `tls_allowlist` (diagnostic metadata only) and add a new firewall rule forbidding raw `spdlog::(trace|debug|info|warn|error|critical|log)` calls anywhere in `src/` outside `common/logging.cpp`.
- `ScopedLogCapture` RAII test fixture and comprehensive unit tests (including `TSan` and `ASan+UBSan` cleanliness).

### Non-Goals (Deferred to M2–M4)
- Adding new subsystem logs, `SqlStateLogLevel` re-tiering, RocksDB `Logger`/`EventListener`, `wal_sync_poisoned_` logs, or fixing P0 silent error swallows (M2).
- Adding lifecycle/heartbeat logs, runtime SQL GUCs (`log_min_duration_statement`, `rocksql.log_level`, `rocksql.log_components`), `SIGHUP` log reopen, or `pg_catalog.rocksql_log_stats` view (M3 — though M1 exposes the underlying C++ setters and `GetLogStats()` snapshot API they will call).
- SQL literal PII redaction (`log_redact_literals`) or in-memory Flight Recorder (M4 — M1's typed `KV`/`LogSql` API leaves clean extension points).

### Anti-Goals (Failure Modes Even If Tests Pass)
- Any measurable OLTP throughput or P99 latency regression when logging is at default `INFO`.
- Blocking an Asio I/O reactor (`rsql-io-N`) or `L0_OLTP` worker thread when disk I/O stalls or log volume spikes.
- Spawning background spdlog threads in embedded C++ tests (`DbConfig{}`), which would disturb `TSan` or `SIGKILL` `fork()+execve()` harnesses.
- Emitting invalid JSON (e.g., raw `NaN`/`Inf`, unescaped quotes/newlines, duplicate keys, or ANSI color codes) when `--log-format=json` is active.
- Leaving any raw `spdlog::info/warn/...` call in `src/` outside `common/logging.cpp`, breaking the 15-library acyclic CMake DAG (`scripts/check_layer_deps.py`), or using Apple-Clang-unavailable C++20 APIs (`std::atomic<std::shared_ptr<T>>`).

---

## 3. Architectural Constraints

1. **15-Library Acyclic DAG**: All core logging primitives live strictly in `rocksql_common` (`src/common/`). `rocksql_common` already links `fmt::fmt` and `spdlog::spdlog` publicly; no new third-party dependencies are added.
2. **Lightweight Header (`src/common/logging.hpp`)**: `LogContext` stores `const char* workload_tier = nullptr;` (pointing to static tier literals such as `WorkloadTierName(tier)`) rather than including `cooperative_scheduler.hpp`. `logging.hpp` does not pull in `<spdlog/spdlog.h>` (only `<spdlog/common.h>` if needed for `ParseLogLevel` compatibility).
3. **Portable C++20 on Apple Clang & GCC (`-Wall -Wextra -Wpedantic`, `CMAKE_CXX_EXTENSIONS OFF`)**:
   - Macros use standard C++20 `__VA_OPT__(,)` (no GNU `##__VA_ARGS__` extension).
   - Runtime logger swapping (`InitLogging` / `ShutdownLogging` / `ScopedLogCapture`) and runtime snapshot reads on emitted logs share a short-held leaf `std::mutex` (`g_runtime_mu`), copying `std::shared_ptr<LoggingRuntime>` in nanoseconds and releasing the lock before formatting or invoking sinks. Filtered-out logs never touch `g_runtime_mu` (single `relaxed` atomic load).
4. **Rule 2n TLS Allowlist (`scripts/check_layer_deps.py`)**: `common/logging.cpp` is added to `tls_allowlist` strictly for diagnostic-only `LogContext` metadata (which never alters SQL semantics or query correctness, matching `common/blocking_wait_scope.cpp`), and `thread_local LogContext` MUST remain confined to `src/common/logging.cpp`.
5. **No Exceptions Across Module Boundaries**: `InitLogging()`, `ParseLogLevel()`, `ParseLogFormat()`, `ParseComponentLogLevels()`, `ShutdownLogging()`, and `EmitStructuredLog()` never propagate C++ exceptions to callers.

---

## 4. Approaches Considered

### Approach A: `fmt` Format String + Structured Envelope JSON
- Callers write `RSQL_LOG(TXN, WARN, "lock_timeout table_id={} msg=\"{}\"", tid, QuoteLogValue(err))`.
- Envelope fields (`ts`, `level`, `tid`, `comp`, `conn_id`, `txn_id`, `qid`) are structured; payload stays a single string in JSON.
- **Trade-offs**: Familiar `fmt` syntax, but business fields are trapped inside `"msg"` in JSON mode and escaping depends on caller discipline.

### Approach B (Selected): Explicit `event` + Typed `KV(key, value)` Structured Builder + Clean-Slate Cutover
- Callers write:
  ```cpp
  RSQL_LOG(TXN, WARN, "lock_timeout",
           KV("table_id", tid), KV("wait_ms", wait_ms), KV("msg", err));
  ```
- Serializes directly into a stack `fmt::memory_buffer` as either:
  - **logfmt (`text`)**: `[2026-12-12 23:15:00.123] [warn] [t:12346] [txn] conn_id=1001 txn_id=42 qid=9 tier="L0_OLTP" lock_timeout table_id=5 wait_ms=500 msg="canceling statement due to lock timeout"`
  - **flat NDJSON (`json`)**: `{"ts":"2026-12-12T23:15:00.123Z","level":"warn","tid":12346,"comp":"txn","conn_id":1001,"txn_id":42,"qid":9,"tier":"L0_OLTP","event":"lock_timeout","table_id":5,"wait_ms":500,"msg":"canceling statement due to lock timeout"}`
- **Trade-offs**: Adds ~150 lines of serializer templates in `common/logging.hpp` and migrates all 71 existing call sites up front, in exchange for true flat JSON fields, automatic injection-proof escaping, zero legacy compatibility baggage, and a hard CI ban on raw `spdlog::*`.

**Decision**: User selected **Approach B**, single short-held `g_runtime_mu` for runtime `shared_ptr` reads/swaps, standalone Async (`overrun_oldest`) + embedded Sync default, Rule 2n allowlist for `common/logging.cpp`, and full migration of all 71 legacy call sites in M1.

---

## 5. Detailed Design

### 5.1 Components, Levels & Fast-Path Filtering (`src/common/logging.hpp`)

```cpp
enum class LogComp : uint8_t {
  OPS = 0,        // "ops"        — server/DB lifecycle, config, recovery, heartbeat
  AUDIT = 1,      // "audit"      — DDL, connections, pg_cancel/terminate_backend
  SQL = 2,        // "sql"        — slow queries, query_complete, query_error, wire traces
  STORAGE = 3,    // "storage"    — RocksDB bridge, WAL, SpillEngine
  TXN = 4,        // "txn"        — group commit, locks, SSI, MVCC GC, ChangeStream
  COLUMNAR = 5,   // "columnar"   — PAX backfill, sync, resync, flush, compaction, fallback
  GOVERNANCE = 6, // "governance" — RootMemoryPool, elastic cache, scheduler, auto-analyze
  EXEC = 7,       // "exec"       — AQE, parallel gather/DAG, operator spill/skew
  OPTIMIZER = 8,  // "optimizer"  — DPhyp fallback, rewrite convergence, PSP, stats
  kCount = 9,
};

enum class LogLevel : uint8_t {
  TRACE = 0,
  DEBUG = 1,
  INFO = 2,
  WARN = 3,
  ERROR = 4,
  CRITICAL = 5,
  OFF = 6,
};

enum class LogFormat : uint8_t {
  TEXT = 0,  // human-readable single-line logfmt (default)
  JSON = 1,  // RFC 8259 NDJSON (one object per line, zero ANSI color codes)
};
```

**Atomic Level Table**:
- `detail::g_effective_comp_levels[kCount]` (`std::array<std::atomic<uint8_t>, 9>`), initialized to `LogLevel::INFO`.
- In `logging.cpp` (protected by `g_config_mu`):
  - `g_global_level` (`LogLevel`, default `INFO`)
  - `g_comp_overrides[kCount]` (`std::array<uint8_t, 9>`, `0xFF` = inherit global level).
- **Resolution rule**:
  - `SetGlobalLogLevel(level)` updates `g_global_level` and refreshes `g_effective_comp_levels[i]` for every component `i` with `g_comp_overrides[i] == 0xFF` (preserving explicit per-component overrides).
  - `SetComponentLogLevel(comp, level)` sets `g_comp_overrides[comp] = level` and updates `g_effective_comp_levels[comp]`.
  - `ResetComponentLogLevel(comp)` / `ResetAllComponentLogLevels()` restores `0xFF` (inherit global).
  - `ParseComponentLogLevels(std::string_view spec)`: accepts empty string or comma-separated `comp=level` tokens (trimmed, case-insensitive; `default`/`inherit` clears override). Rejects unknown components, missing `=`, empty tokens, or invalid levels with `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
- **Fast path**:
  ```cpp
  [[nodiscard]] inline bool ShouldLog(LogComp comp, LogLevel level) noexcept {
    if (level == LogLevel::OFF) return false;
    const uint8_t min_lvl = detail::g_effective_comp_levels[static_cast<size_t>(comp)]
                                .load(std::memory_order_relaxed);
    return min_lvl != static_cast<uint8_t>(LogLevel::OFF) &&
           static_cast<uint8_t>(level) >= min_lvl;
  }
  ```

### 5.2 Structured `KV(key, value)` Serialization & Safe Escaping

```cpp
template <typename T>
struct LogField {
  std::string_view key;
  const T& value;
};

template <typename T>
[[nodiscard]] constexpr LogField<T> KV(std::string_view key,
                                       const T& value) noexcept {
  return LogField<T>{key, value};
}

// Explicit 2-decimal fixed formatter wrapper (e.g. KV("elapsed_ms", LogFixed2(ms))).
struct LogFixed2 {
  double value;
};

// Explicit SQL field wrapper applying `FormatSqlForLog(sql, max_len)` before quoting.
struct LogSql {
  std::string_view sql;
  size_t max_len = 256;
};
```

**`QuoteLogValue` & Escaping Rules**:
- `QuoteLogValue(std::string_view input, size_t max_len = 512)` (and buffer-appending `AppendQuotedLogValue(fmt::memory_buffer& out, std::string_view input, size_t max_len)`):
  1. Collapses runs of ASCII whitespace/control bytes (`<= 0x20` or `0x7F`, including `\r`, `\n`, `\t`) into a single ASCII space (trimming leading/trailing whitespace).
  2. Escapes `\` → `\\` and `"` → `\"` (valid in both logfmt `"..."` and RFC 8259 JSON `"..."`).
  3. Truncates cleanly on a UTF-8 codepoint boundary at `max_len` bytes, appending `"..."` if truncated.
- `FormatSqlForLog(sql, max_len)` retains its exact signature and behavior for existing unit tests; `LogSql` applies `FormatSqlForLog` truncation semantics plus `\`/`"` escaping.

**Value Type Serialization Matrix**:

| C++ Type | `text` (logfmt) | `json` (NDJSON) |
| :--- | :--- | :--- |
| `bool` | `true` / `false` | `true` / `false` |
| Signed/unsigned integers | `42`, `-7` | `42`, `-7` |
| `double` / `float` (finite) | `fmt` shortest round-trip (`{}`) | `fmt` shortest round-trip (`{}`) |
| `double` / `float` (`NaN`/`±Inf`) | `nan` / `inf` / `-inf` | `"NaN"` / `"Infinity"` / `"-Infinity"` (RFC 8259 valid) |
| `LogFixed2` (finite) | `12.34` (`{:.2f}`) | `12.34` (`{:.2f}`) |
| `LogFixed2` (non-finite) | `nan` / `inf` / `-inf` | `"NaN"` / `"Infinity"` / `"-Infinity"` |
| `std::string_view`, `std::string`, `const char*` (`nullptr` → `""`) | `"<escaped>"` | `"<escaped>"` |
| `LogSql` | `"<sanitized+escaped>"` | `"<sanitized+escaped>"` |
| `std::optional<T>` (`nullopt` → `null`) | `null` or inner value | `null` or inner value |
| `SqlState` | `"40001"` (`SqlStateCode`) | `"40001"` |

**Zero-Heap Stack Formatting & Correlation Deduplication**:
- `detail::EmitStructuredLog` formats into a stack `fmt::memory_buffer` (500B inline storage).
- Before emitting non-zero/non-null correlation fields from `CurrentLogContext()`, it checks the caller's field keys (`conn_id`, `txn_id`, `qid`, `tier`) so an explicit `KV("conn_id", ...)` overrides the thread-local value instead of duplicating keys.
- **Line Output Formats**:
  - `TEXT` (stderr colorized via `%^%l%$`, file uncolorized):
    ```text
    [2026-12-12 23:15:00.123] [info] [t:12345] [ops] server_started host="127.0.0.1" port=7654
    [2026-12-12 23:15:00.456] [warn] [t:12346] [txn] conn_id=1001 txn_id=42 qid=9 tier="L0_OLTP" lock_timeout table_id=5 wait_ms=500 msg="canceling statement due to lock timeout"
    ```
  - `JSON` (zero ANSI color codes on stderr and file; custom `spdlog::formatter` writes `{"ts":"2026-12-12T23:15:00.456Z","level":"warn","tid":12346,` + pre-serialized JSON body + `}\n`):
    ```json
    {"ts":"2026-12-12T23:15:00.456Z","level":"warn","tid":12346,"comp":"txn","conn_id":1001,"txn_id":42,"qid":9,"tier":"L0_OLTP","event":"lock_timeout","table_id":5,"wait_ms":500,"msg":"canceling statement due to lock timeout"}
    ```

### 5.3 Macros, Rate Limiter & `LogIfError`

```cpp
#define RSQL_LOG(comp, level, event, ...)                                      \
  do {                                                                         \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp,                         \
                             ::rocksql::LogLevel::level)) {                    \
      ::rocksql::detail::EmitStructuredLog(                                    \
          ::rocksql::LogComp::comp, ::rocksql::LogLevel::level, (event)        \
          __VA_OPT__(,) __VA_ARGS__);                                          \
    }                                                                          \
  } while (false)

#define RSQL_LOG_EVERY_N_MS(comp, level, interval_ms, event, ...)              \
  do {                                                                         \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp,                         \
                             ::rocksql::LogLevel::level)) {                    \
      static ::rocksql::LogRateLimiter rsql_log_rl_;                           \
      uint64_t rsql_log_suppressed_ = 0;                                       \
      if (rsql_log_rl_.TryAcquire((interval_ms), &rsql_log_suppressed_)) {     \
        ::rocksql::detail::EmitStructuredLogRateLimited(                       \
            ::rocksql::LogComp::comp, ::rocksql::LogLevel::level, (event),     \
            rsql_log_suppressed_ __VA_OPT__(,) __VA_ARGS__);                   \
      }                                                                        \
    }                                                                          \
  } while (false)

#define RSQL_LOG_ONCE(comp, level, event, ...)                                 \
  do {                                                                         \
    if (::rocksql::ShouldLog(::rocksql::LogComp::comp,                         \
                             ::rocksql::LogLevel::level)) {                    \
      static ::std::atomic<bool> rsql_log_once_fired_{false};                  \
      if (!rsql_log_once_fired_.exchange(true, ::std::memory_order_acq_rel)) { \
        ::rocksql::detail::EmitStructuredLog(                                  \
            ::rocksql::LogComp::comp, ::rocksql::LogLevel::level, (event)      \
            __VA_OPT__(,) __VA_ARGS__);                                        \
      }                                                                        \
    }                                                                          \
  } while (false)
```

Also provide a runtime-level variant `RSQL_LOG_LEVEL(comp, level_expr, event, ...)` for dynamic-level call sites like `Session::LogQueryError` (where `level` is computed from `SqlState` at runtime).

**`LogRateLimiter`**:
- `std::atomic<int64_t> last_emit_ns_{0};` + `std::atomic<uint64_t> suppressed_{0};`.
- `TryAcquire(interval_ms, &out_suppressed)` (plus deterministic `TryAcquireAt(now_ns, interval_ms, &out_suppressed)` for unit tests): lock-free CAS on `last_emit_ns_`; losers increment `suppressed_`; winner atomically drains `suppressed_` and `EmitStructuredLogRateLimited` appends `KV("suppressed", N)` when `N > 0`.

**`LogIfError`**:
```cpp
template <typename... Fields>
inline void LogIfError(LogComp comp, LogLevel level, std::string_view event,
                       const Status& st, const Fields&... extra_fields) {
  if (!st.ok() && ShouldLog(comp, level)) {
    detail::EmitStructuredLog(comp, level, event,
                              KV("sqlstate", st.sql_state()),
                              KV("msg", st.message()), extra_fields...);
  }
}
```

### 5.4 Correlation Context (`LogContext` & `ScopedLogContext`)

```cpp
struct LogContext {
  uint32_t conn_id = 0;
  uint64_t txn_id = 0;
  uint64_t query_id = 0;
  const char* workload_tier = nullptr;  // Static literal (e.g., "L0_OLTP"), never owned
};

[[nodiscard]] LogContext CurrentLogContext() noexcept;
[[nodiscard]] uint64_t NextQueryId() noexcept;

class ScopedLogContext {
 public:
  explicit ScopedLogContext(const LogContext& ctx) noexcept;
  ~ScopedLogContext() noexcept;
  ScopedLogContext(const ScopedLogContext&) = delete;
  ScopedLogContext& operator=(const ScopedLogContext&) = delete;

  static void SetTxnId(uint64_t txn_id) noexcept;
  static void SetWorkloadTier(const char* tier) noexcept;
 private:
  LogContext prev_;
};
```

**Wiring Points**:
1. **`Session`** (`session.cpp`, `session_extended.cpp`, `session_streaming.cpp`): allocate `active_query_id_ = NextQueryId()` at top-level query entry points (`Execute`, `ExecuteSimpleQueryFirstStep`, `BeginSimpleQueryStream`, `Parse`, `BindWithDecoder`/`BindValues`, `DescribeStatement`/`DescribePortal`, `ExecutePortal`, `ExecutePortalBatch`), share `active_query_id_` across multi-batch streaming continuations, install `ScopedLogContext`, and call `ScopedLogContext::SetTxnId(...)` on transaction begin/commit/abort.
2. **`CooperativeScheduler`** (`cooperative_scheduler.cpp`): capture `const LogContext parent_ctx = CurrentLogContext();` by value in `SubmitAsync` (`wrapped`) and store `LogContext log_ctx` inside `ParallelTaskGroup` in `RunParallel`, installing `ScopedLogContext` alongside `ScopedParallelWorkerGuard` (zero extra heap allocations). `TrySubmit` stays untouched for the 320k QPS OLTP path.
3. **`QueryExecutionBudget`** (`workload_budget.cpp`): update `ScopedLogContext::SetWorkloadTier(WorkloadTierName(new_tier))` inside `ApplyDemotionSideEffects`.

### 5.5 Dual-Track Runtime Pipeline (`InitLogging` / `ShutdownLogging`)

**`LogConfig` & `DbConfig` Extensions**:
```cpp
struct LogConfig {
  std::string level = "info";
  std::string file_path;
  size_t max_file_bytes = 50u * 1024u * 1024u;
  size_t max_files = 5;

  LogFormat format = LogFormat::TEXT;
  std::string component_levels;       // e.g. "columnar=debug,txn=trace"
  bool async_mode = false;            // false in embedded DbConfig{}, true in standalone CLI
  size_t async_queue_size = 8192;     // bounded MPSC ring (1 background logger thread)
  uint32_t flush_interval_sec = 2;    // periodic flush when async_mode == true (0 disables)
};
```
`DbConfig` adds `log_format` (`"text"`), `log_components` (`""`), and `log_async` (`false` in embedded `DbConfig{}`, set to `true` in `ParseServerConfig()`).
`cli_config.cpp` adds `--log-format` / `ROCKSQL_LOG_FORMAT` (`text|json`) and `--log-components` / `ROCKSQL_LOG_COMPONENTS` (validated upfront via `ParseComponentLogLevels`), and registers both in `ValidateUnconsumedEnvVars` and `ScopedClearRocksqlEnv`.

**Clean Dual-Track Runtime (Zero Legacy Hack)**:
- `struct LoggingRuntime` holds:
  - `std::shared_ptr<spdlog::details::thread_pool> thread_pool` (null when `async_mode == false`)
  - `std::shared_ptr<spdlog::logger> normal_logger` (`level = trace`; `spdlog::async_logger` with `overrun_oldest` when `async_mode == true`, else sync `spdlog::logger` with `flush_on(warn)`)
  - `std::shared_ptr<spdlog::logger> emergency_logger` (always sync `spdlog::logger`, `level = trace`, `flush_on(trace)` — immediate flush on every `ERROR`/`CRITICAL`)
  - `LogFormat format`
  - `bool async_mode`, `size_t async_queue_size`
- Both loggers share the same `_mt` sink vector (`stderr_color_sink_mt` for `TEXT` / `stderr_sink_mt` for `JSON`, plus optional `rotating_file_sink_mt`).
- Lazy default initialization: if a process emits `RSQL_LOG` before calling `InitLogging()` (e.g., standalone unit tests), a default synchronous `TEXT` stderr `LoggingRuntime` is lazily initialized on first emit.
- **Dispatch in `EmitStructuredLog`**:
  1. `g_emitted_counts[level].fetch_add(1, relaxed)`.
  2. Lock `g_runtime_mu` → copy `std::shared_ptr<LoggingRuntime> rt` + optional `std::shared_ptr<CaptureState> cap` → **unlock immediately**.
  3. Format record into stack `fmt::memory_buffer` using `cap ? cap->format : rt->format`.
  4. If `cap != nullptr`: append formatted line synchronously under `cap->mu` (suppresses stderr noise in unit tests) and return.
  5. If `level >= LogLevel::ERROR`: emit via `rt->emergency_logger` (synchronous + immediate flush).
  6. Else: emit via `rt->normal_logger`.
- **`ShutdownLogging()`**:
  - Stops periodic flush (`spdlog::flush_every(std::chrono::seconds(0))`), swaps `g_runtime` to `nullptr` under `g_runtime_mu`, then **outside the lock** flushes `old_rt->normal_logger` and `old_rt->emergency_logger` and destroys `old_rt` (joining the async worker thread cleanly after draining queued messages). Idempotent.
  - `InitLogging()` performs the same clean outside-lock teardown of any previous `LoggingRuntime` before installing the new one (safe for repeated calls in tests under `TSan`/`ASan`).
  - `FlushLogging()` flushes the active runtime synchronously (used in tests and graceful shutdown).

### 5.6 Log Statistics & `ScopedLogCapture`

```cpp
struct LogStatsSnapshot {
  std::array<uint64_t, 6> emitted_by_level{};  // TRACE..CRITICAL
  uint64_t dropped_async_messages = 0;         // thread_pool->overrun_counter()
  size_t async_queue_size = 0;
  bool async_mode = false;
};

[[nodiscard]] LogStatsSnapshot GetLogStats() noexcept;

struct LogCaptureOptions {
  LogLevel min_level = LogLevel::DEBUG;
  LogFormat format = LogFormat::TEXT;
  std::string_view component_levels{};  // Optional "comp=level,..." overrides
};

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
};
```
`ScopedLogCapture` saves and restores global level, component overrides, and active capture target on destruction (100% hermetic).

---

## 6. Full Migration Map (All 71 Existing `spdlog::*` Call Sites + Firewall)

| File | Count | Target `LogComp` | Migration Notes |
| :--- | :---: | :---: | :--- |
| `src/main.cpp` | 5 | `OPS` | Migrate 5 lifecycle logs + install `ScopeExit([] { ShutdownLogging(); })`. |
| `src/server/database.cpp` | 10 | `OPS` / `TXN` / `GOVERNANCE` / `COLUMNAR` | `database_opened` → `OPS`; `mvcc_gc*`/`deferred_drop_reclaim_failed` → `TXN`; `auto_analyze*` → `GOVERNANCE`; `columnar_post_commit_activate_failed` → `COLUMNAR`. |
| `src/server/session.cpp` | 15 | `SQL` / `TXN` | `query_complete`/`slow_query`/`query_error` → `SQL` (using `LogSql`, `LogFixed2`, `RSQL_LOG_LEVEL`); `txn_*`/`set_transaction_outside_txn` → `TXN`. |
| `src/server/session_utility.cpp` | 3 | `COLUMNAR` / `GOVERNANCE` | `columnar_activate_prebuilt_failed`/`columnar_fallback_build_failed` → `COLUMNAR`; `analyze_complete` → `GOVERNANCE`. |
| `src/server/wire/pg_server.cpp` | 7 | `OPS` / `AUDIT` | `pg_server_listening`/`pg_server_stopped`/`accept_error`/`unix_accept_error`/`connection_*_failed` → `OPS`; `connection_rejected_max_limit` → `AUDIT`. |
| `src/server/wire/pg_connection.cpp` | 15 | `AUDIT` / `SQL` / `OPS` | `client_connected`/`client_disconnected`/`cancel_request`/`client_startup_*` → `AUDIT`; `wire_*` traces & `wire_protocol_error`/`wire_unknown_message` → `SQL`; `client_coroutine_error` → `OPS`. |
| `src/ddl/ddl_executor.cpp` | 7 | `AUDIT` | All 7 DDL completion logs (`ddl_create_table`, `ddl_create_index`, `ddl_*_sequence`, `ddl_drop_*`) → `AUDIT`. |
| `src/columnar/columnar_manager.cpp` | 7 | `COLUMNAR` | All 7 recovery/reclaim/sync/compaction logs → `COLUMNAR`. |
| `src/catalog/stats_manager.cpp` | 4 | `GOVERNANCE` | Normalize `"StatsManager: ..."` freeform strings into structured `stats_malformed_key` / `stats_decode_failed` events under `GOVERNANCE`. |
| `src/common/io/spill_engine.cpp` | 1 | `STORAGE` | `spill_cleanup_complete` → `STORAGE`. |
| `src/catalog/pg_catalog/registry.cpp` | 1 | `OPS` | `virtual_catalog_registry_fatal` → `OPS` `CRITICAL` (emergency sync flush replaces manual `default_logger()->flush()`). |
| `src/function/function_registry.cpp` | 1 | `OPS` | `function_registry_fatal` → `OPS` `CRITICAL`. |
| `src/columnar/columnar_replica.cpp` | 0 | — | Remove unused `#include <spdlog/spdlog.h>`. |
| `src/server/session_streaming.cpp` | 0 | — | Remove unused `#include <spdlog/spdlog.h>` (uses `Session::LogQuery*`). |
| `scripts/check_layer_deps.py` | — | Firewall | Add `common/logging.cpp` to Rule 2n `tls_allowlist`; add a new firewall rule (Rule 2aa) banning raw `spdlog::(trace|debug|info|warn|error|critical|log)` calls and `#include <spdlog/spdlog.h>` anywhere in `src/` outside `common/logging.cpp`. |
| `tests/unit/logging_cli_test.cpp` | — | Tests | Replace `ScopedDefaultLogger` with `ScopedLogCapture`; extend `ScopedClearRocksqlEnv`; add full v2 test coverage. |

---

## 7. Left to the Builder (Implementation Discretion)

- Internal file organization within `src/common/` (keeping everything in `logging.hpp` + `logging.cpp`, or extracting formatter helpers into `log_formatters.cpp`, provided `thread_local LogContext` stays strictly inside `src/common/logging.cpp` to match Rule 2n's `tls_allowlist`, `CMakeLists.txt` lists any new `.cpp` in `rocksql_common`, and `#include "common/logging.hpp"` remains the single public entry point).
- Exact ISO-8601 UTC timestamp formatting helper for JSON (`YYYY-MM-DDTHH:MM:SS.mmmZ` via `gmtime_r`).
- Exact `simdjson` validation helper in tests to parse every emitted JSON line and assert schema validity.

---

## 8. Verification Plan

1. **Unit & Integration Suites**:
   - `ctest --test-dir build -L storage_txn --output-on-failure`
   - `ctest --test-dir build -L server_wire --output-on-failure`
   - `ctest --test-dir build -LE e2e --output-on-failure -j`
2. **Sanitizers & Layer Guard**:
   - `python3 scripts/check_layer_deps.py` (`0` SCCs, Rule 2n + new raw-`spdlog` ban passing)
   - `ctest --preset asan-ubsan -R LoggingCli --output-on-failure`
   - `ctest --preset tsan -R "LoggingCli|CooperativeScheduler" --output-on-failure`
3. **Live Binary Smoke**:
   - Launch `./build/rocksql-server --log-format=json --log-components=ops=info,sql=debug --port=0 --data-dir=<tmp>`, verify every single stderr line parses as valid RFC 8259 JSON with `ts/level/tid/comp/event`, send `SIGTERM`, confirm clean async drain & `rc=0`.
