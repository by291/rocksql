# Logging Infrastructure v2 & Full Legacy Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build RockSQL's permanent structured logging v2 foundation (`LogComp`, typed `KV`, `ScopedLogContext`, `LogRateLimiter`, `LogIfError`, dual-track async/sync runtime, `text|json` output, `ScopedLogCapture`), migrate all 71 existing `spdlog::*` call sites across 12 files, and enforce a CI firewall banning raw `spdlog::*` outside `src/common/logging.cpp`.

**Architecture:** All core logging primitives live strictly inside `rocksql_common` (`src/common/logging.{hpp,cpp}`) to preserve the 15-library acyclic CMake DAG. Filtered-out logs pay only one `memory_order_relaxed` atomic load; emitted logs format into a stack `fmt::memory_buffer` (logfmt or RFC 8259 NDJSON) and dispatch through a short-held `g_runtime_mu` to either `normal_logger` (bounded async `overrun_oldest` in standalone server, sync in embedded tests) or synchronous immediate-flush `emergency_logger` (`ERROR`/`CRITICAL`).

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, `CMAKE_CXX_EXTENSIONS OFF`), `spdlog` (`async_logger`, `rotating_file_sink_mt`, `stderr_color_sink_mt`/`stderr_sink_mt`), `fmt`, `CLI11`, `simdjson` (for test JSON validation), `GTest`, Python (`scripts/check_layer_deps.py`).

**Spec:** `docs/superpowers/specs/2026-12-12-logging-infra-v2-design.md`

## Global Constraints

- 15-library acyclic CMake DAG (`0` SCCs via `python3 scripts/check_layer_deps.py`).
- `src/common/logging.hpp` must NOT include `cooperative_scheduler.hpp` or `<spdlog/spdlog.h>`.
- Zero Apple-Clang-unavailable C++20 features (`std::atomic<std::shared_ptr<T>>`) and zero GNU extensions (`##__VA_ARGS__` — use standard `__VA_OPT__(,)`).
- `thread_local LogContext` is confined strictly to `src/common/logging.cpp` (added to Rule 2n `tls_allowlist` in `scripts/check_layer_deps.py`).
- Embedded `DbConfig{}` defaults `log_async = false` (zero extra background threads in unit tests / TSan / `SIGKILL` harnesses); standalone `ParseServerConfig()` defaults `log_async = true`.
- Follow RockSQL code style: clear logical blank lines and thorough doc/inline comments; meaningful grouped commits (no `phase*` messages).

## Review Focus

- **Non-finite floats (`NaN`, `+Inf`, `-Inf`) in `JSON` mode**: Must serialize as quoted strings (`"NaN"`, `"Infinity"`, `"-Infinity"`) so NDJSON stays 100% RFC 8259 valid (tested in Task 1).
- **Duplicate correlation keys when caller passes `KV("conn_id", ...)` inside `ScopedLogContext`**: Explicit caller `KV` must override TLS context value with zero duplicate JSON keys (tested in Task 1 & Task 3).
- **Empty/control-char/quote/backslash/multi-byte UTF-8 strings in `KV` & `LogSql`**: Must remain single-line, properly escaped, and never split a multi-byte UTF-8 sequence (tested in Task 1).
- **Repeated `InitLogging()` + `ShutdownLogging()` in async mode under TSan/ASan**: Must cleanly stop `flush_every`, drain queued messages, and join old `thread_pool` without leaking threads or racing concurrent emitters (tested in Task 1).
- **Raw `spdlog::*` regressions**: `scripts/check_layer_deps.py` Rule 2aa must reject raw `spdlog::*` calls and `#include <spdlog/spdlog.h>` anywhere in `src/` outside `common/logging.cpp` (enforced in Task 5).

---

### Task 1: Structured Logging v2 Core (`rocksql_common` + Rule 2n Allowlist + Core Unit Tests)

**Files:**
- Modify: `src/common/config.hpp`
- Modify: `src/common/logging.hpp`
- Modify: `src/common/logging.cpp`
- Modify: `scripts/check_layer_deps.py` (Rule 2n `tls_allowlist`)
- Test: `tests/unit/logging_cli_test.cpp`

**Interfaces:**
- Produces in `rocksql`: `LogComp`, `LogLevel`, `LogFormat`, `LogCompName(LogComp)`, `LogLevelName(LogLevel)`, `ParseLogFormat(std::string_view)`, `ParseComponentLogLevels(std::string_view)`, `SetGlobalLogLevel(LogLevel)`, `SetComponentLogLevel(LogComp, LogLevel)`, `ResetComponentLogLevel(LogComp)`, `ResetAllComponentLogLevels()`, `ShouldLog(LogComp, LogLevel)`, `LogContext`, `CurrentLogContext()`, `NextQueryId()`, `ScopedLogContext`, `LogField<T>`, `KV(key, val)`, `LogFixed2`, `LogSql`, `QuoteLogValue(sv, max_len)`, `LogRateLimiter`, `LogStatsSnapshot`, `GetLogStats()`, `InitLogging(LogConfig)`, `FlushLogging()`, `ShutdownLogging()`, `ScopedLogCapture`, `RSQL_LOG`, `RSQL_LOG_LEVEL`, `RSQL_LOG_EVERY_N_MS`, `RSQL_LOG_ONCE`, `LogIfError`.

- [ ] **Step 1**: Add `log_format`, `log_components`, `log_async` fields to `DbConfig` in `src/common/config.hpp`.
- [ ] **Step 2**: Implement v2 declarations, typed `KV` serialization templates, `RSQL_LOG*` macros (using C++20 `__VA_OPT__(,)`), and `LogIfError` in `src/common/logging.hpp`.
- [ ] **Step 3**: Implement component atomic level table, `thread_local LogContext` / `ScopedLogContext`, `QuoteLogValue`, `TEXT` & `JSON` formatters, `LogRateLimiter`, dual-track `LoggingRuntime` (async `overrun_oldest` + sync `ERROR`/`CRITICAL` bypass + `flush_every`), `ShutdownLogging`, `FlushLogging`, `GetLogStats`, and `ScopedLogCapture` in `src/common/logging.cpp`.
- [ ] **Step 4**: Add `"common/logging.cpp"` to Rule 2n `tls_allowlist` in `scripts/check_layer_deps.py`.
- [ ] **Step 5**: Add unit tests in `tests/unit/logging_cli_test.cpp` covering component filtering & inheritance, all `KV` value types (`bool`, ints, floats, `NaN`/`Inf`, `LogFixed2`, `LogSql`, `optional`, `SqlState`, `nullptr` C-string), escaping/UTF-8 truncation, `TEXT` & `JSON` parsing (via `simdjson`), correlation key deduplication, `LogRateLimiter` + `suppressed`, `RSQL_LOG_ONCE`, `LogIfError`, async + emergency sync flush + repeated `InitLogging`/`ShutdownLogging`, and `ScopedLogCapture`.
- [ ] **Step 6**: Build and verify `rocksql_server_wire_tests` (`--gtest_filter='*Logging*'`), `python3 scripts/check_layer_deps.py`, and commit (`feat(logging): implement structured KV logging v2 with component levels, rate limiter, and dual-track runtime`).

---

### Task 2: CLI Flags, Env Vars & Standalone Async Defaults

**Files:**
- Modify: `src/server/cli_config.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

**Interfaces:**
- Consumes: `DbConfig::log_format`, `DbConfig::log_components`, `DbConfig::log_async`, `ParseLogFormat`, `ParseComponentLogLevels`.
- Produces: `--log-format` (`ROCKSQL_LOG_FORMAT`), `--log-components` (`ROCKSQL_LOG_COMPONENTS`), standalone `cfg.log_async = true`.

- [ ] **Step 1**: Wire `--log-format` / `ROCKSQL_LOG_FORMAT`, `--log-components` / `ROCKSQL_LOG_COMPONENTS`, standalone `cfg.log_async = true`, and upfront validation in `src/server/cli_config.cpp` (including `ValidateUnconsumedEnvVars`).
- [ ] **Step 2**: Update `ScopedClearRocksqlEnv` and add CLI/env/TOML/error-case tests in `tests/unit/logging_cli_test.cpp`.
- [ ] **Step 3**: Build & run `LoggingCliTest.*` and commit (`feat(cli): add --log-format, --log-components, and standalone async logging defaults`).

---

### Task 3: Correlation Context Propagation (`Session`, `CooperativeScheduler`, `QueryExecutionBudget`)

**Files:**
- Modify: `src/common/cooperative_scheduler.cpp`
- Modify: `src/common/workload_budget.cpp`
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`, `src/server/session_streaming.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

**Interfaces:**
- Consumes: `LogContext`, `CurrentLogContext()`, `NextQueryId()`, `ScopedLogContext`.

- [ ] **Step 1**: Propagate `CurrentLogContext()` by value in `CooperativeScheduler::SubmitAsync` and `ParallelTaskGroup` in `CooperativeScheduler::RunParallel`.
- [ ] **Step 2**: Call `ScopedLogContext::SetWorkloadTier(WorkloadTierName(new_tier))` in `QueryExecutionBudget::ApplyDemotionSideEffects`.
- [ ] **Step 3**: Add `active_query_id_` to `Session`, install `ScopedLogContext` at top-level `Session` entry points (`Execute`, `ExecuteSimpleQueryFirstStep`, `BeginSimpleQueryStream`, `StartNextSimpleStatement`, `FetchNextSimpleBatch`, `Parse`, `BindWithDecoder`, `BindValues`, `DescribeStatement`, `DescribePortal`, `ExecutePortal`, `ExecutePortalBatch`), and update `ScopedLogContext::SetTxnId(...)` on transaction begin/commit/abort.
- [ ] **Step 4**: Add unit tests verifying `conn_id`/`txn_id`/`qid`/`tier` automatic attachment across `Session`, `RunParallel`, and `SubmitAsync` (plus explicit `KV("conn_id", ...)` deduplication).
- [ ] **Step 5**: Build & run `rocksql_server_wire_tests` + `rocksql_storage_txn_tests` and commit (`feat(logging): propagate ScopedLogContext across Session, CooperativeScheduler, and QueryExecutionBudget`).

---

### Task 4: Migrate Storage, Catalog, Columnar, DDL & Registry Logs to `RSQL_LOG`

**Files:**
- Modify: `src/common/io/spill_engine.cpp` (1 call → `STORAGE`)
- Modify: `src/catalog/stats_manager.cpp` (4 calls → `GOVERNANCE`)
- Modify: `src/catalog/pg_catalog/registry.cpp` (1 call → `OPS` `CRITICAL`)
- Modify: `src/function/function_registry.cpp` (1 call → `OPS` `CRITICAL`)
- Modify: `src/columnar/columnar_manager.cpp` (7 calls → `COLUMNAR`)
- Modify: `src/columnar/columnar_replica.cpp` (remove unused `<spdlog/spdlog.h>`)
- Modify: `src/ddl/ddl_executor.cpp` (7 calls → `AUDIT`)

- [ ] **Step 1**: Replace all 21 `spdlog::*` calls and `#include <spdlog/spdlog.h>` across these 7 files with `#include "common/logging.hpp"` and structured `RSQL_LOG(...)` calls.
- [ ] **Step 2**: Build affected unit targets and run `ctest --test-dir build -L "storage_txn|server_wire|engine_unit" --output-on-failure -j`.
- [ ] **Step 3**: Commit (`refactor(logging): migrate storage, catalog, columnar, ddl, and registry logs to RSQL_LOG`).

---

### Task 5: Migrate Server, Wire & `main.cpp` Logs + Enforce Raw-`spdlog` Firewall

**Files:**
- Modify: `src/main.cpp` (5 calls → `OPS` + `ScopeExit` `ShutdownLogging()`)
- Modify: `src/server/database.cpp` (10 calls → `OPS`/`TXN`/`GOVERNANCE`/`COLUMNAR`)
- Modify: `src/server/session.cpp` (15 calls → `SQL`/`TXN`)
- Modify: `src/server/session_utility.cpp` (3 calls → `COLUMNAR`/`GOVERNANCE`)
- Modify: `src/server/session_streaming.cpp` (remove unused `<spdlog/spdlog.h>`)
- Modify: `src/server/wire/pg_server.cpp` (7 calls → `OPS`/`AUDIT`)
- Modify: `src/server/wire/pg_connection.cpp` (15 calls → `AUDIT`/`SQL`/`OPS`)
- Modify: `scripts/check_layer_deps.py` (add Rule 2aa banning raw `spdlog::*` & `<spdlog/spdlog.h>` outside `common/logging.cpp`)
- Modify: `tests/unit/logging_cli_test.cpp` (migrate `ScopedDefaultLogger` → `ScopedLogCapture`, verify live engine logs in both `TEXT` and `JSON`)

- [ ] **Step 1**: Migrate all 55 remaining `spdlog::*` calls across `main.cpp` and `src/server/**` to `RSQL_LOG` / `RSQL_LOG_LEVEL` and install `ShutdownLogging()` RAII cleanup in `main.cpp`.
- [ ] **Step 2**: Update `tests/unit/logging_cli_test.cpp` (`EmitsStructuredDatabaseDdlSlowQueryAndConflictLogs` and rotating sink test) to use `ScopedLogCapture` / `RSQL_LOG` / `FlushLogging` and add a live JSON-mode engine log verification test.
- [ ] **Step 3**: Add Rule 2aa to `scripts/check_layer_deps.py` banning raw `spdlog::(trace|debug|info|warn|error|critical|log)` and `#include <spdlog/spdlog.h>` in `src/` outside `common/logging.cpp`.
- [ ] **Step 4**: Run `python3 scripts/check_layer_deps.py`, full `ctest --test-dir build -LE e2e -j`, `asan-ubsan`, `tsan`, and live `rocksql-server --log-format=json` smoke test.
- [ ] **Step 5**: Commit (`refactor(server): migrate server and wire logs to RSQL_LOG and enforce raw spdlog firewall`).
