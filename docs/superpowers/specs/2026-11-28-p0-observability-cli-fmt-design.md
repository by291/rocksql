# P0 Design: Observability Logging, CLI11 Configuration, and `fmt` Formatting

**Date:** 2026-11-28  
**Scope:** RockSQL P0 engineering foundation (`#5` Logging/Observability + `#2` CLI11 + `#4` `fmt`)

---

## 1. Intent & Goals

RockSQL currently links `spdlog` (with external `fmt` 12.2.0), yet only emits 6 log statements across the entire codebase, parses CLI flags manually in `src/main.cpp` (~130 LOC for 5 flags), and builds complex strings via `std::ostringstream` and chained `std::string` `+` concatenations.

**Goals:**
- Provide structured, low-overhead operational observability across server startup, database recovery, client connections, SQL execution, slow queries, MVCC transactions, DDL, `ANALYZE`, `VACUUM`, and background GC.
- Replace hand-rolled CLI parsing with `CLI11`, supporting `--config` files, `ROCKSQL_*` environment variables, range validation, and new observability flags.
- Explicitly adopt `fmt` (`fmt::fmt`) with compile-time format checking (`Status::Errorf`) and refactor the highest-value formatting modules.

**Non-Goals & Anti-Goals:**
- No per-row or inner-loop logging inside vectorized operators or expression evaluators.
- No heavy external observability stacks (OpenTelemetry, JSON log aggregators).
- No edits to `src/parser/*.cpp` in this phase (scheduled for P1 `libpg-query` `protobuf-c` migration).
- No `std::fprintf(stderr, ...)` remaining in engine code.

---

## 2. Approaches Considered

1. **Log Format:**
   - *Chosen:* Human-readable structured `key=value` lines over `spdlog` (e.g., `slow_query conn_id=1001 txn_id=42 elapsed_ms=315.40 rows=1024 sql="SELECT ..."`). Easy to read locally during `psql` debugging and easy to `grep`/parse, with zero new dependencies.
   - *Rejected:* JSON-only logs (harder to scan interactively in local terminal) or OpenTelemetry SDK (heavyweight dependency bloat).
2. **`fmt` Migration Scope:**
   - *Chosen:* Explicit `fmt::fmt` linkage + `Status::Errorf(...)` + focused refactor of formatting-heavy modules (`explain.cpp`, `pg_formatters.cpp`, `catalog/pg_catalog/registry.cpp`, `function_registry.cpp`, and `src/server/*`).
   - *Rejected:* Full-repo mechanical sweep across all files (creates unnecessary churn in `src/parser/*` right before P1 rewrites it).
3. **CLI Parsing Testability:**
   - *Chosen:* Extract `ParseServerConfig(int argc, const char* const* argv, DbConfig* out_config, std::string* out_message)` into `src/server/cli_config.{hpp,cpp}` backed by `CLI11`, keeping `src/main.cpp` minimal and making CLI behavior directly unit-testable.
   - *Rejected:* Keeping `CLI11` logic inline in `main.cpp` (only testable via subprocesses).

---

## 3. Component Design

### 3.1 `CLI11` Configuration (`src/common/config.hpp`, `src/server/cli_config.{hpp,cpp}`, `src/main.cpp`)
- Add `"cli11"` to `vcpkg.json`, `find_package(CLI11 CONFIG REQUIRED)`, link `CLI11::CLI11` in `CMakeLists.txt`.
- Extend `DbConfig` with:
  - `std::string log_level = "info";` (`trace|debug|info|warn|error|off`)
  - `std::string log_file;` (empty = stderr only; non-empty = stderr + `rotating_file_sink_mt` 50MB × 5)
  - `uint64_t slow_query_ms = 200;` (`0` disables slow-query logging)
- `ParseServerConfig` returns a small result enum (`OK`, `EXIT_OK` for `--help`, `ERROR`) plus optional output/error text, supporting:
  - `--host`, `--port` (0..65535), `--data-dir`, `--sync-wal`, `--gc-interval-ms`, `--log-level`, `--log-file`, `--slow-query-ms`, `--config`, `-h/--help`
  - Environment variable fallbacks (`ROCKSQL_HOST`, `ROCKSQL_PORT`, `ROCKSQL_DATA_DIR`, `ROCKSQL_SYNC_WAL`, `ROCKSQL_GC_INTERVAL_MS`, `ROCKSQL_LOG_LEVEL`, `ROCKSQL_LOG_FILE`, `ROCKSQL_SLOW_QUERY_MS`).

### 3.2 Logging Subsystem (`src/common/logging.{hpp,cpp}`)
- `LogConfig` struct (`level`, `file_path`, `slow_query_ms`, `max_file_bytes`, `max_files`).
- `ParseLogLevel(std::string_view)` -> `Result<spdlog::level::level_enum>` (case-insensitive `trace|debug|info|warn|error|off`).
- `InitLogging(const LogConfig&)` -> `Status`: configures the default `spdlog` logger with pattern `[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [t:%t] %v`, color stderr sink, optional rotating file sink, and flushes on `warn` and above.
- `FormatSqlForLog(std::string_view sql, size_t max_len = 256)` -> `std::string`: collapses control/whitespace runs (`\r`, `\n`, `\t`) into single spaces and truncates cleanly with `"..."` so log lines remain strictly single-line.

### 3.3 Correlation & Tiered Instrumentation
- Add `uint32_t conn_id = 0` parameter to `Database::CreateSession(uint32_t conn_id = 0)` and `Session(Database* db, uint32_t conn_id = 0)`; `PgConnection` passes `backend_pid` and peer endpoint string (`ip:port`).
- Instrumentation tiers (strictly zero per-row logging):
  - `ERROR`: `XX000` internal errors, startup/open failures, fatal `FunctionRegistry` / `VirtualCatalogRegistry` registration errors (replacing `std::fprintf(stderr, ...)` + flushing before `std::abort()`).
  - `WARN`: Slow queries (`elapsed_ms >= slow_query_ms`), MVCC commit conflicts (`40001`), wire protocol violations (`08P01`), startup handshake errors, background GC errors.
  - `INFO`: Server start/stop & bound port, `Database::Open` summary (table count, recovered `global_ts`, config), client connect/disconnect (`conn_id`, `peer`, `user`, `database`, reason), DDL (`CREATE/DROP TABLE|INDEX`), `ANALYZE` summary, explicit `VACUUM`, and background GC sweeps that reclaimed `>= 1` version/tombstone.
  - `DEBUG`: SQL statement completion (Simple & Extended `ExecutePortal`: `conn_id`, `txn_id`, `tag`, `rows`, `elapsed_ms`, `sql`), explicit `BEGIN`/`COMMIT`/`ROLLBACK` transitions, client-caused SQL errors (`42601`, `42P01`, `23505`, etc.), idle background GC sweeps.
  - `TRACE`: Extended Query protocol steps (`Parse`, `Bind`, `Describe`, `Close`, `Sync`).

### 3.4 `fmt` Integration
- Explicitly `find_package(fmt CONFIG REQUIRED)` and link `fmt::fmt` publicly on `rocksql_core`.
- Add `Status::Errorf(SqlState state, fmt::format_string<Args...> fmt_str, Args&&... args)` to `src/common/status.hpp`.
- Refactor `src/planner/explain.cpp` (`fmt::memory_buffer`, `fmt::format`, `fmt::join`), `src/catalog/pg_catalog/pg_formatters.cpp`, `src/catalog/pg_catalog/registry.cpp`, `src/function/function_registry.cpp`, and `src/server/{pg_server,pg_connection,session,session_extended}.cpp`.

---

## 4. Verification Plan
- New unit test suite `tests/unit/logging_cli_test.cpp` covering:
  - `CLI11` defaults, valid flags, `--flag=value`, validation errors (invalid port/log-level/bool), `--help`, config file loading, and `ROCKSQL_*` env fallbacks.
  - `ParseLogLevel`, `InitLogging` (including rotating file sink output), `FormatSqlForLog`, and capturing real log output via `spdlog::sinks::ostream_sink_mt` for connection, DDL, slow query, and `40001` conflict events.
  - `Status::Errorf` formatting.
- Full CTest verification (all non-loopback unit/integration tests + 4 live `psql` 18 E2E tests) with 0 compiler warnings under `-Wall -Wextra -Wpedantic`.
