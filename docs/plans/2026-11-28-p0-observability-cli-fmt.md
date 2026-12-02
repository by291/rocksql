# P0 Implementation Plan: Observability Logging, CLI11, and `fmt`

> **For agentic workers:** Executing natively in this session per user approval ("可以的"), followed by full CTest verification and a fresh whole-branch review.

**Goal:** Add structured `spdlog`-based observability across server/session/storage lifecycle boundaries, replace manual CLI parsing with `CLI11`, and integrate `fmt` (`Status::Errorf` + high-value formatter cleanups).

**Architecture:** Introduce `src/common/logging.{hpp,cpp}` (centralized `spdlog` setup, rotating file sink, SQL log sanitizer) and `src/server/cli_config.{hpp,cpp}` (testable `CLI11` wrapper with env/config-file support), pass `conn_id` from `PgConnection` to `Session` for end-to-end correlation, and adopt `fmt::fmt` across `status.hpp`, `explain.cpp`, `pg_formatters.cpp`, registries, and `src/server/*`.

**Tech Stack:** C++20, CMake + Ninja + vcpkg, `spdlog`, `fmt` 12.2.0, `CLI11`, GoogleTest.

**Spec:** `docs/superpowers/specs/2026-11-28-p0-observability-cli-fmt-design.md`

## Global Constraints
- Zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- No raw C++ exceptions crossing engine module boundaries (`Status` / `Result<T>` only).
- Zero logging inside per-row or inner expression execution hot loops.
- Preserve logical blank lines separating conceptual blocks and rich explanatory comments.
- Do not modify `src/parser/*.cpp` in this phase (reserved for P1 protobuf-c migration).

## Review Focus
1. Invalid `--log-file` path (unwritable parent directory) must return a clean `Status` error rather than throwing an uncaught `spdlog::spdlog_ex`.
2. Multi-line or very long SQL strings logged via `FormatSqlForLog` must collapse newlines/control characters to single spaces and never split UTF-8 multibyte sequences or forge log lines.
3. Existing CLI flags (`--sync-wal true`, `--sync-wal false`, `--port 0`, `--gc-interval-ms 0`) must remain 100% backwards-compatible under `CLI11`.
4. `Session` slow-query logging (`elapsed_ms >= slow_query_ms`) must respect `slow_query_ms == 0` (disabled) and work for both Simple Query and Extended Query `ExecutePortal`.
5. `EXPLAIN` and `EXPLAIN ANALYZE` formatted output after `fmt` refactor must remain byte-for-byte identical to existing unit and E2E test expectations.

---

### Task 1: Dependencies, `DbConfig`, and `Status::Errorf`
- Modify `vcpkg.json` (`fmt`, `cli11`), `CMakeLists.txt` (`find_package(fmt)`, `find_package(CLI11)`, new sources & test target).
- Modify `src/common/config.hpp` (`log_level`, `log_file`, `slow_query_ms`).
- Modify `src/common/status.hpp` (`Status::Errorf`).

### Task 2: Logging Module & `CLI11` Config Parser
- Create `src/common/logging.{hpp,cpp}` (`LogConfig`, `ParseLogLevel`, `InitLogging`, `FormatSqlForLog`).
- Create `src/server/cli_config.{hpp,cpp}` (`ParseServerConfig` backed by `CLI11`).
- Modify `src/main.cpp` to use `ParseServerConfig` and `InitLogging`.

### Task 3: Server, Database, Session & Registry Observability Instrumentation
- Modify `src/server/database.{hpp,cpp}` (`CreateSession(uint32_t conn_id = 0)`, `Open` summary log, `RunVacuum` / background GC structured logs).
- Modify `src/server/pg_server.{hpp,cpp}` (peer address formatting, server start/stop/accept error logs, `fmt`-based errors).
- Modify `src/server/pg_connection.{hpp,cpp}` (connect/disconnect logs with `conn_id`/`peer`/`user`/`database`, startup/protocol warnings, extended query trace logs).
- Modify `src/server/session.{hpp,cpp}` & `src/server/session_extended.cpp` (`conn_id_` tracking, query completion `DEBUG` + slow-query `WARN`, DDL/ANALYZE/VACUUM `INFO`, explicit txn `DEBUG`, `40001` `WARN` / `XX000` `ERROR` / client SQL error `DEBUG`).
- Modify `src/function/function_registry.cpp` and `src/catalog/pg_catalog/registry.cpp` (replace `std::fprintf(stderr, ...)` with `spdlog::error` + flush before `std::abort()`, use `Status::Errorf`).

### Task 4: High-Value `fmt` Refactoring
- Refactor `src/planner/explain.cpp` (`fmt::memory_buffer`, `fmt::format`, `fmt::join`).
- Refactor `src/catalog/pg_catalog/pg_formatters.cpp` (`fmt::format`, `fmt::join`).

### Task 5: Tests, Build, Full CTest Verification & Whole-Branch Review
- Create `tests/unit/logging_cli_test.cpp` covering CLI11 parsing, env/config file, `ParseLogLevel`, `InitLogging` (including invalid path & file output), `FormatSqlForLog`, `Status::Errorf`, and live `Database`/`Session`/`PgConnection` log emission (DDL, slow query, `40001` conflict).
- Configure via `cmake --preset default`, build with 0 warnings, run full CTest suite (non-loopback + 4 live `psql` 18 E2E suites), dispatch a fresh reviewer, and commit cleanly on `main`.
