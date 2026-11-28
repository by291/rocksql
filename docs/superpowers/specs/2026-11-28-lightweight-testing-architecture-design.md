# Design: Three-Tier Lightweight Testing Architecture

**Date:** 2026-11-28  
**Status:** Draft (Pending User Approval)  
**Scope:** Streamline RockSQL's testing stack into three clean tiers: (1) consolidated C++ GoogleTest binaries (`CMakeLists.txt`), (2) enhanced multi-session/auto-discovered `sqllogictest` (`tests/sqllogictest/`), and (3) a `pytest` + `psycopg` (psycopg3) E2E suite (`tests/e2e/`) replacing the 4 C++ `psql_*_e2e_test.cpp` files (~2,230 lines of C++ `popen` boilerplate).

---

## 1. Intent & Why

RockSQL currently registers **40 separate C++ test executables** in `CMakeLists.txt`:
- Every edit to `rocksql_core` triggers 40 link steps.
- SQL behavior and multi-session transaction tests are written in verbose C++ (`ASSERT_TRUE(s->Execute(...))` string chains), making them slow to write, slow to compile, and noisy to read.
- End-to-end PostgreSQL client tests live in 4 C++ files (`psql_e2e_test.cpp`, `psql_m2_e2e_test.cpp`, `psql_m3_e2e_test.cpp`, `psql_m4_e2e_test.cpp`) that duplicate `FindPsqlBinary()` / `RunPsql()` / `ScopedTempDir` / `ScopedFd` boilerplate and assert against raw `psql` stdout text rather than a real PostgreSQL client driver.

Meanwhile, RockSQL already has a clean 546-line embedded `sqllogictest` runner (`tests/sqllogictest/slt_runner.cpp`) and a standalone `rocksql-server` binary supporting `--port 0` and clean `SIGTERM` shutdown.

This redesign establishes the industry-standard three-tier database testing architecture:
1. **Consolidated C++ GoogleTest binaries** for internal C++ unit/subsystem tests (fast incremental linking).
2. **Enhanced `.test` (`sqllogictest`) suites** as the primary zero-compile harness for SQL semantics, multi-session MVCC interleaving, disconnect rollback, and restart durability.
3. **`pytest` + `psycopg` (psycopg3) E2E suite (`tests/e2e/`)** as the primary real-TCP PostgreSQL driver & `psql` wire compatibility harness, replacing the 4 C++ `psql_*_e2e_test.cpp` files.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Layer 1 — Consolidate C++ Test Binaries (`CMakeLists.txt`)**:
  - Keep all existing `.cpp` test source files **separate and untouched in size** (no merging of `.cpp` files).
  - Link the 24 `tests/unit/*.cpp` files into 1 executable: `rocksql_unit_tests`.
  - Link the 11 non-`psql` `tests/integration/*.cpp` files into 1 executable: `rocksql_integration_tests`.
  - Keep `sqllogictest_suite` as 1 binary (auto-discovering `tests/sqllogictest/suites/*.test`).
  - Use `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)` so `ctest -R <SuiteOrTestName>` retains fine-grained per-test filtering while cutting C++ test link targets from 40 to **3**.
- **Layer 2 — Upgrade `SltRunner` & Auto-Discovery (`tests/sqllogictest/`)**:
  - Auto-discover all `*.test` files in `ROCKSQL_SLT_SUITE_DIR` sorted alphabetically via `testing::TestWithParam<std::filesystem::path>` so adding a `.test` file requires **zero C++ edits and zero recompilation**.
  - Add 5 backward-compatible directives to `SltRunner`:
    - `connection <name>` — switch active session (lazily creating `<name>` via `db->CreateSession()`; initial connection is `"default"`).
    - `disconnect <name>` — destroy named session (aborting any uncommitted transaction and releasing `txn_schema_lock_`), falling back to `"default"` if the active session was disconnected.
    - `txn-state <I|T|E>` — assert `active_session->TransactionStatusChar() == expected`.
    - `statement ok tag=<TAG>` — optional command-tag assertion on `statement ok` (comparing `results.back().command_tag`, supporting spaces such as `INSERT 0 2`).
    - `restart` — close all sessions and `Database`, reopen `Database::Open(cfg)` on the same temporary RocksDB directory, and reset to a fresh `"default"` session.
  - Add comprehensive self-tests in `slt_test.cpp` for all 5 new directives (both positive and negative diagnostic paths) plus a new curated multi-session suite `tests/sqllogictest/suites/txn_savepoint_readonly.test`.
- **Layer 3 — `pytest` + `psycopg` E2E Suite (`tests/e2e/`) & C++ `psql_*_e2e_test` Migration**:
  - Add `tests/e2e/requirements.txt` (`pytest>=8.0`, `psycopg[binary]>=3.2`) and `tests/e2e/conftest.py` managing `build/rocksql-server` subprocesses (`--host 127.0.0.1 --port 0 --data-dir <tmp> --no-sync-wal --gc-interval-ms 0`), stderr port discovery with timeout, `SIGTERM` teardown, restart on same `data_dir`, `psycopg.connect(...)` helper, `psql` runner helper, and a compact raw PG v3 TCP socket helper.
  - Migrate **100% of test coverage** from `psql_e2e_test.cpp`, `psql_m2_e2e_test.cpp`, `psql_m3_e2e_test.cpp`, and `psql_m4_e2e_test.cpp` into 5 clean Python test modules:
    - `tests/e2e/test_m1_lifecycle.py`
    - `tests/e2e/test_m2_txn_savepoint.py`
    - `tests/e2e/test_m3_analytics.py`
    - `tests/e2e/test_m4_ecosystem.py`
    - `tests/e2e/test_wire_protocol.py`
  - Delete the 4 obsolete C++ `tests/integration/psql_*_e2e_test.cpp` files once parity is verified green.
  - Create and populate project-local `.venv/` (`python3 -m venv .venv && .venv/bin/pip install -r tests/e2e/requirements.txt`) directly during implementation, and wire CTest target `e2e_pytest` (labeled `e2e`) explicitly to `${CMAKE_SOURCE_DIR}/.venv/bin/pytest` (no implicit PATH fallback/skipping), so `ctest -LE e2e` runs all sandbox-safe C++ tests and `ctest -L e2e` or `.venv/bin/pytest tests/e2e` runs live TCP E2E tests deterministically.
  - Fix any minimal PG wire handshake / `ParameterStatus` compatibility gaps surfaced when real `psycopg` (psycopg3) connects to `rocksql-server` (e.g., `standard_conforming_strings`, `DateStyle`, `integer_datetimes`).
  - Update `.gitignore` to ignore `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`.

### Non-Goals
- Rewriting or deleting existing non-`psql` C++ unit or integration tests (`tests/unit/*.cpp`, `tests/integration/{embedded_m1,m2_*,m3_*,m4_*,txn_savepoint_readonly}_test.cpp`) — they stay intact inside the consolidated binaries.
- Implementing new SQL or wire-protocol features (such as binary wire format `1` or `CancelRequest`) beyond any trivial `ParameterStatus` startup handshake tweaks required for `psycopg3` text-mode connections.
- Replacing `vcpkg` or changing C++ build dependencies.

### Anti-Goals
- Do **not** pollute system Python; isolate Python test dependencies strictly inside project-local `.venv/`.
- Do **not** drop any existing assertion or edge-case check when migrating the 4 C++ `psql_*_e2e_test.cpp` files to `tests/e2e/`.

---

## 3. Constraints

- C++20 with `-Wall -Wextra -Wpedantic`; zero compiler warnings across all targets.
- Existing anonymous-namespace helpers across `tests/unit/*.cpp` and `tests/integration/*.cpp` must link cleanly into single executables with zero ODR/symbol collisions or global-state leaks between test suites (note: `logging_cli_test.cpp` already uses an RAII guard restoring `spdlog::default_logger`).
- Local environment has `python3` (`/opt/homebrew/bin/python3`) and `psql` (`/opt/homebrew/bin/psql`); execution runs in a single end-to-end pass where creating `.venv`, installing `pytest` + `psycopg[binary]`, verifying live `psycopg3` + `psql` E2E parity against `build/rocksql-server`, and fixing any `ParameterStatus` wire gaps all run (outside sandbox for network/TCP loopback) **before** deleting the 4 C++ `psql_*_e2e_test.cpp` files.
- All non-`e2e` C++ tests (`rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`) must remain 100% sandbox-safe (no TCP loopback `bind()`).
- All 6 existing `.test` suites under `tests/sqllogictest/suites/` must pass unchanged.

---

## 4. Approaches Considered

| Approach | Description | Trade-offs |
| :--- | :--- | :--- |
| **A. Enhanced SLT + Consolidated C++ Targets Only** | Upgrade `SltRunner` with multi-connection/restart/auto-discovery and merge 40 CMake binaries into 4, keeping C++ `psql_*_e2e_test.cpp` merged into 1 binary. | Zero Python deps, but real TCP/PG wire & `psql` tests remain verbose C++ `popen` boilerplate and never test a real PostgreSQL client driver. |
| **B. Enhanced SLT + Consolidated C++ Targets + Zero-Dep Python (`unittest` + `psql`)** | Add stdlib Python runner invoking `psql` via subprocess. | Avoids `pip`, but still relies on fragile `psql` stdout string parsing and cannot exercise Extended Query / native SQLSTATE exceptions / driver protocol cleanly. |
| **C. Full Three-Tier Stack: Consolidated C++ + Enhanced SLT + `pytest` + `psycopg` (Selected)** | Merge C++ tests into 3 binaries, upgrade `SltRunner` with multi-connection/disconnect/txn-state/tag/restart/auto-discovery, and migrate all 4 C++ `psql_*_e2e_test.cpp` files into `tests/e2e/` using `pytest` + `psycopg[binary]` (in local `.venv`) + `psql` helper for meta-commands. | **Pros:** 92% fewer C++ link targets; zero-compile `.test` files for multi-session SQL/MVCC logic; real PG driver (`psycopg3`) E2E verification + crisp `pytest` fixtures + eliminates ~2,230 lines of C++ `popen` boilerplate. **Cons:** One-time `.venv` setup (`pip install -r tests/e2e/requirements.txt`). |

**Decision**: **Approach C** (User selected). It gives the best long-term ergonomics across internal C++ tests, SQL/MVCC logic tests, and real PostgreSQL wire/driver E2E tests.

---

## 5. Detailed Design

### 5.1 Layer 1: Consolidated C++ Test Targets (`CMakeLists.txt`)

Replace the 40 individual `add_executable` / `add_test` blocks inside `if(BUILD_TESTING)` with:
1. `include(GoogleTest)`
2. `rocksql_unit_tests`: all 24 `tests/unit/*.cpp` files linked against `rocksql_core GTest::gtest_main` with `-Wall -Wextra -Wpedantic`, registered via `gtest_discover_tests(rocksql_unit_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit")`.
3. `rocksql_integration_tests`: all 11 non-`psql` `tests/integration/*.cpp` files linked against `rocksql_core GTest::gtest_main` with `-Wall -Wextra -Wpedantic`, registered via `gtest_discover_tests(rocksql_integration_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "integration")`.
4. `sqllogictest_suite`: `tests/sqllogictest/slt_runner.cpp` + `tests/sqllogictest/slt_test.cpp` with `ROCKSQL_SLT_SUITE_DIR`, registered via `gtest_discover_tests(sqllogictest_suite DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "slt")`.
5. Fixed `e2e_pytest` CTest entry:
   - Point directly to `${CMAKE_SOURCE_DIR}/.venv/bin/pytest` (provisioned during implementation via `python3 -m venv .venv && .venv/bin/pip install -r tests/e2e/requirements.txt`, plus a small `scripts/setup-e2e-venv.sh` helper for fresh checkouts).
   - Register `add_test(NAME e2e_pytest COMMAND ${CMAKE_SOURCE_DIR}/.venv/bin/pytest -v ${CMAKE_SOURCE_DIR}/tests/e2e)` with environment `ROCKSQL_SERVER_BIN=$<TARGET_FILE:rocksql-server>` and `PROPERTIES LABELS "e2e"`.

### 5.2 Layer 2: Enhanced `SltRunner` & Auto-Discovery (`tests/sqllogictest/`)

#### New Directives Grammar (`slt_runner.hpp` / `slt_runner.cpp`)
Maintain a map `std::unordered_map<std::string, std::unique_ptr<Session>> sessions_` plus `std::string active_conn_ = "default"` (lazily creating `"default"` on startup and whenever accessed after `restart` or disconnecting `"default"`). Assign distinct monotonic `conn_id`s (`1, 2, ...`) per created session.

1. **`connection <name>`** (single line, no SQL body):
   - `<name>` must be a non-empty identifier token (alphanumeric, `_`, `-`). Exactly 2 tokens.
   - Sets `active_conn_ = name`; if absent in `sessions_`, inserts `db->CreateSession(next_conn_id++)`.
2. **`disconnect <name>`** (single line, no SQL body):
   - Exactly 2 tokens. Fails with `SYNTAX_ERROR` / clear `<file>:<line>` diagnostic if `<name>` does not currently exist in `sessions_`.
   - Erases `<name>` from `sessions_` (destroying the `Session`, aborting any active transaction and releasing `txn_schema_lock_`).
   - If `active_conn_ == name`, switches `active_conn_ = "default"` (and lazily creates `"default"` on next use).
3. **`txn-state <I|T|E>`** (single line, no SQL body):
   - Exactly 2 tokens; `<I|T|E>` must be one of `"I"`, `"T"`, `"E"` (else syntax error).
   - Asserts `ActiveSession()->TransactionStatusChar() == expected`, returning a clear `<file>:<line>` mismatch error otherwise.
4. **`statement ok [tag=<EXPECTED_TAG>]`**:
   - Backward-compatible extension of `statement ok`: if extra text follows `statement ok`, it must start with `tag=` followed by a non-empty trimmed string (e.g., `statement ok tag=INSERT 0 2`, `statement ok tag=SAVEPOINT`, `statement ok tag=ROLLBACK`).
   - After `ActiveSession()->Execute(sql)` succeeds, verifies `!results.empty()` and `results.back().command_tag == expected_tag` (returning `<file>:<line>` mismatch diagnostic otherwise).
5. **`restart`** (single line, no SQL body):
   - Exactly 1 token.
   - Destroys all entries in `sessions_` (`sessions_.clear()`), resets `db` (`db.reset()`), reopens `Database::Open(cfg)` against the exact same `temp_dir.path()`, and resets `active_conn_ = "default"` (creating a fresh `"default"` session).
   - Increments `SltSummary::restarts_executed` (new optional counter, default 0).

#### Auto-Discovery (`tests/sqllogictest/slt_test.cpp`)
- Keep all `SltRunnerSelfTest` unit tests and add self-tests for `connection`, `disconnect`, `txn-state`, `statement ok tag=...`, and `restart` (both passing and diagnostic failure cases).
- Replace the 6 hardcoded `TEST(SqllogictestSuite, ...)` functions with a helper `DiscoverSltSuites(ROCKSQL_SLT_SUITE_DIR)` returning sorted `std::vector<std::filesystem::path>` of all `*.test` files in the directory, wired to a parameterized fixture `TEST_P(SqllogictestSuite, RunSuite)` + `INSTANTIATE_TEST_SUITE_P(Suites, SqllogictestSuite, testing::ValuesIn(DiscoverSltSuites()), SuiteNameGenerator)`.
- Add `tests/sqllogictest/suites/txn_savepoint_readonly.test` exercising multi-session MVCC isolation, `40001`/`23505`, `disconnect` abort unblocking DDL, Savepoint shadowing & `FAILED_TXN` recovery, `READ ONLY` (`25006`), `SET TRANSACTION` (`25001`), `SET SESSION CHARACTERISTICS` transactional rollback, `COMMIT/ROLLBACK AND CHAIN`, `txn-state`, `tag=...`, and `restart` durability.

### 5.3 Layer 3: Python `pytest` + `psycopg` E2E Suite (`tests/e2e/`)

#### Layout
```text
tests/e2e/
├── README.md                  # Quick setup (.venv + pytest) & run commands
├── requirements.txt           # pytest>=8.0, psycopg[binary]>=3.2
├── conftest.py                # RockSqlServer fixture, psycopg connect, psql runner, raw PG v3 socket helper
├── test_m1_lifecycle.py       # Migrated from psql_e2e_test.cpp
├── test_m2_txn_savepoint.py   # Migrated from psql_m2_e2e_test.cpp
├── test_m3_analytics.py       # Migrated from psql_m3_e2e_test.cpp
├── test_m4_ecosystem.py       # Migrated from psql_m4_e2e_test.cpp
└── test_wire_protocol.py      # Raw TCP PG v3 probes + max-connections & SIGTERM graceful stop
```

#### Harness Details (`tests/e2e/conftest.py`)
- **`RockSqlServer` class**:
  - Locates `rocksql-server` via `ROCKSQL_SERVER_BIN` env var or `<repo>/build/rocksql-server`.
  - Starts `rocksql-server --host 127.0.0.1 --port 0 --data-dir <data_dir> --no-sync-wal --gc-interval-ms 0` (+ optional `extra_args`, e.g. `["--max-connections", "2"]`).
  - Streams stderr on a background reader thread (buffering logs for failure diagnostics) until regex `server_started .*port=(\d+)` matches within a 10s deadline.
  - Methods:
    - `connect(autocommit: bool = True, **kwargs) -> psycopg.Connection`: connects to `127.0.0.1:<port>` using `psycopg.connect(host="127.0.0.1", port=self.port, user="rocksql", dbname="rocksql", autocommit=autocommit, sslmode="disable", **kwargs)` (and note: one dedicated test explicitly uses default `sslmode="prefer"` to exercise `SSLRequest -> 'N'` negotiation!).
    - `run_psql(sql: str, *, aligned: bool = False, single_packet: bool = False, timeout: float = 15.0) -> tuple[int, str]`: locates `psql` (checking Homebrew PG 18 path + `shutil.which("psql")`) and runs `psql -X -h 127.0.0.1 -p <port>` with deterministic flags (`-At -F '|'` unless `aligned=True`, `-c` when `single_packet=True`).
    - `stop(timeout: float = 10.0) -> int`: sends `SIGTERM`, waits cleanly, returns exit code (falling back to `SIGKILL` only on timeout).
    - `restart()`: stops cleanly and restarts against the **same** `data_dir` (new ephemeral port).
- **Raw PG v3 Socket Helper (`PgRawClient` in `conftest.py` or `test_wire_protocol.py`)**:
  - ~60 lines of Python `struct` + `socket` helpers (`startup`, `send_packet`, `read_packet`, `send_simple_query`, `send_parse`, `send_bind`, `send_describe`, `send_execute`, `send_sync`) replacing ~400 lines of duplicated C++ POSIX socket code across `psql_m2/m3/m4_e2e_test.cpp`.
- **PostgreSQL Wire Handshake Compatibility (`src/server/pg_wire.cpp`)**:
  - Verify `psycopg` (psycopg3) connects cleanly against `rocksql-server`. If `psycopg3` expects standard `ParameterStatus` entries (e.g., `server_encoding=UTF8`, `standard_conforming_strings=on`, `DateStyle=ISO, MDY`, `integer_datetimes=on`, `TimeZone=UTC`) or minor startup adjustments, add them cleanly to `BuildStartupOkPayload` in `src/server/pg_wire.cpp` (with unit test coverage in `pg_wire_test.cpp`).

#### Complete Migration Parity Checklist (4 C++ files -> 5 Python files)
Every test case from the 4 deleted C++ files maps 1:1:
1. `PsqlE2ETest::FullLifecycleMultiStatementErrorsAndRestart` -> `test_m1_lifecycle.py`
2. `PsqlE2ETest::SinglePacketMultiStatementAllTypesAndNulls` -> `test_m1_lifecycle.py`
3. `PsqlE2ETest::ConcurrentClientsAndUnsupportedWireMessageRecovery` -> `test_m1_lifecycle.py` + `test_wire_protocol.py`
4. `PsqlM2E2ETest::TransactionsIndexesExplainDmlVacuumAndRestart` -> `test_m2_txn_savepoint.py`
5. `PsqlM2E2ETest::WireReadyForQueryStatusCharsAndNonPrintableMessageType` -> `test_wire_protocol.py`
6. `PsqlM2E2ETest::PsqlSavepointsReadOnlyAndChainE2E` -> `test_m2_txn_savepoint.py` (tested with BOTH native `psycopg` AND `psql`!)
7. `PsqlM3E2ETest::AnalyticalJoinAggSortLimitAnalyzeExplainAnalyzeViaPsql` -> `test_m3_analytics.py`
8. `PsqlM3E2ETest::ExplainAnalyzeDmlCommitRollbackAndErrorStateViaPsql` -> `test_m3_analytics.py`
9. `PsqlM3E2ETest::WireReadyForQueryAfterExplainAnalyzeError` -> `test_wire_protocol.py`
10. `PsqlM4E2ETest::PsqlMetaCommandsDtDAndDi` -> `test_m4_ecosystem.py`
11. `PsqlM4E2ETest::PsqlExtendedQueryBindAndParameterizedDml` -> `test_m4_ecosystem.py` (native `psycopg` parameterized queries + `psql \bind`) + `test_wire_protocol.py` (`PortalSuspended` + skip-until-`Sync`)
12. `PsqlM4E2ETest::PsqlSubqueriesCtesAndDecorrelatedExplain` -> `test_m4_ecosystem.py`
13. `PsqlM4E2ETest::AsioTcpMaxConnectionsAndGracefulStop` -> `test_wire_protocol.py` (`--max-connections 2`, interrupting idle TCP clients on `SIGTERM`, clean exit 0, and restart on the same `data_dir`) + `asio_server_test.cpp` (idempotent `PgServer::Stop()` without binding TCP, keeping `rocksql_unit_tests` 100% sandbox-safe; out-of-process `SIGTERM` + restart intentionally supersedes the in-process `Start() -> Stop()` repeat-cycle assertion).

---

## 6. What Is Left to the Builder

- Exact symbol/namespace hygiene tweaks (if any compiler/linker conflict appears when merging `tests/unit/*.cpp` or `tests/integration/*.cpp`).
- Exact helper function names and assertion formatting inside `tests/e2e/conftest.py` and `tests/e2e/test_*.py`.
- Exact formatting of `tests/e2e/README.md`.

---

## 7. Verification Plan

1. **Build & Link**: `cmake --build build` succeeds with 0 compiler warnings across all targets, producing only 3 C++ test binaries (`rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`) plus `rocksql-server`.
2. **C++ & SLT Suites (Sandboxed)**: `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` passes 100%, including all unit tests, integration tests, `SltRunnerSelfTest` (new directives), all 6 existing `.test` suites, and the new `txn_savepoint_readonly.test` suite.
3. **Python E2E Suite (Unsandboxed TCP)**: `.venv/bin/pytest -v tests/e2e` AND `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` pass 100% against live `build/rocksql-server` using both `psycopg` (psycopg3) and `psql`.
4. **Zero-Recompile SLT Proof**: Verify `sqllogictest_suite` dynamically discovers `.test` files from `ROCKSQL_SLT_SUITE_DIR` without hardcoded test names.
