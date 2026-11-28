# Three-Tier Lightweight Testing Architecture Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Consolidate RockSQL's 40 C++ test executables into 3 binaries (keeping all `.cpp` source files separate), upgrade `SltRunner` with multi-connection/`disconnect`/`txn-state`/`tag=`/`restart` and automatic `.test` suite discovery, and migrate all 4 C++ `psql_*_e2e_test.cpp` files into a `pytest` + `psycopg` (psycopg3) E2E suite under `tests/e2e/` backed by a repo-local `.venv/`.

**Architecture:** Three clean layers: (1) C++ GoogleTest consolidated into `rocksql_unit_tests`, `rocksql_integration_tests`, and `sqllogictest_suite` (100% sandbox-safe, fine-grained `gtest_discover_tests` filtering); (2) zero-recompile `.test` suites under `tests/sqllogictest/suites/` with multi-session MVCC, disconnect, and restart support; (3) `tests/e2e/` running `pytest` + `psycopg[binary]` + `psql` + raw PG v3 socket probes against ephemeral `build/rocksql-server --port 0` subprocesses via `${CMAKE_SOURCE_DIR}/.venv/bin/pytest`.

**Tech Stack:** C++20, GoogleTest (`gtest_discover_tests`), CMake + Ninja, Python 3 (`.venv` with `pytest>=8.0`, `psycopg[binary]>=3.2`), PostgreSQL `psql`.

**Spec:** `docs/superpowers/specs/2026-11-28-lightweight-testing-architecture-design.md`

## Global Constraints

- C++20 with `-Wall -Wextra -Wpedantic`; zero compiler warnings across all targets.
- Keep all existing C++ unit and non-`psql` integration `.cpp` source files **separate and unmerged** (only consolidate link targets in `CMakeLists.txt`).
- All non-`e2e` C++ tests (`rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`) must remain 100% sandbox-safe (no TCP loopback `bind()`).
- Provision `.venv/` locally during execution (`python3 -m venv .venv && .venv/bin/pip install -r tests/e2e/requirements.txt`) and point `CMakeLists.txt`'s `e2e_pytest` target directly at `${CMAKE_SOURCE_DIR}/.venv/bin/pytest` with label `e2e`.
- Do NOT delete the 4 C++ `tests/integration/psql_*_e2e_test.cpp` files until `tests/e2e/` achieves 100% parity and passes green against live `build/rocksql-server`.
- Code style: clear logical blank lines and detailed, educational comments explaining invariants and test/harness design.

## Review Focus

1. **SLT `disconnect` & `restart` session lifetime safety:** Disconnecting the currently active connection (including `"default"`) must cleanly destroy that `Session` (aborting uncommitted work and unlocking `txn_schema_lock_`) and lazily recreate `"default"` on the next statement without null dereference; `restart` must destroy ALL open sessions BEFORE destroying `Database` so `RocksEngine` never outlives active transactions. *(Pinned in Task 1 self-tests and `txn_savepoint_readonly.test`.)*
2. **SLT `statement ok tag=...` parsing with spaces & multi-statement bodies:** `statement ok tag=INSERT 0 2` must preserve internal spaces in the expected tag, trim trailing whitespace, reject empty `tag=`, and compare against `results.back().command_tag` while staying 100% backward compatible with plain `statement ok`. *(Pinned in Task 1 self-tests.)*
3. **`psycopg3` startup handshake & SQLSTATE/type fidelity:** Real `psycopg3` connects over Extended Query by default, inspects `ParameterStatus` (`server_version`, `client_encoding`, `standard_conforming_strings`, `DateStyle`, `integer_datetimes`), negotiates `SSLRequest -> 'N'` when `sslmode="prefer"`, and raises typed `psycopg.errors.*` with exact 5-char `sqlstate`. Any `pg_wire.cpp` startup additions must preserve `pg_wire_test.cpp` expectations. *(Pinned in Task 2 live `psycopg3` tests.)*
4. **Zero-hang subprocess teardown in `tests/e2e/conftest.py`:** If `rocksql-server` crashes on startup or fails to emit `server_started ... port=...`, `RockSqlServer.start()` must fail fast with buffered stderr rather than hanging forever; `stop()` must send `SIGTERM`, wait with a bounded timeout, and `SIGKILL` fallback on timeout so no orphan server processes leak. *(Pinned in Task 2 and Task 3 E2E runs.)*
5. **Single-binary ODR & global-state isolation after CMake consolidation:** Linking 24 unit `.cpp` files into `rocksql_unit_tests` and 11 integration `.cpp` files into `rocksql_integration_tests` must produce zero duplicate-symbol linker errors, zero temp-directory path collisions between test suites running in one process, and zero cross-test `spdlog` / state pollution. *(Pinned in Task 4 full `ctest -LE e2e` run.)*

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `tests/sqllogictest/slt_runner.hpp`, `tests/sqllogictest/slt_runner.cpp` | Multi-session map (`connection`, `disconnect`), `txn-state`, `statement ok tag=...`, and `restart` directive support. |
| `tests/sqllogictest/slt_test.cpp` | Self-tests for all 5 new directives + `DiscoverSltSuites` parameterized auto-discovery of `suites/*.test`. |
| `tests/sqllogictest/suites/txn_savepoint_readonly.test` *(new)* | Curated pure-text multi-session MVCC, Savepoint, `READ ONLY`, `SET TRANSACTION`, `AND CHAIN`, `disconnect`, and `restart` suite. |
| `.gitignore` | Ignore `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc`. |
| `tests/e2e/requirements.txt`, `scripts/setup-e2e-venv.sh`, `tests/e2e/README.md` *(new)* | Reproducible `.venv` dependency spec, one-command setup script, and usage docs. |
| `tests/e2e/conftest.py` *(new)* | `RockSqlServer` lifecycle fixture (`--port 0`, stderr port parsing, `SIGTERM` stop, `restart`), `psycopg` connect, `psql` runner, and `PgRawClient` raw PG v3 socket helper. |
| `src/server/pg_wire.cpp`, `tests/unit/pg_wire_test.cpp` *(if needed)* | Any minimal `ParameterStatus` additions required for clean `psycopg3` handshakes. |
| `tests/e2e/test_m1_lifecycle.py`, `test_m2_txn_savepoint.py`, `test_m3_analytics.py`, `test_m4_ecosystem.py`, `test_wire_protocol.py` *(new)* | 1:1 migration of all 13 test cases from `psql_*_e2e_test.cpp` plus native `psycopg3` driver assertions. |
| `tests/unit/asio_server_test.cpp` | Add sandbox-safe idempotent `PgServer::Stop()` test (without TCP `bind()`). |
| `CMakeLists.txt` | Consolidate 40 C++ targets into 3 (`rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`) with `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)` + fixed `e2e_pytest` target (`LABELS "e2e"`). |
| `tests/integration/psql_{e2e,m2_e2e,m3_e2e,m4_e2e}_test.cpp` *(deleted in Task 4)* | Removed after Task 3 verifies 100% green parity in `tests/e2e/`. |

---

### Task 1: Upgrade `SltRunner` Directives, Auto-Discovery & Add `txn_savepoint_readonly.test`

**Files:**
- Modify: `tests/sqllogictest/slt_runner.hpp`
- Modify: `tests/sqllogictest/slt_runner.cpp`
- Modify: `tests/sqllogictest/slt_test.cpp`
- Create: `tests/sqllogictest/suites/txn_savepoint_readonly.test`

**Interfaces:**
- Consumes: `Database::Open`, `Database::CreateSession`, `Session::Execute`, `Session::TransactionStatusChar`, `QueryResult::command_tag`.
- Produces:
  - `SltSummary::restarts_executed` (`size_t`, default `0`).
  - Directives in `.test` grammar:
    - `connection <name>`
    - `disconnect <name>`
    - `txn-state <I|T|E>`
    - `statement ok [tag=<EXPECTED_TAG>]`
    - `restart`
  - Parameterized `SqllogictestSuite` in `slt_test.cpp` auto-discovering every `*.test` in `ROCKSQL_SLT_SUITE_DIR`.

- [ ] **Step 1: Add failing self-tests in `tests/sqllogictest/slt_test.cpp`**

Add tests in `SltRunnerSelfTest`:
- `MultiConnectionDisconnectAndTxnState` *(Review Focus #1)*: interleaves `connection s1` / `connection s2`, checks `txn-state I/T/E`, verifies `disconnect s1` aborts an uncommitted write & unblocks DDL (`CREATE INDEX` or `DROP TABLE`) on `s2`, verifies disconnecting `"default"` lazily recreates `"default"` on next statement, and verifies disconnecting an unknown connection fails with `<file>:<line>`.
- `StatementOkTagMatching` *(Review Focus #2)*: verifies `statement ok tag=INSERT 0 2`, `statement ok tag=SAVEPOINT`, `statement ok tag=ROLLBACK`; verifies wrong tag (`tag=COMMIT` on `ROLLBACK`) fails with expected vs actual tag and `<file>:<line>`, and malformed `statement ok tag=` fails with `SYNTAX_ERROR`.
- `RestartPersistsCommittedAndAbortsUncommitted` *(Review Focus #1)*: commits a row, opens a second uncommitted transaction on `connection s2`, executes `restart`, asserts `restarts_executed == 1`, verifies committed row survived, uncommitted row vanished, and `txn-state I` on fresh `"default"`.
- `RejectsMalformedNewDirectives`: bad `txn-state X`, `connection` missing name, `restart extra`.

- [ ] **Step 2: Build and run `sqllogictest_suite` to verify RED**

Run: `cmake --build build --target sqllogictest_suite && ctest --test-dir build -R "^sqllogictest_suite$" --timeout 30 --output-on-failure`
Expected: FAIL (unknown directives `connection`, `disconnect`, `txn-state`, `restart`, malformed `statement ok tag=...`).

- [ ] **Step 3: Implement the 5 new directives in `slt_runner.{hpp,cpp}` and auto-discovery in `slt_test.cpp`**

1. Update `slt_runner.hpp` doc header and add `size_t restarts_executed = 0;` to `SltSummary`.
2. In `slt_runner.cpp`:
   - Replace single `std::unique_ptr<Session> session` with `std::unordered_map<std::string, std::unique_ptr<Session>> sessions_`, `std::string active_conn = "default"`, `uint32_t next_conn_id = 1`, and helper `GetOrCreateActiveSession()` (plus explicit teardown order: `sessions_.clear(); db.reset();` before `temp_dir` destruction and inside `restart`).
   - Implement `connection <name>`, `disconnect <name>`, `txn-state <I|T|E>`, `restart`, and `statement ok [tag=<EXPECTED_TAG>]` (parsing everything after `tag=` trimmed so tags with spaces like `INSERT 0 2` work cleanly).
3. In `slt_test.cpp`:
   - Replace the 6 hardcoded `TEST(SqllogictestSuite, ...)` definitions with `DiscoverSltSuites()` + `TEST_P(SqllogictestSuite, RunSuite)` + `INSTANTIATE_TEST_SUITE_P(Suites, SqllogictestSuite, ...)`.
4. Create `tests/sqllogictest/suites/txn_savepoint_readonly.test` exercising multi-session MVCC isolation, `40001`/`23505`, `disconnect` abort unblocking DDL, Savepoint shadowing & `FAILED_TXN` recovery, `READ ONLY` (`25006`), `SET TRANSACTION` (`25001`), `SET SESSION CHARACTERISTICS` transactional rollback, `COMMIT/ROLLBACK AND CHAIN`, `txn-state`, `tag=...`, and `restart` durability.

- [ ] **Step 4: Build and run `sqllogictest_suite` to verify GREEN**

Run: `cmake --build build --target sqllogictest_suite && ./build/sqllogictest_suite`
Expected: PASS (all `SltRunnerSelfTest` + all 7 auto-discovered suites including `txn_savepoint_readonly`), 0 warnings.

- [ ] **Step 5: Commit Task 1**

```bash
git add tests/sqllogictest/slt_runner.hpp tests/sqllogictest/slt_runner.cpp tests/sqllogictest/slt_test.cpp tests/sqllogictest/suites/txn_savepoint_readonly.test
git commit -m "feat(test): add multi-connection, restart, tag, txn-state, and auto-discovery to SltRunner"
```

---

### Task 2: Provision `.venv`, Build `tests/e2e/` Harness (`conftest.py`), Verify `psycopg3` Compatibility & Migrate M1 E2E

**Files:**
- Modify: `.gitignore`
- Create: `tests/e2e/requirements.txt`
- Create: `scripts/setup-e2e-venv.sh`
- Create: `tests/e2e/README.md`
- Create: `tests/e2e/conftest.py`
- Create: `tests/e2e/test_m1_lifecycle.py`
- Modify (only if live `psycopg3` handshake requires missing `ParameterStatus` entries): `src/server/pg_wire.cpp`, `tests/unit/pg_wire_test.cpp`

**Interfaces:**
- Consumes: `build/rocksql-server` (`--host`, `--port 0`, `--data-dir`, `--no-sync-wal`, `--gc-interval-ms 0`, `--max-connections`), `psql` binary.
- Produces:
  - Repo-local `.venv/` with `pytest` and `psycopg[binary]` installed.
  - `tests/e2e/conftest.py`:
    - `RockSqlServer` (`port`, `data_dir`, `connect(autocommit=True, sslmode="disable", **kwargs)`, `run_psql(sql, aligned=False, single_packet=False, timeout=15.0)`, `stop(timeout=10.0)`, `restart()`, `stderr_log()`)
    - `PgRawClient` (`connect(host, port)`, `startup(user, database)`, `send_packet(msg_type, payload)`, `read_packet()`, `send_simple_query(sql)`, `send_parse(...)`, `send_bind(...)`, `send_describe(...)`, `send_execute(...)`, `send_sync()`, `close()`)
    - Pytest fixtures: `server` (function-scoped `RockSqlServer`), `server_factory` (for custom CLI flags like `--max-connections 2`).

- [ ] **Step 1: Update `.gitignore` and create `tests/e2e/requirements.txt`, `scripts/setup-e2e-venv.sh`, and `tests/e2e/README.md`**

Add `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.pyc` to `.gitignore`. Write `requirements.txt` (`pytest>=8.0`, `psycopg[binary]>=3.2`), executable `scripts/setup-e2e-venv.sh`, and concise `tests/e2e/README.md`.

- [ ] **Step 2: Provision `.venv/` (outside sandbox for pip network access)**

Run (with `BypassSandbox: true`): `bash scripts/setup-e2e-venv.sh`
Expected: `.venv/bin/pytest --version` and `.venv/bin/python -c "import psycopg; print(psycopg.__version__)"` both succeed.

- [ ] **Step 3: Implement `tests/e2e/conftest.py` and `tests/e2e/test_m1_lifecycle.py`**

1. `conftest.py`: implement `RockSqlServer` (with background stderr reader thread, 10s startup deadline failing fast with buffered stderr on premature exit *(Review Focus #4)*, `SIGTERM` teardown with `SIGKILL` fallback, `restart()` preserving `data_dir`, `connect()`, `run_psql()`) and `PgRawClient`.
2. `test_m1_lifecycle.py`: migrate all 3 tests from `tests/integration/psql_e2e_test.cpp`:
   - Full CRUD lifecycle, multi-statement, empty query `; `, NULL handling, error recovery (`42703`), `SSLRequest -> 'N'` negotiation (`sslmode="prefer"` with `psycopg` + default `psql`), and server `restart()` persistence.
   - Single-packet multi-statement (`psql -c`) and all M1–M3 types (`BOOLEAN`, `INT4`, `INT8`, `FLOAT8`, `TEXT`, `NUMERIC`, `DATE`, `TIMESTAMP`, `NULL`) verified via both `psycopg` and `psql`.
   - Concurrent clients (`threading.Thread` / multiple `psycopg` connections running concurrently).

- [ ] **Step 4: Run `.venv/bin/pytest -v tests/e2e/test_m1_lifecycle.py` (outside sandbox) and resolve any `psycopg3` wire compatibility gap *(Review Focus #3)***

Run (with `BypassSandbox: true`, `NotificationTimeoutSeconds: 60`):
`.venv/bin/pytest -v tests/e2e/test_m1_lifecycle.py`
If `psycopg3` requires standard `ParameterStatus` keys (e.g., `server_encoding`, `standard_conforming_strings`, `DateStyle`, `integer_datetimes`, `TimeZone`), add them to `src/server/pg_wire.cpp`, update `tests/unit/pg_wire_test.cpp`, rebuild `rocksql-server` + `pg_wire_test`, and re-verify both `pg_wire_test` and `test_m1_lifecycle.py` pass 100% with 0 warnings!

- [ ] **Step 5: Commit Task 2**

```bash
git add .gitignore scripts/setup-e2e-venv.sh tests/e2e/README.md tests/e2e/requirements.txt tests/e2e/conftest.py tests/e2e/test_m1_lifecycle.py
# plus src/server/pg_wire.cpp tests/unit/pg_wire_test.cpp if modified
git commit -m "feat(e2e): add pytest + psycopg3 E2E harness and migrate M1 lifecycle tests"
```

---

### Task 3: Migrate M2, M3, M4 & Raw Wire E2E Tests into `tests/e2e/` and Preserve `PgServer::Stop()` Idempotency Unit Test

**Files:**
- Create: `tests/e2e/test_m2_txn_savepoint.py`
- Create: `tests/e2e/test_m3_analytics.py`
- Create: `tests/e2e/test_m4_ecosystem.py`
- Create: `tests/e2e/test_wire_protocol.py`
- Modify: `tests/unit/asio_server_test.cpp` (add sandbox-safe idempotent `PgServer::Stop()` test without TCP bind)

**Interfaces:**
- Consumes: `server`, `server_factory`, `RockSqlServer`, `PgRawClient` from `tests/e2e/conftest.py`.
- Produces: 100% migrated E2E parity covering every assertion in `psql_m2_e2e_test.cpp`, `psql_m3_e2e_test.cpp`, and `psql_m4_e2e_test.cpp` (items #4–#13 of Spec Section 5.3).

- [ ] **Step 1: Read remaining test bodies of `psql_m2_e2e_test.cpp`, `psql_m3_e2e_test.cpp`, and `psql_m4_e2e_test.cpp` and write the 4 Python E2E modules**

Ensure 1:1 coverage of every scenario and assertion:
1. `tests/e2e/test_m2_txn_savepoint.py`:
   - `TransactionsIndexesExplainDmlVacuumAndRestart` (explicit `BEGIN`/`COMMIT`/`ROLLBACK`, unique/non-unique indexes, `EXPLAIN`, `UPDATE`/`DELETE`, `VACUUM`, `restart()` persistence).
   - `SavepointsReadOnlyAndChain`: verified with BOTH native `psycopg3` (asserting `e.sqlstate == "23505"` / `"25006"` / `"25001"` / `"3B001"`, `conn.info.transaction_status`, savepoint recovery, `SET TRANSACTION`, `SET SESSION CHARACTERISTICS`, write-bearing `COMMIT AND CHAIN` + `ROLLBACK AND CHAIN`) AND `psql` command tags (`SAVEPOINT`, `ROLLBACK`, `RELEASE`, `SET`, `COMMIT`).
2. `tests/e2e/test_m3_analytics.py`:
   - `AnalyticalJoinAggSortLimitAnalyzeExplainAnalyze` (joins, `GROUP BY`/`HAVING`, `ORDER BY`/`LIMIT`/`OFFSET`, `ANALYZE`, `EXPLAIN ANALYZE` plan output and actual row counts via `psycopg` + `psql`).
   - `ExplainAnalyzeDmlCommitRollbackAndErrorState` (`EXPLAIN ANALYZE INSERT/UPDATE/DELETE` auto-commit, explicit rollback, and runtime error inside transaction).
3. `tests/e2e/test_m4_ecosystem.py`:
   - `PsqlMetaCommandsDtDAndDi` (`psql` aligned output for `\dt`, `\d <table>`, `\di` verifying headers, columns, Nullable, and `Indexes:` footer).
   - `ExtendedQueryParameterizedDmlAndBind` (native `psycopg3` `%s` parameterized `SELECT`/`INSERT`/`NULL`/`BEGIN`-`ROLLBACK`-`COMMIT` AND `psql \bind`).
   - `SubqueriesCtesAndDecorrelatedExplain` (chained/reused `WITH` CTEs, derived tables, correlated scalar & `EXISTS`, NULL-safe `NOT IN`, `EXPLAIN ANALYZE` showing `HashJoin [SEMI]` / `HashJoin [ANTI]` / `actual rows=`).
4. `tests/e2e/test_wire_protocol.py`:
   - `ReadyForQuery` status bytes `'I'` / `'T'` / `'E'` across normal queries, transactions, failed transactions, and `EXPLAIN ANALYZE` error.
   - Unsupported/non-printable wire message byte (`0x00`, `'F'`, etc.) emitting safe hex-escaped `08P01` `ErrorResponse` and recovering cleanly.
   - Extended Query `PortalSuspended` (`'s'`) chunked `Execute(max_rows=...)` resume and pipelined error skip-until-`Sync`.
   - `--max-connections 2` enforcement (2 idle connections succeed, 3rd rejected/closed), `SIGTERM` graceful shutdown interrupting idle TCP clients with exit code 0, and clean restart on the same `data_dir`.

- [ ] **Step 2: Add sandbox-safe `PgServer::Stop()` idempotency check to `tests/unit/asio_server_test.cpp`**

Add a unit test verifying constructing `PgServer` and calling `Stop(); Stop();` without `Start()` (zero TCP bind) is safe and idempotent.

- [ ] **Step 3: Build `asio_server_test` and run ALL `tests/e2e/` + `asio_server_test` to verify GREEN**

Run (sandboxed): `cmake --build build --target asio_server_test && ctest --test-dir build -R "^asio_server_test$" --timeout 30 --output-on-failure`
Run (unsandboxed, `BypassSandbox: true`, `NotificationTimeoutSeconds: 90`): `.venv/bin/pytest -v tests/e2e`
Expected: ALL Python E2E tests and `asio_server_test` PASS 100%, 0 warnings.

- [ ] **Step 4: Commit Task 3**

```bash
git add tests/e2e/test_m2_txn_savepoint.py tests/e2e/test_m3_analytics.py tests/e2e/test_m4_ecosystem.py tests/e2e/test_wire_protocol.py tests/unit/asio_server_test.cpp
git commit -m "feat(e2e): migrate M2-M4 psql and wire protocol E2E tests to pytest + psycopg3"
```

---

### Task 4: Consolidate `CMakeLists.txt` into 3 C++ Test Binaries + Fixed `e2e_pytest` & Delete Obsolete `psql_*_e2e_test.cpp`

**Files:**
- Modify: `CMakeLists.txt:114-316`
- Delete: `tests/integration/psql_e2e_test.cpp`, `tests/integration/psql_m2_e2e_test.cpp`, `tests/integration/psql_m3_e2e_test.cpp`, `tests/integration/psql_m4_e2e_test.cpp`
- Modify (only if any test helper causes a duplicate-symbol ODR collision when linked into one binary): affected `tests/unit/*.cpp` or `tests/integration/*.cpp` (wrap helpers in `namespace { ... }`).

**Interfaces:**
- Consumes: Passing `tests/e2e/` suite from Tasks 2–3 and passing `sqllogictest_suite` from Task 1.
- Produces:
  - 3 C++ test executables: `rocksql_unit_tests` (24 `.cpp` sources), `rocksql_integration_tests` (11 `.cpp` sources), `sqllogictest_suite` (auto-discovering `suites/*.test`), registered via `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "unit"|"integration"|"slt")`.
  - Fixed `e2e_pytest` CTest target pointing to `${CMAKE_SOURCE_DIR}/.venv/bin/pytest` with `ROCKSQL_SERVER_BIN=$<TARGET_FILE:rocksql-server>` and `LABELS "e2e"`.

- [ ] **Step 1: Delete the 4 obsolete `psql_*_e2e_test.cpp` files and consolidate `CMakeLists.txt`**

1. Delete `tests/integration/psql_e2e_test.cpp`, `tests/integration/psql_m2_e2e_test.cpp`, `tests/integration/psql_m3_e2e_test.cpp`, `tests/integration/psql_m4_e2e_test.cpp`.
2. Rewrite `if(BUILD_TESTING)` in `CMakeLists.txt` to:
   - `include(GoogleTest)`
   - Define `rocksql_unit_tests` listing all 24 `tests/unit/*.cpp` files separately.
   - Define `rocksql_integration_tests` listing all 11 remaining `tests/integration/*.cpp` files separately.
   - Keep `sqllogictest_suite` with `ROCKSQL_SLT_SUITE_DIR`.
   - Register all 3 via `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST PROPERTIES LABELS ...)`.
   - Register `e2e_pytest` pointing directly to `${CMAKE_SOURCE_DIR}/.venv/bin/pytest -v ${CMAKE_SOURCE_DIR}/tests/e2e` with `ENVIRONMENT "ROCKSQL_SERVER_BIN=$<TARGET_FILE:rocksql-server>"` and `LABELS "e2e"`.

- [ ] **Step 2: Reconfigure & build all targets (resolving any ODR helper collision cleanly) *(Review Focus #5)***

Run (with `BypassSandbox: true`, `NotificationTimeoutSeconds: 90`): `cmake --build build`
If any helper outside `namespace { ... }` causes a duplicate symbol error, wrap it in an anonymous `namespace { ... }` and rebuild until `cmake --build build` succeeds with **0 compiler warnings**.

- [ ] **Step 3: Run full sandboxed C++ & SLT CTest suite AND full unsandboxed E2E CTest suite**

Run (sandboxed, `NotificationTimeoutSeconds: 90`):
`ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`
Run (unsandboxed, `BypassSandbox: true`, `NotificationTimeoutSeconds: 90`):
`ctest --test-dir build -L e2e --timeout 60 --output-on-failure`
Expected: 100% pass across ALL unit, integration, SLT (all 7 suites + self-tests), and `e2e_pytest` suites!

- [ ] **Step 4: Commit Task 4**

```bash
git add -A CMakeLists.txt tests/
git commit -m "refactor(test): consolidate C++ test binaries to 3 targets and remove legacy C++ psql E2E tests"
```
