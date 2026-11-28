# Phase 1.3 Implementation Plan: Session Timeouts, `CancelRequest`, and `pg_stat_activity`

> **For agentic workers:** REQUIRED SUB-SKILL: Use `subagent-driven-development` to implement this plan task-by-task directly on `main` (do not create a separate git branch). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement cooperative query cancellation and per-statement `statement_timeout`, zero-polling interruptible `SharedGate` lock waits and `pg_sleep(seconds)`, Asio-timer-enforced `idle_in_transaction_session_timeout` (`FATAL 25P03`), PostgreSQL v3 wire `CancelRequest` with random `BackendKeyData` secret keys, full PG-style `SET [SESSION|LOCAL]` / `SHOW` / `RESET` / `RESET ALL` timeout & `application_name` GUCs with CLI/TOML defaults, live `pg_catalog.pg_stat_activity`, and `pg_backend_pid()` / `pg_cancel_backend(pid)` / `pg_terminate_backend(pid)` / `pg_sleep(seconds)`.

**Architecture:**
- `src/common/session_activity.{hpp,cpp}` lives in `common/` (zero circular dependencies across `catalog/`, `execution/`, `function/`, `server/`).
- `SessionActivity` uses lock-free atomics (`cancel_reason`, `statement_deadline_ns`, `query_active`, `terminated`) on the execution hot path plus `cancel_cv_` + `wait_cancel_cb_` for zero-polling event-driven wakeups.
- `SharedGate` holds its sync state via `std::shared_ptr<State>` so interruptible lock waits register a `std::weak_ptr`-guarded cancel callback on `SessionActivity` and sleep with `cv.wait` / `cv.wait_until(deadline)` — 0% idle CPU, zero lost wakeups, zero nested locks.
- `PgConnection::Serve` races `wire_async::ReadMessage(*stream_)` against a per-connection `asio::steady_timer` via `asio::experimental::awaitable_operators::operator||`, handling both `idle_in_transaction_session_timeout` (`FATAL 25P03`) and idle `pg_terminate_backend` (`FATAL 57P01`) cleanly.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, zero warnings), Asio coroutines + `steady_timer` + `awaitable_operators`, libpg_query, GoogleTest, CTest, Python `pytest` + `psycopg` + `ruff`.

**Style Requirement (User Explicit Preference):** Clean logical blank lines separating distinct blocks/phases AND detailed educational comments explaining *why* (concurrency proofs, lock ordering, PG wire & transactional GUC semantics).

**Build, Lint & Test Rules:**
- `cmake --build build`: `BypassSandbox: true`, `NotificationTimeoutSeconds: 120` (must produce 0 warnings).
- `git add` / `git commit`: standalone with `BypassSandbox: true`.
- `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure`: sandboxed (`BypassSandbox: false`), `NotificationTimeoutSeconds: 60`.
- `ctest --test-dir build -L e2e --timeout 60 --output-on-failure`: unsandboxed (`BypassSandbox: true`), `NotificationTimeoutSeconds: 90`.
- `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`: sandboxed whenever `tests/e2e/` changes.

---

## Task 1: Core SQLSTATEs, `SessionActivity`, `SessionRegistry`, Timeout Parser, and Zero-Polling Interruptible `SharedGate`

**Files:**
- Modify: `src/common/status.hpp`
- Create: `src/common/session_activity.hpp`
- Create: `src/common/session_activity.cpp`
- Modify: `src/common/shared_gate.hpp`
- Modify: `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`
- Modify: `CMakeLists.txt` (add `src/common/session_activity.cpp` to `rocksql_core` and `tests/unit/session_activity_test.cpp` to `rocksql_unit_tests`)
- Create: `tests/unit/session_activity_test.cpp`

- [ ] **Step 1: Add 4 PG SQLSTATEs to `src/common/status.hpp`**
  - Add `INVALID_PARAMETER_VALUE` (`"22023"`), `IDLE_IN_TRANSACTION_SESSION_TIMEOUT` (`"25P03"`), `QUERY_CANCELED` (`"57014"`), `ADMIN_SHUTDOWN` (`"57P01"`).
  - Update `tests/unit/common_test.cpp` if it exhaustively enumerates `SqlState` values (verify before building!).

- [ ] **Step 2: Create `src/common/session_activity.{hpp,cpp}`**
  - Define:
    - `constexpr uint64_t kMaxPgTimeoutMs = 2147483647ULL;` (`INT32_MAX`)
    - `[[nodiscard]] int64_t CurrentPgTimestampUsecs() noexcept;` (UTC usecs minus `10957LL * 86400LL * 1000000LL` matching `value.cpp`)
    - `[[nodiscard]] int64_t NowSteadyNs() noexcept;`
    - `[[nodiscard]] Result<uint64_t> ParsePgTimeoutMs(std::string_view raw);` (bare ms + `ms`/`s`/`min`/`h`/`d`, case-insensitive, whitespace trimmed, overflow & negative -> `22023`)
    - `[[nodiscard]] std::string FormatPgTimeoutMs(uint64_t ms);` (`0` -> `"0"`, exact `d`/`h`/`min`/`s`, else `ms`)
    - `enum class CancelReason : uint8_t { NONE = 0, USER_CANCEL = 1, STATEMENT_TIMEOUT = 2, TERMINATE = 3 };`
    - `struct SessionActivitySnapshot` (value-copy struct for `pg_stat_activity`: `pid`, `user`, `database`, `application_name`, `client_addr`, `state`, `query`, `backend_start_pg_usecs`, `xact_start_pg_usecs`, `query_start_pg_usecs`, `state_change_pg_usecs`, `backend_xid`)
    - `class SessionActivity`:
      - Immutable `pid()`, `secret_key()`, `backend_start_pg_usecs()`.
      - Atomic hot path: `BeginStatementExecution(uint64_t statement_timeout_ms) noexcept`, `EndStatementExecution() noexcept`, `CheckCancelled() const noexcept`, `StatementDeadlineNs() const noexcept`, `IsTerminated() const noexcept`, `RequestCancel() noexcept`, `RequestTerminate()`, `MarkTerminated() noexcept`.
      - Zero-polling interruptible sleep: `SleepUntilInterruptible(std::chrono::steady_clock::time_point wake_at) const` using `cancel_cv_.wait_until(lk, target, pred)` against `min(wake_at, statement_deadline)`.
      - Waiter & wire hooks (never invoked while holding `mu_`): `SetWaitCancelCallback(std::function<void()> cb)` / `ClearWaitCancelCallback()` and `SetTerminateCallback(std::function<void()> cb)` / `ClearTerminateCallback()`.
      - Metadata updaters under `mu_`: `SetApplicationName`, `UpdateStateAndQuery`, `OnTransactionStart`, `OnTransactionEnd`, `Snapshot()`.
    - `class SessionRegistry`:
      - `AllocateEmbeddedPid() noexcept` (starting at `1'000'000`)
      - `Register(std::shared_ptr<SessionActivity>)`, `Unregister(uint32_t pid)`
      - `CancelBySecret(uint32_t pid, uint32_t secret_key)` (checks `secret_key != 0 && a->secret_key() == secret_key`, calls `RequestCancel()` outside `mu_`)
      - `CancelByPid(uint32_t pid)`, `TerminateByPid(uint32_t pid)`, `CancelAllForShutdown()` (all invoke activity methods strictly outside `mu_`)
      - `Snapshot() const -> std::vector<SessionActivitySnapshot>` (sorted by `pid` ascending), `Count() const -> size_t`.

- [ ] **Step 3: Upgrade `SharedGate` (`src/common/shared_gate.hpp`) to zero-polling interruptible waits and wire `Catalog`**
  - Move `SharedGate` internals into `struct State` held via `std::shared_ptr<State> state_` so cancel wakeup callbacks capture `std::weak_ptr<State>` safely (zero dangling pointers).
  - Add `Status LockSharedInterruptible(SessionActivity* activity)` and `Status LockExclusiveInterruptible(SessionActivity* activity)`:
    - Register RAII cancel callback on `activity` BEFORE locking `state_->mu` (never nest `activity->mu_` and `state_->mu`!).
    - Under `state_->mu`, check `CheckCancelled()` and loop `cv.wait` (no deadline) or `cv.wait_until(deadline)` (with deadline).
    - On exclusive waiter cancellation, decrement `waiting_writers`, unlock `state_->mu`, and `cv.notify_all()` so waiting readers never starve.
  - In `src/catalog/catalog.{hpp,cpp}`:
    - Add `TryAcquireSchemaSharedLock(SessionActivity* activity)` -> `Result<std::shared_lock<SharedGate>>` and `TryAcquireSchemaExclusiveLock(SessionActivity* activity)` -> `Result<std::unique_lock<SharedGate>>`.
    - Add `SetSessionRegistry(SessionRegistry* registry) noexcept` and `session_registry() const noexcept`.

- [ ] **Step 4: Add unit tests (`tests/unit/session_activity_test.cpp`), build, test, and commit**
  - Test `ParsePgTimeoutMs` / `FormatPgTimeoutMs` (all units, whitespace, case, `0`, max bound, negative/overflow/invalid -> `22023`).
  - Test `SessionActivity` & `SessionRegistry` (`CancelBySecret`, idle cancel ignored, `CancelByPid`, `TerminateByPid` callback outside lock, `SleepUntilInterruptible` waking immediately on cancel/timeout, `Snapshot` sorting).
  - Test `SharedGate` interruptible shared & exclusive lock waits (instant cancel wakeup, exact deadline timeout, cancelled writer unblocking queued readers without starvation).
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(common): add SessionActivity, SessionRegistry, timeout parser, and zero-polling interruptible SharedGate`.

---

## Task 2: `DbConfig`/CLI Timeout Flags, Parser `SET`/`SHOW`/`RESET`, and Execution Cancellation Hooks

**Files:**
- Modify: `src/common/config.hpp`
- Modify: `src/server/cli_config.cpp`
- Modify: `src/parser/ast.hpp`
- Modify: `src/parser/parse_stmt.cpp`
- Modify: `src/execution/exec_context.hpp`
- Modify: `src/execution/pipeline.cpp`
- Modify: `src/execution/operators/nested_loop_join.cpp`
- Modify: `src/execution/expr/subquery_executor.cpp`
- Modify: `tests/unit/logging_cli_test.cpp`, `tests/unit/m2_parser_binder_test.cpp`

- [ ] **Step 1: Add timeout defaults to `DbConfig` & `cli_config.cpp`**
  - Add `statement_timeout_ms = 0` and `idle_in_transaction_timeout_ms = 0` to `DbConfig` (`src/common/config.hpp`).
  - Register `--statement-timeout-ms` (`ROCKSQL_STATEMENT_TIMEOUT_MS`, `CLI::Range(0ULL, kMaxPgTimeoutMs)`) and `--idle-in-transaction-timeout-ms` (`ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS`, `CLI::Range(0ULL, kMaxPgTimeoutMs)`) in `src/server/cli_config.cpp`.
  - Add CLI/env/range tests in `tests/unit/logging_cli_test.cpp`.

- [ ] **Step 2: Parse `SET [SESSION|LOCAL]`, `RESET`, `RESET ALL`, and `SHOW` in `src/parser/{ast.hpp,parse_stmt.cpp}`**
  - Add `StmtKind::SET_GUC`, `StmtKind::SHOW_GUC`, `ast::SetGucStmt`, `ast::ShowGucStmt`.
  - Extend `ParseVariableSetStmt` (`VAR_SET_VALUE`, `VAR_SET_DEFAULT`, `VAR_RESET`, `VAR_RESET_ALL`; keep `VAR_SET_MULTI` for `SET TRANSACTION` / `SET SESSION CHARACTERISTICS` and `SET LOCAL TRANSACTION` -> `0A000`).
  - Handle `PG_QUERY__NODE__NODE_VARIABLE_SHOW_STMT` -> `ast::ShowGucStmt`.
  - Update `tests/unit/m2_parser_binder_test.cpp` (move `"SET search_path TO public"` & `"RESET ALL"` out of the parse-time `0A000` list and add explicit `SetGucStmt` / `ShowGucStmt` parser assertions).
  - Note: in `Session::ExecuteStatement` (temporary until Task 3), handle `SET_GUC` / `SHOW_GUC` cleanly or check switch exhaustiveness so Task 2 compiles with zero warnings!

- [ ] **Step 3: Thread `SessionActivity*` & `SessionRegistry*` through `ExecContext` and add cooperative cancellation checks**
  - In `src/execution/exec_context.hpp`: add `SessionActivity* activity = nullptr;`, `SessionRegistry* session_registry = nullptr;`, and `[[nodiscard]] Status CheckCancelled() const noexcept;`.
  - In `src/execution/pipeline.cpp`:
    - Propagate `activity` and `session_registry` in `MakeEffectiveExecContext`.
    - Check `CheckCancelled()` in `PipelineExecutor::Execute()` (before each pipeline stage), `Pipeline::Execute()` (top of chunk-pull loop & before `Finalize`), and `Pipeline::PushThroughOperators()` (top of `HAVE_MORE_OUTPUT` loop).
  - In `src/execution/operators/nested_loop_join.cpp`: check `exec_ctx_->CheckCancelled()` per candidate batch round in `NestedLoopProbeOp::ExecuteSemiAnti` and `NestedLoopProbeSink::Consume`.
  - In `src/execution/expr/subquery_executor.cpp`: check `exec_ctx->CheckCancelled()` per outer row iteration.

- [ ] **Step 4: Build, test, and commit Task 2**
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(parser,execution): add timeout CLI flags, SET/SHOW/RESET AST, and cooperative pipeline cancellation`.

---

## Task 3: `Database::session_registry_`, Transactional `Session` GUCs & Timeouts, `pg_stat_activity`, and Session Functions

**Files:**
- Modify: `src/server/database.hpp`, `src/server/database.cpp`
- Modify: `src/server/session.hpp`, `src/server/session.cpp`, `src/server/session_extended.cpp`
- Modify: `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `src/function/pg_catalog_functions.cpp`
- Modify: `CMakeLists.txt` (add `tests/integration/session_timeouts_activity_test.cpp` to `rocksql_integration_tests`)
- Create: `tests/integration/session_timeouts_activity_test.cpp`

- [ ] **Step 1: Own `SessionRegistry` in `Database` and wire `Catalog`**
  - Declare `std::unique_ptr<SessionRegistry> session_registry_;` BEFORE `catalog_` on `Database`, expose `session_registry()`, call `catalog->SetSessionRegistry(session_registry.get())` in `Database::Open`.
  - Add `struct SessionInitInfo { uint32_t conn_id = 0; uint32_t secret_key = 0; std::string user = "rocksql"; std::string database = "rocksql"; std::string application_name; std::string client_addr; };` and `Database::CreateSession(SessionInitInfo init)` (keeping `CreateSession(uint32_t conn_id = 0)` overload for full backward compatibility).

- [ ] **Step 2: Implement `Session` activity registration, transactional GUCs, per-statement timeout, and embedded idle-in-txn enforcement (`session.{hpp,cpp}`, `session_extended.cpp`)**
  - Register `activity_` in `Session` constructor and unregister in `~Session()` (after aborting any active txn).
  - Maintain `reset_gucs_`, `GucFrame gucs_`, `txn_saved_gucs_`, `savepoint_gucs_` with full `BEGIN` / `SAVEPOINT` / `ROLLBACK TO` / `RELEASE` / `COMMIT [AND CHAIN]` / `ROLLBACK [AND CHAIN]` / `RESET ALL` semantics.
  - Handle `SET_GUC` / `SHOW_GUC` cleanly in both `IDLE` and `IN_TXN` (rejected with `25P02` in `FAILED_TXN`).
  - Switch `Catalog::AcquireSchema*Lock()` in `Session` (`ExecuteInIdleState`, `ExecuteDdl`, `ExecuteAnalyze`, `Parse`, `ExecutePortal`) to `TryAcquireSchema*Lock(activity_.get())`!
  - Use RAII `ScopedStatementActivity` per statement in `Session::Execute()` and around `Parse` / `ExecutePortal` in `session_extended.cpp`: sets `state = "active"`, `query = sql`, `BeginStatementExecution(gucs_.effective.statement_timeout_ms)` on entry; clears deadline, updates `pg_stat_activity` state (`"idle"`, `"idle in transaction"`, `"idle in transaction (aborted)"`) and `backend_xid`/`xact_start`, and refreshes `idle_in_txn_since_ns_` on exit.
  - Guard every `Session` public entry point with `CheckSessionAliveAndIdleTimeout()` (`IsTerminated()` -> abort + `57P01`; expired `idle_in_txn_timeout_ms` -> `OnIdleInTransactionTimeout()` + `25P03`).
  - Expose `OnIdleInTransactionTimeout()`, `AbortForTermination()`, `idle_in_txn_timeout_ms()`, and `activity()` for `PgConnection`.
  - Populate `ExecContext.activity` and `ExecContext.session_registry` in `ExecutePlanInTxn` / `ExecuteExplain`.

- [ ] **Step 3: Register live `pg_catalog.pg_stat_activity` & 4 `VOLATILE` session functions**
  - In `src/catalog/pg_catalog/live_tables.cpp`: register `pg_stat_activity` with the 13 PG columns backed by `catalog->session_registry()->Snapshot()`.
  - In `src/function/pg_catalog_functions.cpp`: register `VOLATILE` `pg_backend_pid()`, `pg_cancel_backend(pid)`, `pg_terminate_backend(pid)`, and zero-polling `pg_sleep(seconds)` (using `ctx->activity->SleepUntilInterruptible`).

- [ ] **Step 4: Add comprehensive embedded integration tests (`tests/integration/session_timeouts_activity_test.cpp`), build, test, and commit**
  - Test `SET` / `SET LOCAL` / `SHOW` / `RESET` / `RESET ALL` + savepoints + `DbConfig` & startup `reset_gucs_` + `0A000` read-only + `42704` unknown + `22023` invalid duration.
  - Test `statement_timeout` interrupting `pg_sleep`, CPU-bound multi-way cross-join, and DDL blocked on `schema_lock_` (`57014`), including `SET statement_timeout = '50ms'; SELECT pg_sleep(1);` and `IN_TXN -> FAILED_TXN` (`'E'`).
  - Test embedded `idle_in_transaction_session_timeout` (`25P03`) across Simple & Extended Query, releasing MVCC watermark & `schema_lock_`.
  - Test `pg_stat_activity` self/peer visibility, `pg_backend_pid()`, `pg_cancel_backend(pid)` (on `pg_sleep` & blocked DDL), and `pg_terminate_backend(pid)`.
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(server,catalog): add transactional timeout GUCs, pg_stat_activity, and session control functions`.

---

## Task 4: Wire Protocol `CancelRequest`, Random `BackendKeyData` Secret, and `PgConnection` Idle-in-Txn / Terminate Timer

**Files:**
- Modify: `src/server/pg_wire.hpp`, `src/server/pg_wire_async.hpp`, `src/server/pg_wire.cpp`
- Modify: `src/server/pg_connection.hpp`, `src/server/pg_connection.cpp`
- Modify: `src/server/pg_server.cpp`
- Modify: `tests/unit/asio_server_test.cpp` (and/or wire protocol unit tests)

- [ ] **Step 1: Upgrade `PgWire` & `wire_async` (`src/server/pg_wire.{hpp,cpp}`, `pg_wire_async.hpp`)**
  - Add `CancelRequestPacket`, `StartupOutcome = std::variant<StartupPacket, CancelRequestPacket>`, `ReadStartupOrCancel` (sync + async), `SendFatalErrorResponse` (sync + async), and optional `uint32_t secret_key = 0` on `SendStartupOk`.
  - Decode `CancelRequest` (`packet_len == 16u`, `code == kCancelRequestCode`, big-endian `target_pid` & `secret_key`).

- [ ] **Step 2: Upgrade `PgServer` (`src/server/pg_server.cpp`)**
  - Seed a `std::mt19937` on `io_thread_` from `std::random_device` to generate non-zero 32-bit `secret_key` per connection and pass it to `PgConnection::Serve`.
  - In `PgServer::Stop()`, call `db_->session_registry()->CancelAllForShutdown()` so running queries and blocked lock waiters exit immediately before `worker_pool_->join()`.

- [ ] **Step 3: Upgrade `PgConnection` (`src/server/pg_connection.{hpp,cpp}`)**
  - Call `wire_async::ReadStartupOrCancel(*stream)`:
    - If `CancelRequestPacket`: invoke `db->session_registry()->CancelBySecret(pid, secret_key)` and `co_return` silently (0 bytes written).
  - Create `Session` via `db->CreateSession(SessionInitInfo{backend_pid, secret_key, user, database, app_name, peer_addr})` and call `SendStartupOk(*stream, backend_pid, secret_key)`.
  - Attach `wake_timer` (`std::shared_ptr<asio::steady_timer>`) and register `on_terminate` callback posting `wake_timer->cancel()` onto the connection's `io_context` executor; clear callback via `ScopeExit` before `session_.reset()`.
  - Race `wire_async::ReadMessage(*stream_)` against `wake_timer->async_wait(kAsTuple)` via `asio::experimental::awaitable_operators::operator||`:
    - Handle `stop_requested` (`"shutdown"`), `IsTerminated()` (`FATAL 57P01`, no `ReadyForQuery`), and `idle_in_transaction_session_timeout` (`OnIdleInTransactionTimeout()` + `FATAL 25P03`, no `ReadyForQuery`).
  - After every `RunOnWorkerPool` call in `Handle(...)`: if `session_->activity()->IsTerminated()`, call `session_->AbortForTermination()`, emit `FATAL 57P01` (no `ReadyForQuery`), and return `false`.

- [ ] **Step 4: Add sandbox-safe unit tests (`tests/unit/asio_server_test.cpp`), build, test, and commit**
  - Test `PgWire::ReadStartupOrCancel` valid `CancelRequest`, malformed length rejection, `SendStartupOk` custom `secret_key`, `SendFatalErrorResponse` (`FATAL` severity).
  - Test socketpair `PgServer::ServeClientFdForTest` for `idle_in_transaction_session_timeout` emitting `FATAL 25P03` and closing the fd cleanly without `ReadyForQuery`, and `pg_terminate_backend(self)` emitting `FATAL 57P01` and closing cleanly!
  - Build (`cmake --build build`, 0 warnings) + `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed).
  - Commit (`BypassSandbox: true`): `feat(server): implement PG v3 CancelRequest, random BackendKeyData, and Asio idle-in-txn timer`.

---

## Task 5: SLT Suite, Live TCP E2E Suite (`psycopg` + `ruff`), and Full Regression Verification

**Files:**
- Create: `tests/sqllogictest/suites/session_timeouts_activity.test`
- Create: `tests/e2e/test_session_control.py`

- [ ] **Step 1: Add SLT suite `tests/sqllogictest/suites/session_timeouts_activity.test`**
  - Auto-discovered by `sqllogictest_suite` (zero C++ recompile!).
  - Cover `SET` / `SET LOCAL` / `SHOW` / `RESET` / `RESET ALL`, savepoint GUC rollback, `pg_backend_pid()`, `pg_stat_activity`, `statement_timeout` interrupting `pg_sleep(2)` (`57014`), and multi-connection `pg_stat_activity` inspection.

- [ ] **Step 2: Add live TCP E2E suite `tests/e2e/test_session_control.py`**
  - Test 1: Real PostgreSQL wire `CancelRequest` via `psycopg` `conn.cancel()` interrupting `SELECT pg_sleep(10)` -> `QueryCanceled` (`57014`), verifying connection remains healthy for subsequent queries (`SELECT 1`).
  - Test 2: Real wire `SET idle_in_transaction_session_timeout = '150ms'`, `BEGIN; SELECT * FROM t;` -> sleep 350ms -> verify server proactively terminates the connection with `25P03` AND releases `schema_lock_` so a second connection's `CREATE TABLE` succeeds immediately!
  - Test 3: Real wire `pg_cancel_backend(pid)` cancelling another connection's `pg_sleep(10)` (`57014`) and blocked DDL (`CREATE TABLE` waiting on `schema_lock_`)!
  - Test 4: Real wire `pg_terminate_backend(pid)` terminating both an active query and an idle TCP connection (`57P01`), freeing the idle connection's held transaction immediately!
  - Test 5: Real wire `pg_stat_activity` verifying `pid`, `usename`, `application_name` (from connection string `application_name=...`), `client_addr`, `state` (`active` / `idle in transaction` / `idle`), and `query` across concurrent connections.
  - Format & lint with `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`.

- [ ] **Step 3: Full Verification & Commit Task 5**
  - `cmake --build build` (`BypassSandbox: true`, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (sandboxed, 100% pass).
  - `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (`BypassSandbox: true`, 100% pass).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
  - Commit (`BypassSandbox: true`): `test(e2e,slt): add Phase 1.3 timeout, CancelRequest, and pg_stat_activity suites`.
