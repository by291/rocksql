# Phase 1.3 Design: Session/Transaction Timeouts, `CancelRequest`, and `pg_stat_activity`

**Date:** 2026-11-28  
**Status:** Draft (Builder-Checked — Pending User Approval)  
**Scope:** Add cooperative query cancellation and `statement_timeout` (including interruptible `Catalog::schema_lock_` waits), Asio-timer-enforced `idle_in_transaction_session_timeout`, PostgreSQL v3 wire `CancelRequest` with random `BackendKeyData` secret keys, full `SET [SESSION|LOCAL]` / `SHOW` / `RESET` / `RESET ALL` timeout & `application_name` GUCs with transactional rollback semantics and CLI/TOML defaults, live `pg_catalog.pg_stat_activity`, and `pg_backend_pid()`, `pg_cancel_backend(pid)`, `pg_terminate_backend(pid)`, `pg_sleep(seconds)` functions.

---

## 1. Intent & Why

RockSQL's transaction engine (MVCC + savepoints + `READ ONLY` + LSM `CompactionFilter` GC) currently lacks three operational safeguards required by production PostgreSQL-compatible databases:
1. **Runaway Query Protection (`statement_timeout` & `CancelRequest`)**: A slow query, accidental Cartesian join, or statement waiting on `Catalog::schema_lock_` runs/blocks indefinitely with no timeout ceiling and no way for `psql` (`Ctrl+C`) or `psycopg` (`conn.cancel()`) to interrupt it (`PgWire::ReadStartup` currently rejects `CancelRequest` with `0A000`, and `BackendKeyData` uses a deterministic XOR secret).
2. **Stuck-Transaction Protection (`idle_in_transaction_session_timeout`)**: A client that opens `BEGIN` and stalls holds both an active `Transaction` (pinning `OldestActiveReadTs()` and blocking MVCC GC) and a shared `Catalog::schema_lock_` (blocking concurrent DDL) indefinitely.
3. **Live Session Observability & Control (`pg_stat_activity`, `pg_backend_pid`, `pg_cancel_backend`, `pg_terminate_backend`)**: Operators and drivers cannot inspect active sessions, identify which PID holds an old transaction snapshot, or cancel/terminate misbehaving backends via SQL.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Acyclic Core Session Registry (`src/common/session_activity.{hpp,cpp}`)**:
  - Lives in `common/` so `execution/`, `catalog/`, `function/`, and `server/` share it cleanly with zero circular module dependencies.
  - Lock-free hot-path cancellation & deadline checks (`std::atomic<uint8_t> cancel_reason`, `std::atomic<int64_t> statement_deadline_ns`, `std::atomic<bool> query_active`, `std::atomic<bool> terminated`).
  - Thread-safe `SessionRegistry` owned by `Database` and exposed via non-owning pointer to `Catalog` (for `pg_stat_activity`) and `ExecContext` (for `pg_backend_pid`, `pg_cancel_backend`, `pg_terminate_backend`, `pg_sleep`, and operator cancellation checks).
- **Cooperative Query Cancellation, Interruptible `SharedGate` & Per-Statement `statement_timeout`**:
  - Zero syscalls on the hot path when `statement_timeout == 0` (only atomic loads; `steady_clock::now()` is invoked only when `statement_deadline_ns != 0`).
  - Checked in `SharedGate` contended lock waits (zero-polling event-driven `cv_.wait` / `cv_.wait_until(deadline)` with a `std::weak_ptr`-guarded cancel callback registered on `SessionActivity`, waking immediately on unlock, exact deadline, cancel, terminate, or `PgServer::Stop()` with 0% idle CPU), `PipelineExecutor::Execute`, `Pipeline::Execute`, `Pipeline::PushThroughOperators`, `NestedLoopProbeOp`/`NestedLoopProbeSink`, `SubqueryExecutor`, and zero-polling event-driven `pg_sleep(seconds)` (`SessionActivity::WaitForCancelOrUntil`).
  - **PostgreSQL-Exact Per-Statement Scope**: `statement_timeout` resets at the start of EACH individual SQL statement in `Session::Execute()` (so `SET statement_timeout = '50ms'; SELECT pg_sleep(1);` in one Simple Query string times out cleanly at 50ms) and wraps Extended Query `Parse` (when acquiring `schema_lock_`) and `ExecutePortal` execution.
  - Returns SQLSTATE `57014` (`QUERY_CANCELED`) on both user cancel (`"canceling statement due to user request"`) and timeout (`"canceling statement due to statement timeout"`), rolling back the failing statement and transitioning `IN_TXN -> FAILED_TXN` (`'E'`) when inside an explicit transaction block, or aborting cleanly in auto-commit `IDLE`.
- **`idle_in_transaction_session_timeout` (Wire + Embedded)**:
  - Over TCP (`PgConnection::Serve`), enforced proactively by racing `wire_async::ReadMessage(*stream_)` against a per-connection `asio::steady_timer` via `asio::experimental::awaitable_operators::operator||` whenever `txn_state != IDLE` and `idle_in_txn_timeout_ms > 0`.
  - When expired: aborts the active transaction (releasing `active_txn_` and `txn_schema_lock_` immediately), sends a `FATAL` `ErrorResponse` ('E') with SQLSTATE `25P03` (`idle_in_transaction_session_timeout`), and closes the TCP connection cleanly without emitting `ReadyForQuery`.
  - On embedded `Session`, enforced lazily at the start of every public operation (`Execute`, `Parse`, `Bind`, `Describe*`, `ExecutePortal`, `Close*`) with `idle_in_txn_since_ns_` refreshed at the end of every operation while `txn_state_ != IDLE` (matching wire per-message timer reset 1:1). Firing `25P03` aborts the active txn, marks the session terminated (`FATAL`-consistent), and returns `25P03`.
- **PostgreSQL v3 Wire `CancelRequest` & Random `BackendKeyData` Secret**:
  - `PgServer` generates a random non-zero 32-bit `secret_key` per TCP connection and sends it in `BackendKeyData` ('K').
  - `PgWire::ReadStartupOrCancel` / `wire_async::ReadStartupOrCancel` decodes `CancelRequest` (`len == 16`, `code == 80877102`, `[uint32 pid][uint32 secret_key]`).
  - On `CancelRequestPacket`, `PgConnection::Serve` calls `db->session_registry()->CancelBySecret(pid, secret_key)` and closes the cancel socket immediately with **zero bytes written** (exact PG v3 spec, enabling `psql` Ctrl+C and `psycopg` `conn.cancel()`).
- **Full PG-Style Timeout & Session GUCs (`SET [SESSION|LOCAL]` / `SHOW` / `RESET` / `RESET ALL` + CLI/TOML Defaults)**:
  - `DbConfig` + `cli_config.cpp`: add `--statement-timeout-ms` (`ROCKSQL_STATEMENT_TIMEOUT_MS`, default `0`) and `--idle-in-transaction-timeout-ms` (`ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS`, default `0`).
  - Parser parses generic `SET [SESSION|LOCAL] <name> = <val|DEFAULT>`, `RESET <name>`, `RESET ALL`, and `SHOW <name>` into `ast::SetGucStmt` / `ast::ShowGucStmt`.
  - Session enforces:
    - Writable GUCs: `statement_timeout`, `idle_in_transaction_session_timeout`, `application_name`.
    - Read-only `SHOW` parameters (`transaction_isolation`, `transaction_read_only`, `default_transaction_isolation`, `default_transaction_read_only`, `server_version`): `SHOW` returns live values; `SET`/`RESET` rejects with `0A000` (`FEATURE_NOT_SUPPORTED`).
    - Unknown GUC names: rejected in `Session` with SQLSTATE `42704` (`UNDEFINED_OBJECT`: `unrecognized configuration parameter "<name>"`).
  - Duration parsing (`ParsePgTimeoutMs`): bare integers (ms) and unit strings (`ms`, `s`, `min`, `h`, `d`, case-insensitive, optional whitespace), bounded to `[0, 2147483647]` ms (`INT32_MAX`); invalid values return SQLSTATE `22023` (`INVALID_PARAMETER_VALUE`).
  - Per-session `reset_gucs_` baseline initialized from `DbConfig` (timeouts) + `StartupPacket::parameters["application_name"]`. `SET ... = DEFAULT` and `RESET <param>` restore from `reset_gucs_`; `RESET ALL` restores all writable GUCs to `reset_gucs_` AND resets `session_default_txn_chars_` back to `{REPEATABLE_READ, READ_WRITE}` (transactionally rolled back on `ROLLBACK` / `ROLLBACK TO SAVEPOINT`).
- **Live `pg_catalog.pg_stat_activity` & Session Functions**:
  - Register `pg_stat_activity` in `VirtualCatalogRegistry` (`live_tables.cpp`) with 13 standard PG columns using RockSQL's PostgreSQL epoch (`2000-01-01 00:00:00 UTC`).
  - Register `VOLATILE` functions in `pg_catalog_functions.cpp`:
    - `pg_backend_pid() -> INT4`
    - `pg_cancel_backend(pid INT4) -> BOOLEAN`
    - `pg_terminate_backend(pid INT4) -> BOOLEAN`
    - `pg_sleep(seconds FLOAT8) -> TEXT` (returns `""` on normal completion, sleeps with zero polling on `SessionActivity::cancel_cv_` and wakes immediately on cancel/timeout/terminate).

### Non-Goals
- Separate `lock_timeout` GUC (deferrable; `statement_timeout` & `CancelRequest` already interrupt contended `schema_lock_` waits).
- `SET LOCAL TRANSACTION ...` (remains `0A000` per Phase 1.1; `SET LOCAL <guc>` applies to GUC parameters).
- `SHOW ALL` multi-row table output (deferred; `SHOW <param>` handles individual GUCs).
- Cancelling mid-flight inside a single RocksDB `CompactRange` (`VACUUM`) C++ call (Phase 1.3 checks before/after `VACUUM` and during all SQL pipelines, lock waits, and `pg_sleep`).
- Multi-role permission checks for `pg_cancel_backend` / `pg_terminate_backend` (single-role local database).

### Anti-Goals
- Do **not** acquire a mutex on every tuple/batch inside `Pipeline::Execute()` — cancellation checks MUST stay lock-free atomics.
- Do **not** hold `SessionRegistry::mu_` or `SessionActivity::mu` while invoking `on_terminate()` callbacks.
- Do **not** send any response bytes on a `CancelRequest` TCP connection.
- Do **not** emit `ReadyForQuery` ('Z') after a `FATAL` `ErrorResponse` ('E') (`25P03` / `57P01`).

---

## 3. Constraints

- C++20 with `-Wall -Wextra -Wpedantic`, zero compiler warnings across all targets.
- Preserve existing module DAG (`common` <- `storage` / `txn` / `catalog` / `execution` / `function` <- `server`), zero circular includes.
- Preserve existing `PgWire` synchronous test API (`PgWire::ReadStartup`, `PgWire::SendStartupOk`, `PgWire::SendErrorResponse`) with backward-compatible defaults.
- Preserve strict lock hierarchy: `Catalog::schema_lock_` -> `Catalog::cache_mu_` -> `{TxnManager::commit_mutex_, Catalog::seq_mu_}`; `SessionRegistry::mu_` and `SessionActivity::mu` are strict leaf locks.
- Keep all unit, integration, and SLT suites (`ctest -LE e2e`) 100% sandbox-safe (no TCP `bind()`). Live TCP E2E tests live in `tests/e2e/` (`ctest -L e2e`) and pass `ruff check` + `ruff format --check`.

---

## 4. Detailed Design

### 4.1 New SQLSTATE Codes (`src/common/status.hpp`)

Add 4 standard PostgreSQL SQLSTATE codes to `enum class SqlState` and `SqlStateCode()`:
- `INVALID_PARAMETER_VALUE` -> `"22023"` (`invalid_parameter_value`)
- `IDLE_IN_TRANSACTION_SESSION_TIMEOUT` -> `"25P03"` (`idle_in_transaction_session_timeout`)
- `QUERY_CANCELED` -> `"57014"` (`query_canceled`)
- `ADMIN_SHUTDOWN` -> `"57P01"` (`admin_shutdown`)

### 4.2 `SessionActivity`, `SessionRegistry` & Timeout Parsing (`src/common/session_activity.{hpp,cpp}`)

1. **PG Timestamp Helper (`CurrentPgTimestampUsecs()`)**:
   - Computes `std::chrono::system_clock::now()` in UTC microseconds minus `kPgUnixEpochOffsetUsecs` (`10957LL * 86'400LL * 1'000'000LL` = `946'684'800'000'000LL`), matching `src/common/value.cpp`'s `kPgUnixEpochDayOffset = 10957` (`2000-01-01 00:00:00 UTC`).
2. **`CancelReason` (`uint8_t`)**:
   - `NONE = 0`
   - `USER_CANCEL = 1` -> `SqlState::QUERY_CANCELED` (`57014`, `"canceling statement due to user request"`)
   - `STATEMENT_TIMEOUT = 2` -> `SqlState::QUERY_CANCELED` (`57014`, `"canceling statement due to statement timeout"`)
   - `TERMINATE = 3` -> `SqlState::ADMIN_SHUTDOWN` (`57P01`, `"terminating connection due to administrator command"`)
3. **`SessionActivity`** (owned via `std::shared_ptr<SessionActivity>` by `Session` and indexed by `SessionRegistry`):
   - **Immutable fields**:
     - `const uint32_t pid;`
     - `const uint32_t secret_key;` (`0` for embedded non-wire sessions; random non-zero 32-bit for TCP connections)
     - `const int64_t backend_start_pg_usecs;`
   - **Lock-free atomic hot-path cancellation fields**:
     - `std::atomic<uint8_t> cancel_reason{0};`
     - `std::atomic<int64_t> statement_deadline_ns{0};` (`0` = disabled)
     - `std::atomic<bool> query_active{false};`
     - `std::atomic<bool> terminated{false};`
     - `void BeginStatementExecution(uint64_t statement_timeout_ms) noexcept`:
       - If `terminated.load(std::memory_order_acquire)` is true, sets `cancel_reason = TERMINATE`; else resets `cancel_reason = NONE`.
       - Sets `statement_deadline_ns` to `0` if `statement_timeout_ms == 0`, else `NowSteadyNs() + saturated(statement_timeout_ms * 1'000'000)`.
       - Stores `query_active = true` (`memory_order_release`).
     - `void EndStatementExecution() noexcept`:
       - Stores `query_active = false` (`memory_order_release`), `statement_deadline_ns = 0` (`memory_order_release`), and resets `cancel_reason = NONE` when `!terminated`.
     - `[[nodiscard]] Status CheckCancelled() const noexcept`:
       - Loads `uint8_t r = cancel_reason.load(std::memory_order_acquire);`. If `r != 0`, returns corresponding `Status` (`57014` or `57P01`).
       - Loads `int64_t dl = statement_deadline_ns.load(std::memory_order_relaxed);`. If `dl != 0 && NowSteadyNs() >= dl`, returns `Status::Error(SqlState::QUERY_CANCELED, "canceling statement due to statement timeout")`.
       - Returns `Status::Ok()`.
     - `void RequestCancel() noexcept`:
       - If `query_active.load(std::memory_order_acquire)`: CAS `cancel_reason` from `NONE` to `USER_CANCEL` (never downgrades `TERMINATE`), then wakes `cancel_cv_.notify_all()` under `mu` and invokes any registered `wait_cancel_cb_` **outside `mu`**.
     - `void RequestTerminate()` / `void MarkTerminated() noexcept`:
       - Sets `terminated = true` (`release`) and `cancel_reason = TERMINATE` (`release`).
       - `RequestTerminate()` notifies `cancel_cv_.notify_all()` and copies `wait_cancel_cb_` and `on_terminate_` under `mu`, releases `mu`, and invokes both copies if non-empty.
     - `[[nodiscard]] Status SleepUntilInterruptible(std::chrono::steady_clock::time_point wake_at) const`:
       - Computes `target = min(wake_at, statement_deadline)` (if `statement_deadline != 0`), then performs a single zero-polling `cancel_cv_.wait_until(lk, target, pred)` returning immediately on cancel/terminate/timeout (`57014`/`57P01`) or `Status::Ok()` once `wake_at` is reached.
     - `void SetWaitCancelCallback(std::function<void()> cb)` / `void ClearWaitCancelCallback()` (used by `SharedGate` via RAII while waiting on contended locks; always invoked outside `mu`).
   - **Mutex-protected (`mutable std::mutex mu` + `mutable std::condition_variable cancel_cv_`) `pg_stat_activity` metadata & wakeup hooks**:
     - `user` (default `"rocksql"`), `database` (default `"rocksql"`), `application_name`, `client_addr` (empty -> `NULL` in `pg_stat_activity`), `state` (`"idle"` / `"active"` / `"idle in transaction"` / `"idle in transaction (aborted)"`), `query`, `xact_start_pg_usecs`, `query_start_pg_usecs`, `state_change_pg_usecs`, `backend_xid`, `wait_cancel_cb_`, `on_terminate_`.
4. **`SessionRegistry`** (owned by `Database` as `std::unique_ptr<SessionRegistry> session_registry_` declared BEFORE `catalog_` and `txn_manager_`, and wired via `Catalog::SetSessionRegistry(SessionRegistry*)` in `Database::Open`):
   - `AllocateEmbeddedPid() noexcept`: monotonic `uint32_t` starting at `1'000'000` for embedded `CreateSession(0)` callers (`PgServer` wire connections pass `backend_pid` starting at `1000`).
   - `Register(std::shared_ptr<SessionActivity>)` / `Unregister(uint32_t pid)`.
   - `CancelBySecret(uint32_t pid, uint32_t secret_key)` -> verifies `secret_key != 0 && activity->secret_key == secret_key`, calls `activity->RequestCancel()` outside `mu_`.
   - `CancelByPid(uint32_t pid)` -> calls `activity->RequestCancel()` outside `mu_`; returns `true` iff `pid` exists.
   - `TerminateByPid(uint32_t pid)` -> calls `activity->RequestTerminate()` outside `mu_`; returns `true` iff `pid` exists.
   - `CancelAllForShutdown()` -> snapshots all activities under `mu_` and calls `RequestTerminate()` on each outside `mu_` (used by `PgServer::Stop()` so long-running queries and blocked lock waiters unwind in milliseconds!).
   - `Snapshot()` -> snapshots all registered activities, sorted by `pid` ascending.
5. **Duration Parser & Formatter (`ParsePgTimeoutMs` / `FormatPgTimeoutMs`)**:
   - `ParsePgTimeoutMs(std::string_view raw) -> Result<uint64_t>`:
     - Trims ASCII whitespace; rejects empty or negative values with `22023`.
     - Parses unsigned integer + optional whitespace + optional unit (`""` / `"ms"` ×1, `"s"` ×1000, `"min"` ×60000, `"h"` ×3600000, `"d"` ×86400000, case-insensitive).
     - Checks multiplication overflow and caps at `kMaxPgTimeoutMs = 2147483647ULL` (`INT32_MAX`), returning `22023` (`INVALID_PARAMETER_VALUE`) on invalid syntax, unknown unit, or overflow.
   - `FormatPgTimeoutMs(uint64_t ms) -> std::string`:
     - `0` -> `"0"`, exact days -> `"<N>d"`, exact hours -> `"<N>h"`, exact minutes -> `"<N>min"`, exact seconds -> `"<N>s"`, else `"<N>ms"`.

### 4.3 Zero-Polling Interruptible `SharedGate` & `Catalog` Lock Acquisition (`src/common/shared_gate.hpp`, `src/catalog/catalog.{hpp,cpp}`)

- Refactor `SharedGate`'s internal synchronization state (`mu_`, `cv_`, counters) into `struct State` held via `std::shared_ptr<State> state_` so cancel wakeup callbacks capture `std::weak_ptr<State>` (guaranteeing zero dangling pointers even in standalone `SharedGate` tests!).
- Extend `SharedGate` (`src/common/shared_gate.hpp`) with zero-polling event-driven interruptible lock methods:
  - `[[nodiscard]] Status LockSharedInterruptible(SessionActivity* activity)`:
    - Fast path: if `activity == nullptr`, falls back to `lock_shared()` and returns `Status::Ok()`.
    - Registers an RAII cancel callback on `activity` (`[weak = std::weak_ptr<State>(state_)]() { if (auto s = weak.lock()) { std::lock_guard<std::mutex> g(s->mu); s->cv.notify_all(); } }`) **before** locking `state_->mu` (never nests `activity->mu` and `state_->mu`!).
    - Under `state_->mu`, loops until `(!writer_active && waiting_writers == 0)` OR `!activity->CheckCancelled().ok()`:
      - If `statement_deadline_ns == 0`: calls `cv.wait(lk, pred)` (**0% CPU, zero polling**).
      - If `statement_deadline_ns != 0`: calls `cv.wait_until(lk, deadline, pred)` (**wakes at exact deadline or immediately on unlock/cancel**).
    - Lost-wakeup proof: `RequestCancel()`/`RequestTerminate()` stores atomic `cancel_reason` BEFORE locking `state_->mu` + `cv.notify_all()`, while the waiter checks `CheckCancelled()` WHILE holding `state_->mu` before sleeping; therefore a lost wakeup is impossible.
  - `[[nodiscard]] Status LockExclusiveInterruptible(SessionActivity* activity)`:
    - Same zero-polling RAII callback pattern (`state_->mu` and `activity->mu` never nested).
    - Increments `waiting_writers` under `state_->mu`; if cancelled/timed out while waiting, decrements `waiting_writers`, releases `state_->mu`, calls `cv.notify_all()` (preventing reader starvation when a cancelled writer leaves!), and returns the cancellation `Status`.
- Add `Catalog::TryAcquireSchemaSharedLock(SessionActivity* activity)` -> `Result<std::shared_lock<SharedGate>>` (using `std::adopt_lock`) and `Catalog::TryAcquireSchemaExclusiveLock(SessionActivity* activity)` -> `Result<std::unique_lock<SharedGate>>` (using `std::adopt_lock`).
- Existing `AcquireSchemaSharedLock()` / `AcquireSchemaExclusiveLock()` remain unchanged for unit tests and internal callers without a session.
- `Session` uses the interruptible helpers in `ExecuteInIdleState`, `ExecuteDdl`, `ExecuteAnalyze`, `Parse`, and `ExecutePortal` so DDL and `IDLE` queries queued behind an open transaction wake instantaneously on `CancelRequest`, `pg_cancel_backend`, `pg_terminate_backend`, `PgServer::Stop()`, or at the exact `statement_timeout` deadline.

### 4.4 Timeout & Session GUCs (`DbConfig`, Parser AST, `Session`)

1. **`DbConfig` & CLI (`src/common/config.hpp`, `src/server/cli_config.cpp`)**:
   - Add `uint64_t statement_timeout_ms = 0;` (`--statement-timeout-ms`, `ROCKSQL_STATEMENT_TIMEOUT_MS`, `CLI::Range(0ULL, 2147483647ULL)`).
   - Add `uint64_t idle_in_transaction_timeout_ms = 0;` (`--idle-in-transaction-timeout-ms`, `ROCKSQL_IDLE_IN_TRANSACTION_TIMEOUT_MS`, `CLI::Range(0ULL, 2147483647ULL)`).
2. **Parser (`src/parser/ast.hpp`, `src/parser/parse_stmt.cpp`)**:
   - Add `ast::SetGucStmt` (`std::string name`, `bool is_local`, `bool is_default`, `bool is_reset`, `bool is_reset_all`, `std::string value_text`) and `ast::ShowGucStmt` (`std::string name`).
   - In `ParseVariableSetStmt`:
     - Preserve `VAR_SET_MULTI` (`SET TRANSACTION ...`, `SET SESSION CHARACTERISTICS ...`) and `SET LOCAL TRANSACTION` (`0A000`).
     - Parse `VAR_SET_VALUE`, `VAR_SET_DEFAULT`, `VAR_RESET`, `VAR_RESET_ALL` into `ast::SetGucStmt` (extracting single `A_Const` integer/float/string/boolean argument for `VAR_SET_VALUE`; rejecting multi-arg / non-literal expressions with `42601` / `0A000`).
   - In `ParseStatementNode`: handle `PG_QUERY__NODE__NODE_VARIABLE_SHOW_STMT` -> `ast::ShowGucStmt{ToLowerAscii(PbStr(stmt.name))}`.
   - Update `tests/unit/m2_parser_binder_test.cpp`: remove `"SET search_path TO public"` and `"RESET ALL"` from the parse-time `0A000` list (keep all unsupported transaction/2PC statements), and add assertions that `SET`/`SHOW`/`RESET` parse into `SetGucStmt`/`ShowGucStmt` and unknown GUCs return `42704` at execution time.
3. **Transactional GUC State on `Session` (`src/server/session.{hpp,cpp}`)**:
   - `struct SessionGucs { uint64_t statement_timeout_ms = 0; uint64_t idle_in_txn_timeout_ms = 0; std::string application_name; };`
   - `struct GucFrame { SessionGucs session; SessionGucs effective; };`
   - Immutable `SessionGucs reset_gucs_` initialized from `DbConfig` (`statement_timeout_ms`, `idle_in_transaction_timeout_ms`) + `StartupPacket::parameters["application_name"]`.
   - Maintain `GucFrame gucs_`, `std::optional<GucFrame> txn_saved_gucs_`, `std::vector<GucFrame> savepoint_gucs_` (parallel to `savepoint_session_chars_`):
     - In `IDLE`: `SET` / `RESET` mutates both `gucs_.session` and `gucs_.effective`; `SET LOCAL` returns `"SET"` without persisting; `RESET ALL` resets `gucs_` to `reset_gucs_` and `session_default_txn_chars_` to `{REPEATABLE_READ, READ_WRITE}`.
     - On `BEGIN` / `BeginChainedTxn`: save `txn_saved_gucs_ = gucs_` and clear `savepoint_gucs_`.
     - In `IN_TXN`: `SET` / `RESET` mutates both `gucs_.session` and `gucs_.effective`; `SET LOCAL` mutates ONLY `gucs_.effective`; `RESET ALL` resets `gucs_` and `session_default_txn_chars_` (restorable on `ROLLBACK` / `ROLLBACK TO SAVEPOINT`).
     - On `SAVEPOINT`: push `gucs_` onto `savepoint_gucs_`.
     - On `ROLLBACK TO SAVEPOINT`: restore `gucs_ = savepoint_gucs_[idx]`, shrink stack, sync `application_name` into `activity_`.
     - On `RELEASE SAVEPOINT`: shrink `savepoint_gucs_` keeping current `gucs_`.
     - On `COMMIT` / `COMMIT AND CHAIN`: `gucs_.effective = gucs_.session;` (persists `SET`, reverts `SET LOCAL`), sync `application_name` into `activity_`.
     - On `ROLLBACK` / failed `COMMIT` / `AbortAndResetExplicitTxn`: restore `gucs_ = *txn_saved_gucs_`, clear `txn_saved_gucs_` & `savepoint_gucs_`, sync `application_name` into `activity_`.
   - Read-only parameters (`server_version`, `transaction_isolation`, `transaction_read_only`, `default_transaction_isolation`, `default_transaction_read_only`): `SHOW` returns their live value (`command_tag = "SHOW"`, 1-column `TEXT`); `SET`/`RESET` rejects with `0A000`.
   - Unknown parameters: `SET`/`RESET`/`SHOW` reject with `42704` (`UNDEFINED_OBJECT`: `unrecognized configuration parameter "<name>"`).

### 4.5 Execution-Layer Cooperative Cancellation (`ExecContext`, `Pipeline`, Operators)

- Extend `ExecContext` (`src/execution/exec_context.hpp`):
  - Keep `params` first (`{&params}` aggregate initialization stays intact).
  - Add `const SessionActivity* activity = nullptr;` and `SessionRegistry* session_registry = nullptr;` plus `[[nodiscard]] Status CheckCancelled() const noexcept`.
- Propagate `activity` and `session_registry` inside `MakeEffectiveExecContext` (`src/execution/pipeline.cpp`).
- Check `exec_ctx_->CheckCancelled()` at:
  1. `PipelineExecutor::Execute()`: before each pipeline stage.
  2. `Pipeline::Execute()`: at the top of every `while (true)` source-chunk pull loop and before `sink_->Finalize()`.
  3. `Pipeline::PushThroughOperators()`: at the top of every `while (true)` `HAVE_MORE_OUTPUT` fan-out loop.
  4. `NestedLoopProbeOp::ExecuteSemiAnti` & `NestedLoopProbeSink::Consume` (`src/execution/operators/nested_loop_join.cpp`): once per `kStandardVectorSize` candidate batch.
  5. `SubqueryExecutor` (`src/execution/expr/subquery_executor.cpp`): once per outer row evaluation.
  6. `pg_sleep(seconds)` (`src/function/pg_catalog_functions.cpp`): calls `ctx->activity->SleepUntilInterruptible(wake_at)` (zero-polling `cancel_cv_.wait_until` against `min(wake_at, statement_deadline)`).
- **Per-Statement Timeout Lifecycle**:
  - Each statement in `Session::Execute()` (and `Parse` / `ExecutePortal` in Extended Query) uses a `ScopedStatementActivity` RAII guard that calls `activity_->BeginStatementExecution(gucs_.effective.statement_timeout_ms)` on entry and `activity_->EndStatementExecution()` + updates `pg_stat_activity` state + refreshes `idle_in_txn_since_ns_` on exit.
  - Because `SET statement_timeout = '50ms'` finishes before the next statement in `SET statement_timeout = '50ms'; SELECT pg_sleep(1);`, the second statement automatically picks up the new `50ms` timeout!

### 4.6 Wire Protocol `CancelRequest`, Random Secret Key & Idle-in-Txn Timer (`pg_wire.*`, `pg_connection.*`, `pg_server.*`)

1. **Wire Protocol (`src/server/pg_wire.hpp`, `src/server/pg_wire_async.hpp`, `src/server/pg_wire.cpp`)**:
   - Add `struct CancelRequestPacket { uint32_t backend_pid = 0; uint32_t secret_key = 0; };` and `using StartupOutcome = std::variant<StartupPacket, CancelRequestPacket>;`.
   - `PgWire::ReadStartupOrCancel(int fd)` and `wire_async::ReadStartupOrCancel(AsyncStream&)`:
     - When `code == kCancelRequestCode`: validate `packet_len == 16u` (else return `INTERNAL_ERROR`), read big-endian `target_pid` and `secret_key`, and return `CancelRequestPacket{target_pid, secret_key}`.
     - Existing `ReadStartup` stays intact for legacy callers/tests (or delegates cleanly).
   - Update `SendStartupOk(..., uint32_t backend_pid, uint32_t secret_key = 0)`:
     - Writes `secret_key` (falling back to `backend_pid ^ 0x524f434bU` only if legacy callers pass `0`) into `BackendKeyData` ('K').
   - Add `SendFatalErrorResponse` (sync + async) calling `BuildErrorResponsePacket(err, "FATAL")`.
2. **`PgServer` (`src/server/pg_server.cpp`)**:
   - Generate a random non-zero 32-bit `secret_key` per accepted TCP connection strictly on `io_thread_` (`std::mt19937` seeded from `std::random_device`).
   - On `PgServer::Stop()`, call `db_->session_registry()->CancelAllForShutdown()` so active queries and blocked `SharedGate` waiters in `worker_pool_` abort within milliseconds before `worker_pool_->join()`.
3. **`PgConnection` (`src/server/pg_connection.{hpp,cpp}`)**:
   - Step 1: Call `wire_async::ReadStartupOrCancel(*stream)`.
     - If `CancelRequestPacket`: call `db->session_registry()->CancelBySecret(cancel.backend_pid, cancel.secret_key)`, log at `info`, and **`co_return` immediately with zero bytes written**.
   - Step 2: Create `Session` via `db->CreateSession(SessionInitInfo{backend_pid, secret_key, startup.user, startup.database, app_name, peer_addr})` and send `SendStartupOk(*stream, backend_pid, secret_key)`.
   - Step 3: Create `auto wake_timer = std::make_shared<asio::steady_timer>(co_await asio::this_coro::executor);` and register `session_->activity()->SetTerminateCallback([exec, wake_timer]() { asio::post(exec, [wake_timer]() { wake_timer->cancel(); }); });`. Clear callback in `ScopeExit` before `session_.reset()`.
   - Step 4: Message loop:
     - Check `session_->activity()->IsTerminated()` before reading -> if true, abort active txn, send `FATAL 57P01`, break.
     - Compute `idle_timeout_ms = (session_->txn_state() != IDLE) ? session_->idle_in_txn_timeout_ms() : 0`.
     - Arm `wake_timer` (`expires_after(idle_timeout_ms)` if `> 0`, else `time_point::max()`) and race `wire_async::ReadMessage(*stream_)` against `wake_timer->async_wait(kAsTuple)` via `asio::experimental::awaitable_operators::operator||`:
       - Timer wins (index 1):
         - If `stop_requested`: break (`"shutdown"`).
         - If `session_->activity()->IsTerminated()`: abort active txn, send `FATAL 57P01`, set `disconnect_reason_ = "terminated"`, break.
         - If `idle_timeout_ms > 0` and `!timer_ec`: call `session_->OnIdleInTransactionTimeout()`, send `FATAL 25P03`, set `disconnect_reason_ = "idle_in_transaction_timeout"`, break.
       - `ReadMessage` wins (index 0): dispatch message normally.
     - After every `RunOnWorkerPool` call in `Handle(...)`: if `session_->activity()->IsTerminated()`, abort active txn, emit `FATAL 57P01` (NO `ReadyForQuery`), set `disconnect_reason_ = "terminated"`, and return `false`.
4. **Embedded `Session` Termination & Idle-in-Txn Semantics (`src/server/session.{hpp,cpp}`, `session_extended.cpp`)**:
   - Every public entry point (`Execute`, `Parse`, `Bind`, `DescribeStatement`, `DescribePortal`, `ExecutePortal`, `CloseStatement`, `ClosePortal`) checks `CheckSessionAliveAndIdleTimeout()` first:
     - If `activity_->IsTerminated()`: aborts any active explicit txn (`AbortAndResetExplicitTxn("terminated")`) and returns `57P01` (`ADMIN_SHUTDOWN`).
     - If `txn_state_ != IDLE && gucs_.effective.idle_in_txn_timeout_ms > 0 && idle_in_txn_since_ns_ != 0 && elapsed >= timeout`: calls `OnIdleInTransactionTimeout()` (aborts active txn, marks session terminated) and returns `25P03` (`IDLE_IN_TRANSACTION_SESSION_TIMEOUT`).
   - Every operation refreshes `idle_in_txn_since_ns_ = NowSteadyNs()` on exit when `txn_state_ != IDLE` (and clears to `0` when `txn_state_ == IDLE`).
   - Note: For embedded non-wire `Session` (single-threaded by contract), `pg_terminate_backend(pid)` interrupts an *active* query immediately via atomic `CheckCancelled()`, and an *idle* embedded `Session` observes `57P01` and unlocks on its next call or destruction. Over TCP (`PgConnection`), `pg_terminate_backend(pid)` wakes `wake_timer_` immediately so even an idle TCP client aborts its active txn, unlocks `schema_lock_`, receives `FATAL 57P01`, and disconnects proactively.

### 4.7 Live `pg_catalog.pg_stat_activity` & Session Functions

1. **`pg_catalog.pg_stat_activity` (`src/catalog/pg_catalog/live_tables.cpp`, `src/catalog/catalog.{hpp,cpp}`)**:
   - Wire `Catalog::SetSessionRegistry(SessionRegistry*)` in `Database::Open`.
   - Register `pg_stat_activity` in `RegisterLivePgCatalogTables` with 13 standard PG columns:
     1. `datid` (`INT8`, constant `16384`)
     2. `datname` (`TEXT`)
     3. `pid` (`INT4`)
     4. `usename` (`TEXT`)
     5. `application_name` (`TEXT`)
     6. `client_addr` (`TEXT`, `NULL` when empty)
     7. `backend_start` (`TIMESTAMP`)
     8. `xact_start` (`TIMESTAMP`, `NULL` when not in explicit txn)
     9. `query_start` (`TIMESTAMP`, `NULL` before first query)
     10. `state_change` (`TIMESTAMP`)
     11. `state` (`TEXT`: `"idle"`, `"active"`, `"idle in transaction"`, `"idle in transaction (aborted)"`)
     12. `backend_xid` (`INT8`, `NULL` when no active txn)
     13. `query` (`TEXT`)
2. **New `VOLATILE` Scalar Functions (`src/function/pg_catalog_functions.cpp`)**:
   - `pg_backend_pid() -> INT4` (`VOLATILE`): returns `static_cast<int32_t>(ctx->activity->pid)` (or `0` when absent).
   - `pg_cancel_backend(pid INT4) -> BOOLEAN` (`VOLATILE`): NULL -> NULL; calls `ctx->session_registry->CancelByPid(pid)`.
   - `pg_terminate_backend(pid INT4) -> BOOLEAN` (`VOLATILE`): NULL -> NULL; calls `ctx->session_registry->TerminateByPid(pid)`.
   - `pg_sleep(seconds FLOAT8) -> TEXT` (`VOLATILE`):
     - Accepts numeric arguments coerced to `FLOAT8`; NULL -> NULL; `seconds <= 0` or `NaN` -> returns `""` immediately; `+inf` -> `22023`.
     - Sleeps via `ctx->activity->SleepUntilInterruptible(wake_at)` (zero-polling `cancel_cv_.wait_until` against `min(wake_at, statement_deadline)`); returns `""` on normal completion or the cancellation `Status` (`57014` / `57P01`) immediately.

---

## 5. What Is Left to the Builder

- Exact helper class names for RAII statement activity guards inside `Session`.
- Exact placement of `ParsePgTimeoutMs` / `FormatPgTimeoutMs` (`src/common/session_activity.{hpp,cpp}` vs dedicated `common/` helper).
- Exact row counts for CPU-bound cross-join cancellation tests so they run cleanly in `< 200ms` when cancelled.

---

## 6. Verification Plan

1. **Unit Tests (`tests/unit/`)**:
   - `ParsePgTimeoutMs` & `FormatPgTimeoutMs` (`0`, bare ms, `ms`/`s`/`min`/`h`/`d`, whitespace, case-insensitivity, negative/overflow/unknown-unit `22023`).
   - `SessionActivity` & `SessionRegistry` (`CancelBySecret` matching/mismatched secret, idle cancel ignored, `CancelByPid`, `TerminateByPid` callback outside lock, `Snapshot` sorted by `pid`).
   - `SharedGate` interruptible lock tests (blocked exclusive writer and blocked shared reader aborting within `< 50ms` on timeout/cancel without starving remaining waiters).
   - `PgWire` `CancelRequest` decode (`len=16`, malformed len rejected) & `SendFatalErrorResponse` (`FATAL` severity).
   - `CliConfigTest`: `--statement-timeout-ms`, `--idle-in-transaction-timeout-ms`, env vars, out-of-range rejection.
2. **Integration Tests (`tests/integration/`)**:
   - `SET` / `SET LOCAL` / `SHOW` / `RESET` / `RESET ALL` transactional rollback, savepoint interaction, `DbConfig` + startup `reset_gucs_` baseline, read-only `0A000`, unknown `42704`.
   - `statement_timeout` interrupting `pg_sleep(5)`, CPU-bound cross-join, and DDL blocked on `schema_lock_` (`57014`), verifying `IN_TXN -> FAILED_TXN` (`'E'`), `IDLE` recovery, and intra-batch `SET statement_timeout = '50ms'; SELECT pg_sleep(1);`.
   - Embedded `idle_in_transaction_session_timeout` (`25P03`) across Simple & Extended Query, releasing MVCC watermark + `schema_lock_`.
   - `pg_stat_activity` + `pg_backend_pid()` + `pg_cancel_backend(pid)` + `pg_terminate_backend(pid)` across concurrent embedded sessions.
3. **SLT Suite (`tests/sqllogictest/suites/session_timeouts_activity.test`)**:
   - `SET`/`SET LOCAL`/`SHOW`/`RESET`/`RESET ALL`, `pg_backend_pid()`, `pg_stat_activity`, `statement_timeout` on `pg_sleep`.
4. **Live TCP E2E Tests (`tests/e2e/test_session_control.py`, linted with `ruff`)**:
   - Real PostgreSQL wire `CancelRequest` via `psycopg` `conn.cancel()` interrupting `SELECT pg_sleep(10)` -> `57014`, connection stays healthy for subsequent queries.
   - Real wire `idle_in_transaction_session_timeout = '150ms'`: open `BEGIN`, sleep 300ms -> server proactively sends `FATAL 25P03`, closes socket, and releases `schema_lock_` so a second connection's `CREATE TABLE` succeeds immediately.
   - Real wire `pg_terminate_backend(pid)` terminating both an active query and an idle TCP connection (`FATAL 57P01`).
   - Real wire `pg_stat_activity` showing concurrent connections (`pid`, `usename`, `application_name`, `client_addr`, `state`, `query`).
5. **Full Regression**:
   - `cmake --build build` (0 warnings under `-Wall -Wextra -Wpedantic`).
   - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% pass).
   - `ctest --test-dir build -L e2e --timeout 60 --output-on-failure` (100% pass).
   - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
