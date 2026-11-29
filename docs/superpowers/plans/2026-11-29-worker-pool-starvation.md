# Phase 3.2: Blocking-Aware Adaptive Worker Pool & Starvation Protection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `PgServer`'s fixed-size `asio::thread_pool` with a blocking-aware adaptive `WorkerPool` paired with a zero-dependency `ScopedBlockingWait` hook across all four long-wait engine sites (`LockManager`, `SharedGate`, `SsiManager::AcquireSafeSnapshot`, `SessionActivity::SleepUntilInterruptible`), eliminating worker-pool starvation deadlocks for both Simple and Extended Query protocols while enforcing a strict bounded OS-thread ceiling.

**Architecture:** Place a standalone, zero-dependency `thread_local` blocking-wait hook (`src/common/blocking_wait_scope.{hpp,cpp}`) below `common/`, `txn/`, and `server/` so the four blocking wait sites notify the enclosing worker pool without layer inversion and with zero overhead on uncontended or non-pool callers. Implement `WorkerPool` (`src/server/worker_pool.{hpp,cpp}`) with permanent `core_threads`, lazy compensation threads up to `max_threads` (auto `max(core * 8, 64)`), priority dequeue for `HIGH` (`IN_TXN`/`FAILED_TXN`) tasks, a lazily spawned `reserved_high_threads` lane (auto `max(2, core / 2)`) strictly isolated from `NORMAL` (`IDLE`) tasks, idle retirement with explicit joining (zero detached threads), and `asio::async_initiate` integration inside `PgConnection`.

**Tech Stack:** C++20, standalone Asio (`asio::awaitable`, `asio::async_initiate`), CLI11, spdlog, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), pytest + psycopg3 (`e2e_pytest`), ruff.

**Spec:** [2026-11-29-worker-pool-starvation-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-worker-pool-starvation-design.md)

## Global Constraints

- Work directly on `main`; do not switch branches.
- Compile with `-Wall -Wextra -Wpedantic` producing **0 warnings** across all targets.
- Code style: separate logical phases/blocks with clean blank lines and write detailed educational comments explaining *why* (layering, lock hierarchy, no-detached-thread reaping, uncontended fast-path avoidance, hard ceiling overload boundary).
- Strict layering: `src/common/blocking_wait_scope.{hpp,cpp}` depends ONLY on the C++ standard library (zero Asio, RocksDB, `txn/`, or `server/` includes).
- Strict global lock DAG: `{SharedGate::State::mu, LockManager::State::mu, SsiManager::State::mu, SessionActivity::mu_}` -> `WorkerPool::mu_` (STRICT LEAF); `WorkerPool::mu_` MUST NEVER invoke user tasks, engine locks, or `std::thread::join()`; `threads_mu_` MUST NEVER be nested with `mu_`, and `std::thread::join()` MUST NEVER be called inside `OnEnterBlocking` / `OnExitBlocking`.
- Zero detached threads: every core, compensation, and reserved thread MUST be explicitly joined via `ReapExitedThreads()` (from `Submit()`) or `Stop()`.
- Do NOT wrap `TxnManager::Commit` Group Commit waits with `ScopedBlockingWait`.
- Config defaults & CLI ranges verbatim from spec: `max_worker_threads = 0` (`--max-worker-threads`, `ROCKSQL_MAX_WORKER_THREADS`, range `[0, 4096]`, auto-resolves to `max(core_threads * 8, 64)` clamped `>= core_threads`); `reserved_high_threads = 0` auto-resolves to `max(2, core_threads / 2)`; `idle_shrink_timeout_ms = 30000`.
- Total live OS threads strictly capped at `max_threads + reserved_high_threads` (confirmed Option 1; no SQL/AST peeking).
- Keep `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` and `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` green, and keep `tests/e2e` clean under `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`.

## Review Focus

- **Uncontended fast-path zero hook overhead:** `SharedGate::lock_shared()` / `lock()`, `LockManager::Acquire()`, `SsiManager::AcquireSafeSnapshot()`, and `SessionActivity::SleepUntilInterruptible()` must NOT invoke `on_enter`/`on_exit` when acquiring uncontended locks or non-blocking sleeps (pinned in Task 1).
- **No `join()` or `mu_`-held `std::thread` spawn inside `OnEnterBlocking`:** `OnEnterBlocking` executes under engine wait mutexes and must only update counters under `mu_`, spawn outside `mu_` (rolling back slot on `std::system_error`), and defer joining exited threads strictly to `Submit()` and `Stop()` (pinned in Task 2).
- **Idle-retirement wakeup race:** A compensation or reserved thread waking from `wait_for` timeout must re-check `stopping_` and queue work under `mu_` before retiring, ensuring zero stranded tasks when retiring concurrently with `Submit()` (pinned in Task 2).
- **Exception safety inside worker tasks:** An uncaught exception thrown by a task must never leak `general_running_` / `reserved_running_` or terminate a worker thread; `RunOnWorkerPool` must propagate exceptions cleanly via `std::exception_ptr` (pinned in Task 2 & Task 3).
- **Graceful `PgServer::Stop()` with blocked workers:** `CancelAllForShutdown()` -> `InitiateShutdownOnIoThread()` -> `io_thread_.join()` -> `worker_pool_->Stop()` must unwind blocked workers cleanly without dangling `io_exec` posts or shutdown hangs (pinned in Task 3 & Task 4).

---

### Task 1: `BlockingWaitScope`, 4 Engine Wait-Site Instrumentations, and `--max-worker-threads` Config/CLI

**Files:**
- Create: `src/common/blocking_wait_scope.hpp`
- Create: `src/common/blocking_wait_scope.cpp`
- Modify: `src/common/shared_gate.hpp:60-76,140-185,263-277,433-447`
- Modify: `src/common/session_activity.cpp:348-362`
- Modify: `src/txn/lock_manager.cpp:604-617`
- Modify: `src/txn/ssi_manager.cpp:1040-1055`
- Modify: `src/common/config.hpp:50-60`
- Modify: `src/server/cli_config.cpp:80-115,195-210`
- Modify: `CMakeLists.txt:20-26`
- Test: `tests/unit/session_activity_test.cpp` (modify)
- Test: `tests/unit/logging_cli_test.cpp` (modify)

**Interfaces:**
- Consumes: C++ standard library only in `blocking_wait_scope.{hpp,cpp}`; existing `SharedGate`, `SessionActivity`, `LockManager`, `SsiManager`, `DbConfig`, `ParseServerConfig`.
- Produces:
  - `struct rocksql::BlockingWaitHooks { void (*on_enter)(void* ctx) noexcept = nullptr; void (*on_exit)(void* ctx) noexcept = nullptr; void* ctx = nullptr; };`
  - `class rocksql::ScopedBlockingWaitHooks` (RAII thread-local installer restoring prior hooks on exit)
  - `class rocksql::ScopedBlockingWait` (re-entrant RAII guard via `thread_local uint32_t` depth counter; zero-cost no-op when `on_enter == nullptr`)
  - `DbConfig::max_worker_threads = 0` + `--max-worker-threads` (`ROCKSQL_MAX_WORKER_THREADS`, range `[0, 4096]`, validated via `ValidateUnconsumedEnvVars`).

- [ ] **Step 1: Write failing unit tests in `tests/unit/session_activity_test.cpp` and `tests/unit/logging_cli_test.cpp`**
  - In `tests/unit/session_activity_test.cpp`, add:
    - `BlockingWaitScopeReentrantNestingAndNoOpWithoutHooks`: verifies no-op without installed hooks, balanced `0 -> 1` enter and `1 -> 0` exit across nested `ScopedBlockingWait` scopes, and nested `ScopedBlockingWaitHooks` restoration.
    - `EngineWaitSitesFireBlockingHooksOnlyWhenContended`: installs counting hooks on a test thread and verifies:
      1. Uncontended `SharedGate::lock_shared()`, `lock()`, `LockManager::Acquire()`, `SsiManager::AcquireSafeSnapshot()`, and zero-duration `SleepUntilInterruptible()` fire **0** enter/exit calls.
      2. Contended waits on `SharedGate` (`LockSharedInterruptible`, `LockExclusiveInterruptible`, `UpgradeSharedToExclusiveInterruptible`), `LockManager::Acquire`, `SsiManager::AcquireSafeSnapshot`, and `SessionActivity::SleepUntilInterruptible` each fire balanced `enter >= 1` and `exit == enter` calls!
  - In `tests/unit/logging_cli_test.cpp`:
    - Add `ROCKSQL_MAX_WORKER_THREADS` to `ScopedClearRocksqlEnv`.
    - Add CLI/env tests verifying default `max_worker_threads == 0`, `--max-worker-threads 128`, `ROCKSQL_MAX_WORKER_THREADS=64` fallback + CLI precedence, and out-of-range rejection (`4097` via CLI and env).

- [ ] **Step 2: Register `src/common/blocking_wait_scope.cpp` in `CMakeLists.txt` and verify compilation fails (RED)**
  - Run `cmake --build build --target rocksql_unit_tests` and confirm failure on missing `blocking_wait_scope.hpp` and `DbConfig::max_worker_threads`.

- [ ] **Step 3: Implement `blocking_wait_scope.{hpp,cpp}`, instrument the 4 engine wait sites, and add `--max-worker-threads` config/CLI**
  - Create `src/common/blocking_wait_scope.{hpp,cpp}` per Spec Section 4.1.
  - Wrap the sleeping `cv.wait` / `cv.wait_until` statements in `src/common/shared_gate.hpp` (guarding `lock_shared()` / `lock()` with pre-checks so uncontended acquires skip `ScopedBlockingWait`), `src/common/session_activity.cpp`, `src/txn/lock_manager.cpp`, and `src/txn/ssi_manager.cpp` per Spec Section 4.2.
  - Add `uint32_t max_worker_threads = 0;` to `src/common/config.hpp` and parse/validate `--max-worker-threads` / `ROCKSQL_MAX_WORKER_THREADS` in `src/server/cli_config.cpp`.

- [ ] **Step 4: Build and run targeted unit tests**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -R "SessionActivityTest|SharedGateInterruptibleTest|LoggingCliTest|LockManagerTest|SsiManagerTest" --timeout 30 --output-on-failure` (100% PASS).

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/common/blocking_wait_scope.hpp src/common/blocking_wait_scope.cpp src/common/shared_gate.hpp src/common/session_activity.cpp src/txn/lock_manager.cpp src/txn/ssi_manager.cpp src/common/config.hpp src/server/cli_config.cpp tests/unit/session_activity_test.cpp tests/unit/logging_cli_test.cpp`
  - `git commit -m "feat(common): add ScopedBlockingWait hooks, wait-site instrumentation, and max_worker_threads config"`

---

### Task 2: Blocking-Aware Adaptive `WorkerPool` (`src/server/worker_pool.{hpp,cpp}`) & Unit Tests

**Files:**
- Create: `src/server/worker_pool.hpp`
- Create: `src/server/worker_pool.cpp`
- Modify: `CMakeLists.txt:88-97,165-173`
- Test: `tests/unit/worker_pool_test.cpp` (create)

**Interfaces:**
- Consumes: `rocksql::BlockingWaitHooks`, `rocksql::ScopedBlockingWaitHooks`, `rocksql::ScopedBlockingWait` from `src/common/blocking_wait_scope.hpp`.
- Produces:
  - `struct rocksql::WorkerPoolConfig { uint32_t core_threads = 0; uint32_t max_threads = 0; uint32_t reserved_high_threads = 0; uint64_t idle_shrink_timeout_ms = 30000; };`
  - `struct rocksql::WorkerPoolStats` with fields `core_threads`, `max_threads`, `reserved_high_threads`, `current_threads`, `active_running_threads`, `blocked_threads`, `peak_threads`, `normal_dispatches`, `high_dispatches`, `compensation_spawns`, `reserved_spawns`, `idle_retirements`.
  - `class rocksql::WorkerPool` with `enum class Priority { NORMAL, HIGH }`, `Submit(Priority, std::function<void()>)`, `Stop()`, `core_threads()`, `max_threads()`, `reserved_high_threads()`, `GetStats()`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/worker_pool_test.cpp` and register in `CMakeLists.txt`**
  - Add `src/server/worker_pool.cpp` to `rocksql_core` and `tests/unit/worker_pool_test.cpp` to `rocksql_unit_tests` in `CMakeLists.txt`.
  - Write all 6 tests in `tests/unit/worker_pool_test.cpp`:
    - `CompensationThreadUnblocksHolderWhenAllCoreThreadsBlocked`: `core_threads = 2, max_threads = 6`; block both core threads inside `ScopedBlockingWait` on a shared latch; verify `blocked_threads == 2`, submit Task 3 releasing the latch, verify Task 3 runs immediately on a compensation thread (`compensation_spawns >= 1`, `peak_threads >= 3`) and all 3 finish cleanly.
    - `NestedScopedBlockingWaitIsReentrantAndNoOpOutsidePool`: inside a pool worker, nest `ScopedBlockingWait` twice and assert `GetStats().blocked_threads == 1` (never 2); exit inner scope -> still `1`; exit outer -> `0`; verify outside pool is no-op.
    - `HighPriorityReservedLaneSurvivesFullNormalSaturation`: `core_threads = 2, max_threads = 2, reserved_high_threads = 2`; block both general threads with `NORMAL` tasks + submit 4 more `NORMAL` tasks (verifying total live threads stays `2` while only `NORMAL` tasks exist); submit a `HIGH` task releasing the latch; verify `HIGH` executes immediately on the reserved lane (`reserved_spawns >= 1`, `high_dispatches >= 1`, `peak_threads <= 4`) and all 6 `NORMAL` tasks drain to completion.
    - `IdleCompensationAndReservedThreadsShrinkBackToCore`: `core_threads = 2, max_threads = 6, reserved_high_threads = 2, idle_shrink_timeout_ms = 50`; spike both compensation and reserved threads, release them, wait deterministically (bounded poll loop) until `current_threads == 2` and `idle_retirements >= 2`, then submit fresh `NORMAL` + `HIGH` tasks and verify they succeed cleanly.
    - `StopDrainsQueuedWorkAndJoinsAllThreads`: `core_threads = 2, max_threads = 4`; submit 32 mixed `NORMAL`/`HIGH` tasks and immediately call `Stop()`; verify all 32 executed, subsequent `Submit()` returns `false`, and calling `Stop()` a second time is idempotent.
    - `ExceptionInsideTaskDoesNotLeakWorkerOrSlot`: throw `std::runtime_error` inside tasks on both `NORMAL` and `HIGH` lanes; verify `active_running_threads` returns to `0`, no thread crashes, and subsequent tasks complete normally.

- [ ] **Step 2: Verify compilation fails before implementation (RED)**
  - Run `cmake --build build --target rocksql_unit_tests` and confirm missing `worker_pool.hpp`.

- [ ] **Step 3: Implement `src/server/worker_pool.{hpp,cpp}` per Spec Section 3 & Section 4.3**
  - Enforce strict leaf `mu_` (never holding `mu_` across `std::thread` construction, `threads_mu_`, user callbacks, or `join()`).
  - Never call `join()` inside `OnEnterBlocking` / `OnExitBlocking`; join retired worker handles strictly in `ReapExitedThreads()` (called from `Submit()` and `Stop()`).
  - Roll back reserved slot counters under `mu_` if `std::thread` construction throws `std::system_error`.
  - Keep `general_cv_` / `reserved_cv_` notifications outside `mu_` (or ensure zero lost wakeups on idle retirement by checking `stopping_` and queue emptiness under `mu_` before retiring).
  - Enforce hard ceiling `max_threads_ + reserved_high_threads_` (Option 1).

- [ ] **Step 4: Build and run tests**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -R "WorkerPoolTest" --timeout 30 --output-on-failure` (100% PASS).

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/server/worker_pool.hpp src/server/worker_pool.cpp tests/unit/worker_pool_test.cpp`
  - `git commit -m "feat(server): add blocking-aware adaptive WorkerPool with reserved high-priority lane"`

---

### Task 3: `PgServer`, `PgConnection`, and `main.cpp` Integration + Server Unit Tests

**Files:**
- Modify: `src/server/pg_server.hpp:34-70`
- Modify: `src/server/pg_server.cpp:15-524`
- Modify: `src/server/pg_connection.hpp:17-90`
- Modify: `src/server/pg_connection.cpp:16-590`
- Modify: `src/main.cpp:85-103`
- Test: `tests/unit/asio_server_test.cpp` (modify)

**Interfaces:**
- Consumes: `rocksql::WorkerPool`, `rocksql::WorkerPoolConfig`, `rocksql::WorkerPoolStats` from Task 2; `DbConfig::max_worker_threads` from Task 1.
- Produces:
  - `PgServer(Database* db, std::string host, uint16_t port, uint32_t worker_threads = 0, uint32_t max_connections = 1024, uint32_t max_worker_threads = 0);`
  - `uint32_t PgServer::max_worker_threads() const noexcept;`
  - `WorkerPoolStats PgServer::GetWorkerPoolStats() const noexcept;`
  - `PgConnection::Serve(..., WorkerPool& worker_pool, ...)` routing `IN_TXN`/`FAILED_TXN` operations as `WorkerPool::Priority::HIGH` and `IDLE` as `WorkerPool::Priority::NORMAL` across all 6 `RunOnWorkerPool` call sites.

- [ ] **Step 1: Add failing tests to `tests/unit/asio_server_test.cpp`**
  - `PgServerMaxWorkerThreadsAndStatsDefaults`: verifies `PgServer` constructor default & custom `max_worker_threads()` resolution (`0` -> `max(worker_threads * 8, 64)`, custom `< worker_threads` clamped to `worker_threads`) and zeroed `GetWorkerPoolStats()` before `Start()`.
  - `SocketPairConcurrentConnectionsWithSmallPoolSurviveLockStarvation`: runs multiple `PgConnection::Serve` coroutines sharing ONE small `WorkerPool` (`core_threads = 2, max_threads = 2, reserved_high_threads = 2`) over `socketpair()` FDs inside a single `asio::io_context` (no TCP bind, 100% sandbox-safe!):
    - Conn 1 opens `BEGIN; SELECT * FROM t WHERE id = 1 FOR UPDATE;`
    - Conns 2 & 3 (`IDLE`, matching `max_threads = 2`) send `UPDATE t SET v = v + 1 WHERE id = 1;` and block on `LockManager` (verified via `GetStats().blocked_threads == 2` / `pg_locks`)
    - Conn 1 sends mid-transaction `UPDATE t SET v = 10 WHERE id = 1;` and `COMMIT;` (both Simple Query and Extended Query) -> completes immediately via `HIGH` reserved lane (`high_dispatches >= 2`, `reserved_spawns >= 1`) and unblocks Conns 2 & 3 to exact final value `12`!

- [ ] **Step 2: Verify compilation fails before implementation (RED)**
  - Run `cmake --build build --target rocksql_unit_tests` and confirm failure on `PgServer` 6-arg constructor, `max_worker_threads()`, `GetWorkerPoolStats()`, and `PgConnection::Serve(..., WorkerPool&, ...)`.

- [ ] **Step 3: Wire `WorkerPool` into `PgServer`, `PgConnection`, and `main.cpp`**
  - Replace `asio::thread_pool` with `WorkerPool` in `src/server/pg_server.{hpp,cpp}` (including `ServeClientFdForTest`) and expose `max_worker_threads()` + `GetWorkerPoolStats()`.
  - Replace `asio::thread_pool&` with `WorkerPool&` in `src/server/pg_connection.{hpp,cpp}`, implement `RunOnWorkerPool` via `asio::async_initiate` + `asio::post(io_exec, ...)` with `std::exception_ptr` + `std::optional<Ret>`, add `CurrentTaskPriority()`, and route all 6 message handlers (`SimpleQueryMsg`, `ParseMsg`, `BindMsg`, `DescribeMsg`, `ExecuteMsg`, `CloseMsg`) through it.
  - Pass `config.max_worker_threads` from `src/main.cpp` into `PgServer` and log `max_worker_threads={}` in `server_started` and `pg_server_listening`.

- [ ] **Step 4: Build and run full non-E2E test suite**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% PASS across all unit + integration + SLT tests).

- [ ] **Step 5: Commit**
  - `git add src/server/pg_server.hpp src/server/pg_server.cpp src/server/pg_connection.hpp src/server/pg_connection.cpp src/main.cpp tests/unit/asio_server_test.cpp`
  - `git commit -m "feat(server): wire adaptive WorkerPool and IN_TXN priority routing into PgServer and PgConnection"`

---

### Task 4: Live TCP E2E Starvation Protection Tests (`tests/e2e/test_worker_starvation.py`)

**Files:**
- Create: `tests/e2e/test_worker_starvation.py`

**Interfaces:**
- Consumes: `rocksql-server` CLI flags `--worker-threads` and `--max-worker-threads`, `tests/e2e/conftest.py` (`server_factory`), `psycopg` v3 Simple & Extended Query execution.
- Produces: Live TCP E2E suite proving end-to-end worker-pool starvation immunity across all 4 engine wait sites and full `max_worker_threads` saturation.

- [ ] **Step 1: Write `tests/e2e/test_worker_starvation.py`**
  - `test_row_lock_starvation_holder_update_and_commit_succeed`:
    - Launch `rocksql-server` with `--worker-threads 2 --max-worker-threads 6`.
    - Test BOTH Simple Query and Extended Query (`prepare=True` / parameterized `%t` queries):
      - Conn 1 starts `BEGIN`, runs `SELECT v FROM items WHERE id = 1 FOR UPDATE`.
      - Launch 4 concurrent worker threads (`> worker_threads = 2`) running `UPDATE items SET v = v + 1 WHERE id = 1` and wait deterministically (polling `pg_locks` with `granted = false` count == 4 on a separate observer connection — which itself proves compensation threads already freed compute slots!).
      - Conn 1 executes mid-transaction `UPDATE items SET v = v + 100 WHERE id = 1` AND `COMMIT`.
      - Join all 4 waiters within a tight timeout and verify final value == `104` (exact, zero lost updates).
  - `test_max_worker_threads_saturated_holder_progresses_via_reserved_lane`:
    - Launch `rocksql-server` with `--worker-threads 2 --max-worker-threads 2` (hard general cap = 2!).
    - Conn 1 starts `BEGIN`, runs `SELECT v FROM items WHERE id = 1 FOR UPDATE`.
    - Launch 4 concurrent `IDLE` (autocommit) connections running `UPDATE items SET v = v + 1 WHERE id = 1` (2 block occupying ALL `max_worker_threads = 2` general slots, 2 queue behind them).
    - Wait deterministically until 2 ungranted row locks appear in `pg_locks` (checking via Conn 1 itself since Conn 1 is `IN_TXN` and runs on the reserved `HIGH` lane!).
    - Conn 1 executes mid-transaction `UPDATE items SET v = v + 50 WHERE id = 1` and `COMMIT`, unblocking all 4 `IDLE` connections cleanly; verify final value == `54` and server shuts down cleanly on `SIGTERM`.
  - `test_pg_sleep_and_schema_lock_and_deferrable_starvation_protection`:
    - Launch `rocksql-server` with `--worker-threads 2 --max-worker-threads 8`.
    - Sub-case A (`pg_sleep`): launch 2 connections running `SELECT pg_sleep(10)` (occupying both core threads); wait until both appear active in `pg_stat_activity` from a 3rd admin connection (proving compensation threads serve admin reads immediately!), then call `SELECT pg_terminate_backend(pid)` on both sleeping connections and verify both unwind promptly with `57P01`.
    - Sub-case B (`SharedGate` DDL starvation): Conn 1 opens `BEGIN; SELECT * FROM items;` (holding shared `schema_lock_`); Conn 2 & Conn 3 block on `CREATE TABLE ddl_waiter_1 (id INT PRIMARY KEY)` / `CREATE TABLE ddl_waiter_2 (id INT PRIMARY KEY)` (blocking all 2 core threads on `SharedGate` exclusive wait!); verify Conn 1 runs another `SELECT` + `COMMIT` immediately, unblocking both DDL statements cleanly.
    - Sub-case C (`SERIALIZABLE READ ONLY DEFERRABLE` safe-snapshot starvation): Conn 1 opens `BEGIN ISOLATION LEVEL SERIALIZABLE; UPDATE items SET v = v + 1 WHERE id = 1;` (holding active RW `SERIALIZABLE` txn); Conn 2 & Conn 3 block on `BEGIN ISOLATION LEVEL SERIALIZABLE READ ONLY DEFERRABLE; SELECT v FROM items WHERE id = 1;` (blocking all 2 core threads inside `SsiManager::AcquireSafeSnapshot`); verify Conn 1's `COMMIT` completes immediately and unblocks both `DEFERRABLE` readers cleanly!

- [ ] **Step 2: Build, lint, and verify all three test tiers**
  - `cmake --build build` (0 warnings).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (clean).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (100% PASS).
  - `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` (100% PASS).

- [ ] **Step 3: Commit**
  - `git add tests/e2e/test_worker_starvation.py`
  - `git commit -m "test(e2e): add live TCP worker-pool starvation protection tests"`
