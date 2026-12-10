# RockSQL Wire Multi-Reactor, Hot-Path Optimization, UDS & Benchmarks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate RockSQL's single-reactor network bottleneck by upgrading `PgServer` to a Multi-Reactor (`N` `io_context` threads) + Unix Domain Socket architecture, removing `parallel_group` and hot-path allocations/locks in `PgConnection`, changing the default port from `15432` to `7654`, and expanding Layer 3 Wire benchmarks plus native `bench.py profile wire`.

**Architecture:** Reactor 0 runs both TCP and optional POSIX `AF_UNIX` (`<dir>/.s.PGSQL.<bound_port>`) accept loops, accepting sockets directly onto round-robin target `ReactorShard` `io_context` instances (`alignas(128)`, zero cross-reactor `kqueue` contention, per-shard `WireIoCounters` and lock-free `InflightWireTaskTracker`). Each connection executes strictly on its assigned reactor thread with a direct `ReadMessage` loop + lazy per-connection `steady_timer` (zero `parallel_group`), offloading SQL work onto `Database`'s single shared `CooperativeScheduler` via single-allocation `RunOnScheduler`.

**Tech Stack:** C++20, standalone Asio (`asio::awaitable`, `asio::ip::tcp`, `asio::local::stream_protocol`), CLI11, spdlog, GoogleTest, Python 3 stdlib (`benchmarks/`), `pgbench`, `psycopg3`, pytest, ruff.

**Spec:** [2026-12-10-wire-multi-reactor-uds-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-12-10-wire-multi-reactor-uds-design.md)

## Global Constraints

- **15-library acyclic CMake DAG:** `python3 scripts/check_layer_deps.py` must pass with 0 SCCs.
- **Public header isolation:** Zero `<asio/...>` includes in `src/server/wire/pg_server.hpp`, `src/server/wire/pg_wire.hpp`, or `src/common/config.hpp`.
- **Single SQL thread pool:** `PgServer` reactor threads handle non-blocking I/O and wire framing only; all SQL/RocksDB/catalog `Session` work remains offloaded to `Database`'s unified `CooperativeScheduler`.
- **Codebase style & safety bans:** Banner file headers, logical blank lines, detailed comments, zero `thread_local` outside the 5-file allowlist, zero `dynamic_cast`, zero `-Wall -Wextra -Wpedantic` warnings, ASan/UBSan and TSan clean.
- **Python benchmark tooling:** Strictly Python 3 stdlib only under `benchmarks/` (except `streaming_bench.py`'s `psycopg`), passing `ruff check` and `ruff format --check`.
- **Commit discipline:** Granular logical conventional commits per task; never lump unrelated changes, never use vague `phase` commit messages, never push to `origin` unless explicitly instructed.

## Review Focus

1. **Shrinking `idle_in_transaction_session_timeout` after a longer lazy timer is already armed:** Setting `50ms` after a `300s` default must re-arm earlier (`desired < armed_deadline`) instead of waiting 300s (pinned in Task 2).
2. **UDS collision & non-socket safety:** Live listening socket fails with `address_in_use` without unlinking; existing regular file fails without unlinking; only dead (`ECONNREFUSED`) socket is unlinked and rebound (pinned in Task 4).
3. **Late accepted sockets racing `PgServer::Stop()` across Reactor 0 → Shard `k` handoff:** Must close cleanly, release `active_connections_`, release every shard's `work_guard_`, and drain under TSan without hangs or UAF (pinned in Task 3 & Task 7).
4. **macOS 104-byte `sun_path` overflow & `Start()` rollback:** Overlong `--unix-socket-dir` fails `Start()` cleanly, closes the already-bound TCP acceptor, leaves `is_running() == false`, and leaves no dangling files (pinned in Task 4).
5. **macOS `sample` worker-thread misclassification in `bench.py profile wire`:** Worker threads calling `asio::post(io_exec)` contain `asio::io_context` in deep frames; thread role classification must inspect root/entry frames (`PgServer` / `asio::detail::scheduler::run` vs `CooperativeScheduler`), not substring search across the whole call tree (pinned in Task 6).

---

### Task 1: Default Port `7654` and Wire Config / CLI Flags (`--io-threads`, `--unix-socket-dir`)

**Files:**
- Modify: `src/common/config.hpp`
- Modify: `src/server/cli_config.cpp`
- Modify: `tests/unit/common_test.cpp`
- Modify: `tests/unit/logging_cli_test.cpp`
- Modify: `tests/e2e/conftest.py` (docstring comment)
- Modify: `docs/operations-and-observability.md`
- Modify: `README.md`

**Interfaces:**
- Produces in `src/common/config.hpp`:
  - `inline constexpr uint32_t kMaxIoThreads = 64;`
  - `DbConfig::port = 7654;`
  - `DbConfig::io_threads = 0;`
  - `DbConfig::unix_socket_dir{};`
- Produces in `src/server/cli_config.cpp`:
  - CLI `--io-threads` / env `ROCKSQL_IO_THREADS` (`CLI::Range(0u, kMaxIoThreads)`, default `0`)
  - CLI `--unix-socket-dir` / env `ROCKSQL_UNIX_SOCKET_DIR` (CLI default `"/tmp"`, empty `""` disables UDS)

- [ ] **Step 1: Write failing unit tests in `tests/unit/common_test.cpp` and `tests/unit/logging_cli_test.cpp`**

Update existing default-port assertions from `15432` to `7654`, and add:
- In `tests/unit/common_test.cpp`: verify `DbConfig{}` defaults (`cfg.port == 7654`, `cfg.io_threads == 0`, `cfg.unix_socket_dir.empty()`).
- In `tests/unit/logging_cli_test.cpp`:
  - `ParseServerConfig` default test: assert `cfg.port == 7654`, `cfg.io_threads == 0`, `cfg.unix_socket_dir == "/tmp"`.
  - CLI & env parsing test `WireIoThreadsAndUnixSocketDirParsing`:
    - `--io-threads 4 --unix-socket-dir /var/run/rsql` sets `cfg.io_threads == 4` and `cfg.unix_socket_dir == "/var/run/rsql"`.
    - `--unix-socket-dir ""` sets `cfg.unix_socket_dir.empty()`.
    - `--io-threads 65` fails with `CliParseStatus::ERROR`.
    - `ROCKSQL_IO_THREADS=999` fails via `ValidateUnconsumedEnvVars` with `CliParseStatus::ERROR`.
    - `ROCKSQL_UNIX_SOCKET_DIR=""` disables UDS (`cfg.unix_socket_dir.empty()`).

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target common_test logging_cli_test -j && ctest --test-dir build -R "^(CommonTest|LoggingCliTest)\." --output-on-failure`
Expected: FAIL (compile error on missing `io_threads`/`unix_socket_dir` and assertion failure `15432 != 7654`).

- [ ] **Step 3: Implement config fields and CLI options**

- In `src/common/config.hpp`:
  - Add `inline constexpr uint32_t kMaxIoThreads = 64;`
  - Change `DbConfig::port` default from `15432` to `7654` and update its comment.
  - Add `uint32_t io_threads = 0;` and `std::string unix_socket_dir{};` with clear doc comments.
- In `src/server/cli_config.cpp`:
  - Set `cfg.unix_socket_dir = "/tmp";` in the standalone CLI defaults block (lines ~116–122).
  - Register `--io-threads` (`ROCKSQL_IO_THREADS`, `CLI::Range(uint32_t{0}, kMaxIoThreads)`) and `--unix-socket-dir` (`ROCKSQL_UNIX_SOCKET_DIR`).
  - Include `opt_io_threads` in `ValidateUnconsumedEnvVars(...)`.
  - Note: verify how `CLI11` handles `ROCKSQL_UNIX_SOCKET_DIR=""` — because empty env strings may be skipped by `CLI11::_process_env()`, check `const char* uds_env = std::getenv("ROCKSQL_UNIX_SOCKET_DIR");` when `opt_unix_socket_dir->count() == 0` so `ROCKSQL_UNIX_SOCKET_DIR=""` explicitly clears `cfg.unix_socket_dir`.
- Update port `15432` → `7654` and document `--io-threads` & `--unix-socket-dir` in `docs/operations-and-observability.md`, `README.md`, and the docstring comment in `tests/e2e/conftest.py`.

- [ ] **Step 4: Build and run tests**

Run: `cmake --build build --target common_test logging_cli_test -j && ctest --test-dir build -R "^(CommonTest|LoggingCliTest)\." --output-on-failure`
Expected: PASS (0 warnings, all tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/common/config.hpp src/server/cli_config.cpp tests/unit/common_test.cpp tests/unit/logging_cli_test.cpp tests/e2e/conftest.py docs/operations-and-observability.md README.md
git commit -m "feat(server): change default port to 7654 and add --io-threads and --unix-socket-dir config"
```

---

### Task 2: Lock-Free `InflightWireTaskTracker`, Slim `RunOnScheduler`, and Lazy Idle Timer (`PgConnection`)

**Files:**
- Modify: `src/server/wire/pg_wire_async.hpp` (`alignas(128)` on `WireIoCounters`)
- Modify: `src/server/wire/pg_connection.hpp` (lock-free `InflightWireTaskTracker`)
- Modify: `src/server/wire/pg_connection.cpp` (remove `parallel_group`, add `IdleTimerState`, collapse `RunOnScheduler` to 1 allocation, remove redundant `Result<FrontendMessage>` double move)
- Test: `tests/unit/asio_server_test.cpp`

**Interfaces:**
- Produces in `src/server/wire/pg_connection.hpp`:
  - Lock-free hot-path `InflightWireTaskTracker` (`Enter()`, `Leave()`, `WaitDrained()` — same public signature).
- Produces in `src/server/wire/pg_wire_async.hpp`:
  - `struct alignas(128) WireIoCounters` (same atomic member names).
- Produces in `src/server/wire/pg_connection.cpp`:
  - Zero `#include <asio/experimental/awaitable_operators.hpp>` usage; `PgConnection::Serve` unchanged public signature.

- [ ] **Step 1: Write failing unit tests in `tests/unit/asio_server_test.cpp`**

Add two targeted unit tests covering Review Focus #1 and lock-free `InflightWireTaskTracker`:
- `AsioServerTest.PgServerLazyIdleTimerShrinkAndSlide`:
  - Connect to `PgServer` with default large `idle_in_transaction_session_timeout` (`300000` ms).
  - Run `BEGIN; SELECT 1;` (arms lazy timer at ~300s), then `SET idle_in_transaction_session_timeout = '80ms'; SELECT 2;` (must re-arm earlier because `desired < armed_deadline`), then sleep `250ms` without sending anything and assert server emits `FATAL` `ErrorResponse` with SQLSTATE `25P03` within `< 1s` (proving shrink re-arm works).
  - Second connection: `SET idle_in_transaction_session_timeout = '150ms'; BEGIN;`, then send 5 `SELECT 1;` queries spaced `60ms` apart (`300ms` total > `150ms` initial deadline!) and assert all 5 succeed and `COMMIT;` succeeds (proving sliding deadline works without premature timeout).
- `AsioServerTest.InflightWireTaskTrackerConcurrentStress`:
  - Spawn 8 threads performing 50,000 `Enter()`/`Leave()` pairs while a waiter thread calls `WaitDrained()` after joining producers; assert zero hangs and zero lost wakeups.

- [ ] **Step 2: Verify existing `asio_server_test` baseline compiles and check new test behavior**

Run: `cmake --build build --target asio_server_test extended_wire_test -j && ctest --test-dir build -R "^(AsioServerTest|ExtendedWireTest)\." --output-on-failure`
Expected: Existing tests pass (new tests verify our behavioral invariants before and after refactoring).

- [ ] **Step 3: Implement lock-free `InflightWireTaskTracker`, `alignas(128)` `WireIoCounters`, slim `RunOnScheduler`, and lazy `IdleTimerState`**

- In `src/server/wire/pg_wire_async.hpp`: mark `struct alignas(128) WireIoCounters`.
- In `src/server/wire/pg_connection.hpp`: rewrite `InflightWireTaskTracker` with `std::atomic<uint64_t> inflight_{0}`, `std::atomic<bool> waiting_{false}`, lock-free `Enter()`/`Leave()` (only locking `mu_` + `cv_.notify_all()` when `fetch_sub(1, acq_rel) == 1 && waiting_.load(acquire)`), and `WaitDrained()` locking `mu_`, setting `waiting_ = true`, waiting on `inflight_.load(acquire) == 0`, resetting `waiting_ = false`.
- In `src/server/wire/pg_connection.cpp`:
  - Remove `#include <asio/experimental/awaitable_operators.hpp>` and `using namespace asio::experimental::awaitable_operators;`.
  - Refactor `RunOnScheduler`: store `std::optional<Fn> work`, `std::exception_ptr ex`, `std::optional<Ret> value` directly inside `TaskState` alongside `io_exec`, `io_work`, `handler`. On worker completion (and `QUEUE_FULL`/`STOPPING` branches), clear `state->work.reset()`, move `auto exec = std::move(state->io_exec);`, post `[state = std::move(state)]() mutable { auto h = std::move(state->handler); auto ex = std::move(state->ex); auto val = std::move(state->value); state.reset(); h(std::move(ex), std::move(val)); }` onto `exec`, and clear local `exec = Exec{};` before `leave_tracker` fires `tracker->Leave()`. Zero `make_shared<Handler>`.
  - Add file-local `IdleTimerState` and `ArmLazyIdleTimer(const std::shared_ptr<IdleTimerState>& state, std::weak_ptr<wire_async::BufferedAsyncStream> weak_stream)` per Spec Section 5.4.
  - Simplify `SetTerminateCallback` to post `[weak_stream]() noexcept { if (auto s = weak_stream.lock()) s->CancelSocket(); }` onto `exec`.
  - Replace `co_await (ReadMessage || wake_timer->async_wait)` in `PgConnection::Serve` with direct `co_await wire_async::ReadMessage(*conn.stream_)`, avoiding double `Result<FrontendMessage>` move and checking `stop_requested` → `IsTerminated()` → `idle_state->timed_out` in priority order. Cancel `idle_state->timer` once in connection `ScopeExit` with `idle_state->closed = true`.

- [ ] **Step 4: Build and run tests**

Run: `cmake --build build --target asio_server_test extended_wire_test oltp_fast_path_integration_test -j && ctest --test-dir build -R "^(AsioServerTest|ExtendedWireTest|OltpFastPathIntegrationTest)\." --output-on-failure`
Expected: PASS (all tests including `PgServerLazyIdleTimerShrinkAndSlide` and `InflightWireTaskTrackerConcurrentStress`, zero warnings).

- [ ] **Step 5: Commit**

```bash
git add src/server/wire/pg_wire_async.hpp src/server/wire/pg_connection.hpp src/server/wire/pg_connection.cpp tests/unit/asio_server_test.cpp
git commit -m "perf(wire): replace parallel_group with lazy idle timer and slim RunOnScheduler hot path"
```

---

### Task 3: Multi-Reactor `PgServer` (`--io-threads`)

**Files:**
- Modify: `src/server/wire/pg_server.hpp`
- Modify: `src/server/wire/pg_server.cpp`
- Modify: `src/main.cpp`
- Test: `tests/unit/asio_server_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`DbConfig::io_threads`, `DbConfig::unix_socket_dir`, `kMaxIoThreads`) and Task 2 (lock-free `InflightWireTaskTracker`, `alignas(128)` `WireIoCounters`).
- Produces in `src/server/wire/pg_server.hpp`:
  - `PgServer(Database* db, std::string host, uint16_t port, uint32_t worker_threads = 0, uint32_t max_connections = 1024, uint32_t max_worker_threads = 0, uint32_t io_threads = 0, std::string unix_socket_dir = {});`
  - `[[nodiscard]] uint32_t io_threads() const noexcept;`
  - `[[nodiscard]] std::string unix_socket_path() const;`
- Produces in `src/server/wire/pg_server.cpp`:
  - Multi-shard `ReactorShard` array (`reactors_`), `ResolveIoThreads(uint32_t)`, `active_connections_` atomic cap, `DispatchAcceptedSocket(...)` helper shared by TCP (Task 3) and UDS (Task 4), deterministic multi-shard `Stop()`.

- [ ] **Step 1: Write failing unit tests in `tests/unit/asio_server_test.cpp`**

Add tests verifying Multi-Reactor functionality and Review Focus #3:
- `AsioServerTest.PgServerIoThreadsResolution`:
  - `io_threads = 0` resolves to `std::clamp(hw / 2, 1u, 4u)`.
  - `io_threads = 1` resolves to `1`; `io_threads = 4` resolves to `4`; `io_threads = 999` clamps to `kMaxIoThreads` (`64`).
- `AsioServerTest.PgServerMultiReactorConcurrentQueriesAndStats`:
  - Start `PgServer` with `io_threads = 4`, `worker_threads = 4`, `max_connections = 8`.
  - Connect 8 concurrent TCP clients, run 20 Simple/Extended queries each, verify all succeed and `GetWireIoStats()` reports `read_syscalls >= 160`, `write_syscalls >= 160`, `scheduler_hops >= 160`.
  - While 8 clients are connected, verify a 9th client is rejected (`max_connections` enforced across all 4 shards), then close 1 client and verify a new client connects cleanly.
  - Verify `CancelRequest` from a separate connection cancels a sleeping query (`pg_sleep(5)`) hosted on any shard.
  - Call `Stop()`, verify `GetWireIoStats()` remains readable after `Stop()`, and verify `Start()`/`Stop()` can cleanly restart on the same `Database`.
- `AsioServerTest.PgServerMultiReactorStopRaceChurn`:
  - Start `PgServer` with `io_threads = 4`, launch a thread rapidly connecting and issuing `SELECT 1` while main thread calls `Stop()` after `40ms`; repeat 5 cycles; assert clean exit with zero hangs and `is_running() == false`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cmake --build build --target asio_server_test -j`
Expected: FAIL (compile error: `PgServer` constructor lacks `io_threads`, missing `io_threads()`/`unix_socket_path()`).

- [ ] **Step 3: Implement Multi-Reactor `PgServer` and wire `src/main.cpp`**

- In `src/server/wire/pg_server.hpp`: add defaulted `io_threads = 0, std::string unix_socket_dir = {}` constructor params and `io_threads()` / `unix_socket_path()` declarations.
- In `src/server/wire/pg_server.cpp`:
  - Implement `ResolveIoThreads(uint32_t requested)` (`clamp(hw / 2, 1, 4)` when `0`, else `min(requested, kMaxIoThreads)`).
  - Add best-effort POSIX `SetCurrentThreadName(std::string_view name)` using `pthread_setname_np` (`#if defined(__APPLE__)` 1-arg form vs `#elif defined(__linux__)` 2-arg form, truncated to 15 chars) for `rsql-io-<idx>`.
  - Define `struct alignas(128) ReactorShard` holding `io_ctx`, `work_guard`, `inflight_tracker`, `io_counters`, `thread`, `active_sockets_`, `shutdown_posted_`, `interrupted_clients_`, and `MaybeReleaseWorkGuard()`.
  - Implement `TryReserveConnectionSlot()` (CAS loop on `active_connections_` against `max_connections_`) and `ReleaseConnectionSlot()`.
  - Implement `DispatchAcceptedSocket(ReactorShard& shard, std::shared_ptr<wire_async::AsyncStream> stream, std::string peer_addr)` posting onto `*shard.io_ctx`, checking `stop_requested_`, inserting into `shard.active_sockets_`, and `co_spawn`ing `PgConnection::Serve` with `ScopeExit` cleanup.
  - Update `TcpAcceptLoop()` on Reactor 0 to pick `shard = *reactors_[next_reactor_idx_.fetch_add(1, relaxed) % reactors_.size()]`, accept directly into `asio::ip::tcp::socket(*shard.io_ctx)`, set `FD_CLOEXEC`/`DisableSigpipe`/`tcp::no_delay(true)`, reserve slot, and call `DispatchAcceptedSocket(...)`.
  - Implement deterministic `Stop()` per Spec Section 5.2: `CancelAllForShutdown()` → post `InitiateAcceptShutdownOnReactor0()` → once all accept loops exit, Reactor 0 posts `InitiateClientShutdownOnShard(i)` to every shard `0..N-1` (FIFO-ordered after any in-flight handoff posts) → join all shard threads → `WaitDrained()` on every shard's `inflight_tracker` → accumulate retired `WireIoStats` before resetting `reactors_`.
  - Update `GetWireIoStats()` to sum `retired_io_stats_`, `test_io_counters_`, and all live `reactors_[i]->io_counters`.
- In `src/main.cpp`:
  - Pass `config.io_threads, config.unix_socket_dir` into `PgServer(...)`.
  - Log `io_threads={}` and `unix_socket="{}"` in `server_started` (keeping `host={} port={}` intact).

- [ ] **Step 4: Build and run tests**

Run: `cmake --build build --target rocksql-server asio_server_test extended_wire_test oltp_fast_path_integration_test -j && ctest --test-dir build -R "^(AsioServerTest|ExtendedWireTest|OltpFastPathIntegrationTest)\." --output-on-failure`
Expected: PASS (zero warnings, all tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/server/wire/pg_server.hpp src/server/wire/pg_server.cpp src/main.cpp tests/unit/asio_server_test.cpp
git commit -m "perf(wire): upgrade PgServer to Multi-Reactor per-core io_context architecture"
```

---

### Task 4: Unix Domain Socket Listener (`--unix-socket-dir`)

**Files:**
- Modify: `src/server/wire/pg_server.cpp`
- Test: `tests/unit/asio_server_test.cpp`
- Test: `tests/e2e/test_wire_protocol.py`

**Interfaces:**
- Consumes: Task 3's `PgServer` (`unix_socket_dir_`, `unix_socket_path()`, `DispatchAcceptedSocket(...)`, Reactor 0 accept shutdown hook).
- Produces: Active `AF_UNIX` listener at `<unix_socket_dir>/.s.PGSQL.<bound_port_>` with mode `0700`, stale-socket probe, `sun_path` validation, and clean unlink on `Stop()` / `Start()` rollback.

- [ ] **Step 1: Write failing C++ unit tests and E2E tests**

In `tests/unit/asio_server_test.cpp` (using short `/tmp/rsql_t_<pid>_...` directories well under 104 bytes) covering Review Focus #2 and #4:
- `AsioServerTest.PgServerUnixSocketQueriesAndCleanup`:
  - Start `PgServer` with `io_threads = 2`, `unix_socket_dir = short_dir`.
  - Assert `server.unix_socket_path() == short_dir + "/.s.PGSQL." + std::to_string(server.bound_port())`.
  - Assert `lstat` confirms `S_ISSOCK` and `(st_mode & 0777) == 0700`.
  - Connect via `AF_UNIX` socket, complete PG v3 startup handshake, execute Simple Query (`SELECT 42`) and Extended Query, assert expected result rows.
  - Call `server.Stop()` and assert socket file is removed (`!std::filesystem::exists(sock_path)`).
- `AsioServerTest.PgServerUnixSocketStaleLiveAndNonSocketSafety`:
  - **Stale dead socket:** Bind and close an `AF_UNIX` socket at `<short_dir>/.s.PGSQL.<port>` (leaving stale inode), start `PgServer` on that exact `port` and `short_dir`, assert `Start().ok()` and client connects cleanly.
  - **Live socket collision:** While first `PgServer` is listening on `<short_dir>/.s.PGSQL.<port>`, start a second `PgServer` on a different TCP port? Better: bind a live `AF_UNIX` listener at `<short_dir>/.s.PGSQL.<fixed_port>` (or check second server with same port/dir where TCP already fails — to test UDS live collision specifically, bind a raw `AF_UNIX` listening socket at `<short_dir>/.s.PGSQL.<free_tcp_port>` while TCP `<free_tcp_port>` is free!), assert `server.Start()` returns error AND the live socket file still exists and accepts connections.
  - **Non-socket file:** Create a regular file at `<short_dir>/.s.PGSQL.<free_tcp_port>`, assert `server.Start()` returns error AND the regular file is NOT deleted and its content is intact.
- `AsioServerTest.PgServerUnixSocketSunPathOverflowRollback`:
  - Pass a `unix_socket_dir` whose resolved path exceeds 110 bytes; assert `server.Start()` returns error, `server.is_running() == false`, and the TCP port is released (not leaked).

In `tests/e2e/test_wire_protocol.py`:
- Add `test_unix_domain_socket_default_and_custom`:
  - Start `RockSqlServer` with default CLI args (verifying default `/tmp/.s.PGSQL.<port>` exists and `psycopg.connect(host="/tmp", port=srv.port, ...)` executes `SELECT 1`).
  - Start `RockSqlServer` with `--unix-socket-dir <short_tmp>` and verify `psycopg` and `psql -h <short_tmp> -p <port>` work, and socket file is unlinked after `srv.stop()`.
  - Start `RockSqlServer` with `--unix-socket-dir ""` and verify `/tmp/.s.PGSQL.<port>` is NOT created.

- [ ] **Step 2: Run unit tests to verify failure**

Run: `cmake --build build --target asio_server_test -j && ctest --test-dir build -R "^AsioServerTest\.PgServerUnixSocket" --output-on-failure`
Expected: FAIL (`unix_socket_path()` empty, UDS listener not implemented).

- [ ] **Step 3: Implement `OpenUnixAcceptor()`, `UnixAcceptLoop()`, and cleanup in `src/server/wire/pg_server.cpp`**

- Include `<asio/local/stream_protocol.hpp>`, `<sys/socket.h>`, `<sys/stat.h>`, `<sys/un.h>`, `<filesystem>`.
- Implement `OpenUnixAcceptor()` per Spec Section 5.3:
  1. Check `unix_socket_dir_` exists and is a directory.
  2. Build `socket_path = (std::filesystem::path(unix_socket_dir_) / fmt::format(".s.PGSQL.{}", bound_port_)).string()`.
  3. Validate `socket_path.size() < sizeof(sockaddr_un::sun_path)`.
  4. Check `::lstat(socket_path.c_str(), &st)`:
     - If exists and `!S_ISSOCK(st.st_mode)`: return error without unlinking.
     - If exists and `S_ISSOCK(st.st_mode)`: probe via temporary `SOCK_STREAM` non-blocking `AF_UNIX` `::connect()`:
       - `rc == 0` or `errno == EAGAIN` / `EINPROGRESS` → return `address_in_use` error without unlinking.
       - `errno == ECONNREFUSED` → `::unlink(socket_path.c_str())` (check error).
       - Otherwise → return error without unlinking.
  5. Open `asio::local::stream_protocol::acceptor` on `*reactors_[0]->io_ctx`, `BestEffortSetCloexec`, bind `endpoint(socket_path)`, record `created_unix_socket_path_ = socket_path`, `::chmod(socket_path.c_str(), 0700)`, `listen(max_listen_connections)`.
- Implement `UnixAcceptLoop()` on Reactor 0: round-robin shard selection, `asio::local::stream_protocol::socket sock(*shard.io_ctx)`, `async_accept`, `BestEffortSetCloexec`, `DisableSigpipe`, reserve slot, `DispatchAcceptedSocket(shard, stream, "unix")`.
- Integrate `unix_accept_running_` into `Start()`, rollback cleanup (close TCP acceptor + unlink `created_unix_socket_path_` + reset reactors on any `Start()` failure), and `Stop()` (close `unix_acceptor_` on Reactor 0, unlink `created_unix_socket_path_` after reactor threads join).

- [ ] **Step 4: Build and run unit + E2E tests**

Run:
- `cmake --build build --target rocksql-server asio_server_test -j`
- `ctest --test-dir build -R "^AsioServerTest\." --output-on-failure`
- `.venv/bin/pytest tests/e2e/test_wire_protocol.py -k "unix_domain_socket" -v` (may need `BypassSandbox: true` for live sockets)
Expected: PASS (zero warnings, all C++ and E2E tests pass).

- [ ] **Step 5: Commit**

```bash
git add src/server/wire/pg_server.cpp tests/unit/asio_server_test.cpp tests/e2e/test_wire_protocol.py
git commit -m "feat(wire): add PostgreSQL-compatible Unix Domain Socket listener to PgServer"
```

---

### Task 5: Layer 3 Wire Benchmark Expansion (TCP `c32` + UDS `c4`/`c16`)

**Files:**
- Modify: `benchmarks/lib/wire_runner.py`
- Modify: `benchmarks/tests/test_supervisor_and_wire.py`
- Modify: `benchmarks/README.md`

**Interfaces:**
- Consumes: Task 1 (`--unix-socket-dir`, `--io-threads`), Task 4 (UDS `.s.PGSQL.<port>`).
- Produces in `benchmarks/lib/wire_runner.py`:
  - `_WireCaseSpec.transport: str = "tcp"` (`"tcp"` | `"uds"`).
  - 5 new `_WIRE_CASES` entries: `wire/pgbench_pk_select_prepared_c32`, `wire/pgbench_oltp_rw_async_c32`, `wire/pgbench_pk_select_uds_c4`, `wire/pgbench_pk_select_uds_c16`, `wire/pgbench_oltp_rw_uds_c16`.
  - `_ManagedWireServer` accepting optional `unix_socket_dir: str = ""` (always passes `--unix-socket-dir <val>` explicitly so TCP-only runs never touch `/tmp`).
  - Helper `match_wire_cases(filter_regex: str | None) -> list[_WireCaseSpec]` (consumed by Task 6's `profiler.py`).

- [ ] **Step 1: Write failing Python unit tests in `benchmarks/tests/test_supervisor_and_wire.py`**

Add tests:
- `test_wire_cases_include_c32_and_uds`: verify `_WIRE_CASES` contains all 7 legacy IDs plus the 5 new IDs, and UDS cases have `transport == "uds"` while TCP cases have `transport == "tcp"`.
- `test_pgbench_cmd_uses_uds_host_and_scales_jobs`: mock `run_supervised` in `_run_pgbench_case`, verify UDS case passes `-h <uds_dir>` and TCP case passes `-h 127.0.0.1`, and `c32` scales `-j` appropriately (`min(32, thread_cap)` / at least 4 when `thread_cap >= 4`).
- `test_managed_wire_server_passes_explicit_unix_socket_dir`: verify `_ManagedWireServer` command includes `["--unix-socket-dir", ""]` by default and `["--unix-socket-dir", uds_dir]` when specified.

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/pytest benchmarks/tests/test_supervisor_and_wire.py -v`
Expected: FAIL (new cases and `transport` field missing).

- [ ] **Step 3: Implement UDS & `c32` support in `benchmarks/lib/wire_runner.py` and document in `benchmarks/README.md`**

- Add `transport: str = "tcp"` to `_WireCaseSpec` and add the 5 new cases to `_WIRE_CASES`.
- Add `match_wire_cases(filter_regex: str | None) -> list[_WireCaseSpec]`.
- Update `_ManagedWireServer.__init__` / `start()` to accept `unix_socket_dir: str = ""` and pass `--unix-socket-dir <unix_socket_dir>`.
- Update `_run_pgbench_case` to accept `host: str = "127.0.0.1"` (passing `uds_dir` for `case.transport == "uds"`) and compute `jobs = min(case.clients, max(1, min(8, thread_cap)))`.
- In `run_wire_suite`: if any matched Phase A/B case has `transport == "uds"`, allocate a short temp directory under `/tmp` via `tempfile.TemporaryDirectory(prefix="rsql_uds_", dir="/tmp")` inside the `ExitStack` and pass it as `unix_socket_dir` to `_ManagedWireServer`; otherwise pass `unix_socket_dir=""`.
- Update `benchmarks/README.md` Layer 3 table with the 5 new cases.

- [ ] **Step 4: Run pytest & ruff**

Run: `.venv/bin/pytest benchmarks/tests/ -v && .venv/bin/ruff check benchmarks/ && .venv/bin/ruff format --check benchmarks/`
Expected: PASS (all tests green, ruff clean).

- [ ] **Step 5: Commit**

```bash
git add benchmarks/lib/wire_runner.py benchmarks/tests/test_supervisor_and_wire.py benchmarks/README.md
git commit -m "bench(wire): add TCP c32 scaling and Unix Domain Socket pgbench workloads"
```

---

### Task 6: Native `bench.py profile wire <filter>` with Reactor/Worker Breakdown

**Files:**
- Modify: `benchmarks/lib/profiler.py`
- Modify: `benchmarks/bench.py`
- Modify: `benchmarks/tests/test_supervisor_and_wire.py`
- Modify: `benchmarks/README.md`

**Interfaces:**
- Consumes: Task 5's `wire_runner.py` (`_ManagedWireServer`, `_build_server_resource_flags`, `_initialize_wire_dataset`, `find_pgbench_binary`, `match_wire_cases`, `_SCALE_SETTINGS`).
- Produces in `benchmarks/lib/profiler.py`:
  - `parse_macos_sample_thread_roles(sample_text: str) -> list[dict[str, Any]]`
  - `profile_benchmark(..., layer="wire")` returning `"status"`, `"pgbench_summary"`, `"thread_roles"`, `"hot_frames"`, `"rocksql_hot_frames"`, `"trace_path"`.
- Produces in `benchmarks/bench.py`:
  - `bench.py profile <micro|macro|wire> <filter> [--duration N] [--scale quick|standard|large] [--preset bench|default]`

- [ ] **Step 1: Write failing Python unit tests in `benchmarks/tests/test_supervisor_and_wire.py`**

Add tests covering Review Focus #5 and CLI wiring:
- `test_parse_macos_sample_thread_roles_distinguishes_reactor_and_worker`:
  - Feed a synthetic macOS `sample` call-graph fixture containing:
    1. A reactor thread rooted at `rocksql::PgServer::Impl` / `asio::detail::scheduler::run` with `kevent`, `__sendto`, `__recvfrom`.
    2. A worker thread rooted at `rocksql::CooperativeScheduler::WorkerLoop` whose deep call stack ALSO mentions `asio::io_context` / `asio::post` (Review Focus #5!).
    3. A `rocksdb` background thread and `main` thread.
  - Assert reactor thread is classified as `"reactor"` (NOT merging the worker into `"reactor"`), worker thread is classified as `"worker"`, and active/idle sample counts match exactly.
- `test_bench_profile_accepts_wire_layer`:
  - Verify `build_parser().parse_args(["profile", "wire", "pgbench_oltp_rw_async_c16"])` parses cleanly with `layer == "wire"` and `filter == "pgbench_oltp_rw_async_c16"`.
  - Verify `_required_binaries_for_suite` / `_cmd_profile` requires `rocksql-server` for `layer == "wire"`.

- [ ] **Step 2: Run pytest to verify failure**

Run: `.venv/bin/pytest benchmarks/tests/test_supervisor_and_wire.py -v`
Expected: FAIL (`parse_macos_sample_thread_roles` missing, `profile` rejects `"wire"`).

- [ ] **Step 3: Implement `profile wire` in `benchmarks/lib/profiler.py` and `benchmarks/bench.py`**

- In `benchmarks/lib/profiler.py`:
  - Implement `parse_macos_sample_thread_roles(sample_text: str) -> list[dict[str, Any]]`: parse each `Thread_` subtree in `Call graph:`, compute per-thread total/active/idle self-samples, and classify role strictly from the **top entry frames** (first ~8 frames after `thread_start` / `_pthread_start`):
    - `"reactor"` if entry frames contain `PgServer` or `asio::detail::scheduler::run` or `kqueue_reactor`
    - `"worker"` if entry frames contain `CooperativeScheduler`
    - `"rocksdb_bg"` if entry frames contain `rocksdb::`
    - `"main"` if entry frames contain `main` or `com.apple.main-thread`
    - else `"other"`
  - Add `_format_thread_roles_section(thread_roles: list[dict[str, Any]]) -> str` summarizing per-role thread count, active samples, server CPU share %, and per-thread busy % for reactors.
  - Extend `profile_benchmark()` to accept `layer in ("micro", "macro", "wire")`:
    - For `layer == "wire"`: match `pgbench` cases via `match_wire_cases(filter_regex)` (raising `ValueError` if none match); start `_ManagedWireServer` (reusing `.data_cache/wire` if fingerprint matches, else initializing `wire_accounts` into a temp scratch dir, passing a short `/tmp` UDS dir for `transport == "uds"`); launch `pgbench` for `duration_sec + 2` seconds; wait `1.0s`; attach macOS `/usr/bin/sample` or Linux `perf` to `rocksql-server` PID for `duration_sec`; collect `pgbench` TPS/latency output; print TPS summary, per-role thread table (macOS `sample`), and Top-15 hot C++ frames; always clean up `pgbench` and `_ManagedWireServer` in `finally`.
- In `benchmarks/bench.py`:
  - Update `profile` subparser `layer` choices to `("micro", "macro", "wire")`.
  - Update `_cmd_profile` so `layer == "wire"` resolves `required_bins = ["rocksql-server"]` with `require_all=True`.
- Update `benchmarks/README.md` with `bench.py profile wire <filter>` usage example.

- [ ] **Step 4: Run pytest & ruff**

Run: `.venv/bin/pytest benchmarks/tests/ -v && .venv/bin/ruff check benchmarks/ && .venv/bin/ruff format --check benchmarks/`
Expected: PASS (all tests green, ruff clean).

- [ ] **Step 5: Commit**

```bash
git add benchmarks/lib/profiler.py benchmarks/bench.py benchmarks/tests/test_supervisor_and_wire.py benchmarks/README.md
git commit -m "bench(profiler): support native bench.py profile wire with reactor/worker breakdown"
```

---

### Task 7: Whole-System Verification, Sanitizers, and Before/After Wire Benchmark & Profile

**Files:**
- No planned code edits (verification, sanitizer checks, and live benchmark/profile measurement; fix any discovered issues in clean follow-up commits).

- [ ] **Step 1: Static checks & full default build**

Run:
- `python3 scripts/check_layer_deps.py` (Expected: 0 SCCs)
- `cmake --build build -j` (Expected: 0 warnings)
- `ctest --test-dir build -R "^(CommonTest|LoggingCliTest|AsioServerTest|ExtendedWireTest|PgWireTest|OltpFastPathIntegrationTest)\." --output-on-failure`
- `.venv/bin/pytest tests/e2e/test_wire_protocol.py benchmarks/tests/ -v`

- [ ] **Step 2: Targeted ASan/UBSan and TSan verification on wire tests**

Run (configuring presets if not already built):
- `cmake --preset asan-ubsan && cmake --build build-asan-ubsan --target asio_server_test extended_wire_test -j && ctest --test-dir build-asan-ubsan -R "^(AsioServerTest|ExtendedWireTest)\." --output-on-failure`
- `cmake --preset tsan && cmake --build build-tsan --target asio_server_test extended_wire_test -j && ctest --test-dir build-tsan -R "^(AsioServerTest|ExtendedWireTest)\." --output-on-failure`
Expected: Zero ASan, UBSan, or TSan reports across all Multi-Reactor, UDS, lazy-timer, and lock-free `InflightWireTaskTracker` tests.

- [ ] **Step 3: Rebuild `bench` preset (`-O3`) and run Before/After Wire Benchmark + Profile**

Run:
- `cmake --build build-bench --target rocksql_benchmarks -j`
- `python3 benchmarks/bench.py run --suite wire --scale quick --compare opt-auto-workmem --save opt-wire-multireactor`
- `python3 benchmarks/bench.py profile wire pgbench_oltp_rw_async_c16 --scale quick --duration 5`
Expected:
- Substantial QPS/TPS uplift on `c16` TCP point-select and RW transfer vs `opt-auto-workmem`, positive scaling into `c32`, lower RTT & higher throughput on UDS vs TCP, and balanced CPU across all `N` Reactor threads in `profile wire`.
