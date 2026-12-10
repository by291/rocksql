# RockSQL Wire Layer Multi-Reactor, Hot-Path Optimization, Unix Domain Socket & Benchmark Design

**Date:** 2026-12-10
**Status:** Draft (Pending User Approval)
**Scope:** `src/server/wire/`, `src/common/config.hpp`, `src/server/cli_config.cpp`, `src/main.cpp`, `benchmarks/`, `tests/`, `docs/`

---

## 1. Intent & Why

Profiling `rocksql-server` (`-O3`, `build-bench`) under `pgbench -c 16 -j 4 -M prepared` revealed why Live TCP Wire throughput hits an ~82–85k SQL statements/sec ceiling while Embedded C++ OLTP reaches 213k+ QPS:

1. **Single `io_thread_` Reactor saturation:**
   - Under `wire/pgbench_pk_select_prepared_c16`, the single `io_thread_` accounts for **70.0%** of total active server CPU while all 14 `CooperativeScheduler` worker threads average only **0.7%–1.2% busy** (99% idle in `__psynch_cvwait`).
   - Under `wire/pgbench_oltp_rw_async_c16`, the single `io_thread_` hits **85.5% busy** even under sampling overhead (**60.1%** of total server CPU), while all 14 worker threads average only **2.9%–5.2% busy**.
   - **53.9%–54.9%** of `io_thread_` CPU is spent serially executing `__sendto` and `__recvfrom` for all client connections on a single OS core.
2. **Per-message `asio::experimental::parallel_group` + `wake_timer` cancellation storm (`~14.7%` of `io_thread_`):**
   - `PgConnection::Serve` executes `co_await (wire_async::ReadMessage(*conn.stream_) || wake_timer->async_wait(kAsTuple))` on every frontend message — even when `idle_in_transaction_session_timeout == 0`, AND on every in-transaction statement when `rocksql-server`'s CLI default (`idle_in_transaction_timeout_ms = 300000`) is active.
   - Each `operator||` spawns two child coroutines, arms and immediately cancels `steady_timer`, posts a cancelled `wait_handler`, performs multiple `any_executor_base::execute` dispatches, and moves `Result<FrontendMessage>` twice.
3. **Hot-path allocations & shared synchronization in `RunOnScheduler` / `PgServer`:**
   - `RunOnScheduler` performs two separate `std::make_shared` allocations per statement (`TaskState` + `shared_handler`), plus extra `std::variant` value moves in the receive loop.
   - `InflightWireTaskTracker::Enter()`/`Leave()` acquires a global `std::mutex` on every statement, and `WireIoCounters` packs all 4 relaxed atomics onto a single cache line — both would become cross-core contention hotspots under Multi-Reactor.
4. **Loopback TCP overhead & developer port collisions:**
   - Local clients currently must traverse the kernel TCP/IP stack (`127.0.0.1`), whereas PostgreSQL enables Unix Domain Sockets (`<dir>/.s.PGSQL.<port>`) by default for local clients.
   - Default port `15432` frequently collides with local developer PostgreSQL instances (`15432`, `25432`).
5. **Benchmark & profiler coverage gap:**
   - Layer 3 Wire benchmarks stop at `c16` TCP and have no UDS cases; `benchmarks/bench.py profile` supports `micro` and `macro` but not `wire`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Multi-Reactor `PgServer`:** Scale network I/O (`recvfrom`/`sendto`, protocol framing, coroutine execution) across `N` independent `asio::io_context` reactor threads (`--io-threads` / `ROCKSQL_IO_THREADS`, default `0` → auto `clamp(hw_cores / 2, 1, 4)`), preserving single-threaded lock-free per-connection execution and `Database`'s single shared `CooperativeScheduler` compute pool.
2. **Eliminate `parallel_group` & hot-path timer churn:** Remove `asio::experimental::awaitable_operators` (`operator||`) from `PgConnection::Serve` completely, using a zero-overhead direct `co_await ReadMessage` path plus a per-connection lazy `steady_timer` for `idle_in_transaction_session_timeout > 0`.
3. **Slim `RunOnScheduler` & remove cross-reactor contention:** Collapse `RunOnScheduler` to a single `TaskState` allocation per hop, remove redundant `FrontendMessage` variant moves, shard `WireIoCounters` (`alignas(128)`) per reactor, and make `InflightWireTaskTracker` lock-free on the hot path (`Enter`/`Leave`) and per-reactor.
4. **PostgreSQL-compatible Unix Domain Socket support:** Add `--unix-socket-dir` / `ROCKSQL_UNIX_SOCKET_DIR` listening on `<dir>/.s.PGSQL.<bound_port>` alongside TCP. Default to `"/tmp"` in standalone `rocksql-server` CLI (matching upstream PostgreSQL; disable with `--unix-socket-dir ""`), and default to `""` in embedded C++ `DbConfig{}` / `PgServer` constructor so unit tests stay isolated.
5. **Change default port from `15432` to `7654`** across `DbConfig`, CLI, tests, and docs.
6. **Expand Wire Benchmarks & add native `bench.py profile wire`:** Add TCP `c32` scaling cases, UDS `c4`/`c16` comparison cases, and `bench.py profile wire <filter>` with Reactor vs. Worker thread CPU role breakdown.

### Non-Goals
- Replacing Asio with raw `kqueue`/`epoll`/`io_uring`.
- Bypassing `CooperativeScheduler` by executing SQL inline on reactor threads (must preserve MLFQ isolation, cooperative yield, blocking-wait compensation, and `53300` queue backpressure).
- Windows named pipes or abstract Linux `@` sockets (RockSQL targets POSIX macOS/Linux).
- Multiple comma-separated `unix_socket_directories` in a single flag (single directory path suffices; empty disables).
- Changing PostgreSQL v3 wire framing semantics, SSL/TLS negotiation, or `CancelRequest` protocol format.

### Anti-Goals
- Introducing a second SQL worker thread pool (reactor threads perform I/O and wire framing only).
- Leaking `<asio/...>` into public headers (`pg_server.hpp`, `pg_wire.hpp`, `config.hpp`).
- Leaving stale `.s.PGSQL.<port>` files behind after normal `Stop()`, or unlinking a live server's socket file on startup.
- Breaking existing `PgServer` C++ callers, `server_started ... port=<N>` stderr log parsing, or any existing `idle_in_transaction_session_timeout` / `pg_terminate_backend` / `CancelRequest` behavior.

---

## 3. Architectural Constraints & Invariants

- **15-library acyclic CMake DAG:** `python3 scripts/check_layer_deps.py` must report 0 SCCs.
- **Public header isolation:** `<asio/...>` remains strictly inside `src/server/wire/pg_server.cpp`, `src/server/wire/pg_connection.{hpp,cpp}`, `src/server/wire/pg_wire_async.hpp`, and `src/server/wire/pg_wire.cpp`.
- **Codebase bans:** Zero `thread_local` outside the 5-file allowlist, zero `dynamic_cast`, zero `-Wall -Wextra -Wpedantic` warnings, ASan/UBSan and TSan clean.
- **POSIX `sun_path` limit:** `sizeof(sockaddr_un::sun_path)` is 104 bytes on macOS (108 on Linux). Any resolved `<unix_socket_dir>/.s.PGSQL.<bound_port>` whose length is `>= sizeof(sockaddr_un::sun_path)` must fail `Start()` immediately with a clear diagnostic rather than silently truncating.
- **Connection affinity:** Every accepted connection (`BufferedAsyncStream`, `PgConnection`, `Session`, `IdleTimerState`, `active_sockets_` entry) runs strictly on its assigned reactor thread (except offloaded `Session` work serialized via `co_await RunOnScheduler`).

---

## 4. Approaches Considered

### Multi-Reactor Architecture

1. **Option A — Per-Reactor `asio::io_context(1)` with Acceptor on Reactor 0 (Selected):**
   - `PgServer` creates `N` independent `ReactorShard`s (`0..N-1`), each with its own `asio::io_context(1)`, `work_guard`, OS thread, uncontended `active_sockets_` map, `alignas(128)` `WireIoCounters`, and lock-free `InflightWireTaskTracker`.
   - TCP acceptor (and optional UDS acceptor) live on Reactor 0. On each accept, Reactor 0 picks `target = next_reactor_idx_.fetch_add(1) % N` and accepts directly into a socket constructed with `*reactors_[target]->io_ctx` (Asio natively supports `acceptor.async_accept(target_io_ctx, ...)` without extra fd-migration syscalls), then `asio::post(*reactors_[target]->io_ctx, ...)` to register the stream and `co_spawn` `PgConnection::Serve`.
   - *Trade-offs:* Zero cross-reactor `kqueue`/`epoll` lock contention, uniform cross-platform behavior on macOS and Linux, trivial unified support for both TCP and UDS, deterministic shutdown ordering. Slight asymmetry on Reactor 0 only during connection accept (negligible for persistent connection pools like `pgbench` / web apps).
2. **Option B — Single shared `asio::io_context` with `N` threads + per-connection `asio::strand`:**
   - *Rejected:* All reactor threads contend on Asio's single `kqueue_reactor` mutex and global op queue, degrading scalability under 100k+ small-packet ops/sec, plus extra `strand` dispatch overhead on every read/write.
3. **Option C — `SO_REUSEPORT` with one acceptor per reactor thread:**
   - *Rejected:* macOS `SO_REUSEPORT` distribution is uneven under loopback benchmarks, and POSIX `AF_UNIX` stream sockets do not support `SO_REUSEPORT` path sharing.

---

## 5. Detailed Design

### 5.1 Default Port Change (`15432` → `7654`)

- Update `DbConfig::port` in `src/common/config.hpp` from `15432` to `7654` (and update its comment).
- Update default-port assertions in `tests/unit/common_test.cpp` and `tests/unit/logging_cli_test.cpp`, comment in `tests/e2e/conftest.py`, and examples/tables in `README.md` and `docs/operations-and-observability.md`.

### 5.2 Multi-Reactor `PgServer` (`--io-threads` / `ROCKSQL_IO_THREADS`)

#### Configuration & API
- `src/common/config.hpp`:
  - `inline constexpr uint32_t kMaxIoThreads = 64;`
  - `DbConfig::io_threads = 0;` (`0` = auto-select `clamp(hw_cores / 2, 1, 4)`).
  - `DbConfig::unix_socket_dir{};` (`""` = disabled in embedded `DbConfig{}`).
- `src/server/cli_config.cpp`:
  - `--io-threads` (`ROCKSQL_IO_THREADS`), `CLI::Range(0u, kMaxIoThreads)`, default `0`.
  - `--unix-socket-dir` (`ROCKSQL_UNIX_SOCKET_DIR`), default `"/tmp"` (set on CLI `DbConfig` before `CLI11` parse, alongside `idle_in_transaction_timeout_ms` and `total_memory_budget_bytes`; passing `--unix-socket-dir ""` or `ROCKSQL_UNIX_SOCKET_DIR=""` disables UDS).
  - Include `opt_io_threads` in `ValidateUnconsumedEnvVars(...)`.
- `src/server/wire/pg_server.hpp`:
  - Extend `PgServer` constructor with backwards-compatible defaulted parameters:
    ```cpp
    PgServer(Database* db, std::string host, uint16_t port,
             uint32_t worker_threads = 0, uint32_t max_connections = 1024,
             uint32_t max_worker_threads = 0, uint32_t io_threads = 0,
             std::string unix_socket_dir = {});
    ```
  - Add accessors:
    - `[[nodiscard]] uint32_t io_threads() const noexcept;` (effective resolved count, `>= 1`)
    - `[[nodiscard]] std::string unix_socket_path() const;` (bound `<dir>/.s.PGSQL.<bound_port>`, or `""` if disabled / not started)
- `ResolveIoThreads(uint32_t requested)`:
  - If `requested > 0`: return `std::min(requested, kMaxIoThreads)`.
  - Else: `hw = std::thread::hardware_concurrency()` (fallback `4` if `0`), return `std::clamp<uint32_t>(hw / 2u, 1u, 4u)`.

#### `ReactorShard` Layout & Connection Dispatch
- Each shard `ReactorShard` (`alignas(128)`):
  - `std::unique_ptr<asio::io_context> io_ctx;` (constructed with `concurrency_hint = 1`)
  - `std::optional<WorkGuard> work_guard;`
  - `std::shared_ptr<InflightWireTaskTracker> inflight_tracker;`
  - `std::shared_ptr<wire_async::WireIoCounters> io_counters;` (`alignas(128)`)
  - `std::thread thread;` (best-effort POSIX thread name `rsql-io-<idx>` via `pthread_setname_np` for profiler/debugger visibility)
  - Reactor-thread-only fields (zero mutex):
    - `std::unordered_map<uint32_t, std::shared_ptr<wire_async::AsyncStream>> active_sockets_;`
    - `bool acceptors_done_ = false;` (set `true` on Reactor 0 once both TCP and UDS accept loops finish; set `true` immediately on Reactors `1..N-1` when shutdown is posted to them after Reactor 0 accept loops stop — see shutdown ordering below)
    - `bool shutdown_posted_ = false;`
    - `size_t interrupted_clients_ = 0;`
- `max_connections_` enforcement across shards:
  - Maintain `std::atomic<uint32_t> active_connections_{0}` on `PgServer::Impl`.
  - Before accepting/spawning on Reactor 0, atomically reserve a slot via CAS loop (if `max_connections_ > 0 && current >= max_connections_`, log `connection_rejected_max_limit`, close socket, continue).
  - Release via `active_connections_.fetch_sub(1, std::memory_order_acq_rel)` in the connection exit `ScopeExit` (or on spawn failure / late shutdown drop).
- `AcceptLoop` (TCP and UDS, both running on Reactor 0):
  1. Select target shard: `ReactorShard& shard = *reactors_[next_reactor_idx_.fetch_add(1, std::memory_order_relaxed) % reactors_.size()];`
  2. Accept directly on target `io_ctx`:
     - TCP: `asio::ip::tcp::socket sock(*shard.io_ctx); auto [ec] = co_await tcp_acceptor_->async_accept(sock, kAsTuple);`
     - UDS: `asio::local::stream_protocol::socket sock(*shard.io_ctx); auto [ec] = co_await unix_acceptor_->async_accept(sock, kAsTuple);`
  3. Apply `BestEffortSetCloexec`, `DisableSigpipe`, and (for TCP only) `tcp::no_delay(true)`.
  4. Reserve `max_connections_` slot, generate `backend_pid` and `secret_key`, wrap `sock` in `std::make_shared<wire_async::AsyncStream>(std::move(sock))`.
  5. `asio::post(*shard.io_ctx, [this, &shard, stream, backend_pid, secret_key, peer_addr]() mutable { ... })`:
     - Inside target reactor thread: re-check `stop_requested_`. If stopping, close `stream`, decrement `active_connections_`, call `shard.MaybeReleaseWorkGuard()`, and return.
     - Otherwise insert into `shard.active_sockets_[backend_pid]` and `asio::co_spawn(*shard.io_ctx, ..., asio::detached)` with `ScopeExit` closing `stream`, erasing from `shard.active_sockets_`, decrementing `active_connections_`, and calling `shard.MaybeReleaseWorkGuard()`.
  - *Cross-reactor handoff race guard:* Track `std::atomic<uint64_t> pending_handoffs_{0}` incremented on Reactor 0 BEFORE `asio::post(*shard.io_ctx, ...)` and decremented inside the posted lambda on `shard`. Even simpler: Reactor 0 only signals `acceptors_stopped` to shards `1..N-1` AFTER both `TcpAcceptLoop` and `UnixAcceptLoop` exit AND Reactor 0 posts `InitiateShardShutdown` to shards `1..N-1` **after** all accept-time `asio::post`s have already been enqueued on each shard's FIFO queue! Because Asio `io_context` preserves FIFO order for `post`s from Reactor 0, any connection posted before `InitiateShardShutdown` is guaranteed to run its lambda before `InitiateShardShutdown` sets `shard.shutdown_posted_ = true` and closes `shard.active_sockets_`.

#### Deterministic `Stop()` Teardown Ordering
1. `stop_requested_.store(true, std::memory_order_release)`.
2. `db_->session_registry()->CancelAllForShutdown()` (unblocks workers in locks/SSI/`pg_sleep`).
3. Post `InitiateAcceptShutdownOnReactor0()` to Reactor 0:
   - Closes `tcp_acceptor_` and `unix_acceptor_` (if open).
   - Once `tcp_accept_running_ == false && unix_accept_running_ == false` (checked both inside `InitiateAcceptShutdownOnReactor0` and in each accept loop's `ScopeExit`), Reactor 0 posts `InitiateClientShutdownOnShard(i)` to every shard `0..N-1`.
   - `InitiateClientShutdownOnShard(i)` sets `shard.shutdown_posted_ = true`, shuts down & closes every socket in `shard.active_sockets_`, counts `interrupted_clients_`, and calls `shard.MaybeReleaseWorkGuard()` (which releases `shard.work_guard_` once `shutdown_posted_ && active_sockets_.empty()`).
4. Join all reactor threads `0..N-1`.
5. Call `WaitDrained()` on every shard's `inflight_tracker` (ensuring zero worker threads still hold any `io_exec` handle).
6. Unlink `created_unix_socket_path_` (if non-empty) and clear it.
7. Sum `interrupted_clients_` across shards, reset acceptors and `reactors_`, log `pg_server_stopped`. Do **not** stop `Database`'s shared `CooperativeScheduler`.

#### Telemetry Aggregation
- `GetWireIoStats()` sums `read_syscalls`, `write_syscalls`, `scheduler_hops`, and `fused_pipeline_hops` across all live `ReactorShard::io_counters` plus a persistent `test_io_counters_` used by `ServeClientFdForTest` (and retains cumulative counts across `Stop()` if queried after stop, matching existing `PgServer` behavior by keeping a `retired_io_stats_` accumulator or keeping shard counter `shared_ptr`s readable until next `Start()`).

### 5.3 Unix Domain Socket Listener (`--unix-socket-dir`)

- **Path format:** `<unix_socket_dir>/.s.PGSQL.<bound_port_>` (using `std::filesystem::path(unix_socket_dir_) / fmt::format(".s.PGSQL.{}", bound_port_)`).
- **Bind order:** Always bind TCP first (`OpenTcpAcceptor()`) so `port = 0` resolves `bound_port_` before constructing the UDS filename.
- **Validation & stale-socket handling (`OpenUnixAcceptor()`):**
  1. Verify `unix_socket_dir_` exists and is a directory (`std::filesystem::status`).
  2. Verify `socket_path.size() < sizeof(sockaddr_un::sun_path)` (else return `Status::Errorf(INTERNAL_ERROR, "unix socket path '{}' exceeds OS sun_path limit ({} bytes)", ...)`).
  3. If `socket_path` already exists on disk (`lstat`):
     - If it is NOT a socket (`!S_ISSOCK`), fail without unlinking (`"existing non-socket file at ..."`).
     - Probe with a temporary non-blocking `AF_UNIX` `::connect()`:
       - If `connect` returns `0` or `errno == EAGAIN` / `EINPROGRESS`: a live server is already listening → fail with `address_in_use` error and do NOT unlink.
       - If `errno == ECONNREFUSED` (stale dead socket from prior crash): `::unlink(socket_path.c_str())`.
       - Any other error (e.g., `EACCES`): fail cleanly without unlinking.
  4. Open `asio::local::stream_protocol::acceptor` on `*reactors_[0]->io_ctx`, set `FD_CLOEXEC`, bind to `asio::local::stream_protocol::endpoint(socket_path)`, record `created_unix_socket_path_ = socket_path`, set owner-only permissions `::chmod(socket_path.c_str(), 0700)` *(builder/design call: RockSQL currently uses trust/`AuthenticationOk` auth without password/peer checks, so restricting `/tmp/.s.PGSQL.<port>` to the owning OS user prevents other local users on multi-user hosts from connecting while still allowing local same-user `psql`/`pgbench`/`psycopg` clients seamlessly)*, and call `listen(max_listen_connections)`.
  5. If anything fails later in `Start()`, unlink `created_unix_socket_path_` during rollback.
- **Peer address & logging:**
  - UDS connections pass `peer_addr = "unix"` into `PgConnection::Serve`.
  - `main.cpp` emits:
    `server_started host={} port={} unix_socket="{}" io_threads={} data_dir="{}" ...`
    (retaining `server_started ... port=<N>` so all existing regex matchers in `conftest.py` and `wire_runner.py` work unchanged).

### 5.4 Eliminating `parallel_group` & Lazy Idle-in-Transaction Timer

In `src/server/wire/pg_connection.cpp`:
- Remove `#include <asio/experimental/awaitable_operators.hpp>` and `using namespace asio::experimental::awaitable_operators;`.
- Introduce a lightweight per-connection `IdleTimerState` (allocated once per connection via `std::shared_ptr<IdleTimerState>`, accessed strictly on the connection's reactor thread — zero locks):
  ```cpp
  struct IdleTimerState {
    explicit IdleTimerState(const asio::any_io_executor& exec) : timer(exec) {}
    asio::steady_timer timer;
    std::chrono::steady_clock::time_point armed_deadline =
        std::chrono::steady_clock::time_point::max();
    std::chrono::steady_clock::time_point desired_deadline =
        std::chrono::steady_clock::time_point::max();
    bool timer_armed = false;
    bool waiting_for_read = false;
    bool timed_out = false;
    bool closed = false;
  };
  ```
- **Hot path (`idle_timeout_ms == 0`):**
  - Set `idle_state->waiting_for_read = true; idle_state->desired_deadline = time_point::max();`
  - Directly `auto msg_res = co_await wire_async::ReadMessage(*conn.stream_);`
  - Set `idle_state->waiting_for_read = false;`
  - Zero timer syscalls, zero `parallel_group`, zero `wait_handler`.
- **In-transaction path (`idle_timeout_ms > 0`, including CLI's 300s default):**
  - Compute `desired = steady_clock::now() + std::chrono::milliseconds(clamped_ms);`
  - Set `idle_state->waiting_for_read = true; idle_state->desired_deadline = desired;`
  - Call `ArmLazyIdleTimer(idle_state, weak_stream)`:
    - If `!idle_state->timer_armed || desired < idle_state->armed_deadline`:
      - Set `idle_state->timer_armed = true; idle_state->armed_deadline = desired;`
      - `idle_state->timer.expires_at(desired);`
      - `idle_state->timer.async_wait([weak_state, weak_stream](const asio::error_code& ec) { ... });`
      - Inside callback: if `ec` (cancelled) or state expired or `state->closed`, return. Otherwise set `state->timer_armed = false;`. Check `now = steady_clock::now()`:
        - If `state->waiting_for_read && state->desired_deadline != max && now >= state->desired_deadline`: set `state->timed_out = true;` and if `auto s = weak_stream.lock()`, call `s->CancelSocket()`.
        - Else if `state->desired_deadline != max`: re-arm for `state->desired_deadline` (covers sliding deadline when connection was active in between).
        - Else: remain disarmed until next `idle_timeout_ms > 0` read.
  - Directly `auto msg_res = co_await wire_async::ReadMessage(*conn.stream_);`
  - Immediately clear `idle_state->waiting_for_read = false; idle_state->desired_deadline = time_point::max();` — **without cancelling `timer`**.
  - Check in priority order after `ReadMessage` returns:
    1. `stop_requested` → disconnect (`"shutdown"`).
    2. `session_->activity()->IsTerminated()` → `AbortForTerminationAsync()` + `FATAL 57P01`.
    3. `idle_state->timed_out` → `OnIdleInTransactionTimeoutAsync()` + `FATAL 25P03`.
    4. Otherwise handle `msg_res` normally.
- **`SetTerminateCallback` simplification:**
  - Posts `[weak_stream]() noexcept { if (auto s = weak_stream.lock()) s->CancelSocket(); }` directly onto the connection's reactor executor (`exec`), eliminating `wake_timer->cancel()` from termination callback.
- **Teardown:**
  - Connection `ScopeExit` sets `idle_state->closed = true` and calls `idle_state->timer.cancel()` once.

### 5.5 Slimming `RunOnScheduler` & Lock-Free `InflightWireTaskTracker`

1. **Lock-free `InflightWireTaskTracker` (`src/server/wire/pg_connection.hpp`):**
   - Replace mutex-protected `Enter()`/`Leave()` with:
     - `std::atomic<uint64_t> inflight_{0};`
     - `std::atomic<bool> waiting_{false};`
     - `Enter()`: `inflight_.fetch_add(1, std::memory_order_relaxed);`
     - `Leave()`:
       ```cpp
       if (inflight_.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
           waiting_.load(std::memory_order_acquire)) {
         std::lock_guard<std::mutex> lk(mu_);
         cv_.notify_all();
       }
       ```
     - `WaitDrained()`: acquires `mu_`, sets `waiting_.store(true, std::memory_order_release)`, waits on `cv_` until `inflight_.load(std::memory_order_acquire) == 0`, resets `waiting_.store(false, std::memory_order_relaxed)`.
   - Zero mutex acquisitions during normal query serving; strictly TSan-safe (the `acq_rel` on `inflight_` and `release`/`acquire` on `waiting_` with lock-guarded `cv_.wait` re-checking `inflight_ == 0` eliminates missed wakeups).
2. **Single-allocation `RunOnScheduler` (`src/server/wire/pg_connection.cpp`):**
   - Store `std::optional<Fn> work`, `std::exception_ptr ex`, and `std::optional<Ret> value` directly inside `TaskState` alongside `io_exec`, `io_work`, and `handler`.
   - On worker thread: execute `(*state->work)()`, write into `state->value`/`state->ex`, call `state->work.reset()`, move `auto exec = std::move(state->io_exec);`, and `asio::post(exec, [state = std::move(state)]() mutable { auto h = std::move(state->handler); auto ex = std::move(state->ex); auto val = std::move(state->value); state.reset(); h(std::move(ex), std::move(val)); });`, then clear local `exec = Exec{};` strictly before `leave_tracker` calls `tracker->Leave()`.
   - Eliminates the second `std::make_shared<Handler>` allocation on every single SQL statement (cuts per-statement heap allocations in `RunOnScheduler` by 50%).
3. **Eliminate redundant `Result<FrontendMessage>` double-move:**
   - Avoid wrapping `Result<FrontendMessage>` in `std::optional` and moving it again into a separate `msg_res` variable inside `PgConnection::Serve`'s main loop.

### 5.6 Wire Benchmark Expansion & Native `bench.py profile wire`

#### New Layer 3 Wire Cases (`benchmarks/lib/wire_runner.py`)
Add 5 new cases to `_WIRE_CASES` (preserving all 7 existing case IDs for baseline continuity):
1. `wire/pgbench_pk_select_prepared_c32` — TCP, `prepared`, `c=32`, `sync_wal=False`, `sampling_rate=0.1`
2. `wire/pgbench_oltp_rw_async_c32` — TCP, `prepared`, `c=32`, `sync_wal=False`, `sampling_rate=0.5`
3. `wire/pgbench_pk_select_uds_c4` — UDS (`-h <uds_dir>`), `prepared`, `c=4`, `sync_wal=False`, `sampling_rate=0.1`
4. `wire/pgbench_pk_select_uds_c16` — UDS (`-h <uds_dir>`), `prepared`, `c=16`, `sync_wal=False`, `sampling_rate=0.1`
5. `wire/pgbench_oltp_rw_uds_c16` — UDS (`-h <uds_dir>`), `prepared`, `c=16`, `sync_wal=False`, `sampling_rate=0.5`

- **UDS directory handling in `wire_runner.py`:**
  - Create a short temporary directory under `/tmp` (via `tempfile.mkdtemp(prefix="rsql_uds_")`, ~20 chars, guaranteed well under macOS's 104-byte `sun_path` limit) passed via `--unix-socket-dir <uds_dir>` when any UDS case is selected (and `--unix-socket-dir ""` when no UDS case is selected), cleaned up in a `finally` block.
- **`pgbench` client thread count (`-j`):**
  - Ensure `-j` scales appropriately at `c32` (`min(case.clients, max(4, min(8, os.cpu_count() or 4)))` in `full` mode; bounded in `safe` mode) so `pgbench` client threads do not artificially bottleneck Multi-Reactor server measurements.

#### Native `bench.py profile wire` (`benchmarks/lib/profiler.py`, `benchmarks/bench.py`)
- Extend `bench.py profile <layer> <filter>` (preserving the existing positional `<filter>` CLI grammar tested in `benchmarks/tests/test_supervisor_and_wire.py`) to accept `micro | macro | wire` (requiring `rocksql-server` binary for `wire`).
- For `layer == "wire"`:
  1. Resolve matching `_WireCaseSpec` from `wire_runner.py` using `filter_regex` (must match a `pgbench` case; if multiple match, profile the first match and print which case was selected).
  2. Start `_ManagedWireServer` (reusing `.data_cache` if initialized or initializing `wire_accounts` for `scale`), passing `--unix-socket-dir` for UDS cases.
  3. Launch `pgbench` in the background for `duration_sec + 2` seconds (`-c`, `-j`, `-M`, `-f`, TCP or UDS `-h`), wait `1.0s` for steady state, attach macOS `/usr/bin/sample` or Linux `perf` to `rocksql-server`'s PID for `duration_sec`, save raw trace to `benchmarks/results/profiles/<ts>_<slug>.txt`.
  4. Parse and print:
     - `pgbench` TPS & average latency during capture
     - **Per-thread role CPU breakdown** (`Reactor / io_thread` vs `Worker / CooperativeScheduler` vs `rocksdb_bg` vs `main`) on macOS `/usr/bin/sample` — accurately classifying threads by inspecting the thread's root/entry frame (`PgServer` / `asio::detail::scheduler::run` vs `CooperativeScheduler`) so worker lambdas calling `asio::post` are never misclassified as reactor threads! *(Design call: Linux `perf` continues using `perf report --stdio -n --no-children` to report TPS + Top-15 self-sampled frames and gracefully omits the call-graph per-thread breakdown.)*
     - **Top-15 self-sampled hot C++ frames** highlighting `[rocksql]`.

---

## 6. Verification & Testing Strategy

- **Unit tests (`tests/unit/`):**
  - `common_test.cpp` & `logging_cli_test.cpp`: default port `7654`, `--io-threads` / `ROCKSQL_IO_THREADS` parsing & `[0, 64]` range validation, `--unix-socket-dir` / `ROCKSQL_UNIX_SOCKET_DIR` default `"/tmp"` in CLI, empty string disables UDS.
  - `asio_server_test.cpp`:
    - Multi-Reactor (`io_threads=1`, `io_threads=4`, auto `io_threads=0`) concurrent TCP connections, `max_connections` enforcement across shards, `GetWireIoStats()` aggregation across shards, `Stop()` + restart on same `Database`, `idle_in_transaction_session_timeout` firing accurately (short 50ms timeout & sliding deadline under active txn), `pg_terminate_backend` waking idle read, `CancelRequest` across shards.
    - Unix Domain Socket: listen on `<short_tmp>/.s.PGSQL.<bound_port>`, connect via `AF_UNIX`, execute Simple & Extended queries, verify socket unlinked on `Stop()`, verify stale dead socket recovery (`unlink` + rebind), verify live socket collision fails without unlinking, verify `sun_path` overflow (>104 bytes) fails cleanly, verify non-socket regular file is never unlinked.
- **E2E tests (`tests/e2e/test_wire_protocol.py`):**
  - Verify `psql` / `psycopg` connecting over UDS (`host=<unix_socket_dir>`) including default `/tmp` UDS and explicit `--unix-socket-dir ""` disabling UDS.
  - Verify `idle_in_transaction_session_timeout` and `pg_terminate_backend` E2E parity.
- **Sanitizers & static checks:**
  - `asan-ubsan` and `tsan` targeted runs on `asio_server_test` and `extended_wire_test` (specifically verifying lock-free `InflightWireTaskTracker`, multi-reactor `Stop()` teardown, and lazy idle timer).
  - `python3 scripts/check_layer_deps.py` (0 SCCs), zero compiler warnings (`-Wall -Wextra -Wpedantic`).
- **Python benchmark unit tests:**
  - `benchmarks/tests/test_supervisor_and_wire.py`: test new UDS/`c32` `_WIRE_CASES`, `profile wire` thread-role parser and CLI validation, `ruff check` + `ruff format --check`.
- **Before/After Benchmark Verification:**
  - Run `benchmarks/bench.py run --suite wire --scale quick --compare opt-auto-workmem` and `benchmarks/bench.py profile wire pgbench_oltp_rw_async_c16` to quantify Multi-Reactor, lazy-timer, `RunOnScheduler`, and UDS gains.

---

## 7. Left to the Builder

- Exact internal helper function names and file-local anonymous namespace organization inside `pg_server.cpp` and `pg_connection.cpp`.
- Exact formatting details of `bench.py profile wire`'s per-thread role summary table.
- Commit grouping boundaries following RockSQL's conventional-commit style (granular logical commits, no vague `phase` messages).
