# P2 Design: Standalone Asio Networking, C++20 Coroutines, and Worker Pool Offload

**Date:** 2026-11-28  
**Scope:** Replace blocking POSIX `poll()` + thread-per-connection server in `src/server/` with standalone `Asio` + C++20 coroutines (`asio::awaitable<T>` / `co_await`) backed by a dedicated `asio::thread_pool` for SQL/RocksDB execution.

---

## 1. Intent & Goals

RockSQL's current `PgServer` spawns one OS thread per TCP client and manages raw POSIX `socket`/`poll`/self-pipe/`getaddrinfo`/`fcntl` state manually.

**Goals:**
- Adopt header-only standalone `asio` (`asio::asio`, privately linked to `rocksql_core` so `<asio.hpp>` never leaks into public headers or slows down unrelated compilation units).
- Run TCP accept and all client socket reads/writes asynchronously on a single `asio::io_context` reactor thread using C++20 coroutines (`asio::awaitable<void>` + `asio::as_tuple(asio::use_awaitable)`).
- Offload all blocking `Session` / RocksDB / vectorized execution onto a configurable `asio::thread_pool` (`--worker-threads`, default `max(4, hardware_concurrency)`), guaranteeing slow queries never stall the network I/O reactor while each connection still accesses its own `Session` strictly sequentially.
- Enforce a configurable connection limit (`--max-connections`, default `1024`, `0` = unlimited) in `AcceptLoop`.
- Replace `Catalog::schema_lock_`'s `std::shared_mutex` with a tiny thread-agnostic `SharedGate` so holding `Session::txn_schema_lock_` across `BEGIN`..`COMMIT` on different worker threads is 100% standard-compliant with zero POSIX thread-affinity UB.
- Keep existing `PgWire` synchronous fd unit tests (`pg_wire_test`, `m4_extended_wire_test`) passing without breakage, while routing `PgServer::ServeClientFdForTest` through the real Asio coroutine connection loop via `asio::generic::stream_protocol::socket`.

**Non-Goals:**
- TLS (`asio::ssl`) and idle connection timeouts are deferred to a later phase; the coroutine transport boundary leaves clean insertion points for both.

---

## 2. Concurrency & Shutdown Invariants

1. **Single-Threaded I/O Reactor (`io_context`):**
   - Owns `acceptor_` and the active client socket registry (`std::unordered_map<uint64_t, std::weak_ptr<AsyncStream>>`), accessed strictly on `io_thread_` with zero mutex contention.
   - Holds an `asio::executor_work_guard` released only once `stop_requested_ && !accept_running_ && active_connections_ == 0`, preventing premature `io_context::run()` exit while any coroutine is suspended on `worker_pool_`.
2. **Per-Connection Coroutine & Worker Pool Offload:**
   - Each connection coroutine runs `co_await` sequentially: read frame -> `co_await RunOnWorkerPool(worker_pool_, ...)` -> write response.
   - `Session` is created and destroyed inside the connection coroutine (never accessed concurrently), and its `txn_schema_lock_` uses thread-agnostic `SharedGate`.
3. **Deterministic Shutdown (`PgServer::Stop()`):**
   - Sets `stop_requested_ = true` and posts a shutdown handler onto `io_context` that closes `acceptor_` and calls `shutdown(both)` + `close()` on every active client socket.
   - Joins `io_thread_` (waits for `AcceptLoop` and every active connection coroutine—including any in-flight `RunOnWorkerPool` call—to unwind completely), then joins `worker_pool_`.
   - Guarantees `Database*` is never touched after `Stop()` returns.

---

## 3. Verification
- New unit/integration tests covering `--worker-threads` / `--max-connections` CLI options, `SharedGate` cross-thread acquire/release and writer fairness, concurrent coroutine connections with worker-pool offload, `--max-connections` rejection, and graceful `PgServer::Stop()` with active idle and running clients.
- All 37+ CTest suites (including `pg_wire_test`, `m4_extended_wire_test`, and 4 live `psql` 18 E2E suites) passing with 0 compiler warnings under `-Wall -Wextra -Wpedantic`.
