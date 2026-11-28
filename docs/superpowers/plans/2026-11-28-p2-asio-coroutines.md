# P2 Implementation Plan: Standalone Asio + C++20 Coroutines + Worker Pool

> **For agentic workers:** Executing natively per user approval ("ok，挺不错"), followed by full CTest verification and independent whole-branch review.

**Goal:** Migrate RockSQL's PostgreSQL v3 network server to standalone `Asio` C++20 coroutines (`asio::awaitable`) with a dedicated `asio::thread_pool` for blocking `Session` execution.

**Tech Stack:** C++20 coroutines, standalone `asio` (vcpkg), `fmt`, `spdlog`, `CLI11`, GoogleTest.

**Spec:** `docs/superpowers/specs/2026-11-28-p2-asio-coroutines-design.md`

## Review Focus
1. Cross-thread `BEGIN` -> `COMMIT` / `ROLLBACK` / disconnect on `worker_pool_` must have zero POSIX `pthread_rwlock` thread-affinity UB (`SharedGate`).
2. `PgServer::Stop()` while clients are idle in `async_read` OR mid-query in `worker_pool_` must neither hang nor release `io_context` before all coroutines destroy their `Session`s.
3. `--max-connections` enforcement must reject excess connections cleanly without leaking sockets or corrupting `active_connections_`.
4. `ServeClientFdForTest(fd, pid)` must leave caller's `fd` open on return (`::dup(fd)` + `FD_CLOEXEC`) and execute the real async coroutine loop.
5. Zero `<asio.hpp>` leakage outside `src/server/*` and 0 compiler warnings under `-Wall -Wextra -Wpedantic`.

---

### Task 1: Dependencies, CLI Knobs & `SharedGate`
- Add `"asio"` to `vcpkg.json`; `find_package(asio CONFIG REQUIRED)` + private link `asio::asio` in `CMakeLists.txt`.
- Add `worker_threads` / `max_connections` to `DbConfig`, `cli_config.cpp`, and `main.cpp`.
- Create `src/common/shared_gate.hpp` and switch `Catalog::schema_lock_` + `Session::txn_schema_lock_` to `SharedGate`.

### Task 2: Decouple `PgWire` Codec & Add Async Coroutine Wire Transport
- Add `PacketBuffer::data()` / `Clear()` in `src/server/wire_codec.hpp`.
- Create `src/server/pg_wire_async.hpp` (`AsyncStream = asio::generic::stream_protocol::socket`, `AsyncReadStartup`, `AsyncReadMessage`, `AsyncSend*` coroutine functions) implemented in `src/server/pg_wire.cpp` sharing 100% of frame encoding/decoding helpers with the sync `PgWire` API.

### Task 3: Rewrite `PgConnection` & `PgServer` with C++20 Coroutines + Worker Pool
- Rewrite `src/server/pg_connection.{hpp,cpp}` as `asio::awaitable<void> PgConnection::Serve(...)` with `RunOnWorkerPool` offload for every `Session` operation.
- Rewrite `src/server/pg_server.{hpp,cpp}` with PIMPL hiding Asio types, single `io_context` reactor thread, `asio::thread_pool` worker pool, `--max-connections` guard, clean `work_guard_` shutdown, and `ServeClientFdForTest` using `::dup(fd)` over `asio::generic::stream_protocol::socket`.

### Task 4: Tests, Build, Full CTest Verification, Independent Review & Commit
- Add `tests/unit/asio_server_test.cpp` (testing `SharedGate`, `PgServer` concurrent connections, `--max-connections` limit, graceful shutdown during idle & active clients, plus update `logging_cli_test.cpp` for `--worker-threads` & `--max-connections`).
- Configure, build (0 warnings), run all 38 CTest suites (34 non-loopback + 4 live `psql` 18 E2E), run fresh whole-branch review, fix any findings, and commit on `main`.
