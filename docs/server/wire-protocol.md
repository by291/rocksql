# PostgreSQL v3 Wire Protocol

All networking and PostgreSQL v3 wire framing live strictly inside `src/server/wire/` (`PgServer`, `PgConnection`, `PgWire`, `WireCodec`). `PgServer` hides all Asio types behind a PIMPL (`PgServer::Impl`), confining `<asio/...>` to 7 files and `server/wire/*` strictly to `src/server/wire/` and `src/main.cpp` (Rules 2j and 2k).

Related documentation:
- [Server Lifecycle](./server-lifecycle.md)
- [Extended COPY Protocol](./copy-protocol.md)
- [Transactional LISTEN/NOTIFY](./listen-notify.md)
- [Cooperative MLFQ Scheduler](../runtime/scheduler.md)
- [SQL Reference](../query/sql-reference.md)

---

## 1. Multi-Reactor Asio C++20 Coroutine Topology (`src/server/wire/pg_server.{hpp,cpp}`)

```text
                              Reactor 0 (rsql-io-0)
                  ┌──────────────────────────────────────────┐
                  │ TcpAcceptLoop()   +   UnixAcceptLoop()   │
                  │  • IPv4-first TCP       • .s.PGSQL.<port>│
                  │  • FD_CLOEXEC, SO_NOSIGPIPE, TCP_NODELAY │
                  │  • Global CAS on active_connections_     │
                  │  • Round-robin NextTargetShard()         │
                  └────────┬───────────────────────┬─────────┘
             async_accept(*shard.io_ctx) + asio::post(DispatchAcceptedSocket)
                           ▼                       ▼
     ┌───────────────────────────────┐   ┌───────────────────────────────┐
     │ ReactorShard[0] (alignas(128))│ … │ ReactorShard[N-1] (alignas)   │
     │  • asio::io_context(1)        │   │  • asio::io_context(1)        │
     │  • work_guard (FIFO release)  │   │  • work_guard (FIFO release)  │
     │  • active_sockets_ (no mutex) │   │  • active_sockets_ (no mutex) │
     │  • WireIoCounters (alignas)   │   │  • WireIoCounters (alignas)   │
     │  • InflightWireTaskTracker    │   │  • InflightWireTaskTracker    │
     └───────────────────────────────┘   └───────────────────────────────┘
```

- **Per-Reactor `asio::io_context(1)` Shards**: `PgServer` spawns `N` independent `alignas(128)` `ReactorShard`s (`rsql-io-0` .. `rsql-io-(N-1)`), where `io_threads == 0` auto-resolves to `clamp(hw_cores / 2, 1, 4)` (explicit cap `64`). Reactor 0 owns both TCP and optional UDS acceptors and constructs each accepted socket directly on the round-robin target shard's `io_context` (`zero` fd-migration syscalls), pinning every connection to one reactor thread for its entire lifetime with zero lock contention on `active_sockets_` or `WireIoCounters`.
- **`BufferedAsyncStream` (`pg_wire_async.hpp`)**: Wraps `asio::generic::stream_protocol::socket` (uniform across TCP and `AF_UNIX`) with an `8 KiB` read lookahead buffer (`TryReadBufferedMessage()`), an `8 KiB` coalesced write buffer (`PacketBuffer`), zero-byte `WaitReadable()` for async `NOTIFY` push, and `asio::as_tuple(asio::use_awaitable)` so normal EOFs and resets never throw exceptions.
- **`PgWire` & `WireCodec` (`pg_wire.{hpp,cpp}`, `wire_codec.{hpp,cpp}`)**: Bounds-checked `PayloadReader` (every truncation or trailing byte returns `08P01 PROTOCOL_VIOLATION` while preserving stream alignment) with defensive packet-size caps (`kMaxStartupPacketLen = 64 KiB`, `kMaxMessageLen = 16 MiB`).

### 1.1 Unix Domain Socket Startup Validation (`OpenUnixAcceptor`)

When `--unix-socket-dir` is non-empty (default `"/tmp"` in CLI, `""` in embedded `DbConfig{}`), `PgServer::Start()` executes a 5-step validation and stale-socket recovery protocol:
1. **Bind TCP first**: Resolves OS-assigned `bound_port_` when `port == 0` to form `<unix_socket_dir>/.s.PGSQL.<bound_port_>`.
2. **Directory & `sun_path` bounds check**: Enforces `< 104` bytes on macOS / `< 108` bytes on Linux.
3. **`lstat()` protection**: Never follows symlinks and never unlinks non-socket paths.
4. **Non-blocking `AF_UNIX` `connect()` probe**: If a live listener answers (`0`, `EAGAIN`, `EINPROGRESS`, `EISCONN`), fails startup (`address_in_use`) without unlinking; only `ECONNREFUSED` proves a stale socket inode and safely `::unlink()`s it before rebinding.
5. **Bind, `chmod 0700`, listen & rollback**: Sets `FD_CLOEXEC`, restricts socket permissions to owner-only (`0700`), and records `created_unix_socket_path_` for clean unlink on failure or `Stop()`.

### 1.2 Deterministic `PgServer::Stop()` & Lock-Free `InflightWireTaskTracker`

`PgServer::Stop()` executes 7 ordered phases under `lifecycle_mu_`:
1. Sets `stop_requested_` and calls `SessionRegistry::CancelAllForShutdown()` to unwind blocked workers immediately.
2. Closes TCP and UDS acceptors on Reactor 0.
3. **FIFO cross-reactor handoff guard**: Only once both accept loops exit does Reactor 0 post `InitiateClientShutdownOnShard(i)` onto shards `0..N-1`, guaranteeing all prior accept-time `DispatchAcceptedSocket` posts run first.
4. Joins all reactor threads `0..N-1`.
5. Calls `InflightWireTaskTracker::WaitDrained()` on every shard (lock-free atomic hot path with symmetric `seq_cst` Dekker notification) before destroying shard `io_context`s.
6. Unlinks `<unix_socket_dir>/.s.PGSQL.<port>`.
7. Folds shard `WireIoCounters` into `retired_io_stats_` without stopping `Database`'s shared `CooperativeScheduler`.

---

## 2. Reactor-to-Scheduler Offload & Lazy Idle Timers

- **Single Shared `CooperativeScheduler`**: `PgConnection::RunOnScheduler()` offloads blocking SQL, RocksDB, catalog, and `LockManager` calls via `asio::async_initiate` + `scheduler.TrySubmit()`, posting completion back onto the connection's `io_exec` using a single bundled `TaskState` allocation.
- **MLFQ Admission Routing**:
  - `WorkloadTier::L0_TXN_CONTROL` (`bypass_queue_cap = true`): explicit transaction control (`COMMIT`/`ROLLBACK`/`SAVEPOINT`), in-transaction statements/extended ops, and disconnect/idle-timeout aborts.
  - `WorkloadTier::L0_OLTP` (`bypass_queue_cap = false`): idle queries (`QUEUE_FULL` returns structured SQLSTATE `53300` without dropping TCP).
  - Active streaming continuations (`2..N` batches) dispatch at the stream's live demoted tier with `bypass_queue_cap = true`.
- **Lazy Idle Timer (`IdleTimerState`)**: Replaces per-message `parallel_group` timer cancel/re-arm churn with a single-threaded per-connection struct:
  - When `idle_in_transaction_session_timeout == 0`: zero timer syscalls.
  - When `> 0` inside an open transaction: arms `steady_timer` only when `!timer_armed || desired_deadline < armed_deadline` and never cancels on normal read completion; stale firings are ignored via monotonic `timer_gen` or re-armed if the deadline slid forward.
  - Post-read wake priority: `stop_requested` -> `IsTerminated()` (`FATAL 57P01`) -> `idle_state->timed_out` (`FATAL 25P03`) -> normal message dispatch.

---

## 3. Wire Protocol State Machine (`pg_connection.cpp`, `pg_connection_copy_notify.cpp`)

`PgConnection` separates core startup/Simple/Extended handling (`pg_connection.cpp`) from `COPY` and async `NOTIFY` loops (`pg_connection_copy_notify.cpp`, sharing private helpers via `pg_connection_internal.hpp`).

### 3.1 Startup & Cancellation Handshake

```text
  Client                                                PgConnection::Serve
    │                                                            │
    ├── [len=8, code=80877103] SSLRequest ──────────────────────▶│
    │◀───────────────────────────── 'N' (SSL disabled, loops) ───┤
    ├── [len=8, code=80877104] GSSENCRequest ───────────────────▶│
    │◀───────────────────────────── 'N' (GSS disabled, loops) ───┤
    │                                                            │
    │  (Alternate: CancelRequest [len=16, code=80877102,         │
    │   pid, secret_key] -> SessionRegistry::Cancel -> close)    │
    │                                                            │
    ├── [len, code=196608] StartupMessage (user, database, ...) ▶│
    │◀───────────────────────────── 'R' AuthenticationOk ────────┤
    │◀───────────────────────────── 'S' ParameterStatus (...) ───┤
    │◀───────────────────────────── 'K' BackendKeyData(pid,key) ─┤
    │◀───────────────────────────── 'Z' ReadyForQuery ('I') ─────┤
```

Whenever `Session`'s effective `TimeZone` changes, `SyncReportedTimeZone()` emits an asynchronous `ParameterStatus('TimeZone', ...)` (`'S'`) frame. Fatal `25P03` and `57P01` errors offload transaction abort at `L0_TXN_CONTROL`, emit one `FATAL` `ErrorResponse` (`'E'`) with **no** `ReadyForQuery`, and close the socket.

### 3.2 Frontend Message Dispatch Matrix

| Frontend Tag | Message Struct | Server Handling & Reply Frames |
| :---: | :--- | :--- |
| `'Q'` | `SimpleQueryMsg` | Runs `Session::ExecuteSimpleQueryFirstStep()`—fusing stream open + first statement + first batch into **1 scheduler hop** for single-statement queries—drains remaining batches/statements (or delegates to `RunCopyInLoop` / `RunCopyOutLoop`), and emits trailing `'A'` notifications (if `IDLE`) + `'Z'`. |
| `'P'` | `ParseMsg` | `Session::Parse()` acquires transient `SHARE` MDL, binds/infers `$1..$n` types, caches `CachedParseBind` for run #1 reuse; replies `'1'` (`ParseComplete`). |
| `'B'` | `BindMsg` | Decodes `param_values` via `DecodeBindParams()` and binds a `Portal`. When lookahead buffer already holds `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` (and statement is not `COPY`), fuses all 3–4 messages into **1 scheduler hop** and **1 coalesced `async_write`** (`ExecuteFusedBindExecuteSync`). Otherwise replies `'2'` (`BindComplete`). |
| `'D'` | `DescribeMsg` | `'S'` (statement): emits `'t'` (`ParameterDescription`) + `'T'` (`RowDescription`) or `'n'` (`NoData`). `'P'` (portal): emits `'T'` or `'n'`. |
| `'E'` | `ExecuteMsg` | Pulls bounded batches up to `max_rows` (`0` = unlimited) via `Session::ExecutePortalBatch()` (or runs `COPY` loop), emitting `'D'` frames followed by `'C'` (`CommandComplete`), `'s'` (`PortalSuspended`), or `'I'` (`EmptyQueryResponse`). |
| `'C'` | `CloseMsg` | Closes statement (`'S'`) or portal (`'P'`), releasing open iterators and updating plan-cache LRU; replies `'3'` (`CloseComplete`). |
| `'H'` | `FlushMsg` | Flushes outbound buffer immediately without resetting Extended Query error state. |
| `'S'` | `SyncMsg` | Clears `in_extended_error_`, calls `Session::Sync()`, emits `TimeZone` sync + `'A'` notifications (if `IDLE`) + `'Z'` (`ReadyForQuery`), and flushes. |
| `'d'`/`'c'`/`'f'` | `CopyData` / `CopyDone` / `CopyFail` | Handled inside `RunCopyInLoop` (see [Extended COPY Protocol](./copy-protocol.md)); rejected with `08P01` outside active COPY IN. |
| `'X'` | `TerminateMsg` | Clean disconnect, offloading active txn abort if needed. |

**Extended Query Pipelined Error Recovery**: After any error in `Parse`/`Bind`/`Describe`/`Execute`/`Close`, `EmitExtendedError()` emits one `ErrorResponse` (`'E'`) and sets `in_extended_error_ = true`. Subsequent pipelined Extended Query frames are discarded silently until `Sync` (`'S'`) clears the flag and emits `'Z'`.

---

## 4. Streaming `Portal` Execution, Backpressure & Fused Point Serialization

```text
  Fused OLTP Point Path (Bind + Describe('P') + Execute(0) + Sync in 1 socket read):
    ReactorShard ──(1 RunOnScheduler hop)──▶ Worker: Bind -> Describe -> ExecutePointSelect
                                                   -> scope.Commit() -> PgWireBatchSink
                                                   -> Sync()
    ReactorShard ◀──(1 coalesced async_write: '2' + 'T' + 'D' + 'C' + 'Z')──┘

  Large / Cursor Streaming Path (Execute(max_rows = M) or > 64 KiB / 4096 rows):
    loop until finished or suspended:
      ReactorShard ──(worker hop at live stream tier)──▶ ExecutePortalBatch(PgWireBatchSink)
                                                        (yields at 4096 rows or 64 KiB)
      ReactorShard ◀── async_write('D'...) [socket backpressure suspends coroutine] ──┘
    if max_rows reached before EOF: emit 's' (PortalSuspended); portal holds 0 pool threads
```

- **Worker-Side Zero-Boxing Serialization (`PgWireBatchSink`) & Pure-`DataChunk` Wire Path**: In `0.2.0`, PG Wire runs strictly on `DataChunk` end-to-end (legacy row-major wire fallback removed; see `CHANGELOG.md`). `SHOW`, `EXPLAIN`, and `KvDirectPlan` emit `DataChunk`s directly into `PgWireBatchSink` inside `CooperativeScheduler` workers with zero `Value` boxing and zero formatting CPU on reactor threads. Embedded C++ callers can likewise consume zero-boxing batches via `Session::ExecuteChunks()`.
- **`server_version` & `ParameterStatus`**: Reports `server_version = "16.0 (RockSQL 0.2.0)"` (matching `SHOW server_version` and `version() = "PostgreSQL 16.0 (RockSQL 0.2.0)"`). All 78 GUCs (79 lookup keys) and Unix Domain Sockets (`--unix-socket-dir`, default `"/tmp"`) are supported natively.
- **Bounded Yield & Backpressure**: Yields back to `PgConnection` at `4,096` rows or `64 KiB`; suspended portals hold **0 scheduler threads** (`ParallelGather` Yield-on-Full ring buffers). Running another statement while a portal is suspended triggers `MaterializeSuspended*Portals()` to drain remaining rows into memory-tracked `DataChunk`s and release active `TxnIterator`s.
- **Fused Point Serialization (`PointDirectSink`)**: Commits `scope.Commit()` **strictly before** emitting wire frames (ensuring clean `ErrorResponse` on `40001` commit conflicts) and serializes the single row with zero `PipelineExecutor` or `DataChunk` allocation.

---

## 5. Client Interoperability (`psql` & `psycopg3`)

- **`psql`**: All interactive meta-commands (`\dt`, `\d <table>`, `\d+`, `\di`, `\dv`, `\ds`, `\dn`, `\df`, `\du`, `\dX`, `\copy`, `\bind`) work out of the box via the **44 virtual `pg_catalog` relations** (including `pg_inherits`, `pg_partitioned_table`, `pg_am` with 9 rows, and **17 `rocksql_*` views**) in `VirtualCatalogRegistry` (see [Transactional Catalog](../storage/catalog.md) and [Observability](../operations/observability.md)).
- **`psycopg3` (`wire_codec.cpp`)**:
  - **Parameter formats (`param_formats`)**: Text format (`0`) works for all **18 concrete SQL types** (including `JSONPATH` OID `4072` and `GEOMETRY` OID `6010`); PostgreSQL binary parameter format (`1`) is additionally supported for `BYTEA`, `UUID`, `JSONB`, `TIMESTAMPTZ`, and `INTERVAL`. Binary format for other scalar/composite types returns `0A000`.
  - **Result formats (`result_formats`)**: Text format (`0`) only (`1` returns `0A000`). Use `%t` (`PyFormat.TEXT`) or default `binary=False` in `psycopg3`.
  - **TLS**: Because `SSLRequest` replies `'N'`, connect with `sslmode=disable` or default `prefer`.
