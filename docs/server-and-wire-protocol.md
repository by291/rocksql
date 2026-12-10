# RockSQL Server & Wire Protocol

`rocksql_server` (`src/server/`) is the top-level orchestration layer hosting the embedded `Database` engine, transactional `Session` state machine, Metadata Lock (MDL) planner, table-driven `GucRegistry`, `ResourceScheduler`, and the asynchronous C++20 coroutine PostgreSQL v3 TCP wire server (`PgServer`, `PgConnection`, `PgWire`, `WireCodec`). Every wire connection and embedded C++ session shares one storage engine, one catalog, one memory pool, and one cooperative MLFQ scheduler.

See also: [System Architecture](architecture.md), [Query Optimizer](query-optimizer.md), [Execution Engine](execution-engine.md), [Transactions and Concurrency](transactions-and-concurrency.md), [HTAP Governance and Scheduling](htap-governance-and-scheduling.md), [Catalog and DDL](catalog-and-ddl.md).

---

## Server Architecture Overview

```
                     PostgreSQL v3 Wire Clients (psql, psycopg3, JDBC, libpq)
                                               │
                                      TCP / AF_UNIX Socket
                                               ▼
  ┌───────────────────────────────────────────────────────────────────────────────────┐
  │  PgServer (src/server/wire/pg_server.{hpp,cpp}, Multi-Reactor Asio TCP + UDS)     │
  │   ├── Reactor 0: TCP + optional AF_UNIX (.s.PGSQL.<port>) AcceptLoops             │
  │   └── ReactorShard[0..N-1] (rsql-io-<idx>, independent io_context(1), alignas(128))│
  │        └── PgConnection (C++20 asio::awaitable<void> + lazy IdleTimerState)       │
  │             ├── BufferedAsyncStream (8 KiB read lookahead / 8 KiB coalesced write)│
  │             ├── PgWire / WireCodec (PacketBuffer, PayloadReader, PgWireBatchSink) │
  │             └── RunOnScheduler() ── single TaskState ──▶ asio::post(io_exec, ...) │
  └────────────────────────────────────────────┬──────────────────────────────────────┘
                                               │ Offload blocking SQL / RocksDB / MDL
                                               ▼
  ┌───────────────────────────────────────────────────────────────────────────────────┐
  │  ResourceScheduler ──▶ Unified CooperativeScheduler (4-Tier MLFQ, 1 Pool / DB)    │
  │   • L0_TXN_CONTROL (bypass cap)  • L0_OLTP (53300 backpressure)  • L1 / L2 streams│
  │   • Periodic gc_thread_ & auto_analyze_thread_ (L2_OLAP)                          │
  └────────────────────────────────────────────┬──────────────────────────────────────┘
                                               ▼
  ┌───────────────────────────────────────────────────────────────────────────────────┐
  │  Session (shared by wire connections & Database::CreateSession())                 │
  │   • SessionConfig (session / effective / reset_baseline + savepoint GUC stacks)   │
  │   • TxnStatementScope (RAII autocommit / explicit txn / safe-snapshot-before-MDL) │
  │   • MetadataLockPlanner + MdlExtractor + CachedStmtMdl + PlanCacheManager         │
  │   • SessionActivity (pg_stat_activity, cancel/timeout/terminate atomics)          │
  └────────────────────────────────────────────┬──────────────────────────────────────┘
                                               ▼
  ┌───────────────────────────────────────────────────────────────────────────────────┐
  │  Database (RocksEngine, RootMemoryPool, SpillEngine, TxnManager, Catalog,         │
  │            ColumnarManager, SessionRegistry, EngineTelemetryProvider)             │
  └───────────────────────────────────────────────────────────────────────────────────┘
```

---

## `Database` Lifecycle & Subsystem Wiring (`src/server/database.{hpp,cpp}`)

`Database` owns every persistent and runtime subsystem of a RockSQL node and implements `EngineTelemetryProvider` to back the live `pg_catalog.rocksql_*` monitoring views.

### Startup Sequence (`Database::Open`)

1. **Function registration & configuration normalization**: Registers built-in function binders (`EnsureBuiltinFunctionBindersRegistered`) and vectorized kernels (`EnsureBuiltinFunctionKernelsRegistered`). Clamps `work_mem_bytes` (`[64 KiB, 1 GiB]`, default `4 MiB`, auto-derived as `clamp(max_query_memory_bytes / 16, 4 MiB, 64 MiB)` when `total_memory_budget_bytes > 0` and `work_mem` is not explicitly overridden), `max_query_memory_bytes`, `max_parallel_workers_per_gather`, `temp_file_limit_bytes`, `spill_io_limit_bytes_per_sec`, `AUTO-ANALYZE` thresholds, and unified memory budgets:
   - When `total_memory_budget_bytes > 0` (clamped `[32 MiB, 144 GiB]`): reserves **10%** static OS/RocksDB reader headroom, **15%** RocksDB `WriteBufferManager` (`[4 MiB, 16 GiB]`), and **75%** shared elastic pool (`min_oltp_block_cache = 25%`, `max_block_cache = 50%`, `max_query_memory = 50%` within `[4 MiB, 64 GiB]`). Explicit `block_cache_bytes` overrides are validated strictly against the 90% usable ceiling.
2. **Core engine opening & recovery**:
   - Opens `RocksEngine` (4-CF UDT storage), `RootMemoryPool` (with elastic BlockCache resize hook), `SpillEngine` (`<data_dir>/tmp`), and `TxnManager` (recovers `global_ts_`, 3-stage group commit, `ChangeStream`, `LockManager`, `SsiManager`).
   - Loads `Catalog::Load()` from MVCC `cf_meta` and `StatsManager::LoadFromDisk()` from `cf_sys`.
   - Instantiates `SessionRegistry` and binds `SessionRegistry*`, `LockManager*`, and `SsiManager*` onto `Catalog` for virtual `pg_stat_activity` and `pg_locks`.
3. **Scheduler & columnar recovery**:
   - Resolves `ConcurrencyPolicy::Resolve()` and creates `ResourceScheduler` (constructs `CooperativeScheduler` with `lazy_start = true`, spawning zero OS threads yet).
   - Instantiates `ColumnarManager`, wires cross-subsystem callbacks (`SetColumnarDropCallback`, `SetOldestActiveReadTsCallback`, `SetPostCommitMutationCallback` driving `StatsManager` + `ColumnarManager::WakeSync()`, `SetPostCommitColumnarDdlCallback` coalescing multi-DDL replica transitions per `table_id`, and `SetPostAbortCallback`), and runs `ColumnarManager::RecoverOnOpen()`.
4. **Thread-safe maintenance launch**: Emits `spdlog::info("database_opened ...")` **strictly before** calling `ResourceScheduler::StartMaintenance()` so `spdlog`'s default logger initializes happens-before `pthread_create` for the periodic MVCC GC (`gc_thread_`) and `AUTO-ANALYZE` (`auto_analyze_thread_`) loops (TSan-clean).

### Graceful Teardown & Member Destruction Invariant (`~Database`)

Member declaration order in `Database` enforces reverse-order lifetime safety:

```
  engine_ ─▶ memory_pool_ ─▶ spill_engine_ ─▶ txn_manager_ ─▶ session_registry_
         ─▶ catalog_ ─▶ columnar_manager_ ─▶ resource_scheduler_ (destroyed FIRST)
```

`~Database()` executes four ordered shutdown phases before member destructors run:
1. Calls `resource_scheduler_->Stop()` (signals `gc_cancel_requested_` and `auto_analyze_stop_`, joins `auto_analyze_thread_` and `gc_thread_`, then stops `CooperativeScheduler`).
2. Clears all post-commit/abort/telemetry callbacks on `txn_manager_` and `catalog_`, and calls `catalog_->FlushDirtyMutationCounters()` to persist dirty `cf_sys["stats_mut:<tid>"]` records.
3. Calls `columnar_manager_->FlushAllReplicas()` and `columnar_manager_->Stop()` strictly before closing `ChangeStream`.
4. Closes `ChangeStream` and clears `memory_pool_->ClearElasticCacheHook()`.

---

## `Session` Architecture (`src/server/session*.{hpp,cpp}`)

`Session` is the per-connection SQL execution context shared identically by embedded C++ callers (`Database::CreateSession()`) and PostgreSQL v3 wire connections (`PgConnection`).

### Transaction State Machine (`Session::TxnState`)

| State | `ReadyForQuery` Byte | Statement Lifecycle & Error Transitions |
| :--- | :---: | :--- |
| **`IDLE`** | `'I'` | Each statement runs in an isolated autocommit MVCC transaction (`TxnStatementScope::Mode::IDLE_AUTOCOMMIT`). `COMMIT`/`ROLLBACK` are no-ops; `BEGIN` enters `IN_TXN` with zero upfront MDL locks. |
| **`IN_TXN`** | `'T'` | Explicit `BEGIN` block using lazy per-statement MDL under `active_txn_->txn_id()`. Surviving statement locks promote past `stmt_undo_mark` on `CommitStatement()`. Any parse, bind, plan, runtime, DDL, or disallowed `VACUUM`/`ANALYZE` (`0A000`) error rolls back only the failing statement and transitions to `FAILED_TXN`. |
| **`FAILED_TXN`** | `'E'` | Aborted block. Only `ROLLBACK`, `COMMIT` (treated identically to `ROLLBACK`), `COMMIT/ROLLBACK AND CHAIN`, or `ROLLBACK TO [SAVEPOINT] <name>` can exit or recover; all other valid commands fail with `25P02` (`in_failed_sql_transaction`). |

On session disconnect or destruction, `~Session()` explicitly calls `Catalog::AbortTxnOverlay()` **before** `TxnManager::Abort()` releases MDL/row locks in `LockManager`, ensuring woken waiters always observe cleaned-up catalog state.

### `SessionConfig` & `GucRegistry` (`src/server/session_config.hpp`, `src/server/guc_registry.{hpp,cpp}`)

`SessionConfig` manages three GUC layers (`SessionGucs`) plus default `TxnCharacteristics` (`IsolationLevel`, `AccessMode`, `deferrable`) in lockstep with savepoints:

- **`reset_baseline()` (`reset_gucs_`)**: Immutable startup defaults from `DbConfig` + connection startup parameters (`application_name`, `TimeZone`), restored by `RESET <guc>` / `RESET ALL`.
- **`session()` (`gucs_.session`)**: Persistent `SET` values surviving `COMMIT`.
- **`effective()` (`gucs_.effective`)**: Active values read by `BuildExecContext()` and `PlanCacheManager`. `SET LOCAL` updates only `effective`; `OnCommit()` promotes `effective = session`; `OnRollback()` restores the pre-`BEGIN` `GucFrame` (reverting both `SET` and `SET LOCAL`); `OnSavepoint()` / `OnRollbackToSavepoint(idx)` / `OnReleaseSavepoint(idx)` maintain `savepoint_gucs_` and `savepoint_session_chars_` in lockstep with `Transaction`.
- **Immutable snapshots**: `search_path_snapshot` and `timezone_spec` are maintained as `std::shared_ptr<const ...>` so `ExecContext` copies into suspended portals and parallel worker threads allocate zero memory and stay isolated if session GUCs mutate mid-portal.
- **Table-driven `GucRegistry`**: Declaratively indexes **49 GUC descriptors** (30 writable `USERSET`, 12 startup-read-only `POSTMASTER_RO` rejecting `SET` with `55P02`, and 7 `INTERNAL_RO` rejecting `SET` with `0A000`, plus `"time zone"` alias = 50 map keys) in an `ankerl::unordered_dense` map.

### `TxnStatementScope` (`src/server/txn_statement_scope.{hpp,cpp}`)

`TxnStatementScope` is a move-only RAII scope unifying statement transactions, MDL acquisition, and safe-snapshot ordering across `IDLE` autocommit queries, autocommit DDL, explicit `IN_TXN` statements, and streaming `Portal`s:

1. **Upfront read-only validation**: Checks `Session::CheckReadOnlyReject()` before taking locks or snapshots.
2. **Safe-snapshot-before-MDL invariant**: For `SERIALIZABLE READ ONLY DEFERRABLE`, begins the transaction and finishes `EnsureSafeSnapshot()` **strictly before** acquiring statement MDL so sleeping on `SsiManager::State::cv` holds zero MDL locks and cannot deadlock against concurrent RW DDL.
3. **Lock-free admin bypass**: In `IDLE` autocommit mode, read-only admin selects (`pg_locks`, `pg_stat_activity`, `pg_sleep`, `pg_cancel_backend`, etc.) bypass MDL and `EnsureSafeSnapshot()`.
4. **Streaming destruction invariant**: Inside `StreamingQueryState`, `TxnStatementScope` is declared **before** `std::unique_ptr<PipelineExecutor> executor` so reverse-order destruction closes all `TxnIterator`s before the owning `Transaction` commits or aborts.
5. **Safe `ADMIN_SHUTDOWN` (`57P01`) handling**: `Commit()` and `Fail()` copy needed pointers to the stack and disarm `*this` before calling `Session::AbortForTermination()` (which may erase `portals_` or `simple_stream_` and destroy the enclosing `StreamingQueryState`).

### `SessionActivity` (`src/common/session_activity.hpp`)

Each `Session` registers a shared `SessionActivity` entry in `Database::session_registry()` exposing backend PID, `secret_key`, user, database, `application_name`, client address, active query text, state (`active`/`idle`/`idle in transaction`), `txn_id`, `read_ts`, MLFQ `workload_tier`, and lock-free atomic flags driving `CancelRequest` / `pg_cancel_backend` (`57014`), `statement_timeout` (`57014`), `idle_in_transaction_session_timeout` (`25P03`), and `pg_terminate_backend` / server shutdown (`57P01`).

### Metadata Lock Planning (`MetadataLockPlanner`, `MdlExtractor`, `CachedStmtMdl`)

`src/server/mdl_extractor.{hpp,cpp}` and `src/server/metadata_lock_planner.{hpp,cpp}` provide deadlock-free DDL/DML coordination over the unified `LockManager` WFG:

- **Pre-bind AST extraction & global domain ordering**: `ExtractMdlTargets()` walks the unbound `ast::Statement` before `Binder::Bind()`, skips unshadowed virtual `pg_catalog` relations, merges conflicting modes with `EXCLUSIVE > SHARE`, and sorts canonically across the strict total domain order:
  ```
  SCHEMA (0) < TABLE (1) < INDEX (2) < SEQUENCE (3) < TYPE (4) < STATISTIC (5)
  ```
  Tables and views deliberately share `MdlObjectDomain::TABLE` (`RELATION` resource kind) to eliminate `CREATE TABLE` vs `CREATE VIEW` races and `TABLE <-> VIEW` AB-BA cycles.
- **Bounded closure acquisition (`AcquireClosureMdl`)**: Expands transitive dependencies across views, FK graphs, indexes, sequences, composite types, and extended stats in a peek-sort-lock-verify loop (max `8` retries). `ScopedLockOwnerGuard` wraps pre-`Begin` owner IDs so any failure releases locks immediately until `Transaction` adopts `owner_id`.
- **`READ COMMITTED` `out_verified_ddl_epoch` freshness loop**:
  ```
  for attempt in 0..8:
      owner_id = txn_mgr->AllocateLockOwnerId()
      AcquireStatementMdl(owner_id, stmt, ..., &verified_ddl_epoch)
        // verified_ddl_epoch sampled strictly BEFORE post-lock verify pass
      txn = txn_mgr->Begin(..., owner_id)
      if catalog->ddl_epoch() == verified_ddl_epoch: break
      txn_mgr->Abort(txn)
  // > 8 retries -> 40001 SERIALIZATION_FAILURE
  ```
  This guarantees the newly opened snapshot observes every DDL committed prior to MDL acquisition without starving waiters unblocked by a committing DDL.
- **Cached statement MDL (`CachedStmtMdl`)**: Prepared statements cache canonicalized `targets` + `PlanDependencySet` + `search_path` on `PlanCacheState::cached_stmt_mdl` strictly when `cat_view.ddl_epoch() == pre_lock_ddl_epoch` across the entire acquire + fingerprint window (closing pre/mid/post-walk shadowing TOCTOU races). Hits validate in one atomic `ddl_epoch` check, acquire `cached.targets`, and re-verify `verified_ddl_epoch` post-lock (rolling back to `CaptureUndoMark` on concurrent invalidation). Post-bind DML sequence MDL (`AcquirePostBindDmlSequenceMdl`, honoring `TABLE < SEQUENCE`) locks `IDENTITY` and `DEFAULT nextval(...)` sequences.

---

## `ResourceScheduler` & `CooperativeScheduler` Offload (`src/server/resource_scheduler.{hpp,cpp}`)

RockSQL operates a **single shared `CooperativeScheduler`** per `Database` serving wire connections, intra-query parallel pipelines/gathers, and background `L2_OLAP` `AUTO-ANALYZE`:

- **Zero second thread pool**: `PgServer` borrows `db_->resource_scheduler()->scheduler()` directly, optionally applies explicit `worker_threads` / `max_worker_threads` overrides via `ReconfigureLimits()`, and calls `EnsureStarted()`. `PgServer::Stop()` drains active wire tasks across every reactor shard via per-shard lock-free `InflightWireTaskTracker::WaitDrained()` without stopping `Database`'s `CooperativeScheduler`.
- **Reactor-to-scheduler bridge (`RunOnScheduler`)**: Inside `PgConnection`, blocking SQL, RocksDB, catalog, and `LockManager` calls offload from the connection's assigned Asio `io_context` reactor via `asio::async_initiate` + `scheduler.TrySubmit()`, posting completion back to `io_exec` via `asio::post(...)`. A single bundled `TaskState` (holding `work`, `handler`, `ex`, `value`, `io_exec`, and `io_work` in one heap allocation) clears user work and releases all worker-side Asio handles strictly before calling `InflightWireTaskTracker::Leave()` (lock-free atomic hot path with Dekker `seq_cst` drain notification).
- **Admission & MLFQ tier routing**:
  - **`WorkloadTier::L0_TXN_CONTROL`** (`bypass_queue_cap = true`): Explicit transaction control (`COMMIT`, `ROLLBACK`, `ABORT`, `END`, `SAVEPOINT`, `RELEASE`), statements inside `IN_TXN`/`FAILED_TXN`, in-transaction `Parse`/`Bind`/`Describe`/`Close`, and disconnect/idle-timeout abort cleanups. Ensures lock holders are never starved by admission caps.
  - **`WorkloadTier::L0_OLTP`** (`bypass_queue_cap = false`): Idle queries. When the scheduler queue is saturated (`QUEUE_FULL`), `RunOnScheduler` emits structured SQLSTATE `53300` (`too_many_connections`) instead of dropping the client TCP connection.
  - **Streaming continuations** (batches `2..N` of Simple Query or Extended Execute): Dispatched at the stream's live runtime-demoted tier (`ActiveStreamWorkloadTier()` / `PortalWorkloadTier()`) with `bypass_queue_cap = true` so active streams neither abort mid-stream with `53300` nor hijack `L0_TXN_CONTROL`.

---

## Asio C++20 Coroutine Multi-Reactor Server & Wire Isolation (`src/server/wire/`)

All networking and PostgreSQL v3 framing live strictly inside `src/server/wire/`:

- **Compile-firewall confinement**: `PgServer` hides all Asio types behind a PIMPL (`PgServer::Impl`); `<asio/...>` and `server/wire/*` never leak into `pg_server.hpp`, `pg_wire.hpp`, `Session`, `Database`, `ResourceScheduler`, or `CooperativeScheduler` (enforced by `scripts/check_layer_deps.py`).
- **Multi-Reactor `PgServer` (`pg_server.{hpp,cpp}`)**: Runs `N` independent `ReactorShard`s (`--io-threads`, default `0` → auto `clamp(hw_cores / 2, 1, 4)`, POSIX thread names `rsql-io-<idx>`), each owning a dedicated `asio::io_context(1)`, uncontended `active_sockets_` map, `alignas(128)` `WireIoCounters`, and per-shard lock-free `InflightWireTaskTracker`. Reactor 0 runs async accept coroutines for IPv4/IPv6 TCP (default port `7654`, supporting `port = 0` ephemeral ports) and optional Unix Domain Sockets, accepting directly onto round-robin target shard `io_context`s (`async_accept(*shard.io_ctx, ...)`) with zero fd-migration syscalls. Enforces `max_connections` (default `1024`) across all shards via an atomic CAS slot counter (`active_connections_`), applies `SO_NOSIGPIPE`/`SIGPIPE` suppression, and exposes aggregated `WireIoStats` (`read_syscalls`, `write_syscalls`, `scheduler_hops`, `fused_pipeline_hops`) persisted across `Stop()`/`Start()` cycles plus `ServeClientFdForTest()` over `AF_UNIX` `socketpair()`.
- **PostgreSQL-compatible Unix Domain Socket listener (`--unix-socket-dir`)**: When non-empty (standalone CLI default `"/tmp"`, embedded `DbConfig{}` default `""`), binds `<dir>/.s.PGSQL.<bound_port>` after TCP bind with `sun_path` length validation (macOS 104B / Linux 108B), `::lstat()` non-socket/symlink protection, non-blocking `AF_UNIX` `::connect()` live-vs-stale socket probing (unlinking only dead `ECONNREFUSED` sockets), `0700` owner-only permissions set before `listen()`, and automatic unlink on `Stop()` or `Start()` rollback.
- **Lazy per-connection idle timer (`IdleTimerState` in `pg_connection.cpp`)**: Eliminates per-message `asio::experimental::parallel_group` (`operator||`) and `steady_timer` cancel/re-arm churn. Idle reads (`idle_in_transaction_session_timeout == 0`) issue zero timer operations; active in-transaction reads (`timeout > 0`, including CLI's 300s default) advance a plain `desired_deadline` and only re-arm the single per-connection `steady_timer` when disarmed or shrunk (`desired < armed_deadline`), guarded by a monotonic `timer_gen` counter. External `pg_terminate_backend` cancels the socket directly via `CancelSocket()`.
- **`BufferedAsyncStream` (`pg_wire_async.hpp`)**: Wraps `asio::generic::stream_protocol::socket` (supporting TCP and `AF_UNIX` identically) with an `8 KiB` inbound read buffer (`kReadBufferBytes = 8192`) enabling zero-syscall lookahead (`TryReadBufferedMessage()`) and an `8 KiB` outbound `PacketBuffer` (`kWriteFlushThresholdBytes = 8192`) coalescing multi-frame replies into single `async_write()` syscalls, with explicit flushes before socket reads, on `Flush` (`'H'`), between streaming batches, and on startup/fatal paths. All async operations use `asio::as_tuple(asio::use_awaitable)` so normal EOFs and peer resets never throw exceptions.
- **`PgWire` & `WireCodec` (`pg_wire.{hpp,cpp}`, `wire_codec.{hpp,cpp}`)**: Provides `PacketBuffer` (`BeginFrame`/`FinishFrame` big-endian length patching), bounds-checked `PayloadReader` (every truncation or trailing byte returns `08P01` `PROTOCOL_VIOLATION` while preserving stream alignment), and defensive packet-size caps (`kMaxStartupPacketLen = 64 KiB`, `kMaxMessageLen = 16 MiB`).

---

## PostgreSQL v3 Wire Protocol State Machine (`src/server/wire/pg_connection.cpp`)

### Startup & Cancellation Handshake

```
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

Whenever `Session`'s effective `TimeZone` changes (via `SET`, `RESET`, `ROLLBACK`, or `ROLLBACK TO SAVEPOINT`), `SyncReportedTimeZone()` emits an asynchronous `ParameterStatus('TimeZone', ...)` (`'S'`) frame so wire drivers stay synchronized. On fatal `25P03` (idle-in-transaction timeout) or `57P01` (`ADMIN_SHUTDOWN`), `TerminateIfFatal()` offloads transaction abort at `L0_TXN_CONTROL`, emits a single `FATAL` `ErrorResponse` (`'E'`) with **no** `ReadyForQuery`, and closes the connection.

### Simple Query (`'Q'`) & Extended Query (`'P'`/`'B'`/`'D'`/`'E'`/`'C'`/`'S'`/`'H'`)

| Frontend Tag | Message Struct | Server Handling & Reply Frames |
| :---: | :--- | :--- |
| `'Q'` | `SimpleQueryMsg` | Runs `Session::ExecuteSimpleQueryFirstStep()`—fusing `BeginSimpleQueryStream` + `StartNextSimpleStatement` + first bounded batch push into **1 scheduler hop** for single-statement queries—then drains remaining batches and statements `2..N`, emitting `'T'`/`'D'`/`'C'`/`'I'`/`'E'` and final `'Z'`. |
| `'P'` | `ParseMsg` | `Session::Parse()` acquires transient `SHARE` MDL, binds/infers `$1..$n` types, caches `CachedParseBind` for run #1 reuse; replies `'1'` (`ParseComplete`). |
| `'B'` | `BindMsg` | Decodes `param_values` via `DecodeBindParams()` and binds a `Portal`. When lookahead buffer already holds `Bind + [Describe('P')] + Execute(max_rows=0) + Sync`, fuses all 3–4 messages into **1 scheduler hop** and **1 coalesced `async_write`** (`ExecuteFusedBindExecuteSync`). Otherwise replies `'2'` (`BindComplete`). |
| `'D'` | `DescribeMsg` | `'S'` (statement): emits `'t'` (`ParameterDescription`) + `'T'` (`RowDescription`) or `'n'` (`NoData`). `'P'` (portal): emits `'T'` or `'n'`. |
| `'E'` | `ExecuteMsg` | Pulls bounded batches up to `max_rows` (`0` = unlimited) via `Session::ExecutePortalBatch()`, emitting `'D'` frames followed by `'C'` (`CommandComplete`), `'s'` (`PortalSuspended`), or `'I'` (`EmptyQueryResponse`). |
| `'C'` | `CloseMsg` | Closes statement (`'S'`) or portal (`'P'`), releasing any open streaming iterators and updating plan-cache LRU; replies `'3'` (`CloseComplete`). |
| `'H'` | `FlushMsg` | Forces `stream_->Flush()` to deliver buffered backend frames immediately without resetting Extended Query error state. |
| `'S'` | `SyncMsg` | Clears `in_extended_error_`, calls `Session::Sync()`, emits `TimeZone` sync + `'Z'` (`ReadyForQuery`), and flushes. |
| `'X'` | `TerminateMsg` | Clean disconnect (`disconnect_reason_ = "terminate"`), offloads active txn abort if needed. |

**Extended Query pipelined error recovery**: After any error in `Parse`/`Bind`/`Describe`/`Execute`/`Close` (or `08P01` decode failure), `EmitExtendedError()` emits one `ErrorResponse` (`'E'`) and sets `in_extended_error_ = true`. `DispatchMessage()` silently discards all subsequent pipelined Extended Query frames until `Sync` (`'S'`) arrives—clearing `in_extended_error_` and emitting `ReadyForQuery` (`'Z'`)—or a Simple Query (`'Q'`) begins a new cycle.

---

## Streaming `Portal` Execution, Backpressure & Fused Point-Query Serialization

### Fused Extended Pipeline & Streaming `PortalSuspended` Flows

```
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

- **Direct worker-side wire encoding (`PgWireBatchSink`)**: Implements `ResultBatchSink` inside `CooperativeScheduler` tasks, calling `AppendDataChunkRows()` directly on zero-copy `DataChunk` slices with **zero `Value` boxing** and zero wire-formatting CPU on reactor threads.
- **Bounded per-hop flush & backpressure**: Yields back to `PgConnection` at `kWireStreamBatchMaxRows = 4096` rows or `kWireStreamBatchTargetBytes = 64 KiB`. Non-blocking `async_write()` naturally propagates kernel TCP backpressure before the next batch is pulled, and `ParallelGather` Yield-on-Full ring buffers ensure suspended cursors hold **0 scheduler threads**.
- **Suspended portal conflict protection**: When a new statement runs on a session while another portal is suspended, `MaterializeSuspendedIdlePortals()` / `MaterializeSuspendedInTxnPortals()` drains remaining rows into memory-tracked `DataChunk`s and closes active `TxnIterator`s so no same-session iterator or lock conflicts arise.
- **Fused OLTP point-query serialization (`PointDirectSink`)**: Inside `Session::OpenStreamingQuery`, `PointPlan` queries run `ExecutePointSelect()`, call `scope.Commit()` **strictly before** emitting any wire frames (preserving clean atomic `ErrorResponse` on `40001` commit failures), and serialize directly via `ConsumeSingleRow()` + `OnCommandComplete("SELECT 1" | "SELECT 0")` with zero `PipelineExecutor`, `StreamingQueryState`, or `DataChunk` allocation.

---

## `psql` Meta-Commands & `psycopg3` Client Interoperability

### `psql` Meta-Command Support (`src/catalog/pg_catalog/`)

RockSQL supports interactive `psql` inspection commands (`\dt`, `\d <table>`, `\di`, `\dv`, `\ds`, `\dn`, `\df`, `\du`, `\dX`, etc.) via **29 virtual `pg_catalog` relations** registered in `VirtualCatalogRegistry` (`src/catalog/pg_catalog/registry.cpp`) and built-in formatter functions (`src/catalog/pg_catalog/pg_formatters.cpp`, e.g., `format_type`, `pg_get_indexdef`, `pg_get_constraintdef`, `pg_get_expr`, `pg_table_is_visible`, `regtype` casts):

- **17 live catalog-backed relations** (`live_tables.cpp`): `pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_stat_activity`, `pg_locks`, `pg_views`, `pg_statistic_ext`, `pg_stats_ext`, plus RockSQL telemetry views (`rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`, `rocksql_scheduler_stats`, `rocksql_columnar_replicas`).
- **3 static compatibility tables** (`static_tables.cpp`): `pg_am`, `pg_collation`, `pg_roles`.
- **9 empty schema-only compatibility views** (`empty_views.cpp`): `pg_inherits`, `pg_tablespace`, `pg_publication`, `pg_publication_namespace`, `pg_publication_rel`, `pg_policy`, `pg_rewrite`, `pg_trigger`, `pg_rules`.

### `psycopg3` Wire Format & `%t` Interoperability Notes (`src/server/wire/wire_codec.cpp`)

`wire_detail::DecodeBindParams()` strictly validates PostgreSQL v3 `param_formats` and `result_formats` (`0` = text, `1` = binary, arity mismatch → `08P01`):

- **Parameter formats (`param_formats`)**: Text format (`0`) is supported for **all** SQL types. PostgreSQL binary parameter format (`1`) is supported specifically for `BYTEA`, `UUID`, `JSONB`, `TIMESTAMPTZ`, and `INTERVAL` (types routinely sent in binary by drivers like `psycopg3`). Binary parameter format for any other type (`INT4`, `INT8`, `FLOAT8`, `NUMERIC`, `TEXT`, `BOOLEAN`, `DATE`, `TIMESTAMP`, `ARRAY`, `STRUCT`) returns SQLSTATE `0A000` (`FEATURE_NOT_SUPPORTED`).
- **Result formats (`result_formats`)**: Only text format (`0`) is supported for output columns; requesting binary result columns (`1`) returns `0A000`.
- **Client guidance for `psycopg3`**:
  - Use explicit text placeholders (`%t`)—or `psycopg3`'s default text mode (`binary=False`, avoiding `cursor.execute(..., binary=True)`)—so `psycopg3` transmits text format (`0`) for numeric/scalar/array parameters and requests text result columns (`0`).
  - `BYTEA` (`bytes`), `UUID`, `JSONB`, `TIMESTAMPTZ`, and `INTERVAL` parameters work transparently in both text (`%t`) and binary (`%b`) parameter modes.
  - Because `SSLRequest` and `GSSENCRequest` reply `'N'`, connect with `sslmode=disable` (or default `prefer`, which automatically falls back to plaintext).

---

## Source File Reference

| Subsystem | Source Files |
| :--- | :--- |
| **Database & Scheduling** | `src/server/database.{hpp,cpp}`, `src/server/resource_scheduler.{hpp,cpp}`, `src/server/concurrency_policy.hpp`, `src/server/cli_config.{hpp,cpp}` |
| **Session, GUCs & Txn Scope** | `src/server/session.{hpp,cpp}`, `src/server/session_{extended,streaming,utility}.cpp`, `src/server/session_config.hpp`, `src/server/guc_registry.{hpp,cpp}`, `src/server/txn_statement_scope.{hpp,cpp}`, `src/common/session_activity.hpp` |
| **Metadata Locks & Plan Cache** | `src/server/mdl_extractor.{hpp,cpp}`, `src/server/metadata_lock_planner.{hpp,cpp}`, `src/server/plan_cache_manager.{hpp,cpp}` |
| **Asio PG v3 Wire Server** | `src/server/wire/pg_server.{hpp,cpp}`, `src/server/wire/pg_connection.{hpp,cpp}`, `src/server/wire/pg_wire.{hpp,cpp}`, `src/server/wire/pg_wire_async.hpp`, `src/server/wire/wire_codec.{hpp,cpp}` |
| **Virtual `pg_catalog` (`psql`)** | `src/catalog/pg_catalog/{registry,live_tables,static_tables,empty_views,pg_formatters}.cpp` |
