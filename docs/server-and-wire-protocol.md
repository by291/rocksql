# RockSQL Server & Wire Protocol

`rocksql_server` (`src/server/`) is the top-level orchestration layer hosting the embedded `Database` engine, transactional `Session` state machine, Metadata Lock (MDL) planner, table-driven `GucRegistry`, `ResourceScheduler`, and the asynchronous C++20 coroutine PostgreSQL v3 TCP and Unix Domain Socket (`AF_UNIX`) wire server (`PgServer`, `PgConnection`, `PgWire`, `WireCodec`). Every wire connection and embedded C++ session shares one storage engine, one catalog, one memory pool, and one cooperative MLFQ scheduler.

See also: [System Architecture](architecture.md), [Query Optimizer](query-optimizer.md), [Execution Engine](execution-engine.md), [Transactions and Concurrency](transactions-and-concurrency.md), [HTAP Governance and Scheduling](htap-governance-and-scheduling.md), [Catalog and DDL](catalog-and-ddl.md), [Operations and Observability](operations-and-observability.md), [Benchmarking and Profiling](benchmarking-and-profiling.md).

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
  │  Database (RocksEngine, RootMemoryPool, SpillEngine, TxnManager, SessionRegistry, │
  │            NotificationBroker, Catalog, SidecarCoordinator, ResourceScheduler)    │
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
3. **Scheduler, pub/sub & sidecar recovery**:
   - Instantiates `NotificationBroker` (`src/notify/notification_broker.{hpp,cpp}`), resolves `ConcurrencyPolicy::Resolve()`, and creates `ResourceScheduler` (constructs `CooperativeScheduler` with `lazy_start = true`, spawning zero OS threads yet).
   - Instantiates `SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`, owning `ColumnarManager`, `VectorIndexManager`, and `TextIndexManager`), wires cross-subsystem callbacks (`SetSidecarDropCallback`, `SetOldestActiveReadTsCallback`, `SetPostCommitMutationCallback` driving `StatsManager` + `SidecarCoordinator::WakeAllSync()`, `SetPostCommitSidecarDdlCallback` forwarding `SidecarDdlOp` batches to `SidecarCoordinator::OnDdlOpsCommitted()`, and `SetPostAbortCallback`), and runs `SidecarCoordinator::RecoverAllOnOpen()`.
4. **Thread-safe maintenance launch**: Emits `RSQL_LOG(OPS, INFO, "database_opened", ...)` **strictly before** calling `ResourceScheduler::StartMaintenance()` so RockSQL's logging runtime initializes happens-before `pthread_create` for the periodic MVCC GC (`gc_thread_`) and `AUTO-ANALYZE` (`auto_analyze_thread_`) loops (TSan-clean).

### Graceful Teardown & Member Destruction Invariant (`~Database`)

Member declaration order in `Database` enforces reverse-order lifetime safety:

```
  engine_ ─▶ memory_pool_ ─▶ spill_engine_ ─▶ txn_manager_ ─▶ session_registry_
         ─▶ notify_broker_ ─▶ catalog_ ─▶ sidecars_ ─▶ resource_scheduler_ (destroyed FIRST)
```

`~Database()` executes four ordered shutdown phases before member destructors run:
1. Calls `resource_scheduler_->Stop()` (signals `gc_cancel_requested_` and `auto_analyze_stop_`, joins `auto_analyze_thread_` and `gc_thread_`, then stops `CooperativeScheduler`).
2. Clears all post-commit/abort/telemetry callbacks on `txn_manager_` and `catalog_`, and calls `catalog_->FlushDirtyMutationCounters()` to persist dirty `cf_sys["stats_mut:<tid>"]` records.
3. Calls `sidecars_->FlushAndStopAll()` strictly before closing `ChangeStream`.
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
- **Table-driven `GucRegistry`**: Declaratively indexes all runtime GUCs (`USERSET` incl. `hnsw.*`, `bm25.catchup_timeout_ms`, `trigram.catchup_timeout_ms`, process-global `GLOBAL_ADMIN`, startup-read-only `POSTMASTER_RO` rejecting `SET` with `55P02`, and `INTERNAL_RO` rejecting `SET` with `0A000`) in an `ankerl::unordered_dense` map.

### Multi-Layer `Session` Facade & Reverse-Order Teardown (`src/server/session*.{hpp,cpp}`)

`Session` preserves a single stable public API for `PgConnection` and embedded callers while delegating internal state to four focused collaborators declared in strict reverse-destruction order (`activity_` -> `notify_state_` -> `txn_ctrl_` -> `extended_reg_` -> `stream_runner_` -> `copy_coord_`):

- **`SessionTxnController`** (`src/server/session_txn.{hpp,cpp}`): owns `active_txn_`, `txn_state_`, `MetadataLockPlanner`, `idle_in_txn_since_ns_`, explicit `BEGIN`/`COMMIT`/`ROLLBACK`/`SAVEPOINT`, safe-snapshot ordering, idle timeout, and `AbortForTermination()`.
- **`ExtendedQueryRegistry`** (`src/server/session_extended_state.{hpp,cpp}`): owns `prepared_statements_`, per-session plan-cache LRU (`max_cached_plans_per_session` / `max_plan_cache_bytes_per_session`), `portals_`, `Parse`/`Bind`/`Describe`/`Close`, and suspended-portal chunk materialization.
- **`QueryStreamRunner`** (`src/server/session_stream_runner.{hpp,cpp}`): owns `SimpleQueryStream`, `StreamingQueryState`, `PointDirectSink`, `OpenStreamingQuery()`, `PullStreamingBatch()`, and finish/abort lifecycle.
- **`SessionCopyCoordinator`** (`src/server/copy/session_copy_coordinator.{hpp,cpp}`): owns active streaming `COPY IN`/`COPY OUT` sessions, file-mode COPY dispatch (`TEXT`/`CSV`/`JSONL`/`XLSX`), and portal COPY status tracking (strictly free of `txn/txn.hpp` and `session_internal.hpp` under Rule 3i).

### `PgConnection` COPY & Async `NOTIFY` Loops (`src/server/wire/pg_connection_copy_notify.cpp`)

`PgConnection` splits its wire coroutine state machine cleanly into core startup/Simple/Extended query handling (`pg_connection.cpp`) and dedicated `COPY` / async `NOTIFY` loops (`pg_connection_copy_notify.cpp`, sharing coroutine-to-scheduler bridges privately via `pg_connection_internal.hpp` under Rule 2ac):
- **`RunCopyInLoop` / `RunCopyOutLoop`**: Streams PostgreSQL v3 `CopyInResponse` (`'G'`), `CopyOutResponse` (`'H'`), `CopyData` (`'d'`), `CopyDone` (`'c'`), and `CopyFail` (`'f'`) frames back-pressured through `SessionCopyCoordinator`.
- **Async `NotificationResponse` (`'A'`) Delivery**: Subscribes the session's `SessionNotifyState` to `NotificationBroker` (`src/notify/notification_broker.{hpp,cpp}`); committed `NOTIFY` payloads wake idle connections asynchronously and drain `'A'` frames cleanly between query cycles.

### `TxnStatementScope` (`src/server/txn_statement_scope.{hpp,cpp}`)

`TxnStatementScope` is a move-only RAII scope unifying statement transactions, MDL acquisition, and safe-snapshot ordering across `IDLE` autocommit queries, autocommit DDL, explicit `IN_TXN` statements, and streaming `Portal`s:

1. **Upfront read-only validation**: Checks `Session::CheckReadOnlyReject()` before taking locks or snapshots.
2. **Safe-snapshot-before-MDL invariant**: For `SERIALIZABLE READ ONLY DEFERRABLE`, begins the transaction and finishes `EnsureSafeSnapshot()` **strictly before** acquiring statement MDL so sleeping on `SsiManager::State::cv` holds zero MDL locks and cannot deadlock against concurrent RW DDL.
3. **Lock-free admin bypass**: In `IDLE` autocommit mode, read-only admin selects (`pg_locks`, `pg_stat_activity`, `pg_sleep`, `pg_cancel_backend`, etc.) bypass MDL and `EnsureSafeSnapshot()`.
4. **Streaming destruction invariant**: Inside `StreamingQueryState`, `TxnStatementScope` is declared **before** `std::unique_ptr<PipelineExecutor> executor` so reverse-order destruction closes all `TxnIterator`s before the owning `Transaction` commits or aborts.
5. **Safe `ADMIN_SHUTDOWN` (`57P01`) handling**: `Commit()` and `Fail()` copy needed pointers to the stack and disarm `*this` before calling `Session::AbortForTermination()` (which may erase `portals_` or `simple_stream_` and destroy the enclosing `StreamingQueryState`).

### `SessionActivity` (`src/common/obs/session_activity.hpp`)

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

- **Compile-firewall confinement**: `PgServer` hides all Asio types behind a PIMPL (`PgServer::Impl`); `<asio/...>` and `server/wire/*` never leak into `pg_server.hpp`, `pg_wire.hpp`, `config.hpp`, `Session`, `Database`, `ResourceScheduler`, or `CooperativeScheduler` (enforced by `scripts/check_layer_deps.py`).
- **`BufferedAsyncStream` (`pg_wire_async.hpp`)**: Wraps `asio::generic::stream_protocol::socket` (supporting TCP and `AF_UNIX` identically) with an `8 KiB` inbound read buffer (`kReadBufferBytes = 8192`) enabling zero-syscall lookahead (`TryReadBufferedMessage()`) and an `8 KiB` outbound `PacketBuffer` (`kWriteFlushThresholdBytes = 8192`) coalescing multi-frame replies into single `async_write()` syscalls, with explicit flushes before socket reads, on `Flush` (`'H'`), between streaming batches, and on startup/fatal paths. All async operations use `asio::as_tuple(asio::use_awaitable)` so normal EOFs and peer resets never throw exceptions.
- **`PgWire` & `WireCodec` (`pg_wire.{hpp,cpp}`, `wire_codec.{hpp,cpp}`)**: Provides `PacketBuffer` (`BeginFrame`/`FinishFrame` big-endian length patching), bounds-checked `PayloadReader` (every truncation or trailing byte returns `08P01` `PROTOCOL_VIOLATION` while preserving stream alignment), and defensive packet-size caps (`kMaxStartupPacketLen = 64 KiB`, `kMaxMessageLen = 16 MiB`).

### Multi-Reactor `PgServer` Topology & Configuration (`pg_server.{hpp,cpp}`)

```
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

- **Per-reactor `asio::io_context(1)` topology**: `PgServer` spawns `N` independent `alignas(128)` `ReactorShard`s (`rsql-io-0` .. `rsql-io-(N-1)`), each running a single-threaded `asio::io_context(/*concurrency_hint=*/1)` with zero-lock `active_sockets_`, cache-line-isolated `alignas(128)` `WireIoCounters`, and a per-shard `InflightWireTaskTracker`. Reactor 0 owns both TCP (`TcpAcceptLoop`) and optional UDS (`UnixAcceptLoop`) acceptors and constructs each accepted socket directly on the round-robin target shard's `io_context` (`async_accept(sock_on_target_io_ctx)` — zero fd-migration syscalls), then posts registration and `PgConnection::Serve` spawning via `asio::post(*shard.io_ctx, ...)`. Every connection stays strictly pinned to its target reactor thread for its entire lifetime.
- **Architectural rationale**:
  - *Over a shared `asio::io_context` + per-connection `asio::strand`*: Eliminates cross-thread contention on Asio's single `kqueue`/`epoll` reactor mutex and global op queue under high small-packet throughput, and avoids per-read/write `strand` dispatch overhead.
  - *Over `SO_REUSEPORT` per-shard acceptors*: Avoids uneven loopback connection distribution on macOS and works uniformly across TCP and POSIX `AF_UNIX` stream sockets (which do not support `SO_REUSEPORT` path sharing).
- **Constructor defaults, accessors & logging**:
  - `PgServer(Database* db, std::string host, uint16_t port, uint32_t worker_threads = 0, uint32_t max_connections = 1024, uint32_t max_worker_threads = 0, uint32_t io_threads = 0, std::string unix_socket_dir = {})`.
  - `io_threads == 0` auto-resolves via `ResolveIoThreads()` to `clamp(hw_cores / 2, 1, 4)` (falling back to `hw = 4` if unknown); explicit values clamp to `kMaxIoThreads = 64` (inheriting non-zero `DbConfig::io_threads` when the constructor arg is `0`).
  - `unix_socket_dir` defaults to `""` (disabled) in embedded C++ `DbConfig{}` / `PgServer` so unit tests remain isolated, and defaults to `"/tmp"` in standalone `rocksql-server` CLI (`--unix-socket-dir ""` disables).
  - Accessors: `io_threads()` (effective resolved shard count `>= 1`), `unix_socket_path()` (bound `<dir>/.s.PGSQL.<bound_port>`, or `""` if disabled/stopped), `bound_port()`, and `GetWireIoStats()` (aggregates `retired_io_stats_` + live `ReactorShard::io_counters` + persistent `test_io_counters_` for `ServeClientFdForTest()`).
  - Global `max_connections` (default `1024`, `0` = unlimited) is enforced across all shards via an atomic CAS slot counter (`active_connections_`), released before socket close on connection exit so clients observing EOF immediately see freed capacity.
  - Accepted UDS connections pass `peer_addr = "unix"` into `PgConnection::Serve`. Standalone `main.cpp` logs:
    `server_started host={} port={} unix_socket="{}" io_threads={} data_dir="{}" ...`

### Unix Domain Socket Startup Validation & Stale-Socket Recovery (`OpenUnixAcceptor`)

When `unix_socket_dir` is non-empty, `PgServer::Start()` executes a strict 5-step validation and stale-socket recovery protocol:

1. **Bind TCP first (`OpenTcpAcceptor`)**: Always binds TCP before UDS so `port == 0` resolves the OS-assigned `bound_port_` needed to form `<unix_socket_dir>/.s.PGSQL.<bound_port_>`.
2. **Directory & `sun_path` bounds check**: Verifies `unix_socket_dir` exists and is a directory, and enforces `socket_path.size() < sizeof(sockaddr_un::sun_path)` (`< 104` bytes on macOS / `< 108` bytes on Linux, reserving the trailing NUL) — failing `Start()` explicitly instead of silently truncating.
3. **`lstat()` non-socket / symlink protection**: Probes any pre-existing filesystem entry with `::lstat()` (never following symlinks) and fails without unlinking if `!S_ISSOCK(st.st_mode)` (never overwriting regular files, directories, or symlinks).
4. **Non-blocking `AF_UNIX` `connect()` live-vs-stale probe**: Connects a temporary `O_NONBLOCK` `AF_UNIX` probe socket to the existing socket inode:
   - `0` or `EAGAIN` / `EWOULDBLOCK` / `EINPROGRESS` / `EALREADY` / `EISCONN`: A live listener owns the socket → fails startup (`address_in_use`) **without** unlinking.
   - `ECONNREFUSED`: Proves a stale socket file left by an ungraceful prior exit → safely `::unlink()`s before rebinding.
   - Any other error (e.g., `EACCES`): Fails startup cleanly without unlinking.
5. **Bind, `chmod 0700`, listen & rollback**: Opens `asio::local::stream_protocol::acceptor` on Reactor 0 with `FD_CLOEXEC`, binds the socket path, records `created_unix_socket_path_` immediately so any later `Start()` failure unlinks it via `CleanupStartFailure()`, restricts permissions with `::chmod(..., 0700)` (owner-only guard because RockSQL currently uses trust/`AuthenticationOk` auth without password or peer-credential checks), and calls `listen(max_listen_connections)`.

### Deterministic `PgServer::Stop()` Teardown & FIFO Handoff Guard

`PgServer::Stop()` is serialized by `lifecycle_mu_`, idempotent, and executes 7 ordered phases:

1. **Signal & cancel active sessions**: Sets `stop_requested_.store(true, release)` and invokes `db_->session_registry()->CancelAllForShutdown()` so workers blocked in `LockManager`, `SsiManager`, or `pg_sleep` unwind immediately.
2. **Close acceptors on Reactor 0**: Posts `InitiateAcceptShutdownOnReactor0()` to Reactor 0, closing `tcp_acceptor_` and `unix_acceptor_` so suspended `async_accept` coroutines wake with `operation_aborted` and exit.
3. **FIFO cross-reactor handoff race guard**: Both `TcpAcceptLoop` and `UnixAcceptLoop` invoke `MaybeDispatchClientShutdownFromReactor0()` in their exit `ScopeExit` (as does `InitiateAcceptShutdownOnReactor0`). Only once **both** accept loops have exited (`!tcp_accept_running_ && !unix_accept_running_`) does Reactor 0 post `InitiateClientShutdownOnShard(i)` onto shards `0..N-1`. Because every accept-time `DispatchAcceptedSocket` handoff is posted from Reactor 0 prior to accept-loop exit and Asio `io_context` preserves FIFO order per producer, all in-flight handoffs execute on shard `i` strictly **before** `InitiateClientShutdownOnShard(i)` sets `shard.shutdown_posted_ = true`, shuts down and closes every entry in `shard.active_sockets_`, and releases `shard.work_guard` once `shutdown_posted_ && active_sockets_.empty()`.
4. **Join reactor threads**: Joins all `reactors_[0..N-1]->thread`, guaranteeing zero client coroutines remain to submit new tasks onto `CooperativeScheduler`.
5. **Drain in-flight scheduler tasks**: Calls `shard->inflight_tracker->WaitDrained()` on every shard so every worker lambda has exited `asio::post(...)` and released all `io_exec` handles prior to destroying shard `io_context`s.
6. **Unlink UDS inode**: Unlinks `created_unix_socket_path_` (if non-empty) and clears it.
7. **Aggregate counters & preserve scheduler**: Sums `interrupted_clients_` across shards, folds every shard's `WireIoCounters` into `retired_io_stats_` (preserving cumulative `GetWireIoStats()` across `Stop()`/`Start()` cycles), resets acceptors and `reactors_`, and logs `pg_server_stopped`. `Database`'s shared `CooperativeScheduler` is **never** stopped so callers can keep using `Database` or restart `PgServer`.

### Lazy Idle Timer (`IdleTimerState`) & Lock-Free `InflightWireTaskTracker`

- **`IdleTimerState` (`src/server/wire/pg_connection.cpp`)**: Single-threaded per-connection struct (zero locks, allocated once per connection) replacing per-message `asio::experimental::parallel_group` (`operator||`) and `steady_timer` cancel/re-arm churn:
  - Fields: `asio::steady_timer timer`, `armed_deadline`, `desired_deadline`, monotonic `uint64_t timer_gen`, `timer_armed`, `waiting_for_read`, `timed_out`, `closed`.
  - **Idle path (`idle_timeout_ms == 0`)**: Sets `waiting_for_read = true`, `desired_deadline = max`, and `co_await`s `wire_async::ReadMessage(*conn.stream_)` directly — zero timer syscalls.
  - **In-transaction path (`idle_timeout_ms > 0`, including CLI's 300s default)**: Computes `desired_deadline = now + clamped_ms` and calls `ArmLazyIdleTimer()`, which arms `steady_timer` (bumping `timer_gen` so any raced stale completion in `io_ctx`'s queue is ignored) **only** if `!timer_armed || desired_deadline < armed_deadline`. On read completion, `waiting_for_read` and `desired_deadline` reset immediately **without cancelling `timer`**. When a previously armed timer later fires, if `waiting_for_read && now >= desired_deadline` it sets `timed_out = true` and calls `CancelSocket()`; if the deadline slid forward while active, it re-arms for the latest `desired_deadline`.
  - External `pg_terminate_backend` posts `CancelSocket()` directly onto the connection's reactor executor via `SetTerminateCallback`. Connection teardown `ScopeExit` sets `closed = true` and cancels `timer` once.
- **Post-`ReadMessage` 4-level wake priority (`PgConnection::Serve`)**:
  1. `stop_requested` → disconnect (`"shutdown"`).
  2. `!clean_eof_or_terminate && session_->activity()->IsTerminated()` → offload `AbortForTerminationAsync()` (`L0_TXN_CONTROL`), emit `FATAL 57P01` (`ADMIN_SHUTDOWN`, no `ReadyForQuery`), disconnect (`"terminated"`).
  3. `idle_state->timed_out` → offload `OnIdleInTransactionTimeoutAsync()` (`L0_TXN_CONTROL`), emit `FATAL 25P03` (`IDLE_IN_TRANSACTION_SESSION_TIMEOUT`, no `ReadyForQuery`), disconnect (`"idle_in_transaction_timeout"`).
  4. Normal `msg_res` handling via `DispatchMessageResult()`.
- **Lock-free `InflightWireTaskTracker` (`src/server/wire/pg_connection.hpp`)**: Per-shard reference-counted barrier (`std::atomic<uint64_t> inflight_`, `std::atomic<bool> waiting_`, `std::mutex mu_`, `std::condition_variable cv_`):
  - `Enter()`: `inflight_.fetch_add(1, relaxed)`.
  - `Leave()`: decrements `inflight_` (`seq_cst`, strictly stronger than `acq_rel`) and loads `waiting_` (`seq_cst`); acquires `mu_` and calls `cv_.notify_all()` **only** when `inflight_` transitions `1 -> 0` while `waiting_ == true` (zero mutex acquisitions on the query hot path).
  - `WaitDrained()`: locks `mu_`, stores `waiting_ = true` (`seq_cst`), waits on `cv_.wait(lk, inflight_.load(seq_cst) == 0)`, and resets `waiting_ = false`. The symmetric `seq_cst` Dekker ordering paired with lock-guarded `cv_.wait` eliminates StoreLoad missed wakeups on both x86-64 and ARM64 (`RCpc`).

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

RockSQL supports interactive `psql` inspection commands (`\dt`, `\d <table>`, `\di`, `\dv`, `\ds`, `\dn`, `\df`, `\du`, `\dX`, etc.) via **37 virtual `pg_catalog` relations** registered in `VirtualCatalogRegistry` (`src/catalog/pg_catalog/registry.cpp`) and built-in formatter functions (`src/catalog/pg_catalog/pg_formatters.cpp`, e.g., `format_type`, `pg_get_indexdef`, `pg_get_constraintdef`, `pg_get_expr`, `pg_table_is_visible`, `regtype` casts):

- **10 live schema catalog relations** (`pg_live_catalog_tables.cpp`): `pg_namespace`, `pg_type`, `pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`, `pg_views`, `pg_sequence`, `pg_depend`.
- **15 live runtime & telemetry relations** (`rocksql_telemetry_views.cpp`): `pg_stat_activity`, `pg_locks`, `pg_statistic_ext`, `pg_stats_ext`, plus 11 `rocksql_*` views (`rocksql_memory_pools`, `rocksql_storage_stats`, `rocksql_spill_stats`, `rocksql_scheduler_stats`, `rocksql_columnar_replicas`, `rocksql_vector_indexes`, `rocksql_text_indexes`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_log_stats`, `rocksql_flight_recorder`).
- **3 static compatibility tables** (`static_tables.cpp`): `pg_am` (`heap`, `btree`, `hnsw`, `bm25`, `trigram`), `pg_collation`, `pg_roles`.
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
| **Database, Sidecars & Scheduling** | `src/server/database.{hpp,cpp}`, `src/server/sidecar_coordinator.{hpp,cpp}`, `src/server/resource_scheduler.{hpp,cpp}`, `src/server/concurrency_policy.hpp`, `src/server/cli_config.{hpp,cpp}`, `src/notify/notification_broker.{hpp,cpp}` |
| **Session, Collaborators & GUCs** | `src/server/session.{hpp,cpp}`, `src/server/session_{txn,extended_state,stream_runner}.{hpp,cpp}`, `src/server/session_utility.cpp`, `src/server/session_config.hpp`, `src/server/guc_registry.{hpp,cpp}`, `src/server/txn_statement_scope.{hpp,cpp}`, `src/common/obs/session_activity.{hpp,cpp}` |
| **COPY Import / Export** | `src/server/copy/{session_copy_coordinator,copy_executor,copy_options,copy_text_csv,copy_jsonl,copy_xlsx}.{hpp,cpp}` |
| **Metadata Locks & Plan Cache** | `src/server/mdl_extractor.{hpp,cpp}`, `src/server/metadata_lock_planner.{hpp,cpp}`, `src/server/plan_cache_manager.{hpp,cpp}` |
| **Asio PG v3 Wire Server** | `src/server/wire/pg_server.{hpp,cpp}`, `src/server/wire/pg_connection.{hpp,cpp}`, `src/server/wire/pg_connection_copy_notify.cpp`, `src/server/wire/pg_connection_internal.hpp`, `src/server/wire/pg_wire.{hpp,cpp}`, `src/server/wire/pg_wire_async.hpp`, `src/server/wire/wire_codec.{hpp,cpp}` |
| **Virtual `pg_catalog` (`psql`)** | `src/catalog/pg_catalog/{registry,pg_live_catalog_tables,rocksql_telemetry_views,static_tables,empty_views,pg_formatters}.cpp` |
