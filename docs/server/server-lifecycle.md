# Server Lifecycle

`rocksql_server` (`src/server/`) hosts the embedded `Database` instance, the multi-layer transactional `Session` facade, Metadata Lock (MDL) planning, table-driven GUC management, and `ResourceScheduler` background coordination. Both PostgreSQL v3 wire connections (`PgConnection`) and embedded C++ callers (`Database::CreateSession()`) run through the identical `Session` and `Database` stack.

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [PostgreSQL v3 Wire Protocol](./wire-protocol.md)
- [Extended COPY Protocol](./copy-protocol.md)
- [Transactional LISTEN/NOTIFY](./listen-notify.md)
- [Cooperative MLFQ Scheduler](../runtime/scheduler.md)
- [Server Configuration](../operations/configuration.md)

---

## 1. `Database` Lifecycle & Subsystem Wiring (`src/server/database.{hpp,cpp}`)

`Database` owns every persistent and runtime subsystem of a RockSQL node and implements `EngineTelemetryProvider` (`src/common/obs/engine_telemetry.hpp`) to back the 17 live `pg_catalog.rocksql_*` monitoring views. It exposes `Database::kv()` (`KvStore*` directly over `cf_kv`), `Database::runtime_config()` (`GlobalRuntimeConfig*`), and `Database::FlushSidecar(SidecarKind)` (replacing the 5 legacy `0.1.0` per-sidecar flush wrappers).

### 1.1 Startup Sequence (`Database::Open`)

1. **Function registration & configuration normalization**: Registers built-in function binders (`EnsureBuiltinFunctionBindersRegistered`) and vectorized kernels (`EnsureBuiltinFunctionKernelsRegistered`). Normalizes `work_mem_bytes`, `max_query_memory_bytes`, `max_parallel_workers_per_gather`, `temp_file_limit_bytes`, `spill_io_limit_bytes_per_sec`, `AUTO-ANALYZE` thresholds, and unified `--total-memory-budget` partitioning (10% headroom / 15% WBM / 75% elastic BlockCache + `RootMemoryPool` shared pool; see [Hierarchical Memory Governance](../runtime/memory-governance.md)).
2. **Core engine opening & recovery**:
   - Opens `RocksEngine` (**7 CF descriptors**: `default` sentinel + **6 active CFs**: `cf_meta`, `cf_data`, `cf_index`, `cf_sys`, `cf_blob` [`4 KiB`, `min_blob_size = 1024`, `9B` prefix, `wbm/4 × 4`], `cf_kv`, enforcing **On-Disk Format v2** via `cf_sys["meta:format_version"] = "2"` and wiring `TeeRocksLogger`), constructs `KvStore` directly on `engine_`, sweeps orphaned `.spill` files in `<data_dir>/tmp`, and constructs `RootMemoryPool` (with elastic BlockCache resize hook), `SpillEngine`, and `TxnManager` (recovers `global_ts_`, rolls back any crashed `pending_large_txn:*` pre-writes, initializes 3-stage Group Commit, `ChangeStream`, `LockManager`, `SsiManager`).
   - Loads `Catalog::Load()` from MVCC `cf_meta` (unified `seq:next_sidecar_artifact_id`, `IndexCatalogEntryPb` `oneof am_spec`, `MaterializedViewCatalogEntry`) and `StatsManager::LoadFromDisk()` from `cf_sys`.
   - Instantiates `SessionRegistry` and binds `SessionRegistry*`, `LockManager*`, and `SsiManager*` onto `Catalog` for virtual `pg_stat_activity` and `pg_locks`.
3. **Scheduler, pub/sub, lifecycle managers & sidecar recovery**:
   - Instantiates `NotificationBroker` (`src/notify/notification_broker.{hpp,cpp}`), resolves `ConcurrencyPolicy::Resolve()`, and creates `ResourceScheduler` (constructs `CooperativeScheduler` with `lazy_start = true`, spawning zero OS threads yet).
   - Instantiates `SidecarCoordinator` (`src/server/sidecar_coordinator.{hpp,cpp}`, registering all **5 unified sidecar engines** in `SidecarEngineRegistry`: `ColumnarManager`, `VectorIndexManager`, `TextIndexManager`, `GraphIndexManager`, `SpatialIndexManager`), wires cross-subsystem callbacks (`SetSidecarDropCallback`, `SetOldestActiveReadTsCallback`, `SetPostCommitMutationCallback` driving `StatsManager` + `SidecarCoordinator::WakeAllSync()`, `SetPostCommitSidecarDdlCallback` forwarding `SidecarDdlOp` batches to `SidecarCoordinator::OnDdlOpsCommitted()`, and `SetPostAbortCallback`), and runs `SidecarCoordinator::RecoverAllOnOpen()`.
   - Constructs `PartitionLifecycleManager`, `TieredStorageManager`, `AppendOnlyStorageManager` (sharing `src/server/online_storage_ops.{hpp,cpp}` canonical MDL, segment-ledger registration, orphan cleanup, and TOAST tail-row re-encoding primitives), and `ContinuousAggManager`, plus registers `GlobalRuntimeConfig` (`src/server/global_runtime_config.hpp`) observers for `pax_enable_ts_codecs` and `cagg_refresh_interval_ms`.
4. **Thread-safe maintenance launch**: Emits `RSQL_LOG(OPS, INFO, "database_opened", ...)` **strictly before** calling `ResourceScheduler::StartMaintenance()` so RockSQL's logging runtime initializes happens-before `pthread_create` for the 2-thread maintenance runtime (dedicated `gc_thread_` + timer-wheel `maint_coord_thread_` multiplexing `HEALTH_SUMMARY`, `AUTO_ANALYZE`, `PARTITION_MAINT`, `APPEND_ONLY_MAINT`, and `CAGG_REFRESH`; TSan-clean).

### 1.2 Graceful Teardown & Member Destruction Invariant (`~Database`)

Member declaration order in `Database` (`src/server/database.hpp`) enforces reverse-order lifetime safety:

```text
  engine_ ─▶ kv_store_ ─▶ memory_pool_ ─▶ spill_engine_ ─▶ txn_manager_ ─▶ session_registry_
         ─▶ notify_broker_ ─▶ catalog_ ─▶ sidecars_ ─▶ partition_lifecycle_
         ─▶ tiered_storage_ ─▶ append_only_storage_ ─▶ continuous_agg_manager_
         ─▶ resource_scheduler_ (destroyed FIRST)
```

`~Database()` executes four ordered shutdown phases before member destructors run:
1. Calls `resource_scheduler_->Stop()` (joins `maint_coord_thread_`, drains in-flight async `L2_OLAP` tasks, joins `gc_thread_`, then stops `CooperativeScheduler`), then calls `runtime_config_.ClearObservers()`.
2. Clears all post-commit/abort/telemetry callbacks on `txn_manager_` and `catalog_`, and calls `catalog_->FlushDirtyMutationCounters()` to persist dirty `cf_sys["stats_mut:<tid>"]` records.
3. Calls `sidecars_->FlushAndStopAll()` strictly before closing `ChangeStream`.
4. Closes `ChangeStream` and clears `memory_pool_->ClearElasticCacheHook()`.

---

## 2. Multi-Layer `Session` Facade (`src/server/session*.{hpp,cpp}`)

`Session` preserves a single stable public API for `PgConnection` and embedded C++ callers while delegating internal state to four focused collaborators declared in strict reverse-destruction order (`activity_` -> `notify_state_` -> `txn_ctrl_` -> `extended_reg_` -> `stream_runner_` -> `copy_coord_`):

```text
  Session (thin facade, src/server/session.{hpp,cpp}, session_utility.cpp)
   ├── SessionActivity          (src/common/obs/session_activity.{hpp,cpp})
   │     • pg_stat_activity mirror, backend PID/secret_key, cancel/timeout/terminate atomics
   ├── SessionNotifyState       (src/notify/notification_broker.{hpp,cpp})
   │     • Transactional LISTEN/UNLISTEN/NOTIFY staging, savepoint marks, mailbox
   ├── SessionConfig            (src/server/session_config.hpp + guc_registry.{hpp,cpp})
   │     • reset_baseline / session / effective GUC layers + savepoint GUC stacks
   ├── SessionTxnController     (src/server/session_txn.{hpp,cpp})
   │     • active_txn_, txn_state_, MetadataLockPlanner, idle_in_txn_since_ns_
   │     • BEGIN / COMMIT / ROLLBACK / SAVEPOINT, safe snapshot, AbortForTermination()
   ├── ExtendedQueryRegistry    (src/server/session_extended_state.{hpp,cpp})
   │     • prepared_statements_, plan-cache LRU (256 plans / 8 MiB), portals_
   │     • Parse / Bind / Describe / Close / MaterializeSuspendedPortals
   ├── QueryStreamRunner        (src/server/session_stream_runner.{hpp,cpp})
   │     • SimpleQueryStream, StreamingQueryState, PointDirectSink
   │     • OpenStreamingQuery, PullStreamingBatch, Finish/Abort
   └── SessionCopyCoordinator   (src/server/copy/session_copy_coordinator.{hpp,cpp})
         • active CopyInSession / CopyOutSession, file-mode COPY dispatch, portal COPY state
```

All four collaborator headers stay free of `txn/txn.hpp`, `server/session_internal.hpp`, and `server/wire/*` (enforced by `scripts/check_layer_deps.py`). On disconnect or destruction, `~Session()` aborts any active COPY session, clears streams/portals, invokes `Catalog::AbortTxnOverlay()` **before** `TxnManager::Abort()` releases MDL/row locks, and unregisters the session from `NotificationBroker` and `SessionRegistry`.

### 2.1 Transaction State Machine (`Session::TxnState`)

| State | `ReadyForQuery` Byte | Statement Lifecycle & Error Transitions |
| :--- | :---: | :--- |
| **`IDLE`** | `'I'` | Each statement runs in an isolated autocommit MVCC transaction (`TxnStatementScope::Mode::IDLE_AUTOCOMMIT`). `COMMIT`/`ROLLBACK` are no-ops; `BEGIN` enters `IN_TXN` with zero upfront MDL locks. |
| **`IN_TXN`** | `'T'` | Explicit `BEGIN` block using lazy per-statement MDL under `active_txn_->txn_id()`. Surviving statement locks promote past `stmt_undo_mark` on `CommitStatement()`. Any parse, bind, plan, runtime, DDL, or disallowed `VACUUM`/`ANALYZE` (`0A000`) error rolls back only the failing statement and transitions to `FAILED_TXN`. |
| **`FAILED_TXN`** | `'E'` | Aborted block. Only `ROLLBACK`, `COMMIT` (treated identically to `ROLLBACK`), `COMMIT/ROLLBACK AND CHAIN`, or `ROLLBACK TO [SAVEPOINT] <name>` can exit or recover; all other valid commands fail with `25P02` (`in_failed_sql_transaction`). |

### 2.2 `SessionConfig` & `GucRegistry`

`SessionConfig` manages three GUC layers (`reset_baseline`, `session`, `effective`) plus default `TxnCharacteristics` in lockstep with savepoints:
- `SET` updates both `session` and `effective`; `SET LOCAL` updates only `effective` (reverted on `COMMIT`); `ROLLBACK` restores pre-`BEGIN` values; `ROLLBACK TO SAVEPOINT` unwinds post-savepoint stacks.
- `search_path_snapshot` and `timezone_spec` are immutable `std::shared_ptr<const ...>` handles so `ExecContext` copies into suspended portals and parallel worker threads allocate zero memory and remain isolated from subsequent `SET` commands.
- `GucRegistry` (`src/server/guc_registry.{hpp,cpp}`) indexes all **78 runtime parameters** (**79 lookup keys** including PostgreSQL's `"time zone"` alias: `48 USERSET`, `13 POSTMASTER_RO`, `7 INTERNAL_RO`, `10 GLOBAL_ADMIN`) in an `ankerl::unordered_dense` table. The 8 non-logging `GLOBAL_ADMIN` knobs store lock-free atomics in `GlobalRuntimeConfig` (`src/server/global_runtime_config.hpp`) with side-effecting observers invoked strictly outside `observer_mu_` (see [Server Configuration](../operations/configuration.md)).
- Embedded high-throughput callers can invoke `Session::ExecuteChunks(std::string_view sql)` returning `Result<std::vector<ChunkedQueryResult>>` (zero-boxing `DataChunk` batches with `TotalRowCount()`) alongside existing row-major `Session::Execute()` / `ExecutePortal()`.

### 2.3 `TxnStatementScope` (`src/server/txn_statement_scope.{hpp,cpp}`)

Move-only RAII scope unifying statement transactions, MDL acquisition, `SessionNotifyState` statement hooks, and safe-snapshot ordering:
1. **Upfront read-only validation**: Checks `Session::CheckReadOnlyReject()` before taking locks or snapshots.
2. **Safe-snapshot-before-MDL invariant**: For `SERIALIZABLE READ ONLY DEFERRABLE`, begins the transaction and finishes `EnsureSafeSnapshot()` **strictly before** acquiring statement MDL so waiting holds zero MDL locks and cannot deadlock against concurrent RW DDL.
3. **Lock-free admin bypass**: In `IDLE` autocommit mode, read-only admin selects (`pg_locks`, `pg_stat_activity`, `rocksql_log_stats`, `rocksql_flight_recorder`, `rocksql_notify_stats`, `rocksql_copy_stats`, `rocksql_kv_stats`, `pg_sleep`, `pg_cancel_backend`, etc.) bypass MDL and `EnsureSafeSnapshot()`.
4. **Streaming destruction invariant**: Inside `StreamingQueryState`, `TxnStatementScope` is declared **before** `std::unique_ptr<PipelineExecutor> executor` so reverse-order destruction closes all `TxnIterator`s before the owning `Transaction` commits or aborts.
5. **Safe `ADMIN_SHUTDOWN` (`57P01`) handling**: `Commit()` and `Fail()` copy needed pointers to the stack and disarm `*this` before calling `Session::AbortForTermination()`.

---

## 3. Metadata Lock Planning (`MdlExtractor`, `MetadataLockPlanner`, `CachedStmtMdl`)

`src/server/mdl_extractor.{hpp,cpp}` and `src/server/metadata_lock_planner.{hpp,cpp}` provide deadlock-free DDL/DML coordination over `LockManager`:

- **Pre-bind AST extraction & global domain ordering**: `ExtractMdlTargets()` walks the unbound `ast::Statement` before `Binder::Bind()`, skips unshadowed virtual `pg_catalog` relations, merges conflicting modes with `EXCLUSIVE > SHARE`, and sorts canonically across the strict total domain order:
  ```text
  SCHEMA (0) < TABLE (1) < INDEX (2) < SEQUENCE (3) < TYPE (4) < STATISTIC (5)
  ```
  Tables and views share `MdlObjectDomain::TABLE` (`RELATION` resource kind) to eliminate `CREATE TABLE` vs. `CREATE VIEW` races and `TABLE <-> VIEW` AB-BA cycles.
- **Bounded closure acquisition (`AcquireClosureMdl`)**: Expands transitive dependencies across views, continuous aggregate materialized views (locking `mv`, `backing_table`, `source_table`, and all child partitions), partitioned tables (`ExpandPartitionReadClosure`), FK graphs (including `COPY FROM` FK parent tables), indexes, sequences, composite types, and extended stats in a peek-sort-lock-verify loop (max `8` retries).
- **`READ COMMITTED` `out_verified_ddl_epoch` freshness loop**: Samples `verified_ddl_epoch` strictly before the post-lock verify pass, opens `TxnManager::Begin(..., owner_id)`, and retries (up to `8` times -> `40001`) if `catalog->ddl_epoch()` moved concurrently.
- **Cached statement MDL (`CachedStmtMdl`)**: Prepared statements cache canonicalized `targets` + `PlanDependencySet` + `search_path` on `PlanCacheState::cached_stmt_mdl` strictly when `ddl_epoch` stays unchanged across the entire acquire + fingerprint window. Post-bind DML sequence MDL (`AcquirePostBindDmlSequenceMdl`, honoring `TABLE < SEQUENCE`) locks `IDENTITY` and `DEFAULT nextval(...)` sequences.
