# Milestone 2 Design: P0 Blind Spots, Unified Error Model & RocksDB Bridge

- **Date**: 2026-12-13
- **Status**: Approved
- **Roadmap Ref**: Milestone 2 of [`docs/roadmaps/logging-and-diagnostics-roadmap.md`](../../roadmaps/logging-and-diagnostics-roadmap.md)
- **Prerequisite**: Milestone 1 (`RSQL_LOG*`, `LogIfError`, `LogComp`, `ScopedLogContext`, `LogRateLimiter`, `ScopedLogCapture`, Rule 2aa firewall) — landed on `main` (`fc0b5f9..3f54b4c`).

---

## 1. Intent & Why

Milestone 1 established RockSQL's structured logging v2 pipeline and eliminated all raw `spdlog::*` usage. However, the engine still suffers from four classes of production-critical P0 blind spots:

1. **System-level query failures vanish at `INFO`**: `Session::LogQueryError` logs `53200` (OOM), `53100` (disk full), `40P01` (deadlock), `55P03` (lock timeout), `57014` (cancel/statement timeout), `25P03` (idle-in-txn timeout), `53300`/`53400` (limits), `57P01` (admin shutdown), and `2200H` (sequence/`_rowid` exhaustion) at `DEBUG`.
2. **Fail-stop & data-integrity crises emit zero logs**: `TxnManager`'s permanent `wal_sync_poisoned_ = true` write-outage transition, Stage 1 `WriteBatch` failures, `PointExecutor` orphan secondary-index rows, `RocksEngine` UDT decode failures & close errors, and `RootMemoryPool` OS heap OOM / uncaught elastic-cache exceptions leave no server log trail.
3. **RocksDB is a black box**: Write stalls (`WriteBufferManager` / L0 backpressure), background flush/compaction errors, and error recovery transitions are invisible in RockSQL's unified logs.
4. **Silent error swallowing (`(void)` / `catch (...) {}`) hides real failures**: Scheduler thread spawn failures (`EAGAIN`/`ENOMEM`), uncaught worker exceptions, `TxnWriteBuffer::UnwindUndoTo` rollback errors, `CatalogStore::BuildRyowSnapshot` fallbacks, `ColumnarManager::RecoverOnOpen` PAX XXH3 checksum/manifest corruption causes, `WaitForVisibleTs` sync failures, `FlushAllReplicas()` / `~Database()` / `RunVacuumBody()` / `RunAutoAnalyzeBody()` swallows, `SpillEngine` rollback/unlink failures, `PrebuiltColumnarBackfill` staging dir leaks, and `StatsManager` `cf_sys` write failures all fail silently.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- Single-source exhaustive `SqlStateLogLevel(SqlState)` in `src/common/logging.hpp` (`-Wswitch` enforced) wired into `Session::LogQueryError`.
- Immediate synchronous `CRITICAL`/`ERROR` diagnostics for `wal_sync_poisoned_`, Stage 1 `WriteBatch` failures, secondary-index orphan rows, UDT timestamp decode errors, `db->Close()` failures, OS `new(std::nothrow)` OOM, and `try/catch`-guarded elastic BlockCache callbacks (rolling back `current_elastic_cache_bytes_` instead of calling `std::terminate()`).
- **RocksDB Tee Logger + `EventListener`** in `src/storage/rocks_engine.cpp`:
  - Preserves bounded-rotation native `<data_dir>/LOG` (`max_log_file_size = 10 MiB`, `keep_log_file_num = 5`) via `rocksdb::CreateLoggerFromOptions`, wrapped by `TeeRocksLogger` mirroring `WARN`/`ERROR`/`FATAL` into `RSQL_LOG(STORAGE, ...)`.
  - Attaches `RocksEventListener` logging `OnStallConditionsChanged`, `OnBackgroundError`, `OnErrorRecoveryEnd`, and `DEBUG`-level `OnFlushCompleted` / `OnCompactionCompleted`.
- Eliminate every P0 silent error swallow across `cooperative_scheduler.cpp`, `txn_write_buffer.cpp`, `catalog_store.cpp`, `columnar_manager.cpp`, `database.cpp`, `spill_engine.cpp`, `sorted_spill_file.cpp`, `ddl_executor.cpp`, and `stats_manager.cpp`.
- Automated regression tests via `ScopedLogCapture` covering every critical M2 invariant (`SqlStateLogLevel` at `INFO`, `wal_sync_poisoned_` `CRITICAL`, RocksDB `EventListener`/`TeeRocksLogger`, PAX XXH3 corruption `ERROR` vs. GC-lag `WARN`, scheduler exception & swallow paths, elastic cache exception recovery).

### Non-Goals (Deferred to M3 / M4)
- Full P1 operational lifecycle logs (startup recovery summaries, `~Database()` phase timings, deadlock WFG details, SSI escalation details, GC-pinned warnings, `ChangeStream` overflow, `alter_table_executor.cpp`, 60s health heartbeat, runtime GUCs) — M3.
- P2 execution/optimizer diagnostics (AQE, skew-slice, DPhyp→GOO, Flight Recorder) — M4.
- Changing any SQL error code, retry semantics, or transaction visibility/fail-stop behavior — M2 adds observability and exception safety (`resize_fn` rollback) without altering functional engine semantics.

### Anti-Goals
- Emitting synchronous `ERROR`/`CRITICAL` logs while holding `TxnManager::publish_mu_`, `TxnManager::wal_sync_mu_`, `CooperativeScheduler::mu_`, or `RootMemoryPool::elastic_mu_` (must NEVER nest disk I/O or `g_runtime_mu` inside engine core mutexes!).
- Violating RockSQL's `<rocksdb/...>` compile firewall (`scripts/check_layer_deps.py`: `<rocksdb/...>` must remain strictly confined to `src/storage/rocks_engine.cpp`).
- Flooding logs in high-frequency failure loops (rate-limit internal repeat-failure paths via `RSQL_LOG_EVERY_N_MS`, while keeping per-query `Session::LogQueryError` exact and unthrottled).
- Dropping `<data_dir>/LOG` rotation bounds or leaking unclosed `va_list` copies in `TeeRocksLogger`.

---

## 3. Architectural Constraints

1. **Lock-Hierarchy Safety**:
   - In `TxnManager`, capture `const bool became_poisoned = !wal_sync_poisoned_;` under `publish_mu_`/`wal_sync_mu_`, release the locks, and emit `RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned", ...)` strictly **outside** `wal_sync_mu_` and `publish_mu_`.
   - In `RootMemoryPool::MaybeAdjustElasticCache()`, capture exception info inside `try/catch` and log strictly **after** releasing `elastic_mu_` (or ensure `elastic_mu_` is released before emitting synchronous `ERROR`).
   - In `RocksEventListener` callbacks (`OnBackgroundError`, `OnStallConditionsChanged`), never acquire any RockSQL engine lock or block on RocksDB; `RSQL_LOG` is leaf-only and safe on RocksDB background threads.
2. **Header Layering**:
   - `SqlStateLogLevel(SqlState)` lives in `src/common/logging.hpp` (which already includes `common/status.hpp`), NOT in `status.hpp` (avoiding circular includes).
   - All RocksDB bridge classes (`TeeRocksLogger`, `RocksEventListener`) live in an anonymous namespace inside `src/storage/rocks_engine.cpp` (0 `<rocksdb/...>` headers exposed in any `.hpp`).
3. **Rule 2aa & Zero Exceptions**:
   - Every new log uses `RSQL_LOG*` / `RSQL_LOG_EVERY_N_MS` / `LogIfError` (never raw `spdlog::*`).
   - `RootMemoryPool::MaybeAdjustElasticCache()` remains `noexcept`; catching exceptions from `resize_fn` prevents `std::terminate()` and restores `current_elastic_cache_bytes_`.

---

## 4. Approaches Considered (RocksDB `info_log`)

### Approach 1: Replace `db_options.info_log` Completely
- Custom `rocksdb::Logger` drops `<data_dir>/LOG` and routes `WARN+` to `STORAGE` `WARN`/`ERROR`/`CRITICAL` and `INFO` to `STORAGE` `DEBUG`.
- **Trade-offs**: Single log file across the entire process, but loses RocksDB's native low-level compaction/SST diagnostic dumps at default `INFO` verbosity.

### Approach 2 (Selected): Tee Dual-Write (`TeeRocksLogger` + Bounded Native `<data_dir>/LOG`)
- Configure `db_options.max_log_file_size = 10 MiB` and `db_options.keep_log_file_num = 5` (preventing unbounded `<data_dir>/LOG` growth), construct the native file logger via `rocksdb::CreateLoggerFromOptions(data_dir, db_options, &native_logger)`, and wrap it in `TeeRocksLogger` which delegates all methods to `native_logger` while mirroring `WARN_LEVEL` / `ERROR_LEVEL` / `FATAL_LEVEL` messages into `RSQL_LOG(STORAGE, WARN/ERROR/CRITICAL, "rocksdb_log", ...)`.
- **Trade-offs**: Keeps bounded native RocksDB `LOG` on disk for deep LSM post-mortem (TiKV/CockroachDB pattern) while surfacing every RocksDB warning/error immediately in RockSQL's structured log pipeline (including JSON mode).

**Decision**: User selected **Approach 2**.

---

## 5. Detailed Design

### 5.1 Exhaustive `SqlStateLogLevel(SqlState)` (`src/common/logging.hpp`, `src/server/session.cpp`)

Define `[[nodiscard]] constexpr LogLevel SqlStateLogLevel(SqlState state) noexcept` in `src/common/logging.hpp` with an exhaustive `switch (state)` (no `default:` label, so `-Wswitch` forces any future `SqlState` enumerator to be classified deliberately):

| `LogLevel` | `SqlState` Enumerators |
| :--- | :--- |
| `LogLevel::ERROR` | `INTERNAL_ERROR` (`XX000`) |
| `LogLevel::WARN` | `SERIALIZATION_FAILURE` (`40001`), `DEADLOCK_DETECTED` (`40P01`), `DISK_FULL` (`53100`), `OUT_OF_MEMORY` (`53200`), `TOO_MANY_CONNECTIONS` (`53300`), `CONFIGURATION_LIMIT_EXCEEDED` (`53400`), `LOCK_NOT_AVAILABLE` (`55P03`), `QUERY_CANCELED` (`57014`), `ADMIN_SHUTDOWN` (`57P01`), `IDLE_IN_TRANSACTION_SESSION_TIMEOUT` (`25P03`), `PROTOCOL_VIOLATION` (`08P01`), `SEQUENCE_GENERATOR_LIMIT_EXCEEDED` (`2200H`) |
| `LogLevel::DEBUG` | All remaining client/user/syntax/binding/constraint/feature-not-supported SQLSTATEs (`OK`, `42xxx`, `23xxx`, `22xxx` except `2200H`, `21000`, `2BP01`, `25xxx` except `25P03`, `26000`, `34000`, `3B001`, `3F000`, `54000`, `54001`, `55000`, `55P02`, `0A000`) |

In `Session::LogQueryError` (`src/server/session.cpp`): replace the ad-hoc `if/else if` ladder with `const LogLevel level = SqlStateLogLevel(err.sql_state());` and keep exact per-query emission via `RSQL_LOG_LEVEL(SQL, level, "query_error", ...)`.

### 5.2 Fail-Stop & Data-Integrity Critical Diagnostics

1. **`TxnManager` (`src/txn/txn_manager.cpp`)**:
   - **Fail-stop `wal_sync_poisoned_ = true`** (3 sites: Group Commit Stage 3 `L1809-1813`, `ExecuteLargeTxnChunkedCommit` `L2418-2422`, `ExecuteBarrierDdlCommit` `L2822-2826`):
     - Track `bool became_poisoned = false;` inside the lock; immediately after releasing `publish_mu_` (and `wal_sync_mu_`), if `became_poisoned`, emit:
       ```cpp
       RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned",
                KV("source", source_tag),      // "group_commit" | "large_txn_rollback" | "barrier_ddl_rollback"
                KV("first_ts", first_ts),
                KV("max_ts", max_ts),
                KV("accepted_count", accepted_count),
                KV("sqlstate", cause.sql_state()),
                KV("msg", cause.message()));
       ```
   - **Stage 1 `WriteBatch` failure** (`L1565-1584`): emit `RSQL_LOG(TXN, ERROR, "group_commit_write_batch_failed", KV("first_ts", first_ts), KV("max_ts", max_ts), KV("accepted_count", accepted_count), KV("sqlstate", write_status.sql_state()), KV("msg", write_status.message()))` right after `ReleaseOrHandoffLeader()`.
2. **`PointExecutor` (`src/execution/point_executor.cpp:811-816`)**:
   - On secondary index entry pointing to missing table row: emit `RSQL_LOG(EXEC, ERROR, "point_select_orphan_index_entry", KV("table_id", plan.table->table_id), KV("table", plan.table->table_name), KV("index_id", plan.index_id), KV("storage_id", read_sid))` before returning `INTERNAL_ERROR`.
3. **`RocksEngine` (`src/storage/rocks_engine.cpp`)**:
   - `RocksStorageIterator::Timestamp()` (`L565-572`): on `!rocksdb::DecodeU64Ts(raw_ts, &ts).ok()`, emit `RSQL_LOG_EVERY_N_MS(STORAGE, ERROR, 5000, "rocksdb_udt_decode_failed", KV("raw_len", raw_ts.size()))` before returning `0`.
   - `RocksEngine::Impl::~Impl()` (`L99`) and `RocksEngine::Open` `cleanup_handles` (`L1099`): capture `const rocksdb::Status close_st = db->Close();`; if `!close_st.ok()`, emit `RSQL_LOG(STORAGE, ERROR, "rocksdb_close_failed", KV("msg", close_st.ToString()))`.
4. **`RootMemoryPool` & `TrackedByteBuffer` (`src/common/memory_pool.cpp`)**:
   - `TrackedByteBuffer::Reserve()` (`L1338-1346`): when `new (std::nothrow) uint8_t[n]` returns `nullptr`, emit `RSQL_LOG(GOVERNANCE, ERROR, "os_heap_alloc_failed", KV("requested_bytes", n))` before returning `OUT_OF_MEMORY`.
   - `RootMemoryPool::MaybeAdjustElasticCache()` (`L280-283`): wrap `elastic_cfg_.resize_fn(static_cast<size_t>(target_cache))` in `try/catch`; on exception, roll back `current_elastic_cache_bytes_.store(cur_cache, std::memory_order_relaxed)`, copy the error string, release `elastic_mu_`, and emit `RSQL_LOG(GOVERNANCE, ERROR, "elastic_cache_resize_exception", KV("old_bytes", cur_cache), KV("target_bytes", target_cache), KV("msg", err_msg))`.

### 5.3 RocksDB Tee Logger & `EventListener` (`src/storage/rocks_engine.cpp`)

Include `<rocksdb/env.h>` and `<rocksdb/listener.h>` strictly inside `src/storage/rocks_engine.cpp`:

1. **Bounded Native Log Rotation + `TeeRocksLogger`**:
   - Set `db_options.max_log_file_size = 10u * 1024u * 1024u;` (`10 MiB`) and `db_options.keep_log_file_num = 5u;`.
   - Ensure `data_dir` exists (`std::filesystem::create_directories(data_dir, ec)`) before calling `rocksdb::CreateLoggerFromOptions(data_dir, db_options, &native_logger)`. (If `CreateLoggerFromOptions` fails, emit `RSQL_LOG(STORAGE, WARN, "rocksdb_logger_create_failed", KV("data_dir", data_dir), KV("msg", st.ToString()))` and proceed with RocksDB default logger rather than failing open.)
   - `TeeRocksLogger : public rocksdb::Logger`:
     - Stores `std::shared_ptr<rocksdb::Logger> inner_`.
     - Delegates `Close`, `LogHeader`, `Logv(fmt, ap)`, `GetLogFileSize`, `Flush`, `GetInfoLogLevel`, `SetInfoLogLevel` to `inner_`.
     - In `Logv(const rocksdb::InfoLogLevel log_level, const char* format, va_list ap)`:
       - Before delegating to `inner_->Logv(log_level, format, ap)`, check if `log_level >= rocksdb::InfoLogLevel::WARN_LEVEL`.
       - If so, map `WARN_LEVEL` → `LogLevel::WARN`, `ERROR_LEVEL` → `LogLevel::ERROR`, `FATAL_LEVEL` / `HEADER_LEVEL` (no, only `>= WARN_LEVEL`: `WARN_LEVEL=2`, `ERROR_LEVEL=3`, `FATAL_LEVEL=4`; ignore `HEADER_LEVEL=5`!) → `LogLevel::CRITICAL`.
       - When `ShouldLog(LogComp::STORAGE, mapped_level)`: `va_copy(ap_copy, ap)` → `std::vsnprintf(stack_buf, sizeof(stack_buf), format, ap_copy)` → `va_end(ap_copy)` → emit `RSQL_LOG_LEVEL(STORAGE, mapped_level, "rocksdb_log", KV("msg", std::string_view(stack_buf)))`.
       - Always forward original `ap` to `inner_->Logv(log_level, format, ap)`.
     - *(Critical detail: in RocksDB, `InfoLogLevel::HEADER_LEVEL` has numeric value `5` > `FATAL_LEVEL (4)`. Checking `log_level == WARN_LEVEL || log_level == ERROR_LEVEL || log_level == FATAL_LEVEL` avoids mirroring startup banner headers as `CRITICAL`!)*

2. **`RocksEventListener : public rocksdb::EventListener`**:
   - Registered on `db_options.listeners.push_back(std::make_shared<RocksEventListener>())`.
   - Callbacks implemented:
     - `OnStallConditionsChanged(const rocksdb::WriteStallInfo& info)`:
       - Maps `WriteStallCondition` (`kNormal` / `kDelayed` / `kStopped`) to `"normal"` / `"delayed"` / `"stopped"`.
       - Entering `kDelayed` or `kStopped` → `RSQL_LOG(STORAGE, WARN, "rocksdb_write_stall", KV("cf", info.cf_name), KV("prev", prev_str), KV("cur", cur_str))`.
       - Recovering to `kNormal` → `RSQL_LOG(STORAGE, INFO, "rocksdb_write_stall_cleared", KV("cf", info.cf_name), KV("prev", prev_str))`.
     - `OnBackgroundError(rocksdb::BackgroundErrorReason reason, rocksdb::Status* bg_error)`:
       - Emits `RSQL_LOG(STORAGE, ERROR, "rocksdb_background_error", KV("reason", ReasonName(reason)), KV("msg", bg_error ? bg_error->ToString() : ""))` (never modifies `*bg_error`).
     - `OnErrorRecoveryEnd(const rocksdb::BackgroundErrorRecoveryInfo& info)`:
       - If `info.new_bg_error.ok()` → `RSQL_LOG(STORAGE, INFO, "rocksdb_error_recovered", KV("old_err", info.old_bg_error.ToString()))`; else → `RSQL_LOG(STORAGE, ERROR, "rocksdb_error_recovery_failed", KV("old_err", info.old_bg_error.ToString()), KV("new_err", info.new_bg_error.ToString()))`.
     - `OnFlushCompleted(rocksdb::DB*, const rocksdb::FlushJobInfo& info)`:
       - `RSQL_LOG(STORAGE, DEBUG, "rocksdb_flush_completed", KV("cf", info.cf_name), KV("file_number", info.file_number), KV("triggered_slowdown", info.triggered_writes_slowdown), KV("triggered_stop", info.triggered_writes_stop))`.
     - `OnCompactionCompleted(rocksdb::DB*, const rocksdb::CompactionJobInfo& info)`:
       - If `!info.status.ok()` → `RSQL_LOG(STORAGE, WARN, "rocksdb_compaction_failed", KV("cf", info.cf_name), KV("base_level", info.base_input_level), KV("output_level", info.output_level), KV("msg", info.status.ToString()))`.
       - Else → `RSQL_LOG(STORAGE, DEBUG, "rocksdb_compaction_completed", KV("cf", info.cf_name), KV("base_level", info.base_input_level), KV("output_level", info.output_level), KV("input_bytes", info.stats.total_input_bytes), KV("output_bytes", info.stats.total_output_bytes), KV("elapsed_ms", LogFixed2{static_cast<double>(info.stats.elapsed_micros) / 1000.0}))`.

### 5.4 Eliminating All P0 Silent Error Swallows

| File | Location | Old Swallowed Path | New Structured Log |
| :--- | :--- | :--- | :--- |
| `src/common/cooperative_scheduler.cpp` | `FinishSpawnWorker` (`L2036-2042`) | `catch (bad_alloc / system_error / ...)` returns `false` silently; 7 `(void)` callers | `RSQL_LOG_EVERY_N_MS(GOVERNANCE, ERROR, 1000, "scheduler_thread_spawn_failed", KV("is_control", ticket.is_control), KV("is_core", ticket.is_core), KV("msg", ex_msg))` |
| `src/common/cooperative_scheduler.cpp` | `GeneralWorkerLoop` (`L2302-2308`), `ControlWorkerLoop` (`L2434-2440`) | `try { local_task(); } catch (...) {}` | Separate `catch (const std::exception& ex)` + `catch (...)` emitting `RSQL_LOG(GOVERNANCE, ERROR, "scheduler_task_uncaught_exception", KV("worker_id", worker_id), KV("lane", "general"|"control"), KV("msg", ...))` |
| `src/txn/txn_write_buffer.cpp` | `CommitStatement` `abort_partial_commit` (`L1336, L1343`) | `(void)UnwindUndoTo(...)` & `(void)MaybeSpillBoundary()` | `LogIfError(LogComp::TXN, LogLevel::ERROR, "txn_write_buffer_unwind_failed", unwind_st, KV("target_undo_pos", pre_stmt_undo_pos))`; `LogIfError(LogComp::TXN, LogLevel::WARN, "txn_write_buffer_spill_boundary_failed", spill_st)` |
| `src/catalog/catalog_store.cpp` | `BuildRyowSnapshot` (`L1713-1724`) | Silent `return base;` when scan/decode/apply fails | `RSQL_LOG(TXN, ERROR, "catalog_ryow_snapshot_fallback", KV("txn_id", txn.txn_id()), KV("sqlstate", fail_st.sql_state()), KV("msg", fail_st.message()))` |
| `src/columnar/columnar_manager.cpp` | `RecoverOnOpen` (`L228-255, L304-306`) | Discards `loaded_res.status()` before Branch 3 rebuild; no error log if rebuild fails | Classify before Branch 3: if `!loaded_res.ok()` → `RSQL_LOG(COLUMNAR, ERROR, "columnar_recovery_corrupt_replica_dir", KV("table_id", ...), KV("replica_id", ...), KV("sqlstate", ...), KV("msg", ...))`; else if `storage_id`/`applied_ts > recovered_ts` mismatch or GC gap (`applied_ts + 1 < full_history_ts_low`) → `RSQL_LOG(COLUMNAR, WARN, "columnar_recovery_rebuild_required", KV("reason", ...), ...)`; if `BuildSnapshotSegmentsToDir` fails → `RSQL_LOG(COLUMNAR, ERROR, "columnar_recovery_rebuild_failed", ...)` |
| `src/columnar/columnar_manager.cpp` | `WaitForVisibleTs` (`L686, L737`) | `if (Status st = SyncOneReplica(rep); !st.ok()) return false;` | `RSQL_LOG_EVERY_N_MS(COLUMNAR, WARN, 5000, "columnar_wait_sync_failed", KV("table_id", table_id), KV("replica_id", rep->replica_id()), KV("sqlstate", st.sql_state()), KV("msg", st.message()))` before returning `false` |
| `src/columnar/columnar_manager.cpp` | `FlushAllReplicas` (`L762, L774`) | `(void)SyncOneReplica(rep)` and silent drop of errors after `first_err` | `LogIfError(LogComp::COLUMNAR, LogLevel::WARN, "columnar_flush_sync_failed", sync_st, KV("table_id", rep->table_id()), KV("replica_id", rep->replica_id()))`; log `WARN` for every failing `rep->FlushDelta(table)` |
| `src/server/database.cpp` | `~Database()` (`L86, L96`), `RunVacuumBody` (`L797, L812-818`), `RunAutoAnalyzeBody` (`L607, L1010, L1072, L1087, L1153`) | `(void)FlushDirtyMutationCounters()`, `(void)FlushAllReplicas()`, `(void)CompactEligibleReplicas()`, `(void)RunAutoAnalyzeBody("background")` | Replace every `(void)` with `LogIfError(...)` (`GOVERNANCE` for mutation counters / auto-analyze lock failure; `COLUMNAR` for flush/compact) |
| `src/common/io/spill_engine.cpp` & `sorted_spill_file.cpp` | `CloseAndUnlink` (`L256-265`), `~SpillEngine` (`L772`), `DestroyBlock` (`L1482`), rollback `FtruncateAll` (`spill_engine.cpp:1677, 2113`, `sorted_spill_file.cpp:120, 1016`) | Discarded `::unlink` (`errno != ENOENT`) and `(void)FtruncateAll(...)` | `RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_unlink_failed", KV("path", path), KV("errno", err), KV("msg", std::strerror(err)))` when `err != ENOENT`; `LogIfError(LogComp::STORAGE, LogLevel::WARN, "spill_rollback_truncate_failed", st)` |
| `src/ddl/ddl_executor.cpp` | `PrebuiltColumnarBackfill::CleanupStagingDirNow` (`L133-140`) | `fs::remove_all(staging_dir, ec)` ignores `ec` | If `ec`: `RSQL_LOG(COLUMNAR, WARN, "columnar_staging_cleanup_failed", KV("table_id", table_id), KV("replica_id", new_replica_id), KV("dir", staging_dir), KV("msg", ec.message()))` |
| `src/catalog/stats_manager.cpp` | `UpdateTableStats` (`L649, L651-655, L790`), `OnTableDropped` (`L884`), `OnStatsCleared` (`L918`) | `(void)engine_->DeleteSys/PutSys/WriteBatch` and silent `mut_st` failure | `LogIfError(LogComp::GOVERNANCE, LogLevel::WARN, "stats_sys_persist_failed", ...)` |

---

## 6. Verification & Automated Test Plan

1. **New M2 regression tests (via `ScopedLogCapture`)**:
   - **`SqlStateLogLevel` unit test**: verifies every elevated operational SQLSTATE (`53200`, `53100`, `40P01`, `55P03`, `57014`, `25P03`, `53300`, `53400`, `57P01`, `2200H`, `40001`, `08P01`) maps to `WARN`, `XX000` maps to `ERROR`, and syntax/constraint errors map to `DEBUG`; plus live `Session` tests verifying `53200` (OOM) and `55P03` (lock timeout) emit `WARN` at default `INFO`.
   - **`TxnManager` `wal_sync_poisoned_` & Stage 1 `WriteBatch` test**: using existing `TxnManager` test fault-injection hooks (`SetBeforeWalSyncHookForTest` / `SetBeforeWriteBatchHookForTest`), assert `CRITICAL` `"wal_sync_poisoned"` and `ERROR` `"group_commit_write_batch_failed"` appear in `ScopedLogCapture` at default `INFO`.
   - **RocksDB Tee Logger + `EventListener` test**: open a `RocksEngine`, assert `<data_dir>/LOG` is created (native Tee preserved), trigger a flush (`Flush()` or compaction) with `STORAGE=debug` and assert `"rocksdb_flush_completed"` (or `"rocksdb_compaction_completed"`) is captured.
   - **Columnar corruption vs. GC-lag recovery test**: corrupt a `.pax` file byte (breaking XXH3 checksum) and run `RecoverOnOpen()`, asserting `ERROR` `"columnar_recovery_corrupt_replica_dir"` is emitted before `"columnar_recovery_full_rebuild"`.
   - **Scheduler uncaught exception & `RootMemoryPool` elastic-cache exception test**: throw inside a `CooperativeScheduler::TrySubmit` task and assert `ERROR` `"scheduler_task_uncaught_exception"` is emitted; throw inside `ElasticCacheConfig::resize_fn` and assert `ERROR` `"elastic_cache_resize_exception"` is emitted and `CurrentElasticCacheBytes()` rolls back cleanly without terminating!
2. **Full verification gates**:
   - `python3 scripts/check_layer_deps.py` (`0` SCCs, `<rocksdb/...>` firewall, Rule 2n & Rule 2aa passing)
   - `ctest --test-dir build -L "storage_txn|server_wire|engine_unit" --output-on-failure -j`
   - `build-tsan` & `build-asan` on `Logging*`, `TxnMvcc*`, `CooperativeScheduler*`, `MemoryPool*`, `Columnar*`.
