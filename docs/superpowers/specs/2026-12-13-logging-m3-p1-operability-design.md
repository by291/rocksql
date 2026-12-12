# Milestone 3 Design: P1 Operational Lifecycle, Health Heartbeat & Runtime Operability

- **Date**: 2026-12-13
- **Status**: Approved
- **Roadmap Ref**: Milestone 3 of [`docs/roadmaps/logging-and-diagnostics-roadmap.md`](../../roadmaps/logging-and-diagnostics-roadmap.md)
- **Prerequisites**: Milestone 1 (`fc0b5f9..3f54b4c`) & Milestone 2 (`14ec42f..e36e2bb`) — landed on `main`.

---

## 1. Intent & Why

Milestones 1 and 2 established RockSQL's structured logging v2 pipeline, RocksDB Tee/`EventListener` bridge, unified `SqlStateLogLevel`, and P0 fail-stop/silent-swallow diagnostics. However, real production incidents still lack operational visibility and zero-restart tunability across six areas:

1. **Startup recovery & graceful shutdown are opaque**: operators cannot see how long RocksDB open/UDT harmonization, pending large-txn crash rollbacks, catalog recovery, or phased `~Database()` teardown took.
2. **Concurrency, GC & ChangeStream pressure leave no root-cause trail**: deadlock victims/blockers, `lock_timeout` waits, lock/SSI escalations, SSI abort patterns (`pattern_a/b/c`), slow `SyncWAL()` stalls, GC-pinned watermarks, `kColumnarGcLagGuardTs` escape valves, and `ChangeStream` ring evictions / `RESYNC_REQUIRED` events are silent.
3. **HTAP governance transitions are invisible**: elastic BlockCache resize decisions, `OLTP_SHIELDED` bypass/exhaustion, `ForceReserve` overshoots, `SpillEngine` `53100` quota breaches / Zstd anomalies / eviction failures / prolonged `ThrottleWrite` waits, `CooperativeScheduler` `QUEUE_FULL` / `max_threads` saturation / stranding wakes / `ReconfigureLimits`, and `ResourceScheduler` `GcLoop` exceptions / `AUTO-ANALYZE` submission drops emit no logs.
4. **Columnar replica lifecycle lacks operational milestones**: online backfill start/finish, activation/disable, compaction savings & Phase-3 aborts, `TRUNCATE`, live `RESYNC_REQUIRED` full rebuild, catch-up lag fallback to row-store, and `LiveSegment` unlink errors are unlogged.
5. **DDL & Admin audit trail is incomplete**: `alter_table_executor.cpp` (4,000 LOC) emits 0 logs (`ALTER TABLE` instant vs. full rewrite, columnar enable/disable, `kMaxSchemaHistoryVersions` rewrite fallback, PK-rewrite spill, $O(N \times M)$ FK fallback); `ddl_executor.cpp` misses `TRUNCATE`, `DROP SCHEMA`, `CTAS`, `VIEW`/`TYPE`/`SCHEMA`/`STATISTICS` audits and concrete cascade counts; `metadata_lock_planner.cpp` misses MDL failures/retries; `pg_cancel_backend` / `pg_terminate_backend` emit no `AUDIT` log.
6. **Zero-restart operability & periodic health heartbeat are missing**: operators cannot tune `log_min_duration_statement`, `rocksql.log_level`, or `rocksql.log_components` at runtime, cannot `SIGHUP`-reopen log files for `logrotate`, cannot inspect logging health via `pg_catalog.rocksql_log_stats`, and have no 60s active-only `health_summary` heartbeat.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Workstream 1 — Startup Recovery & Graceful Shutdown**: structured `INFO`/`WARN`/`ERROR` milestones across `RocksEngine::Open`, `TxnManager::RecoverPendingLargeTxns` & chunked-commit emergency rollbacks, `CatalogStore`/`DeferredDropQueue`/`SequenceManager` recovery & OID/`_rowid` exhaustion, and phased `~Database()` timing.
- **Workstream 2 — Concurrency, GC, Group Commit & ChangeStream**: lock-free-outside-mutex diagnostics across `LockManager`, `SsiManager`, `TxnManager` Stage 2 `SyncWAL` stalls, `Database::RunVacuumBody` GC-pinned / columnar lag-guard warnings, and `ChangeStream` oversized/eviction/`RESYNC_REQUIRED`.
- **Workstream 3 — HTAP Governance (Memory / Spill / Scheduler)**: diagnostics in `RootMemoryPool`, `SpillEngine`, `CooperativeScheduler`, and `ResourceScheduler` (including `try/catch` guards around `GcLoop` & `AutoAnalyzeLoop`).
- **Workstream 4 — Columnar Replica Full Lifecycle**: `INFO`/`WARN`/`DEBUG` logs across `columnar_replica.cpp`, `columnar_manager.cpp`, and `columnar_scan_session.cpp`.
- **Workstream 5 — DDL, MDL & Admin Audit Trail**: full audit & degradation diagnostics in `alter_table_executor.cpp`, `ddl_executor.cpp`, `metadata_lock_planner.cpp`, and `session_activity.cpp`.
- **Workstream 6 — Health Heartbeat & Runtime Operability**:
  - Active-only 60s `health_summary` (`OPS` `INFO`), controlled by `DbConfig::health_log_interval_ms` (`0` default in embedded `DbConfig{}`, `60000` default in standalone `rocksql-server` CLI via `--health-log-interval-ms` / `ROCKSQL_HEALTH_LOG_INTERVAL_MS`).
  - `log_min_duration_statement` (`USERSET`, transactional, synchronized with `DbConfig::slow_query_ms`), `rocksql.log_level` & `rocksql.log_components` (`GLOBAL_ADMIN` mutability tier).
  - `SIGHUP` log file reopen (`ReopenLogFile()`) integrated cleanly into `main.cpp`'s `pthread_sigmask` + `sigwait` loop.
  - `pg_catalog.rocksql_log_stats` virtual catalog view.
  - Updated `docs/operations-and-observability.md` covering all M1–M3 CLI flags, GUCs, `SIGHUP`, `rocksql_log_stats`, and log schema.

### Non-Goals
- P2 execution/optimizer diagnostics (`AQE`, `skew_slice_mode`, `DPhyp -> GOO`, `PSP`, `Flight Recorder`) — deferred to Milestone 4.
- Changing any SQL error code, MVCC isolation, lock ordering, or functional execution semantics.

### Anti-Goals
- **NEVER emit logs while holding core engine mutexes** (`LockManager::{wfg_mu, txn_shard.mu, key_shard.mu}`, `SsiManager::{graph_mu, shard.mu}`, `ChangeStream::state_->mu`, `CooperativeScheduler::mu_`, `RootMemoryPool::{elastic_mu_, oltp_reserve_mu_}`, `ColumnarReplica::mutate_mu_`, `CatalogStore::replica_id_mu_`, `SequenceManager::{id_mu_, refill_mu}`, `ResourceScheduler::auto_analyze_run_mu_`), and **NEVER emit logs inside `CooperativeScheduler::HandleEnterBlocking()`** (which runs synchronously from `ScopedBlockingWait` while callers may still hold `LockManager::key_shard.mu`, `SsiManager::graph_mu`, or `ColumnarReplica::snapshot_mu_`). Always capture local diagnostic fields under lock, unlock, then emit `RSQL_LOG*`.
- **NEVER spawn extra threads in embedded `DbConfig{}` default**: `health_log_interval_ms` defaults to `0` in `DbConfig{}` (and `60000` in standalone CLI), keeping all 1,000+ unit tests and `TSan`/`SIGKILL` harnesses thread-clean.
- **NEVER spam hot loops**: every repeatable warning (slow `SyncWAL`, `OLTP_SHIELDED`, `ForceReserve` overshoot, `53100` quota breach, `ThrottleWrite`, `QUEUE_FULL`, `max_threads` saturation, stranding wakes, GC-pinned, `VerifyChildRowMatchesParentFk` $O(N \times M)$ fallback, catch-up timeout fallback) MUST use `RSQL_LOG_EVERY_N_MS(...)`.
- **NEVER let `RESET ALL` / `DISCARD ALL` clobber operator-tuned global log levels** (`rocksql.log_level`, `rocksql.log_components`).

---

## 3. Architectural Decisions (Approved)

### Decision 1: `GucMutability::GLOBAL_ADMIN` for `rocksql.log_level` & `rocksql.log_components`
- Add `GucMutability::GLOBAL_ADMIN` to `src/server/guc_registry.hpp`.
- Semantics:
  - `SET rocksql.log_level = 'debug'` / `SET rocksql.log_components = 'columnar=debug,txn=trace'` immediately updates the process-global atomic level table (`SetGlobalLogLevel` / `ApplyComponentLogLevels`) and emits `RSQL_LOG(AUDIT, INFO, "guc_log_level_changed", ...)`.
  - `SHOW rocksql.log_level` / `SHOW rocksql.log_components` reads live global state (`LogLevelName(GetGlobalLogLevel())` / `FormatComponentLogLevels()`).
  - `RESET rocksql.log_level` and `SET rocksql.log_level = DEFAULT` (`stmt.is_reset || stmt.is_default`) restore startup `DbConfig::log_level` (fallback `"info"` if `ctx.db_config == nullptr`); `RESET rocksql.log_components` / `= DEFAULT` restores startup `DbConfig::log_components` (fallback `""`). Add `const DbConfig* db_config = nullptr;` to `GucSetContext` and populate it in `Session::ExecuteSetGuc`.
  - `SET LOCAL` on a `GLOBAL_ADMIN` GUC is rejected with `SqlState::CANT_CHANGE_RUNTIME_PARAM` (`55P02`: `"parameter \"...\" cannot be set locally in a transaction"`) strictly **before** `GucRegistry::ExecuteSet`'s outside-transaction `SET LOCAL` no-op branch, preventing transaction-rollback races on global logging state.
  - `RESET ALL` resets all `USERSET` session GUCs ONLY and intentionally leaves `GLOBAL_ADMIN` log levels untouched so connection poolers issuing `RESET ALL` / `DISCARD ALL` never erase an operator's live debug setting.

### Decision 2: Dedicated Lightweight Health Heartbeat Thread in `ResourceScheduler`
- Add `uint64_t health_log_interval_ms = 0;` to `DbConfig` (`0` = disabled in embedded `DbConfig{}`; standalone `rocksql-server` CLI defaults to `60000`, overridden by `--health-log-interval-ms` / `ROCKSQL_HEALTH_LOG_INTERVAL_MS`, bounds `[0, 86400000]`).
- `ResourceScheduler::StartMaintenance(...)` accepts a third optional callback `std::function<void()> health_tick_fn = {}` and spawns `health_thread_` ONLY when `config_.health_log_interval_ms > 0 && health_tick_fn`.
- `ResourceScheduler::Stop()` stops & joins `health_thread_` alongside `auto_analyze_thread_` and `gc_thread_` strictly BEFORE `scheduler_->Stop()`, preserving the strict TSan teardown ordering.
- `Database` exposes `EmitHealthSummaryNow(bool force = false)` for deterministic unit testing and wraps the periodic tick with `try/catch`.

---

## 4. Detailed Design by Workstream

### 4.1 Workstream 1 — Startup Recovery & Graceful Shutdown
1. **`src/storage/rocks_engine.cpp`**:
   - Capture `open_start = steady_clock::now()` at the start of `RocksEngine::Open()`.
   - In `harmonize_cf`: when `recovered_ts_low > cur_low`, emit `RSQL_LOG(STORAGE, WARN, "rocksdb_udt_ts_low_harmonized", KV("cf", cf_name), KV("old_ts_low", cur_low), KV("new_ts_low", recovered_ts_low))`.
   - Before returning the opened engine, emit `RSQL_LOG(STORAGE, INFO, "rocksdb_opened", KV("data_dir", data_dir), KV("full_history_ts_low", recovered_ts_low), KV("block_cache_bytes", eff_block_cache_bytes), KV("write_buffer_bytes", eff_write_buffer_bytes), KV("bg_jobs", eff_bg_jobs), KV("elapsed_ms", LogFixed2{elapsed_ms}))`.
2. **`src/txn/txn_manager.cpp`**:
   - `RecoverPendingLargeTxns`: capture `t0`; emit `RSQL_LOG(TXN, WARN, "large_txn_recovery_rollback", KV("pending_ts", pending_ts), KV("restore_ts", restore_ts))` per rolled-back uncommitted large txn, and if `stale_manifest_keys.size() > 0 || active_pending_ts.size() > 0`, emit `RSQL_LOG(TXN, INFO, "large_txn_recovery_complete", KV("rolled_back", active_pending_ts.size()), KV("stale_cleaned", stale_manifest_keys.size()), KV("final_ts", *recovered_ts), KV("elapsed_ms", LogFixed2{elapsed_ms}))`.
   - `ExecuteLargeTxnChunkedCommit` & `ExecuteBarrierDdlCommit`: on runtime mid-stream emergency rollback (after `ReleaseOrHandoffLeader()` or outside commit locks), emit `RSQL_LOG(TXN, WARN, "chunked_commit_emergency_rollback", KV("source", "large_txn"|"barrier_ddl"), KV("txn_id", txn->txn_id_), KV("commit_ts", commit_ts), KV("restore_ts", restore_ts), KV("chunks_flushed", flushed_intermediate_chunks), KV("sqlstate", stream_st.sql_state()), KV("msg", stream_st.message()), KV("elapsed_ms", LogFixed2{elapsed_ms}))`.
3. **`src/catalog/{catalog_store,deferred_drop_queue,sequence_manager}.cpp`**:
   - `CatalogStore::LoadFromDisk`: emit `RSQL_LOG(OPS, INFO, "catalog_recovered", KV("schemas", ...), KV("tables", ...), KV("views", ...), KV("types", ...), KV("sequences", ...), KV("pending_drops", ...), KV("next_replica_id", ...), KV("elapsed_ms", LogFixed2{elapsed_ms}))` strictly after releasing `snapshot_lock_`.
   - `CatalogStore::AllocateColumnarReplicaId`: unlock `replica_id_mu_` before emitting `RSQL_LOG(TXN, ERROR, "columnar_replica_id_exhausted", ...)` on overflow.
   - `DeferredDropQueue::LoadFromDisk`: if `loaded_count > 0`, emit `RSQL_LOG(OPS, INFO, "deferred_drops_recovered", KV("count", loaded_count), KV("max_drop_id", max_drop_id))`.
   - `DeferredDropQueue::Reclaim`: when `!reclaimed_columnar_ids.empty() && drop_cb == nullptr`, emit `RSQL_LOG(COLUMNAR, WARN, "deferred_drop_columnar_callback_unset", KV("count", reclaimed_columnar_ids.size()), KV("safe_gc_ts", safe_gc_ts))`.
   - `SequenceManager::LoadFromDisk`: emit `RSQL_LOG(OPS, DEBUG, "sequence_orphan_sys_key_skipped", KV("kind", "rowid"|"sequence"), KV("id", ...))` for orphaned `cf_sys` entries.
   - `SequenceManager::AllocateFromCounter` & `AllocateFromCommittedRowIdSlot`: unlock `id_mu_` / `slot->refill_mu` before emitting `RSQL_LOG(TXN, ERROR, "oid_exhausted", KV("key", counter->sys_key))` / `RSQL_LOG(TXN, ERROR, "rowid_exhausted", KV("table_id", table_id))`.
4. **`src/server/database.cpp`**:
   - In `~Database()`: capture `t0`, time the explicit teardown steps (`scheduler_ms`, `catalog_flush_ms`, `columnar_flush_ms`, `total_ms` — preserving exact C++ member destruction order so `engine_` stays alive until `catalog_`/`txn_manager_`/`columnar_manager_` destructors complete), and emit `RSQL_LOG(OPS, INFO, "database_closed", KV("data_dir", config_.data_dir), KV("scheduler_ms", LogFixed2{...}), KV("catalog_flush_ms", LogFixed2{...}), KV("columnar_flush_ms", LogFixed2{...}), KV("total_ms", LogFixed2{...}))`.

### 4.2 Workstream 2 — Concurrency, GC, Group Commit & ChangeStream
1. **`src/txn/lock_manager.cpp`**:
   - Deadlock (`AcquireInternal` pre-enqueue `L1505` & post-wake `L1698`): unlock `key_lock`, `txn_lock`, `wfg_lock` BEFORE emitting `RSQL_LOG(TXN, WARN, "deadlock_detected", KV("victim_txn_id", txn_id), KV("victim_pid", session_pid), KV("table_id", table_id), KV("mode", RowLockModeName(mode)), KV("blocker_txn_id", first_blocker_txn_id), KV("blocker_count", blocker_count))`.
   - Lock timeout (`L1511` & `L1683`): unlock all 3 locks BEFORE emitting `RSQL_LOG(TXN, WARN, "lock_timeout", KV("txn_id", txn_id), KV("pid", session_pid), KV("table_id", table_id), KV("mode", RowLockModeName(mode)), KV("timeout_ms", lock_timeout_ms), KV("blocker_txn_id", first_blocker_txn_id))`.
   - Row-to-table escalation (`TryEscalateTableDataLock`): lock-free after `L1082` emit `RSQL_LOG(TXN, INFO, "lock_escalated", KV("txn_id", txn_id), KV("table_id", table_id), KV("mode", RowLockModeName(target_mode)), KV("freed_locks", freed_count), KV("freed_bytes", freed_bytes))`; on contended skip emit `RSQL_LOG(TXN, DEBUG, "lock_escalation_skipped_contended", ...)` strictly after releasing `txn_lock`.
2. **`src/txn/ssi_manager.cpp`**:
   - Predicate & write-set table escalation (`OnReadPoint`/`OnReadPoints`/`OnReadRange`/`BuildWriteSets` caller): strictly outside `graph_mu` / `shard.mu`, emit `RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "ssi_lock_escalated", KV("kind", "predicate"|"write"), KV("txn_id", txn_id), KV("table_id", table_id), KV("limit", ...))`.
   - SSI abort (`ValidateCommit`, `OnReadOnlyCommit`, `OnRead*`, `RecordReadMatchesAndCheckPatternB`): strictly outside `graph_mu` / `shard_locks`, emit `RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id), KV("pattern", "doomed"|"pattern_a"|"pattern_b"|"pattern_c"), KV("peer_txn_id", peer_id), KV("read_ts", read_ts))` (remember `Session::LogQueryError` already logs the `40001` query failure at `WARN` — keeping SSI graph detail at `DEBUG` avoids double-`WARN` noise while giving full pattern/peer forensics when `txn=debug` is enabled!).
3. **`src/txn/txn_manager.cpp`**:
   - Stage 2 `SyncWAL()` slow stall (`L1736`, lock-free): when `sync_status.ok() && sync_elapsed_us >= 50'000` (`50 ms`), emit `RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "wal_sync_slow", KV("elapsed_ms", LogFixed2{sync_elapsed_us / 1000.0}), KV("first_ts", first_ts), KV("max_ts", max_ts), KV("batch_txns", accepted_count))`.
4. **`src/server/database.cpp`**:
   - `RunVacuumBody`:
     - When columnar lag guard escape valve triggers (`min_applied < min_allowed_gc_ts`): emit `RSQL_LOG_EVERY_N_MS(TXN, WARN, 10000, "mvcc_gc_columnar_lag_guard", KV("min_applied_ts", min_applied), KV("safe_gc_ts", safe_gc_ts), KV("oldest_active_read_ts", oldest_active_read_ts), KV("lag_ts", oldest_active_read_ts - min_applied))`.
     - When GC is pinned by an active reader (`!safe_ts_advanced && current_global_ts > oldest_active_read_ts && (current_global_ts - oldest_active_read_ts >= 10'000 || pending_drops >= 16)`): emit `RSQL_LOG_EVERY_N_MS(TXN, WARN, 30000, "mvcc_gc_pinned", KV("oldest_active_read_ts", oldest_active_read_ts), KV("current_ts", current_global_ts), KV("ts_lag", current_global_ts - oldest_active_read_ts), KV("pending_drops", pending_drops))`.
5. **`src/txn/change_stream.cpp`**:
   - Unlock `state_->mu` before logging:
     - `Publish` / `PublishOversized` oversized reset: `RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "change_stream_oversized_reset", KV("max_commit_ts", max_commit_ts), KV("batch_bytes", batch_bytes), KV("max_ring_bytes", max_ring_bytes), KV("active_subscribers", active_subs))`.
     - `Poll` eviction-triggered `RESYNC_REQUIRED`: `RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "change_stream_resync_required", KV("sub_id", sub_id), KV("sub_next_seq", sub_next_seq), KV("evicted_seq", evicted_seq), KV("evicted_ts", evicted_ts), KV("latest_ts", latest_ts))`.

### 4.3 Workstream 3 — HTAP Governance (Memory / Spill / Scheduler)
1. **`src/common/memory_pool.cpp`**:
   - `MaybeAdjustElasticCache()` (strictly after releasing `elastic_mu_`): on successful resize, emit `RSQL_LOG(GOVERNANCE, INFO, "elastic_cache_resized", KV("old_bytes", old_bytes), KV("new_bytes", new_bytes), KV("query_used_bytes", query_used), KV("shared_budget_bytes", shared))`.
   - `TryReserve()` (strictly after releasing `oltp_reserve_mu_`):
     - When `OLTP_SHIELDED` triggers shield bypass (global full, drew from OLTP shield): `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "oltp_shield_activated", KV("requested_bytes", bytes), KV("oltp_used_bytes", cur_oltp), KV("oltp_shield_bytes", oltp_shield_bytes_), KV("total_bytes", cur_total), KV("global_limit_bytes", global_limit_))`.
     - When `TryReserve` fails on a **non-spillable** or **`OLTP_SHIELDED`** allocation (`!is_spillable || cls == MemoryClass::OLTP_SHIELDED`): `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "memory_pool_exhausted", KV("tier", TierName(tier)), KV("requested_bytes", bytes), KV("total_bytes", cur_total), KV("global_limit_bytes", global_limit_))`. (Spillable `STANDARD` probes intentionally return `false` to drive normal `SpillEngine` LRU eviction loops and must NOT spam `WARN`.)
   - `ForceReserve()` (lock-free after `oltp_reserve_mu_` or atomic add): when `global_limit_ > 0 && next_total > global_limit_`, emit `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "memory_pool_force_overshoot", KV("tier", TierName(tier)), KV("bytes", bytes), KV("total_bytes", next_total), KV("global_limit_bytes", global_limit_))`.
2. **`src/common/io/spill_engine.cpp`**:
   - `TryReserveDiskBytes` `53100 DISK_FULL` breach: `RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_quota_exceeded", KV("requested_bytes", bytes), KV("live_disk_bytes", cur), KV("max_disk_bytes", cfg_.max_disk_bytes))`.
   - Zstd unexpected compress error (`CompressBlockBestEffort` / `EncodePreframedBlock`): `RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_zstd_compress_fallback", KV("raw_len", raw_len), KV("msg", ZSTD_getErrorName(comp_bytes)))`.
   - Zstd decompress corruption (`DecompressBlockPayload`): `RSQL_LOG(STORAGE, ERROR, "spill_decompress_failed", KV("stored_len", stored_len), KV("expected_raw_len", raw_len), KV("msg", ZSTD_getErrorName(decoded)))`.
   - `EvictUnlinkedEntryLocked` spill failure (lock-free after `lk.unlock()`): `RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_evict_failed", KV("block_id", id), KV("raw_len", raw_len), KV("sqlstate", spill_st.sql_state()), KV("msg", spill_st.message()))`.
   - `ThrottleWrite` prolonged wait (`elapsed_ms >= 50.0`): `RSQL_LOG_EVERY_N_MS(STORAGE, WARN, 5000, "spill_io_throttled", KV("bytes", bytes), KV("wait_ms", LogFixed2{elapsed_ms}), KV("rate_limit_bps", cfg_.max_write_bytes_per_sec))`.
3. **`src/common/cooperative_scheduler.cpp` & `src/server/resource_scheduler.cpp`**:
   - `TrySubmit` `QUEUE_FULL` (strictly outside `mu_`): `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "scheduler_queue_full", KV("tier", TierName(tier)), KV("queued", queued), KV("max_queued", max_queued))`.
   - Elastic `max_threads` saturation (strictly outside `mu_`, and ONLY in lock-free callers `TrySubmit`, `YieldIfHigherPriorityWaiting`, `GeneralWorkerLoop` — NEVER inside `HandleEnterBlocking()`): `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "scheduler_max_threads_saturated", KV("lane", "general"|"control"), KV("threads", ...), KV("max_threads", ...))`.
   - Stranding-prevention wake in `CooperativeScheduler::YieldIfHigherPriorityWaiting` (strictly outside `mu_`): `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "scheduler_stranding_wake", KV("tier", ...), KV("general_threads", ...), KV("max_threads", ...))`.
   - `CooperativeScheduler::ReconfigureLimits` (single emission site, lock-free after `mu_` release — not duplicated in `ResourceScheduler::ReconfigureLimits`): `RSQL_LOG(GOVERNANCE, INFO, "scheduler_limits_reconfigured", KV("compute_cores", ...), KV("olap_max_cores", ...), KV("interactive_max_cores", ...), KV("max_threads", ...))`.
   - `ResourceScheduler::GcLoop` & `AutoAnalyzeLoop`: wrap `RunGcNow()` / `RunAutoAnalyzeNow()` in `try/catch` emitting `RSQL_LOG(OPS, ERROR, "maintenance_loop_uncaught_exception", KV("loop", "gc"|"auto_analyze"), KV("msg", ...))`.
   - `ResourceScheduler::RunAutoAnalyzeNow`: unlock `auto_analyze_run_mu_` before logging `RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "auto_analyze_submit_dropped", KV("reason", ...))`.

### 4.4 Workstream 4 — Columnar Replica Full Lifecycle
1. **`src/columnar/columnar_replica.cpp`**:
   - `LiveSegment::~LiveSegment() noexcept`: if `fs::remove(pax_path, ec)` or `del_path` fails with `ec` (and `ec != std::errc::no_such_file_or_directory`), emit `RSQL_LOG_EVERY_N_MS(COLUMNAR, WARN, 5000, "columnar_segment_unlink_failed", KV("segment_id", segment_id), KV("path", ...), KV("msg", ec.message()))` inside `try/catch`.
   - `SyncFromChangeStream` live `RESYNC_REQUIRED`: emit `RSQL_LOG(COLUMNAR, WARN, "columnar_live_resync_rebuild", KV("table_id", table_id_), KV("replica_id", replica_id_), KV("resync_ts", resync_ts), KV("generation", new_gen), KV("segments", seg_count), KV("elapsed_ms", LogFixed2{elapsed_ms}))`.
   - `ApplyEventLocked` `TRUNCATE`: emit `RSQL_LOG(COLUMNAR, INFO, "columnar_replica_truncated", KV("table_id", table_id_), KV("replica_id", replica_id_), KV("commit_ts", ev.commit_ts), KV("dropped_segments", old_seg_count), KV("generation", new_gen))`.
   - `FlushDeltaLocked`: emit `RSQL_LOG(COLUMNAR, DEBUG, "columnar_delta_flushed", KV("table_id", table_id_), KV("replica_id", replica_id_), KV("segment_id", ...), KV("rows", ...), KV("file_bytes", ...), KV("applied_ts", new_applied), KV("segments", new_segments.size()))`.
   - `Compact()` (switch Phase 3 `std::lock_guard` to `std::unique_lock` and unlock `mutate_mu_` strictly before logging; capture `output_segments = merged_segments.size()` before `PublishSnapshotLocked(std::move(merged_segments), ...)`):
     - Phase 3 aborts (`L757`, `L767`): `RSQL_LOG(COLUMNAR, DEBUG, "columnar_compaction_aborted", KV("table_id", table_id_), KV("replica_id", replica_id_), KV("reason", "epoch_changed"|"schema_changed"))`.
     - Completion (`L861`): `RSQL_LOG(COLUMNAR, INFO, "columnar_compaction_complete", KV("table_id", table_id_), KV("replica_id", replica_id_), KV("input_segments", base_segments.size()), KV("output_segments", output_segments), KV("new_segment_id", new_seg_id), KV("rows", out_rows), KV("file_bytes", out_bytes), KV("safe_gc_ts", safe_gc_ts), KV("elapsed_ms", LogFixed2{elapsed_ms}))`.
2. **`src/columnar/columnar_manager.cpp`**:
   - `PrebuildReplicaSnapshotToDir`: `INFO` `columnar_backfill_started` and `columnar_backfill_complete` (`table_id`, `replica_id`, `snapshot_ts`, `segments`, `rows`, `file_bytes`, `elapsed_ms`).
   - `OnReplicaCommitted` & `ActivatePrebuiltReplica`: `INFO` `columnar_replica_activated` (`table_id`, `replica_id`, `prebuilt`, `visible_ts`, `segments`).
   - `OnReplicaDisabledOrDropped` (outside `registry_mu_`): `INFO` `columnar_replica_disabled` (`table_id`, `replica_id`, `was_registered`).
3. **`src/columnar/columnar_scan_session.cpp`**:
   - `Open()` catch-up timeout fallback (`L233-238`): `RSQL_LOG_EVERY_N_MS(COLUMNAR, WARN, 5000, "columnar_scan_fallback", KV("reason", "catchup_timeout"), KV("table_id", table_->table_id), KV("table", table_->table_name), KV("replica_id", expected_replica_id), KV("read_ts", read_ts_), KV("visible_ts", replica->visible_ts()), KV("timeout_ms", req.catchup_timeout_ms), KV("fallback", "row_store"))`.

### 4.5 Workstream 5 — DDL, MDL & Admin Audit Trail
1. **`src/ddl/alter_table_executor.cpp`**:
   - Track lightweight `AlterTableExecStats { bool full_rewrite = false; uint64_t rows_rewritten = 0; bool spilled = false; }` inside `ExecuteAlterTableStatement`.
   - Emit `RSQL_LOG(AUDIT, INFO, "ddl_alter_table", KV("conn_id", ctx.conn_id), KV("txn_id", txn->txn_id()), KV("in_txn", ctx.in_explicit_txn), KV("table_id", initial_tbl->table_id), KV("schema", initial_tbl->schema_name), KV("table", current_table_name), KV("actions", stmt.actions.size()), KV("mode", stats.full_rewrite ? "full_rewrite" : "instant"), KV("rows_rewritten", stats.rows_rewritten), KV("spilled", stats.spilled), KV("elapsed_ms", LogFixed2{elapsed_ms}))`.
   - `HandleSetOrResetRelOptions`: emit `RSQL_LOG(AUDIT, INFO, "ddl_alter_columnar_replica", KV("table_id", cur.table_id), KV("table", cur.table_name), KV("enabled", target_enabled), KV("replica_id", ...), KV("online_backfill", ...))`.
   - `HandleAddColumn` & `HandleDropColumn`: when `schema_history.size() >= kMaxSchemaHistoryVersions` (or `schema_version == UINT16_MAX`) forces a full rewrite on an otherwise instant-eligible action, emit `RSQL_LOG(AUDIT, WARN, "alter_table_schema_history_rewrite_fallback", KV("table_id", cur.table_id), KV("table", cur.table_name), KV("schema_version", cur.schema_version), KV("history_len", cur.schema_history.size()))`.
   - `SpillableRowStream::SpillToDisk`: emit `RSQL_LOG(AUDIT, WARN, "alter_table_pk_rewrite_spilled", KV("mem_rows", mem_rows_.size()), KV("mem_bytes", mem_bytes_))` once when transitioning to disk spill.
   - `VerifyChildRowMatchesParentFk` $O(N \times M)$ fallback (`L662`): emit `RSQL_LOG_EVERY_N_MS(AUDIT, WARN, 5000, "alter_table_fk_verify_full_scan_fallback", KV("child_table", child.table_name), KV("parent_table", parent.table_name), KV("fk", fk.name))`.
2. **`src/ddl/ddl_executor.cpp`**:
   - Enrich `ddl_drop_table` with `tables` (comma-joined names, truncated cleanly by `QuoteLogValue`), `cascade`, `cascaded_views`, `stripped_fks`; enrich `ddl_drop_index` with `cascade`, `cascaded_fks`.
   - Add missing `AUDIT` `INFO` logs for: `ddl_create_schema`, `ddl_drop_schema` (with `schemas`, `cascade`, `dropped_tables`, `dropped_views`, `dropped_seqs`, `dropped_types`), `ddl_alter_schema`, `ddl_create_type`, `ddl_drop_type`, `ddl_create_view`, `ddl_drop_view`, `ddl_alter_view`, `ddl_create_statistics`, `ddl_drop_statistics`, `ddl_create_table_as` (`rows`, `skip_data`), `ddl_truncate` (`tables`, `total_tables`, `cascade`, `restart_identity`).
3. **`src/server/metadata_lock_planner.cpp`**:
   - `AcquireMdlTargets` failure (`L354`): `RSQL_LOG(TXN, DEBUG, "mdl_acquire_failed", KV("owner_id", owner_id), KV("table_id", table_id), KV("target", target.name), KV("mode", RowLockModeName(target.mode)), KV("timeout_ms", ctx.lock_timeout_ms), KV("sqlstate", acq_res.status().sql_state()))` (kept at `DEBUG` for target-name forensics because `LockManager::AcquireInternal` and `Session::LogQueryError` already emit `WARN` on `40P01`/`55P03` and client `57014` cancels are routine).
   - `AcquireClosureMdl` retry (`L413`): `RSQL_LOG(TXN, DEBUG, "mdl_closure_retry", KV("op", op_name), KV("attempt", attempt + 1), KV("max_retries", kMaxClosureRetries), KV("targets", targets.size()))`.
   - `AcquireClosureMdl` exhaustion (`L416`): `RSQL_LOG(TXN, WARN, "mdl_closure_retry_exhausted", KV("op", op_name), KV("owner_id", owner_id), KV("retries", kMaxClosureRetries))`.
4. **`src/common/session_activity.cpp`**:
   - `CancelByPid` & `TerminateByPid` (strictly outside `mu_`): `RSQL_LOG(AUDIT, INFO, "admin_cancel_backend", KV("target_pid", pid), KV("found", found))` / `RSQL_LOG(AUDIT, INFO, "admin_terminate_backend", KV("target_pid", pid), KV("found", found))`.

### 4.6 Workstream 6 — Health Heartbeat, Runtime GUCs, `SIGHUP` & `pg_catalog.rocksql_log_stats`
1. **Logging runtime helpers (`src/common/logging.{hpp,cpp}`)**:
   - `[[nodiscard]] std::string FormatComponentLogLevels();` — formats active explicit component overrides sorted by `LogComp` enum order (e.g. `"columnar=debug,txn=trace"`, or `""` when empty).
   - `[[nodiscard]] Status ApplyComponentLogLevels(std::string_view spec);` — atomically parses `spec` (if invalid, makes zero changes and returns `22023`), replaces explicit overrides under `g_config_mu`, and refreshes `g_effective_comp_levels`.
   - `[[nodiscard]] Status ReopenLogFile();` — saves active sink configuration (`file_path`, `max_file_bytes`, `max_files`, `format`, `async_mode`, `async_queue_size`, `flush_interval_sec`) in `InitLogging()`; on `ReopenLogFile()`, returns `Ok()` (no-op) if `file_path` is empty, otherwise rebuilds the rotating file sink while **preserving** live runtime-tuned `g_global_level` and `g_comp_overrides` (never reverting to startup levels), swaps runtime atomically under `g_runtime_mu`, accumulates `old_rt->thread_pool->overrun_counter()` into a monotonic process-wide atomic before draining/dropping `old_rt` (so `rocksql_log_stats.dropped_messages` never resets across `SIGHUP`), and emits `RSQL_LOG(OPS, INFO, "log_reopened", KV("file_path", ...))`.
   - `[[nodiscard]] LogFormat GetLogFormat() noexcept;` — returns active `LogFormat`.
2. **Runtime GUCs (`src/server/{session_config.hpp, guc_registry.hpp, guc_registry.cpp, session.cpp}`)**:
   - **`log_min_duration_statement`** (`USERSET`, transactional):
     - Added to `SessionGucs` as `int64_t log_min_duration_statement_ms = -1;` (initialized from `DbConfig::slow_query_ms`: `0 -> -1`, `> 0 -> slow_query_ms`).
     - Accepts `-1` (disabled), `0` (log all statements), or positive duration (`ms`/`s`/`min`/`h`, bare int = ms).
     - `Session::ShouldLogQueryComplete` and `Session::LogQueryComplete` read `config_.effective().log_min_duration_statement_ms` and update the check to `threshold_ms >= 0 && elapsed_ms >= static_cast<double>(threshold_ms)` (so `0` logs every statement and `-1` disables).
   - **`rocksql.log_level`** (`GLOBAL_ADMIN`):
     - `SET` parses via `ParseLogLevel` and calls `SetGlobalLogLevel(...)` + emits `AUDIT INFO guc_log_level_changed`.
     - `RESET` / `= DEFAULT` restores `ctx.db_config ? ctx.db_config->log_level : "info"`.
     - `SHOW` returns `LogLevelName(GetGlobalLogLevel())`.
   - **`rocksql.log_components`** (`GLOBAL_ADMIN`):
     - `SET` calls `ApplyComponentLogLevels(val)` + emits `AUDIT INFO guc_log_components_changed`.
     - `RESET` / `= DEFAULT` calls `ApplyComponentLogLevels(ctx.db_config ? ctx.db_config->log_components : "")`.
     - `SHOW` returns `FormatComponentLogLevels()`.
3. **`SIGHUP` log reopen (`src/main.cpp`)**:
   - Add `SIGHUP` to `BlockShutdownSignals()`'s `sigset_t`, and **move `BlockShutdownSignals()` strictly BEFORE `InitLogging(...)`** so `spdlog`'s async worker and periodic-flush threads inherit the blocked `SIGHUP`/`SIGINT`/`SIGTERM` mask (otherwise a `SIGHUP` delivered to a `spdlog` thread would terminate the server).
   - Loop in `main()`: if `sig == SIGHUP`, call `ReopenLogFile()` (logging `OPS WARN log_reopen_failed` on failure) and continue awaiting signals; on `SIGINT`/`SIGTERM`, break and shut down cleanly.
4. **Virtual View `pg_catalog.rocksql_log_stats` (`src/catalog/pg_catalog/live_tables.cpp`)**:
   - Single-row live view reading directly from `rocksql_common` (`GetLogStats()`, `GetGlobalLogLevel()`, `GetLogFormat()`, `FormatComponentLogLevels()`) — zero new coupling on `EngineTelemetryProvider`!
   - Columns: `global_level (TEXT)`, `format (TEXT)`, `component_levels (TEXT)`, `async_mode (BOOL)`, `async_queue_size (INT8)`, `dropped_messages (INT8)`, `emitted_trace (INT8)`, `emitted_debug (INT8)`, `emitted_info (INT8)`, `emitted_warn (INT8)`, `emitted_error (INT8)`, `emitted_critical (INT8)`.
5. **Active-only 60s `health_summary` (`src/common/config.hpp`, `src/server/{cli_config,resource_scheduler,database}.{hpp,cpp}`)**:
   - `DbConfig::health_log_interval_ms = 0` (`--health-log-interval-ms` / `ROCKSQL_HEALTH_LOG_INTERVAL_MS`, CLI default `60000`).
   - `Database::EmitHealthSummaryNow(bool force = false)` snapshots existing `GetMemorySnapshot()`, `SnapshotStorageStats()`, `SnapshotSpillStats()`, `SnapshotSchedulerStats()`, `GetColumnarReplicaStats()`, `SessionRegistry::Count()`, and `GetLogStats()`.
   - Computes activity delta vs. previous tick (`last_health_state_` protected by `health_mu_`): emits `RSQL_LOG(OPS, INFO, "health_summary", KV("active_conns", ...), KV("mem_used_bytes", ...), KV("block_cache_bytes", ...), KV("l0_files", ...), KV("pending_compaction_bytes", ...), KV("write_stopped", ...), KV("gc_ts_lag", ...), KV("pending_drops", ...), KV("spill_disk_bytes", ...), KV("sched_queued", ...), KV("columnar_max_lag_ts", ...), KV("dropped_logs", ...))` ONLY when `force || has_activity || has_backlog`.
6. **Documentation (`docs/operations-and-observability.md`)**:
   - Document M1–M3 logging architecture, `--log-format`, `--log-components`, `--health-log-interval-ms`, `SIGHUP` logrotate reopen, `log_min_duration_statement`, `rocksql.log_level`, `rocksql.log_components`, `pg_catalog.rocksql_log_stats`, and canonical log event fields.

---

## 5. Verification & Automated Test Plan

1. **Unit & Integration Regression Tests (`ScopedLogCapture`)**:
   - Startup/shutdown: `rocksdb_opened`, `catalog_recovered`, `database_closed` phase timings.
   - Concurrency & GC: `deadlock_detected`, `lock_timeout`, `lock_escalated`, `ssi_serialization_abort` (`txn=debug`), `change_stream_resync_required`, `mvcc_gc_pinned`.
   - Governance: `elastic_cache_resized`, `spill_quota_exceeded`, `scheduler_queue_full`, `scheduler_limits_reconfigured`.
   - Columnar & DDL: `columnar_backfill_complete`, `columnar_replica_activated`, `columnar_compaction_complete`, `columnar_replica_truncated`, `ddl_alter_table` (instant vs. full rewrite), `ddl_truncate`, `ddl_drop_schema`, `admin_cancel_backend`.
   - Runtime Operability: `SET/SHOW/RESET log_min_duration_statement` (including `SET LOCAL` + `0` + `-1`), `SET/SHOW/RESET rocksql.log_level` & `rocksql.log_components` (including `SET LOCAL` rejection `55P02` and `RESET ALL` preservation), `ReopenLogFile()` after file rename (`logrotate` simulation), `SELECT * FROM pg_catalog.rocksql_log_stats`, and `EmitHealthSummaryNow()` active-only skip vs. emit.
2. **Verification Gates**:
   - `python3 scripts/check_layer_deps.py` (`0` SCCs, all compile firewalls passing).
   - Default `build/` unit suites + `build-tsan` + `build-asan`.
   - Live `rocksql-server` `SIGHUP` reopen + `log_min_duration_statement` / `rocksql_log_stats` smoke test.
