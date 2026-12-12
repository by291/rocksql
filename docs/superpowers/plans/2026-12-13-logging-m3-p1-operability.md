# M3 P1 Operational Lifecycle, Health Heartbeat & Runtime Operability Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add full production operational visibility (startup recovery, phased shutdown, lock/SSI/GC/ChangeStream pressure, memory/spill/scheduler governance, columnar full lifecycle, complete DDL/MDL/cancel audit trail), an active-only 60s health heartbeat, runtime log GUCs (`log_min_duration_statement`, `rocksql.log_level`, `rocksql.log_components`), `SIGHUP` logrotate reopen, `pg_catalog.rocksql_log_stats`, and updated observability docs.

**Architecture:** All new logs emit strictly outside core engine mutexes (`LockManager`, `SsiManager`, `ChangeStream`, `CooperativeScheduler`, `RootMemoryPool`, `ColumnarReplica::mutate_mu_`, `CatalogStore`/`SequenceManager`) and NEVER inside `HandleEnterBlocking()`. Runtime log GUCs use a new `GucMutability::GLOBAL_ADMIN` tier (`SET` hot-updates global atomic levels, `RESET`/`= DEFAULT` restores `DbConfig` defaults, `SET LOCAL` returns `55P02`, `RESET ALL` preserves operator-tuned log levels). `main.cpp` blocks `SIGHUP`/`SIGINT`/`SIGTERM` strictly BEFORE `InitLogging()` so `spdlog` background threads inherit the blocked signal mask.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RockSQL Logging v2 (`RSQL_LOG*`, `RSQL_LOG_EVERY_N_MS`, `LogIfError`, `ScopedLogCapture`), `GucRegistry`, `VirtualCatalogRegistry`, GTest.

**Spec:** `docs/superpowers/specs/2026-12-13-logging-m3-p1-operability-design.md`

## Global Constraints

- Strict 15-library acyclic DAG + `<rocksdb/...>` firewall + Rule 2n TLS allowlist + Rule 2aa raw-`spdlog` ban (`python3 scripts/check_layer_deps.py`).
- Zero synchronous logging inside core mutexes or `CooperativeScheduler::HandleEnterBlocking()`.
- Zero extra background threads in embedded `DbConfig{}` default (`health_log_interval_ms = 0`; standalone CLI defaults to `60000`).
- Follow RockSQL code style: logical blank lines, detailed comments, meaningful responsibility-grouped commits (no `phase*` messages).

## Review Focus

- **`main.cpp` signal mask ordering**: `BlockShutdownSignals()` MUST run before `InitLogging(...)` so `SIGHUP` cannot terminate the server via `spdlog` worker threads.
- **`ReopenLogFile()`**: Must preserve live runtime-tuned `g_global_level` / `g_comp_overrides` and accumulate `old_rt->thread_pool->overrun_counter()` monotonically across `SIGHUP`.
- **`RootMemoryPool::TryReserve`**: Never emit `WARN memory_pool_exhausted` for spillable `STANDARD` probes (which drive normal `SpillEngine` LRU eviction loops).
- **`ColumnarReplica::Compact()`**: Capture `output_segments = merged_segments.size()` before `PublishSnapshotLocked(std::move(...))` and unlock `mutate_mu_` before logging.
- **`GLOBAL_ADMIN` GUC**: Reject `SET LOCAL` before outside-txn no-op branch; `RESET ALL` must NOT clobber `rocksql.log_level` / `rocksql.log_components`.

---

### Task 1: Startup Recovery & Phased Shutdown Visibility

**Files:**
- Modify: `src/storage/rocks_engine.cpp`
- Modify: `src/txn/txn_manager.cpp`
- Modify: `src/catalog/catalog_store.cpp`
- Modify: `src/catalog/deferred_drop_queue.cpp`
- Modify: `src/catalog/sequence_manager.cpp`
- Modify: `src/server/database.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Emit `rocksdb_udt_ts_low_harmonized` (`WARN`) and `rocksdb_opened` (`INFO`) in `RocksEngine::Open`.
- [ ] **Step 2**: Emit `large_txn_recovery_rollback` (`WARN`), `large_txn_recovery_complete` (`INFO`), and `chunked_commit_emergency_rollback` (`WARN`) in `src/txn/txn_manager.cpp`.
- [ ] **Step 3**: Emit `catalog_recovered` (`INFO`), `columnar_replica_id_exhausted` (`ERROR`, lock-free), `deferred_drops_recovered` (`INFO`), `deferred_drop_columnar_callback_unset` (`WARN`), `sequence_orphan_sys_key_skipped` (`DEBUG`), and `oid_exhausted`/`rowid_exhausted` (`ERROR`, lock-free).
- [ ] **Step 4**: Emit phased `database_closed` (`INFO`) timing in `~Database()`.
- [ ] **Step 5**: Add startup/shutdown regression test, build, test, and commit (`feat(ops): add startup recovery and phased database shutdown logging`).

---

### Task 2: Concurrency, GC, Group Commit & ChangeStream Diagnostics

**Files:**
- Modify: `src/txn/lock_manager.cpp`
- Modify: `src/txn/ssi_manager.cpp`
- Modify: `src/txn/txn_manager.cpp`
- Modify: `src/txn/change_stream.cpp`
- Modify: `src/server/database.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Emit lock-free `deadlock_detected` (`WARN`), `lock_timeout` (`WARN`), `lock_escalated` (`INFO`), and `lock_escalation_skipped_contended` (`DEBUG`) in `src/txn/lock_manager.cpp`.
- [ ] **Step 2**: Emit lock-free `ssi_lock_escalated` (`WARN`, rate-limited) and `ssi_serialization_abort` (`DEBUG`) in `src/txn/ssi_manager.cpp`.
- [ ] **Step 3**: Emit rate-limited `wal_sync_slow` (`WARN`, `>= 50ms`) in `src/txn/txn_manager.cpp`, plus `mvcc_gc_columnar_lag_guard` and `mvcc_gc_pinned` (`WARN`, rate-limited) in `src/server/database.cpp`.
- [ ] **Step 4**: Emit lock-free rate-limited `change_stream_oversized_reset` (`WARN`) and `change_stream_resync_required` (`WARN`) in `src/txn/change_stream.cpp`.
- [ ] **Step 5**: Add deadlock / lock-timeout / SSI / ChangeStream regression tests, build, test, and commit (`feat(txn): add lock, SSI, WAL stall, GC lag, and ChangeStream diagnostics`).

---

### Task 3: HTAP Governance Diagnostics (Memory / Spill / Scheduler)

**Files:**
- Modify: `src/common/memory_pool.cpp`
- Modify: `src/common/io/spill_engine.cpp`
- Modify: `src/common/cooperative_scheduler.cpp`
- Modify: `src/server/resource_scheduler.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Emit lock-free `elastic_cache_resized` (`INFO`), rate-limited `oltp_shield_activated` (`WARN`), non-spillable/OLTP `memory_pool_exhausted` (`WARN`), and `memory_pool_force_overshoot` (`WARN`) in `src/common/memory_pool.cpp`.
- [ ] **Step 2**: Emit rate-limited `spill_quota_exceeded` (`WARN`), `spill_zstd_compress_fallback` (`WARN`), `spill_decompress_failed` (`ERROR`), `spill_evict_failed` (`WARN`), and `spill_io_throttled` (`WARN`) in `src/common/io/spill_engine.cpp`.
- [ ] **Step 3**: Emit lock-free rate-limited `scheduler_queue_full`, `scheduler_max_threads_saturated` (ONLY outside `HandleEnterBlocking()`), `scheduler_stranding_wake`, and single-site `scheduler_limits_reconfigured` (`INFO`) in `src/common/cooperative_scheduler.cpp`; add `try/catch` guards in `GcLoop`/`AutoAnalyzeLoop` and lock-free `auto_analyze_submit_dropped` (`WARN`) in `src/server/resource_scheduler.cpp`.
- [ ] **Step 4**: Add memory/spill/scheduler regression tests, build, test, and commit (`feat(governance): log memory pool, spill engine, and scheduler pressure events`).

---

### Task 4: Columnar Replica Full Lifecycle Logging

**Files:**
- Modify: `src/columnar/columnar_replica.cpp`
- Modify: `src/columnar/columnar_manager.cpp`
- Modify: `src/columnar/columnar_scan_session.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Emit `columnar_segment_unlink_failed` (`WARN`, `noexcept`-safe), `columnar_live_resync_rebuild` (`WARN`), `columnar_replica_truncated` (`INFO`), `columnar_delta_flushed` (`DEBUG`), `columnar_compaction_aborted` (`DEBUG`), and lock-free `columnar_compaction_complete` (`INFO`) in `src/columnar/columnar_replica.cpp`.
- [ ] **Step 2**: Emit `columnar_backfill_started` / `columnar_backfill_complete` / `columnar_replica_activated` / `columnar_replica_disabled` (`INFO`) in `src/columnar/columnar_manager.cpp`, and rate-limited `columnar_scan_fallback` (`WARN`) in `src/columnar/columnar_scan_session.cpp`.
- [ ] **Step 3**: Add columnar lifecycle regression test, build, test, and commit (`feat(columnar): add backfill, activation, compaction, truncate, and fallback lifecycle logs`).

---

### Task 5: Complete DDL, MDL & Admin Cancel/Terminate Audit Trail

**Files:**
- Modify: `src/ddl/alter_table_executor.cpp`
- Modify: `src/ddl/ddl_executor.cpp`
- Modify: `src/server/metadata_lock_planner.cpp`
- Modify: `src/common/session_activity.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Add `AlterTableExecStats` and emit `ddl_alter_table` (`INFO`), `ddl_alter_columnar_replica` (`INFO`), `alter_table_schema_history_rewrite_fallback` (`WARN`), `alter_table_pk_rewrite_spilled` (`WARN`), and rate-limited `alter_table_fk_verify_full_scan_fallback` (`WARN`) in `src/ddl/alter_table_executor.cpp`.
- [ ] **Step 2**: Enrich `ddl_drop_table` / `ddl_drop_index` with concrete names + cascade counts and add `AUDIT` `INFO` logs for `TRUNCATE`, `DROP/CREATE/ALTER SCHEMA`, `CTAS`, `VIEW`, `TYPE`, and `STATISTICS` in `src/ddl/ddl_executor.cpp`.
- [ ] **Step 3**: Emit `mdl_acquire_failed` (`DEBUG`), `mdl_closure_retry` (`DEBUG`), `mdl_closure_retry_exhausted` (`WARN`) in `src/server/metadata_lock_planner.cpp`, and `admin_cancel_backend` / `admin_terminate_backend` (`AUDIT` `INFO`) in `src/common/session_activity.cpp`.
- [ ] **Step 4**: Add DDL & admin cancel audit tests, build, test, and commit (`feat(audit): complete ALTER TABLE, DDL, MDL, and backend cancel/terminate audit logs`).

---

### Task 6: Health Heartbeat, Runtime Log GUCs, `SIGHUP` Reopen, `rocksql_log_stats` & Docs

**Files:**
- Modify: `src/common/logging.hpp`, `src/common/logging.cpp`
- Modify: `src/common/config.hpp`
- Modify: `src/server/cli_config.cpp`
- Modify: `src/server/session_config.hpp`, `src/server/guc_registry.hpp`, `src/server/guc_registry.cpp`, `src/server/session.cpp`
- Modify: `src/server/resource_scheduler.hpp`, `src/server/resource_scheduler.cpp`
- Modify: `src/server/database.hpp`, `src/server/database.cpp`
- Modify: `src/catalog/pg_catalog/live_tables.cpp`
- Modify: `src/main.cpp`
- Modify: `docs/operations-and-observability.md`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Add `FormatComponentLogLevels()`, `ApplyComponentLogLevels()`, `GetLogFormat()`, and `ReopenLogFile()` (preserving runtime levels + monotonic dropped counter) in `src/common/logging.{hpp,cpp}`.
- [ ] **Step 2**: Add `GucMutability::GLOBAL_ADMIN` + `GucSetContext::db_config` + `log_min_duration_statement` (`USERSET`), `rocksql.log_level` (`GLOBAL_ADMIN`), and `rocksql.log_components` (`GLOBAL_ADMIN`); update `Session::ShouldLogQueryComplete` / `LogQueryComplete`.
- [ ] **Step 3**: Register `pg_catalog.rocksql_log_stats` in `src/catalog/pg_catalog/live_tables.cpp`.
- [ ] **Step 4**: Add `DbConfig::health_log_interval_ms`, `--health-log-interval-ms`, `ResourceScheduler` optional `health_thread_`, and `Database::EmitHealthSummaryNow()` active-only heartbeat.
- [ ] **Step 5**: Move `BlockShutdownSignals()` strictly before `InitLogging()` in `src/main.cpp` and wire `SIGHUP` -> `ReopenLogFile()`.
- [ ] **Step 6**: Update `docs/operations-and-observability.md` and add unit tests covering runtime GUCs, `ReopenLogFile()`, `rocksql_log_stats`, and `EmitHealthSummaryNow()`.
- [ ] **Step 7**: Commit (`feat(ops): add runtime log GUCs, SIGHUP log reopen, rocksql_log_stats, and 60s health heartbeat`), update `docs/operations-and-observability.md`, and run full verification (`check_layer_deps.py`, default CTest, `build-tsan`, `build-asan`, live `rocksql-server` `SIGHUP` smoke).
