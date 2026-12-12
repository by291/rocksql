# M2 P0 Blind Spots, Unified Error Model & RocksDB Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate P0 production observability blind spots by unifying `SqlStateLogLevel`, bridging RocksDB's logger and `EventListener` into structured logs, logging fail-stop/corruption/OOM/scheduler faults safely outside core locks, and replacing all P0 silent error swallows with structured `RSQL_LOG*` / `LogIfError` calls.

**Architecture:** `SqlStateLogLevel(SqlState)` lives in `src/common/logging.hpp` (exhaustive `-Wswitch` mapping). RocksDB's `TeeRocksLogger` and `RocksEventListener` stay strictly confined inside `src/storage/rocks_engine.cpp` (zero `<rocksdb/...>` header leakage). Every critical diagnostic emitted near core locks (`TxnManager`, `RootMemoryPool`) releases mutexes before invoking synchronous `ERROR`/`CRITICAL` logging.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`), RocksDB 11.8 (`CreateLoggerFromOptions`, `Logger`, `EventListener`), RockSQL Logging v2 (`RSQL_LOG*`, `LogIfError`, `ScopedLogCapture`), GTest.

**Spec:** `docs/superpowers/specs/2026-12-13-logging-m2-p0-rocksdb-design.md`

## Global Constraints

- Strict 15-library acyclic DAG + `<rocksdb/...>` firewall + Rule 2n TLS allowlist + Rule 2aa raw-`spdlog` ban (`python3 scripts/check_layer_deps.py`).
- Never emit synchronous `ERROR`/`CRITICAL` logs while holding `TxnManager::publish_mu_`, `TxnManager::wal_sync_mu_`, `CooperativeScheduler::mu_`, or `RootMemoryPool::elastic_mu_`.
- Follow RockSQL code style: clear logical blank lines, detailed doc/inline comments, and meaningful responsibility-grouped commits (no `phase*` messages).

## Review Focus

- **`InfoLogLevel::HEADER_LEVEL` (value 5) in `TeeRocksLogger`**: Must NOT be mirrored as `CRITICAL` — mirror strictly `WARN_LEVEL`, `ERROR_LEVEL`, `FATAL_LEVEL` using `va_copy` before delegating to the native rotating logger.
- **Lock-release ordering on `wal_sync_poisoned_` & `elastic_cfg_.resize_fn` exceptions**: Capture state under lock, unlock, then log synchronously (`TSan`-verified).
- **`::unlink` `ENOENT` benign path in `SpillEngine`**: Only log `spill_unlink_failed` when `errno != ENOENT` (idempotent cleanup of already-deleted files is normal).
- **Columnar `RecoverOnOpen` corruption vs. GC lag**: Distinguish `!loaded_res.ok()` (`ERROR`) from valid-manifest GC lag / `storage_id` mismatch (`WARN`) before Branch 3 full rebuild.
- **Exhaustive `SqlStateLogLevel`**: No `default:` branch in `switch (state)` so `-Wswitch` catches future `SqlState` additions at compile time.

---

### Task 1: Exhaustive `SqlStateLogLevel` & `Session::LogQueryError` Wiring

**Files:**
- Modify: `src/common/logging.hpp`
- Modify: `src/server/session.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Add exhaustive `constexpr LogLevel SqlStateLogLevel(SqlState state) noexcept` to `src/common/logging.hpp` covering all 73 `SqlState` enumerators without a `default:` branch.
- [ ] **Step 2**: Update `Session::LogQueryError` in `src/server/session.cpp` to use `SqlStateLogLevel(err.sql_state())`.
- [ ] **Step 3**: Add unit tests in `tests/unit/logging_cli_test.cpp` verifying `SqlStateLogLevel` mappings and live `Session` `WARN` emission at default `INFO` for `53200` (OOM) and `55P03` (lock timeout).
- [ ] **Step 4**: Build, run `*Logging*`, and commit (`feat(logging): unify SqlStateLogLevel classification and elevate operational query errors to WARN`).

---

### Task 2: RocksDB `TeeRocksLogger`, `RocksEventListener` & Storage Close/UDT Diagnostics

**Files:**
- Modify: `src/storage/rocks_engine.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Implement `TeeRocksLogger` (wrapping `CreateLoggerFromOptions` with `max_log_file_size = 10 MiB`, `keep_log_file_num = 5`, `va_copy` mirroring strictly `WARN_LEVEL`/`ERROR_LEVEL`/`FATAL_LEVEL`) and `RocksEventListener` (`OnStallConditionsChanged`, `OnBackgroundError`, `OnErrorRecoveryEnd`, `OnFlushCompleted`, `OnCompactionCompleted`) in `src/storage/rocks_engine.cpp`.
- [ ] **Step 2**: Log `rocksdb_udt_decode_failed` (`ERROR`, rate-limited) in `RocksStorageIterator::Timestamp()` and `rocksdb_close_failed` (`ERROR`) on non-OK `db->Close()` in `~Impl()` and `cleanup_handles`.
- [ ] **Step 3**: Add a unit test verifying `<data_dir>/LOG` is created and `RocksEventListener` emits structured flush/compaction logs in `ScopedLogCapture(DEBUG)` + verify `python3 scripts/check_layer_deps.py`.
- [ ] **Step 4**: Build, run tests, and commit (`feat(storage): bridge RocksDB Tee logger, EventListener, and UDT/close error diagnostics`).

---

### Task 3: Fail-Stop WAL Poisoning, Scheduler, MemoryPool & Orphan Index Diagnostics

**Files:**
- Modify: `src/txn/txn_manager.cpp`
- Modify: `src/txn/txn_write_buffer.cpp`
- Modify: `src/execution/point_executor.cpp`
- Modify: `src/common/memory_pool.cpp`
- Modify: `src/common/cooperative_scheduler.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Emit outside-lock `CRITICAL` `wal_sync_poisoned` on first poison transition across all 3 sites in `src/txn/txn_manager.cpp` (Group Commit Stage 3, `ExecuteLargeTxnChunkedCommit`, `ExecuteBarrierDdlCommit`) and `ERROR` `group_commit_write_batch_failed` on Stage 1 failure.
- [ ] **Step 2**: Replace `(void)UnwindUndoTo(...)` and `(void)MaybeSpillBoundary()` in `src/txn/txn_write_buffer.cpp` with `LogIfError`.
- [ ] **Step 3**: Log `ERROR` `point_select_orphan_index_entry` in `src/execution/point_executor.cpp:811-816`.
- [ ] **Step 4**: Log `ERROR` `os_heap_alloc_failed` on `new (std::nothrow)` failure and wrap `elastic_cfg_.resize_fn` in `try/catch` with `current_elastic_cache_bytes_` rollback and outside-lock `ERROR` `elastic_cache_resize_exception` in `src/common/memory_pool.cpp`.
- [ ] **Step 5**: Log rate-limited `ERROR` `scheduler_thread_spawn_failed` in `FinishSpawnWorker` catches and `ERROR` `scheduler_task_uncaught_exception` in `GeneralWorkerLoop` / `ControlWorkerLoop` catches in `src/common/cooperative_scheduler.cpp`.
- [ ] **Step 6**: Add regression tests for `wal_sync_poisoned` (`SetBeforeWalSyncHookForTest`), Stage 1 `WriteBatch` failure (`SetBeforeWriteBatchHookForTest`), scheduler uncaught exception, and elastic-cache resize exception rollback.
- [ ] **Step 7**: Build, run `*Logging*`, `*TxnMvcc*`, `*CooperativeScheduler*`, `*MemoryPool*`, and commit (`feat(txn): log WAL fail-stop poisoning, scheduler/memory failures, and orphan index entries`).

---

### Task 4: Eliminate Silent Error Swallows in Columnar, Catalog, Database, Spill & DDL

**Files:**
- Modify: `src/catalog/catalog_store.cpp`
- Modify: `src/catalog/stats_manager.cpp`
- Modify: `src/columnar/columnar_manager.cpp`
- Modify: `src/server/database.cpp`
- Modify: `src/common/io/spill_engine.cpp`
- Modify: `src/common/io/sorted_spill_file.cpp`
- Modify: `src/ddl/ddl_executor.cpp`
- Test: `tests/unit/logging_cli_test.cpp`

- [ ] **Step 1**: Log `ERROR` `catalog_ryow_snapshot_fallback` in `CatalogStore::BuildRyowSnapshot` (`src/catalog/catalog_store.cpp`).
- [ ] **Step 2**: Replace `(void)` `cf_sys` swallows and silent `mut_st` failure in `src/catalog/stats_manager.cpp` with `LogIfError`.
- [ ] **Step 3**: In `src/columnar/columnar_manager.cpp`: log `ERROR` `columnar_recovery_corrupt_replica_dir` vs. `WARN` `columnar_recovery_rebuild_required` before Branch 3 rebuild and `ERROR` `columnar_recovery_rebuild_failed` on rebuild failure; log rate-limited `WARN` `columnar_wait_sync_failed` in `WaitForVisibleTs`; log per-replica sync & flush failures in `FlushAllReplicas()`.
- [ ] **Step 4**: Replace `(void)` swallows in `src/server/database.cpp` (`~Database()`, `RunVacuumBody()`, `RunAutoAnalyzeBody()`) with `LogIfError`.
- [ ] **Step 5**: Log rollback `FtruncateAll` failures and non-`ENOENT` `::unlink` failures in `src/common/io/spill_engine.cpp` and `src/common/io/sorted_spill_file.cpp`, and `PrebuiltColumnarBackfill::CleanupStagingDirNow` `ec` failures in `src/ddl/ddl_executor.cpp`.
- [ ] **Step 6**: Add PAX XXH3 corruption `RecoverOnOpen` regression test asserting `ERROR` `columnar_recovery_corrupt_replica_dir` is emitted before `columnar_recovery_full_rebuild`.
- [ ] **Step 7**: Build, run unit tests + `check_layer_deps.py`, commit (`fix(logging): eliminate silent error swallows across columnar, catalog, database, spill, and DDL`), then run TSan & ASan+UBSan verification.
