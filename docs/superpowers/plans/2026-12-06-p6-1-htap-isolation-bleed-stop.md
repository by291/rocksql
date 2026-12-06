# Phase 6.1 Implementation Plan: HTAP Isolation Bleed-Stop

> **For agentic workers:** Execute tasks inline using strict TDD (clean logical blank lines + detailed comments). Commit each task locally on `main` (NEVER `git push`).

**Goal:** Eliminate the four highest-impact single-node HTAP interference channels (H1 RocksDB cache/write-buffer isolation, H2 smart `GcLoop` + prefix Bloom conflict fix, H3 `OlapAdmissionGate` + full `ScopedBlockingWait` coverage, H4 non-blocking `Catalog` I/O + O(1) reverse FK index).

**Spec:** [2026-12-06-p6-1-htap-isolation-bleed-stop-design.md](../specs/2026-12-06-p6-1-htap-isolation-bleed-stop-design.md)

---

### Task 1 (H1): RocksDB Cache/WriteBuffer Isolation & `ScanReadOptions` Plumbing
- **Files:**
  - `src/common/config.hpp`
  - `src/server/cli_config.cpp`
  - `src/storage/rocks_engine.{hpp,cpp}`
  - `src/server/database.cpp`
  - `src/txn/txn_iterator.{hpp,cpp}`, `src/txn/txn.{hpp,cpp}`
  - `src/execution/operators/seq_scan.{hpp,cpp}`, `src/execution/operators/multi_index_scan.cpp`
  - `src/server/stats_analyzer.cpp`
  - `src/catalog/catalog.cpp`, `src/catalog/catalog_txn_overlay.cpp`
  - `tests/unit/phase6_1_test.cpp`, `CMakeLists.txt`
- **TDD Steps:**
  1. Add `block_cache_bytes`, `rocksdb_write_buffer_bytes`, `rocksdb_max_background_jobs`, and `max_concurrent_olap_queries` to `DbConfig` and `CliConfig` (registering all new `CLI::Option*` in `ValidateUnconsumedEnvVars`).
  2. Add `RocksEngineOptions` and single `RocksEngine::Open(data_dir, opts = {})` wiring shared `LRUCache` across `cf_default`/`cf_meta`/`cf_data`, independent `WriteBufferManager`, and `max_background_jobs` (retaining `max_subcompactions = 1`).
  3. Add `ScanReadOptions{fill_cache, auto_readahead, readahead_size}` (`kOltpScanReadOptions` / `kOlapScanReadOptions`), plumb through `TxnIterator` & `Transaction::Scan*`, and wire cold scan call sites (`PhysicalSeqScan` when large/unbounded, `StatsAnalyzer`, `CreateIndex`/`CreateIndexInTxn`, `MultiIndexScan` fallback).
  4. Write & run H1 unit tests in `tests/unit/phase6_1_test.cpp` verifying `block_cache` isolation, `WriteBufferManager`, `auto_readahead`, and `CliConfig` validation.
  5. Commit locally (`feat(phase6.1): H1 RocksDB cache isolation and ScanReadOptions plumbing`).

### Task 2 (H2): OLTP Conflict Prefix Bloom Fix & Smart `GcLoop` + Shutdown Cancellation
- **Files:**
  - `src/txn/txn_manager.cpp`
  - `src/storage/rocks_engine.{hpp,cpp}`
  - `src/txn/mvcc_gc.{hpp,cpp}`
  - `src/server/database.{hpp,cpp}`
  - `src/catalog/catalog.cpp`, `src/catalog/catalog_txn_overlay.cpp`
  - `tests/unit/mvcc_gc_test.cpp`, `tests/unit/phase6_1_test.cpp`
- **TDD Steps:**
  1. Switch `ExecuteDmlGroupBatch` and `ExecuteBarrierDdlCommit` to `NewPointDataIterator()`.
  2. Add `std::atomic<bool>* canceled` to `RocksEngine::CompactData` and `MvccGc::RunOnce` (keeping `exclusive_manual_compaction = true` for deterministic `is_full_compaction` tombstone purging), and add `gc_cancel_requested_` to `Database` (suppressing spurious shutdown `WARN`).
  3. Stop firing `NotifyDataRangeDeleted()` on deferred drop registration (only emit on actual synchronous `DeleteRange` writes); update `RunVacuumInternal("background")` skip gate to `!safe_ts_advanced && !ddl_changed`.
  4. Update `mvcc_gc_test.cpp` and add H2 tests in `phase6_1_test.cpp` verifying 0 wasted compactions while pinned during OLTP updates + deferred `DROP TABLE`, immediate wakeup + full tombstone purge on snapshot release, and clean Bloom conflict checks.
  5. Commit locally (`feat(phase6.1): H2 prefix Bloom conflict check and smart GcLoop compaction`).

### Task 3 (H3): Complete `ScopedBlockingWait` Coverage & `OlapAdmissionGate`
- **Files:**
  - `src/execution/parallel_executor.cpp`
  - `src/execution/pipeline.{hpp,cpp}`
  - `src/execution/exec_context.hpp`
  - `src/execution/olap_admission_gate.hpp` (new)
  - `src/execution/subquery_executor.cpp`
  - `src/txn/txn_manager.cpp`
  - `src/server/database.{hpp,cpp}`
  - `src/server/session_ddl.cpp`, `src/server/session_streaming.{hpp,cpp}`
  - `tests/unit/phase6_1_test.cpp`
- **TDD Steps:**
  1. Wrap all 4 missing `cv.wait` sites (`ParallelExecutor::RunParallel`, `Pipeline` streaming Gather & idle drain, `PipelineExecutor::RunStages`, `TxnManager::AcquireLeadershipOrWait` & `delay_us`) in `ScopedBlockingWait` with `!pred()` pre-check and zero lock nesting.
  2. Implement `OlapAdmissionGate` (bounded `max_concurrent_`, bounded `max_queued_waiters_` failing excess with `53300`, `ScopedBlockingWait` on contention, `10ms` cancellation slice checks, `RecommendedWorkerCap`, `thread_local` + `ExecContext::olap_slot_acquired` re-entrancy guard).
  3. Fix `subquery_executor.cpp` to copy `*ctx` completely; implement `IsHeavyOlapPlan` with constant `PhysicalLimit` row capping; wire `OlapAdmissionGate` into `PipelineExecutor::Execute`, `Pipeline::Execute`, and streaming bursts (`OpenStreamingQuery` `ExecuteDependencies` & per-burst `FetchPortalWireBatch` / `FetchNextSimpleWireBatch`, releasing before `PortalSuspended`).
  4. Add H3 unit tests in `phase6_1_test.cpp` covering concurrent cap, `53300` queue bound, `statement_timeout` / cancellation while queued, nested subquery/CTE zero self-deadlock with cap=1, `PortalSuspended` slot release, `LIMIT 5` classification, and OLTP responsiveness under OLAP storm.
  5. Commit locally (`feat(phase6.1): H3 OlapAdmissionGate and complete ScopedBlockingWait coverage`).

### Task 4 (H4): O(1) Reverse FK Index & Non-Blocking `Catalog` I/O
- **Files:**
  - `src/catalog/catalog.{hpp,cpp}`
  - `src/catalog/catalog_sequence.cpp`
  - `src/catalog/catalog_txn_overlay.cpp`
  - `tests/unit/phase6_1_test.cpp`
- **TDD Steps:**
  1. Add `referencing_fks_by_target_id_` + helpers (`IndexTableForeignKeysLocked`, `UnindexTableForeignKeysLocked`, `RebuildReverseFkIndexLocked`) maintained at `Load`, `CreateTable`, `DropTable`, `AlterTable`, and `ApplyTxnOverlayCommit` (unindex old, stamp `created_commit_ts`, index post-stamp `promoted`, unindex `deleted_table_ids`), and rewrite `ListReferencingForeignKeys`.
  2. Refactor `Catalog::UpdateTableStats` to perform validation/serialization/WAL write under `stats_persist_mu_` outside `cache_mu_`, verifying both `tables_by_id_[tid] == initial_tbl_ptr` AND `stats_versions_[tid] == initial_stats_ver` before publishing (and bumping `stats_versions_` on `TRUNCATE`/clear paths).
  3. Refactor `Catalog::CreateIndex` into 3 phases: microsecond `unique_lock(cache_mu_)` validation + monotonic `next_index_id_++` -> lock-free Phase 2 backfill scan (`kOlapScanReadOptions`) -> Phase 3 `unique_lock(cache_mu_)` re-verify + `CommitExternalBatch` + publish.
  4. Refactor `rowid_seqs_` & `seq_runtime_` to `std::shared_ptr<RowIdSequenceSlot>` / `std::shared_ptr<SequenceRuntimeSlot>` (with `mu`, `dropped`, and authoritative `def`/`rt`, strict DAG `cache_mu_ -> seq_mu_ -> slot->mu`), moving 64-ID rollover WAL writes outside `cache_mu_` and synchronizing `DropTable`/`DropSequence`/`AlterSequence`/Overlay commits under `slot->mu`.
  5. Add H4 unit tests in `phase6_1_test.cpp` verifying O(1) reverse FK parity, concurrent non-blocking metadata reads during `CreateIndex`/`UpdateTableStats`, concurrent independent sequence/rowid allocations, and race/restart safety across `TRUNCATE`, `DropSequence`, `AlterSequence`, and `DropTable`.
  6. Commit locally (`feat(phase6.1): H4 O(1) reverse FK index and non-blocking Catalog I/O`).

### Task 5: Mixed HTAP Integration Test, Live Wire E2E Test & Roadmap Update
- **Files:**
  - `tests/integration/phase6_1_integration_test.cpp` (new)
  - `tests/e2e/test_phase6_1_htap_isolation.py` (new)
  - `CMakeLists.txt`
  - `docs/superpowers/specs/2026-12-06-htap-architecture-hardening-roadmap.md`
- **Steps:**
  1. Add and pass mixed HTAP stress integration test (`phase6_1_integration_test`) + live wire `psycopg` E2E test (`test_phase6_1_htap_isolation.py`).
  2. Update Phase 6 Roadmap checkboxes and Progress Ledger for Phase 6.1.
  3. Commit locally.

### Task 6: Independent `pro` Whole-Branch Code Review & Final 4-Step Verification Gate
- **Steps:**
  1. Launch an independent `pro` research subagent reviewing `3d8baa6..HEAD`.
  2. Fix any Critical/Important findings with regression tests and commit locally.
  3. Run Final 4-Step Verification Gate strictly AFTER the last commit:
     - `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches
     - `cmake --build build -j` -> 0 errors, 0 warnings
     - `ctest --test-dir build --output-on-failure -LE e2e` -> 100% PASS
     - `ctest --test-dir build --output-on-failure -L e2e` -> 100% PASS
