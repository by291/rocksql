# Phase 6.4a Implementation Plan — Sharded Locks/SSI/Registry, Multi-Granularity Online MDL & Short-Snapshot `ANALYZE`

- **Date**: 2026-12-06
- **Spec**: `docs/superpowers/specs/2026-12-06-p6-4a-sharded-concurrency-mdl-analyze-design.md`
- **Style Rules**: Clean logical blank lines between distinct phases/blocks + detailed English comments explaining lock ordering, memory ordering, and concurrency invariants. Never `git push`.

---

## Task Breakdown & Commit Cadence

### Task 1: H8.1 — Striped 64-Shard `LockManager` & 6-Mode Conflict Matrix
- **Files**:
  - `src/txn/lock_manager.hpp`
  - `src/txn/lock_manager.cpp`
  - `src/catalog/pg_catalog/live_tables.cpp`
- **Deliverables**:
  - Extend `RowLockMode` (`ACCESS_SHARE=1`, `ROW_EXCLUSIVE=2`, `SHARE_UPDATE_EXCLUSIVE=3`, `SHARE_LOCK=4`, `SHARE_ROW_EXCLUSIVE=5`, `ACCESS_EXCLUSIVE=6`, preserving `SHARE`/`EXCLUSIVE` aliases) with symmetric `kLockConflictMask`, `kLockDominatedByMask`, and `MergeLockMode` lattice join.
  - Replace single `State::{mu, cv, table, txns}` with strict 3-level DAG: `wfg_mu` (L0) -> `TxnShard[64]` (L1, `alignas(64)`) -> `KeyShard[64]` (L2, `alignas(64)`, per-shard `mu` + `cv`).
  - Bitmask `HolderInfo{mode_mask, session_pid}`, stack-local `recorded_blockers` in `Acquire()` wait loop (zero data race on `state->wait_for`), dynamic 6-mode upgrade WFG refresh when `!bucket.waiters.empty()`, contended WFG refresh in `Rollback*`/`ReleaseAll`, per-shard `ScopedWaitCancelCallback`, re-entrant `table_id`/`session_pid` refresh, and un-dominated bit `Snapshot()` emission.
  - Render all 6 PostgreSQL mode strings in `pg_catalog.pg_locks` (`live_tables.cpp`).
- **Verification**: Build + `./build/rocksql_unit_tests --gtest_filter='LockManagerTest.*:VirtualCatalogTest.*'` + `./build/rocksql_integration_tests --gtest_filter='RowLocksDeadlockTest.*'`.
- **Commit**: `feat(phase6.4a): H8.1 striped 64-shard LockManager and 6-mode conflict matrix`

### Task 2: H8.2 — PostgreSQL 6-Mode Multi-Granularity Online MDL & Legacy Test Alignment
- **Files**:
  - `src/server/mdl_extractor.hpp`
  - `src/server/mdl_extractor.cpp`
  - `src/server/session_mdl.cpp`
  - `src/server/database.cpp` (`RunAutoAnalyzeInternal` MDL modes)
  - Legacy 2-mode test alignment:
    - `tests/unit/mdl_extractor_test.cpp`
    - `tests/integration/transactional_ddl_test.cpp`
    - `tests/integration/table_mdl_deferred_drop_test.cpp`
    - `tests/integration/session_timeouts_activity_test.cpp`
    - `tests/e2e/test_transactional_ddl.py`
    - `tests/e2e/test_session_control.py`
    - `tests/e2e/test_worker_starvation.py`
- **Deliverables**:
  - Wire PG 6-mode MDL across `mdl_extractor.cpp` and `session_mdl.cpp`:
    - `SELECT` / DML read-only `FROM`/`USING`/subquery / DML FK parents -> `ACCESS_SHARE`
    - DML target tables & DML FK child tables (`session_mdl.cpp:1367`) -> `ROW_EXCLUSIVE`
    - Named `ANALYZE`, `AUTO-ANALYZE`, `CREATE/DROP STATISTICS` (`session_mdl.cpp:1022, 1084`) -> `SHARE_UPDATE_EXCLUSIVE`
    - `CREATE INDEX`, `CREATE/ALTER TABLE` FK parents -> `SHARE_ROW_EXCLUSIVE`
    - `DROP/TRUNCATE/ALTER TABLE`, `DROP INDEX` target, `CREATE TABLE` new -> `ACCESS_EXCLUSIVE`
    - Bare `ANALYZE;` -> empty upfront targets (handled per-table in H9-a)
  - Fix `CREATE_INDEX` & `ALTER_TABLE` FK parent `search_path` schema resolution in `mdl_extractor.cpp`, and use `MergeLockMode` in `CanonicalizeMdlTargets`.
  - Align all 7 legacy 2-mode DDL/timeout test files while preserving full `AccessExclusiveLock` and `ShareRowExclusiveLock` deadlock/cancel coverage.
- **Verification**: Build + affected unit, integration, and E2E tests PASS.
- **Commit**: `feat(phase6.4a): H8.2 PostgreSQL multi-granularity online MDL and test alignment`

### Task 3: H8.3 — 64-Shard `ActiveTxnRegistry` & `CommitWatermarkTracker` `seq_cst` Dekker Proof
- **Files**:
  - `src/txn/commit_watermark_tracker.hpp`
  - `src/txn/commit_watermark_tracker.cpp`
  - `src/txn/active_txn_registry.hpp`
  - `src/txn/txn_manager.cpp`
- **Deliverables**:
  - Upgrade `CommitWatermarkTracker::VisibleTs()` and `CompleteLocked()` to `std::memory_order_seq_cst`.
  - Refactor `ActiveTxnRegistry` to 64 `alignas(64)` shards with sorted `read_ts_counts`, `seq_cst` Dekker pre-pin `RegisterWithSampler`, `publish_in_flight` + `publish_dirty` handshake `MaybePublishWatermark` / `PublishWatermark`, $O(1)$ `OldestActiveReadTs` and `ActiveTxnCount`.
  - Wire `TxnManager::Begin`, `SetTransactionCharacteristics`, `AcquireSafeSnapshot`, `BeginStatement`, `CompleteCommittedTransaction`, `CommitExternalBatch`, `Abort`, `ActiveTxnCount`, and `OldestActiveReadTs`.
- **Verification**: Build + `./build/rocksql_unit_tests --gtest_filter='*Txn*:*Gc*:*Phase6*'` + `./build/rocksql_integration_tests --gtest_filter='TxnConcurrencyTest.*:GroupCommitTest.*'`.
- **Commit**: `feat(phase6.4a): H8.3 64-shard ActiveTxnRegistry with seq_cst Dekker watermark`

### Task 4: H8.4 — Table-Sharded `SsiManager`, Write-Set Escalation & Batch `MultiGet`
- **Files**:
  - `src/txn/ssi_manager.hpp`
  - `src/txn/ssi_manager.cpp`
  - `src/txn/txn.cpp`
- **Deliverables**:
  - Partition `SsiManager` into `std::shared_mutex graph_mu_` (`active_txns_`, `committed_txns_`, `committing_txn_ids_`, `active_read_ts_counts_`, `cleanup_min_heap_`, `std::condition_variable_any cv_`) + 64 `alignas(64) TableSsiShard`s (`readers_by_table`, `writers_by_table`, `dropped_by_table`).
  - Add `OnReadPoints(txn_id, span<string_view>)` with sorted+deduplicated shard locking, `tl.table_lock` point matching, Step 9 `doomed` re-check, and wire `Transaction::MultiGet` (`txn.cpp`) to call `OnReadPoints` once.
  - Apply 256-key write-set escalation (`table_write_lock`) consistently in both `ValidateCommit` Step 1 and `FinalizeCommitLocked`, $O(1)$ `unordered_set` key lookup, full `committing_txn_ids_` shard union in `OnReadOnlyCommit` & `ValidateCommit`, `active_read_ts_counts_` maintenance across all 8 lifecycle transitions, and $O(1)$ lazy min-heap `CleanupCommittedLocked`.
- **Verification**: Build + `./build/rocksql_unit_tests --gtest_filter='SsiManagerTest.*'` + `./build/rocksql_integration_tests --gtest_filter='SerializableSsiTest.*'`.
- **Commit**: `feat(phase6.4a): H8.4 table-sharded SsiManager, write-set escalation, and batch MultiGet`

### Task 5: H9-a — Two-Phase Short-Snapshot `ANALYZE` / `AUTO-ANALYZE`, Phase 6.4a Tests & Roadmap
- **Files**:
  - `src/server/stats_analyzer.hpp`
  - `src/server/stats_analyzer.cpp`
  - `src/server/session.hpp`
  - `src/server/session.cpp`
  - `src/server/session_ddl.cpp`
  - `src/server/database.cpp`
  - `tests/unit/phase6_4a_test.cpp`
  - `tests/integration/phase6_4a_integration_test.cpp`
  - `tests/e2e/test_phase6_4a_concurrency_mdl_analyze.py`
  - `CMakeLists.txt`
  - `docs/superpowers/specs/2026-12-06-htap-architecture-hardening-roadmap.md`
- **Deliverables**:
  - Split `AnalyzeSingleTable` into `ScanAndSampleTable` (Phase 1) + `BuildTableStatsFromSample` (Phase 2) using exact `TableAnalyzeSample` (`ColumnStatsAccumulator`s + `RowReservoirEntry`s).
  - Refactor bare `ANALYZE;` to per-table dynamic `SHARE_UPDATE_EXCLUSIVE` MDL (verifying `schema_name`/`table_name` against concurrent `RENAME`/`SET SCHEMA` and honoring cancel/`lock_timeout`) + per-table short snapshot committed immediately after `ScanAndSampleTable`.
  - Decouple `RunAutoAnalyzeInternal` `owner_id` from `txn_manager_->Begin()` so early `Commit()` releases MVCC snapshot before CPU stats build & WAL fsync while keeping `SHARE_UPDATE_EXCLUSIVE` MDL held until `UpdateTableStats` completes.
  - Add comprehensive Phase 6.4a unit, integration, and live wire E2E tests covering H8.1–H8.4 & H9-a, register in `CMakeLists.txt`, and update roadmap ledger.
- **Verification**: Build + targeted unit, integration, and E2E tests PASS.
- **Commit**: `feat(phase6.4a): H9-a two-phase short-snapshot ANALYZE, Phase 6.4a tests, and roadmap`

### Task 6: Independent `pro` Whole-Branch Code Review & Mandatory Final 4-Step Verification Gate
- Launch independent `pro` reviewer on `691faac..HEAD`.
- Fix all concrete review findings and commit locally (`fix(phase6.4a): address whole-branch code review findings`).
- Run Mandatory Final 4-Step Verification Gate strictly AFTER final commit:
  1. `rg -n 'dynamic_cast' src/execution/pipeline.cpp` -> 0 matches (+ `rg -n '#include.*execution/' src/txn/ src/storage/` -> 0 matches)
  2. `cmake --build build -j` -> 0 errors, 0 warnings
  3. `ctest --test-dir build --output-on-failure -LE e2e -j 4` -> 100% PASS
  4. `ctest --test-dir build --output-on-failure -L e2e -V` -> 100% PASS
