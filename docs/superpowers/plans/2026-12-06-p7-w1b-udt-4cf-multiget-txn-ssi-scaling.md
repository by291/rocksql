# Phase 7 Wave 1b Implementation Plan: 4-CF RocksDB UDT Storage, Native `DB::MultiGet`, Simplified `TxnIterator`, Single-Pass Commit & SSI/Lock Scaling

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (native execution selected for tightly coupled storage/txn core, followed by a fresh whole-branch code review). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Switch RockSQL's lower storage and transaction layers to RocksDB 11.8.1 4-CF User-Defined Timestamps (`cf_data`, `cf_index`, `cf_sys`, non-UDT `cf_meta`), native batched `DB::MultiGet`, simplified `StorageIterator`-backed `TxnIterator`, zero-tag `RowCodec v2`, single-pass `WriteBatch::SetSavePoint()` commits via `TxnCommitParticipant`, native `IncreaseFullHistoryTsLow` GC, and HTAP-scaled `SsiManager`/`LockManager`.

**Architecture:** Execute in 4 clean, independently verified commits: (1) HTAP scaling in `SsiManager` & `LockManager`, (2) `TxnCommitParticipant` interface breaking `txn -> catalog` + O(1) `table_last_write_ts_` tracker, (3) atomic 4-CF UDT switch across `RocksEngine`, `KeyCodec`, `RowCodec`, `Txn`, `TxnIterator`, `TxnManager`, `MvccGc`, `Catalog`, `Database`, `FkEnforcer`, and tests with zero temporary UDT shims, and (4) compile-firewall tightening (`scripts/check_layer_deps.py`), full verification (default, E2E, ASan/UBSan, TSan), whole-branch review, and roadmap sync.

**Tech Stack:** C++20 (`-Wall -Wextra -Wpedantic`, 0 warnings), RocksDB 11.8.1 (`BytewiseComparatorWithU64Ts`, `EncodeU64Ts`/`DecodeU64Ts`, `DB::MultiGet`, `IncreaseFullHistoryTsLow`, `WriteBatch::SetSavePoint`), `ankerl::unordered_dense`, GoogleTest, CMake/Ninja/vcpkg.

**Spec:** [2026-12-06-p7-w1b-udt-4cf-multiget-txn-ssi-scaling-design.md](../specs/2026-12-06-p7-w1b-udt-4cf-multiget-txn-ssi-scaling-design.md)

## Global Constraints

- Code style: logical blank lines separating phases/blocks, detailed banner and inline doc comments, zero compiler warnings under `-Wall -Wextra -Wpedantic`.
- Commit messages: clean subsystem-scoped conventional commits (`perf(txn): ...`, `refactor(storage): ...`, `docs: ...`); never use `feat(phase...)`.
- Zero temporary UDT compatibility shims (A-G2): `cf_meta` stays non-UDT in Wave 1b; `cf_data` and `cf_index` cut cleanly to UDT without legacy dual-path MVCC suffixes or `kLiveTag`/`kTombstoneTag`.
- Strict acyclic lower layers: `src/storage/` has ZERO includes of `txn/` or `catalog/`; `src/txn/` has ZERO includes of `catalog/`; `src/execution/` has ZERO `<rocksdb/...>` includes.
- Every task builds cleanly and passes its targeted tests before committing; final gate passes full default non-E2E, live `e2e_pytest`, ASan/UBSan, TSan, and `check_layer_deps.py`.

## Review Focus

1. **Idle `VACUUM` + Deferred Drop `DeleteRange` Reclamation at `ts == T`**: Reclaiming tombstones/drops written at `ts == T` when DB is idle requires advancing `watermark_` to `T + 1` before `IncreaseFullHistoryTsLow(T + 1)` AND recovering `watermark_ = max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())` on restart so post-restart reads never violate `read_ts >= full_history_ts_low`.
2. **Post-Snapshot Insert-Then-Delete & Same-Batch Tombstone Conflicts**: Both `StageAndValidateTxnWrites` (same-batch `in_batch_writes` tombstone -> `40001`, plus DB `NotFound` fallback checking `GetAtTimestamp(conflict_ts)` and `HasPutInTimestampRange`) and `GetLatestCommittedRow` (2-probe + `[read_ts_+1, visible_ts]` bounded UDT check) must preserve 100% `40001` semantics for `RR`/`SERIALIZABLE` `ON CONFLICT DO UPDATE` and `FkEnforcer`.
3. **`Catalog::meta_seq_persist_mu_` Atomicity Across `WriteBatch`**: `TxnCommitParticipant::StageAndWriteBatch` must hold `meta_seq_persist_mu_` across `engine_->WriteBatch(&batch, sync_wal_)` so concurrent `CreateTable` cannot regress persisted `seq:next_*_id`.
4. **SSI Escalated Bulk Writes (`table_write_lock == true`) & Reader Escalation**: `SsiManager` point-read fast path must probe BOTH `writers_by_key_by_table` AND `table_lock_writers_by_table`, and fall back to `writers_by_table` when reader `tl.table_lock` is true/escalates; pruning must clean all 3 indexes with zero leaked entries.
5. **Single-SST `CollectTableSplitKeys` Contract & `TRUNCATE`/`ALTER TABLE` `table_last_write_ts_`**: `CollectTableSplitKeys` must keep returning `{}` for single-SST tables (`endpoints.size() < 3`), and `table_last_write_ts_` must update on `TRUNCATE` and row-rewriting `ALTER TABLE` even when `ShouldSkipStatsCount` skips `AUTO-ANALYZE`.

---

### Task 1: HTAP Scaling in `SsiManager` & `LockManager`

**Files:**
- Modify: `src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`
- Modify: `src/txn/lock_manager.hpp`, `src/txn/lock_manager.cpp`
- Test: `tests/unit/ssi_manager_test.cpp`, `tests/unit/lock_manager_test.cpp`

**Interfaces:**
- Produces: O(1) per-key SSI committed-writer lookup (`writers_by_key_by_table` + `table_lock_writers_by_table`), `ankerl::unordered_dense` control-plane maps/sets in `SsiManager` and `LockManager`, and non-STW shard-by-shard `LockManager::Snapshot()`.

- [ ] **Step 1: Upgrade `SsiManager` data structures & add per-key + table-lock committed-writer indexes**
  - Switch `SsiManager` internal `std::unordered_map`/`std::unordered_set` containers (`active_txns`, `committed_txns`, `TablePredLocks::point_keys`, `TableWriteSet::keys`, `in_conflicts`, `out_conflicts`, `readers_by_table`, `writers_by_table`) to `ankerl::unordered_dense::map`/`set`.
  - Add `writers_by_key_by_table` and `table_lock_writers_by_table` on `TableSsiShard`; populate on `FinalizeCommit`/`FinalizeCommitBatch`; probe both in `OnReadPoint`/`OnReadPoints` when `!tl.table_lock` (falling back to `writers_by_table` when `tl.table_lock` is true/escalates); prune cleanly in `EraseTxnAndCleanEdgesLocked` deleting empty buckets.
- [ ] **Step 2: Upgrade `LockManager` containers & refactor `Snapshot()` to shard-by-shard locking**
  - Switch `KeyShard::table`, `LockBucket::holders`, `TxnLockState::held_locks`, `TxnShard::txns`, `wait_for`, and `ComputeDirectBlockersLocked` to `ankerl::unordered_dense::map`/`set`.
  - Replace `std::array<std::unique_lock<std::mutex>, 64>` in `LockManager::Snapshot()` with a per-shard loop locking `key_shards_[s].mu` one shard at a time.
- [ ] **Step 3: Add unit tests for SSI per-key index + escalation + pruning and concurrent `LockManager::Snapshot()`**
  - Add `SsiManagerTest.PerKeyWriterIndexEscalationAndCleanPruning` in `tests/unit/ssi_manager_test.cpp` (500+ committed writers + pinned snapshot + point read + escalated bulk writer + verify zero leaked index entries after prune).
  - Add `LockManagerTest.PerShardSnapshotConcurrentWithMultiThreadedLockChurn` in `tests/unit/lock_manager_test.cpp`.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default -j8` (0 warnings).
  - Run: `./build/rocksql_unit_tests --gtest_filter="SsiManagerTest.*:LockManagerTest.*"` and `./build/rocksql_integration_tests --gtest_filter="SerializableSsiTest.*:RowLocksDeadlockTest.*"`.
- [ ] **Step 5: Commit**
  - `perf(txn): index SSI committed writers by key and make LockManager snapshot shard-by-shard`

---

### Task 2: `TxnCommitParticipant` Interface & O(1) `table_last_write_ts_` Tracker

**Files:**
- Create: `src/txn/txn_commit_participant.hpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn.cpp`
- Modify: `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
- Modify: `src/catalog/catalog.hpp`, `src/catalog/catalog_txn_overlay.cpp`
- Test: `tests/unit/txn_mvcc_test.cpp`, `tests/integration/transactional_ddl_test.cpp`

**Interfaces:**
- Produces:
  - `class TxnCommitPlan` (`HasDdlChanges`, `NeedsTimestampBump`, `IsKeyDropped`, `DroppedCommittedTableIds`, `RewrittenTableIds`, `ShouldSkipStatsCount`).
  - `class TxnCommitParticipant` (`HasActiveOverlay`, `PrepareCommit`, `StageAndWriteBatch`, `ApplyCommit`, `ReleasePreparedBarriers`).
  - `TxnManager::Commit(Transaction* txn, TxnCommitParticipant* participant = nullptr)`.
  - `TxnManager::HasTableWritesAfter(uint32_t table_id, uint64_t read_ts) const` and `Transaction::HasTableWritesAfter(uint32_t table_id) const`.

- [ ] **Step 1: Create `src/txn/txn_commit_participant.hpp` and implement `TxnCommitParticipant` on `Catalog`**
  - Implement `CatalogCommitPlanAdapter : public TxnCommitPlan` and `Catalog`'s overrides (`HasActiveOverlay`, `PrepareCommit`, `StageAndWriteBatch` holding `meta_seq_persist_mu_` across `write_batch_fn()`, `ApplyCommit`, `ReleasePreparedBarriers`) in `src/catalog/catalog_txn_overlay.cpp`.
- [ ] **Step 2: Remove `#include "catalog/catalog.hpp"` & `"catalog/catalog_codec.hpp"` from `src/txn/txn_manager.cpp`**
  - Switch `TxnManager::Commit`, `ExecuteReadOnlyCommitFastPath`, and `ExecuteBarrierDdlCommit` to use `TxnCommitParticipant*` & `TxnCommitPlan*`.
- [ ] **Step 3: Add `TableWriteTsTracker` (`table_last_write_ts_`) in `TxnManager` / `Transaction` and migrate `Catalog::CreateIndexInTxn` & `HasPostSnapshotCommittedWrites`**
  - Track every committed `kTablePrefix` write PLUS `plan->RewrittenTableIds()` and `plan->DroppedCommittedTableIds()` (covering `TRUNCATE` and row-rewriting `ALTER TABLE`), updated before `watermark_->Complete()`.
  - Replace full-table RocksDB scans in `Catalog::CreateIndexInTxn` and `Catalog::HasPostSnapshotCommittedWrites` with `txn.HasTableWritesAfter(table_id)`.
- [ ] **Step 4: Build & verify**
  - Run: `cmake --build --preset default -j8` (0 warnings).
  - Run: `./build/rocksql_unit_tests --gtest_filter="TxnMvccTest.*:CatalogTest.*:CatalogIndexTest.*"` and `./build/rocksql_integration_tests --gtest_filter="TransactionalDdlTest.*:AlterTruncateCtasFkTest.*:Phase6_4aIntegrationTest.*"`.
- [ ] **Step 5: Commit**
  - `refactor(txn): decouple TxnManager from Catalog via TxnCommitParticipant and O(1) table write timestamps`

---

### Task 3: Atomic 4-CF RocksDB UDT Switch, Zero-Tag `RowCodec v2`, Native `DB::MultiGet`, Simplified `TxnIterator`, Single-Pass Commit & UDT `MvccGc`

**Files:**
- Modify: `src/storage/storage_access.hpp`, `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`
- Modify: `src/storage/key_codec.hpp`, `src/storage/key_codec.cpp`
- Modify: `src/storage/row_codec.hpp`, `src/storage/row_codec.cpp`
- Modify: `src/txn/mvcc_gc.hpp`, `src/txn/mvcc_gc.cpp`, `src/txn/active_txn_registry.hpp`, `src/txn/commit_watermark_tracker.hpp`
- Modify: `src/txn/txn_write_buffer.cpp`, `src/txn/txn_iterator.hpp`, `src/txn/txn_iterator.cpp`
- Modify: `src/txn/txn.hpp`, `src/txn/txn.cpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`
- Modify: `src/catalog/catalog.cpp`, `src/catalog/catalog_txn_overlay.cpp`
- Modify: `src/execution/fk_enforcer.cpp`, `src/server/database.cpp`
- Modify tests touching removed MVCC key/tombstone/CF APIs (and add UDT GC, `DeleteRange`, `MultiGet`, `StorageIterator`, single-pass commit, and post-snapshot delete tests).

**Interfaces:**
- Consumes: `TxnCommitParticipant` & `TableWriteTsTracker` from Task 2.
- Produces:
  - 4 custom CFs (`cf_data` UDT, `cf_index` UDT, `cf_sys` non-UDT, `cf_meta` non-UDT) + `DataCfForKey()`, `GetAtTimestamp()`, `MultiGetAtTimestamp()`, `HasPutInTimestampRange()`, `NewStorageIterator()`, `GetSys()`, `AdvanceFullHistoryTsLow()`, `FullHistoryTsLow()`, `CompactData()` (with `max_subcompactions = 4`).
  - Zero-tag `RowCodec v2` (`kHeaderFixedBytes = 4`) and zero-suffix/zero-tag `KeyCodec`.
  - `StorageIterator`-backed `TxnIterator` (zero `<rocksdb/...>` in `txn_iterator.hpp`).
  - Streaming `Transaction::ForEachPrefixIncludingLatest`.
  - Unified single-pass `TxnManager::StageAndValidateTxnWrites` with `WriteBatch::SetSavePoint()` + chunked `MultiGet` conflict validation + `TryAdvanceIdleWatermarkForGc()`.

- [ ] **Step 1: Upgrade `StorageAccess` (`StorageIterator`) and `RocksEngine` to 4-CF UDT**
  - Configure `cf_data` (UDT, 16 KiB block, 10-bit Whole-Key Full Bloom, L0/L1 LZ4 + L2..L6/bottommost ZSTD), `cf_index` (UDT, 4 KiB block, 14-bit Whole-Key Full Bloom, LZ4), `cf_sys` (non-UDT, LZ4), `cf_meta` (non-UDT, LZ4), `max_subcompactions = 4`.
  - Delete `MvccCompactionFilterFactory` usage, `MvccLogicalKeyPrefixTransform`, `GcState` ownership, `NewDataIterator`/`NewPointDataIterator` (or keep internal test helpers if needed cleanly — prefer `NewStorageIterator` + `GetAtTimestamp` + `MultiGetAtTimestamp` + `HasPutInTimestampRange`).
  - Recover `last_ts_low_` in `RocksEngine::Open` via `DB::GetFullHistoryTsLow`; implement `AdvanceFullHistoryTsLow`, `CompactData` (both `cf_data_` & `cf_index_`), `CollectRangeSplitKeys` (routing by `DataCfForKey` and stripping 8B UDT ts), and `CollectTableSplitKeys` (preserving single-SST empty contract).
- [ ] **Step 2: Remove `kLiveTag`/`kTombstoneTag`/`EncodeMvccKey`/`DecodeMvccKey`/`kIndexValueTag` in `RowCodec` & `KeyCodec`**
  - Update `RowCodec` (`kHeaderFixedBytes = 4`), `KeyCodec` (empty non-unique index value, raw `[pk_cols...]` unique index value), and `TxnWriteBuffer::BufferDelete` (empty value).
- [ ] **Step 3: Simplify `MvccGc`, `ActiveTxnRegistry`, `CommitWatermarkTracker`, `Database::RunVacuumInternal`, `Catalog` backfill & deferred drops**
  - Remove `MvccCompactionFilter` and `GcState` from `mvcc_gc.{hpp,cpp}` & `active_txn_registry.hpp`.
  - Implement `TxnManager::TryAdvanceIdleWatermarkForGc` and startup `watermark_ = max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())`.
  - Update `Database::RunVacuumInternal` to advance idle watermark after `ReclaimDeferredDrops(safe_gc_ts)` and pass `gc_ts_low` to `MvccGc::RunOnce`.
  - Update `Catalog::ReclaimDeferredDrops` (`batch.DeleteRange(DataCfForKey(start), start, end, EncodeU64Ts(safe_gc_ts))`) and `Catalog::CreateIndex` backfill (`batch->Put(cf_index(), idx_key, EncodeU64Ts(commit_ts), idx_val)`).
- [ ] **Step 4: Rewrite `TxnIterator`, `Transaction`, `TxnManager`, and `FkEnforcer` onto UDT & Single-Pass Commit**
  - Rewrite `TxnIterator` as pure 2-way merge over `StorageIterator` (zero `<rocksdb/...>` in header).
  - Rewrite `Transaction::Get`, `GetIncludingStatement`, `MultiGet` (native batched `DB::MultiGet`), `GetLatestCommittedRow` (2-probe + `[read_ts_+1, visible_ts]` `HasPutInTimestampRange`), and streaming `ForEachPrefixIncludingLatest` (migrating all 3 `fk_enforcer.cpp` call sites).
  - Unify DML + Barrier commit validation/staging into single-pass `StageAndValidateTxnWrites` with `WriteBatch::SetSavePoint()`, 256-key chunked `MultiGetAtTimestamp`, same-batch tombstone `40001` detection, and `cf_sys` `meta:last_commit_ts`.
- [ ] **Step 5: Migrate affected unit/integration tests and add dedicated UDT / GC / `MultiGet` / post-snapshot delete tests**
  - Update low-level storage/GC/MVCC/DDL tests to UDT APIs (`StorageCodecTest`, `IndexCodecRangeTest`, `MvccGcTest`, `TxnMvccTest`, `TxnWriteBufferTest`, `Phase51bStorageExecTest`, `Phase6_1Test`, `CatalogTest`, etc.).
  - Verify physical SST reclamation in `MvccGcTest` via `GetPropertiesOfAllTables` / `GetColumnFamilyMetaData` (including idle `VACUUM` reclaiming `Delete(ts=T)` & `DeleteRange(ts=T)` and restart recovery of `full_history_ts_low`).
- [ ] **Step 6: Build & verify**
  - Run: `cmake --build --preset default -j8` (0 warnings).
  - Run: `ctest --preset default -LE e2e --output-on-failure -j4` (100% PASS).
- [ ] **Step 7: Commit**
  - `refactor(storage): switch cf_data and cf_index to RocksDB UDT with native MultiGet and single-pass commits`

---

### Task 4: Compile-Firewall Tightening, Full Sanitizer Gate, Whole-Branch Code Review & Docs Sync

**Files:**
- Modify: `scripts/check_layer_deps.py`
- Modify: `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md`
- Modify: `docs/superpowers/specs/2026-12-06-p7-w1b-udt-4cf-multiget-txn-ssi-scaling-design.md`

- [ ] **Step 1: Tighten `scripts/check_layer_deps.py` & verify zero `storage <-> txn <-> catalog` SCC**
  - Enforce: (1) `src/storage/` zero `txn/`/`catalog/` includes; (2) `src/txn/` zero `catalog/` includes; (3) `src/execution/` zero `storage/rocks_engine.hpp` AND zero `<rocksdb/...>` transitive includes; (4) tighten `<rocksdb/...>` fan-in ceiling to match post-UDT drop.
  - Run: `python3 scripts/check_layer_deps.py` -> PASS with `storage <-> txn <-> catalog` SCC gone.
  - Commit: `chore(build): enforce acyclic storage-txn-catalog boundaries in check_layer_deps`
- [ ] **Step 2: Run full verification gate + fresh whole-branch code review**
  - Run `ctest --preset default -LE e2e --output-on-failure -j4` and `ctest --preset default -L e2e --output-on-failure`.
  - Rebuild & run `asan-ubsan` and `tsan` unit test suites across `StorageCodecTest`, `IndexCodecRangeTest`, `MvccGcTest`, `TxnMvccTest`, `TxnWriteBufferTest`, `SsiManagerTest`, `LockManagerTest`, `Phase54aTest`, `Phase6_1Test`, `Phase6_2Test`, `WorkerPoolTest`, `AsioServerTest`.
  - Dispatch fresh `research` subagent for whole-branch code review (`git diff 8226090..HEAD`), fix any real issues, and re-run affected verification gates after final edit.
- [ ] **Step 3: Sync roadmap ledger & Wave 1b spec status to `Completed`**
  - Update `docs/superpowers/specs/2026-12-06-architecture-clean-slate-htap-roadmap.md` (mark Wave 1b `[x] Complete` with Spec/Plan links) and Wave 1b spec status to `Completed`; commit cleanly.
