# Commit Pipeline, Async ChangeStream, Large-Txn Pre-Write, O(1) TRUNCATE, Lock/SSI/Sequence Scalability & SIGKILL Recovery Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade RockSQL's transaction commit engine, large-transaction durability, O(1) `TRUNCATE`, unique index backfill, lock/SSI/sequence scalability in-place (zero parallel/dual components), and add a real subprocess `SIGKILL` crash-recovery harness.

**Architecture:** All changes upgrade existing owners in-place across RockSQL's strictly acyclic 14-library CMake DAG (`rocksql_storage` -> `rocksql_txn` -> `rocksql_catalog` -> `rocksql_ddl`/`rocksql_execution`/`rocksql_server`), adding only one new production component (`src/txn/change_stream.{hpp,cpp}` in `rocksql_txn`) and one new integration suite (`tests/integration/sigkill_crash_recovery_test.cpp`).

**Tech Stack:** C++20, RocksDB 4-CF UDT (`BytewiseComparatorWithU64Ts`), Protobuf, GoogleTest/CTest, pytest E2E, `build` / `build-asan` / `build-tsan`.

**Spec:** [2026-12-09-p8-4-commit-pipeline-lock-ssi-crash-design.md](../specs/2026-12-09-p8-4-commit-pipeline-lock-ssi-crash-design.md)

## Global Constraints

- **Zero Parallel / Dual Components**: Upgrade existing components in-place; never maintain shadow commit, lock, or read paths.
- **Strict Acyclic Layer DAG**: `python3 scripts/check_layer_deps.py` MUST pass with `0` SCCs (`src/storage/` has zero `txn/`/`catalog/` deps; `src/txn/` has zero `catalog/` deps; `<rocksdb/...>` stays private to `rocksql_storage`).
- **Build Cleanliness**: Zero compiler warnings (`-Wall -Wextra -Wpedantic`) across `build`, `build-asan`, and `build-tsan`; zero ASan/TSan leaks or races.
- **Code Style & Commits**: Generous logical blank lines and detailed doc/inline comments; small, grouped semantic conventional commits on `main`; NEVER put roadmap labels (`phase8`, `p8-4`, `Stage 8.4`, `wave*`) in C++ comments, test names, `scripts/check_layer_deps.py`, or git commit subjects.
- **Build Directories**: `build`, `build-asan`, `build-tsan` (do NOT create `build/default`).

## Review Focus

1. **Stage 2 `SyncWAL()` failure after Stage 1 `Write(sync=false)`**: Must poison `TxnManager` fail-stop without advancing `VisibleTs()`, while waking all pipelined batches and Stage 1 barriers cleanly (and keeping `BeforeWriteBatchHook` pre-write unwinding intact).
2. **`TRUNCATE` + MVCC `REPEATABLE READ` & `SERIALIZABLE` write skew**: Older snapshots that began before accessing the truncated table MUST still read `old_storage_id` via `storage_history`, AND `SsiManager` MUST key by logical `table_id` + treat `TRUNCATE` as a whole-table write.
3. **Large-txn chunked pre-write `DeleteUdt` rollback & double-`SIGKILL` idempotence**: Key manifests in each chunk's atomic `WriteBatch` MUST restore both `Put` and `Delete` mutations to `pending_ts - 1` cleanly, even if crashed a second time mid-recovery, and runtime rollback MUST advance `VisibleTs()` atomically via `CompleteContiguous`.
4. **`LockManager` escalation undo & lock hierarchy**: `LockUndoEntry` MUST never shift indices (`skipped = true` in-place + intent delta on tuple entry), `TryEscalateTableDataLock` MUST strictly follow `L0 -> L1(asc) -> L2(asc)`, and un-escalated granted intent locks MUST stay hidden from `Snapshot()` / `pg_locks`.
5. **`SsiManager` `RO_SAFE` & `SequenceManager` lock-free CAS under races**: `RO_SAFE` MUST handle `W.commit_ts <= R.read_ts` and `UpdateTxnModes` safely without double-decrementing `active_read_ts_counts`; `AtomicSeqSlot` single-word 64-bit packed `lease_state_` CAS MUST prevent ABA/TSan races with `DropSequence`/`AlterSequence`/`SetVal`/`AcquireCommitLocks`.

---

### Task 1: `RocksEngine` WAL Sync & Batched Range Probe, Async `ChangeStream`, and 3-Stage Pipelined Group Commit

**Files:**
- Create: `src/txn/change_stream.hpp`, `src/txn/change_stream.cpp`, `tests/unit/change_stream_test.cpp`
- Modify: `CMakeLists.txt`, `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `src/server/database.hpp`, `src/server/database.cpp`, `tests/unit/txn_mvcc_test.cpp`

**Interfaces:**
- Produces:
  - `Status RocksEngine::SyncWAL();`
  - `Status RocksEngine::BatchHasPutInTimestampRange(std::span<const std::string_view> sorted_keys, std::span<const uint64_t> start_ts_per_key, uint64_t end_ts, std::vector<bool>* has_put_out) const;`
  - `ChangeStream` (`ChangeOp`, `ChangeEvent`, `ChangeBatch`, `ChangePollStatus`, `ChangeStreamConfig`, `Subscribe`, `Publish`, `PublishOversized`, `Poll`, `ResetCursorToLatest`, `Close`, `HasAnySubscriber`, `IsTableSubscribed`) exposed via `TxnManager::change_stream()` and `Database::change_stream()`.
  - `GroupCommitStats::wal_sync_calls` and `GroupCommitStats::coalesced_wal_syncs`.
  - `TxnManager` 3-stage pipeline (`Stage 1 Write(sync=false) + handoff` -> `Stage 2 coalesced SyncWAL` -> `Stage 3 ordered publish`), `wal_sync_poisoned_` fail-stop, `SetBeforeWalSyncHookForTest` (for testing Stage 2 `SyncWAL` fail-stop cleanly), and deduplicated `TableWriteTsTracker` updates.

- [ ] **Step 1: Add `RocksEngine::SyncWAL()` and `RocksEngine::BatchHasPutInTimestampRange()`**
  - Implement `SyncWAL()` calling `impl_->db->SyncWAL()`.
  - Implement `BatchHasPutInTimestampRange()` partitioning sorted keys into contiguous same-CF runs, opening at most one `rocksdb::Iterator` per CF with `iter_start_ts = max(min_start_ts, FullHistoryTsLow())` and `timestamp = end_ts`, seeking each key, and verifying `entry_ts >= start_ts_per_key[i]`.
- [ ] **Step 2: Implement `src/txn/change_stream.{hpp,cpp}` and register in `CMakeLists.txt`**
  - Implement zero-overhead atomic subscriber mask (`HasAnySubscriber`, `IsTableSubscribed`), RAII `Subscription`, bounded ring eviction (`max_ring_bytes = 64 MiB`, `max_ring_batches = 65536`), `Poll` (`OK`, `TIMEOUT`, `RESYNC_REQUIRED`, `CLOSED`), `Publish`, `PublishOversized`, `ResetCursorToLatest`, and `Close`.
  - Wire `Database::change_stream()` and call `change_stream_->Close()` during `Database::~Database()` teardown before `txn_manager_` destruction.
- [ ] **Step 3: Upgrade `TxnManager` to 3-Stage Pipelined Commit**
  - Refactor `StageAndValidateTxnWrites` NotFound conflict path: batch `MultiGetAtTimestamp(conflict_ts)` grouped by `conflict_ts`, O(1) skip via `max(TableWriteTsTracker::MaxWriteTs(tid), in_flight_table_write_ts_[tid]) <= conflict_ts`, and `BatchHasPutInTimestampRange(..., /*end_ts=*/base_ts)` for remaining keys.
  - Capture `ChangeEvent`s in Stage 1 ONLY when `change_stream_->HasAnySubscriber()` and `IsTableSubscribed(logical_tid)`.
  - Implement Stage 1 (`Write(sync=false)` + `written_to_wal_ts_` release + immediate `ReleaseOrHandoffLeader()`), Stage 2 (`wal_sync_mu_` coalesced `SyncWAL()` + `synced_ts_` + `wal_sync_calls`/`coalesced_wal_syncs`), and Stage 3 (`publish_mu_` strictly ascending `next_publish_ts_`, deduplicated `TableWriteTsTracker`, `watermark_->Complete()`, `FinalizeCommitBatch()`, `ChangeStream::Publish()`).
  - Enforce SSI exclusion gate (`in_flight_ssi_batches_ == 0` before `ValidateCommit` for `SERIALIZABLE` txns), barrier drain (`next_publish_ts_ == AllocatedTs() + 1` before `ExecuteBarrierDdlCommit`), and `wal_sync_poisoned_` fail-stop (waking all in-flight batches & Stage 1 barriers cleanly without advancing `VisibleTs()`).
- [ ] **Step 4: Write unit tests and verify across `build`, `build-asan`, `build-tsan`**
  - Add `tests/unit/change_stream_test.cpp` (register in `CMakeLists.txt`) testing zero-subscriber fast path, table filtering, multi-subscriber ordering, ring eviction -> `RESYNC_REQUIRED` -> `ResetCursorToLatest`, `PublishOversized`, and `Close`.
  - Extend `tests/unit/txn_mvcc_test.cpp` testing 3-stage pipelined commit throughput & `coalesced_wal_syncs`, Stage 1/2 conflict accuracy against in-flight MemTable batches, Stage 2 `SyncWAL` fail-stop poisoning (verifying `VisibleTs()` freeze and barrier wakeup), and `BatchHasPutInTimestampRange` parity.
  - Run `cmake --build build --target change_stream_test txn_mvcc_test`, execute them on `build`, `build-asan`, `build-tsan`, and run `python3 scripts/check_layer_deps.py`.
- [ ] **Step 5: Commit Task 1**
  - Stage and commit in logical groups (e.g., storage WAL sync & batch probe + `ChangeStream` + 3-stage pipelined `TxnManager`).

---

### Task 2: Large-Txn Streaming Chunked Pre-Write (Unified DML & DDL) & Idempotent `pending_large_txn` Rollback

**Files:**
- Modify: `src/common/config.hpp`, `src/server/cli_config.cpp`, `src/server/database.cpp`, `src/txn/commit_watermark_tracker.hpp`, `src/txn/commit_watermark_tracker.cpp`, `src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `tests/unit/logging_cli_test.cpp`, `tests/unit/txn_mvcc_test.cpp`, `tests/integration/large_txn_spill_test.cpp`

**Interfaces:**
- Consumes: Task 1's `TxnManager` pipeline gates (`publish_mu_`, `written_to_wal_ts_`, `synced_ts_`, `next_publish_ts_`, `wal_sync_poisoned_`) and `ChangeStream::PublishOversized`.
- Produces:
  - `TxnBufferConfig::max_write_bytes = 0` (unbounded default), `TxnBufferConfig::commit_chunk_bytes = 16 MiB` (configurable), `DbConfig::txn_max_write_bytes = 0`, `DbConfig::txn_commit_chunk_bytes = 16 MiB`.
  - `void CommitWatermarkTracker::CompleteContiguous(uint64_t first_ts, uint64_t count1, uint64_t count2);`
  - `SsiManager::ValidateCommit` / `FinalizeCommit` / `FinalizeCommitBatch` support for `escalated_write_tables` (O(1) RAM Pass 1 validation).
  - `TxnManager::SetLargeTxnChunkHook` and `TxnManager::SetRecoveryChunkHook` (for deterministic mid-chunk & mid-recovery crash/error testing).
  - `TxnManager::RecoverPendingLargeTxns()` & `RollbackPendingLargeTxn(pending_ts, restore_ts)` handling both `PutUdt` and `DeleteUdt` manifests in `cf_sys["pending_large_txn:<ts>:<chunk>"]`.

- [ ] **Step 1: Update config defaults & add `CommitWatermarkTracker::CompleteContiguous`**
  - Update `TxnBufferConfig` (`max_write_bytes = 0`, `commit_chunk_bytes = 16 MiB`), `DbConfig`, `cli_config.cpp`, and `tests/unit/logging_cli_test.cpp` default expectations.
  - Add `CompleteContiguous(first_ts, count1, count2)` to `CommitWatermarkTracker` removing both adjacent spans under one `mu_` lock and advancing `visible_ts_` atomically.
- [ ] **Step 2: Add Pass 1 O(1)-RAM SSI write-set escalation**
  - Extend `SsiManager::ValidateCommit`, `FinalizeCommit`, and `SsiBatchCommitItem` to accept `std::unordered_set<uint32_t> escalated_write_tables` (marking table-level write locks in `SsiManager` without storing every individual key).
  - Update `StageAndValidateTxnWrites` to cap `out->written_keys_by_table[tid]` at `ssi_manager_->max_write_locks_per_table()`, moving overflowing tables into `out->escalated_write_tables`, and support `batch == nullptr` validate-only mode cleanly.
- [ ] **Step 3: Implement unified `CommitChunkedWriteStream` (DML & DDL) + `RollbackPendingLargeTxn` + Startup Recovery**
  - Implement `PendingLargeTxnChunkKey(ts, chunk_idx)` and packed key-manifest codec (`uint32_t len` + raw logical key bytes).
  - Implement `CommitChunkedWriteStream` shared by `ExecuteLargeTxnChunkedCommit` (DML when `EstimatedWriteBytes() > commit_chunk_bytes`) and `ExecuteBarrierDdlCommit` (DDL when `EstimatedWriteBytes() > commit_chunk_bytes`), placing ALL `cf_meta` (`0x03`) + DDL `cf_sys` writes + `meta:last_commit_ts` + `DeleteSys(pending_large_txn:*)` atomically in the final chunk.
  - Stream `ChangeEvent`s into `ChangeStream::Publish` when subscribed size `<= max_ring_bytes`, else invoke `ChangeStream::PublishOversized(commit_ts, commit_ts)`.
  - Implement `RollbackPendingLargeTxn(pending_ts, restore_ts)` (256-key batched `MultiGetAtTimestamp(pending_ts - 1)` -> bounded `commit_chunk_bytes` restore batches -> final atomic `meta:last_commit_ts = restore_ts` + `DeleteSys(pending_large_txn:*)` with `sync_wal = true`).
  - Wire runtime mid-chunk rollback via `CompleteContiguous(commit_ts, 1, 1)` (or fail-stop `wal_sync_poisoned_` if rollback itself fails) and wire `RecoverPendingLargeTxns()` into `TxnManager` constructor.
- [ ] **Step 4: Write tests and verify across `build`, `build-asan`, `build-tsan`**
  - Add unit & integration tests covering: multi-chunk DML commit (`> commit_chunk_bytes`), multi-chunk DDL (`CTAS` / `CREATE INDEX`) commit, runtime mid-chunk I/O failure restoring BOTH `Put` and `Delete` mutations cleanly without exposing `commit_ts`, simulated crash recovery + double-crash recovery idempotence, `ChangeStream::PublishOversized`, Pass 1 SSI escalation on `SERIALIZABLE` bulk writes, and explicit `txn_max_write_bytes` (`53400`) enforcement.
  - Build and run `logging_cli_test`, `txn_mvcc_test`, `large_txn_spill_test` on `build`, `build-asan`, `build-tsan`.
- [ ] **Step 5: Commit Task 2**
  - Commit config/watermark/SSI escalation and chunked pre-write + recovery in clean grouped commits.

---

### Task 3: O(1) `TRUNCATE` (`storage_id` + `storage_history` MVCC Swap) & `CreateIndexInTxn` Streaming Sorted Merge-Dedup

**Files:**
- Modify: `src/catalog/proto/catalog.proto`, `src/catalog/catalog_types.hpp`, `src/catalog/catalog_codec.cpp`, `src/txn/txn_ddl_journal.hpp`, `src/txn/txn.hpp`, `src/txn/txn.cpp`, `src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`, `src/txn/txn_manager.cpp`, `src/catalog/catalog_store.hpp`, `src/catalog/catalog_store.cpp`, `src/catalog/catalog.hpp`, `src/catalog/catalog.cpp`, `src/ddl/ddl_executor.cpp`, plus physical `KeyCodec` call sites across `src/execution/`, `src/executor/`, `src/planner/`, `src/server/`
- Test: `tests/integration/alter_truncate_ctas_fk_test.cpp`, `tests/unit/catalog_test.cpp`, `tests/unit/ssi_manager_test.cpp`

**Interfaces:**
- Consumes: Task 1's `ChangeStream` (`ChangeOp::TRUNCATE`) and Task 2's `escalated_write_tables` / chunked DDL commit.
- Produces:
  - `StorageGenerationEntry` + `TableCatalogEntry::storage_id` (proto field 19) + `TableCatalogEntry::storage_history` (proto field 20) + `effective_storage_id()` + `effective_storage_id_for_read_ts(uint64_t read_ts)`.
  - `TxnDdlJournal::RecordTruncatedTable(uint32_t table_id)` & `truncated_table_ids()`.
  - `Transaction::RecordStorageTableMapping(uint32_t storage_id, uint32_t table_id)` & `ResolveLogicalTableId(uint32_t raw_id)`.
  - `SsiManager::OnReadPoint` / `OnReadPoints` / `OnReadRange` logical `table_id` parameter (defaulting to `0` -> `DecodeKeyTableId` for unit tests) + whole-table SSI write propagation for truncated tables.
  - `CatalogStore::TruncateTableInTxn(uint32_t table_id, Transaction* txn)` and `Catalog::TruncateTableInTxn(...)`.

- [ ] **Step 1: Add `storage_id` + `storage_history` to catalog model, proto, and codec**
  - Add `StorageGenerationEntry`, `storage_id`, `storage_history`, `effective_storage_id()`, and `effective_storage_id_for_read_ts(read_ts)` to `TableCatalogEntry`.
  - Add fields `19` (`storage_id`) and `20` (`storage_history`) to `TableCatalogEntryPb` in `catalog.proto` and wire serialization/deserialization + commit-time `pending_commit_ts_stamp` stamping in `catalog_codec.cpp` and `catalog_store.cpp`.
- [ ] **Step 2: Wire logical `table_id` mapping across `Transaction`, `TxnDdlJournal`, `SsiManager`, and `TxnManager`**
  - Add `RecordTruncatedTable` (savepoint-rollbackable) to `TxnDdlJournal` and `RecordStorageTableMapping` / `ResolveLogicalTableId` to `Transaction`.
  - Update `SsiManager` read methods and `Transaction::OnReadPoint`/`OnReadPoints`/`OnReadRange` to key by logical `table_id`, and propagate `journal.truncated_table_ids()` into `SsiManager::ValidateCommit`/`FinalizeCommit` as whole-table writes AND emit `ChangeEvent{tid, commit_ts, ChangeOp::TRUNCATE, "", ""}` on `ChangeStream` in `ExecuteBarrierDdlCommit`.
- [ ] **Step 3: Implement `CatalogStore::TruncateTableInTxn`, switch `DdlExecutor::ExecuteTruncate`, and audit ALL `KeyCodec` call sites**
  - Implement O(1) `TruncateTableInTxn`: allocate fresh `new_storage_id` via `AllocateTableId()`, prune obsolete `storage_history` (`replaced_commit_ts <= FullHistoryTsLow()`), append `{old_storage_id, 0, pending=true}`, enqueue `DeferredDrop` for `old_storage_id` data+index ranges when committed, record `DroppedTableDataPrefix(old_storage_id)`, `TableWriteEffect(table_id, clear_stats=true, mark_rewritten=false)`, and `TruncatedTable(table_id)`.
  - Replace the O(N) row/index `BufferDelete()` loop in `DdlExecutor::ExecuteTruncate` with `Catalog::TruncateTableInTxn` (preserving MDL, FK `RESTRICT`/`CASCADE`, `RESTART IDENTITY`, and cooperative cancellation check).
  - Audit every `EncodeTable*` / `EncodeIndex*` / `WriteTablePrefix` / `WriteIndexPrefix` call site in `src/` (including `PointPlanner`/`PointExecutor`, `SeqScan`, `IndexScan`, `DmlOperators`, `DropTableInTxn`, `DropIndexInTxn`, `CreateIndexInTxn`, `AlterTable`, `Analyze`) so reads use `effective_storage_id_for_read_ts(txn->read_ts())` (recording `RecordStorageTableMapping` when `sid != table_id`) and writes/DDL use `effective_storage_id()` (recording `RecordStorageTableMapping` when `sid != table_id`).
- [ ] **Step 4: Replace `CreateIndexInTxn` unique backfill `stmt_spill_.Contains()` with streaming sorted merge-dedup**
  - Buffer non-NULL unique `(idx_key, idx_val)` pairs up to `spill_bytes` budget, sort + adjacent-dedup (`23505`) in RAM, flush sorted runs to a local `SortedSpillFile` backed by `SpillEngine`, and K-way merge via `SpillMergeCursor` checking `cur_key == prev_key` before emitting sorted `txn->BufferPut(...)` calls.
- [ ] **Step 5: Write tests and verify across `build`, `build-asan`, `build-tsan`**
  - Verify existing `alter_truncate_ctas_fk_test` (including line 250 `REPEATABLE READ` pre-truncate visibility!), plus add new tests for: O(1) `TRUNCATE` on large table (0 `BufferDelete` tombstones), `BEGIN; INSERT; SAVEPOINT; TRUNCATE; INSERT; ROLLBACK TO SAVEPOINT;`, `SERIALIZABLE` write skew across `TRUNCATE` -> `40001`, `PointPlan`/`PlanCache` post-`TRUNCATE` invalidation, `ChangeOp::TRUNCATE` event delivery, `VACUUM` deferred-drop reclamation, and spilled unique `CREATE INDEX` merge-dedup (`23505` + success).
  - Build and run `alter_truncate_ctas_fk_test`, `catalog_test`, `ssi_manager_test`, `point_plan_test` on `build`, `build-asan`, `build-tsan`.
- [ ] **Step 6: Commit Task 3**
  - Commit in logical groups (`storage_id` catalog/SSI/KeyCodec + O(1) `TRUNCATE`, and `CreateIndexInTxn` sorted merge-dedup).

---

### Task 4: `LockManager` Unified Fast-Path Weak Locks & Non-Blocking Row-to-Table Lock Escalation

**Files:**
- Modify: `src/common/config.hpp`, `src/server/cli_config.cpp`, `src/server/database.cpp`, `src/txn/txn_manager.hpp`, `src/txn/txn_manager.cpp`, `src/txn/lock_manager.hpp`, `src/txn/lock_manager.cpp`, `tests/unit/lock_manager_test.cpp`, `tests/unit/logging_cli_test.cpp`, `tests/integration/table_mdl_deferred_drop_test.cpp`

**Interfaces:**
- Produces:
  - `LockManagerConfig { size_t row_lock_escalation_threshold = 5000; }`, `DbConfig::lock_escalation_threshold = 5000`, CLI `--lock-escalation-threshold`.
  - `LockManagerStats { fast_path_acquires, fast_path_transfers, row_lock_count, row_lock_memory_bytes, row_lock_escalations, row_lock_escalation_skips }` and `LockManager::GetStats() const`.
  - `LockManager::EncodeTableDataLockKey(uint32_t table_id)`.

- [ ] **Step 1: Add `LockManagerConfig`, `LockManagerStats`, and CLI/DB wiring**
  - Wire `lock_escalation_threshold` from `DbConfig` / `cli_config.cpp` -> `Database::Open` -> `TxnManager` -> `LockManager`.
- [ ] **Step 2: Implement `FastPathStrongRelationLocks` (`strong_lock_counts_[1024]`, `fp_slots_[16]`, `TransferFastPathLocksForKey`)**
  - Support fast-path acquire & release for weak `RELATION` and `EncodeTableDataLockKey` locks (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) under `txn_shards[ts].mu` (L1 only) when `strong_lock_counts_[b] == 0`.
  - On strong lock acquire (`SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE`), increment `strong_lock_counts_[b]` (`seq_cst`), sweep `txn_shards[0..63]` ascending -> `key_shards[ks]` transferring matching fast-path slots, and track per-txn `strong_bucket_counts` for exact decrement on release/failure.
  - Include live fast-path relation locks in `Snapshot()` while omitting un-escalated granted `EncodeTableDataLockKey` intent locks.
- [ ] **Step 3: Implement Non-Blocking Row-to-Table Lock Escalation with Non-Destructive Undo**
  - Extend `LockUndoEntry` with `bool skipped = false; uint32_t intent_table_id = 0; uint8_t prev_intent_mask = 0;` and `TxnLockState` with `row_locks_by_table`.
  - Acquire matching intent (`ROW_EXCLUSIVE` / `ACCESS_SHARE`) on `EncodeTableDataLockKey(table_id)` before `TUPLE` lock (unwinding on Step-3 failure/`NOWAIT`/`SKIP LOCKED`/`RollbackUncommittedLock`).
  - Implement multi-pass `TryEscalateTableDataLock` strictly obeying `L0 -> L1(asc) -> L2(asc)` (unlock L1 -> `TransferFastPathLocksForKey` -> lock `L1 -> L2(tbl_ks)` check/grant -> mark `undo_log` `skipped = true` in-place + record `retain_escalated_for_txn` + unlock L2 & L1 -> sweep freed tuple keys in ascending L2 order + refresh WFG/wake waiters).
- [ ] **Step 4: Write tests and verify across `build`, `build-asan`, `build-tsan`**
  - Verify all existing `lock_manager_test` & `table_mdl_deferred_drop_test` assertions pass untouched (`Snapshot()` counts preserved!).
  - Add new tests for: fast-path weak MDL acquires & lazy strong transfer, `pg_locks` visibility, row-lock memory accounting, uncontended escalation + memory drop + O(1) subsequent locks, contended escalation skip (zero deadlock), WFG deadlock against escalated table holder, `SAVEPOINT` / `RollbackStatement` / `RollbackUncommittedLock` intent unwind and conservative retention.
  - Build and run `lock_manager_test`, `table_mdl_deferred_drop_test`, `logging_cli_test` on `build`, `build-asan`, `build-tsan`.
- [ ] **Step 5: Commit Task 4**
  - Commit config + `LockManager` fast-path & escalation changes cleanly.

---

### Task 5: `SsiManager` Scoped Deferrable Pruning & `RO_SAFE` Fast Path, and `SequenceManager` Lock-Free Atomic Lease Fast Path

**Files:**
- Modify: `src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`, `src/catalog/sequence_manager.hpp`, `src/catalog/sequence_manager.cpp`, `src/catalog/catalog.cpp`, `tests/unit/ssi_manager_test.cpp`, `tests/unit/sequence_test.cpp`

**Interfaces:**
- Produces:
  - `SsiManager::IsReadOnlySafe(uint64_t txn_id) const` and `SsiManager::ro_safe_promotions() const`.
  - `SequenceManager` 64-shard slot lookup, `AtomicSeqSlot` single-word 64-bit packed `lease_state_` CAS (`[version:32 | remaining:31 | active:1]`), `_rowid` lease batch `1024`, user sequence default lease batch `256`, and `Catalog::NextVal` / `AllocateRowId` fast path bypassing `CatalogStore::snapshot_mu_` when `!txn->HasMetaWrites()`.

- [ ] **Step 1: Upgrade `SsiManager` deferrable pruning & `RO_SAFE` fast path**
  - Replace `active_deferrable_waiters` counter with `deferrable_waiter_read_ts_counts` + `deferrable_wait_pinned_txns` (RAII pin guard in `AcquireSafeSnapshot`), updating `CleanupCommittedLocked()` to prune unpinned entries `< min(min_active_read_ts, min_deferrable_waiter_read_ts)`.
  - Implement `RO_SAFE` (`ro_safe`, `ro_safe_eligible`, `pinned_in_active_read_ts`, `possible_unsafe_rw_txns`, `ro_dependents`), handling `W.commit_ts <= R.read_ts` unconditionally as harmless, full `UpdateTxnModes` safety (`READ_ONLY <-> READ_WRITE` + guarding `UntrackActiveReadTsLocked`), immediate `ReleasePredLocksForTxnLocked(R)` + `active_read_ts_counts` unpinning + `CleanupCommittedLocked()` upon promotion.
- [ ] **Step 2: Upgrade `SequenceManager` to 64-shard lock-free packed-CAS atomic lease**
  - Shard `seq_slots_` and `rowid_slots_` across 64 cache-line-aligned shards (`std::shared_mutex`).
  - Implement `AtomicSeqSlot` with `std::atomic<uint64_t> lease_state_` (`[version:32 | remaining:31 | active:1]`), `std::atomic<int64_t> lease_base_`, `std::atomic<int64_t> lease_increment_`, `std::atomic<uint32_t> lease_total_`, and `std::mutex refill_mu_`.
  - Update `AcquireCommitLocks` (`CommitLockGuard`), `SetVal`, `AlterSequence`, `DropSequence`, and `DropTable` to acquire `refill_mu_` and invalidate `lease_state_` (`active = 0, ver + 1`) atomically before mutating state.
  - Raise `_rowid` durable lease batch to `1024` and user sequence default durable lease batch to `256` (clamped cleanly to `[min_value, max_value]` without `int64_t` overflow or crossing `CYCLE` boundaries).
  - Update `Catalog::NextVal` / `Catalog::AllocateRowId` to bypass `CatalogStore::VisibleAndCommittedSnapshots()` (`snapshot_mu_`) when `txn == nullptr || !txn->HasMetaWrites()` (falling back to overlay path only for uncommitted DDL transactions).
- [ ] **Step 3: Write tests and verify across `build`, `build-asan`, `build-tsan`**
  - Extend `tests/unit/ssi_manager_test.cpp`: scoped deferrable pruning while waiter sleeps, Stage-3 `wait_set` pinning prevents unsafe snapshot, non-deferrable `SERIALIZABLE READ ONLY` `RO_SAFE` promotion + `SIRead` release + `committed_txns` unpinning, `UpdateTxnModes` (`READ_ONLY -> READ_WRITE` and `READ_WRITE -> READ_ONLY`) safety, and `SERIALIZABLE` anomaly parity.
  - Extend `tests/unit/sequence_test.cpp`: multi-thread high-concurrency lock-free `NextVal` / `AllocateRowId` uniqueness & monotonicity, concurrent `SetVal` / `AlterSequence` / `DropSequence` / `CYCLE` linearizability under TSan.
  - Build and run `ssi_manager_test` and `sequence_test` on `build`, `build-asan`, `build-tsan`.
- [ ] **Step 4: Commit Task 5**
  - Commit `SsiManager` and `SequenceManager` upgrades as two clean semantic commits.

---

### Task 6: Real `SIGKILL` Crash-Recovery Subprocess Suite & Full End-to-End Verification Gate

**Files:**
- Create: `tests/integration/sigkill_crash_recovery_test.cpp`
- Modify: `CMakeLists.txt`, `src/storage/rocks_engine.hpp`, `src/storage/rocks_engine.cpp` (only if `RocksEngineTestAccess` needs a helper to simulate mismatched `full_history_ts_low` on 1 CF before `SIGKILL`), `docs/superpowers/specs/2026-12-09-p8-4-commit-pipeline-lock-ssi-crash-design.md`, `docs/superpowers/specs/2026-12-08-phase8-htap-dual-engine-roadmap.md`

**Interfaces:**
- Consumes: All deliverables from Tasks 1–5 (`SyncWAL` pipelined commits, `SetLargeTxnChunkHook` / `SetRecoveryChunkHook`, O(1) `TRUNCATE` + `DeferredDropQueue`, `RocksEngine::Open` 3-CF `full_history_ts_low` harmonization, `SequenceManager` atomic leases, `CleanupStaleSpillFiles`).

- [ ] **Step 1: Implement `tests/integration/sigkill_crash_recovery_test.cpp` and register in `CMakeLists.txt`**
  - Implement all 6 real `fork() + kill(pid, SIGKILL) + waitpid()` subprocess scenarios using POSIX pipes for exact acknowledged-commit reporting:
    1. Mid-group-commit `SIGKILL` (`sync_wal=true`, 8 concurrent writers, balance conservation + 100% durability of acknowledged commits + PK/index parity);
    2. Mid-large-txn chunked pre-write `SIGKILL` (both `Put` and `Delete` mutations across chunks) + Sub-scenario 2b double-`SIGKILL` during recovery verifying 100% idempotent restoration;
    3. Mid-transactional DDL `SIGKILL` (`CREATE TABLE`, `CREATE INDEX`, O(1) `TRUNCATE`, `ALTER TABLE`, `DROP TABLE` across `cf_meta`+`cf_data`+`cf_index`+`cf_sys` + `VACUUM` deferred drop reclamation);
    4. Mismatched `full_history_ts_low` across `cf_data`/`cf_index`/`cf_meta` (`RocksEngineTestAccess` advancing 1 CF then `SIGKILL`) verifying `RocksEngine::Open` harmonization and `visible_ts >= FullHistoryTsLow()`;
    5. Mid-sequence lease rollover `SIGKILL` (`nextval()` + `_rowid` strict monotonicity, zero duplicate IDs);
    6. Orphaned `.spill` cleanup after `SIGKILL` mid-spilled-txn (`<data_dir>/tmp` empty after reopen).
  - Ensure child process uses `_exit()` / `raise(SIGKILL)` cleanly and runs cleanly across builds (note: `fork()` under TSan is unsupported by TSan runtime on macOS/Linux — mark/guard TSan appropriately if needed while running full suite in `build` and `build-asan`).
- [ ] **Step 2: Run full verification gate**
  - Run `python3 scripts/check_layer_deps.py` (`0` SCCs).
  - Build `build`, `build-asan`, `build-tsan` with `0` compiler warnings.
  - Run full non-E2E CTest suite on `build`, targeted Stage 8.4 suites on `build-asan` and `build-tsan`, and full E2E pytest suite (`.venv/bin/pytest tests/e2e/ -v`).
- [ ] **Step 3: Final whole-branch review, update spec/plan/roadmap status, and commit**
  - Mark spec `Status: Completed`, plan checkboxes `[x]`, and roadmap Stage `8.4` `[x] Complete`.
  - Commit cleanly on `main`.
