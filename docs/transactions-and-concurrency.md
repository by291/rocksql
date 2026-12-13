# Transactions & Concurrency Control

RockSQL provides full ACID, multi-version concurrency control (MVCC) transactions over RocksDB's native User-Defined Timestamps (UDT), combining optimistic First-Committer-Wins (FCW) validation, pessimistic row and metadata locking, Serializable Snapshot Isolation (SSI), a 3-stage pipelined Group Commit engine, bounded-RAM streaming commits for large transactions, and an asynchronous post-commit change stream.

> **Related Documents:** [Architecture](architecture.md) · [Storage Engine](storage-engine.md) · [Columnar Engine](columnar-engine.md) · [Catalog & DDL](catalog-and-ddl.md) · [HTAP Governance & Scheduling](htap-governance-and-scheduling.md) · [Server & Wire Protocol](server-and-wire-protocol.md)

---

## 1. MVCC Timestamp Model & Visibility Watermarks

Every committed row (`cf_data`, `0x01`), secondary index (`cf_index`, `0x02`), and catalog metadata (`cf_meta`, `0x03`) mutation carries an 8-byte little-endian RocksDB UDT `commit_ts` assigned monotonically by `TxnManager` (`src/txn/txn_manager.hpp`). The system column family `cf_sys` persists the durable high-water mark at `meta:last_commit_ts` (8-byte big-endian) inside the same atomic `rocksdb::WriteBatch` as the transaction's mutations.

### 1.1 `CommitWatermarkTracker` (Contiguous Gap-Free Visibility)

To allow pipelined commit stages to allocate contiguous timestamp spans upfront without exposing uncommitted or out-of-order commits to concurrent readers, `CommitWatermarkTracker` (`src/txn/commit_watermark_tracker.hpp`, `src/txn/commit_watermark_tracker.cpp`) decouples two watermarks:

| State Field | Protected By | Semantics |
|---|---|---|
| `alloc_ts_` | `mu_` (leaf mutex) | Highest timestamp allocated by `AllocateBatch(count)` |
| `in_flight_` | `mu_` (ordered `std::map<uint64_t, SpanState>`) | Active timestamp spans `[first_ts, first_ts + count - 1]` and their `completed` flags |
| `visible_ts_` | `std::atomic<uint64_t>` (`seq_cst`) | Largest contiguous durably settled timestamp visible to readers |

Key operations and invariants:
- **`VisibleTs()`**: Lock-free `std::memory_order_seq_cst` load of `visible_ts_`. Readers (`TxnManager::CurrentTimestamp()`, `Begin()`, `GetLatestCommittedRow()`) never take a mutex and never observe a gap where `N + 1` is visible while `N` is still in flight.
- **`AllocateBatch(count)`**: Checks `count <= UINT64_MAX - alloc_ts_`, advances `alloc_ts_ += count`, and inserts `{first_ts, {count, false}}` via `emplace_hint(end())` in amortized `O(1)`.
- **`Complete(first_ts, count)`**: Marks the span `completed = true`, drains every contiguous completed prefix starting at `visible_ts_ + 1`, and publishes the new `visible_ts_` with a single `seq_cst` store.
- **`CompleteContiguous(first_ts, count1, count2)`**: Marks two adjacent spans completed under one `mu_` acquisition and advances `visible_ts_` in one atomic `seq_cst` store. Used by mid-chunk large-transaction rollback so concurrent readers jump atomically from `base_ts` to `restore_ts` without ever seeing the aborted `commit_ts`.
- **`RollbackOrSettle(first_ts, count)`**: Rewinds `alloc_ts_ = first_ts - 1` on a tail failure (`(first_ts - 1) + count == alloc_ts_`) so aborted batches burn zero timestamps; on a non-tail failure, settles the span as an empty hole via `CompleteLocked()` so later commits are never stalled.
- **`TryAdvanceIdleTs(expected_ts)`**: Atomically advances `alloc_ts_` and `visible_ts_` from `expected_ts` to `expected_ts + 1` when `in_flight_.empty()` and both watermarks equal `expected_ts`, allowing RocksDB's strict-`<` `full_history_ts_low` GC floor to reclaim tombstones written at `expected_ts` on an idle database.

### 1.2 64-Shard `ActiveTxnRegistry` & Dekker No-Overshoot Proof

`ActiveTxnRegistry` (`src/txn/active_txn_registry.hpp`) tracks active transactions' pinned `read_ts` values across 64 cache-line-aligned (`alignas(64)`) shards indexed by `(txn_id ^ (txn_id >> 6)) & 63`. Each shard maintains `active_read_ts`, an ordered multiset `read_ts_counts` (`pin_ts -> count`), and a cache-line-aligned atomic `min_read_ts` (`kMaxTs` when empty).

`OldestActiveReadTs()` computes the global MVCC GC floor in `O(1)` via 64 `seq_cst` atomic loads (`min(current_visible_ts, shard[0..63].min_read_ts)`). To guarantee that concurrent `Begin()` calls can never select a `read_ts` lower than a published GC watermark on weakly ordered architectures (ARM64 as well as x86-64), `RegisterWithSampler()` executes a 2-step Dekker `seq_cst` pre-pin protocol:

```
  Begin() (Shard s)                              MVCC GC / Watermark Advancement
  -----------------                              -------------------------------
  A1: pre_ts = VisibleTs()           [seq_cst]   B1: visible_ts_.store(new_ts) [seq_cst]
  A2: s.min_read_ts.store(min(..))   [seq_cst]   B3: scan shards[0..63].min_read_ts [seq_cst]
  A3: read_ts = VisibleTs()          [seq_cst]
  A4: insert (txn_id, read_ts);
      s.min_read_ts.store(exact_min) [seq_cst]
```

By the `seq_cst` total order `S`:
- If `A2 < B3`, GC observes `s.min_read_ts <= pre_ts <= read_ts`, so `oldest <= read_ts`.
- If `B3 < A2`, then `B1 < B3 < A2 < A3`, so `A3` observes `read_ts >= new_ts >= oldest`.

In both cases `oldest <= read_ts` holds unconditionally.

---

## 2. Isolation Levels, Snapshots & Statement Lifecycle

`TxnCharacteristics` (`src/common/base/sql_enums.hpp`) bundles `IsolationLevel` (`REPEATABLE_READ` default, `READ_COMMITTED`, `SERIALIZABLE`), `AccessMode` (`READ_WRITE`, `READ_ONLY`), and `bool deferrable`. Changing transaction characteristics via `SET TRANSACTION` (`TxnManager::SetTransactionCharacteristics`) is permitted only when `!txn->query_executed()` and `txn->savepoint_depth() == 0`; otherwise it raises SQLSTATE `25001` (`ACTIVE_SQL_TRANSACTION`). Any write or DDL side effect in `READ_ONLY` mode is rejected with SQLSTATE `25006` (`READ_ONLY_SQL_TRANSACTION`).

| Isolation Level | Snapshot Selection | Write Conflict Enforcement | Phantom / Write-Skew Protection |
|---|---|---|---|
| `READ COMMITTED` | Refreshed per statement via `TxnManager::BeginStatement()` | Pessimistic row lock + EPQ re-read (`GetLatestCommittedRow`) + per-key `conflict_ts` | Statement-level snapshot; no cross-statement phantom/skew prevention |
| `REPEATABLE READ` | Pinned once at `Begin()` for the transaction lifetime | Pessimistic row lock + post-lock `commit_ts > read_ts` check (`40001`) + commit-time FCW | Snapshot Isolation (no dirty/non-repeatable/phantom reads; write skew allowed) |
| `SERIALIZABLE` | Pinned once at `Begin()` (or at safe snapshot for `READ ONLY DEFERRABLE`) | Same as `REPEATABLE READ` + `SsiManager` SIRead locks & rw-antidependency validation (`40001`) | Full serializability (prevents write skew and Fekete read-only anomalies) |

### 2.1 `READ COMMITTED` MDL Freshness Loop & GC Pinning

In `TxnStatementScope::BeginForStatement` (`src/server/txn_statement_scope.cpp`), statements inside an explicit `READ COMMITTED` transaction acquire Metadata Locks (MDL) strictly **before** calling `TxnManager::BeginStatement()`:
1. Capture the current `LockManager` undo mark (`stmt_mdl_undo_mark`).
2. Resolve MDL targets and `cached_stmt_mdl` dependencies against `LatestSnapshotWithRyow(active_txn)` (since `active_txn->read_ts_` still holds the prior statement's timestamp).
3. Acquire statement MDL (recording `verified_ddl_epoch`), mark `query_executed_`, and call `BeginStatement(active_txn)` to refresh `read_ts_ = watermark_->VisibleTs()`.
4. Check `catalog->ddl_epoch() == verified_ddl_epoch`. If concurrent DDL committed between MDL verification and `BeginStatement()` (e.g., a shadowing table created in `search_path`), roll back only this statement's MDL locks via `RollbackToUndoMark()`, invalidate `cached_stmt_mdl`, and retry up to `kMaxDdlRecheckRetries = 8` times before raising SQLSTATE `40001` (`SERIALIZATION_FAILURE`).

When `BeginStatement()` advances `txn->read_ts_`, it pins `ActiveTxnRegistry` to `min(new_read_ts, write_buffer_.MinWriteConflictTs())` so MVCC GC never reclaims versions needed to validate earlier statements' FCW `conflict_ts` floors at commit time.

For `REPEATABLE READ` and `SERIALIZABLE` transactions, MDL targets resolve against the transaction's pinned snapshot (`use_latest_committed = false`), and `MetadataLockPlanner` dual-locks renamed tables under both historical and current names.

### 2.2 Snapshot Reads, Halloween Immunity & Statement Sub-Rollback

Every `Transaction` (`src/txn/txn.hpp`, `src/txn/txn.cpp`) serves snapshot reads as a two-way merge:
`(RocksDB @ read_ts_) MERGE write_buffer_.committed_`

- **Halloween Immunity**: Normal reads (`Get`, `MultiGet`, `ScanRange`, `ScanPrefix`) inspect **only** `committed_` and **never** the in-flight statement tier `stmt_`. An `UPDATE t SET k = k + 1` scans a stable pre-statement snapshot and cannot re-visit its own newly updated keys.
- **Statement-Inclusive Foreign-Key Reads**: End-of-statement FK verification uses `GetIncludingStatement()` and `ForEachPrefixIncludingLatest()` (`RocksDB @ VisibleTs() <- committed_ <- stmt_`) to detect both same-statement self-referencing rows and post-snapshot committed child rows in `O(1)` RAM.
- **Physical `storage_id` -> Logical `table_id` Mapping**: When touching a table that underwent `O(1)` `TRUNCATE TABLE` (`storage_id != table_id`), `Transaction::RecordStorageTableMapping()` lazily records the mapping under `storage_table_map_mu_` (gated by an acquire-loaded `has_storage_table_mappings_` fast-path atomic) so `SsiManager`, `TableWriteTsTracker`, `AUTO-ANALYZE`, and `ChangeStream` always key by logical `table_id`.

---

## 3. `TxnWriteBuffer`: Tiers, Spilling & Savepoint Undo

`TxnWriteBuffer` (`src/txn/txn_write_buffer.hpp`, `src/txn/txn_write_buffer.cpp`) manages all uncommitted mutations (`0x01` row data, `0x02` secondary index, and `0x03` catalog metadata) with bounded resident memory.

### 3.1 Buffer Architecture & Phase-Restricted Spilling

```
  Active Statement Tier (invisible to normal reads)
  ├── stmt_mem_ (std::map)                 + stmt_spill_ (SortedSpillFile)
  └── stmt_conflict_ts_overrides_ (EPQ)    + stmt_override_spill_ (SortedSpillFile)
                    │
                    ▼ CommitStatement() [requires active_iterators_ == 0]
  Committed-Statement Tier (visible via RYOW; flushed at COMMIT)
  └── committed_mem_ (std::map)            + committed_spill_ (SortedSpillFile)
        ├── kind: PUT | DELETE | ERASED (shadows spilled runs after savepoint unwind)
        └── embedded optional<uint64_t> conflict_ts (READ COMMITTED)
                    │
                    ▼ when savepoints_ non-empty
  Savepoint Undo Stack (LIFO)
  └── undo_mem_ (std::vector<UndoRecord>)  + undo_spill_ (UndoSpillLog)
```

Key design invariants:
- **Phase-Restricted Spilling (Iterator Safety)**: While a statement executes (`BufferPut`, `BufferDelete`, `RecordReadCommittedConflictTs`), live `TxnIterator` cursors may iterate `committed_mem_` and `committed_spill_`. Therefore statement writes spill **only** `stmt_mem_` and `stmt_conflict_ts_overrides_`. Spilling `committed_mem_` or `undo_mem_` happens strictly at statement boundaries (`CommitStatement()`, `RollbackToSavepoint()`) where `active_iterators_ == 0` is enforced.
- **Lazy Spill Configuration**: The four spill stores (`txn_<id>_stmt`, `txn_<id>_stmt_ts`, `txn_<id>_committed`, `txn_<id>_undo`) are configured lazily on first spill (`spill_stores_configured_`), imposing zero filesystem overhead on non-spilling OLTP transactions.
- **Resident Accounting & Cooperative Tightening**: Each map node accounts `kMapNodeOverheadBytes = 64` plus key/value payload, reported via `RootMemoryPool::ForceReserve(..., MemoryPoolKind::TXN_WRITE)`. Default `txn_buffer_spill_bytes` is `16 MiB` (`0` disables spilling). When aggregate `RootMemoryPool::TotalTrackedBytes()` reaches 50% of `MaxQueryMemoryBytes()`, `EffectiveSpillThresholdBytes()` cooperatively tightens the spill threshold to `min(spill_bytes, max(256 KiB, spill_bytes / 4))`.
- **Hard Payload & Undo Ceilings**: When `txn_max_write_bytes > 0` (default `0`, unbounded), exceeding it fails only the offending statement with SQLSTATE `53400` (`CONFIGURATION_LIMIT_EXCEEDED`). When savepoints are active, the savepoint undo log is capped at `2 * txn_max_write_bytes` (`53400`); any mid-`CommitStatement()` error unwinds `committed_` atomically back to `pre_stmt_undo_pos` and restores `min_write_conflict_ts_`.
- **Savepoint Shadowing & Reclamation**: `Savepoint(name)` pushes a frame onto `savepoints_` (and synchronized watermarks onto `TxnDdlJournal` and `LockManager`); duplicate names shadow outer savepoints per PostgreSQL rules. `RollbackToSavepoint(name)` unwinds `undo_mem_` / `undo_spill_` LIFO, writes `CommittedEntryKind::ERASED` tombstones in `committed_mem_` whenever an unwound key had no pre-savepoint entry but may exist in `committed_spill_`, keeps the target savepoint active, and discards inner savepoints. `ReleaseSavepoint(name)` drops savepoint frames without undoing writes and immediately frees `undo_mem_` and unlinks `undo_spill_` when depth reaches `0`. Unknown savepoint names raise SQLSTATE `3B001` (`INVALID_SAVEPOINT_SPECIFICATION`).

---

## 4. Commit Pipeline: 3-Stage Group Commit, Barriers & Bounded-RAM Large Commits

`TxnManager::Commit()` (`src/txn/txn_manager.cpp`) classifies every non-empty committing transaction into one of four paths:

1. **Read-Only / Net-Empty Fast Path** (`write_buffer_.Empty() && !has_ddl`): Skips the commit queue, timestamp allocation, and WAL write; runs `SsiManager::OnReadOnlyCommit()`, releases locks, and unregisters the transaction.
2. **Coalesced DML Group Commit** (`!has_ddl && !HasSpilledData() && EstimatedWriteBytes() <= commit_chunk_bytes`): Joins the 3-stage Leader-Follower pipeline.
3. **Solo Large / Spilled DML Commit** (`!has_ddl && (HasSpilledData() || EstimatedWriteBytes() > commit_chunk_bytes)`): Marked `force_solo = true`; never coalesced with sibling DML transactions. When `EstimatedWriteBytes() > commit_chunk_bytes`, runs `ExecuteLargeTxnChunkedCommit()`.
4. **Solo Barrier DDL Commit** (`has_ddl = HasMetaWrites() || !ddl_journal_.Empty()`): Marked `is_barrier = true`; runs `ExecuteBarrierDdlCommit()` on the calling thread, draining all in-flight Stage 2/3 batches first and switching to chunked streaming automatically when `EstimatedWriteBytes() > commit_chunk_bytes`.

### 4.1 3-Stage Pipelined Group Commit Architecture

Stack-allocated `CommitRequest` nodes enqueue onto `commit_queue_` (zero heap allocations on the hot path). If `!active_leader_`, the caller immediately becomes the Stage 1 Leader with zero thread hops; otherwise it sleeps as a Follower under `ScopedWaitEvent("WAL", "GroupCommit")` and `ScopedBlockingWait`. To prevent stack use-after-free, `NotifyFollowerLocked()` and `ReleaseOrHandoffLeader()` always hold `req->mu` across `req->cv.notify_one()`.

```
  Stage 1: Leader Validation & Non-Sync WAL Append     [Active Leader Role]
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. Optional delay_us wait — or, when sync_wal=true & delay_us=0 under   │
  │    multi-writer pressure & EMA SyncWAL >= 300 us, cross-platform        │
  │    adaptive coalescing up to min(ema/16, 200 us) — waking early on      │
  │    wave target, barrier, force_solo, max_batch_size [64], or 4 MiB      │
  │ 2. If batch has any SERIALIZABLE txn: wait on publish_cv_ until         │
  │    in_flight_ssi_batches_ == 0 (non-SSI batches never wait)             │
  │ 3. Sequential StageAndValidateTxnWrites() per txn (256-key MultiGet     │
  │    chunks @ kMaxUdtTs + WriteBatch savepoint + in_batch_writes overlay) │
  │    + SsiManager::ValidateCommit() -> rejected txns roll back savepoint  │
  │ 4. AllocateBatch(accepted_count), PutSys("meta:last_commit_ts", max_ts) │
  │ 5. engine_->WriteBatch(&merged_batch, sync_wal = false)                 │
  │ 6. Publish in_flight_ssi_batches_ & in_flight_table_write_ts_,          │
  │    store written_to_wal_ts_ = max_ts, ReleaseOrHandoffLeader()          │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      │ Next Leader starts Stage 1 immediately
                                      ▼
  Stage 2: Decoupled Coalesced SyncWAL     [atomic synced_ts_ / wal_sync_cv_]
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Lock-free fast path: synced_ts_.load(acquire) >= max_ts -> free piggyback│
  │ Else under brief wal_sync_mu_: wait on wal_sync_cv_ (ScopedBlockingWait)│
  │   if wal_sync_in_progress_, or claim slot & UNLOCK wal_sync_mu_ before  │
  │   optional straggler grace (<=200 us when unsynced_txns < wave) and     │
  │   engine_->SyncWAL() (snapshot written_to_wal_ts_ right before fsync).  │
  │   On ok: advance atomic synced_ts_, update EWMA, notify_all.            │
  │   On error: latch wal_sync_failed_ + wal_sync_fail_status_ & notify_all │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
  Stage 3: Strictly Ordered Publication                [publish_mu_]
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Wait on publish_cv_ until next_publish_ts_ == first_ts                  │
  │ 1. TableWriteTsTracker::RecordTableWrite(tid, max_tid_ts)               │
  │ 2. watermark_->Complete(first_ts, accepted_count)   [atomic exposure]   │
  │ 3. SsiManager::FinalizeCommitBatch(ssi_items); --in_flight_ssi_batches_ │
  │ 4. ChangeStream::Publish() / PublishOversized()                         │
  │ 5. Prune in_flight_table_write_ts_; next_publish_ts_ = max_ts + 1;      │
  │    publish_cv_.notify_all()                                             │
  └───────────────────────────────────┬─────────────────────────────────────┘
                                      ▼
  Parallel Post-Commit Cleanup (outside all commit locks)
  - Notify Followers -> each thread runs CompleteCommittedTransaction()
    (Clear write_buffer_, LockManager::ReleaseAll, ActiveTxnRegistry::Unregister)
  - Leader invokes PostCommitMutationCallback (AUTO-ANALYZE stats deltas)
```

**Stage-2 Coordination State & Decoupled 5-Step `SyncWAL()` Protocol** (`src/txn/txn_manager.{hpp,cpp}`):
- **Coordination State**:
  - `in_flight_dml_commits_` (`std::atomic<uint32_t>`): incremented/decremented via RAII `ScopedInFlightDmlGuard` strictly **after** the read-only/empty fast path and gated on `!has_ddl && !req.force_solo`, isolating write-commit concurrency from concurrent read-only `SELECT`s.
  - `wal_sync_mu_` + `wal_sync_cv_`, lock-free atomic `synced_ts_`, `wal_sync_in_progress_`, `wal_sync_failed_` + `wal_sync_fail_status_`.
  - Adaptive coalescing telemetry (guarded by `wal_sync_mu_`): `ema_wal_sync_us_`, `last_synced_wave_txns_`, `last_sync_complete_tp_`, `has_completed_wal_sync_`, plus lock-free atomic mirrors `adaptive_stage1_delay_us_` and `adaptive_target_wave_txns_` read by Stage 1 and `AcquireLeadershipOrWait()`.
- **Lock-Free Fast Path & Exact 5-Step Check Order Under `wal_sync_mu_`**: Stage 2 first checks `synced_ts_.load(acquire) >= max_ts` lock-free (recording a zero-mutex coalesced piggyback on `stat_coalesced_wal_syncs_`). Otherwise it locks `wal_sync_mu_` and evaluates these five checks in exact order:
  1. `synced_ts_.load(acquire) >= max_ts` → coalesced piggyback (`break`, even if a later batch subsequently failed).
  2. `wal_sync_failed_` → inherit `sync_status = wal_sync_fail_status_` (`break`). Critical for out-of-order Stage-2 failure safety: if a later batch (e.g., `first_ts = 3`) fails `SyncWAL()` before an earlier batch (`first_ts = 2`) reaches Stage 2, the earlier batch inherits the latched failure, enters Stage 3 with `!sync_status.ok()`, immediately poisons `publish_mu_`, and never publishes unsynced writes or issues a duplicate `SyncWAL()`.
  3. `wal_sync_poisoned_fast_.load(acquire)` → `break` (already poisoned under `publish_mu_`).
  4. `wal_sync_in_progress_` → unlock `wal_sync_mu_`, enter `ScopedWaitEvent("WAL", "WalSyncWait")` + `ScopedBlockingWait`, relock and wait on `wal_sync_cv_` until `!wal_sync_in_progress_ || synced_ts_ >= max_ts || wal_sync_failed_ || wal_sync_poisoned_fast_`, unlock before destroying `ScopedBlockingWait`, then relock and re-evaluate.
  5. Claim `wal_sync_in_progress_ = true`, compute optional `stage2_grace_us` under `wal_sync_mu_`, and **unlock `wal_sync_mu_`** before entering `ScopedWaitEvent("WAL", "WalSync")` + `ScopedBlockingWait`, sleeping any `stage2_grace_us`, snapshotting `target_sync_ts = written_to_wal_ts_.load(acquire)`, and invoking `engine_->SyncWAL()`. Relock `wal_sync_mu_` to clear `wal_sync_in_progress_`, advance `synced_ts_` (`release`) and update EWMA `ema_wal_sync_us_ = (3 * ema + elapsed) / 4` (or latch `wal_sync_failed_` / `wal_sync_fail_status_` and reset `adaptive_stage1_delay_us_ = 0` on error), and call `wal_sync_cv_.notify_all()`.

**Cross-Platform EMA-Scaled Adaptive Coalescing**: Active strictly when `sync_wal == true && delay_us == 0 && max_batch_size >= 2 && !force_solo` (preserving explicit `delay_us > 0` behavior unchanged):
- **EMA Budget & Fast-Disk Auto-Disable**: `kAdaptiveMinSyncUs = 300 µs` (automatically disabled at `0 µs` on fast local NVMe where `SyncWAL() < 300 µs`), `kAdaptiveMaxDelayUs = 200 µs`, with `budget_us = min(ema_wal_sync_us_ / 16, 200)`.
- **Write-Only Concurrency Gate**: `multi_writer = (last_synced_wave_txns_ >= 2) || (in_flight_dml_commits_ >= 2)`. Self-disarms immediately to `0 µs` when concurrent writers drop to `1`, and remains immune to concurrent read-only `SELECT`s.
- **Stage-1 Early-Sealing Target Wave**: Publishes `target_wave = min(max(last_synced_wave_txns_, 2), max_batch_size)` matching `AcquireLeadershipOrWait()`'s early wakeup `seal_size_threshold` so the leader wakes and seals immediately once a full wave arrives.
- **Stage-2 Straggler Anti-Ping-Pong Grace**: Armed strictly when `has_completed_wal_sync_ && last_synced_wave_txns_ >= 2 && unsynced_txns < last_synced_wave_txns_` (`stage2_grace_us = budget_us - since_last_sync_us` if `since_last_sync_us < budget_us`). Imposes `0 µs` overhead on steady-state full waves (`unsynced_txns >= last_synced_wave_txns_`) while absorbing partial-wave stragglers into one `SyncWAL()`.

**Fail-Stop WAL Durability Poisoning**: If `WriteBatch(sync=false)` fails in Stage 1, no bytes entered RocksDB's MemTable, so `TxnManager` rolls back SSI and `watermark_->RollbackOrSettle()` cleanly without poisoning. If `SyncWAL()` fails in Stage 2, bytes are already in RocksDB's MemTable; Stage 2 latches `wal_sync_failed_` + `wal_sync_fail_status_` under `wal_sync_mu_` and wakes `wal_sync_cv_` waiters, and Stage 3 sets `wal_sync_poisoned_ = true` (and atomic `wal_sync_poisoned_fast_`), freezes `VisibleTs()` permanently (never calling `watermark_->Complete()` or `ChangeStream::Publish()`), cancels pending SSI commits, advances `next_publish_ts_` so all pipelined waiters wake cleanly, and rejects subsequent commits with the latched I/O error. Similarly, in `ExecuteLargeTxnChunkedCommit()` and `ExecuteBarrierDdlCommit()`, rollback-failure poisoning strictly follows the `wal_sync_mu_ -> publish_mu_` lock order—latching `wal_sync_failed_` / `wal_sync_fail_status_` and calling `wal_sync_cv_.notify_all()` before poisoning `publish_mu_`.

**Conflict Validation Details (`StageAndValidateTxnWrites`)**:
- Keys stream in ascending order in 256-key chunks (`kValidationChunkSize = 256`), switching to `kOlapScanReadOptions` (`fill_cache = false`) when `write_count() >= 1000` (`kBulkTxnCacheBypassWrites`).
- `MultiGetAtTimestamp(..., kMaxUdtTs)` checks prior committed **and** in-flight Stage 2 MemTable writes (while `in_batch_writes` covers earlier siblings in the same batch).
- `WriteIntent::INSERT` rejects any live latest version with SQLSTATE `23505` (`UNIQUE_VIOLATION`); an `INSERT` over a deletion tombstone succeeds.
- `WriteIntent::UPDATE_OR_DELETE` rejects `latest_ts > conflict_ts` with SQLSTATE `40001` (`SERIALIZATION_FAILURE`). For keys absent at `kMaxUdtTs`, batched `MultiGetAtTimestamp(..., conflict_ts)` catches rows deleted after the snapshot, and remaining keys skip in `O(1)` when `max(TableWriteTsTracker::MaxWriteTs(tid), in_flight_table_write_ts[tid]) <= conflict_ts` before probing `BatchHasPutInTimestampRange(..., conflict_ts + 1, base_ts)` to catch post-snapshot `INSERT -> DELETE` pairs.

**Observability (`CommitPipelineStats`)**: Tracks `total_batches`, `coalesced_batches` (batches with `>= 2` committed txns), `committed_txns`, `barrier_batches`, `max_batch_size`, `failed_batches`, `wal_sync_calls`, and `coalesced_wal_syncs`.

### 4.2 Bounded-RAM Large-Transaction Chunked Pre-Write & Crash Rollback

When `txn_commit_chunk_bytes > 0` (default `16 MiB`, CLI range `[64 KiB, 1 GiB]`) and `EstimatedWriteBytes() > txn_commit_chunk_bytes`, `ExecuteLargeTxnChunkedCommit()` and `ExecuteBarrierDdlCommit()` execute a 2-pass streaming commit while holding the Stage 1 Leader role exclusively (after draining all in-flight Stage 2/3 batches so `VisibleTs() == AllocatedTs() == base_ts`):

1. **Pass 1 (Validate-Only)**: Runs `StageAndValidateTxnWrites(..., batch = nullptr)` with zero monolithic `WriteBatch` allocation and early `O(1)`-RAM per-table SSI write escalation, then runs `SsiManager::ValidateCommit()`.
2. **Pass 2 (`CommitChunkedWriteStream`)**: Allocates `commit_ts = base_ts + 1` (keeping `VisibleTs() == base_ts` so concurrent readers never observe pre-written keys). Streams surviving `0x01`/`0x02` mutations in `txn_commit_chunk_bytes`-bounded chunks:
   - Each intermediate chunk `chunk_idx` writes its UDT puts/deletes together with an atomic `cf_sys["pending_large_txn:<20-digit commit_ts>:<10-digit chunk_idx>"]` binary key manifest (`[u32 count BE] ([u32 key_len BE][raw logical_key])*`) using `sync_wal = false`.
   - The **final chunk** atomically merges any remaining `0x01`/`0x02` keys, all DDL `cf_meta` (`0x03`) & DDL `cf_sys` writes, `cf_sys["meta:last_commit_ts"] = commit_ts`, and `DeleteSys` for every intermediate `pending_large_txn:<commit_ts>:*` manifest in one `WriteBatch(..., sync_wal_)`.

**Runtime Mid-Chunk Rollback & `SIGKILL` Crash Recovery (`RollbackPendingLargeTxn` / `RecoverPendingLargeTxns`)**:
- If chunk `0` fails before entering RocksDB, `RollbackOrSettle(commit_ts, 1)` unwinds cleanly with zero storage writes.
- If a later chunk fails at runtime, `TxnManager` allocates `restore_ts = commit_ts + 1`, streams every `pending_large_txn:<commit_ts>:*` manifest in 256-key `MultiGetAtTimestamp(..., pending_ts - 1)` batches, writes compensating `PutUdt(restore_ts, prev_val)` or `DeleteUdt(restore_ts)` chunks, atomically persists `meta:last_commit_ts = restore_ts` and deletes all manifests in the final `sync_wal = true` batch, and publishes `watermark_->CompleteContiguous(commit_ts, 1, 1)` so readers jump atomically from `base_ts` to `restore_ts`.
- On restart after `SIGKILL`, `TxnManager`'s constructor recovers `recovered_ts = max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())` and scans `cf_sys["pending_large_txn:*"]`:
  - Manifests with `pending_ts <= recovered_ts` (stale manifests from an already committed transaction) are deleted.
  - Manifests with `pending_ts > recovered_ts` (partial uncommitted chunks) are rolled back in ascending `pending_ts` order via `RollbackPendingLargeTxn(pending_ts, max(recovered_ts, pending_ts) + 1)`. Because manifests are deleted **only** in the final `sync_wal = true` restore batch, crash recovery is 100% idempotent across repeated crashes during recovery.

### 4.3 Commit Pipeline Lock Hierarchy

```
commit_queue_mu_
  -> [Stage 1 Active Leader Role]
    -> wal_sync_mu_
      -> publish_mu_
        -> SsiManager::graph_mu          (SSI-L0)
        -> ChangeStream::State::mu       (leaf)
        -> TableWriteTsTracker::mu_      (leaf)
        -> CommitWatermarkTracker::mu_   (leaf)
```

`CommitRequest::mu` is strictly independent of `commit_queue_mu_` and never nested with it.

---

## 5. Post-Commit `ChangeStream`

`ChangeStream` (`src/txn/change_stream.hpp`, `src/txn/change_stream.cpp`) delivers committed `0x01` table row mutations (`ChangeOp::PUT`, `ChangeOp::DELETE`, and `ChangeOp::TRUNCATE`) to downstream consumers (such as the columnar replica sync worker; see [Columnar Engine](columnar-engine.md)).

- **Zero-Overhead Disabled Fast Path**: `HasAnySubscriber()` is a single acquire atomic load (`active_subscribers`). When `0`, `TxnManager` allocates zero `ChangeEvent`s and takes zero `ChangeStream` locks. `IsTableSubscribed(table_id)` checks `all_table_subscribers` and a 64-bit bloom mask (`1ULL << (table_id & 63)`).
- **Dekker Gap-Free Subscription Attachment**: `Subscribe(table_ids)` updates the subscriber registry, rebuilds masks (`release`), increments `subscription_epoch` (`seq_cst`), and then samples `VisibleTs()` (`seq_cst`). Symmetrically, `TxnManager` samples `stage1_sub_epoch = SubscriptionEpoch()` (`seq_cst`) before Stage 1 capture, and in Stage 3 (after `watermark_->Complete()`'s `seq_cst` store) checks whether `batch_has_uncaptured_table_writes && SubscriptionEpoch() != stage1_sub_epoch`. If a new subscriber attached mid-commit, Stage 3 emits `PublishOversized()` so the subscriber cleanly receives `RESYNC_REQUIRED` instead of a silent delta gap.
- **Bounded Ring Buffer & `RESYNC_REQUIRED`**: `Publish(ChangeBatch)` assigns a monotonic `seq_no` and appends to a `std::deque<ChangeBatch>` bounded by `max_ring_bytes` (default `64 MiB`) and `max_ring_batches` (default `65536`). Evicting oldest batches advances `evicted_through_seq_no`. Any single commit whose captured payload exceeds `max_ring_bytes` degrades to `PublishOversized()`, clearing the ring and advancing `evicted_through_seq_no`. When `Poll()` sees `sub->next_seq_no_ <= evicted_through_seq_no`, it returns `ChangePollStatus::RESYNC_REQUIRED` with `latest_published_ts`.
- **Catch-Up Ordering Contract**: Consumers recovering from `RESYNC_REQUIRED` MUST call `ResetCursorToLatest(sub)` **before** scanning RocksDB UDT `cf_data` up to the returned `VisibleTs()` ceiling, then apply subsequent `Poll()` batches idempotently.

---

## 6. Striped 64-Shard `LockManager` (Row Locks & 6-Mode MDL)

`LockManager` (`src/txn/lock_mode.hpp`, `src/txn/lock_manager.hpp`, `src/txn/lock_manager.cpp`) unifies pessimistic row locks (`TUPLE`, keys `0x01`/`0x02`) and PostgreSQL-compatible Metadata Locks (`RELATION` / `OBJECT`, leading-NUL keys `"\x00mdl:tbl:..."`, `"\x00mdl:idx:..."`, `"\x00mdl:seq:..."`, `"\x00mdl:typ:..."`, `"\x00mdl:stx:..."`, `"\x00mdl:sch:..."`) plus internal table data-lock intents (`"\x00row:tbl:" + 4B BE table_id`).

### 6.1 PostgreSQL 6-Mode Conflict Matrix & Lattice Join

Each holder stores a 1-byte mode bitmask (`HolderInfo::mode_mask`, matching PostgreSQL `PROCLOCK.holdMask`), preserving multi-mode re-entrancy and savepoint downgrades without losing previously held modes. `TUPLE` row locks use aliases `SHARE = ACCESS_SHARE` and `EXCLUSIVE = ACCESS_EXCLUSIVE`.

| Mode (Bit) | Typical Callers | Conflicts With | Dominated By (`LockDominatedByMask`) |
|---|---|---|---|
| `ACCESS_SHARE` (1) | `SELECT`, `TUPLE SHARE` | `{6}` | `{1, 2, 3, 4, 5, 6}` |
| `ROW_EXCLUSIVE` (2) | `INSERT`/`UPDATE`/`DELETE`, FK child | `{4, 5, 6}` | `{2, 3, 5, 6}` |
| `SHARE_UPDATE_EXCLUSIVE` (3) | `ANALYZE`, `AUTO-ANALYZE`, `CREATE/DROP STATISTICS` | `{3, 4, 5, 6}` | `{3, 5, 6}` |
| `SHARE_LOCK` (4) | Self-compatible read-only schema lock, escalated `SHARE` data lock | `{2, 3, 5, 6}` | `{4, 5, 6}` |
| `SHARE_ROW_EXCLUSIVE` (5) | `CREATE INDEX`, FK parent DDL | `{2, 3, 4, 5, 6}` | `{5, 6}` |
| `ACCESS_EXCLUSIVE` (6) | `ALTER`/`DROP`/`TRUNCATE TABLE`, `TUPLE EXCLUSIVE`, escalated write data lock | `{1, 2, 3, 4, 5, 6}` | `{6}` |

Because `(ROW_EXCLUSIVE, SHARE_LOCK)` and `(SHARE_UPDATE_EXCLUSIVE, SHARE_LOCK)` are incomparable in the PostgreSQL lock lattice, `MergeLockMode(a, b)` promotes both pairs to their exact least upper bound `SHARE_ROW_EXCLUSIVE` (all other pairs return `std::max(a, b)`).

### 6.2 Sharding, `FastPathStrongRelationLocks` & 3-Level Lock DAG

`LockManager::State` shards lock tracking across:
- `wfg_mu` (**L0**): Cold-path mutex protecting the Wait-For Graph `wait_for`, touched **only** during blocking contention, contended WFG refreshes, and `HasWaiterForHolder()`.
- `txn_shards[0..63]` (**L1**, `alignas(64)`): Per-transaction state (`held_locks`, `fp_slots_[16]`, `row_locks_by_table`, `undo_log`, `stmt_undo_mark`, `savepoint_undo_marks`) plus shard-local lock-acquisition telemetry counters (eliminating global atomic false sharing across cores), indexed by `(txn_id ^ (txn_id >> 6)) & 63`.
- `key_shards[0..63]` (**L2**, `alignas(64)`): Per-key `LockBucket` tables and shard-local `std::condition_variable`, indexed by `HashBytes64(key) & 63`.

**Strict 3-Level Lock DAG (Zero Cycles)**:
`wfg_mu (L0) -> txn_shards[0..63].mu (L1, ascending) -> key_shards[0..63].mu (L2, ascending)`

**PostgreSQL-Style `FastPathStrongRelationLocks`**:
- `strong_lock_counts_` is an array of `kStrongLockBuckets = 1024` `std::atomic<uint32_t>` counters indexed by `HashBytes64(key) & 1023`.
- Each transaction owns `kFastPathSlots = 16` inline `FastPathSlot`s inside `TxnLockState`.
- Weak `RELATION` and `OBJECT` metadata locks (`ACCESS_SHARE`, `ROW_EXCLUSIVE`) plus internal `"\x00row:tbl:"` data-lock intents check `strong_lock_counts_[bucket] == 0` under `TxnShard::mu` (L1) only—recording the lock in `fp_slots_` with **zero `KeyShard::mu` (L2) contention**.
- Strong `RELATION` and `OBJECT` lockers (`SHARE_LOCK`, `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE`) arm a `ScopedStrongBucketGuard` (`fetch_add(1, seq_cst)` on `strong_lock_counts_[bucket]`) and execute `TransferFastPathLocksForKey()`—sweeping `txn_shards[0..63]` in ascending L1 order to move matching fast-path slots into `key_shards[ks]` (L2)—before entering normal conflict checking. Strong bucket decrements are deferred via `ApplyStrongBucketDecrements()` strictly after releasing L2 and L1.

### 6.3 Conflict-Aware Fairness, Deadlock DFS, `NOWAIT` & `SKIP LOCKED`

`CanGrantLocked()` enforces three rules in order:
1. **Re-Entrancy**: Immediate grant if `(holder.mode_mask & LockDominatedByMask(mode)) != 0`.
2. **Existing-Holder Upgrade Priority**: If `txn_id` already holds any mode on the bucket and no *other* holder conflicts with `mode`, grant immediately ahead of queued non-holder waiters to prevent false upgrade self-deadlocks.
3. **Conflict-Aware Fairness**: Fresh requesters queue behind an earlier waiter **only** if that waiter's `requested_mode` conflicts with `mode`. A queued `SHARE_ROW_EXCLUSIVE` (`CREATE INDEX`) or `SHARE_UPDATE_EXCLUSIVE` (`ANALYZE`) never stalls incoming `ACCESS_SHARE` (`SELECT`) readers, while a queued `ACCESS_EXCLUSIVE` (`ALTER/DROP TABLE`) prevents reader starvation.

Wait policies (`LockWaitPolicy`):
- **`NOWAIT`**: Fails immediately on contention with SQLSTATE `55P03` (`LOCK_NOT_AVAILABLE`).
- **`SKIP_LOCKED`**: Returns `LockAcquireOutcome::SKIPPED` immediately on contention without modifying locks or waiting.
- **`BLOCK`**: Computes `direct_blockers` (all conflicting holders plus, for non-upgrades, earlier conflicting waiters) and runs iterative DFS `HasCycleLocked()` over `state.wait_for` under `wfg_mu`. Any cross-layer `RowLock <-> MDL` cycle immediately rejects the arriving waiter with SQLSTATE `40P01` (`DEADLOCK_DETECTED`). Otherwise the waiter sleeps on its target `KeyShard::cv` with `ScopedWaitCancelCallback` registered strictly outside all `LockManager` mutexes, honoring `lock_timeout_ms` (`55P03`), `statement_timeout` (`57014`), and admin termination (`57P01`).

### 6.4 Non-Blocking Row-to-Table Lock Escalation & Non-Destructive Undo

To bound lock-table memory during bulk `UPDATE`/`DELETE`/`SELECT ... FOR UPDATE` scans:
- Every `TUPLE` lock on `table_id != 0` pairs with an internal table data-lock intent (`ACCESS_SHARE` or `ROW_EXCLUSIVE`) on `EncodeTableDataLockKey(table_id)` (`"\x00row:tbl:" + 4B BE table_id`), recorded via the fast path once per `(txn, table)`.
- When `TableRowLockInfo::count` reaches `row_lock_escalation_threshold` (default `5000`, range `[0, 10'000'000]`, `0` disables), `TryEscalateTableDataLock()` runs outside all locks:
  1. Arms `ScopedStrongBucketGuard` and runs `TransferFastPathLocksForKey()` (`L1 asc -> L2`).
  2. Locks `TxnShard` (L1) -> `KeyShard[tbl_ks]` (L2) and checks `CanGrantLocked()` for `ACCESS_EXCLUSIVE` (if `ROW_EXCLUSIVE` intent is present) or `SHARE_LOCK` (read-only intent).
  3. **If contended**: Skips with **zero waiting and zero deadlock risk**, increments `row_lock_escalation_skips`, and backs off `next_retry_at = count + threshold`.
  4. **If uncontended**: Grants the table data lock, marks all superseded `TUPLE` entries in `txn.undo_log` as `skipped = true` **in-place** (non-destructive undo—preserving all `stmt_undo_mark`, `savepoint_undo_marks`, and `CaptureUndoMark()` offsets), tracks `stmt_escalation_base_mark` so partial `RollbackToUndoMark()` preserves the lock while full statement rollback releases it cleanly (unless `retain_escalated_for_txn` is set by prior committed statements or active savepoints), and releases all individual `TUPLE` locks in ascending `KeyShard` order.

---

## 7. Table-Sharded `SsiManager` (Serializable Snapshot Isolation)

`SsiManager` (`src/txn/ssi_manager.hpp`, `src/txn/ssi_manager.cpp`) implements PostgreSQL-style Serializable Snapshot Isolation (Cahill et al. / Ports & Grittner) detecting dangerous rw-antidependency structures (`T1 --rw--> T2 --rw--> T3`) and raising SQLSTATE `40001` (`SERIALIZATION_FAILURE`).

### 7.1 Sharded Concurrency, Escalation & Lock Hierarchy

- **`graph_mu` (`std::shared_mutex`, SSI-L0)**: Concurrent `SERIALIZABLE` readers (`OnReadPoint`, batched `MultiGet` `OnReadPoints`, `OnReadRange`) run under `shared_lock(graph_mu)`, promoting to `unique_lock(graph_mu)` only when a concurrent committed write matches and requires recording an `rw`-edge.
- **64 `TableSsiShard`s (`table_shards[table_id & 63]`, SSI-L1)**: Each shard holds:
  - `readers_by_table[table_id][txn_id]` (`TablePredLocks`: `table_lock`, `point_keys`, `ranges`).
  - `writers_by_table[table_id]` (`std::deque<CommittedTableWrite>` ordered by `commit_ts` for range/table probes).
  - `writers_by_key_by_table[table_id][key]` (`O(1)` point-read secondary index for non-escalated writers).
  - `table_lock_writers_by_table[table_id]` (compact index for escalated bulk writers).
  - `dropped_by_table[table_id]` (dropped/truncated tables treated as whole-table writes).
- **256-Lock Escalation Caps**:
  - **Predicate lock escalation**: Per-table `SIRead` locks escalate to `table_lock = true` at `kDefaultMaxPredLocksPerTable = 256` (full-table prefix scans register `table_lock = true` directly in `O(1)`).
  - **Write-set escalation**: Committed RW write sets escalate per table to `table_write_lock = true` at `kDefaultMaxWriteLocksPerTable = 256` (both early in `TxnManager` Stage 1 and in `SsiManager::BuildWriteSets()`), bounding retained SSI RAM to `O(1)` per `(txn, table)` even when a long OLAP scan pins pruning.
- **Lock Hierarchy**:
  `LockManager MDL -> Catalog::cache_mu_ -> [TxnManager Active Leader Role] -> SsiManager::graph_mu (SSI-L0) -> TableSsiShard[0..63].mu (SSI-L1, sorted dedup asc) -> SsiTxn::touched_tables_mu (SSI-L2 leaf) / ActiveTxnRegistry::Shard::mu (leaf)`

### 7.2 Dangerous-Structure Detection & Same-Batch Validation

`ValidateCommit()` is strictly pure on `40001` failure and accounts for earlier accepted siblings in `committing_txn_ids`:
- **Step 0 (Pending Doom)**: Rejects if `txn.doomed` or targeted by any `committing` peer's `pending_txns_to_doom`.
- **Step 1 (Incoming `rw` Discovery)**: Probes only `TableSsiShard::readers_by_table[tid]` for modified/dropped/truncated tables (`r.read_ts < candidate_commit_ts`), skipping `safe_snapshot_exempt` and `ro_safe` readers.
- **Step 2 (Pattern A: `T1 --rw--> T --rw--> T3`)**: Rejects if `T` has a committed/committing `out_conflict` (`effective_min_out_ts`) and any incoming RW conflict (or read-only `T1` with `T1.read_ts >= effective_min_out_ts`).
- **Step 3 (Pattern B: `T --rw--> T2 --rw--> T3`)**: Rejects if any committed/committing `out_conflict` `T2` already has an outgoing committed/committing conflict (checked immediately on read matches, on `OnReadOnlyCommit` including the `committing_txn_ids` Fekete window, and on RW `ValidateCommit`).
- **Step 4 (Pattern C: `T1 --rw--> T2 --rw--> T`)**: For newly discovered incoming conflicts from already committed/committing `T2`, rejects if `T1` is committed/committing RW, or records active RW `T1` in `prepared->txns_to_doom` (applied atomically in `FinalizeCommitBatch()`).

### 7.3 `RO_SAFE` Optimization, Lazy Min-Heap Pruning & Zero-Polling `DEFERRABLE`

- **`RO_SAFE` Dynamic Promotion (`InitializeReadOnlySafetyLocked` / `PromoteReadOnlySafeLocked`)**:
  - A `SERIALIZABLE READ ONLY` transaction `R` can suffer a Fekete read-only anomaly only from an overlapping RW transaction `W` that acquires an `out_conflict` to a transaction committed `<= R.read_ts`. Any RW transaction starting *after* `R` has `read_ts >= R.read_ts` and can never create such an edge.
  - At registration, if no already-committed RW transaction `C` has `C.commit_ts > R.read_ts && C.min_committed_out_ts <= R.read_ts`, `R` registers on every currently active RW transaction's `ro_dependents` set.
  - Immediately if no RW transactions are active—or dynamically once all tracked RW peers finish harmlessly (abort, commit read-only, switch to `READ ONLY`, or commit with `min_committed_out_ts > R.read_ts`)—`R` is promoted to `RO_SAFE`: all its `SIRead` predicate locks and `out_conflicts` are shed, `R.read_ts` is unpinned from `active_read_ts_counts`, and future reads incur zero SSI overhead.
- **O(1) Lazy Min-Heap Pruning (`CleanupCommittedLocked`)**:
  - Tracks `active_read_ts_counts` (`std::map<uint64_t, uint32_t>`) and `deferrable_waiter_read_ts_counts` to compute `prune_floor = min(min_active_read_ts, min_deferrable_wait_ts)` in `O(1)`.
  - Pops obsolete committed transactions from `cleanup_min_heap` (`(finished_at_global_ts, txn_id)`) whenever `top.finished_ts <= prune_floor` (deferring any `txn_id` pinned in `deferrable_wait_pinned_txns`), exiting in `O(1)` when nothing is reclaimable.
- **Zero-Polling `SERIALIZABLE READ ONLY DEFERRABLE` (`AcquireSafeSnapshot`)**:
  - Invoked strictly **before** acquiring statement MDL (`TxnStatementScope`) so waiting never holds MDL locks or deadlocks against concurrent RW DDL.
  - Samples and pins `candidate_s`, collects currently active RW transactions into `wait_set`, pins `candidate_s` and `wait_set` via RAII `DeferrableIterationPinGuard`, and sleeps on `std::condition_variable_any` (`ScopedWaitEvent("IPC", "SafeSnapshot")` + `ScopedBlockingWait`) with `ScopedWaitCancelCallback` registered outside `graph_mu` (honoring `statement_timeout` `57014` and `ADMIN_SHUTDOWN` `57P01`).
  - Once all `wait_set` transactions complete, retries if any committed RW `W` in `wait_set` has `W.min_committed_out_ts <= candidate_s`; otherwise erases `txn_id` from `SsiManager` and marks `txn->safe_snapshot_exempt_ = true` for lock-free, anomaly-free execution.

---

## 8. Background `MvccGc` & Crash-Recovery Guarantees

### 8.1 Two-Mode Smart MVCC GC & Columnar Lag Clamp

`MvccGc` (`src/txn/mvcc_gc.hpp`, `src/txn/mvcc_gc.cpp`) and `Database::RunVacuumBody()` (`src/server/database.cpp`) coordinate version reclamation across `cf_data`, `cf_index`, and `cf_meta` via RocksDB's MANIFEST-persisted `full_history_ts_low`:

1. **Compute `safe_gc_ts` with Columnar Replica Clamp**:
   - Starts from `oldest_active_read_ts = txn_manager_->OldestActiveReadTs()`.
   - Queries `min_applied = columnar_manager_->MinDurableAppliedTs()`. To preserve Zero-WAL incremental columnar replay on restart (`applied_ts + 1 >= full_history_ts_low`), clamps `safe_gc_ts` down to `max(min_applied, min_allowed_gc_ts)` where `min_allowed_gc_ts = oldest_active_read_ts - kColumnarGcLagGuardTs` (`kColumnarGcLagGuardTs = 100'000`) prevents a paused/lagging replica from pinning RocksDB GC indefinitely. Also caps the post-idle-bump watermark at `max_columnar_gc_ts_low = max(min_applied + 1, min_allowed_gc_ts)`.
2. **Catalog Snapshot History & Deferred Drops**:
   - Calls `catalog_->PruneSnapshotHistory(oldest_active_read_ts)`.
   - Smart HTAP background gate: if `trigger == "background"` and neither `safe_gc_ts > last_gc_safe_ts_` nor `ddl_delete_gen` / reclaimable deferred drops changed, skips with zero RocksDB I/O.
   - Calls `catalog_->ReclaimDeferredDrops(oldest_active_read_ts)` to emit `DeleteRange` tombstones for dropped tables/indexes/truncated storage generations and remove retired columnar replica directories.
3. **Idle `+1` Bump & Two-Mode Compaction**:
   - Calls `txn_manager_->TryAdvanceIdleWatermarkForGc(safe_gc_ts, /*force_bump=*/!reclaim.ranges.empty())` (clamped by `max_columnar_gc_ts_low`) so RocksDB's strict-`<` `full_history_ts_low` boundary reclaims tombstones at `safe_gc_ts` immediately on an idle database.
   - **`"background"` mode**: Calls `MvccGc::AdvanceWatermark()` (`AdvanceFullHistoryTsLow` only—letting organic rate-limited RocksDB compactions prune live tables) and runs non-exclusive targeted `engine_->CompactKeyRanges(reclaim.ranges, cancel_flag)` **only** for newly reclaimed deferred-drop ranges.
   - **`"vacuum"` mode (explicit SQL `VACUUM`)**: Synchronously flushes and compacts eligible columnar replicas, advances `full_history_ts_low`, and runs non-exclusive `engine_->CompactData()` across all UDT column families.

### 8.2 `SIGKILL` Crash-Recovery Guarantees

| Failure Point | On-Disk State After `SIGKILL` | Recovery Behavior on Reopen |
|---|---|---|
| Before `WriteBatch` | Zero bytes in RocksDB WAL | Uncommitted transaction discarded cleanly |
| Mid-Stage 2 (`sync_wal=true`, before `SyncWAL` returns) | Either complete atomic `WriteBatch` replayed from WAL (if kernel flushed) or absent; client received no commit ack | `meta:last_commit_ts` matches exact WAL replay boundary; all-or-nothing atomicity preserved |
| Mid-chunked large DML/DDL commit (after chunks `0..k-1`, before final chunk) | Intermediate chunks at `commit_ts` + `cf_sys["pending_large_txn:<commit_ts>:0..k-1"]` present; `meta:last_commit_ts < commit_ts` | `RecoverPendingLargeTxns()` scans manifests with `pending_ts > recovered_ts` and restores every key to `pending_ts - 1` at `restore_ts` idempotently |
| Crash during `RollbackPendingLargeTxn` | Partial restore chunks written; `pending_large_txn:*` manifests still intact | Next restart re-runs `RollbackPendingLargeTxn` idempotently until final `sync_wal=true` batch updates `meta:last_commit_ts` and deletes manifests |
| After idle GC watermark bump | `full_history_ts_low` persisted in RocksDB MANIFEST may exceed `meta:last_commit_ts` | `TxnManager` initializes `recovered_ts = max(meta:last_commit_ts, engine->FullHistoryTsLow())` so post-restart readers always satisfy `read_ts >= full_history_ts_low` |
