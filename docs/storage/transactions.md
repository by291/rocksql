# MVCC Transaction Engine

RockSQL provides full ACID multi-version concurrency control (MVCC) over RocksDB's native User-Defined Timestamps (UDT), combining optimistic First-Committer-Wins (FCW) validation, a 3-stage pipelined Group Commit engine, bounded-RAM chunked pre-write for arbitrarily large transactions, an asynchronous post-commit `ChangeStream`, smart MVCC garbage collection, and idempotent `SIGKILL` crash recovery.

Related documentation:
- [System Architecture Overview](../architecture/overview.md)
- [RocksDB Row Store](./row-store.md)
- [Concurrency Control](./concurrency-control.md)
- [Transactional Catalog](./catalog.md)
- [Declarative Partitioning & Automated Lifecycle](./partitioning.md)
- [Low-Latency Non-MVCC KV Engine (`cf_kv`)](./kv-engine.md)
- [Unified Sidecar Framework](../architecture/sidecar-framework.md)
- [Hierarchical Memory Governance](../runtime/memory-governance.md)
- [Time-Series & Continuous Aggregates](../query/timeseries-cagg.md)

---

## 1. MVCC Timestamp Model & Visibility Watermarks

Every committed row (`cf_data`, `0x01`), secondary/GIN index (`cf_index`, `0x02`), and catalog metadata (`cf_meta`, `0x03`) mutation carries an 8-byte little-endian RocksDB UDT `commit_ts` assigned monotonically by `TxnManager` (`src/txn/txn_manager.hpp`). Non-UDT **`cf_blob`** (`0x04`) TOAST records use immutable monotonic `blob_id`s with atomic `cf_sys["blob_gc:<retire_ts_BE><blob_key>"]` deferred deletion; non-UDT **`cf_kv`** bypasses `TxnManager`, MVCC version chains, and `TxnWriteBuffer` completely (see [Low-Latency Non-MVCC KV Engine](./kv-engine.md)). The system column family `cf_sys` persists the durable high-water mark at `meta:last_commit_ts` (8-byte big-endian) inside the same atomic `rocksdb::WriteBatch` as the transaction's mutations.

### 1.1 `CommitWatermarkTracker` (Contiguous Gap-Free Visibility)

To allow pipelined commit stages to allocate contiguous timestamp spans upfront without exposing uncommitted or out-of-order commits to concurrent readers, `CommitWatermarkTracker` (`src/txn/commit_watermark_tracker.{hpp,cpp}`) decouples two watermarks:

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

```text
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
| `SERIALIZABLE` | Pinned once at `Begin()` (or at safe snapshot for `READ ONLY DEFERRABLE`) | Same as `REPEATABLE READ` + `SsiManager` SIRead locks & rw-antidependency validation (`40001`) | Full serializability (prevents write skew and Fekete read-only anomalies; see [Concurrency Control](./concurrency-control.md)) |

### 2.1 `READ COMMITTED` MDL Freshness Loop & GC Pinning

In `TxnStatementScope::BeginForStatement` (`src/server/txn_statement_scope.cpp`), statements inside an explicit `READ COMMITTED` transaction acquire Metadata Locks (MDL) strictly **before** calling `TxnManager::BeginStatement()`:
1. Capture the current `LockManager` undo mark (`stmt_mdl_undo_mark`).
2. Resolve MDL targets and `cached_stmt_mdl` dependencies against `LatestSnapshotWithRyow(active_txn)` (since `active_txn->read_ts_` still holds the prior statement's timestamp).
3. Acquire statement MDL (recording `verified_ddl_epoch`), mark `query_executed_`, and call `BeginStatement(active_txn)` to refresh `read_ts_ = watermark_->VisibleTs()`.
4. Check `catalog->ddl_epoch() == verified_ddl_epoch`. If concurrent DDL committed between MDL verification and `BeginStatement()` (e.g., a shadowing table created in `search_path`), roll back only this statement's MDL locks via `RollbackToUndoMark()`, invalidate `cached_stmt_mdl`, and retry up to `kMaxDdlRecheckRetries = 8` times before raising SQLSTATE `40001` (`SERIALIZATION_FAILURE`).

When `BeginStatement()` advances `txn->read_ts_`, it pins `ActiveTxnRegistry` to `min(new_read_ts, write_buffer_.MinWriteConflictTs())` so MVCC GC never reclaims versions needed to validate earlier statements' FCW `conflict_ts` floors at commit time.

For `REPEATABLE READ` and `SERIALIZABLE` transactions, MDL targets resolve against the transaction's pinned snapshot (`use_latest_committed = false`), and `MetadataLockPlanner` dual-locks renamed tables under both historical and current names.

### 2.2 Snapshot Reads, Halloween Immunity & Storage Generation Mapping

Every `Transaction` (`src/txn/txn.{hpp,cpp}`) serves snapshot reads as a two-way merge:
`(RocksDB @ read_ts_) MERGE write_buffer_.committed_`

- **Halloween Immunity**: Normal reads (`Get`, `MultiGet`, `ScanRange`, `ScanPrefix`) inspect **only** `committed_` and **never** the in-flight statement tier `stmt_`. An `UPDATE t SET k = k + 1` scans a stable pre-statement snapshot and cannot re-visit its own newly updated keys.
- **Statement-Inclusive Foreign-Key Reads**: End-of-statement FK verification uses `GetIncludingStatement()` and `ForEachPrefixIncludingLatest()` (`RocksDB @ VisibleTs() <- committed_ <- stmt_`) to detect both same-statement self-referencing rows and post-snapshot committed child rows in `O(1)` RAM.
- **Physical `storage_id` -> Logical `table_id` Mapping**: When touching a table that underwent `O(1)` `TRUNCATE TABLE` (`storage_id != table_id`), `Transaction::RecordStorageTableMapping()` lazily records the mapping under `storage_table_map_mu_` (gated by an acquire-loaded `has_storage_table_mappings_` fast-path atomic) so `SsiManager`, `TableWriteTsTracker`, `AUTO-ANALYZE`, and `ChangeStream` always key by logical `table_id`.
- **Adopted Auto-Partition RYOW Overlay (`adopted_partition_epoch`)**: When `PartitionLifecycleManager::EnsureAutoPartitionForRow()` autonomously creates and commits a missing `RANGE` child partition on behalf of a `REPEATABLE READ` / `SERIALIZABLE` transaction, `Transaction::RecordAdoptedAutoPartition()` increments `adopted_partition_epoch_` so `CatalogStore::GetOrBuildRyowSnapshot()` overlays the newly adopted child partition without exposing unrelated concurrent DDL (see [Declarative Partitioning](./partitioning.md#23-adopted_partition_epoch-ryow-overlay)).
- **Forward-Only Monotonic `Seek()` Stack (Inline `GIN` & 2-Phase PK Swap)**: `TxnIterator::Seek(target_key)` forwards monotonically through `TxnWriteBuffer::Iterator::Seek` → `SpillMergeCursor::Seek` → `SortedSpillFile::RunCursor::Seek` (and underlying RocksDB `StorageIterator::Seek`) inside `[start_key, end_key)` while preserving `SIRead` range-lock coverage — powering zero-buffering Zig-Zag `AND` intersections for inline `GIN` indexes (see [Document Database Stack](../indexes/document-jsonb-gin.md)) and `PendingWriteKind`-aware 2-phase PK swap safety across `UPDATE` and cross-partition migrations.

---

## 3. `TxnWriteBuffer`: Tiers, Spilling & Savepoint Undo

`TxnWriteBuffer` (`src/txn/txn_write_buffer.{hpp,cpp}`) manages all uncommitted mutations (`0x01` row data, `0x02` secondary index, and `0x03` catalog metadata) with bounded resident memory.

```text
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
- **Savepoint Shadowing & Reclamation**: `Savepoint(name)` pushes a frame onto `savepoints_` (and synchronized watermarks onto `TxnDdlJournal`, `TxnCaggDirtyTracker`, `LockManager`, and pending `NOTIFY` queues); duplicate names shadow outer savepoints per PostgreSQL rules. `RollbackToSavepoint(name)` unwinds `undo_mem_` / `undo_spill_` LIFO, writes `CommittedEntryKind::ERASED` tombstones in `committed_mem_` whenever an unwound key had no pre-savepoint entry but may exist in `committed_spill_`, keeps the target savepoint active, and discards inner savepoints. `ReleaseSavepoint(name)` drops savepoint frames without undoing writes and immediately frees `undo_mem_` and unlinks `undo_spill_` when depth reaches `0`. Unknown savepoint names raise SQLSTATE `3B001` (`INVALID_SAVEPOINT_SPECIFICATION`).

### 3.1 `COLD_DELETE` Tombstone Algebra, TOAST Fast Path, `PaxSegmentLedger` & `TxnCaggDirtyTracker`

- **Single-Owner TOAST (`0x04`) Lifecycle**: In `StageAndValidateTxnWrites()` (`src/txn/txn_commit_pipeline.cpp`), `0x04` `cf_blob` mutations bypass FCW, `SsiManager` (`DecodeKeyTableId` returns `0`), `TableWriteTsTracker`, `AUTO-ANALYZE` row counts, and `ChangeStream`, because every `blob_id` is globally unique and serialized by its owning `0x01` row's lock and FCW/SSI checks. Non-delete `0x04` byte sizes still accumulate into `TableCommitStatsDelta::written_bytes` so `APPEND_ONLY` byte-threshold flushes fire accurately on wide TOASTed rows. Deletes emit `cf_sys["blob_gc:<retire_ts_BE><blob_key>"]` atomically via `StorageWriteBatch::DeleteUdt()`.
- **`COLD_DELETE` / `COLD_DELETE_NEW` Tombstone Algebra** (`src/txn/txn_write_buffer.hpp`): Deleting a row stored in an immutable `TIERED` `COLD` `.pax` segment writes the 2-byte `{0x00, 0x00}` `RowCodec::kColdPatchTombstoneBytes` payload into `S_patch` (`cf_data`) with zero extra bytes in `WriteEntry`:
  - `WriteIntent::COLD_DELETE` (`2`): masks a pre-existing live row (from cold `.pax` or committed `S_patch`) and accounts `net_row_delta = -1` even when `latest_was_live == false` in `S_patch`.
  - `WriteIntent::COLD_DELETE_NEW` (`3`): masks a key inserted earlier in this same transaction (persisting `{0x00, 0x00}` so no underlying tombstone is resurrected) with exact **`net_row_delta = 0`**.
  - Intra-transaction `MergeStatementEntry()` rules: `INSERT + COLD_DELETE -> COLD_DELETE_NEW`, `UPDATE + COLD_DELETE -> COLD_DELETE`, `COLD_DELETE_NEW + INSERT -> INSERT`.
- **`PaxSegmentLedger` Across All 3 Commit Paths** (`src/txn/txn_pax_write_buffer.hpp`, `src/catalog/pax_segment_ledger.{hpp,cpp}`): `ExecuteDmlGroupBatch`, `ExecuteLargeTxnChunkedCommit`, and `ExecuteBarrierDdlCommit` all invoke `PaxSegmentLedger::StageOpsIntoBatch()` inside the active WAL batch (canceling intra-batch `REGISTER_SEGMENT` + `RETIRE_SEGMENT` pairs and rejecting double-retirement with `40001`), escalate touched tables in `SERIALIZABLE` SSI, record `pax_direct_rows`, and call `PublishCommittedOps()` strictly after WAL write/sync succeeds and strictly before `watermark_->Complete()`.
- **`TxnCaggDirtyTracker`** (`src/txn/txn_cagg_dirty_tracker.hpp`): Savepoint-aware 2-tier buffer (`stmt_entries_` → `committed_entries_`) capturing touched source timestamps `[min_ts, max_ts]` (or `full_resync` on `TRUNCATE`). Across all 3 commit paths, `BuildMergedEntries()` coalesces entries into at most one `cf_sys["cagg_dirty:<cagg_id:4B BE>:<commit_ts:8B BE>"]` marker staged under the transaction's `WriteBatch` savepoint strictly **before** SSI validation so conflicts roll back dirty markers automatically.

---

## 4. Commit Pipeline: 3-Stage Group Commit & Bounded-RAM Large Commits

`TxnManager::Commit()` (`src/txn/txn_manager.cpp`) classifies every non-empty committing transaction into one of four paths:

1. **Read-Only / Net-Empty Fast Path** (`write_buffer_.Empty() && !has_ddl`): Skips the commit queue, timestamp allocation, and WAL write; runs `SsiManager::OnReadOnlyCommit()`, releases locks, dispatches any queued `NOTIFY` payloads (if applicable), and unregisters the transaction.
2. **Coalesced DML Group Commit** (`!has_ddl && !HasSpilledData() && EstimatedWriteBytes() <= commit_chunk_bytes`): Joins the 3-stage Leader-Follower pipeline.
3. **Solo Large / Spilled DML Commit** (`!has_ddl && (HasSpilledData() || EstimatedWriteBytes() > commit_chunk_bytes)`): Marked `force_solo = true`; never coalesced with sibling DML transactions. When `EstimatedWriteBytes() > commit_chunk_bytes`, runs `ExecuteLargeTxnChunkedCommit()`.
4. **Solo Barrier DDL Commit** (`has_ddl = HasMetaWrites() || !ddl_journal_.Empty()`): Marked `is_barrier = true`; runs `ExecuteBarrierDdlCommit()` on the calling thread, draining all in-flight Stage 2/3 batches first and switching to chunked streaming automatically when `EstimatedWriteBytes() > commit_chunk_bytes`.

### 4.1 3-Stage Pipelined Group Commit Architecture

Stack-allocated `CommitRequest` nodes enqueue onto `commit_queue_` (zero heap allocations on the hot path). If `!active_leader_`, the caller immediately becomes the Stage 1 Leader with zero thread hops; otherwise it sleeps as a Follower under `ScopedWaitEvent("WAL", "GroupCommit")` and `ScopedBlockingWait`. To prevent stack use-after-free, `NotifyFollowerLocked()` and `ReleaseOrHandoffLeader()` always hold `req->mu` across `req->cv.notify_one()`.

```text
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
  - Leader invokes PostCommitMutationCallback (AUTO-ANALYZE + SidecarCoordinator::WakeAllSync)
```

#### Stage-2 5-Step Protocol & Cross-Platform EMA Adaptive Coalescing

- **Lock-Free Fast Path & Exact 5-Step Check Order Under `wal_sync_mu_`**: Stage 2 first checks `synced_ts_.load(acquire) >= max_ts` lock-free (`stat_coalesced_wal_syncs_`). Otherwise it locks `wal_sync_mu_` and evaluates five checks in order:
  1. `synced_ts_.load(acquire) >= max_ts` -> coalesced piggyback.
  2. `wal_sync_failed_` -> inherit `sync_status = wal_sync_fail_status_` (critical for out-of-order Stage-2 failure safety so an earlier batch never publishes unsynced writes).
  3. `wal_sync_poisoned_fast_.load(acquire)` -> already poisoned.
  4. `wal_sync_in_progress_` -> unlock `wal_sync_mu_`, enter `ScopedWaitEvent("WAL", "WalSyncWait")` + `ScopedBlockingWait`, wait on `wal_sync_cv_`, re-evaluate.
  5. Claim `wal_sync_in_progress_ = true`, compute optional `stage2_grace_us`, **unlock `wal_sync_mu_`** before entering `ScopedWaitEvent("WAL", "WalSync")` + `ScopedBlockingWait` and calling `engine_->SyncWAL()`. Relock `wal_sync_mu_` to advance `synced_ts_`, update EWMA `ema_wal_sync_us_ = (3 * ema + elapsed) / 4` (or latch error), and `notify_all()`.
- **EMA-Scaled Adaptive Coalescing** (active when `sync_wal == true && delay_us == 0 && max_batch_size >= 2 && !force_solo`):
  - Auto-disables (`0 µs`) on fast NVMe where `ema_wal_sync_us_ < 300 µs` (`kAdaptiveMinSyncUs = 300 µs`) or when `in_flight_dml_commits_` drops to 1 (`ScopedInFlightDmlGuard` ignores read-only `SELECT`s).
  - Scales `budget_us = min(ema_wal_sync_us_ / 16, 200 µs)`, publishes `target_wave = min(max(last_synced_wave_txns_, 2), max_batch_size)` for early Stage-1 sealing, and applies a straggler grace in Stage 2 only when `unsynced_txns < last_synced_wave_txns_`.
- **Fail-Stop WAL Durability Poisoning**: If `WriteBatch(sync=false)` fails in Stage 1, no bytes entered RocksDB's MemTable and `TxnManager` rolls back cleanly. If `SyncWAL()` fails in Stage 2, Stage 2 latches `wal_sync_failed_` and Stage 3 emits a `CRITICAL` log, sets `wal_sync_poisoned_ = true`, freezes `VisibleTs()` permanently (never calling `watermark_->Complete()` or `ChangeStream::Publish()`), cancels pending SSI commits, and rejects subsequent commits with the latched I/O error.

#### Conflict Validation Details (`StageAndValidateTxnWrites`)

- Keys stream in ascending order in 256-key chunks (`kValidationChunkSize = 256`), switching to `kOlapScanReadOptions` (`fill_cache = false`) when `write_count() >= 1000`.
- `MultiGetAtTimestamp(..., kMaxUdtTs)` checks prior committed **and** in-flight Stage 2 MemTable writes (while `in_batch_writes` covers earlier siblings in the same batch).
- `WriteIntent::INSERT` rejects any live latest version with SQLSTATE `23505` (`UNIQUE_VIOLATION`); an `INSERT` over a deletion tombstone succeeds.
- `WriteIntent::UPDATE_OR_DELETE` rejects `latest_ts > conflict_ts` with SQLSTATE `40001` (`SERIALIZATION_FAILURE`). For keys absent at `kMaxUdtTs`, batched `MultiGetAtTimestamp(..., conflict_ts)` catches rows deleted after the snapshot, and remaining keys skip in `O(1)` when `max(TableWriteTsTracker::MaxWriteTs(tid), in_flight_table_write_ts[tid]) <= conflict_ts` before probing `BatchHasPutInTimestampRange(..., conflict_ts + 1, base_ts)` to catch post-snapshot `INSERT -> DELETE` pairs.

### 4.2 Bounded-RAM Large-Transaction Chunked Pre-Write & Crash Rollback

When `txn_commit_chunk_bytes > 0` (default `16 MiB`, range `[64 KiB, 1 GiB]`) and `EstimatedWriteBytes() > txn_commit_chunk_bytes`, `ExecuteLargeTxnChunkedCommit()` and `ExecuteBarrierDdlCommit()` execute a 2-pass streaming commit while holding the Stage 1 Leader role exclusively (after draining all in-flight Stage 2/3 batches so `VisibleTs() == AllocatedTs() == base_ts`):

1. **Pass 1 (Validate-Only)**: Runs `StageAndValidateTxnWrites(..., batch = nullptr)` with zero monolithic `WriteBatch` allocation and early `O(1)`-RAM per-table SSI write escalation, then runs `SsiManager::ValidateCommit()`.
2. **Pass 2 (`CommitChunkedWriteStream`)**: Allocates `commit_ts = base_ts + 1` (keeping `VisibleTs() == base_ts` so concurrent readers never observe pre-written keys). Streams surviving `0x01`/`0x02` mutations in `txn_commit_chunk_bytes`-bounded chunks:
   - Each intermediate chunk `chunk_idx` writes its UDT puts/deletes together with an atomic `cf_sys["pending_large_txn:<20-digit commit_ts>:<10-digit chunk_idx>"]` binary key manifest (`[u32 count BE] ([u32 key_len BE][raw logical_key])*`) using `sync_wal = false`.
   - The **final chunk** atomically merges any remaining `0x01`/`0x02` keys, all DDL `cf_meta` (`0x03`) & DDL `cf_sys` writes, `cf_sys["meta:last_commit_ts"] = commit_ts`, and `DeleteSys` for every intermediate `pending_large_txn:<commit_ts>:*` manifest in one `WriteBatch(..., sync_wal_)`.

**Runtime Mid-Chunk Rollback & `SIGKILL` Recovery**:
- If chunk `0` fails before entering RocksDB, `RollbackOrSettle(commit_ts, 1)` unwinds cleanly with zero storage writes.
- If a later chunk fails at runtime, `TxnManager` allocates `restore_ts = commit_ts + 1`, streams every `pending_large_txn:<commit_ts>:*` manifest in 256-key `MultiGetAtTimestamp(..., pending_ts - 1)` batches, writes compensating `PutUdt(restore_ts, prev_val)` / `DeleteUdt(restore_ts)` chunks, atomically persists `meta:last_commit_ts = restore_ts` and deletes all manifests in the final `sync_wal = true` batch, and publishes `watermark_->CompleteContiguous(commit_ts, 1, 1)` so readers jump atomically from `base_ts` to `restore_ts`.
- On restart after `SIGKILL`, `TxnManager`'s constructor recovers `recovered_ts = max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())` and scans `cf_sys["pending_large_txn:*"]`: stale manifests (`pending_ts <= recovered_ts`) are deleted; partial uncommitted manifests (`pending_ts > recovered_ts`) roll back in ascending `pending_ts` order idempotently across repeated crashes.

---

## 5. Post-Commit `ChangeStream`

`ChangeStream` (`src/txn/change_stream.{hpp,cpp}`) delivers committed `0x01` table row mutations (`ChangeOp::PUT`, `ChangeOp::DELETE`, and `ChangeOp::TRUNCATE`) to all five sidecar engines (`ColumnarManager`, `VectorIndexManager`, `TextIndexManager`, `GraphIndexManager`, `SpatialIndexManager`):

- **Zero-Overhead Disabled Fast Path**: `HasAnySubscriber()` is a single acquire atomic load (`active_subscribers`). When `0`, `TxnManager` allocates zero `ChangeEvent`s and takes zero `ChangeStream` locks. `IsTableSubscribed(table_id)` checks `all_table_subscribers` and a 64-bit bloom mask (`1ULL << (table_id & 63)`).
- **Dekker Gap-Free Subscription Attachment**: `Subscribe(table_ids)` updates the subscriber registry, rebuilds masks (`release`), increments `subscription_epoch` (`seq_cst`), and then samples `VisibleTs()` (`seq_cst`). Symmetrically, `TxnManager` samples `stage1_sub_epoch = SubscriptionEpoch()` (`seq_cst`) before Stage 1 capture, and in Stage 3 (after `watermark_->Complete()`'s `seq_cst` store) checks whether `batch_has_uncaptured_table_writes && SubscriptionEpoch() != stage1_sub_epoch`. If a new subscriber attached mid-commit, Stage 3 emits `PublishOversized()` so the subscriber cleanly receives `RESYNC_REQUIRED` instead of a silent delta gap.
- **Bounded Ring Buffer & `RESYNC_REQUIRED`**: `Publish(ChangeBatch)` assigns a monotonic `seq_no` and appends to a `std::deque<ChangeBatch>` bounded by `max_ring_bytes` (default `64 MiB`) and `max_ring_batches` (default `65536`). Evicting oldest batches advances `evicted_through_seq_no`. Any single commit exceeding `max_ring_bytes` degrades to `PublishOversized()`. When `Poll()` sees `sub->next_seq_no_ <= evicted_through_seq_no`, it returns `ChangePollStatus::RESYNC_REQUIRED` with `latest_published_ts`.
- **Catch-Up Ordering Contract**: Consumers recovering from `RESYNC_REQUIRED` MUST call `ResetCursorToLatest(sub)` **before** scanning RocksDB UDT `cf_data` up to the returned `VisibleTs()` ceiling, then apply subsequent `Poll()` batches idempotently.

---

## 6. Background `MvccGc` & `SIGKILL` Crash-Recovery Guarantees

### 6.1 Two-Mode Smart MVCC GC & Sidecar Lag Clamp

`MvccGc` (`src/txn/mvcc_gc.{hpp,cpp}`) and `Database::RunVacuumBody()` (`src/server/database.cpp`) coordinate version reclamation across `cf_data`, `cf_index`, and `cf_meta` via RocksDB's MANIFEST-persisted `full_history_ts_low`:

1. **Compute `safe_gc_ts` with Unified Sidecar Clamp**:
   - Starts from `oldest_active_read_ts = txn_manager_->OldestActiveReadTs()`.
   - Queries `min_applied = sidecars_->MinDurableAppliedTs()` across all five registered sidecars (Columnar, HNSW Vector, BM25/Trigram Text, Graph CSR, and Spatial R-Tree) via `SidecarEngineRegistry::All()`. To preserve Zero-WAL incremental replay on restart (`applied_ts + 1 >= full_history_ts_low`), clamps `safe_gc_ts` down to `max(min_applied, min_allowed_gc_ts)` where `min_allowed_gc_ts = oldest_active_read_ts - kColumnarGcLagGuardTs` (`100'000`) prevents a paused/lagging sidecar from pinning RocksDB GC indefinitely.
2. **Catalog Snapshot History & Deferred Drops**:
   - Calls `catalog_->PruneSnapshotHistory(oldest_active_read_ts)`.
   - Smart HTAP background gate: if `trigger == "background"` and neither `safe_gc_ts > last_gc_safe_ts_` nor `ddl_delete_gen` / reclaimable deferred drops changed, skips with zero RocksDB I/O.
   - Calls `catalog_->ReclaimDeferredDrops(oldest_active_read_ts)` to emit `DeleteRange` tombstones for dropped tables/indexes/truncated storage generations (including `0x04` `cf_blob` ranges) and reclaim retired sidecar directories via `SidecarCoordinator`.
   - Calls `RocksEngine::ReclaimRetiredBlobs(safe_gc_ts)` to physically delete retired `cf_blob` entries with `retire_ts <= safe_gc_ts`, and `PaxSegmentLedger::ReclaimRetiredSegments()` to drop retired `.pax` segment ledger keys strictly before unlinking `.pax` files.
3. **Idle `+1` Bump & Two-Mode Compaction**:
   - Calls `txn_manager_->TryAdvanceIdleWatermarkForGc(safe_gc_ts, /*force_bump=*/!reclaim.ranges.empty())` (clamped by the sidecar lag bound) so RocksDB's strict-`<` `full_history_ts_low` boundary reclaims tombstones at `safe_gc_ts` immediately on an idle database.
   - **`"background"` mode**: Calls `MvccGc::AdvanceWatermark()` (`AdvanceFullHistoryTsLow` only—letting organic rate-limited RocksDB compactions prune live tables), runs targeted `engine_->CompactKeyRanges(reclaim.ranges, cancel_flag)` strictly over newly reclaimed deferred-drop ranges, and invokes `SidecarCoordinator::RunMaintenancePass("background", oldest_active_read_ts)`.
   - **`"vacuum"` mode (explicit SQL `VACUUM`)**: Synchronously flushes and compacts all eligible sidecars via `SidecarCoordinator::RunMaintenancePass("vacuum", oldest_active_read_ts)`, advances `full_history_ts_low`, and runs non-exclusive `engine_->CompactData()` across all UDT column families.

### 6.2 `SIGKILL` Crash-Recovery Guarantees

| Failure Point | On-Disk State After `SIGKILL` | Recovery Behavior on Reopen |
|---|---|---|
| Before `WriteBatch` | Zero bytes in RocksDB WAL | Uncommitted transaction discarded cleanly |
| Mid-Stage 2 (`sync_wal=true`, before `SyncWAL` returns) | Either complete atomic `WriteBatch` replayed from WAL (if kernel flushed) or absent; client received no commit ack | `meta:last_commit_ts` matches exact WAL replay boundary; all-or-nothing atomicity preserved |
| Mid-chunked large DML/DDL commit (after chunks `0..k-1`, before final chunk) | Intermediate chunks at `commit_ts` + `cf_sys["pending_large_txn:<commit_ts>:0..k-1"]` present; `meta:last_commit_ts < commit_ts` | `RecoverPendingLargeTxns()` scans manifests with `pending_ts > recovered_ts` and restores every key to `pending_ts - 1` at `restore_ts` idempotently |
| Crash during `RollbackPendingLargeTxn` | Partial restore chunks written; `pending_large_txn:*` manifests and `blob_gc:<pending_ts>:*` markers still intact | Next restart re-runs `RollbackPendingLargeTxn` idempotently (deleting orphan `0x04` blobs via `DeleteBlobImmediate` and keeping `blob_gc:` markers until final batch) until final `sync_wal=true` batch updates `meta:last_commit_ts` and deletes manifests |
| After idle GC watermark bump | `full_history_ts_low` persisted in RocksDB MANIFEST may exceed `meta:last_commit_ts` | `TxnManager` initializes `recovered_ts = max(meta:last_commit_ts, engine->FullHistoryTsLow())` so post-restart readers always satisfy `read_ts >= full_history_ts_low` |
