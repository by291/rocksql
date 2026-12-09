# Stage 8.4: Pipelined Commit Engine, Async `ChangeStream`, Large-Txn Streaming Pre-Write, O(1) `TRUNCATE`, Lock/SSI/Sequence Scalability & Real `SIGKILL` Crash-Recovery Suite

**Status:** Approved — Ready for Implementation  
**Date:** 2026-12-09  
**Roadmap Reference:** [Phase 8 HTAP Dual-Engine Roadmap](2026-12-08-phase8-htap-dual-engine-roadmap.md) (Stage 8.4)  
**Design Selection:** Approach `1A` (3-Stage Pipelined Group Commit + Coalesced `SyncWAL` + Async `ChangeStream`) + Approach `2A` (Streaming Chunked Pre-Write with `pending_large_txn` Idempotent Crash Rollback + PostgreSQL-Style `storage_id` Swap O(1) `TRUNCATE`) + Unified In-Place Upgrades for `LockManager`, `SsiManager`, `SequenceManager`, `CreateIndexInTxn`, and Real `SIGKILL` Crash-Recovery Harness.

---

## 1. Context, Codebase Audit & Guiding Principles

### 1.1 Existing Capabilities Retained & Upgraded In-Place

Codebase inspection confirmed several subsystems already exist and MUST be upgraded in-place rather than duplicated:

- **`SsiManager` (`src/txn/ssi_manager.{hpp,cpp}`)**: Already provides 64-shard `table_shards`, `max_pred_locks_per_table = 256`, `max_write_locks_per_table = 256`, inverted `readers_by_table` / `writers_by_table`, and $O(K\log N)$ `cleanup_min_heap`. Remaining gaps: `CleanupCommittedLocked()` globally halts all pruning whenever `active_deferrable_waiters > 0`, and non-deferrable `SERIALIZABLE READ ONLY` transactions have no `RO_SAFE` fast path to shed `SIRead` locks.
- **`LockManager` (`src/txn/lock_manager.{hpp,cpp}`)**: Already provides 64-shard `TxnShard` (L1) + 64-shard `KeyShard` (L2) + cold `wfg_mu` (L0) with full `RowLock <-> MDL` deadlock detection and savepoint undo. Remaining gaps: hot-table weak MDLs (`ACCESS_SHARE` / `ROW_EXCLUSIVE`) still contend on `KeyShard::mu`, and bulk DML row locks have no memory accounting or automatic row-to-table escalation.
- **`DeferredDropQueue` (`src/catalog/deferred_drop_queue.{hpp,cpp}`)**: Already persists `cf_sys["gc_drop:<id>"]` atomically alongside `cf_meta` commits and reclaims ranges via `DeleteRangeUdt` + targeted `CompactKeyRanges`.
- **`TxnWriteBuffer` (`src/txn/txn_write_buffer.{hpp,cpp}`)**: Already spills to `SpillEngine` via `SortedSpillFile`, and `Database::Open()` already sweeps stale `.spill` files via `CleanupStaleSpillFiles()`.

### 1.2 Guiding Principles

1. **Zero Parallel / Dual Components**: Every enhancement upgrades its single existing owner (`TxnManager`, `RocksEngine`, `LockManager`, `SsiManager`, `SequenceManager`, `CatalogStore`, `DdlExecutor`) in-place. No shadow commit engine, no parallel lock manager, no alternate read path.
2. **Strict Acyclic Layer DAG**: Preserve RockSQL's 14-library strictly acyclic CMake DAG (`0` SCCs; `src/storage/` has zero `txn/` or `catalog/` deps; `src/txn/` has zero `catalog/` deps).
3. **Strict Mutex Lock Hierarchies**: Every new lock/gate obeys documented total lock ordering with zero inversions.
4. **100% Crash Atomicity Under `SIGKILL`**: Every persistence change (`SyncWAL` pipelining, chunked large-txn pre-write, `storage_id` swap `TRUNCATE`, sequence lease renewal) preserves crash-safe ACID invariants verified by an automated real-subprocess `kill -9` test suite.
5. **Clean Codebase Naming**: Never place roadmap labels (`phase8`, `p8-4`, `Stage 8.4`, `wave*`) in C++ source comments, test names, `scripts/check_layer_deps.py`, or git commit subjects.

---

## 2. Subsystem 1: 3-Stage Pipelined Group Commit & Async `ChangeStream`

### 2.1 `RocksEngine` Storage Primitives (`src/storage/rocks_engine.{hpp,cpp}`)

Add two minimal, RocksDB-encapsulated methods to `RocksEngine` (preserving the strict Pimpl boundary so `<rocksdb/...>` stays private to `rocksql_storage`):

1. **`[[nodiscard]] Status SyncWAL();`**
   - Calls `impl_->db->SyncWAL()` to durably `fsync` all previously written WAL records without blocking concurrent `DB::Write(sync=false)` or `Stage 1` validation.
   - Returns `SqlState::INTERNAL_ERROR` with RocksDB status detail on failure.
2. **`[[nodiscard]] Status BatchHasPutInTimestampRange(std::span<const std::string_view> sorted_keys, std::span<const uint64_t> start_ts_per_key, uint64_t end_ts, std::vector<bool>* has_put_out) const;`**
   - Replaces per-key `HasPutInTimestampRange()` calls (which allocated a new `rocksdb::Iterator` per NotFound key inside `StageAndValidateTxnWrites`).
   - Partitions `sorted_keys` into contiguous same-CF runs (`cf_data` -> `cf_index` -> `cf_meta`), computes `min_start_ts = max(min(start_ts_per_key in run), FullHistoryTsLow())`, opens **at most one** `rocksdb::Iterator` per CF with `iter_start_ts = min_start_ts, timestamp = end_ts`, seeks across each sorted key in ascending order, and verifies whether any entry for `key` has `entry_ts >= start_ts_per_key[i]`.

### 2.2 `TxnManager` 3-Stage Pipelined Commit (`src/txn/txn_manager.{hpp,cpp}`)

Replace the single monolithic `active_leader_` critical section across validation + `fsync` + publish with three explicit, non-overlapping handoff stages flowing across caller threads (**zero extra background daemon threads**):

```text
Batch N   (ts=101): [Stage 1: Drain -> Validate -> Encode -> Write(sync=false)] --handoff--> [Stage 2: Coalesced SyncWAL] --> [Stage 3: Ordered Publish + ChangeStream + Wake]
Batch N+1 (ts=102):                                                             [Stage 1: Drain -> Validate -> Encode -> Write(sync=false)] --> [Stage 2: Skip or SyncWAL] --> [Stage 3: Ordered Publish]
```

#### Pipeline State & Lock Hierarchy

Extend `TxnManager` with strict DAG ordering:
`commit_queue_mu_` (queueing) $\to$ `[Stage 1 Leader Role]` (exclusive logical role) $\to$ `wal_sync_mu_` (Stage 2 `SyncWAL`) $\to$ `publish_mu_` (Stage 3 ordered publication) $\to$ `SsiManager::graph_mu` / `ChangeStream::mu_` / `TableWriteTsTracker` (leaves).

New `TxnManager` members:
- `std::atomic<uint64_t> written_to_wal_ts_{recovered_ts}` — highest `commit_ts` whose `DB::Write(sync=false)` has returned `OK`.
- `std::mutex wal_sync_mu_;` + `uint64_t synced_ts_{recovered_ts};` — tracks the highest `commit_ts` durably covered by a completed `engine_->SyncWAL()`.
- `std::mutex publish_mu_;` + `std::condition_variable publish_cv_;`
- `uint64_t next_publish_ts_{recovered_ts + 1};` — next `commit_ts` eligible to enter Stage 3.
- `uint64_t in_flight_ssi_batches_{0};` — count of batches containing `SERIALIZABLE` RW transactions currently between Stage 1 and Stage 3 completion.
- `std::unordered_map<uint32_t, uint64_t> in_flight_table_write_ts_;` (guarded by `publish_mu_`) — conservative upper bound of Stage-1-written timestamps per logical `table_id` not yet published to `TableWriteTsTracker`, used by Stage 1's O(1) deleted-conflict skip.
- `std::shared_ptr<ChangeStream> change_stream_;`

#### Stage-by-Stage Protocol

1. **Stage 1 — Drain, Validate, Encode & Fast MemTable/WAL Append (`Write(sync=false)`)**:
   - **Barrier / Chunked-Large-Txn / SSI Exclusion Gates**:
     - If `leader_req->is_barrier` (DDL) or `leader_req->is_large_chunked` (`estimated_bytes > commit_chunk_bytes`): wait on `publish_cv_` until `next_publish_ts_ == watermark_->AllocatedTs() + 1` (draining all in-flight Stage 2/3 DML batches so `VisibleTs() == AllocatedTs()`).
     - Inside DML batch validation: if a transaction has `track_ssi == true` and `in_flight_ssi_batches_ > 0` (under `publish_mu_`), wait on `publish_cv_` until `in_flight_ssi_batches_ == 0` BEFORE invoking `SsiManager::ValidateCommit()` so `SsiManager` always observes finalized write sets and conflict edges of every prior `SERIALIZABLE` batch. Non-SSI batches (`READ COMMITTED` / `REPEATABLE READ`, 99% of OLTP traffic) **never wait**.
   - **Optimized Conflict Validation inside `StageAndValidateTxnWrites`**:
     - Primary lookup: batched `MultiGetAtTimestamp(..., kMaxUdtTs)` immediately observes prior Stage-1 batches already in RocksDB MemTable.
     - `UPDATE`/`DELETE` NotFound path: instead of per-key `GetAtTimestamp(conflict_ts)` + per-key `HasPutInTimestampRange()`, collect all NotFound entries in the 256-key chunk:
       1. Group by `conflict_ts` (usually 1 distinct value per txn!) and issue batched `MultiGetAtTimestamp(notfound_keys, conflict_ts)` to detect rows live at `conflict_ts` and subsequently deleted (`40001`).
       2. For keys still NotFound at `conflict_ts` with `base_ts > conflict_ts`: check `max_known_table_ts = max(table_write_ts_tracker_->MaxWriteTs(logical_tid), in_flight_table_write_ts_[logical_tid])`. If `max_known_table_ts <= conflict_ts`, **skip `HasPutInTimestampRange` in O(1)** (mathematically impossible for any `PUT` to exist in `[conflict_ts + 1, base_ts]`).
       3. For any remaining keys where `max_known_table_ts > conflict_ts`: call `engine_->BatchHasPutInTimestampRange(..., /*end_ts=*/base_ts)` (note: `base_ts = watermark_->AllocatedTs()`, NOT `VisibleTs()`, so writes from in-flight Stage 2 batches in MemTable are checked accurately!).
   - **Optional `ChangeStream` Event Capture**:
     - Check `change_stream_->HasAnySubscriber()` (single relaxed atomic load). When `false`, allocate zero `ChangeEvent`s.
     - When `true`, for each `0x01` table row write whose resolved logical `table_id` satisfies `change_stream_->IsTableSubscribed(logical_tid)`, append `ChangeEvent{logical_tid, candidate_ts, PUT|DELETE, logical_pk_suffix, value_or_empty}` to the batch's staged `ChangeBatch`.
   - **Timestamp Allocation & Fast WAL Write**:
     - Call `watermark_->AllocateBatch(accepted_count)` -> `[first_ts, max_ts]`.
     - Append `merged_batch.PutSys(kLastCommitTsMetaKey, EncodeUint64BE(max_ts))`.
     - Call `InvokeBeforeWriteBatchHook(accepted_count)` **strictly before** `engine_->WriteBatch(&merged_batch, /*sync_wal=*/false)`. On hook or `WriteBatch` failure, nothing entered MemTable: cancel pending SSI, call `watermark_->RollbackOrSettle(first_ts, accepted_count)`, hand off Stage 1, and wake followers with error.
     - On `WriteBatch(sync=false)` success:
       - Under `publish_mu_`: if `batch_has_ssi`, increment `in_flight_ssi_batches_`; record `in_flight_table_write_ts_[tid] = max_tid_ts` for deduplicated `written_table_ids`.
       - Publish `written_to_wal_ts_.store(max_ts, std::memory_order_release)`.
       - **Immediately call `ReleaseOrHandoffLeader()`** so the next queued Leader begins Stage 1 concurrently with this batch's Stage 2 `SyncWAL()`!

2. **Stage 2 — Coalesced `SyncWAL()` (`wal_sync_mu_`)**:
   - When `sync_wal_ == false`: Stage 2 is a no-op (`Status::Ok()`).
   - When `sync_wal_ == true`:
     - Lock `wal_sync_mu_`.
     - If `synced_ts_ >= max_ts`: increment `stat_coalesced_wal_syncs_` and unlock (an earlier `SyncWAL()` already durably fsynced this batch's WAL record!).
     - Otherwise:
       - Snapshot `const uint64_t target_sync_ts = written_to_wal_ts_.load(std::memory_order_acquire);` (every batch with `max_ts <= target_sync_ts` has already completed `DB::Write(sync=false)`).
       - Call `engine_->SyncWAL()` (wrapped in `ScopedWaitEvent(activity, "WAL", "WalSync")` + `ScopedBlockingWait`).
       - Increment `stat_wal_sync_calls_`.
       - If `OK`: update `synced_ts_ = std::max(synced_ts_, target_sync_ts)`.
       - Unlock `wal_sync_mu_`.

3. **Stage 3 — Strictly Ordered Publication (`publish_mu_`)**:
   - Lock `publish_mu_` and wait on `publish_cv_` until `next_publish_ts_ == first_ts`.
   - **If Stage 2 `SyncWAL()` failed (Fail-Stop WAL Durability Poisoning)**:
     - Because Stage 1's `DB::Write(sync=false)` already inserted Batch N's writes into RocksDB's MemTable (which cannot be undone in-memory without DB reopen), a `DB::SyncWAL()` failure is a fatal storage durability error.
     - Immediately set `wal_sync_poisoned_ = true` and latch `wal_sync_error_ = sync_status` under `publish_mu_`, freezing `VisibleTs()` strictly at its pre-failure value!
     - Do **NOT** call `watermark_->Complete()` or `watermark_->RollbackOrSettle()` (which would settle a non-tail hole and allow Batch N+1 to advance `VisibleTs()` past Batch N's un-synced MemTable data!).
     - Cancel pending SSI (`CancelPendingCommits`), decrement `in_flight_ssi_batches_` if `batch_has_ssi`, skip `ChangeStream::Publish()`, advance `next_publish_ts_ = max_ts + 1`, `publish_cv_.notify_all()`, unlock `publish_mu_`, and fail all accepted requests with `wal_sync_error_`.
     - Every subsequent pipelined Stage 2/3 batch (`first_ts > max_ts`) observes `wal_sync_poisoned_ == true` upon entering Stage 3 (or before `SyncWAL()`), cancels its own pending SSI, decrements `in_flight_ssi_batches_` if `batch_has_ssi`, skips `watermark_->Complete()` and `ChangeStream::Publish()`, advances `next_publish_ts_ = max_ts + 1`, calls `publish_cv_.notify_all()` (so any waiting Stage 1 barrier wakes immediately and observes `wal_sync_poisoned_`), and fails its clients with `wal_sync_error_`.
     - Any future `TxnManager::Commit()` immediately returns `wal_sync_error_` until the database is reopened/recovered.
     - *Contrast with transient test-hook errors*: `InvokeBeforeWriteBatchHook()` executes strictly **before** `DB::Write(sync=false)` in Stage 1 (zero bytes in MemTable), so injected hook errors unwind cleanly via `watermark_->RollbackOrSettle()` without poisoning `TxnManager`.
   - **If Stage 2 succeeded (and `!wal_sync_poisoned_`)**:
     - Deduplicate per-table writes across `accepted_txns` (`table_id -> max_commit_ts`) and issue **one** `table_write_ts_tracker_->RecordTableWrite(tid, max_tid_ts)` call per distinct table.
     - Call `watermark_->Complete(first_ts, accepted_count)` (atomically exposing `[first_ts, max_ts]` to readers).
     - If `batch_has_ssi`: call `ssi_manager_->FinalizeCommitBatch(...)` and decrement `in_flight_ssi_batches_`.
     - If `staged_change_batch` has events: call `change_stream_->Publish(std::move(staged_change_batch))`.
     - Erase `in_flight_table_write_ts_` entries whose value `<= max_ts`.
     - Advance `next_publish_ts_ = max_ts + 1`, `publish_cv_.notify_all()`, unlock `publish_mu_`.
   - Notify Followers outside all locks and invoke `post_commit_mutation_cb_`.

#### Crash-Safety Proof for Stage 1 -> Stage 2 -> Stage 3
- Before Stage 2 returns `OK`, NO client receives `COMMIT OK` and `VisibleTs()` has not advanced.
- Every batch's `DB::Write(sync=false)` is ONE atomic RocksDB WAL record containing both UDT mutations and `cf_sys["meta:last_commit_ts"] = max_ts`.
- If `SIGKILL` occurs between `DB::Write(sync=false)` and `SyncWAL()`: RocksDB WAL replay recovers either the **entire** batch (with `meta:last_commit_ts == max_ts`) or **none** of it (with `meta:last_commit_ts == first_ts - 1`). Partial batches are impossible.

#### `GroupCommitStats` Additions
Add `wal_sync_calls` and `coalesced_wal_syncs` to `GroupCommitStats` so unit/integration tests and telemetry can observe Stage 2 fsync coalescing directly.

### 2.3 Async Post-Commit `ChangeStream` (`src/txn/change_stream.{hpp,cpp}`)

New self-contained component in `rocksql_txn` owned by `TxnManager` (accessible via `TxnManager::change_stream()` and `Database::change_stream()`):

- **Types**:
  - `enum class ChangeOp : uint8_t { PUT = 0, DELETE = 1, TRUNCATE = 2 };`
  - `struct ChangeEvent { uint32_t table_id; uint64_t commit_ts; ChangeOp op; std::string logical_pk; std::string row_payload; };`
  - `struct ChangeBatch { uint64_t seq_no; uint64_t min_commit_ts; uint64_t max_commit_ts; std::vector<ChangeEvent> events; size_t approx_bytes; };`
  - `enum class ChangePollStatus : uint8_t { OK = 0, TIMEOUT = 1, RESYNC_REQUIRED = 2, CLOSED = 3 };`
  - `struct ChangeStreamConfig { size_t max_ring_bytes = 64 MiB; size_t max_ring_batches = 65536; };`
- **Zero-Overhead Hot-Path Filtering**:
  - `std::atomic<uint32_t> active_subscribers_{0};`
  - `std::atomic<uint32_t> all_table_subscribers_{0};`
  - `std::atomic<uint64_t> subscribed_table_mask_{0};` (64-bit bloom mask: `1ULL << (table_id & 63)`).
  - `HasAnySubscriber()` is 1 relaxed atomic load; `IsTableSubscribed(uint32_t table_id)` checks `all_table_subscribers_ > 0 || ((subscribed_table_mask_ & bit) != 0)`.
- **Ring Buffer & Slow-Consumer Resync**:
  - Protected by leaf `mu_` + `cv_`.
  - `Subscribe(std::vector<uint32_t> table_ids = {})` registers a `Subscription` (RAII handle unsubscribing automatically on destruction/close) initialized with `next_seq_no = next_seq_no_` and `attached_visible_ts`.
  - `Publish(ChangeBatch batch)` assigns monotonic `seq_no = next_seq_no_++`, appends to `std::deque<ChangeBatch> ring_`, evicts oldest front batches while `ring_bytes_ > max_ring_bytes` or `ring_.size() > max_ring_batches` (advancing `evicted_through_seq_no_` and `evicted_through_ts_`), and calls `cv_.notify_all()`.
  - `Poll(Subscription* sub, uint64_t timeout_ms, std::vector<ChangeBatch>* out, uint64_t* resync_through_ts_out = nullptr)`:
    - If `closed_` and no unread batches remain -> `CLOSED`.
    - If `sub->next_seq_no <= evicted_through_seq_no_` -> returns `RESYNC_REQUIRED` and sets `*resync_through_ts_out = latest_published_ts_` so a slow consumer (Stage 8.6 columnar replica) catches up from RocksDB UDT `cf_data` (`[last_applied_ts + 1, target_ts]`) and then calls `ResetCursorToLatest(sub)` to resume live streaming.
    - Otherwise returns all batches with `seq_no >= sub->next_seq_no` filtered to `sub`'s subscribed `table_id`s (empty filter = all tables) and advances `sub->next_seq_no`.
  - `PublishOversized(uint64_t min_commit_ts, uint64_t max_commit_ts)`: invoked when a single committed large transaction's subscribed `ChangeEvent` payload would exceed `max_ring_bytes` (`64 MiB`). Instead of materializing > `64 MiB` in RAM, atomically clears the ring, advances `evicted_through_seq_no_ = next_seq_no_++`, `evicted_through_ts_ = max_commit_ts`, and `latest_published_ts_ = max_commit_ts`, and wakes all subscribers so they receive `ChangePollStatus::RESYNC_REQUIRED(max_commit_ts)` and stream the committed delta directly from RocksDB UDT `cf_data` with bounded RAM.
  - `Close()` wakes all waiting subscribers cleanly during `Database` teardown.

---

## 3. Subsystem 2: Large-Txn Streaming Chunked Pre-Write, O(1) `TRUNCATE`, & Unique Index Backfill Dedup

### 3.1 Large-Txn Streaming Chunked Pre-Write (`> 256 MiB`, Bounded RAM, Idempotent `SIGKILL` Rollback)

#### Configuration (`src/common/config.hpp`)
- Change default `TxnBufferConfig::max_write_bytes` and `DbConfig::txn_max_write_bytes` from `256 MiB` to `0` (unbounded by default; operators may still configure any non-zero cap in `[1, 64 GiB]` to enforce `SQLSTATE 53400`).
- Add `TxnBufferConfig::commit_chunk_bytes = 16 MiB` (configurable; `min = 64 KiB` in tests). Any DML transaction whose `EstimatedWriteBytes() > commit_chunk_bytes` commits via `TxnManager::ExecuteLargeTxnChunkedCommit()` instead of materializing a single monolithic `StorageWriteBatch`.

#### Two-Pass Streaming Commit Protocol (Unified for Both Large DML & Large DDL)
Triggered for **both** non-DDL DML commits (`ExecuteLargeTxnChunkedCommit`) **and** transactional DDL commits (`ExecuteBarrierDdlCommit`, e.g., multi-GB `CTAS`, `CREATE INDEX` backfill, or `ALTER TABLE` rewrite) whenever `txn->write_buffer_.EstimatedWriteBytes() > txn_buffer_config_.commit_chunk_bytes` via one shared `CommitChunkedWriteStream` helper:
1. **Exclusive Stage 1 Barrier**: Acquires Stage 1 Leader role solo (`is_large_chunked = true` or `is_barrier = true`), waits on `publish_cv_` until `next_publish_ts_ == watermark_->AllocatedTs() + 1` (so `VisibleTs() == AllocatedTs() == base_ts`), and **holds Stage 1 leadership exclusively across Pass 2** so no concurrent commit can allocate timestamps between `commit_ts` and any runtime `restore_ts`. Concurrent MVCC readers remain **100% non-blocking** at `read_ts <= base_ts`.
2. **Pass 1 — Streaming Conflict, DDL & Bounded-RAM SSI Validation**:
   - Calls the shared `StageAndValidateTxnWrites(..., /*batch=*/nullptr, ...)` helper (validate-only mode: zero `StorageWriteBatch` allocation!).
   - Validates all `0x01`/`0x02` keys against RocksDB in 256-key `MultiGet` chunks (collecting `0x03` metadata writes for DDL).
   - **O(1)-RAM SSI Write-Set Escalation**: While validating `SERIALIZABLE` transactions, cap `out->written_keys_by_table[tid]` at `ssi_manager_->max_write_locks_per_table()` (default `256`). Once a table exceeds `256` written keys in the transaction, clear its key vector and record `tid` in `out->escalated_write_tables` (honored directly by `SsiManager::ValidateCommit` and `FinalizeCommit`), bounding Pass 1 SSI memory to $O(1)$ per table even for multi-million-row transactions.
   - For DDL commits: runs `participant->ValidateStageAndCommitDdl(...)` validation/stamping into a small in-memory `ddl_final_meta_batch` (`cf_meta` `0x03` + `cf_sys` deferred drops / sequence updates, typically `< a few KiB`).
   - Runs `SsiManager::ValidateCommit()` if `track_ssi` and checks `InvokeBeforeWriteBatchHook(1)`.
   - Any `23505`, `40001`, catalog error, SSI failure, or hook error returns immediately with **zero bytes written to RocksDB**.
3. **Pass 2 — Bounded-RAM Chunked Pre-Write (`<= commit_chunk_bytes` per chunk)**:
   - Allocates `commit_ts = base_ts + 1` via `watermark_->AllocateBatch(1)`. `VisibleTs()` stays `base_ts` throughout all chunks, so concurrent readers remain **100% non-blocking** and never observe uncommitted keys at `commit_ts`.
   - Streams `txn->write_buffer_.ForEachCommittedWrite(...)` (skipping `0x03` meta keys and `ddl_journal` dropped prefixes), accumulating `0x01`/`0x02` mutations into one reusable `StorageWriteBatch chunk_batch` alongside a compact `std::string chunk_key_manifest` (packed `uint32_t len` + raw logical key bytes for every `PutUdt` AND `DeleteUdt` placed in this chunk).
   - **Intermediate Chunks (`chunk_idx = 0, 1, ..., K-2`)**:
     - Whenever `chunk_batch.ApproximateDataSize() >= commit_chunk_bytes` (with more keys remaining):
       - Atomically appends `chunk_batch.PutSys(PendingLargeTxnChunkKey(commit_ts, chunk_idx), chunk_key_manifest)` inside the **exact same `StorageWriteBatch`** as that chunk's UDT mutations!
       - Optional test hook: `InvokeLargeTxnChunkHook(chunk_idx)` (enables deterministic mid-chunk `SIGKILL` or I/O error injection in tests).
       - Executes `engine_->WriteBatch(&chunk_batch, /*sync_wal=*/false)`.
       - Clears `chunk_batch` and `chunk_key_manifest`, increments `chunk_idx`.
   - **Final Chunk (`chunk_idx = K-1`)**:
     - Appends remaining `0x01`/`0x02` UDT mutations, ALL `cf_meta` (`0x03`) & DDL `cf_sys` mutations (when `has_ddl`), `chunk_batch.PutSys(kLastCommitTsMetaKey, EncodeUint64BE(commit_ts))`, and `chunk_batch.DeleteSys(PendingLargeTxnChunkKey(commit_ts, j))` for all `j in 0 .. K-2` into the final atomic `StorageWriteBatch`.
     - Optional test hook: `InvokeLargeTxnChunkHook(chunk_idx)`.
     - Executes `engine_->WriteBatch(&chunk_batch, sync_wal_)`.
   - **Publication**:
     - Records `TableWriteTsTracker`, advances `watermark_->Complete(commit_ts, 1)`, calls `SsiManager::FinalizeCommit()`, publishes `ChangeStream` (normal `Publish()` if subscribed bytes `<= max_ring_bytes`, else `ChangeStream::PublishOversized(commit_ts, commit_ts)` triggering `RESYNC_REQUIRED`), updates `written_to_wal_ts_` / `synced_ts_` / `next_publish_ts_`, and releases leadership.
   - **Key Format**: `PendingLargeTxnChunkKey(ts, idx)` = `"pending_large_txn:" + 20-digit-zero-padded-ts + ":" + 10-digit-zero-padded-idx`.
   - *Crash Atomicity for Large DDL*: Because ALL `cf_meta` (`0x03`) and DDL `cf_sys` mutations reside strictly in the final chunk, a `SIGKILL` before the final chunk leaves `cf_meta` completely untouched while recovery rolls back all pre-written `0x01`/`0x02` chunks identically!

#### Runtime Mid-Chunk Rollback & Idempotent `SIGKILL` Crash Recovery
- **Why Key-Manifest Rollback Beats `iter_start_ts` Scanning**:
  - RocksDB `DBIter` with `iter_start_ts` hides `DeleteUdt` tombstones! Recording the exact logical keys (both `Put` and `Delete`, across both `cf_data` and `cf_index`) inside each chunk's own atomic `StorageWriteBatch` guarantees:
    1. Zero missed `DeleteUdt` tombstones during rollback;
    2. Mathematical impossibility for any UDT write at `commit_ts` to survive in WAL/SST without its `cf_sys` manifest entry also surviving;
    3. Recovery cost is $O(\text{aborted chunk keys})$, independent of total table size!
- **`RollbackPendingLargeTxn(uint64_t pending_ts, uint64_t restore_ts)`** (shared by both startup crash recovery and runtime mid-chunk I/O error handling):
  1. Iterates all `cf_sys` keys matching `"pending_large_txn:<20-digit-pending_ts>:"` (or, for runtime rollback, `chunk_idx in 0 .. flushed_chunks - 1`).
  2. Decodes logical keys in bounded 256-key batches, sorts each batch, and calls `engine_->MultiGetAtTimestamp(keys, pending_ts - 1, &prev_vals, nullptr, &prev_found)` to retrieve each key's exact pre-transaction state.
  3. Builds bounded `commit_chunk_bytes` restore batches:
     - If `prev_found[i]` -> `restore_batch.PutUdt(key, restore_ts, *prev_vals[i])`;
     - If `!prev_found[i]` -> `restore_batch.DeleteUdt(key, restore_ts)`.
  4. Flushes intermediate restore batches with `sync_wal = false`, then commits the final restore batch atomically with `PutSys(kLastCommitTsMetaKey, EncodeUint64BE(restore_ts))` + `DeleteSys(...)` for all `pending_large_txn:<pending_ts>:*` keys with `sync_wal = true`.
  5. **Idempotence Under Repeated `SIGKILL`s**: Because `pending_large_txn:<pending_ts>:*` and `meta:last_commit_ts` are only mutated in the final atomic batch, a second `SIGKILL` during recovery simply re-reads the unmodified `pending_ts - 1` snapshot and re-writes the identical `restore_ts` state on the next boot!
- **Runtime Mid-Chunk Failure**: Because Stage 1 leadership is held exclusively, `AllocateBatch(1)` deterministically allocates `restore_ts = commit_ts + 1`. Runs `RollbackPendingLargeTxn(commit_ts, restore_ts)`, then calls a new **`CommitWatermarkTracker::CompleteContiguous(uint64_t first_ts, uint64_t count1, uint64_t count2)`** method (which atomically settles BOTH `[commit_ts, 1]` and `[restore_ts, 1]` under a single `mu_` lock so `VisibleTs()` jumps straight from `base_ts` to `restore_ts` — zero assertion mismatch and no concurrent reader can ever sample `commit_ts`!). Cancels SSI, updates `written_to_wal_ts_` / `synced_ts_` / `next_publish_ts_`, releases leadership, and returns the original I/O error. (If `RollbackPendingLargeTxn` itself fails due to disk error, enters fail-stop `wal_sync_poisoned_` state without advancing `VisibleTs()`.)
- **Startup Recovery (`TxnManager::RecoverPendingLargeTxns`)**: Runs in `TxnManager` constructor right after recovering `meta:last_commit_ts`, rolling back any `pending_ts > recovered_ts` (advancing `recovered_ts = pending_ts + 1`) and defensively deleting any stale manifests with `pending_ts <= recovered_ts`.

### 3.2 O(1) `TRUNCATE TABLE` via Physical `storage_id` (`relfilenode`) Swap

#### Catalog Representation & MVCC `storage_id` Resolution (`src/catalog/catalog_types.hpp`, `src/catalog/proto/catalog.proto`, `src/catalog/catalog_codec.cpp`)
- Add `uint32_t storage_id = 0;` (proto field `uint32 storage_id = 19;`) AND a compact versioned generation log `std::vector<StorageGenerationEntry> storage_history;` (proto field `repeated StorageGenerationEntryPb storage_history = 20;`) to `TableCatalogEntry`:
  ```cpp
  struct StorageGenerationEntry {
    uint32_t storage_id = 0;            // Physical storage prefix active strictly BEFORE `replaced_commit_ts`
    uint64_t replaced_commit_ts = 0;    // Commit timestamp of the TRUNCATE that replaced `storage_id`
    bool pending_commit_ts_stamp = false; // Stamped to `effective_commit_ts` at COMMIT
  };
  ```
- Add two O(1) helpers on `TableCatalogEntry`:
  ```cpp
  // Current active physical storage prefix (writes, DDL, and snapshots >= latest truncate).
  [[nodiscard]] uint32_t effective_storage_id() const noexcept {
    return storage_id != 0 ? storage_id : table_id;
  }

  // MVCC-accurate physical storage prefix for any reader snapshot `read_ts`.
  // Zero-cost fast path when `storage_history.empty()` (never truncated).
  [[nodiscard]] uint32_t effective_storage_id_for_read_ts(uint64_t read_ts) const noexcept {
    for (const StorageGenerationEntry& gen : storage_history) {
      if (!gen.pending_commit_ts_stamp && gen.replaced_commit_ts > read_ts) {
        return gen.storage_id;
      }
    }
    return effective_storage_id();
  }
  ```
- **Why `storage_history` Guarantees Full `REPEATABLE READ` MVCC Isolation**:
  - `CatalogStore::VisibleSnapshot()` returns the latest committed `TableCatalogEntry` for read-only transactions without `HasMetaWrites()`, and `BEGIN` acquires MDL lazily on first table access.
  - If a `REPEATABLE READ` transaction `T1` pins `read_ts = 50` on another table, `T2` commits `TRUNCATE t` at `ts = 51` (appending `{storage_id = 10, replaced_commit_ts = 51}` to `storage_history`, swapping `storage_id = 99`, and queueing `10` to `DeferredDropQueue` with `drop_ts = 51`), and `T1` then runs `SELECT * FROM t`:
    - `t.effective_storage_id_for_read_ts(50)` sees `replaced_commit_ts (51) > 50` and returns `storage_id = 10`!
    - Because `DeferredDropQueue` will not reclaim `storage_id = 10` until `safe_gc_ts >= 51` (strictly after `T1` ends), `T1` reads all pre-truncate rows with 100% MVCC fidelity (preserving existing regression test `alter_truncate_ctas_fk_test.cpp:250-271`)!
    - Entries in `storage_history` with `replaced_commit_ts <= engine->FullHistoryTsLow()` are pruned automatically on subsequent `TRUNCATE`s so `storage_history` stays O(1) bounded.
    - Same-transaction RYOW (`pending_commit_ts_stamp == true`): skipped in `effective_storage_id_for_read_ts()`, so the truncating transaction immediately observes its new empty `storage_id` (and `ROLLBACK TO SAVEPOINT` unwinds `cf_meta`, restoring the prior `storage_id` instantly!).
- **Invariant**:
  - Logical `table_id` is **immutable** for the lifetime of the table (used by `cf_meta`, `PlanCache`, `PlanDependencySet`, `schema_epoch`, `ForeignKeyConstraintDef::ref_table_id`, `TableStats`, `TableWriteTsTracker`, `AUTO-ANALYZE`, `LockManager` MDLs/data locks, and `ChangeStream`).
  - Physical `cf_data` (`0x01`) and `cf_index` (`0x02`) KV keys ALWAYS encode `table.effective_storage_id_for_read_ts(txn->read_ts())` on reads (including `SeqScan`, `IndexScan`, `PointExecutor`) and `table.effective_storage_id()` on writes/DDL. Binary KV key layout is **100% unchanged**.

#### Logical Table-ID Resolution in `Transaction`, `TxnManager`, & `SsiManager`
- Add lightweight mapping on `Transaction`: `void RecordStorageTableMapping(uint32_t storage_id, uint32_t table_id)` (no-op when `storage_id == table_id`; tiny `ankerl::unordered_dense::map<uint32_t, uint32_t>` populated only for truncated tables).
- **`SsiManager` Logical Table-ID Keying & Whole-Table `TRUNCATE` Write**:
  - `SsiManager` predicate/write locks (`OnReadPoint`, `OnReadPoints`, `OnReadRange`, `ValidateCommit`, `FinalizeCommit`) MUST key by **logical `table_id`** (matching `TableWriteTsTracker`, `LockManager`, and `ChangeStream`), NEVER by physical `raw_storage_id`:
    - `Transaction::OnReadPoint` / `OnReadPoints` / `OnReadRange` resolve `logical_tid = ResolveLogicalTableId(SsiManager::DecodeKeyTableId(key))` (passing explicit `uint32_t logical_table_id` to `SsiManager`, defaulting to `DecodeKeyTableId(key)` when `0` so standalone unit tests stay unchanged).
    - `TxnManager::StageAndValidateTxnWrites` resolves `logical_tid = txn.ResolveLogicalTableId(raw_storage_id)` for `written_keys_by_table`, `TableWriteTsTracker`, `table_mutations` (`AUTO-ANALYZE`), and `ChangeStream` events.
    - When `TRUNCATE TABLE` commits inside `ExecuteBarrierDdlCommit`, include all `journal.truncated_table_ids()` alongside `dropped_committed_table_ids` as whole-table writes in `SsiManager::ValidateCommit` / `FinalizeCommit`! This guarantees that even when an older `SERIALIZABLE` transaction begins before touching `t` (acquiring zero MDL at `BEGIN`), reads pre-truncate rows from `old_storage_id`, and writes another table `u`, `SsiManager` detects the `rw`-antidependency against both the `TRUNCATE` and any post-`TRUNCATE` writer on `new_storage_id` with zero write-skew anomalies!

#### `CatalogStore::TruncateTableInTxn` & `DdlExecutor` (`src/catalog/catalog_store.cpp`, `src/ddl/ddl_executor.cpp`)
Replace the O(N) row/index scan + `BufferDelete()` loop in `DdlExecutor::ExecuteTruncate()` with O(1) metadata swap via `CatalogStore::TruncateTableInTxn(table_id, txn)`:
1. Keep all existing `DdlExecutor` checks (`ACCESS_EXCLUSIVE` MDL on target & `CASCADE` tables, FK `RESTRICT` check, `RESTART IDENTITY` sequence reset).
2. Inside `CatalogStore::TruncateTableInTxn(table_id, txn)`:
   - Allocate fresh monotonic `new_storage_id` from `seq_mgr_->AllocateTableId()` (disjoint from all past and future `table_id`s and `storage_id`s).
   - Capture `old_storage_id = old_table->effective_storage_id()`.
   - Build `TableCatalogEntry updated = *old_table; updated.storage_id = new_storage_id;`.
   - If `old_storage_id` existed in the committed snapshot (i.e. `committed_table != nullptr && committed_table->effective_storage_id() == old_storage_id`):
     - Prune obsolete entries from `updated.storage_history` with `!pending_commit_ts_stamp && replaced_commit_ts <= engine_->FullHistoryTsLow()`.
     - Append `StorageGenerationEntry{old_storage_id, /*replaced_commit_ts=*/0, /*pending_commit_ts_stamp=*/true}` to `updated.storage_history` (stamped to `effective_commit_ts` in `CatalogStore::ValidateStageAndCommitDdl`).
     - Compute `[old_storage_id data + index ranges]` via `AppendTableAndIndexDeleteRanges(old_storage_id, *committed_table, ...)` and call `txn->ddl_journal().RecordDeferredDrop(std::move(ranges), /*dropped_committed_table_id=*/0)`.
   - Stage `updated` via `txn->ApplyMetaPut(KeyCodec::EncodeMetaTableKey(table_id), serialized_pb)`.
   - Call `txn->ddl_journal().RecordDroppedTableDataPrefix(old_storage_id)` so any earlier uncommitted same-txn writes to `old_storage_id` are filtered out on commit (while `ROLLBACK TO SAVEPOINT` unwinds both `cf_meta` and `ddl_journal_`, restoring pre-savepoint rows instantly!).
   - Call `txn->ddl_journal().RecordTableWriteEffect(table_id, /*clear_stats=*/true, /*mark_rewritten=*/false)` AND `txn->ddl_journal().RecordTruncatedTable(table_id)` (new rollbackable savepoint-aware entry in `TxnDdlJournal`) so `ExecuteBarrierDdlCommit` emits `ChangeEvent{table_id, commit_ts, ChangeOp::TRUNCATE, "", ""}` on `ChangeStream`.
3. Update all physical key-encoding call sites across `src/` (`executor/`, `execution/`, `planner/`, `ddl/`, `catalog/`, including Stage 8.3 `PointPlanner` / `PointExecutor`, `DropTableInTxn`, `DropIndexInTxn`, `CreateIndexInTxn`, `AlterTable`, `Analyze`) to pass `table.effective_storage_id()` instead of `table.table_id` to `KeyCodec::EncodeTable*` / `EncodeIndex*` / `WriteTablePrefix` / `WriteIndexPrefix`. Because `TRUNCATE` mutates `cf_meta`, `Catalog` automatically bumps `schema_epoch` for `table_id`, invalidating any cached `PointPlan` / `CachedPlan` holding the prior `storage_id`.

### 3.3 `CreateIndexInTxn` Streaming Sorted Merge-Dedup (`src/catalog/catalog_store.cpp`)

Eliminate per-row `txn->HasPendingStatementWrite(idx_key)` (`stmt_spill_.Contains()` random disk `pread()` binary search) inside `CatalogStore::CreateIndexInTxn` when `req.is_unique == true`:
1. Scan base table rows (`table.effective_storage_id()`).
   - Entries with `has_null == true` (distinct per PostgreSQL NULL semantics) go directly to `txn->BufferPut(...)`.
   - Non-NULL unique entries `(idx_key, idx_val)` are buffered into a bounded in-memory vector (budget `txn->spill_config().spill_bytes`, default `16 MiB`, clamped to `[64 KiB, 16 MiB]`). Whenever the buffer exceeds budget, sort by `idx_key`, check adjacent duplicates in-place (fail-fast `23505`!), and flush as a sorted run into a local `SortedSpillFile` backed by `SpillEngine` (same spill directory, zero orphan files on RAII teardown).
2. If no run spilled (small/medium table): sort the in-memory vector once, check adjacent duplicates (`23505`), and emit `txn->BufferPut(...)` in sorted ascending order.
3. If one or more runs spilled: flush any remaining tail run, open a `SpillMergeCursor` K-way merge across all runs in ascending `idx_key` order, compare `cur_key == prev_key` -> fail immediately with `SqlState::UNIQUE_VIOLATION (23505)`, otherwise emit `txn->BufferPut(cur_key, cur_val, WriteIntent::INSERT)` in sorted order (with cooperative cancellation checks every 256 rows).

---

## 4. Subsystem 3: Lock, SSI & Sequence Scalability (In-Place Upgrades)

### 4.1 `LockManager`: Unified Fast-Path Weak Locks + Non-Blocking Row-to-Table Lock Escalation (`src/txn/lock_manager.{hpp,cpp}`)

One unified PostgreSQL-style `FastPathStrongRelationLocks` mechanism powers **both** zero-contention weak table MDLs AND sound non-blocking row-to-table lock escalation:

#### Configuration & Telemetry
- `LockManagerConfig`:
  - `size_t row_lock_escalation_threshold = 5000;` (`0` disables escalation; exposed via `DbConfig::lock_escalation_threshold` and CLI `--lock-escalation-threshold`).
  - `size_t fast_path_slots_per_txn = 16;` (compile-time constant `kFastPathSlots = 16`).
- `LockManagerStats`: `fast_path_acquires`, `fast_path_transfers`, `row_lock_count`, `row_lock_memory_bytes`, `row_lock_escalations`, `row_lock_escalation_skips`.

#### Fast-Path Weak Locks (`FastPathStrongRelationLocks`)
- Add `static constexpr size_t kStrongLockBuckets = 1024;` and `std::array<std::atomic<uint32_t>, kStrongLockBuckets> strong_lock_counts_{}` to `LockManager::State`.
- Add `FastPathSlot` array (`std::array<FastPathSlot, 16>`) to `TxnLockState` storing `{std::string key, uint32_t table_id, LockResourceKind kind, uint8_t mode_mask}` plus `uint8_t fp_count = 0`.
- **Eligible Weak Fast-Path Modes**: `LockResourceKind::RELATION` (and internal table data-lock key `EncodeTableDataLockKey(table_id)`) with `mode` in `{ACCESS_SHARE, ROW_EXCLUSIVE}` (these two modes are mutually compatible and conflict ONLY with strong modes `{SHARE_LOCK, SHARE_ROW_EXCLUSIVE, ACCESS_EXCLUSIVE}`).
  - Note: `SHARE_UPDATE_EXCLUSIVE` (`ANALYZE`) also does not conflict with `ACCESS_SHARE`/`ROW_EXCLUSIVE`, so only `{SHARE_LOCK, SHARE_ROW_EXCLUSIVE, ACCESS_EXCLUSIVE}` are "strong" modes that increment `strong_lock_counts_`.
- **Weak Acquire Protocol (Zero `KeyShard::mu` Contention)**:
  1. Lock `txn_shards[ts].mu` (L1).
  2. Check `strong_lock_counts_[fp_bucket(key)].load(std::memory_order_seq_cst) == 0`.
  3. If `0` and (`key` already in `fp_slots_` OR `fp_count < 16`): update/insert `fp_slots_`, push `LockUndoEntry` (`is_fast_path` resolved dynamically on undo), unlock `txn_shards[ts].mu`, increment `fast_path_acquires`, return `GRANTED`!
  4. Otherwise fall through to existing `KeyShard` path.
- **Strong Acquire Protocol (Preserves Strict `L0 -> L1 -> L2` Lock Hierarchy)**:
  1. Call `strong_lock_counts_[b].fetch_add(1, std::memory_order_seq_cst)` (blocks any new weak locker on bucket `b` from using fast path).
  2. Call `TransferFastPathLocksForKey(key)`: sweeps `txn_shards[0..63]` in ascending L1 order (`0..63`); for any `TxnLockState` holding `key` in `fp_slots_`, moves it into `txn_state.held_locks[key]` and inserts into `key_shards[ks].table[key]` (L1 -> L2, strictly obeying the existing hierarchy!).
  3. Acquire the strong lock in `key_shards[ks]` via the existing conflict/wait/WFG path.
  4. Record `strong_lock_ref` on the holder (in `TxnLockState::strong_bucket_counts`) so `strong_lock_counts_[b].fetch_sub(1)` executes **strictly when** the strong lock is released (or on failed/canceled/timed-out acquire).
- **Release / Rollback / `Snapshot()`**:
  - `ReleaseAll()` / `RollbackStatement()` / `RollbackToSavepoint()` clear remaining `fp_slots_` entries right under `txn_shards[ts].mu` with zero `KeyShard::mu` locks.
  - `Snapshot()` (`pg_locks`) sweeps both `key_shards` and live `fp_slots_` across `txn_shards` so `pg_locks` reports 100% accurate granted locks, **filtering out un-escalated granted internal intent locks on `EncodeTableDataLockKey`** (`\x00row:tbl:...`) so existing `pg_locks` / `Snapshot()` counts remain exact and noise-free; escalated table data locks (`ACCESS_EXCLUSIVE` / `SHARE_LOCK` holders) and any blocked waiters (`granted == false`) on `EncodeTableDataLockKey` **are** surfaced in `Snapshot()`.

#### Non-Blocking Row-to-Table Lock Escalation
- Introduce canonical Table Data-Lock Key: `LockManager::EncodeTableDataLockKey(uint32_t table_id)` (`"\x00row:tbl:" + 4B BE table_id`, disjoint from both `0x01`/`0x02` KV keys and `"\x00mdl:..."` keys).
- Track per-`TxnLockState`:
  - `ankerl::unordered_dense::map<uint32_t, TableRowLockInfo> row_locks_by_table` storing `{uint32_t count, uint32_t committed_stmt_count, uint32_t next_retry_at, uint8_t intent_mask, uint8_t escalated_mode_mask, bool retain_escalated_for_txn}`.
  - Live atomic `row_lock_count_` and `row_lock_memory_bytes_` on `LockManager::State` (approximate `key.capacity() + map_node_overhead`).
- **Non-Destructive Undo Contract (Preserving `CaptureUndoMark` / `savepoint_undo_marks` / `RollbackUncommittedLock`)**:
  - Extend `LockUndoEntry` with `bool skipped = false; uint32_t intent_table_id = 0; uint8_t prev_intent_mask = 0;`:
    - Escalation NEVER erases elements from the middle of `txn.undo_log`, marking replaced tuple entries `skipped = true` in-place so every raw `size_t` offset stored in `stmt_undo_mark`, `savepoint_undo_marks`, and `CaptureUndoMark()` remains exact.
    - When acquiring a `TUPLE` lock upgrades or newly acquires the table data-lock intent (`EncodeTableDataLockKey(table_id)`), record `{intent_table_id = table_id, prev_intent_mask = old_mask}` directly on that tuple's `LockUndoEntry` (without pushing a separate entry after the tuple!). Thus `undo_log.back().key == logical_key` remains 100% invariant for `RollbackUncommittedLock()`, AND `RollbackToSavepoint()` / `RollbackStatement()` / `RollbackUncommittedLock()` / Step-3 tuple-lock failure all cleanly restore or downgrade `intent_mask` on `EncodeTableDataLockKey(table_id)` (preventing leaked `ROW_EXCLUSIVE` intents after `SAVEPOINT` rollback or `NOWAIT`/`SKIP LOCKED` failure!).
  - `CommitStatement()` snapshots `info.committed_stmt_count = info.count` for each table in `row_locks_by_table`.
- **TUPLE Acquire Flow & Strict Lock-Hierarchy Boundaries (`L0 -> L1(asc) -> L2(asc)`)**:
  1. Under `txn_shards[ts].mu` (L1): if `row_locks_by_table[table_id].escalated_mode_mask` already dominates `mode` -> unlock L1 and return `GRANTED` in **O(1)**!
  2. Ensure this transaction holds the matching table data-lock intent (`ROW_EXCLUSIVE` for write row lock `ACCESS_EXCLUSIVE`, `ACCESS_SHARE` for read row lock `ACCESS_SHARE`) on `EncodeTableDataLockKey(table_id)`, capturing `prev_intent_mask`:
     - When no escalation is active on `table_id` (`strong_lock_counts_[b] == 0`), this is recorded in `fp_slots_` **once per `(txn, table)`** under `txn_shards[ts].mu` — zero `KeyShard` contention!
     - When another transaction holds an escalated table data lock (`strong_lock_counts_[b] > 0`), release L1 and acquire the intent lock via the normal `KeyShard` path (blocking cleanly behind the escalated holder with full WFG deadlock detection and `lock_timeout`! Plain MVCC `SELECT`s never acquire tuple locks, so readers NEVER block!).
  3. Acquire the individual `TUPLE` row lock as usual. On failure/timeout/`NOWAIT`/`SKIP LOCKED` -> immediately unwind `EncodeTableDataLockKey(table_id)` back to `prev_intent_mask` (if newly acquired or upgraded in Step 2) before returning! On success -> record `{intent_table_id, prev_intent_mask}` on the tuple's `LockUndoEntry`, increment `info.count` (and `row_lock_memory_bytes_`), and check whether `threshold > 0 && info.count >= info.next_retry_at`.
  4. **Escalation Trigger (Strict Multi-Pass `L1(asc) -> L2(asc)` Locking)**:
     - **Release `txn_shards[ts].mu` (L1) first** before invoking non-blocking `TryEscalateTableDataLock(txn_id, table_id, target_mode)`!
     - Inside `TryEscalateTableDataLock`:
       - (a) `strong_lock_counts_[b].fetch_add(1, seq_cst)`.
       - (b) Call `TransferFastPathLocksForKey(table_data_key)`: sweeps `txn_shards[0..63]` in strictly ascending L1 order -> `key_shards[tbl_ks]` (L2), then releases all locks.
       - (c) Lock `txn_shards[ts].mu` (L1) -> `key_shards[tbl_ks].mu` (L2): verify `CanGrantLocked(bucket, txn_id, target_mode)` WITHOUT waiting.
         - **If contended by another txn's intent lock**: unlock L2, update `info.next_retry_at = info.count + threshold`, unlock L1, `strong_lock_counts_[b].fetch_sub(1)`, increment `row_lock_escalation_skips`, and return (**zero deadlock risk!**).
         - **If granted**: insert/upgrade `target_mode` on `bucket.holders[txn_id]` and `held_locks[table_data_key]`, set `info.escalated_mode_mask |= LockModeBit(target_mode)`, record `strong_bucket_counts[b]++`, snapshot `info.retain_escalated_for_txn = (info.committed_stmt_count > 0 || !savepoint_undo_marks.empty())`, mark `undo_log` tuple entries for `table_id` as `skipped = true` in-place, collect the list of tuple keys for `table_id` to release (removing them from `held_locks` and updating `row_lock_count_` / `row_lock_memory_bytes_`), and **unlock `key_shards[tbl_ks]` (L2) and `txn_shards[ts]` (L1)**! (Safe because `strong_lock_counts_[b] > 0` and our granted `target_mode` in `key_shards[tbl_ks]` already block all new conflicting intent acquisitions!)
       - (d) In a final clean L2-only sweep grouped by ascending `key_shard_idx`: remove `txn_id` from each freed tuple key's `KeyShard` bucket, refresh WFG edges if contended (L0 -> L2), and wake any waiters outside locks; increment `row_lock_escalations`.
     - **Conservative Retention on Rollback**: If `info.retain_escalated_for_txn == true`, neither `RollbackStatement()` nor `RollbackToSavepoint()` drops the escalated table lock; if `false` (escalation happened strictly within a single failing statement with zero prior committed/savepointed locks on `table_id`), `RollbackStatement()` releases the escalated table lock cleanly!

### 4.2 `SsiManager`: Scoped Deferrable Pruning & `RO_SAFE` Fast Path (`src/txn/ssi_manager.{hpp,cpp}`)

Retain all existing 64-shard `SIRead`, `256`-lock escalation, and `cleanup_min_heap` machinery; fix the two real bottlenecks:

1. **Scoped Deferrable Waiter Pruning + `wait_set` Pinning (Eliminates Global Freeze & Stage-3 Race)**:
   - Replace bare `size_t active_deferrable_waiters = 0` in `SsiManager::State` with:
     - `std::map<uint64_t, uint32_t> deferrable_waiter_read_ts_counts` (mirroring `active_read_ts_counts`), AND
     - `ankerl::unordered_dense::map<uint64_t, uint32_t> deferrable_wait_pinned_txns` (reference-counting every `txn_id` currently present in any blocked `AcquireSafeSnapshot()` waiter's `wait_set`).
   - While a `SERIALIZABLE READ ONLY DEFERRABLE` transaction waits in `AcquireSafeSnapshot()` for `candidate_s`, an RAII guard under `graph_mu` registers `candidate_s` in `deferrable_waiter_read_ts_counts` AND increments `deferrable_wait_pinned_txns[w_id]` for every `w_id` in its `wait_set` (decremented on wakeup/retry/exit).
   - In `CleanupCommittedLocked()`: compute
     ```cpp
     uint64_t prune_floor = min_active_read_ts;
     if (!state.deferrable_waiter_read_ts_counts.empty()) {
       prune_floor = std::min(prune_floor,
                              state.deferrable_waiter_read_ts_counts.begin()->first);
     }
     ```
     and pop entries from `cleanup_min_heap` with `commit_ts < prune_floor`: if `state.deferrable_wait_pinned_txns.contains(txn_id)`, defer its erasure (save into a small stack-local vector and re-push onto `cleanup_min_heap` after the loop; re-checked once unpinned); otherwise erase it immediately! This prevents the Stage-3 race where an in-flight `wait_set` transaction with `commit_ts < candidate_s` could be pruned before the deferrable waiter wakes, while still freely pruning all older unpinned committed transactions!
2. **`RO_SAFE` Fast Path for All `SERIALIZABLE READ ONLY` Transactions (Including Non-Deferrable OLAP)**:
   - Implements PostgreSQL's `SxactIsROSafe` / `PossibleUnsafeConflicts` rule inside `SsiTxn`:
     - Add `bool ro_safe = false;`, `bool ro_safe_eligible = false;`, `bool pinned_in_active_read_ts = true;`, and `ankerl::unordered_dense::set<uint64_t> possible_unsafe_rw_txns;` on `SsiTxn`.
     - At `RegisterTxnLocked()` for a `SERIALIZABLE READ ONLY` transaction `R` with snapshot `R.read_ts`:
       - Set `R.ro_safe_eligible = true`.
       - Collect all currently active RW transactions (`!t.declared_read_only`) into `R.possible_unsafe_rw_txns` (and link `t.ro_dependents.insert(R.txn_id)` for O(1) notification on commit/abort).
       - Also check whether any already-committed RW transaction `C` with `C.commit_ts > R.read_ts` already has an `out_conflict` to some transaction committed `<= R.read_ts`: if none AND `R.possible_unsafe_rw_txns.empty()`, promote `R` to `ro_safe = true` immediately!
     - **`UpdateTxnModes` Mode-Transition Safety (`READ_ONLY <-> READ_WRITE`)**:
       - Note: whenever `UpdateTxnModes` refreshes `read_ts`, guard `UntrackActiveReadTsLocked(old_read_ts)` with `if (txn.pinned_in_active_read_ts)` to avoid double-decrementing an already-unpinned `ro_safe` transaction!
       - `READ_ONLY -> READ_WRITE`: reset `ro_safe = false`, `ro_safe_eligible = false`, detach from all `ro_dependents`, clear `possible_unsafe_rw_txns`, and if `!pinned_in_active_read_ts`, re-insert `R.read_ts` into `active_read_ts_counts` (`pinned_in_active_read_ts = true`) — safe because `SetTransactionCharacteristics` only permits mode changes before the first statement.
       - `READ_WRITE -> READ_ONLY`: if `refresh_read_ts_fn != nullptr` (snapshot refreshed to latest `VisibleTs()`), set `ro_safe_eligible = true` and populate `possible_unsafe_rw_txns` against current active RW transactions; if `refresh_read_ts_fn == nullptr` (older snapshot kept without refresh), leave `ro_safe_eligible = false` so `R` is never falsely promoted to `ro_safe = true`!
     - Whenever a tracked RW transaction `W` **aborts** (`OnAbort`), or **commits** (`FinalizeCommitLocked`) with either:
       - `W.commit_ts <= R.read_ts` (unconditionally harmless — `R` already observes all writes of `W`, common under Stage 3 pipelining when `R` sampled `VisibleTs()` before `W` finalized in `SsiManager`!), OR
       - `W.commit_ts > R.read_ts` AND `W` has NO `out_conflict` to any transaction with `commit_ts <= R.read_ts`:
       - Remove `W.txn_id` from `R.possible_unsafe_rw_txns`.
       - If `R.ro_safe_eligible && R.possible_unsafe_rw_txns.empty()` (and no unsafe committed RW exists for `R`), promote `R.ro_safe = true`, **immediately call `ReleasePredLocksForTxnLocked(R)`** to drop all `SIRead` predicate locks held by `R`, and **unpin `R.read_ts` from `active_read_ts_counts`** (`pinned_in_active_read_ts = false`) + invoke `CleanupCommittedLocked()` so long-running `RO_SAFE` OLAP queries stop pinning `committed_txns` memory! (`OnAbort` / `CheckReadOnlyCommit` guard `active_read_ts_counts` decrement with `if (txn.pinned_in_active_read_ts)` to prevent double-decrement.)
     - On every `OnReadPoint` / `OnReadPoints` / `OnReadRange` / `CheckReadOnlyCommit`: if `R.ro_safe == true`, return `Status::Ok()` immediately in O(1) without touching any `TableSsiShard` or retaining predicate locks!
     - Expose `IsReadOnlySafe(uint64_t txn_id)` and counter `ro_safe_promotions()` for observability and deterministic testing.

### 4.3 `SequenceManager`: Lock-Free Atomic Lease Fast Path (`src/catalog/sequence_manager.{hpp,cpp}`, `src/catalog/catalog.cpp`)

Eliminate per-row `CatalogStore::snapshot_mu_`, global `SequenceManager::mu_`, `slot->mu`, and per-32/64-row synchronous `PutSys(sync_wal)` on `NextVal()` and `AllocateRowId()`:

1. **Sharded Lock-Free Slot Lookup**:
   - Replace the single global `SequenceManager::mu_` map lookup on hot `NextVal()` / `AllocateRowId()` with 64-shard `std::shared_mutex` (or RCU immutable slot pointer cache keyed by `seq_id` / `table_id`), storing `std::shared_ptr<AtomicSeqSlot>` directly.
   - `Catalog::NextVal(seq_id, ...)` and `Catalog::AllocateRowId(table_id, ...)` look up the committed `AtomicSeqSlot` directly via `SequenceManager` when `txn == nullptr` or the sequence/table has no uncommitted DDL overlay in `txn` (`!txn->HasMetaWrites()` — O(1) bool check!), bypassing `CatalogStore::VisibleAndCommittedSnapshots()` (`snapshot_mu_`) completely on the 99.9% OLTP insert fast path!
2. **ABA-Free Single-Word Packed Atomic Lease Allocation inside `AtomicSeqSlot`**:
   - Each slot stores:
     - `std::atomic<uint64_t> lease_state_{0};` packing `[version: 32 bits | remaining: 31 bits | active: 1 bit]` into ONE portable 64-bit atomic word (zero 128-bit CAS required!).
     - Atomic-relaxed payload fields immutable for a given `(version, active=1)`: `std::atomic<int64_t> lease_base_{0}`, `std::atomic<int64_t> lease_increment_{1}`, `std::atomic<uint32_t> lease_total_{0}` (using `std::atomic` with `memory_order_relaxed` eliminates C++ data races under TSan while incurring zero hardware barrier cost!).
     - `std::mutex refill_mu_` (acquired **strictly** on lease refill, `SetVal`, `AlterSequence`, `DropSequence`, `CYCLE` wrap, and `AcquireCommitLocks` `CommitLockGuard`!).
   - **Fast Path (`NextValFast` / `AllocateRowIdFast`)**:
     - Load `uint64_t s = lease_state_.load(std::memory_order_acquire);`.
     - Loop: if `!IsActive(s) || Remaining(s) == 0` -> break and fall back to `refill_mu_`!
     - Read `base = lease_base_.load(relaxed)`, `inc = lease_increment_.load(relaxed)`, `total = lease_total_.load(relaxed)`.
     - Attempt ONE single-word atomic CAS: `lease_state_.compare_exchange_weak(s, PackLease(ver, rem - 1, /*active=*/true), std::memory_order_acq_rel, std::memory_order_acquire)`.
     - Because `refill_mu_` ALWAYS flips `active = 0` + increments `ver` **before** modifying `lease_base_`/`lease_increment_`/`lease_total_` or `dropped`, and increments `ver` again before setting `active = 1`, a successful CAS on `(ver, rem, active=1)` **mathematically proves** the slot was neither dropped, altered, nor re-leased during our read! Return `base + static_cast<int64_t>(total - rem) * inc`! (**ZERO mutexes, ZERO RocksDB writes, ZERO ABA/TSan races!**)
   - **Lease Refill Path (Cold, Under `refill_mu_`)**:
     - Computes durable lease batch size (`count <= (1u << 30)`):
       - Internal `_rowid` (`AllocateRowId`): `kRowIdLeaseBatch = 1024` (up from `64` -> **16x fewer `PutSys(sync_wal)`**).
       - User sequences (`NextVal`): `lease_count = std::max<int64_t>(def.cache_size, config_.default_lease_batch)` where `default_lease_batch = 256` (configurable, clamped cleanly to `[min_value, max_value]` without overflowing `int64_t` or crossing a `CYCLE` boundary).
       - Note on PostgreSQL semantics: without a crash, `nextval()` returns exact contiguous values `1, 2, 3, ...`; on `SIGKILL`, up to `lease_count` values may be skipped (strictly monotonic, zero duplicates ever — matching PostgreSQL's WAL-logged sequence gap semantics).
     - Invalidates `lease_state_` (`active = 0, ver + 1`), persists new `lease_end` to `cf_sys` with `sync_wal`, updates `lease_base_` / `lease_increment_` / `lease_total_` (`relaxed`), reserves index `0` for the caller, publishes `lease_state_.store(PackLease(ver + 2, count - 1, count > 1), std::memory_order_release)`, and returns `base`.
   - **`SetVal` / `AlterSequence` / `DropSequence` / `AcquireCommitLocks` Linearizability**:
     - `AcquireCommitLocks` (`CommitLockGuard`) locks `refill_mu_` across target slots in ascending ID order and immediately stores `PackLease(cur_ver + 1, 0, /*active=*/false)` (`release`) before any mutation (`SetVal`, `AlterSequence`, `DropSequence`, `DropTable`), guaranteeing that every concurrent fast-path caller fails its single-word CAS and serializes cleanly on `refill_mu_`!

---

## 5. Subsystem 4: Real `SIGKILL` Crash-Recovery Harness

Add a dedicated, automated C++ subprocess `SIGKILL` integration suite (`tests/integration/sigkill_crash_recovery_test.cpp`, registered in CTest) using POSIX `fork()` + `kill(pid, SIGKILL)` + `waitpid()` against real `Database::Open()` / `RocksEngine::Open()` on temporary data directories:

1. **Scenario 1 — Mid-Group-Commit `SIGKILL` (`sync_wal=true`, Pipelined 3-Stage Commit)**:
   - Child spawns 8 concurrent writer threads executing `sync_wal=true` transactions (updating paired account balances `sum = const` and writing each acknowledged commit ID to an unbuffered pipe to parent **strictly after** `txn.Commit()` returns `OK`).
   - Parent receives acknowledged IDs, waits for active pipeline throughput, sends `SIGKILL` (`kill -9`) mid-flight, reopens `Database::Open()`, and asserts:
     - **100% Durability**: EVERY acknowledged committed transaction is present;
     - **100% Atomicity**: NO torn transaction (total balance invariant holds exactly, PK and secondary indexes match 1:1).
2. **Scenario 2 — Mid-Large-Txn Chunked Pre-Write `SIGKILL` (Both `Put` & `Delete`)**:
   - Pre-populates a table with initial rows (`v0`), configures `commit_chunk_bytes = 64 KiB`, and starts a large multi-chunk transaction performing both `UPDATE`/`INSERT` and `DELETE` mutations across multiple chunks.
   - Child uses `TxnManager::SetLargeTxnChunkHook` to `raise(SIGKILL)` after Chunk `1` is flushed to RocksDB (with `pending_large_txn:<ts>:0` written in `cf_sys`, before final chunk bumps `meta:last_commit_ts`).
   - Parent reopens `Database::Open()` and asserts:
     - `pending_large_txn:*` is completely cleaned up from `cf_sys`;
     - **Every pre-existing row retains its exact `v0` value** (including rows that Chunk 1 `UPDATE`d OR `DELETE`d!), and **zero** Chunk-1 `INSERT` rows are visible;
     - Subsequent commits succeed cleanly and advance timestamps monotonically.
   - **Sub-scenario 2b (Idempotent Double-Crash)**: Inject a second `SIGKILL` during recovery rollback itself (via recovery hook) and verify the third open still recovers 100% intact!
3. **Scenario 3 — Mid-Transactional DDL `SIGKILL` (`cf_meta` + `cf_data` + `cf_index` + `cf_sys`)**:
   - Child runs transactional `CREATE TABLE`, `CREATE INDEX`, O(1) `TRUNCATE TABLE`, `ALTER TABLE`, `DROP TABLE` under `sync_wal=true` while reporting acknowledged DDL steps to parent; parent sends `SIGKILL` mid-stream.
   - Reopen verifies `Catalog` (`cf_meta`), row data (`cf_data`), secondary indexes (`cf_index`), and `DeferredDropQueue` (`cf_sys["gc_drop:*"]`) are 100% mutually consistent (zero orphan indexes, zero broken `storage_id` pointers, deferred drops reclaim cleanly on `VACUUM`).
4. **Scenario 4 — Mismatched `full_history_ts_low` Harmonization Across 3 UDT CFs**:
   - Child advances `full_history_ts_low` on `cf_data` strictly ahead of `cf_index`/`cf_meta` (simulating `SIGKILL` midway through `AdvanceFullHistoryTsLow()` via test hook / `RocksEngineTestAccess`) and `SIGKILL`s before `cf_meta` catches up.
   - Reopen verifies `RocksEngine::Open()` harmonizes all 3 UDT CFs to `max(data, index, meta)` and `TxnManager` recovers `visible_ts >= FullHistoryTsLow()` so post-restart queries and commits succeed without RocksDB `InvalidArgument`.
5. **Scenario 5 — Mid-Sequence Lease Rollover `SIGKILL`**:
   - Child rapidly allocates `nextval()` and `_rowid` across multiple lease boundaries, writing each returned ID to pipe, then receives `SIGKILL`.
   - Reopen allocates new `nextval()` and `_rowid` values and asserts **strict monotonicity** (`post_crash_id > max_pre_crash_id`, zero duplicate IDs ever, zero PK collisions on keyless tables).
6. **Scenario 6 — Orphaned `.spill` File Cleanup After `SIGKILL`**:
   - Child starts an uncommitted large transaction that spills multiple `.spill` files into `<data_dir>/tmp` (verified present on disk via pipe signal), then receives `SIGKILL`.
   - Reopen verifies `Database::Open()` removes 100% of orphaned `.spill` files (`tmp/` is empty) and `SpillEngine` reports zero leaked bytes.

---

## 6. Layer Boundaries, Testing & Verification Plan

### 6.1 CMake & Layer Boundary Verification
- New source files:
  - `src/txn/change_stream.{hpp,cpp}` -> added to `rocksql_txn` (`src/txn/CMakeLists.txt`).
  - `tests/integration/sigkill_crash_recovery_test.cpp` -> added to `tests/CMakeLists.txt`.
- Layer DAG check (`python3 scripts/check_layer_deps.py`): MUST remain `0` SCCs with zero upward leaks (`storage` has no `txn`/`catalog`, `txn` has no `catalog`).

### 6.2 Verification Matrix
- **Unit & Integration Tests (All 3 Builds: `build`, `build-asan`, `build-tsan`, `0` warnings)**:
  1. `txn_mvcc_test` / new pipelined-commit & `ChangeStream` tests: Stage 1/2/3 overlap, `SyncWAL` coalescing counter verification, SSI serialization gate, zero-subscriber fast path, ring eviction + `RESYNC_REQUIRED`.
  2. `large_txn_spill_test` / chunked pre-write tests: `> 256 MiB` (and scaled `commit_chunk_bytes = 64 KiB`) multi-chunk commit with bounded RAM, mid-chunk runtime I/O rollback for both `Put` & `Delete`, `53400` cap enforcement when explicitly configured.
  3. `ddl_test` / O(1) `TRUNCATE` tests: O(1) latency on 100K-row table (zero `BufferDelete` calls), `BEGIN; TRUNCATE; INSERT; SAVEPOINT; ROLLBACK TO SAVEPOINT;`, concurrent `REPEATABLE READ` reading pre-truncate snapshot, `DROP TABLE` / `CREATE INDEX` / `PointPlan` / `PlanCache` invalidation after `TRUNCATE`, `ChangeOp::TRUNCATE` delivery on `ChangeStream`, deferred drop physical reclamation on `VACUUM`.
  4. `catalog_test` / unique index backfill merge-dedup test: spilled unique index creation detecting `23505` and succeeding on unique keys with zero `stmt_spill_.Contains()` probes.
  5. `lock_manager_test`: fast-path weak MDL zero-`KeyShard` path + strong MDL lazy transfer + `pg_locks` visibility + row-lock memory tracking + non-blocking row-to-table escalation (success when uncontended, skip when contended, WFG deadlock detection against escalated holder, savepoint retention).
  6. `ssi_manager_test`: scoped deferrable waiter pruning (committed txns `< min_waiter_ts` pruned while waiter blocks), `RO_SAFE` promotion + `SIRead` lock release for non-deferrable `SERIALIZABLE READ ONLY` OLAP.
  7. `sequence_test`: high-concurrency multi-thread lock-free `NextVal` / `AllocateRowId` throughput & monotonicity, `SetVal` / `AlterSequence` / `CYCLE` linearizability.
  8. `sigkill_crash_recovery_test`: all 6 real `SIGKILL` scenarios passing deterministically (note: `fork()` + ASan/TSan caveat — run `sigkill_crash_recovery_test` in Release/Debug `build` and guard or run cleanly under ASan/TSan).
- **Full Regression Suite**:
  - Full non-E2E CTest suite (`build`), targeted suites on `build-asan` & `build-tsan`, and full E2E pytest suite (`.venv/bin/pytest tests/e2e/ -v`).
