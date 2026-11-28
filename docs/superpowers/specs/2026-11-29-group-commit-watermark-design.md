# Phase 3.1: Commit Watermark Tracker & Leader-Follower Group Commit Design

**Date:** 2026-11-29
**Status:** Draft (Pending Builder Check & User Approval)
**Scope:** Refactor `TxnManager`'s single-mutex commit path into a Leader-Follower Group Commit pipeline backed by a decoupled `CommitWatermarkTracker`, eliminating single-thread `fsync` serialization under `sync_wal = true` while preserving strict MVCC snapshot isolation, `SERIALIZABLE` SSI soundness, transactional DDL atomicity, and crash-recovery monotonicity.

---

## 1. Intent & Why

Today `TxnManager::Commit()` acquires a single coarse `std::mutex commit_mutex_` and holds it across all four commit phases:
1. Per-key MVCC conflict checks (`23505` / `40001`), candidate `commit_ts` allocation, and `SsiManager::ValidateCommit()`.
2. Encoding a `rocksdb::WriteBatch` (including `cf_meta["meta:last_commit_ts"]`).
3. Executing `RocksEngine::WriteBatch(&batch, sync_wal_)`, which performs a blocking `fsync` on every single commit when `sync_wal = true`.
4. Publishing `global_ts_` and calling `SsiManager::FinalizeCommit()`.

Under `sync_wal = true` (the default durability setting), every concurrent write transaction pays a full serial disk `fsync` (~1–10 ms on SSD / macOS `F_FULLFSYNC`), capping write throughput to ~100–500 TPS regardless of CPU cores. Furthermore, timestamp allocation and timestamp visibility are fused into a single `global_ts_` counter, preventing future pipelining and leaving `Transaction::GetLatestCommittedRow()` seeking to `~UINT64_MAX` rather than a bounded published watermark.

### Goals
- **N-to-1 WAL `fsync` coalescing**: Merge concurrent read-write commits into a single atomic `rocksdb::WriteBatch` containing one monotonic `cf_meta["meta:last_commit_ts"]` update and one `fsync`.
- **Zero single-connection latency regression**: With default `group_commit_delay_us = 0`, an uncontended caller becomes Leader immediately and commits with zero sleeps and zero extra thread context switches.
- **Decoupled `CommitWatermarkTracker`**: Separate timestamp allocation (`alloc_ts_`) from contiguous published visibility (`visible_ts_`) with a lock-free `VisibleTs()` read path, preventing commit visibility gaps and bounding `GetLatestCommittedRow()`.
- **Full semantic preservation across all isolation levels**: Exact `23505` / `40001` conflict detection (including conflicts *between* transactions in the same batch), full `SERIALIZABLE` SSI correctness across same-batch transactions (2-txn Write Skew, 3-txn cycles, Fekete Read-Only Anomaly, `DEFERRABLE` safe snapshots), and intact transactional DDL / `CommitExternalBatch` atomicity.
- **Configurable knobs & lightweight observability**: Expose `group_commit_delay_us`, `group_commit_max_batch_size`, and `group_commit_max_batch_bytes` via `DbConfig` / CLI / env, plus atomic `CommitPipelineStats` on `TxnManager`.

### Non-Goals
- **No asynchronous / group-`SyncWAL` split after MemTable writes**: We deliberately do NOT write to RocksDB with `sync = false` and sync later (see Section 3).
- **No new SQL syntax or system views**: `CommitPipelineStats` is an in-process C++ struct for logging and tests; `pg_stat_database` integration is out of scope for 3.1.
- **No table-level MDL or worker-pool starvation changes**: Those belong to Phases 3.2 and 3.3.
- **No changes to on-disk key format or `meta:last_commit_ts` encoding**: Existing databases open and recover identically.

### Anti-Goals
- Never allow a failed `WriteBatch` (e.g., I/O error) to leak uncommitted MVCC rows into RocksDB's MemTable or advance `CurrentTimestamp()`.
- Never allow one conflicting transaction in a batch (`23505` / `40001`) to abort innocent sibling transactions in the same batch.
- Never allow a concurrent `Begin()` or `GetLatestCommittedRow()` to observe a commit visibility gap (`ts = N + 1` visible while `ts = N` is still in flight).
- Never introduce a lock-order inversion with `Catalog::schema_lock_`, `Catalog::cache_mu_`, `SsiManager::State::mu`, `ActiveTxnRegistry::mu`, or `LockManager::State::mu`.

---

## 2. Approaches Considered

### Approach A: Leader-Follower Coalesced `WriteBatch` Group Commit + `CommitWatermarkTracker` *(Selected)*
- Concurrent callers enqueue a `CommitRequest` onto `commit_queue_` under a short leaf mutex (`commit_queue_mu_`).
- If no Leader is active, the caller assumes the Leader role directly (zero thread hop). Subsequent callers become Followers and block on their per-request condition variable.
- The Leader drains waiting non-barrier DML requests up to `max_batch_size` / `max_batch_bytes` (stopping before any barrier request), validates them sequentially against RocksDB + an in-batch write index + `SsiManager`, merges all accepted transactions plus one `meta:last_commit_ts = max_ts` into **one** `rocksdb::WriteBatch`, calls `engine_->WriteBatch(&merged_batch, sync_wal_)` **once**, advances `CommitWatermarkTracker`, runs `SsiManager::FinalizeCommitBatch()`, hands off leadership to the next queued request if any, and wakes all Followers to perform post-commit cleanup (`LockManager::ReleaseAll`, `ActiveTxnRegistry::OnCommit`, `ApplyTxnOverlayCommit`) in parallel.
- **Trade-off**: CPU-side batch validation and disk `fsync` alternate per batch (only one Leader writes to RocksDB at a time), which is negligible because batch validation takes tens of microseconds while `fsync` takes milliseconds. In exchange, we get clean crash/error atomicity, zero MemTable rollback hazards, zero single-thread latency regression, and simple lifecycle with no background thread.

### Approach B: `WriteBatch(sync = false)` into MemTable + Separate Group `SyncWAL()` *(Rejected)*
- Validate and write to RocksDB with `sync = false`, then batch `db_->SyncWAL()` calls and advance `CommitWatermarkTracker`.
- **Why rejected**: Once RocksDB `Write(sync = false)` succeeds, mutations are irreversibly live in RocksDB's MemTable and OS page cache. If `SyncWAL()` subsequently fails, the engine cannot roll back those MemTable entries, violating atomicity/durability and risking subsequent conflict checks observing failed writes. Out-of-order WAL writes can also regress `meta:last_commit_ts`.

### Approach C: Dedicated Background Committer Thread *(Rejected)*
- Same batch coalescing as Approach A, executed by a permanent background thread owned by `TxnManager`.
- **Why rejected**: Adds 2 thread context switches on every single-connection/low-concurrency commit (worker → committer → worker) and requires thread shutdown/drain coordination, with no meaningful throughput advantage over Leader-Follower at high concurrency.

---

## 3. Global Lock Hierarchy & Concurrency Invariants

Phase 3.1 removes `TxnManager::commit_mutex_` and preserves a strict acyclic lock hierarchy:

```text
Catalog::schema_lock_ (SharedGate)
  -> Catalog::cache_mu_
    -> [Commit Pipeline Active Leader Role]   (logical mutual exclusion, not held across sleeps)
      -> SsiManager::State::mu
        -> ActiveTxnRegistry::mu              (leaf)
      -> CommitWatermarkTracker::mu_          (leaf)

Independent leaf mutexes (never nested with any of the above or each other):
  - TxnManager::commit_queue_mu_              (protects queue, active_leader_, delay wait)
  - CommitRequest::mu                         (per-request completion cv wait)
  - LockManager::State::mu
  - SessionActivity::mu_
```

**Critical lock-order rules:**
1. `Catalog::PrepareTxnOverlayCommit()` MUST still execute strictly **before** entering the commit pipeline.
2. `Catalog::ApplyTxnOverlayCommit()` MUST still execute strictly **after** releasing the active Leader role (never while acting as Leader or holding `commit_queue_mu_`).
3. `commit_queue_mu_` is NEVER held across MVCC validation, `SsiManager` calls, `CommitWatermarkTracker` calls, or `engine_->WriteBatch()`.
4. `LockManager::ReleaseAll()` MUST still execute strictly **after** `visible_ts_` is published AND `SsiManager::FinalizeCommitBatch()` has completed, so woken row-lock waiters always observe committed rows in RocksDB, `CurrentTimestamp()`, `GetLatestCommittedRow()`, and `SsiManager`.

---

## 4. Detailed Component Design

### 4.1 `CommitWatermarkTracker` (`src/txn/commit_watermark_tracker.hpp`, `.cpp`)

Decouples timestamp allocation (`alloc_ts_`) from the largest contiguous published timestamp (`visible_ts_`). Owned via `std::shared_ptr<CommitWatermarkTracker>` by `TxnManager` and shared with `Transaction` instances (safe regardless of destruction order, matching `ActiveTxnRegistry` / `LockManager` / `SsiManager`).

```cpp
class CommitWatermarkTracker {
 public:
  explicit CommitWatermarkTracker(uint64_t initial_ts = 0) noexcept;

  // Lock-free acquire read of the largest contiguous committed timestamp.
  [[nodiscard]] uint64_t VisibleTs() const noexcept {
    return visible_ts_.load(std::memory_order_acquire);
  }

  // Returns the highest timestamp allocated so far (for diagnostics/tests).
  [[nodiscard]] uint64_t AllocatedTs() const noexcept;

  // Atomically allocates `count` contiguous timestamps `[first_ts, first_ts +
  // count - 1]` (`count >= 1`), recording the span as in-flight. Fails with
  // INTERNAL_ERROR if `count == 0` or allocation would overflow `uint64_t`.
  [[nodiscard]] Result<uint64_t> AllocateBatch(uint64_t count = 1);

  // Marks `[first_ts, first_ts + count - 1]` settled (either durably committed
  // or settled as an empty aborted hole) and advances `visible_ts_` across all
  // contiguous settled spans starting at `visible_ts_ + 1`. Returns the new
  // `visible_ts_`.
  uint64_t Complete(uint64_t first_ts, uint64_t count = 1);

  // Rewinds `[first_ts, first_ts + count - 1]` when a tail allocation failed
  // before writing anything to RocksDB (`first_ts + count - 1 == alloc_ts_`),
  // reclaiming those timestamps without advancing `visible_ts_`. If another
  // span was already allocated beyond it (non-tail in pipelined callers),
  // settles the span as an empty hole via `Complete()` so later commits are
  // never permanently stalled.
  void RollbackOrSettle(uint64_t first_ts, uint64_t count = 1);
};
```

**Internal representation:**
- `std::atomic<uint64_t> visible_ts_{initial_ts}`
- `mutable std::mutex mu_`
- `uint64_t alloc_ts_ = initial_ts`
- `std::map<uint64_t, SpanState> in_flight_` keyed by `first_ts`, where `SpanState` holds `{uint64_t count; bool completed;}`.
- On `Complete(first_ts, count)`: marks `it->second.completed = true`, then drains from `in_flight_.begin()` while `it->first == next_visible && it->second.completed`, advancing `next_visible += it->second.count` and erasing drained spans; finally stores `visible_ts_.store(next_visible - 1, std::memory_order_release)`.
- **Invariant**: `visible_ts_ <= alloc_ts_` always, and for every `ts <= visible_ts_`, `ts` is either durable in RocksDB or a settled empty hole.

### 4.2 Configuration & Observability (`src/common/config.hpp`, `src/server/cli_config.cpp`, `src/txn/txn_manager.hpp`)

Add a dedicated `GroupCommitConfig` struct (or fields directly in `DbConfig` mapped into `GroupCommitConfig` passed to `TxnManager`):

```cpp
struct GroupCommitConfig {
  // Optional microsecond wait window for a Leader to accumulate additional
  // concurrent writers before sealing a batch. Default 0 = pure natural
  // backlog coalescing with zero extra single-connection latency.
  uint64_t delay_us = 0;

  // Maximum number of DML transactions coalesced into one WriteBatch.
  // Clamped to >= 1.
  uint32_t max_batch_size = 64;

  // Soft byte ceiling on estimated key+value payload per coalesced WriteBatch.
  // A single transaction exceeding this ceiling still commits alone as a 1-txn
  // batch. Clamped to >= 1.
  uint64_t max_batch_bytes = 4ULL * 1024ULL * 1024ULL;  // 4 MiB
};
```

In `DbConfig` ([src/common/config.hpp](file:///Users/by291/devel/cpp/rocksql/src/common/config.hpp)):
- `uint64_t group_commit_delay_us = 0;`
- `uint32_t group_commit_max_batch_size = 64;`
- `uint64_t group_commit_max_batch_bytes = 4ULL * 1024ULL * 1024ULL;`

In `ParseServerConfig` ([src/server/cli_config.cpp](file:///Users/by291/devel/cpp/rocksql/src/server/cli_config.cpp)):
- `--group-commit-delay-us` (`ROCKSQL_GROUP_COMMIT_DELAY_US`), range `[0, 1000000]` (up to 1 second).
- `--group-commit-max-batch-size` (`ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE`), range `[1, 10000]`.
- `--group-commit-max-batch-bytes` (`ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES`), range `[1, 1024 * 1024 * 1024]`.

Update `TxnManager` constructor (preserving backward compatibility for existing callers/tests via default argument):
```cpp
explicit TxnManager(RocksEngine* engine, bool sync_wal = true,
                    GroupCommitConfig group_commit_config = {});
```

Wire `Database::Open()` ([src/server/database.cpp](file:///Users/by291/devel/cpp/rocksql/src/server/database.cpp)) to pass `GroupCommitConfig` from `DbConfig` into `TxnManager` and log the group-commit settings at `database_opened` INFO level.

**Lightweight pipeline statistics (`TxnManager::CommitPipelineStats`):**
```cpp
struct CommitPipelineStats {
  uint64_t total_batches = 0;       // Total durable WriteBatches submitted (DML + barrier)
  uint64_t coalesced_batches = 0;   // Batches containing >= 2 committed transactions
  uint64_t committed_txns = 0;      // Total durable transactions committed via pipeline
  uint64_t barrier_batches = 0;     // Solo barrier commits (DDL overlay + CommitExternalBatch)
  uint64_t max_batch_size = 0;      // High-water mark of committed txns in a single batch
  uint64_t failed_batches = 0;      // WriteBatch I/O failures
};
```
Exposed via `TxnManager::GetCommitPipelineStats() const noexcept` (backed by relaxed/acquire atomics, zero lock overhead on the hot path).

### 4.3 `TxnWriteBuffer::EstimatedWriteBytes()` (`src/txn/txn_write_buffer.{hpp,cpp}`)

Add an O(1) tracked byte estimate `committed_bytes_` (summing `logical_key.size() + value.size() + sizeof(uint64_t)` for every entry currently in `committed_`, updated on `CommitStatement`, `RollbackToSavepoint`, and `Clear`) exposed as:
```cpp
[[nodiscard]] size_t EstimatedWriteBytes() const noexcept {
  return committed_bytes_;
}
```
This lets the commit pipeline enforce `max_batch_bytes` in O(1) under `commit_queue_mu_` without scanning `committed_`, and directly prepares byte accounting for Phase 3.4.

### 4.4 Leader-Follower Group Commit Pipeline (`src/txn/txn_manager.{hpp,cpp}`)

#### Fast Paths Before Enqueue
Inside `TxnManager::Commit(Transaction* txn, Catalog* catalog)`:
1. Perform all existing precondition checks (null txn, `init_status_`, `ACTIVE`, no uncommitted statement writes, `READ_ONLY` defense-in-depth).
2. Extract `CatalogCommitPlan` via `catalog->PrepareTxnOverlayCommit(txn->txn_id_)` strictly before touching the commit pipeline.
3. If `txn->write_buffer_.Empty() && (!has_overlay || !plan.has_ddl_changes)`, take the existing lock-free `run_read_only_fast_path()` immediately.

#### Request Classification: Batchable DML vs Solo Barrier
- **Batchable DML (`is_barrier = false`)**: `!has_overlay && !txn->write_buffer_.Empty()`. Eligible to coalesce with other batchable DML requests into one `rocksdb::WriteBatch`.
- **Solo Barrier (`is_barrier = true`)**:
  - Transactional DDL (`has_overlay == true`), OR
  - `TxnManager::CommitExternalBatch(populate)`.
  Barrier requests ALWAYS execute solo on their own calling thread once promoted to the head of the queue. This guarantees:
  1. `DeleteRange` in a DDL transaction can never interleave with another transaction's `Put` in a merged `WriteBatch` (also future-proof for Phase 3.3 table-level MDL).
  2. `CommitExternalBatch`'s `populate` callback always runs on the caller's own thread.

#### Queueing, Leader Election & Handoff Protocol
Each caller stack-allocates a `CommitRequest` node (zero heap allocation per commit!) containing:
- Request inputs (`txn`, `is_barrier`, `estimated_bytes`)
- Synchronization (`std::mutex mu`, `std::condition_variable cv`, `enum class Role { FOLLOWER, LEADER, DONE } role = FOLLOWER`)
- Outputs (`Status status`, `uint64_t commit_ts = 0`, `bool bumped_ts = false`)

**Protocol:**
1. Lock `commit_queue_mu_`:
   - If `!active_leader_`:
     - Set `active_leader_ = true` and `req.role = LEADER`. (Caller skips the queue completely — zero wait!)
   - Else:
     - Append `&req` to `commit_queue_`, update `queued_dml_count_` / `queued_dml_bytes_` (if `!req.is_barrier`).
     - If the current Leader is sleeping inside `delay_us` and (`req.is_barrier` || `queued_dml_count_ + 1 >= max_batch_size` || `queued_dml_bytes_ >= max_batch_bytes`), notify `leader_wait_cv_`.
     - Unlock `commit_queue_mu_`, then wait on `req.cv` under `req.mu` until `req.role != FOLLOWER`.
2. If woken with `req.role == DONE`:
   - The previous Leader already validated, persisted, published `visible_ts_`, and ran `SsiManager::FinalizeCommitBatch()` for this request!
   - If `!req.status.ok()`, return `req.status`.
   - Execute parallel post-commit cleanup on this caller's thread:
     ```cpp
     txn->state_ = Transaction::State::COMMITTED;
     if (lock_manager_) {
       lock_manager_->ReleaseAll(txn->txn_id_);
     }
     registry_->OnCommit(txn->txn_id_, req.commit_ts);
     return Status::Ok();
     ```
3. If entering/woken with `req.role == LEADER`:
   - **If `req.is_barrier`**: Execute solo (DDL overlay commit or `CommitExternalBatch`), then call `ReleaseOrHandoffLeader()`, then run post-commit cleanup (`ApplyTxnOverlayCommit`, `ReleaseAll`, `OnCommit`/`Unregister`).
   - **If `!req.is_barrier` (DML Group Commit)**:
     1. **Optional delay window**: If `delay_us > 0`, lock `commit_queue_mu_` and wait on `leader_wait_cv_` until `now + delay_us` OR `commit_queue_` hits `max_batch_size - 1` OR `req.estimated_bytes + queued_dml_bytes_ >= max_batch_bytes` OR front/any queued item is a barrier.
     2. **Drain batch**: Under `commit_queue_mu_`, form `batch = {&req}` and pop from the front of `commit_queue_` while `!commit_queue_.empty()` AND `!front->is_barrier` AND `batch.size() < max_batch_size` AND (`batch_bytes + front->estimated_bytes <= max_batch_bytes`). Unlock `commit_queue_mu_`.
     3. **Validate & build merged `WriteBatch`** (Section 4.5).
     4. **Execute `engine_->WriteBatch(&merged_batch, sync_wal_)`** (if `accepted_count > 0`).
     5. **Publish or rollback** (Section 4.6):
        - On success: `watermark_->Complete(first_ts, accepted_count)` → `ssi_manager_->FinalizeCommitBatch(...)` → update `CommitPipelineStats`.
        - On `WriteBatch` error: `ssi_manager_->CancelPendingCommits(...)` → `watermark_->RollbackOrSettle(first_ts, accepted_count)` → update `failed_batches`.
     6. **Handoff leadership BEFORE waking Followers (or immediately alongside)**:
        Call `ReleaseOrHandoffLeader()` so the next waiting Leader starts draining the next batch immediately while current Followers wake up and run parallel post-commit cleanup!
        - `ReleaseOrHandoffLeader()`: lock `commit_queue_mu_`. If `commit_queue_.empty()`, set `active_leader_ = false` and unlock. Otherwise pop `next_leader = commit_queue_.front()`, unlock `commit_queue_mu_`, lock `next_leader->mu`, set `next_leader->role = LEADER`, unlock, and `next_leader->cv.notify_one()`.
     7. **Notify Followers**: For each follower `f` in `batch[1..]`, lock `f->mu`, store `f->status` / `f->commit_ts`, set `f->role = DONE`, unlock, `f->cv.notify_one()`.
     8. **Leader's own post-commit cleanup**: If `req.status.ok()`, set `COMMITTED`, `lock_manager_->ReleaseAll(txn->txn_id_)`, `registry_->OnCommit(txn->txn_id_, req.commit_ts)`. Return `req.status`.

**Lifetime safety guarantee**: A Follower's stack-allocated `CommitRequest` stays alive until `req.cv.wait` observes `req.role != FOLLOWER`, which only happens AFTER the Leader finishes writing `req.status` / `req.commit_ts` / `req.role` under `req.mu` and unlocks `req.mu`. Calling `cv.notify_one()` while holding `req.mu` (or copying/holding `req.mu` before notify — wait: calling `notify_one()` **while holding `req.mu`** or ensuring the waiter cannot destroy `req` before `notify_one()` completes!) is critical in C++!
> **Important C++ Lifetime Rule**: Because `CommitRequest` lives on the Follower's stack, calling `f->cv.notify_one()` AFTER `f->mu.unlock()` has a classic use-after-free race if the Follower wakes spuriously, sees `role != FOLLOWER`, and destroys `f` before `notify_one()` executes. Therefore, the Leader MUST either invoke `f->cv.notify_one()` **while holding `f->mu`** (safe and standard for stack-allocated condvars) OR store `CommitRequest` in a `std::shared_ptr`. Holding `f->mu` across `notify_one()` is zero-allocation and 100% UAF-free.

### 4.5 Same-Batch Conflict Detection & Merged `WriteBatch` Assembly

Within Step 3 (Leader validating `batch[0..k-1]` sequentially):
- Allocate ONE RocksDB `NewDataIterator()` reused across the entire batch (amortizing iterator allocation).
- Maintain an in-batch latest-write overlay:
  ```cpp
  struct InBatchKeyState {
    uint64_t commit_ts = 0;
    bool is_tombstone = false;
  };
  std::unordered_map<std::string_view, InBatchKeyState> in_batch_writes;
  ```
  (Keys point into accepted `Transaction::write_buffer_` storage, which stays pinned and immutable on the Followers' stacks until the Leader notifies them!)
- Track `base_ts = watermark_->AllocatedTs()` (note: only the active Leader ever allocates from `watermark_`, so `base_ts` cannot move underneath the Leader!) and `uint64_t accepted_count = 0`.
- For each `CommitRequest* r` in `batch`:
  1. **MVCC conflict validation**: For each `(logical_key, entry)` in `r->txn->write_buffer_`:
     - First check `in_batch_writes.find(logical_key)`:
       - If found, the latest version is `{in_batch.commit_ts, in_batch.is_tombstone}` (no RocksDB `Seek` needed!).
       - Otherwise, `Seek(EncodeMvccKey(logical_key, UINT64_MAX))` in RocksDB (same as today; because only committed batches exist in RocksDB, this observes all prior durable commits).
     - Apply exact existing conflict rules:
       - If `!entry.is_delete && entry.intent == WriteIntent::INSERT`: fail with `23505` if latest exists and `!latest_is_tombstone`.
       - Else (`UPDATE_OR_DELETE` or delete): compute `conflict_ts` (`LookupWriteConflictTs` for `READ_COMMITTED`, else `r->txn->read_ts_`); fail with `40001` if latest exists and `latest_ts > conflict_ts`.
  2. If MVCC validation fails: record `r->status = validation_status`, leave `in_batch_writes` / `merged_batch` / `SsiManager` / `accepted_count` untouched, and `continue` to the next transaction in `batch`!
  3. **Candidate `commit_ts` & SSI validation**:
     - Check overflow (`base_ts == UINT64_MAX || accepted_count >= UINT64_MAX - base_ts`).
     - `candidate_ts = base_ts + accepted_count + 1`.
     - If `track_ssi`: build `written_keys_by_table` and call `ssi_manager_->ValidateCommit(r->txn->txn_id_, candidate_ts, written_keys_by_table, &ssi_prepared)`.
     - If `ValidateCommit` fails (`40001`): record `r->status = ssi_st`, leave `in_batch_writes` / `merged_batch` / `accepted_count` untouched, and `continue`!
  4. **Accept transaction into batch**:
     - Increment `accepted_count`.
     - Record `r->commit_ts = candidate_ts`.
     - Append all `(EncodeMvccKey(logical_key, candidate_ts), payload)` entries to `merged_batch` AND update `in_batch_writes[logical_key] = {candidate_ts, entry.is_delete}`.
- After scanning all `batch` members:
  - If `accepted_count == 0`: skip `watermark_->AllocateBatch`, skip `engine_->WriteBatch` (0 `fsync`s!), release/handoff Leader, notify Followers with their per-txn conflict errors.
  - If `accepted_count > 0`:
    - Call `auto first_ts_res = watermark_->AllocateBatch(accepted_count);` (guaranteed `first_ts == base_ts + 1`, `max_ts == base_ts + accepted_count`).
    - Append ONE single `merged_batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey, EncodeUint64BE(max_ts))`.
    - Run optional test hook `before_write_batch_hook_` (if installed).
    - Execute `engine_->WriteBatch(&merged_batch, sync_wal_)`.

### 4.6 Same-Batch `SsiManager` Extensions (`src/txn/ssi_manager.{hpp,cpp}`)

Because multiple `SERIALIZABLE` transactions in the same batch call `ValidateCommit` sequentially *before* any of them calls `FinalizeCommit`, `SsiManager` must treat earlier same-batch `committing == true` transactions as logically committed during validation:

1. **Extend `SsiTxn` pending fields** (all cleared in `FinalizeCommitLocked`, `CancelPendingCommits`, and `OnAbort`):
   - `std::vector<uint64_t> pending_new_in_conflicts;` — readers `R` with pending `R --rw--> this` discovered in `ValidateCommit`.
   - `std::vector<uint64_t> pending_txns_to_doom;` — active transactions scheduled to be doomed by `this`.
   - `uint64_t pending_min_committed_out_ts = std::numeric_limits<uint64_t>::max();` — effective `min_committed_out_ts` of `this` including earlier same-batch `committing` outgoing targets.
2. **Update `SsiManager::ValidateCommit(...)`**:
   - **Step 0 (Pending Doom Check)**: Reject (`40001`) if `txn.doomed` OR if `txn_id` appears in `p.pending_txns_to_doom` of any currently `committing` transaction `p`.
   - **Compute `effective_out_targets` and `effective_min_out_ts`** for `txn`: start from `txn.min_committed_out_ts`, and for every `committing` peer `p` whose `p.pending_new_in_conflicts` contains `txn_id`, include `p` as an outgoing target with `p.pending_commit_ts` (updating `effective_min_out_ts = std::min(effective_min_out_ts, p.pending_commit_ts)`).
   - **Step 1**: Unchanged — discovers `R --rw--> T` for all non-aborted, non-exempt `R` (including `committing` peers `P`!) with `R.read_ts < candidate_commit_ts`.
   - **Step 2 (Pattern A)**: Uses `effective_min_out_ts` (instead of only `txn.min_committed_out_ts`). Catches same-batch 2-txn Write Skew (`T1 --rw--> T2 --rw--> T1`) and same-batch 3-txn cycles (`T1 --rw--> T2 --rw--> T3`) cleanly.
   - **Step 3 (Pattern B)**: Checks BOTH `txn.out_conflicts` (already `COMMITTED`) AND all `committing` peers `p` in `effective_out_targets`: if `std::min(p.min_committed_out_ts, p.pending_min_committed_out_ts) != UINT64_MAX`, reject (`40001`).
   - **Step 4 (Pattern C)**: For each `t2_id` in `prepared->new_in_conflicts`, treat `t2` as committed if `t2.state == COMMITTED || t2.committing`. Inspect `t2.has_committed_rw_in_conflict`, `t2.in_conflicts`, AND `t2.pending_new_in_conflicts`. For each `t1` found (excluding ReadOnly `t1`): if `t1.state == COMMITTED || t1.committing`, reject (`40001`); else (`ACTIVE && !committing`), add `t1_id` to `prepared->txns_to_doom`.
   - **On pass**: Populate `txn.committing = true`, `txn.pending_commit_ts = candidate_commit_ts`, `txn.pending_written_keys_by_table`, `txn.pending_dropped_table_ids`, `txn.pending_new_in_conflicts = prepared->new_in_conflicts`, `txn.pending_txns_to_doom = prepared->txns_to_doom`, `txn.pending_min_committed_out_ts = effective_min_out_ts`. On failure (`40001`), leave `state_->txns` **100% unmutated**.
3. **Update `SsiManager::OnReadOnlyCommit(...)`**:
   - In the existing `t2.committing` Fekete-window loop, check `const uint64_t eff_out = std::min(t2.min_committed_out_ts, t2.pending_min_committed_out_ts);` so a read-only commit racing during `WriteBatch` sees same-batch chained out-conflicts as well.
4. **Add `SsiManager::FinalizeCommitBatch(std::vector<SsiBatchCommitItem> items)`**:
   - Acquires `state_->mu` **once**, runs `FinalizeCommitLocked` for each item in ascending `commit_ts` order (preserving exact link/reconcile/doom semantics), runs `CleanupCommittedLocked(*state_)` **once**, unlocks `state_->mu`, and calls `state_->cv.notify_all()` **once**.
   - Retain existing single-item `FinalizeCommit(...)` as a thin wrapper (or delegate to `FinalizeCommitLocked`) so all existing `ssi_manager_test.cpp` unit tests keep working cleanly.
5. **Add `SsiManager::CancelPendingCommits(const std::vector<uint64_t>& txn_ids)`**:
   - Acquires `state_->mu` once, aborts/erases each failed committing txn (mirroring existing `WriteBatch`-failure `OnAbort` behavior), runs `CleanupCommittedLocked`, unlocks, and notifies `cv`.

### 4.7 Visibility Tightening: `Transaction::GetLatestCommittedRow()`

Update `Transaction` to hold `std::shared_ptr<CommitWatermarkTracker> watermark_` (injected by `TxnManager::Begin`).
In `Transaction::GetLatestCommittedRow(std::string_view logical_key)` ([src/txn/txn_manager.cpp](file:///Users/by291/devel/cpp/rocksql/src/txn/txn_manager.cpp#L279-L345)):
- Read `const uint64_t visible_ts = watermark_ ? watermark_->VisibleTs() : std::numeric_limits<uint64_t>::max();`
- Seek to `KeyCodec::EncodeMvccKey(logical_key, visible_ts)` instead of `UINT64_MAX`, and reject any decoded entry with `decoded_lk != logical_key || commit_ts > visible_ts`.
- Because `LockManager::ReleaseAll()` runs strictly after `watermark_->Complete()`, woken row-lock waiters under `READ COMMITTED` EPQ and `REPEATABLE READ` / `SERIALIZABLE` conflict re-checks are guaranteed by happens-before to observe `visible_ts >= holder.commit_ts`, while never peeking at unpublished in-flight versions.

### 4.8 Crash Recovery & Failure Semantics

- **Crash before `engine_->WriteBatch(&merged_batch, sync_wal_)` completes**: RocksDB WAL replay recovers none of the batch; `cf_meta["meta:last_commit_ts"]` remains at the previous batch's `max_ts`.
- **Crash after `engine_->WriteBatch(&merged_batch, sync_wal_)` completes**: RocksDB WAL atomically replays all accepted transactions in the batch together with `meta:last_commit_ts = max_ts`. On restart, `TxnManager` initializes `CommitWatermarkTracker(recovered_ts)` so `VisibleTs() == AllocatedTs() == recovered_ts`.
- **Runtime `WriteBatch` error (e.g., I/O failure)**: No data enters RocksDB MemTable; Leader calls `ssi_manager_->CancelPendingCommits(...)` and `watermark_->RollbackOrSettle(first_ts, accepted_count)`, leaving `visible_ts_` unchanged and returning the error status to all accepted members of the failed batch (rejected members keep their own `23505` / `40001` status).

### 4.9 Deterministic Test Hooks

To test group formation and failure rollback deterministically without flaky sleeps, expose two test-only hooks on `TxnManager` (no-ops unless explicitly installed by tests):
- `SetBeforeWriteBatchHookForTest(std::function<Status(size_t batch_txn_count)> hook)`: invoked by the Leader right before `engine_->WriteBatch(...)` (with `commit_queue_mu_` unlocked). Allows tests to:
  - Hold Batch 1 right before `WriteBatch` until N concurrent threads are verified to be queued in `commit_queue_` (via `PendingCommitQueueSizeForTest()`), then release Batch 1 so Batch 2 is deterministically guaranteed to coalesce all N threads into ONE batch!
  - Inject a deterministic I/O failure on a multi-transaction batch to verify `RollbackOrSettle`, `CancelPendingCommits`, and zero `visible_ts_` advance.
- `PendingCommitQueueSizeForTest() const`: returns current `commit_queue_.size()` under `commit_queue_mu_` for deterministic happens-before synchronization in tests.

---

## 5. Verification Strategy

1. **Unit Tests (`rocksql_unit_tests`)**:
   - New `tests/unit/commit_watermark_tracker_test.cpp`: sequential allocation, out-of-order completion holding `VisibleTs()` until gaps close, contiguous jump advancement, `RollbackOrSettle` tail rewind vs non-tail hole settling, `uint64_t` overflow boundary, multi-threaded stress.
   - Extend `tests/unit/ssi_manager_test.cpp`: same-batch 2-txn Write Skew, same-batch 3-txn cycles (Patterns A/B/C), same-batch pending-doom rejection, `OnReadOnlyCommit` racing against chained same-batch `committing` transactions, `FinalizeCommitBatch`, and `CancelPendingCommits`.
   - Extend `tests/unit/txn_write_buffer_test.cpp`: `EstimatedWriteBytes()` accuracy across `CommitStatement`, overwrites, deletes, `Savepoint` / `RollbackToSavepoint` / `ReleaseSavepoint`, and `Clear`.
   - Extend `tests/unit/logging_cli_test.cpp`: CLI/env/range validation for `--group-commit-delay-us`, `--group-commit-max-batch-size`, and `--group-commit-max-batch-bytes`.
   - Extend `tests/unit/txn_m1_test.cpp`: deterministic N-txn coalescing via `SetBeforeWriteBatchHookForTest` + `PendingCommitQueueSizeForTest`, same-batch `23505` & `40001` isolation (conflicting txn fails while innocent siblings commit in the same batch), `WriteBatch` failure rollback (`visible_ts_` unchanged, SSI cleaned up), `max_batch_size` / `max_batch_bytes` splitting, oversized single txn committing solo, `delay_us > 0` accumulation, and `GetLatestCommittedRow` bounded by `VisibleTs()`.
2. **Integration Tests (`rocksql_integration_tests`)**:
   - New `tests/integration/group_commit_test.cpp`:
     - Multi-session concurrent writes with `sync_wal = true` verifying `coalesced_batches > 0`, `total_batches < committed_txns`, zero lost updates, and crash-reopen recovery of `CurrentTimestamp()` and all rows.
     - Concurrent `READ COMMITTED` / `REPEATABLE READ` / `SERIALIZABLE` workloads (including same-batch Write Skew and Fekete Read-Only Anomaly) under active Group Commit.
     - Concurrent DML mixed with transactional DDL (`CREATE/DROP TABLE|INDEX`) and non-transactional `CREATE INDEX` (`CommitExternalBatch`) verifying barrier ordering and zero deadlock.
3. **Live TCP E2E Tests (`e2e_pytest`)**:
   - New `tests/e2e/test_group_commit.py`: spawns `rocksql-server --sync-wal=true` with `--group-commit-delay-us` / `--group-commit-max-batch-size`, runs concurrent `psycopg` client connections performing overlapping and disjoint transactions across `READ COMMITTED` / `REPEATABLE READ` / `SERIALIZABLE`, restarts the server, and verifies durable recovery.

---

## 6. Left to the Builder

- Exact helper decomposition inside `txn_manager.cpp` (e.g., private methods `ExecuteDmlGroupBatch`, `ExecuteBarrierDmlDdl`, `ReleaseOrHandoffLeader`).
- Exact placement of `GroupCommitConfig` (either in `common/config.hpp` included by `txn_manager.hpp`, or in `txn_manager.hpp` constructed from `DbConfig` in `Database::Open`).
- Formatting of the `database_opened` log line fields for the new group-commit config parameters.
