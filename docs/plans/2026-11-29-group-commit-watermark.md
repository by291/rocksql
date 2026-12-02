# Phase 3.1: Commit Watermark Tracker & Leader-Follower Group Commit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `TxnManager`'s single-mutex serial commit path with a decoupled `CommitWatermarkTracker` and Leader-Follower coalesced-`WriteBatch` Group Commit pipeline so concurrent `sync_wal = true` transactions share a single `fsync` while preserving MVCC snapshot isolation, `SERIALIZABLE` SSI soundness, transactional DDL atomicity, and crash-recovery monotonicity.

**Architecture:** Introduce a standalone `CommitWatermarkTracker` separating monotonic timestamp allocation (`alloc_ts_`) from contiguous lock-free visibility (`visible_ts_`), extend `SsiManager` so `ValidateCommit` / `FinalizeCommitBatch` / `CancelPendingCommits` handle multiple concurrent `SERIALIZABLE` transactions inside one batch atomically, and replace `TxnManager::commit_mutex_` with a stack-allocated `CommitRequest` queue where the active Leader drains non-barrier DML commits (up to configurable batch size/bytes and optional microsecond delay), validates them against RocksDB + an in-batch write overlay, persists one merged `rocksdb::WriteBatch` + one `meta:last_commit_ts`, advances the watermark, hands off leadership, and lets Followers run post-commit cleanup in parallel. Transactional DDL (`has_overlay`) and `CommitExternalBatch` run as solo barrier commits on their own calling threads.

**Tech Stack:** C++20, RocksDB 11.8.1, CLI11, spdlog, fmt, GoogleTest (`rocksql_unit_tests`, `rocksql_integration_tests`), pytest + psycopg3 (`e2e_pytest`), ruff.

**Spec:** [2026-11-29-group-commit-watermark-design.md](file:///Users/by291/devel/cpp/rocksql/docs/superpowers/specs/2026-11-29-group-commit-watermark-design.md)

## Global Constraints

- Work directly on `main`; do not switch branches.
- Compile with `-Wall -Wextra -Wpedantic` producing **0 warnings** across all targets (`rocksql_core`, `rocksql-server`, `rocksql_unit_tests`, `rocksql_integration_tests`, `sqllogictest_suite`).
- Code style: separate logical phases/blocks with clean blank lines and write detailed educational comments explaining *why* (lock ordering, concurrency invariants, visibility/crash guarantees).
- Preserve the strict global lock DAG: `Catalog::schema_lock_` -> `Catalog::cache_mu_` -> `[Active Leader Role]` -> `SsiManager::State::mu` -> `ActiveTxnRegistry::mu` (leaf); `[Active Leader Role]` -> `CommitWatermarkTracker::mu_` (leaf); `TxnManager::commit_queue_mu_`, `CommitRequest::mu`, `LockManager::State::mu`, and `SessionActivity::mu_` are independent leaf mutexes never nested with the above or each other.
- Never write uncommitted mutations to RocksDB with `sync = false` prior to `fsync`; failed `WriteBatch` calls must never leak entries into RocksDB MemTable or advance `CurrentTimestamp()`.
- Stack-allocated `CommitRequest` notifications MUST invoke `req.cv.notify_one()` while holding `req.mu` to eliminate use-after-free races on Follower wakeup.
- Config defaults & CLI ranges verbatim from spec: `group_commit_delay_us = 0` (`[0, 1000000]`, `ROCKSQL_GROUP_COMMIT_DELAY_US`), `group_commit_max_batch_size = 64` (`[1, 10000]`, `ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE`), `group_commit_max_batch_bytes = 4 MiB` (`[1, 1073741824]`, `ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES`).
- Keep `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` and `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` green, and lint/format Python E2E files with `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e`.

## Review Focus

- **Stack `CommitRequest` UAF on Follower wakeup:** Leader holds `req.mu` across `req.cv.notify_one()` so a Follower cannot wake spuriously, exit `Commit()`, and destroy `req` while `notify_one()` is still dereferencing `req.cv` (exercised under multi-threaded stress in Task 3 & Task 4).
- **All-rejected DML batch (`accepted_count == 0`):** Every transaction in a coalesced batch fails `23505`/`40001`; Leader skips `AllocateBatch(0)` and `WriteBatch`, leaves `visible_ts_` unchanged, and still hands off leadership cleanly (pinned in Task 3).
- **Oversized single transaction (`estimated_bytes > max_batch_bytes`) and `max_batch_size == 1`:** Must commit solo without stalling or starving subsequent queued transactions (pinned in Task 3).
- **Same-batch tombstone vs live-row `in_batch_writes` semantics:** `P1` deleting key `K` followed by `P2` inserting `K` in the same batch must succeed with distinct MVCC timestamps (`~ts2 < ~ts1`), whereas `P1` inserting `K` followed by `P2` inserting `K` must return `23505`, and `P2` updating/deleting `K` must return `40001` (pinned in Task 3).
- **Failed `WriteBatch` rollback on mixed batch (`SERIALIZABLE` + rejected sibling):** Rejected sibling keeps its `23505`/`40001`, accepted siblings receive the I/O error, `CommitWatermarkTracker::RollbackOrSettle` rewinds `alloc_ts_` without advancing `visible_ts_`, `SsiManager::CancelPendingCommits` clears `committing` state, and the next batch reuses the reclaimed timestamp cleanly (pinned in Task 3).

---

### Task 1: `CommitWatermarkTracker`, `TxnWriteBuffer::EstimatedWriteBytes()`, and Group Commit Config/CLI

**Files:**
- Create: `src/txn/commit_watermark_tracker.hpp`
- Create: `src/txn/commit_watermark_tracker.cpp`
- Modify: `src/txn/txn_write_buffer.hpp:200-271`
- Modify: `src/txn/txn_write_buffer.cpp:144-366`
- Modify: `src/common/config.hpp:15-76`
- Modify: `src/server/cli_config.cpp:54-112`
- Modify: `CMakeLists.txt:26-34,149-156`
- Test: `tests/unit/commit_watermark_tracker_test.cpp` (create)
- Test: `tests/unit/txn_write_buffer_test.cpp` (modify)
- Test: `tests/unit/logging_cli_test.cpp` (modify)

**Interfaces:**
- Consumes: `rocksql::Status`, `rocksql::Result<T>`, `rocksql::SqlState::INTERNAL_ERROR` from `common/status.hpp`.
- Produces:
  - `rocksql::CommitWatermarkTracker` in `src/txn/commit_watermark_tracker.hpp`:
    - `explicit CommitWatermarkTracker(uint64_t initial_ts = 0) noexcept;`
    - `[[nodiscard]] uint64_t VisibleTs() const noexcept;`
    - `[[nodiscard]] uint64_t AllocatedTs() const noexcept;`
    - `[[nodiscard]] Result<uint64_t> AllocateBatch(uint64_t count = 1);`
    - `uint64_t Complete(uint64_t first_ts, uint64_t count = 1);`
    - `void RollbackOrSettle(uint64_t first_ts, uint64_t count = 1);`
  - `size_t TxnWriteBuffer::EstimatedWriteBytes() const noexcept;` in `src/txn/txn_write_buffer.hpp`
  - `struct GroupCommitConfig { uint64_t delay_us = 0; uint32_t max_batch_size = 64; uint64_t max_batch_bytes = 4ULL * 1024ULL * 1024ULL; };` in `src/common/config.hpp`
  - `DbConfig::group_commit_delay_us`, `DbConfig::group_commit_max_batch_size`, `DbConfig::group_commit_max_batch_bytes` in `src/common/config.hpp` + CLI/env options in `src/server/cli_config.cpp`.

- [ ] **Step 1: Write failing unit tests for `CommitWatermarkTracker`, `TxnWriteBuffer::EstimatedWriteBytes()`, and Group Commit CLI/env options**
  - Create `tests/unit/commit_watermark_tracker_test.cpp` covering:
    - `InitialStateAndSequentialAllocation`: `initial_ts = 0` and `initial_ts = 42`, `AllocateBatch(1)` / `AllocateBatch(3)`, `VisibleTs()` remains unchanged until `Complete()`, then advances monotonically.
    - `OutOfOrderCompletionHoldsWatermarkUntilGapCloses`: allocate spans `[1,1]`, `[2,3]`, `[4,4]`; complete `[4,4]` and `[2,3]` -> `VisibleTs()` stays `0`; complete `[1,1]` -> `VisibleTs()` jumps straight to `4`.
    - `RollbackOrSettleRewindsTailWithoutAdvancingVisibleTs`: allocate `[11,13]` at tail -> `RollbackOrSettle(11, 3)` rewinds `AllocatedTs()` back to `10`, keeps `VisibleTs() == 10`, next `AllocateBatch(1)` returns `11`.
    - `RollbackOrSettleSettlesNonTailHole`: allocate `[11,12]` then `[13,13]`, complete `[13,13]` (`VisibleTs() == 10`), call `RollbackOrSettle(11, 2)` -> settles hole cleanly and advances `VisibleTs()` to `13`.
    - `RejectsZeroCountAndOverflow`: `AllocateBatch(0)` and overflowing `UINT64_MAX` return `INTERNAL_ERROR` without mutating state.
    - `MultiThreadedOutOfOrderStress`: 8 threads allocate and complete 200 spans each in shuffled order; verify final `VisibleTs() == AllocatedTs() == expected` and `VisibleTs() <= AllocatedTs()` throughout.
  - Extend `tests/unit/txn_write_buffer_test.cpp` with `EstimatedWriteBytesTracksCommitsOverwritesDeletesSavepointsAndClear` checking exact byte formula `logical_key.size() + value.size() + sizeof(uint64_t)` across `CommitStatement`, overwrites, deletes, `Savepoint` / `RollbackToSavepoint` / `ReleaseSavepoint`, and `Clear`.
  - Extend `tests/unit/logging_cli_test.cpp`: add `ROCKSQL_GROUP_COMMIT_DELAY_US`, `ROCKSQL_GROUP_COMMIT_MAX_BATCH_SIZE`, and `ROCKSQL_GROUP_COMMIT_MAX_BATCH_BYTES` to `ScopedClearRocksqlEnv`, and add tests verifying defaults (`0`, `64`, `4 MiB`), CLI flag parsing, env var fallback, and out-of-range rejection (`delay_us > 1000000`, `max_batch_size == 0` / `> 10000`, `max_batch_bytes == 0` / `> 1 GiB`).

- [ ] **Step 2: Register new source/test files in `CMakeLists.txt` and confirm build fails before implementation**
  - Add `src/txn/commit_watermark_tracker.cpp` to `rocksql_core` and `tests/unit/commit_watermark_tracker_test.cpp` to `rocksql_unit_tests` in `CMakeLists.txt`.
  - Run `cmake --build build --target rocksql_unit_tests` and verify compilation fails on missing `commit_watermark_tracker.hpp`, `EstimatedWriteBytes`, and `DbConfig` fields.

- [ ] **Step 3: Implement `CommitWatermarkTracker`, `TxnWriteBuffer::EstimatedWriteBytes()`, and `DbConfig` / `ParseServerConfig` group-commit options**
  - Implement `src/txn/commit_watermark_tracker.{hpp,cpp}` using `std::atomic<uint64_t> visible_ts_`, `std::mutex mu_`, `uint64_t alloc_ts_`, and `std::map<uint64_t, SpanState> in_flight_` per Spec Section 4.1.
  - Maintain `size_t committed_bytes_ = 0;` in `TxnWriteBuffer` via a tiny helper `EntryEstimatedBytes(key, entry) = key.size() + entry.value.size() + sizeof(uint64_t)` updated at every `committed_` insert/replace/erase/clear site (both fast path and savepoint undo path), plus debug `assert` invariant on empty/clear.
  - Add `GroupCommitConfig` and the three `DbConfig::group_commit_*` fields in `src/common/config.hpp` and parse/range-check them in `src/server/cli_config.cpp`.

- [ ] **Step 4: Build and run unit tests**
  - Build: `cmake --build build` (expect 0 errors, 0 warnings).
  - Run: `ctest --test-dir build -R "CommitWatermarkTrackerTest|TxnWriteBufferTest|LoggingCliTest" --timeout 30 --output-on-failure` (expect 100% PASS).

- [ ] **Step 5: Commit**
  - `git add CMakeLists.txt src/txn/commit_watermark_tracker.hpp src/txn/commit_watermark_tracker.cpp src/txn/txn_write_buffer.hpp src/txn/txn_write_buffer.cpp src/common/config.hpp src/server/cli_config.cpp tests/unit/commit_watermark_tracker_test.cpp tests/unit/txn_write_buffer_test.cpp tests/unit/logging_cli_test.cpp`
  - `git commit -m "feat(txn): add CommitWatermarkTracker, write-buffer byte accounting, and group commit config"`

---

### Task 2: Same-Batch `SsiManager` Validation, Batch Finalization & Pending Cancel

**Files:**
- Modify: `src/txn/ssi_manager.hpp:90-270`
- Modify: `src/txn/ssi_manager.cpp:396-727`
- Test: `tests/unit/ssi_manager_test.cpp` (modify)

**Interfaces:**
- Consumes: existing `SsiManager`, `SsiPreparedCommit`, `SsiTxn` in `src/txn/ssi_manager.{hpp,cpp}`.
- Produces:
  - `struct SsiBatchCommitItem` in `src/txn/ssi_manager.hpp`:
    ```cpp
    struct SsiBatchCommitItem {
      uint64_t txn_id = 0;
      uint64_t commit_ts = 0;
      std::unordered_map<uint32_t, std::vector<std::string>>
          written_keys_by_table;
      SsiPreparedCommit prepared;
      std::unordered_set<uint32_t> dropped_table_ids;
    };
    ```
  - `void SsiManager::FinalizeCommitBatch(std::vector<SsiBatchCommitItem> items);`
  - `void SsiManager::CancelPendingCommits(const std::vector<uint64_t>& txn_ids);`
  - Extended `SsiManager::ValidateCommit(...)` and `SsiManager::OnReadOnlyCommit(...)` supporting multiple concurrent `committing == true` transactions in the same batch while keeping single-commit `FinalizeCommit(...)` intact.

- [ ] **Step 1: Write failing unit tests in `tests/unit/ssi_manager_test.cpp`**
  - `SameBatchTwoTxnWriteSkewRejectsSecondAndPreservesFirst`: `T1` reads `x`, `T2` reads `y`; `ValidateCommit(T1, ts=6, writes={y})` passes; before finalizing `T1`, `ValidateCommit(T2, ts=7, writes={x})` returns `40001` leaving `T1` intact; `FinalizeCommitBatch({T1})` commits `T1` cleanly.
  - `SameBatchThreeTxnCyclePatternARejectsPivot`: `T1` active reads `y`, `T2` reads `z`, `T3` writes `z`; `ValidateCommit(T3, ts=6, writes={z})` passes; before finalizing `T3`, `ValidateCommit(T2, ts=7, writes={y})` detects `T1 --rw--> T2 --rw--> T3` and returns `40001` cleanly.
  - `SameBatchPatternCDoomsAndRejectsThirdTxnInSameBatch`: `T0` active reads `a`, `T1` reads `b` and writes `a`, `T2` writes `b`, `T0` also tries to commit in the same batch; `ValidateCommit(T1, ts=6)` passes, `ValidateCommit(T2, ts=7)` detects `T0 --rw--> T1 --rw--> T2` and schedules `T0` in `txns_to_doom`, then `ValidateCommit(T0, ts=8)` immediately returns `40001` via Step 0 pending-doom check.
  - `SameBatchPatternBRejectsWhenPendingOutTargetHasOutConflict`: `T3` already committed at `ts=5`, `T2` reads `T3`'s key (`T2 --rw--> T3`), `T2` passes `ValidateCommit(T2, ts=6)`, then `T1` (which read `T2`'s key) calls `ValidateCommit(T1, ts=7)` -> rejected via Pattern B on `committing` `T2`.
  - `ReadOnlyCommitCatchesFeketeAcrossSameBatchPendingChain`: `T3` (`ts=6`, committing) and `T2` (`ts=7`, committing with `T2 --rw--> T3`), active RO `R` (`read_ts = 6` or `T3` committed at `ts=5`, `T2` committing at `ts=7`, `R` at `read_ts=5`) calls `OnReadOnlyCommit` before `FinalizeCommitBatch` -> returns `40001`.
  - `FinalizeCommitBatchCommitsInOrderAndPrunesOnce`: validates 3 disjoint + chained txns, runs `FinalizeCommitBatch`, verifies all edges, `has_committed_rw_in_conflict`, `min_committed_out_ts`, and pruning to `TrackedTxnCount() == 0` once no active txns remain.
  - `CancelPendingCommitsCleansStateAndNotifiesDeferrableWaiter`: validates 2 txns, calls `CancelPendingCommits`, verifies both are removed cleanly, `TrackedTxnCount()` drops, and a waiting `AcquireSafeSnapshot` waiter wakes up immediately.

- [ ] **Step 2: Build and run new `SsiManagerTest` cases to verify they fail**
  - Run `cmake --build build --target rocksql_unit_tests && ctest --test-dir build -R "SsiManagerTest" --timeout 30 --output-on-failure` and confirm the new tests fail.

- [ ] **Step 3: Implement same-batch `SsiManager` extensions in `src/txn/ssi_manager.{hpp,cpp}`**
  - Add `pending_new_in_conflicts`, `pending_txns_to_doom`, and `pending_min_committed_out_ts` to `SsiTxn`.
  - Update `ValidateCommit` per Spec Section 4.6 (Step 0 pending doom check, effective outgoing conflicts/min_out_ts from earlier `committing` peers, Pattern A/B/C checks across both `COMMITTED` and `committing` peers, zero state mutation on `40001` error).
  - Update `OnReadOnlyCommit` to check `std::min(t2.min_committed_out_ts, t2.pending_min_committed_out_ts)`.
  - Extract `FinalizeCommitLocked(State&, ...)` helper, implement `FinalizeCommitBatch(std::vector<SsiBatchCommitItem>)` under one `state_->mu` lock + one `CleanupCommittedLocked` + one `cv.notify_all()`, delegate `FinalizeCommit(...)` to `FinalizeCommitLocked`, and implement `CancelPendingCommits(const std::vector<uint64_t>&)`.

- [ ] **Step 4: Build and run tests**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -R "SsiManagerTest" --timeout 30 --output-on-failure` (expect 100% PASS).

- [ ] **Step 5: Commit**
  - `git add src/txn/ssi_manager.hpp src/txn/ssi_manager.cpp tests/unit/ssi_manager_test.cpp`
  - `git commit -m "feat(ssi): support same-batch ValidateCommit, FinalizeCommitBatch, and CancelPendingCommits"`

---

### Task 3: Leader-Follower Group Commit Pipeline in `TxnManager`, Watermark-Bounded `GetLatestCommittedRow`, and `Database::Open` Wiring

**Files:**
- Modify: `src/txn/txn.hpp:45-55,187-191,226-251`
- Modify: `src/txn/txn_manager.hpp:1-178`
- Modify: `src/txn/txn_manager.cpp:1-1131`
- Modify: `src/server/database.cpp:54-97`
- Test: `tests/unit/txn_m1_test.cpp` (modify)

**Interfaces:**
- Consumes:
  - `CommitWatermarkTracker` (`VisibleTs`, `AllocatedTs`, `AllocateBatch`, `Complete`, `RollbackOrSettle`) from Task 1.
  - `TxnWriteBuffer::EstimatedWriteBytes()` from Task 1.
  - `GroupCommitConfig` and `DbConfig::group_commit_*` from Task 1.
  - `SsiBatchCommitItem`, `SsiManager::FinalizeCommitBatch`, `SsiManager::CancelPendingCommits` from Task 2.
- Produces:
  - `struct CommitPipelineStats` and `CommitPipelineStats TxnManager::GetCommitPipelineStats() const noexcept;` in `src/txn/txn_manager.hpp`
  - `explicit TxnManager(RocksEngine* engine, bool sync_wal = true, GroupCommitConfig group_commit_config = {});`
  - `void SetBeforeWriteBatchHookForTest(std::function<Status(size_t batch_txn_count)> hook);`
  - `[[nodiscard]] size_t PendingCommitQueueSizeForTest() const;`
  - Watermark-bounded `Transaction::GetLatestCommittedRow()` using `watermark_->VisibleTs()`.
  - `Database::Open` passing `GroupCommitConfig` from `DbConfig` to `TxnManager` and logging group-commit settings.

- [ ] **Step 1: Write failing unit tests in `tests/unit/txn_m1_test.cpp`**
  - `GroupCommitCoalescesConcurrentWritesDeterministically`: install `SetBeforeWriteBatchHookForTest` that holds Batch 1 until `PendingCommitQueueSizeForTest() == 4`, release Batch 1, verify Batch 2 coalesces all 4 waiting transactions into ONE `WriteBatch` (`coalesced_batches >= 1`, `max_batch_size == 4`, `total_batches == 2`, `committed_txns == 5`), all 5 rows are visible, and `CurrentTimestamp() == 5`.
  - `GroupCommitIsolatesSameBatchConflicts23505And40001`: queue 4 concurrent transactions in one batch where T1 inserts `k1`, T2 also inserts `k1` (`23505`), T3 updates an already-conflicting key (`40001`) or conflicts with T1 (`40001`), and T4 inserts disjoint `k4`; verify T1 and T4 commit in the SAME batch while T2 gets `23505` and T3 gets `40001`, with `CurrentTimestamp()` advancing by exactly `2` (no wasted timestamps for rejected txns).
  - `GroupCommitSameBatchDeleteThenInsertSucceeds`: pre-insert `k1`, then coalesce T1 (`DELETE k1`) and T2 (`INSERT k1` with new value) in the same batch; verify both commit cleanly at `ts1 < ts2` and reading `k1` returns T2's new value.
  - `GroupCommitAllRejectedBatchSkipsWriteBatchAndHandsOffLeader`: coalesce 2 conflicting transactions that both fail validation; verify `before_write_batch_hook` is NOT called for the rejected batch, `CurrentTimestamp()` does not advance, and a subsequent valid transaction commits cleanly.
  - `GroupCommitWriteBatchFailureRewindsWatermarkAndCleansSsi`: coalesce 2 `SERIALIZABLE` txns (plus 1 rejected sibling) and make `before_write_batch_hook` return `INTERNAL_ERROR`; verify rejected sibling keeps its `23505`/`40001`, accepted siblings receive `INTERNAL_ERROR`, `CurrentTimestamp()` stays unchanged, `failed_batches == 1`, `SsiManager::TrackedTxnCount()` drops cleanly after abort, and a subsequent commit gets the reclaimed timestamp.
  - `GroupCommitRespectsMaxBatchSizeMaxBatchBytesAndOversizedSoloTxn`: test `max_batch_size = 2` splitting 5 queued txns into batches of `2, 2, 1`, `max_batch_bytes` splitting batches cleanly, and a single transaction whose `EstimatedWriteBytes() > max_batch_bytes` committing solo without stalling subsequent txns.
  - `GroupCommitDelayUsAccumulatesConcurrentWriters`: configure `delay_us = 20000` (20ms), launch 2 writers staggered by 1ms, verify they coalesce into 1 batch.
  - `GroupCommitBarrierInterleavesCommitExternalBatchCleanly`: queue `[DML1, CommitExternalBatch, DML2]` behind a held Batch 1; verify `CommitExternalBatch` executes solo on its own calling thread (`barrier_batches >= 1`), `DML1` and `DML2` commit cleanly, and timestamps are strictly monotonic with no gaps.
  - `GetLatestCommittedRowBoundedByVisibleTs`: verify `GetLatestCommittedRow` does not observe any MVCC version with `commit_ts > CurrentTimestamp()` (writing a synthetic higher-ts MVCC key directly into `cf_data` via `RocksEngine::WriteBatch` without advancing `watermark_` must NOT be returned by `GetLatestCommittedRow`).

- [ ] **Step 2: Verify tests fail to compile before implementation**
  - Run `cmake --build build --target rocksql_unit_tests` and confirm failure on missing `GroupCommitConfig`, `GetCommitPipelineStats`, and test hooks.

- [ ] **Step 3: Implement Leader-Follower Group Commit pipeline in `src/txn/txn.hpp`, `src/txn/txn_manager.{hpp,cpp}`, and wire `src/server/database.cpp`**
  - Inject `std::shared_ptr<CommitWatermarkTracker> watermark_` into `Transaction` and bound `Transaction::GetLatestCommittedRow()` to `watermark_->VisibleTs()` (including `commit_ts > visible_ts` guard).
  - Replace `global_ts_` and `commit_mutex_` in `TxnManager` with `std::shared_ptr<CommitWatermarkTracker> watermark_`, `GroupCommitConfig group_commit_config_`, `commit_queue_mu_`, `leader_wait_cv_`, `std::deque<CommitRequest*> commit_queue_`, `bool active_leader_ = false`, `size_t queued_dml_count_ = 0`, `uint64_t queued_dml_bytes_ = 0`, and atomic pipeline counters.
  - Clamp `group_commit_config_.max_batch_size` and `max_batch_bytes` to `>= 1` in `TxnManager` constructor.
  - Implement stack-allocated `CommitRequest`, `AcquireLeadershipOrWait`, `ReleaseOrHandoffLeader`, `NotifyFollowerLocked` (holding `req.mu` across `cv.notify_one()`!), `ExecuteDmlGroupBatch` (with `in_batch_writes` map, reused RocksDB iterator, sequential MVCC + SSI validation, single merged `WriteBatch` + single `meta:last_commit_ts`, `Complete` / `FinalizeCommitBatch` or `CancelPendingCommits` / `RollbackOrSettle`), `ExecuteBarrierDdlCommit`, and `CommitExternalBatch` via solo barrier path.
  - Ensure `TxnManager::CurrentTimestamp()` returns `watermark_->VisibleTs()`, `Begin` / `SetTransactionCharacteristics` / `AcquireSafeSnapshot` / `BeginStatement` / `OldestActiveReadTs` all read `watermark_->VisibleTs()`.
  - Update `Database::Open()` in `src/server/database.cpp` to construct `GroupCommitConfig` from `config`, pass it to `TxnManager`, and log `group_commit_delay_us`, `group_commit_max_batch_size`, `group_commit_max_batch_bytes`.

- [ ] **Step 4: Build and run full unit + existing integration + SLT test suite**
  - `cmake --build build` (0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (expect 100% PASS across all existing + new unit/integration/SLT tests).

- [ ] **Step 5: Commit**
  - `git add src/txn/txn.hpp src/txn/txn_manager.hpp src/txn/txn_manager.cpp src/server/database.cpp tests/unit/txn_m1_test.cpp`
  - `git commit -m "feat(txn): implement Leader-Follower Group Commit pipeline and watermark-bounded reads"`

---

### Task 4: Multi-Session Integration Tests & Live TCP E2E Tests

**Files:**
- Create: `tests/integration/group_commit_test.cpp`
- Modify: `CMakeLists.txt:182-198`
- Create: `tests/e2e/test_group_commit.py`

**Interfaces:**
- Consumes: `Database::Open(DbConfig)`, `TxnManager::GetCommitPipelineStats()`, `rocksql-server` CLI flags `--sync-wal`, `--group-commit-delay-us`, `--group-commit-max-batch-size`, `--group-commit-max-batch-bytes`, `tests/e2e/conftest.py` (`server_factory`).
- Produces: Comprehensive Tier 1b integration suite (`GroupCommitIntegrationTest`) and Tier 3 live TCP E2E suite (`tests/e2e/test_group_commit.py`).

- [ ] **Step 1: Write `tests/integration/group_commit_test.cpp` and register it in `CMakeLists.txt`**
  - `SyncWalConcurrentSessionsCoalesceAndRecoverOnReopen`: open `Database` with `sync_wal = true` and `group_commit_delay_us = 2000`, launch 8 concurrent sessions each committing 15 disjoint `INSERT`/`UPDATE` transactions (120 total writes); verify `stats.coalesced_batches > 0`, `stats.total_batches < stats.committed_txns`, all 120 rows match expected values, close and reopen the database on the same `data_dir`, and verify `CurrentTimestamp()` and all rows survive crash-safe reopen.
  - `ConcurrentSerializableWriteSkewAndFeketeUnderGroupCommit`: run concurrent `SERIALIZABLE` sessions under `sync_wal = true` + `group_commit_delay_us = 5000` executing simultaneous Write Skew pairs (`COMMIT` aligned on a barrier so they coalesce into the same batch) and Fekete Read-Only Anomaly schedules; verify invariant holds (`40001` raised, zero anomalies).
  - `ConcurrentReadCommittedAndRepeatableReadContentionUnderGroupCommit`: run hot-row concurrent `UPDATE` + `INSERT` uniqueness stress across `READ COMMITTED` and `REPEATABLE READ` sessions under active Group Commit; verify zero lost updates and exact conservation of account balances.
  - `MixedDmlTransactionalDdlAndCreateIndexBarriers`: concurrently run DML writers alongside transactional `CREATE/DROP TABLE` (`BEGIN ... COMMIT`) and non-transactional `CREATE INDEX` (`CommitExternalBatch`); verify zero deadlocks, `stats.barrier_batches > 0`, and intact catalog + data consistency.

- [ ] **Step 2: Write `tests/e2e/test_group_commit.py`**
  - `test_group_commit_sync_wal_concurrent_writes_and_restart`: spawn `rocksql-server` via `server_factory` with `--sync-wal=true --group-commit-delay-us=2000 --group-commit-max-batch-size=32`, run 8 concurrent `psycopg` clients committing disjoint rows + hot-row balance transfers across `READ COMMITTED` / `REPEATABLE READ`, restart the server on the same `data_dir`, and assert exact row count, sum conservation, and durability.
  - `test_group_commit_serializable_write_skew_over_wire`: spawn `rocksql-server` with `--sync-wal=true --group-commit-delay-us=5000`, align two `SERIALIZABLE` `psycopg` sessions on a `threading.Barrier` right before `COMMIT`, and verify exactly one commits and the other fails with `SerializationFailure` (`40001`), preserving the write-skew invariant across server restart.

- [ ] **Step 3: Build, lint, and run all three tiers of tests**
  - `cmake --build build` (0 errors, 0 warnings).
  - `ctest --test-dir build -LE e2e --timeout 30 --output-on-failure` (expect 100% PASS).
  - `.venv/bin/ruff check --no-cache tests/e2e && .venv/bin/ruff format --check --no-cache tests/e2e` (expect clean).
  - `ctest --test-dir build -L e2e -V --timeout 60 --output-on-failure` (expect 100% PASS).

- [ ] **Step 4: Commit**
  - `git add CMakeLists.txt tests/integration/group_commit_test.cpp tests/e2e/test_group_commit.py`
  - `git commit -m "test(txn): add Group Commit multi-session integration and live TCP E2E tests"`
