#pragma once

// =============================================================================
// txn/txn_manager.hpp — MVCC Timestamp Oracle, Watermark & Group Commit Manager
// =============================================================================
//
// Coordinates transaction lifecycle (`Begin`, `Commit`, `Abort`), persistent
// monotonic timestamp allocation, optimistic First-Committer-Wins / INSERT
// uniqueness conflict checking, SSI dangerous-structure validation, and
// Leader-Follower coalesced-WAL atomic durability.
//
// Timestamp, Watermark & Group Commit Model:
//   - `CommitWatermarkTracker` decouples monotonic timestamp allocation
//     (`alloc_ts_`) from contiguous published reader visibility (`visible_ts_`).
//     Readers (`CurrentTimestamp()`, `Begin()`, `GetLatestCommittedRow()`)
//     observe `watermark_->VisibleTs()` lock-free with `acquire` semantics.
//   - Concurrent batchable DML commits (`!has_overlay && !write_buffer_.Empty()`)
//     enqueue stack-allocated `CommitRequest` entries onto `commit_queue_`.
//     If no Leader is active, the caller immediately assumes the Leader role
//     with zero thread hops; otherwise it waits as a Follower on its per-request
//     condition variable.
//   - The Leader drains waiting non-barrier DML requests up to
//     `max_batch_size` / `max_batch_bytes` (after an optional `delay_us` window),
//     validates MVCC + same-batch SSI conflicts sequentially using an in-batch
//     key overlay and chunked native `DB::MultiGet`, merges all accepted UDT
//     writes together with ONE monotonic `cf_sys["meta:last_commit_ts"]` into
//     ONE atomic `rocksdb::WriteBatch`, executes `RocksEngine::WriteBatch`
//     (paying one WAL `fsync`), publishes `watermark_->Complete()` and
//     `SsiManager::FinalizeCommitBatch()`, hands off leadership, and wakes
//     Followers for parallel post-commit cleanup.
//   - Transactional DDL (`has_overlay`) and `CommitExternalBatch` run as solo
//     barriers on their own calling threads without coalescing with DML batches.
//   - Crash recovery simply replays RocksDB's WAL and restores `watermark_`
//     from `max(cf_sys["meta:last_commit_ts"], engine->FullHistoryTsLow())`.
// =============================================================================

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "common/base/config.hpp"
#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "common/base/table_stats_delta.hpp"
#include "txn/change_stream.hpp"
#include "txn/commit_watermark_tracker.hpp"
#include "txn/txn.hpp"
#include "txn/txn_commit_participant.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;

// Lightweight atomic pipeline counters summarizing Group Commit batching
// efficiency, Stage 2 WAL fsync coalescing, and error counts.
struct CommitPipelineStats {
  uint64_t total_batches =
      0;  // Total durable WriteBatches submitted (DML + barrier)
  uint64_t coalesced_batches =
      0;  // Batches containing >= 2 committed transactions
  uint64_t committed_txns =
      0;  // Total durable transactions committed via pipeline
  uint64_t barrier_batches = 0;  // Solo barrier commits (DDL overlay)
  uint64_t max_batch_size =
      0;  // High-water mark of committed txns in a single batch
  uint64_t failed_batches = 0;  // WriteBatch or SyncWAL I/O failures
  uint64_t wal_sync_calls = 0;  // Physical `SyncWAL()` / synced writes issued
  uint64_t coalesced_wal_syncs =
      0;  // Stage 2 batches covered by an earlier coalesced `SyncWAL()`
};

class TxnManager {
 public:
  using CommitPipelineStats = rocksql::CommitPipelineStats;

  static constexpr const char* kLastCommitTsMetaKey = "meta:last_commit_ts";

  // Initializes the manager against `engine`, recovering the monotonic commit
  // watermark from `cf_sys["meta:last_commit_ts"]` (or 0 if absent), harmonized
  // with `engine->FullHistoryTsLow()`, and rolling back any uncommitted
  // `pending_large_txn:*` chunks left behind by an unclean crash.
  explicit TxnManager(RocksEngine* engine, bool sync_wal = true,
                      GroupCommitConfig group_commit_config = {},
                      TxnBufferConfig txn_buffer_config = {},
                      RootMemoryPool* memory_pool = nullptr,
                      SpillEngine* spill_engine = nullptr,
                      ChangeStreamConfig change_stream_config = {},
                      LockManagerConfig lock_manager_config = {});

  ~TxnManager() = default;

  TxnManager(const TxnManager&) = delete;
  TxnManager& operator=(const TxnManager&) = delete;
  TxnManager(TxnManager&&) = delete;
  TxnManager& operator=(TxnManager&&) = delete;

  // Allocates a unique monotonic lock-owner ID for standalone `IDLE` MDL
  // statements or pre-allocated `Begin(..., preallocated_txn_id)` calls so
  // pre-acquired MDL locks share the transaction's exact `txn_id`.
  [[nodiscard]] uint64_t AllocateLockOwnerId() noexcept {
    return next_txn_id_.fetch_add(1, std::memory_order_relaxed);
  }

  // Starts a new transaction whose snapshot `read_ts` equals
  // `CurrentTimestamp()` and registers it in the active transaction registry.
  // `SERIALIZABLE` transactions additionally register with `SsiManager`
  // atomically under `SsiManager::State::mu -> ActiveTxnRegistry::mu`.
  // When `preallocated_txn_id` is supplied (non-zero), adopts that ID so any
  // MDL locks already acquired under it share the same `LockManager` owner.
  // When `start_pg_usecs` is non-zero, reuses the caller's statement-start
  // UTC timestamp (PostgreSQL epoch microseconds) so autocommit statements
  // avoid issuing a duplicate clock syscall.
  [[nodiscard]] std::unique_ptr<Transaction> Begin(
      IsolationLevel iso = IsolationLevel::REPEATABLE_READ,
      AccessMode mode = AccessMode::READ_WRITE, bool deferrable = false,
      uint32_t session_pid = 0,
      std::optional<uint64_t> preallocated_txn_id = std::nullopt,
      int64_t start_pg_usecs = 0);

  // Updates `txn`'s isolation level, access mode, and/or deferrable flag before
  // any query has consumed its snapshot (`!txn->query_executed()`) and outside
  // any active savepoint (`txn->savepoint_depth() == 0`); otherwise returns
  // SQLSTATE 25001. Preserves `REPEATABLE_READ` / `READ_COMMITTED` semantics
  // (refreshing `read_ts_` only when `iso` is supplied), while keeping
  // `SsiManager` synchronized for `SERIALIZABLE` transitions (including
  // refreshing `read_ts_` on pre-query `READ_ONLY -> READ_WRITE` upgrades).
  [[nodiscard]] Status SetTransactionCharacteristics(
      Transaction* txn, std::optional<IsolationLevel> iso,
      std::optional<AccessMode> mode,
      std::optional<bool> deferrable = std::nullopt);

  // Acquires a provably safe snapshot for `SERIALIZABLE READ ONLY DEFERRABLE`
  // transactions prior to their first snapshot-consuming query, using
  // zero-polling condition-variable waiting on `SsiManager` with full
  // cancellation / `statement_timeout` support (`57P01` / `57014`). No-op for
  // any transaction that is not active `SERIALIZABLE READ ONLY DEFERRABLE` or
  // is already `safe_snapshot_exempt()`.
  [[nodiscard]] Status AcquireSafeSnapshot(Transaction* txn,
                                           SessionActivity* activity = nullptr);

  // Refreshes a `READ_COMMITTED` transaction's snapshot to `CurrentTimestamp()`
  // at statement start (no-op for `REPEATABLE_READ`), while keeping the GC
  // watermark pinned at `min(new_read_ts, write_buffer_.MinWriteConflictTs())`.
  void BeginStatement(Transaction* txn);

  // Commits `txn` (coordinating UDT `cf_meta` (`0x03`) catalog writes and
  // `TxnDdlJournal` side effects through `participant` when present):
  //   - Rejects buffered writes or DDL side effects in a `READ_ONLY`
  //     transaction with SQLSTATE 25006 (`READ_ONLY_SQL_TRANSACTION`).
  //   - Read-only / net-empty commits fast-path without entering the commit
  //     pipeline, advancing `watermark_`, or writing WAL, while still running
  //     SSI `OnReadOnlyCommit`.
  //   - Pure DML commits (`!has_ddl && !write_buffer_.Empty()`) enter the
  //     Leader-Follower Group Commit pipeline, coalescing concurrent writers
  //     into one atomic WAL `WriteBatch`.
  //   - Transactional DDL commits (`has_ddl = txn->HasMetaWrites() ||
  //     !txn->ddl_journal().Empty()`) execute as a solo barrier on the calling
  //     thread, delegating `0x03` validation, commit-ts stamping, `cf_sys`
  //     staging, and leaf-lock publication to
  //     `participant->ValidateStageAndCommitDdl()`.
  [[nodiscard]] Status Commit(Transaction* txn,
                              TxnCommitParticipant* participant = nullptr,
                              SessionActivity* activity = nullptr);

  // Discards buffered writes, DDL journal entries, and unregisters `txn`.
  void Abort(Transaction* txn);

  // Returns the latest durably published MVCC timestamp (0 before the first
  // commit). Lock-free `acquire` load via `CommitWatermarkTracker::VisibleTs()`.
  [[nodiscard]] uint64_t CurrentTimestamp() const noexcept {
    return watermark_->VisibleTs();
  }

  // Returns any error encountered while recovering `meta:last_commit_ts`.
  [[nodiscard]] const Status& init_status() const noexcept {
    return init_status_;
  }

  // Active transaction observability helpers (also used to compute GC safe
  // watermarks: `min(active read_ts, CurrentTimestamp())`).
  [[nodiscard]] size_t ActiveTxnCount() const;
  [[nodiscard]] uint64_t OldestActiveReadTs() const;
  [[nodiscard]] uint64_t OldestActiveReadTsExcluding(
      uint64_t exclude_txn_id) const;

  // Advances `watermark_` from `expected_ts` to `expected_ts + 1` when the
  // database is idle (`ActiveTxnCount() == 0` and no active commit Leader) so
  // RocksDB's strict-`<` `full_history_ts_low` boundary reclaims tombstones and
  // deferred-drop `DeleteRange`s at `ts == expected_ts` immediately. Always
  // returns a Dekker-safe `gc_ts_low <= every active or future read_ts`.
  [[nodiscard]] uint64_t TryAdvanceIdleWatermarkForGc(uint64_t expected_ts,
                                                      bool force_bump = false);

  // Returns true iff any transaction committed a table row write, `TRUNCATE`,
  // or destructive table rewrite on `table_id` with `commit_ts > read_ts`.
  [[nodiscard]] bool HasTableWritesAfter(uint32_t table_id,
                                         uint64_t read_ts) const;

  // Returns a point-in-time snapshot of Group Commit pipeline counters.
  [[nodiscard]] CommitPipelineStats GetCommitPipelineStats() const noexcept;

  // Deterministic test hooks (no-ops unless installed by unit tests).
  void SetBeforeWriteBatchHookForTest(
      std::function<Status(size_t batch_txn_count)> hook);
  void SetBeforeStage2HookForTest(std::function<void(uint64_t max_ts)> hook);
  void SetBeforeWalSyncHookForTest(std::function<Status(uint64_t max_ts)> hook);

  // Invoked right before `engine_->WriteBatch` of each chunk (`chunk_idx = 0,
  // 1, ...`) during Pass 2 streaming large-txn pre-write.
  void SetLargeTxnChunkHook(std::function<Status(size_t chunk_idx)> hook);

  // Invoked right before each restore batch write (`chunk_idx = 0, 1, ...`)
  // inside `RollbackPendingLargeTxn`, enabling deterministic mid-recovery
  // error / double-crash tests.
  void SetRecoveryChunkHook(std::function<Status(size_t chunk_idx)> hook);

  // Installs a process-wide startup recovery chunk hook copied into the
  // `TxnManager` constructor before `RecoverPendingLargeTxns()` runs (used by
  // double-crash recovery tests reopening `TxnManager` or `Database`). Callers
  // should clear it back to `nullptr` after the reopen completes.
  static void SetStartupRecoveryChunkHookForTest(
      std::function<Status(size_t chunk_idx)> hook);

  [[nodiscard]] size_t PendingCommitQueueSizeForTest() const;
  [[nodiscard]] uint64_t WrittenToWalTsForTest() const noexcept {
    return written_to_wal_ts_.load(std::memory_order_acquire);
  }

  // Registers an optional post-commit callback receiving per-table committed
  // statistics deltas (`KeyCodec::kTablePrefix` keys only, invoked strictly
  // AFTER durable WAL commit, watermark publication, leader handoff, and
  // catalog overlay application). Used by `Database` to drive `AUTO-ANALYZE`
  // and online incremental row-count / leading-PK watermark updates.
  using PostCommitMutationCallback = std::function<void(
      const std::unordered_map<uint32_t, TableCommitStatsDelta>&)>;
  void SetPostCommitMutationCallback(PostCommitMutationCallback cb);

  // Registers an optional post-commit callback receiving savepoint-survived
  // `SidecarDdlOp` events strictly AFTER `ReleaseOrHandoffLeader()` on durable
  // DDL COMMIT (never inside the commit leader lock, never on ROLLBACK).
  using PostCommitSidecarDdlCallback =
      std::function<void(const std::vector<SidecarDdlOp>&, uint64_t commit_ts)>;
  void SetPostCommitSidecarDdlCallback(PostCommitSidecarDdlCallback cb);

  // Registers an optional callback invoked strictly on `Abort()` and RAII
  // `~Transaction()` auto-abort when the transaction had staged `0x03`
  // metadata writes (`HasMetaWrites() == true`). Zero overhead on non-DDL
  // transactions. Used by `Database` to evict aborted DDL RYOW snapshots from
  // `CatalogStore`.
  using PostAbortCallback = std::function<void(uint64_t)>;
  void SetPostAbortCallback(PostAbortCallback cb);

  // Registers the `cf_sys` PAX Segment Ledger stage & publish callbacks
  // (Stage 2A) so `TxnManager` coordinates atomic `cf_sys["pax_seg:..."]`
  // durability and linearizable pre-`watermark_->Complete()` publication across
  // all three commit paths without `src/txn/` depending on `src/catalog/`.
  using StagePaxLedgerOpsCallback =
      std::function<Status(std::span<const StagedPaxSegmentOp> ops,
                           uint64_t commit_ts, StorageWriteBatch* batch)>;
  using PublishPaxLedgerOpsCallback = std::function<void(
      std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts)>;
  using PaxOrphanCleanupCallback =
      std::function<void(std::span<const std::string> orphan_paths)>;

  void SetPaxLedgerCallbacks(StagePaxLedgerOpsCallback stage_cb,
                             PublishPaxLedgerOpsCallback publish_cb);
  void SetPaxOrphanCleanupCallback(PaxOrphanCleanupCallback cb);

  // Exposes the shared row-level `LockManager` (e.g. for `Catalog` and live
  // `pg_catalog.pg_locks` snapshots).
  [[nodiscard]] LockManager* lock_manager() const noexcept {
    return lock_manager_.get();
  }

  // Exposes the shared `SsiManager` (e.g. for `Catalog` and live
  // `pg_catalog.pg_locks` `SIReadLock` snapshots).
  [[nodiscard]] SsiManager* ssi_manager() const noexcept {
    return ssi_manager_.get();
  }

  // Exposes the post-commit async `ChangeStream` for downstream subscribers.
  [[nodiscard]] ChangeStream* change_stream() const noexcept {
    return change_stream_.get();
  }

 private:
  struct CommitRequest;
  struct InBatchKeyState;
  struct StagedTxnWrites;

  using InBatchWriteMap =
      std::unordered_map<std::string, InBatchKeyState, TransparentStringHash,
                         std::equal_to<>>;

  [[nodiscard]] bool AcquireLeadershipOrWait(CommitRequest* req);
  void ReleaseOrHandoffLeader();
  void NotifyFollowerLocked(CommitRequest* req, Status status,
                            uint64_t commit_ts, bool bumped_ts);
  [[nodiscard]] Status InvokeBeforeWriteBatchHook(size_t batch_txn_count) const;
  void InvokeBeforeStage2Hook(uint64_t max_ts) const;
  [[nodiscard]] Status InvokeBeforeWalSyncHook(uint64_t max_ts) const;
  [[nodiscard]] Status InvokeLargeTxnChunkHook(size_t chunk_idx) const;
  [[nodiscard]] Status InvokeRecoveryChunkHook(size_t chunk_idx) const;
  void UpdateMaxBatchSizeStat(uint64_t batch_size) noexcept;
  void CompleteCommittedTransaction(Transaction* txn);
  [[nodiscard]] Status ExecuteReadOnlyCommitFastPath(Transaction* txn);

  // Streams surviving `0x01`/`0x02` mutations in bounded `commit_chunk_bytes`
  // chunks, attaching atomic `cf_sys["pending_large_txn:<ts>:<idx>"]` key
  // manifests to each intermediate chunk and merging any pre-staged DDL
  // `cf_meta`/`cf_sys` batch (`ddl_final_meta_batch`), `meta:last_commit_ts`,
  // and manifest deletions atomically in the final chunk. Shared by both
  // `ExecuteLargeTxnChunkedCommit` (large DML) and `ExecuteBarrierDdlCommit`
  // (large DDL).
  [[nodiscard]] Status CommitChunkedWriteStream(
      const Transaction& txn, uint64_t commit_ts,
      const TxnDdlJournal* ddl_journal,
      const StorageWriteBatch* ddl_final_meta_batch,
      size_t* flushed_intermediate_chunks_out,
      std::atomic<bool>* pax_submitted_flag = nullptr);

  // Idempotently restores every logical key recorded in
  // `cf_sys["pending_large_txn:<pending_ts>:*"]` back to its exact
  // `pending_ts - 1` state at `restore_ts` in bounded chunks, atomically
  // advancing `meta:last_commit_ts = restore_ts` and deleting all manifests in
  // the final synced restore batch. Shared by runtime mid-chunk rollback and
  // startup crash recovery.
  [[nodiscard]] Status RollbackPendingLargeTxn(uint64_t pending_ts,
                                               uint64_t restore_ts);

  // Startup crash recovery invoked in the constructor after recovering
  // `meta:last_commit_ts` and harmonizing `FullHistoryTsLow()`: rolls back any
  // `pending_ts > *recovered_ts` manifests in ascending order and deletes any
  // stale manifests with `pending_ts <= *recovered_ts`.
  [[nodiscard]] Status RecoverPendingLargeTxns(uint64_t* recovered_ts);

  // Single-pass commit validator & UDT WriteBatch stager shared by both
  // `ExecuteDmlGroupBatch` and `ExecuteBarrierDdlCommit`. Wraps staged writes
  // in `batch->SetSavePoint()` (rolling back automatically on any `23505` /
  // `40001` / I/O error; caller pops or rolls back the savepoint after SSI
  // validation). Intercepts `KeyCodec::kMetaPrefix (0x03)` keys into
  // `out->meta_writes` without running `read_ts_` FCW validation so
  // `SnapshotCatalog` semantics remain intact.
  [[nodiscard]] Status StageAndValidateTxnWrites(
      const Transaction& txn, uint64_t candidate_ts, uint64_t base_ts,
      StorageWriteBatch* batch, const InBatchWriteMap* in_batch_writes,
      const std::unordered_map<uint32_t, uint64_t>* in_flight_table_write_ts,
      const TxnDdlJournal* ddl_journal,
      const std::unordered_set<uint32_t>* suppress_auto_analyze_tids,
      const std::unordered_set<uint32_t>* suppress_change_capture_tids,
      bool track_ssi, bool capture_changes, StagedTxnWrites* out) const;

  [[nodiscard]] Status ExecuteDmlGroupBatch(CommitRequest* leader_req);
  [[nodiscard]] Status ExecuteLargeTxnChunkedCommit(CommitRequest* leader_req);
  [[nodiscard]] Status ExecuteBarrierDdlCommit(
      Transaction* txn, TxnCommitParticipant* participant,
      SessionActivity* activity);

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  GroupCommitConfig group_commit_config_{};
  TxnBufferConfig txn_buffer_config_{};
  Status init_status_ = Status::Ok();

  std::shared_ptr<CommitWatermarkTracker> watermark_;
  std::atomic<uint64_t> next_txn_id_{1};

  // Independent mutex protecting `commit_queue_`, `active_leader_`,
  // queue accounting, `last_idle_gc_bumped_ts_`, and `delay_us` leader wakeup.
  // Never held across MVCC validation, SSI calls, `CommitRequest::mu`, or
  // RocksDB I/O (only nests the leaf `watermark_->mu_` inside
  // `TryAdvanceIdleWatermarkForGc`).
  mutable std::mutex commit_queue_mu_;
  std::condition_variable leader_wait_cv_;
  std::deque<CommitRequest*> commit_queue_;
  bool active_leader_ = false;
  size_t queued_dml_count_ = 0;
  uint64_t queued_dml_bytes_ = 0;
  size_t queued_barrier_count_ = 0;
  size_t queued_force_solo_count_ = 0;
  uint64_t leader_dml_bytes_ = 0;
  uint64_t last_idle_gc_bumped_ts_ = 0;

  std::atomic<uint64_t> stat_total_batches_{0};
  std::atomic<uint64_t> stat_coalesced_batches_{0};
  std::atomic<uint64_t> stat_committed_txns_{0};
  std::atomic<uint64_t> stat_barrier_batches_{0};
  std::atomic<uint64_t> stat_max_batch_size_{0};
  std::atomic<uint64_t> stat_failed_batches_{0};
  std::atomic<uint64_t> stat_wal_sync_calls_{0};
  std::atomic<uint64_t> stat_coalesced_wal_syncs_{0};

  // Pipelined 3-stage commit coordination state. Strict total lock hierarchy:
  //   `commit_queue_mu_` -> `[Stage 1 Leader Role]` -> `wal_sync_mu_` ->
  //   `publish_mu_` -> `SsiManager::graph_mu` / `ChangeStream::mu` /
  //   `TableWriteTsTracker` / `CommitWatermarkTracker::mu_` (leaves).
  std::atomic<uint64_t> written_to_wal_ts_{0};

  // Active DML write-commit concurrency counter (incremented via RAII strictly
  // for non-barrier, non-force_solo DML commits after the read-only/empty fast
  // path). Ignores read-only transactions so concurrent SELECTs never trigger
  // adaptive coalescing for a single writer.
  std::atomic<uint32_t> in_flight_dml_commits_{0};

  std::mutex wal_sync_mu_;
  std::condition_variable wal_sync_cv_;
  std::atomic<uint64_t> synced_ts_{0};
  bool wal_sync_in_progress_ = false;
  bool wal_sync_failed_ = false;
  Status wal_sync_fail_status_ = Status::Ok();

  // Adaptive sync coalescing telemetry (guarded by `wal_sync_mu_`; atomic
  // mirrors read lock-free by Stage 1 / `AcquireLeadershipOrWait`):
  uint64_t ema_wal_sync_us_ = 0;  // EWMA of `engine_->SyncWAL()` wall time
  uint64_t last_synced_wave_txns_ = 0;  // txns covered by last completed sync
  std::chrono::steady_clock::time_point last_sync_complete_tp_;
  bool has_completed_wal_sync_ = false;
  std::atomic<uint64_t> adaptive_stage1_delay_us_{0};
  std::atomic<uint64_t> adaptive_target_wave_txns_{1};

  // Lock-free mirror of
  // `(before_write_batch_hook_ || before_stage2_hook_ || before_wal_sync_hook_)`,
  // updated under `test_hook_mu_` in all setters so deterministic unit-test
  // hooks bypass adaptive sleep windows and skip `test_hook_mu_` when unused.
  std::atomic<bool> has_test_hooks_{false};

  mutable std::mutex publish_mu_;
  std::condition_variable publish_cv_;
  uint64_t next_publish_ts_ = 1;
  uint64_t in_flight_ssi_batches_ = 0;
  std::unordered_map<uint32_t, uint64_t> in_flight_table_write_ts_;
  bool wal_sync_poisoned_ = false;
  Status wal_sync_error_ = Status::Ok();
  std::atomic<bool> wal_sync_poisoned_fast_{false};

  // Leaf mutex guarding test-hook and post-commit mutation callback
  // installation/copy; never held while invoking either callback.
  mutable std::mutex test_hook_mu_;
  std::function<Status(size_t batch_txn_count)> before_write_batch_hook_;
  std::function<void(uint64_t max_ts)> before_stage2_hook_;
  std::function<Status(uint64_t max_ts)> before_wal_sync_hook_;
  std::function<Status(size_t chunk_idx)> large_txn_chunk_hook_;
  std::function<Status(size_t chunk_idx)> recovery_chunk_hook_;
  PostCommitMutationCallback post_commit_mutation_cb_;
  PostCommitSidecarDdlCallback post_commit_sidecar_ddl_cb_;
  StagePaxLedgerOpsCallback stage_pax_ledger_cb_;
  PublishPaxLedgerOpsCallback publish_pax_ledger_cb_;

  // Shared with active `Transaction` objects so RAII destruction cleanly
  // unregisters forgotten transactions and releases row locks without dangling
  // pointers regardless of destruction order.
  std::shared_ptr<detail::ActiveTxnRegistry> registry_;
  std::shared_ptr<LockManager> lock_manager_;
  std::shared_ptr<SsiManager> ssi_manager_;
  std::shared_ptr<TableWriteTsTracker> table_write_ts_tracker_;
  std::shared_ptr<detail::PostAbortCallbackSlot> post_abort_cb_;
  std::shared_ptr<detail::PaxOrphanCleanupSlot> pax_orphan_cb_;
  std::shared_ptr<ChangeStream> change_stream_;
  RootMemoryPool* memory_pool_ = nullptr;
  SpillEngine* spill_engine_ = nullptr;
};

}  // namespace rocksql
