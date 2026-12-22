// =============================================================================
// txn/txn_manager.cpp — MVCC Timestamp Oracle, Lifecycle & Watermark Manager
// =============================================================================
//
// Implements:
//   - `TxnManager` initialization, startup timestamp recovery, and active
//     transaction lifecycle (`Begin`, `BeginStatement`, `Commit` dispatcher,
//     `Abort`, `SetTransactionCharacteristics`, `AcquireSafeSnapshot`).
//   - Read-only commit fast path, GC idle watermark advancement, commit
//     pipeline telemetry, post-commit/abort callbacks, and fault-injection
//     test hooks.
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/active_txn_registry.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_manager_internal.hpp"

namespace rocksql {
namespace {

class ScopedInFlightDmlGuard {
 public:
  ScopedInFlightDmlGuard(std::atomic<uint32_t>* counter, bool active) noexcept
      : counter_(active ? counter : nullptr) {
    if (counter_ != nullptr) {
      counter_->fetch_add(1, std::memory_order_relaxed);
    }
  }

  ~ScopedInFlightDmlGuard() {
    if (counter_ != nullptr) {
      counter_->fetch_sub(1, std::memory_order_relaxed);
    }
  }

  ScopedInFlightDmlGuard(const ScopedInFlightDmlGuard&) = delete;
  ScopedInFlightDmlGuard& operator=(const ScopedInFlightDmlGuard&) = delete;

 private:
  std::atomic<uint32_t>* counter_ = nullptr;
};

// Process-wide startup recovery test hook guarded by a leaf mutex so double-
// crash tests reopening `TxnManager` or `Database` can inject deterministic
// mid-recovery failures.
std::mutex& StartupRecoveryHookMutex() {
  static std::mutex mu;
  return mu;
}

std::function<Status(size_t)>& StartupRecoveryHookSlot() {
  static std::function<Status(size_t)> hook;
  return hook;
}

}  // namespace

// =============================================================================
// Lifecycle, Transaction Characteristics & Safe Snapshots
// =============================================================================

TxnManager::TxnManager(RocksEngine* engine, bool sync_wal,
                       GroupCommitConfig group_commit_config,
                       TxnBufferConfig txn_buffer_config,
                       RootMemoryPool* memory_pool, SpillEngine* spill_engine,
                       ChangeStreamConfig change_stream_config,
                       LockManagerConfig lock_manager_config)
    : engine_(engine),
      sync_wal_(sync_wal),
      group_commit_config_(group_commit_config),
      txn_buffer_config_(std::move(txn_buffer_config)),
      watermark_(std::make_shared<CommitWatermarkTracker>(0)),
      registry_(std::make_shared<detail::ActiveTxnRegistry>()),
      lock_manager_(std::make_shared<LockManager>(lock_manager_config)),
      ssi_manager_(std::make_shared<SsiManager>()),
      table_write_ts_tracker_(std::make_shared<TableWriteTsTracker>()),
      post_abort_cb_(std::make_shared<detail::PostAbortCallbackSlot>()),
      pax_orphan_cb_(std::make_shared<detail::PaxOrphanCleanupSlot>()),
      change_stream_(std::make_shared<ChangeStream>(change_stream_config)),
      memory_pool_(memory_pool),
      spill_engine_(spill_engine) {
  // Clamp batch ceilings so programmatic callers passing 0 never wedge or spin
  // the group-commit drain loop (`always commit at least 1 txn per batch`).
  group_commit_config_.max_batch_size =
      std::max<uint32_t>(1, group_commit_config_.max_batch_size);
  group_commit_config_.max_batch_bytes =
      std::max<uint64_t>(1, group_commit_config_.max_batch_bytes);

  if (engine_ == nullptr) {
    init_status_ =
        Status::Error(SqlState::INTERNAL_ERROR,
                      "TxnManager initialized with null RocksEngine");
    assert(false && "TxnManager requires non-null RocksEngine");
    return;
  }

  if (txn_buffer_config_.spill_dir.empty() && !engine_->data_dir().empty()) {
    txn_buffer_config_.spill_dir =
        (std::filesystem::path(engine_->data_dir()) / "tmp").string();
  }

  {
    std::lock_guard<std::mutex> startup_lock(StartupRecoveryHookMutex());
    if (StartupRecoveryHookSlot()) {
      recovery_chunk_hook_ = StartupRecoveryHookSlot();
    }
  }

  // Recover the monotonic commit watermark from `cf_sys` and harmonize it with
  // RocksDB's MANIFEST-persisted `full_history_ts_low` so post-restart readers
  // ALWAYS satisfy `read_ts >= full_history_ts_low` even after an idle GC bump.
  auto sys_meta = engine_->GetSys(kLastCommitTsMetaKey);
  if (!sys_meta.ok()) {
    init_status_ = sys_meta.status();
    return;
  }

  uint64_t recovered_ts = 0;
  if (sys_meta.value().has_value()) {
    if (sys_meta.value()->size() != sizeof(uint64_t)) {
      init_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager recovery failed: invalid meta:last_commit_ts length");
      return;
    }
    recovered_ts = txn_detail::DecodeUint64BE(*sys_meta.value());
  }

  recovered_ts = std::max(recovered_ts, engine_->FullHistoryTsLow());

  // Idempotently roll back any uncommitted streaming large-transaction chunks
  // (`pending_large_txn:<ts>:<idx>`) persisted before a crash, advancing
  // `recovered_ts` to `restore_ts` once cleanly restored.
  if (Status rec_st = RecoverPendingLargeTxns(&recovered_ts); !rec_st.ok()) {
    init_status_ = std::move(rec_st);
    return;
  }

  watermark_ = std::make_shared<CommitWatermarkTracker>(recovered_ts);
  written_to_wal_ts_.store(recovered_ts, std::memory_order_release);
  synced_ts_.store(recovered_ts, std::memory_order_release);
  next_publish_ts_ = recovered_ts + 1;

  std::shared_ptr<CommitWatermarkTracker> wm = watermark_;
  change_stream_ = std::make_shared<ChangeStream>(
      change_stream_config,
      [wm = std::move(wm)]() noexcept -> uint64_t { return wm->VisibleTs(); });
}

std::unique_ptr<Transaction> TxnManager::Begin(
    IsolationLevel iso, AccessMode mode, bool deferrable, uint32_t session_pid,
    std::optional<uint64_t> preallocated_txn_id, int64_t start_pg_usecs) {
  const uint64_t txn_id =
      (preallocated_txn_id.has_value() && *preallocated_txn_id != 0)
          ? *preallocated_txn_id
          : next_txn_id_.fetch_add(1, std::memory_order_relaxed);

  // Pin `read_ts` and publish the active entry on this transaction's shard via
  // `RegisterWithSampler` (2-step Dekker `seq_cst` pre-pin). For
  // `SERIALIZABLE`, run sampling inside `RegisterTxnWithSnapshot` so
  // `SsiManager::graph_mu_ -> ActiveTxnRegistry::Shard::mu` serializes
  // snapshot selection against `FinalizeCommitBatch()`.
  auto sample_visible = [&]() -> uint64_t {
    return watermark_->VisibleTs();
  };
  uint64_t read_ts = 0;
  if (iso == IsolationLevel::SERIALIZABLE && ssi_manager_) {
    ssi_manager_->RegisterTxnWithSnapshot(
        txn_id, session_pid, mode == AccessMode::READ_ONLY, deferrable,
        [&]() -> uint64_t {
          read_ts = registry_->RegisterWithSampler(txn_id, sample_visible);
          return read_ts;
        });
  } else {
    read_ts = registry_->RegisterWithSampler(txn_id, sample_visible);
  }

  return std::unique_ptr<Transaction>(new Transaction(
      txn_id, read_ts, iso, mode, deferrable, session_pid, engine_, watermark_,
      registry_, lock_manager_, ssi_manager_, table_write_ts_tracker_,
      post_abort_cb_, pax_orphan_cb_, txn_buffer_config_, memory_pool_,
      spill_engine_, start_pg_usecs));
}

Status TxnManager::SetTransactionCharacteristics(
    Transaction* txn, std::optional<IsolationLevel> iso,
    std::optional<AccessMode> mode, std::optional<bool> deferrable) {
  if (txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::SetTransactionCharacteristics called with null txn");
  }
  if (txn->state_ != Transaction::State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::SetTransactionCharacteristics called on non-active txn");
  }

  // PostgreSQL forbids SET TRANSACTION after any snapshot-consuming query has
  // run or while any savepoint is active (SQLSTATE 25001).
  if (txn->query_executed_) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        iso.has_value()
            ? "SET TRANSACTION ISOLATION LEVEL must be called before any query"
            : "SET TRANSACTION modes must be called before any query");
  }
  if (txn->savepoint_depth() > 0) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "SET TRANSACTION cannot be called while savepoints are active");
  }

  const IsolationLevel old_iso = txn->isolation_level_;
  const AccessMode old_mode = txn->access_mode_;
  const IsolationLevel new_iso = iso.value_or(old_iso);
  const AccessMode new_mode = mode.value_or(old_mode);
  const bool new_deferrable = deferrable.value_or(txn->deferrable_);

  // Refreshes `txn->read_ts_` and updates this transaction's shard in
  // `ActiveTxnRegistry`. When invoked from inside
  // `SsiManager::RegisterTxnWithSnapshot` or `UpdateTxnModes`, this maintains
  // `SsiManager::graph_mu_ -> ActiveTxnRegistry::Shard::mu` (strict leaf).
  auto refresh_snapshot_fn = [&]() -> uint64_t {
    const uint64_t refreshed_ts = watermark_->VisibleTs();
    txn->read_ts_ = refreshed_ts;
    registry_->UpdateReadTs(
        txn->txn_id_,
        std::min(refreshed_ts, txn->write_buffer_.MinWriteConflictTs()));
    return refreshed_ts;
  };

  if (old_iso != IsolationLevel::SERIALIZABLE &&
      new_iso == IsolationLevel::SERIALIZABLE) {
    txn->safe_snapshot_exempt_ = false;
    if (ssi_manager_) {
      ssi_manager_->RegisterTxnWithSnapshot(
          txn->txn_id_, txn->session_pid_, new_mode == AccessMode::READ_ONLY,
          new_deferrable, refresh_snapshot_fn);
    } else {
      refresh_snapshot_fn();
    }
  } else if (old_iso == IsolationLevel::SERIALIZABLE &&
             new_iso != IsolationLevel::SERIALIZABLE) {
    if (!txn->safe_snapshot_exempt_ && ssi_manager_) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    txn->safe_snapshot_exempt_ = false;
    refresh_snapshot_fn();
  } else if (new_iso == IsolationLevel::SERIALIZABLE) {
    // Re-specifying SERIALIZABLE or upgrading `READ_ONLY -> READ_WRITE` before
    // the first query refreshes `read_ts_` atomically under `SsiManager::State::mu
    // -> ActiveTxnRegistry::mu` so a transaction skipped by a `DEFERRABLE`
    // reader's `wait_set` can never upgrade to RW holding a stale `read_ts < S`.
    const bool upgrading_ro_to_rw =
        old_mode == AccessMode::READ_ONLY && new_mode == AccessMode::READ_WRITE;
    if (!txn->safe_snapshot_exempt_) {
      if (ssi_manager_) {
        const std::function<uint64_t()> refresh_cb = refresh_snapshot_fn;
        const bool needs_refresh = iso.has_value() || upgrading_ro_to_rw;
        ssi_manager_->UpdateTxnModes(
            txn->txn_id_, new_mode == AccessMode::READ_ONLY, new_deferrable,
            needs_refresh ? &refresh_cb : nullptr);
      } else if (iso.has_value() || upgrading_ro_to_rw) {
        refresh_snapshot_fn();
      }
    } else if (upgrading_ro_to_rw || iso.has_value()) {
      txn->safe_snapshot_exempt_ = false;
      if (ssi_manager_) {
        ssi_manager_->RegisterTxnWithSnapshot(
            txn->txn_id_, txn->session_pid_, new_mode == AccessMode::READ_ONLY,
            new_deferrable, refresh_snapshot_fn);
      } else {
        refresh_snapshot_fn();
      }
    }
  } else if (iso.has_value()) {
    // Preserves existing REPEATABLE_READ / READ_COMMITTED semantics: zero calls
    // to SsiManager, refreshing `read_ts_` only when `iso` is supplied.
    refresh_snapshot_fn();
  }

  txn->isolation_level_ = new_iso;
  txn->access_mode_ = new_mode;
  txn->deferrable_ = new_deferrable;

  return Status::Ok();
}

Status TxnManager::AcquireSafeSnapshot(Transaction* txn,
                                       SessionActivity* activity) {
  if (txn == nullptr || txn->state_ != Transaction::State::ACTIVE ||
      txn->isolation_level_ != IsolationLevel::SERIALIZABLE ||
      !txn->is_read_only() || !txn->is_deferrable() ||
      txn->safe_snapshot_exempt_) {
    return Status::Ok();
  }

  if (!ssi_manager_) {
    txn->safe_snapshot_exempt_ = true;
    return Status::Ok();
  }

  // `SsiManager::AcquireSafeSnapshot` runs the pin callback strictly under
  // `SsiManager::graph_mu_ -> ActiveTxnRegistry::Shard::mu`, pinning `S`
  // against MVCC GC across waits and retries.
  Status st = ssi_manager_->AcquireSafeSnapshot(
      txn->txn_id_, activity, [&]() -> uint64_t {
        const uint64_t sampled = watermark_->VisibleTs();
        txn->read_ts_ = sampled;
        registry_->UpdateReadTs(
            txn->txn_id_,
            std::min(sampled, txn->write_buffer_.MinWriteConflictTs()));
        return sampled;
      });
  if (!st.ok()) {
    return st;
  }

  txn->safe_snapshot_exempt_ = true;
  return Status::Ok();
}

void TxnManager::BeginStatement(Transaction* txn) {
  if (txn == nullptr || txn->state_ != Transaction::State::ACTIVE ||
      txn->isolation_level_ != IsolationLevel::READ_COMMITTED) {
    return;
  }

  const uint64_t new_read_ts = watermark_->VisibleTs();
  txn->read_ts_ = new_read_ts;
  // Pin the GC watermark to `min(new_read_ts, MinWriteConflictTs())` on this
  // transaction's shard only (zero O(N) scan or global mutex contention).
  registry_->UpdateReadTs(
      txn->txn_id_,
      std::min(new_read_ts, txn->write_buffer_.MinWriteConflictTs()));
}

// =============================================================================
// Fault-Injection Hooks, Commit Completion & Read-Only Fast Path
// =============================================================================

Status TxnManager::InvokeBeforeWriteBatchHook(size_t batch_txn_count) const {
  if (!has_test_hooks_.load(std::memory_order_acquire)) {
    return Status::Ok();
  }
  std::function<Status(size_t)> hook;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    hook = before_write_batch_hook_;
  }
  if (hook) {
    return hook(batch_txn_count);
  }
  return Status::Ok();
}

void TxnManager::InvokeBeforeStage2Hook(uint64_t max_ts) const {
  if (!has_test_hooks_.load(std::memory_order_acquire)) {
    return;
  }
  std::function<void(uint64_t)> hook;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    hook = before_stage2_hook_;
  }
  if (hook) {
    hook(max_ts);
  }
}

Status TxnManager::InvokeBeforeWalSyncHook(uint64_t max_ts) const {
  if (!has_test_hooks_.load(std::memory_order_acquire)) {
    return Status::Ok();
  }
  std::function<Status(uint64_t)> hook;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    hook = before_wal_sync_hook_;
  }
  if (hook) {
    return hook(max_ts);
  }
  return Status::Ok();
}

Status TxnManager::InvokeLargeTxnChunkHook(size_t chunk_idx) const {
  std::function<Status(size_t)> hook;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    hook = large_txn_chunk_hook_;
  }
  if (hook) {
    return hook(chunk_idx);
  }
  return Status::Ok();
}

Status TxnManager::InvokeRecoveryChunkHook(size_t chunk_idx) const {
  std::function<Status(size_t)> hook;
  {
    std::lock_guard<std::mutex> lock(test_hook_mu_);
    hook = recovery_chunk_hook_;
  }
  if (hook) {
    return hook(chunk_idx);
  }
  return Status::Ok();
}

void TxnManager::UpdateMaxBatchSizeStat(uint64_t batch_size) noexcept {
  uint64_t cur = stat_max_batch_size_.load(std::memory_order_relaxed);
  while (batch_size > cur && !stat_max_batch_size_.compare_exchange_weak(
                                 cur, batch_size, std::memory_order_relaxed,
                                 std::memory_order_relaxed)) {}
}

void TxnManager::CompleteCommittedTransaction(Transaction* txn) {
  // Detect any intra-transaction `REGISTER_SEGMENT` + `RETIRE_SEGMENT`
  // cancellation on the same `(artifact_id, segment_id)` (e.g., bulk load +
  // `TRUNCATE` in one txn): `PaxSegmentLedger` elides persistence for these
  // pairs, so unlink their dead `.pax` files immediately post-commit.
  std::vector<std::string> cancelled_pax_paths;
  auto collect_cancelled_paths = [&]() {
    const auto buf_ops = txn->pax_write_buffer_.CommittedOps();
    const auto& ddl_ops = txn->ddl_journal_.pax_segment_ops();
    if (buf_ops.empty() && ddl_ops.empty()) {
      return;
    }

    std::unordered_map<uint64_t, std::unordered_map<uint64_t, std::string>>
        registered_paths;
    auto record_regs = [&](std::span<const StagedPaxSegmentOp> ops) {
      for (const StagedPaxSegmentOp& op : ops) {
        if (op.op == PaxLedgerOpKind::REGISTER_SEGMENT &&
            !op.staging_file_path.empty()) {
          registered_paths[op.artifact_id][op.segment_id] =
              op.staging_file_path;
        }
      }
    };
    auto match_retires = [&](std::span<const StagedPaxSegmentOp> ops) {
      for (const StagedPaxSegmentOp& op : ops) {
        if (op.op != PaxLedgerOpKind::RETIRE_SEGMENT) {
          continue;
        }
        auto art_it = registered_paths.find(op.artifact_id);
        if (art_it == registered_paths.end()) {
          continue;
        }
        auto seg_it = art_it->second.find(op.segment_id);
        if (seg_it != art_it->second.end()) {
          cancelled_pax_paths.push_back(std::move(seg_it->second));
          art_it->second.erase(seg_it);
        }
      }
    };
    record_regs(buf_ops);
    record_regs(ddl_ops);
    if (!registered_paths.empty()) {
      match_retires(buf_ops);
      match_retires(ddl_ops);
    }
  };
  collect_cancelled_paths();

  txn->write_buffer_.Clear();
  txn->ddl_journal_.Clear();
  txn->pax_write_buffer_.Clear();
  txn->cagg_dirty_tracker_.Clear();
  txn->state_ = Transaction::State::COMMITTED;
  // Row locks and MDL locks MUST be released strictly AFTER
  // `watermark_->Complete()`, `SsiManager::FinalizeCommit*()`, and catalog
  // snapshot publication so woken waiters observe the committed state.
  if (lock_manager_) {
    lock_manager_->ReleaseAll(txn->txn_id_);
  }
  registry_->Unregister(txn->txn_id_);
  txn->CleanupOrphanPaxFiles(cancelled_pax_paths);
}

Status TxnManager::ExecuteReadOnlyCommitFastPath(Transaction* txn) {
  if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_) {
    if (Status ssi_st = ssi_manager_->OnReadOnlyCommit(txn->txn_id_,
                                                       watermark_->VisibleTs());
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

// =============================================================================
// Public Commit / Abort Entrypoints, Watermark GC & Telemetry
// =============================================================================

Status TxnManager::Commit(Transaction* txn, TxnCommitParticipant* participant,
                          SessionActivity* activity) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TxnManager::Commit called with null transaction");
  }
  if (!init_status_.ok()) {
    return init_status_;
  }
  if (wal_sync_poisoned_fast_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> p_lock(publish_mu_);
    if (wal_sync_poisoned_) {
      return wal_sync_error_;
    }
  }
  if (txn->state_ != Transaction::State::ACTIVE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TxnManager::Commit called on non-active transaction");
  }
  if (txn->write_buffer_.HasUncommittedStatementWrites() ||
      txn->pax_write_buffer_.HasUncommittedStatementOps() ||
      txn->cagg_dirty_tracker_.HasUncommittedStatementEntries()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit called with uncommitted statement writes");
  }

  const bool has_ddl = txn->HasMetaWrites() || !txn->ddl_journal_.Empty();
  const bool has_pax_dml = !txn->pax_write_buffer_.Empty();
  const bool has_cagg_dirty = !txn->cagg_dirty_tracker_.Empty();

  // Defense-in-depth: refuse to persist writes, PAX segment ops, CAGG dirty
  // markers, or DDL side effects for a `READ_ONLY` transaction even if a
  // mutation bypassed Session checks.
  if (txn->is_read_only() && (!txn->write_buffer_.Empty() || has_pax_dml ||
                              has_cagg_dirty || has_ddl)) {
    return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
                         "cannot execute COMMIT with buffered writes in a "
                         "read-only transaction");
  }

  // Read-only / net-empty fast path: skip commit pipeline, timestamp
  // increment, and WAL write when no buffered writes, PAX segment ops, CAGG
  // dirty markers, or DDL journal entries exist, while checking SSI read-only
  // Pattern B anomalies.
  if (txn->write_buffer_.Empty() && !has_pax_dml && !has_cagg_dirty &&
      !has_ddl) {
    return ExecuteReadOnlyCommitFastPath(txn);
  }

  // Classify commit request:
  //   - `has_ddl == true`: solo barrier executed on the calling thread (using
  //     streaming chunked pre-write automatically when `EstimatedWriteBytes()
  //     > commit_chunk_bytes`).
  //   - `!has_ddl && EstimatedWriteBytes() > commit_chunk_bytes`: solo large
  //     chunked DML stream (`force_solo = true`, `is_large_chunked = true`).
  //   - `!has_ddl && txn->write_buffer_.HasSpilledData()`: solo DML batch
  //     (no coalescing with concurrent writers).
  //   - `!has_ddl && !HasSpilledData()`: coalesced DML group commit.
  const size_t est_write_bytes = txn->write_buffer_.EstimatedWriteBytes();
  const bool is_large_chunked =
      !has_ddl && txn_buffer_config_.commit_chunk_bytes > 0 &&
      est_write_bytes > txn_buffer_config_.commit_chunk_bytes;

  CommitRequest req;
  req.txn = txn;
  req.activity = activity;
  req.is_barrier = has_ddl;
  req.is_large_chunked = is_large_chunked;
  req.force_solo =
      !has_ddl && (txn->write_buffer_.HasSpilledData() || is_large_chunked);
  req.estimated_bytes = has_ddl ? 0 : est_write_bytes;

  const ScopedInFlightDmlGuard in_flight_dml_guard(&in_flight_dml_commits_,
                                                   !has_ddl && !req.force_solo);

  const bool is_leader = AcquireLeadershipOrWait(&req);
  if (has_ddl) {
    assert(is_leader && "Barrier DDL CommitRequest must always wake as Leader");
    (void)is_leader;
    return ExecuteBarrierDdlCommit(txn, participant, activity);
  }

  if (is_leader) {
    if (req.is_large_chunked) {
      return ExecuteLargeTxnChunkedCommit(&req);
    }
    return ExecuteDmlGroupBatch(&req);
  }

  // Woken as Follower (`req.role == DONE`): Leader already validated, persisted
  // to RocksDB, durably synced WAL, published `watermark_->Complete()`, and
  // called `SsiManager::FinalizeCommitBatch()`. Perform post-commit cleanup in
  // parallel on this caller's thread.
  if (!req.status.ok()) {
    return req.status;
  }

  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

void TxnManager::Abort(Transaction* txn) {
  if (txn == nullptr || txn->state_ != Transaction::State::ACTIVE) {
    return;
  }

  const uint64_t tid = txn->txn_id_;
  const bool had_meta_writes = txn->HasMetaWrites();

  std::vector<std::string> orphan_pax_paths;
  txn->pax_write_buffer_.TakeAllUncommittedOrphanPaths(&orphan_pax_paths);
  txn->ddl_journal_.CollectUncommittedPaxOrphanPaths(&orphan_pax_paths);

  txn->write_buffer_.Clear();
  txn->ddl_journal_.Clear();
  txn->cagg_dirty_tracker_.Clear();
  txn->state_ = Transaction::State::ABORTED;
  // Clear SSI tracking BEFORE releasing row locks (mirroring Commit()'s
  // FinalizeCommit -> ReleaseAll ordering) so woken row-lock waiters never
  // observe a stale aborting transaction in SsiManager.
  if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_) {
    ssi_manager_->OnAbort(tid);
  }
  if (lock_manager_) {
    lock_manager_->ReleaseAll(tid);
  }
  registry_->Unregister(tid);
  if (had_meta_writes && post_abort_cb_) {
    post_abort_cb_->Invoke(tid);
  }
  if (!txn->pax_submitted_to_wal_.load(std::memory_order_acquire)) {
    txn->CleanupOrphanPaxFiles(orphan_pax_paths);
  }
}

size_t TxnManager::ActiveTxnCount() const {
  return registry_->ActiveTxnCount();
}

uint64_t TxnManager::OldestActiveReadTs() const {
  return registry_->OldestActiveReadTs(watermark_->VisibleTs());
}

uint64_t TxnManager::OldestActiveReadTsExcluding(
    uint64_t exclude_txn_id) const {
  return registry_->OldestActiveReadTsExcluding(exclude_txn_id,
                                                watermark_->VisibleTs());
}

uint64_t TxnManager::TryAdvanceIdleWatermarkForGc(uint64_t expected_ts,
                                                  bool force_bump) {
  if (expected_ts > 0) {
    // Acquire `commit_queue_mu_ -> wal_sync_mu_ -> publish_mu_ ->
    // watermark_->mu_` (strictly obeying the pipeline lock hierarchy) so the
    // idle watermark bump never races with an active Stage 1 Leader or
    // in-flight Stage 2/3 batch and keeps `next_publish_ts_` synchronized.
    std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
    if (!active_leader_ &&
        (force_bump || expected_ts != last_idle_gc_bumped_ts_) &&
        registry_->ActiveTxnCount() == 0) {
      std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
      assert(!wal_sync_in_progress_);
      std::lock_guard<std::mutex> p_lock(publish_mu_);
      if (!wal_sync_poisoned_ && (next_publish_ts_ - 1) == expected_ts &&
          watermark_->TryAdvanceIdleTs(expected_ts)) {
        const uint64_t new_ts = expected_ts + 1;
        written_to_wal_ts_.store(new_ts, std::memory_order_release);
        if (sync_wal_) {
          const uint64_t prev_synced =
              synced_ts_.load(std::memory_order_relaxed);
          synced_ts_.store(std::max(prev_synced, new_ts),
                           std::memory_order_release);
        }
        next_publish_ts_ = new_ts + 1;
        last_idle_gc_bumped_ts_ = new_ts;
      }
    }
  }

  // Re-sample `OldestActiveReadTs` with `seq_cst` AFTER `TryAdvanceIdleTs`'s
  // `seq_cst` store to `visible_ts_`: by Dekker total order against
  // `ActiveTxnRegistry::RegisterWithSampler`, any concurrent `Begin()` either
  // pinned `min_read_ts <= its read_ts` (observed here) or observed the bumped
  // `visible_ts_`, guaranteeing zero overshoot.
  return registry_->OldestActiveReadTs(watermark_->VisibleTs());
}

bool TxnManager::HasTableWritesAfter(uint32_t table_id,
                                     uint64_t read_ts) const {
  return table_write_ts_tracker_ != nullptr &&
         table_write_ts_tracker_->HasWritesAfter(table_id, read_ts);
}

CommitPipelineStats TxnManager::GetCommitPipelineStats() const noexcept {
  return CommitPipelineStats{
      .total_batches = stat_total_batches_.load(std::memory_order_acquire),
      .coalesced_batches =
          stat_coalesced_batches_.load(std::memory_order_acquire),
      .committed_txns = stat_committed_txns_.load(std::memory_order_acquire),
      .barrier_batches = stat_barrier_batches_.load(std::memory_order_acquire),
      .max_batch_size = stat_max_batch_size_.load(std::memory_order_acquire),
      .failed_batches = stat_failed_batches_.load(std::memory_order_acquire),
      .wal_sync_calls = stat_wal_sync_calls_.load(std::memory_order_acquire),
      .coalesced_wal_syncs =
          stat_coalesced_wal_syncs_.load(std::memory_order_acquire),
  };
}

void TxnManager::SetBeforeWriteBatchHookForTest(
    std::function<Status(size_t batch_txn_count)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  before_write_batch_hook_ = std::move(hook);
  has_test_hooks_.store(static_cast<bool>(before_write_batch_hook_) ||
                            static_cast<bool>(before_stage2_hook_) ||
                            static_cast<bool>(before_wal_sync_hook_),
                        std::memory_order_release);
}

void TxnManager::SetBeforeStage2HookForTest(
    std::function<void(uint64_t max_ts)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  before_stage2_hook_ = std::move(hook);
  has_test_hooks_.store(static_cast<bool>(before_write_batch_hook_) ||
                            static_cast<bool>(before_stage2_hook_) ||
                            static_cast<bool>(before_wal_sync_hook_),
                        std::memory_order_release);
}

void TxnManager::SetBeforeWalSyncHookForTest(
    std::function<Status(uint64_t max_ts)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  before_wal_sync_hook_ = std::move(hook);
  has_test_hooks_.store(static_cast<bool>(before_write_batch_hook_) ||
                            static_cast<bool>(before_stage2_hook_) ||
                            static_cast<bool>(before_wal_sync_hook_),
                        std::memory_order_release);
}

void TxnManager::SetLargeTxnChunkHook(
    std::function<Status(size_t chunk_idx)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  large_txn_chunk_hook_ = std::move(hook);
}

void TxnManager::SetRecoveryChunkHook(
    std::function<Status(size_t chunk_idx)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  recovery_chunk_hook_ = std::move(hook);
}

void TxnManager::SetStartupRecoveryChunkHookForTest(
    std::function<Status(size_t chunk_idx)> hook) {
  std::lock_guard<std::mutex> lock(StartupRecoveryHookMutex());
  StartupRecoveryHookSlot() = std::move(hook);
}

void TxnManager::SetPostCommitMutationCallback(PostCommitMutationCallback cb) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  post_commit_mutation_cb_ = std::move(cb);
}

void TxnManager::SetPostCommitSidecarDdlCallback(
    PostCommitSidecarDdlCallback cb) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  post_commit_sidecar_ddl_cb_ = std::move(cb);
}

void TxnManager::SetPostAbortCallback(PostAbortCallback cb) {
  std::lock_guard<std::mutex> lock(post_abort_cb_->mu);
  post_abort_cb_->cb = std::move(cb);
}

void TxnManager::SetPaxLedgerCallbacks(StagePaxLedgerOpsCallback stage_cb,
                                       PublishPaxLedgerOpsCallback publish_cb) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  stage_pax_ledger_cb_ = std::move(stage_cb);
  publish_pax_ledger_cb_ = std::move(publish_cb);
}

void TxnManager::SetPaxOrphanCleanupCallback(PaxOrphanCleanupCallback cb) {
  std::lock_guard<std::mutex> lock(pax_orphan_cb_->mu);
  pax_orphan_cb_->cb = std::move(cb);
}

size_t TxnManager::PendingCommitQueueSizeForTest() const {
  std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
  return commit_queue_.size();
}

}  // namespace rocksql
