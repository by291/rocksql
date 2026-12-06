// =============================================================================
// txn/txn_manager.cpp — MVCC Timestamp Oracle, Watermark & Group Commit Manager
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rocksdb/comparator.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "common/binary_codec.hpp"
#include "common/blocking_wait_scope.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "txn/active_txn_registry.hpp"

namespace rocksql {
namespace {

std::string EncodeUint64BE(uint64_t value) {
  std::string out;
  out.reserve(8);
  binary_codec::AppendU64Be(&out, value);
  return out;
}

uint64_t DecodeUint64BE(std::string_view bytes) {
  return binary_codec::DecodeU64Be(bytes.data());
}

}  // namespace

// =============================================================================
// TxnManager Internal Pipeline Types & Constructor
// =============================================================================

// Stack-allocated request node queued onto `TxnManager::commit_queue_`.
// Zero heap allocation on the hot commit path; lifetime is guaranteed by
// holding `req->mu` across `req->cv.notify_one()` so a spuriously woken
// Follower can never exit `Commit()` and unwind its stack before `notify_one()`
// completes.
struct TxnManager::CommitRequest {
  enum class Role {
    FOLLOWER,
    LEADER,
    DONE,
  };

  Transaction* txn = nullptr;
  bool is_barrier = false;
  bool force_solo = false;
  size_t estimated_bytes = 0;

  std::mutex mu;
  std::condition_variable cv;
  Role role = Role::FOLLOWER;

  Status status = Status::Ok();
  uint64_t commit_ts = 0;
  bool bumped_ts = false;
};

struct TxnManager::InBatchKeyState {
  uint64_t commit_ts = 0;
  bool is_tombstone = false;
};

struct TxnManager::StagedTxnWrites {
  bool has_surviving_data_writes = false;
  std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table;
  std::unordered_map<uint32_t, uint64_t> table_mutations;
  std::unordered_set<uint32_t> written_table_ids;
  std::vector<std::pair<std::string, bool>> pending_in_batch_updates;
};

TxnManager::TxnManager(
    RocksEngine* engine, bool sync_wal, GroupCommitConfig group_commit_config,
    TxnBufferConfig txn_buffer_config,
    std::shared_ptr<TxnWriteMemoryCounter> write_mem_counter)
    : engine_(engine),
      sync_wal_(sync_wal),
      group_commit_config_(group_commit_config),
      txn_buffer_config_(std::move(txn_buffer_config)),
      watermark_(std::make_shared<CommitWatermarkTracker>(0)),
      registry_(std::make_shared<detail::ActiveTxnRegistry>()),
      lock_manager_(std::make_shared<LockManager>()),
      ssi_manager_(std::make_shared<SsiManager>()),
      table_write_ts_tracker_(std::make_shared<TableWriteTsTracker>()),
      write_mem_counter_(std::move(write_mem_counter)) {
  // Clamp batch ceilings so programmatic callers passing 0 never wedge or spin
  // the group-commit drain loop (`always commit at least 1 txn per batch`).
  group_commit_config_.max_batch_size =
      std::max<uint32_t>(1, group_commit_config_.max_batch_size);
  group_commit_config_.max_batch_bytes =
      std::max<uint64_t>(1, group_commit_config_.max_batch_bytes);

  if (engine_ == nullptr) {
    init_status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager initialized with null RocksEngine");
    assert(false && "TxnManager requires non-null RocksEngine");
    return;
  }

  if (txn_buffer_config_.spill_dir.empty() && !engine_->data_dir().empty()) {
    txn_buffer_config_.spill_dir =
        (std::filesystem::path(engine_->data_dir()) / "tmp").string();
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
    recovered_ts = DecodeUint64BE(*sys_meta.value());
  }

  recovered_ts = std::max(recovered_ts, engine_->FullHistoryTsLow());
  watermark_ = std::make_shared<CommitWatermarkTracker>(recovered_ts);
}

std::unique_ptr<Transaction> TxnManager::Begin(
    IsolationLevel iso, AccessMode mode, bool deferrable, uint32_t session_pid,
    std::optional<uint64_t> preallocated_txn_id) {
  const uint64_t txn_id =
      (preallocated_txn_id.has_value() && *preallocated_txn_id != 0)
          ? *preallocated_txn_id
          : next_txn_id_.fetch_add(1, std::memory_order_relaxed);

  // Pin `read_ts` and publish the active entry on this transaction's shard via
  // `RegisterWithSampler` (2-step Dekker `seq_cst` pre-pin). For
  // `SERIALIZABLE`, run sampling inside `RegisterTxnWithSnapshot` so
  // `SsiManager::graph_mu_ -> ActiveTxnRegistry::Shard::mu` serializes
  // snapshot selection against `FinalizeCommitBatch()`.
  auto sample_visible = [&]() -> uint64_t { return watermark_->VisibleTs(); };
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
      txn_buffer_config_, write_mem_counter_));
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

bool TxnManager::AcquireLeadershipOrWait(CommitRequest* req) {
  {
    std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
    if (!active_leader_) {
      // Uncontended fast path: skip the queue and assume the active Leader
      // role directly on the calling thread with zero context switches.
      active_leader_ = true;
      leader_dml_bytes_ = req->is_barrier ? 0 : req->estimated_bytes;
      req->role = CommitRequest::Role::LEADER;
      return true;
    }

    commit_queue_.push_back(req);
    if (req->is_barrier) {
      ++queued_barrier_count_;
    } else {
      ++queued_dml_count_;
      if (req->force_solo) {
        ++queued_force_solo_count_;
      }
      queued_dml_bytes_ += req->estimated_bytes;
    }

    // Wake a Leader sleeping inside `delay_us` immediately if a solo barrier
    // or solo spilled txn arrives, or if queued DML transactions saturate
    // either batch ceiling.
    if (req->is_barrier || req->force_solo ||
        queued_dml_count_ + 1 >= group_commit_config_.max_batch_size ||
        leader_dml_bytes_ + queued_dml_bytes_ >=
            group_commit_config_.max_batch_bytes) {
      leader_wait_cv_.notify_one();
    }
  }

  // Wait outside `commit_queue_mu_` so `commit_queue_mu_` and
  // `CommitRequest::mu` remain strictly independent leaf mutexes. Wrap the
  // contended sleep in `ScopedBlockingWait` (strictly outside `req->mu`) so a
  // follower waiting behind a group-commit WAL fsync never pins a `WorkerPool`
  // compute slot.
  std::unique_lock<std::mutex> req_lock(req->mu);
  if (req->role == CommitRequest::Role::FOLLOWER) {
    req_lock.unlock();
    {
      ScopedBlockingWait blocking_wait;
      req_lock.lock();
      req->cv.wait(req_lock, [&]() {
        return req->role != CommitRequest::Role::FOLLOWER;
      });
      const bool is_leader = (req->role == CommitRequest::Role::LEADER);
      req_lock.unlock();
      return is_leader;
    }
  }
  return req->role == CommitRequest::Role::LEADER;
}

void TxnManager::ReleaseOrHandoffLeader() {
  CommitRequest* next_leader = nullptr;
  {
    std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
    if (commit_queue_.empty()) {
      assert(queued_dml_count_ == 0 && queued_dml_bytes_ == 0 &&
             queued_barrier_count_ == 0 && queued_force_solo_count_ == 0);
      active_leader_ = false;
      leader_dml_bytes_ = 0;
      return;
    }

    next_leader = commit_queue_.front();
    commit_queue_.pop_front();
    if (next_leader->is_barrier) {
      --queued_barrier_count_;
      leader_dml_bytes_ = 0;
    } else {
      --queued_dml_count_;
      if (next_leader->force_solo) {
        --queued_force_solo_count_;
      }
      queued_dml_bytes_ -= next_leader->estimated_bytes;
      leader_dml_bytes_ = next_leader->estimated_bytes;
    }
  }

  // Critical C++ lifetime rule: `next_leader` lives on the waiter's stack.
  // Hold `next_leader->mu` across `notify_one()` so a spuriously woken waiter
  // cannot observe `role == LEADER`, complete its commit, and destroy its stack
  // frame while `notify_one()` is still accessing `next_leader->cv`.
  std::lock_guard<std::mutex> next_lock(next_leader->mu);
  next_leader->role = CommitRequest::Role::LEADER;
  next_leader->cv.notify_one();
}

void TxnManager::NotifyFollowerLocked(CommitRequest* req, Status status,
                                      uint64_t commit_ts, bool bumped_ts) {
  // Hold `req->mu` across `cv.notify_one()` for the exact same stack-lifetime
  // UAF prevention: a spuriously woken Follower cannot unwind `Commit()` and
  // destroy `req` before `notify_one()` returns.
  std::lock_guard<std::mutex> lock(req->mu);
  req->status = std::move(status);
  req->commit_ts = commit_ts;
  req->bumped_ts = bumped_ts;
  req->role = CommitRequest::Role::DONE;
  req->cv.notify_one();
}

Status TxnManager::InvokeBeforeWriteBatchHook(size_t batch_txn_count) const {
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

void TxnManager::UpdateMaxBatchSizeStat(uint64_t batch_size) noexcept {
  uint64_t cur = stat_max_batch_size_.load(std::memory_order_relaxed);
  while (batch_size > cur &&
         !stat_max_batch_size_.compare_exchange_weak(
             cur, batch_size, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

void TxnManager::CompleteCommittedTransaction(Transaction* txn) {
  txn->write_buffer_.Clear();
  txn->state_ = Transaction::State::COMMITTED;
  // Row locks MUST be released strictly AFTER `watermark_->Complete()` AND
  // `SsiManager::FinalizeCommitBatch()` / `FinalizeCommit()`, guaranteeing that
  // any woken row-lock waiter observes the committed row in RocksDB,
  // `CurrentTimestamp()`, `GetLatestCommittedRow()`, and `SsiManager`.
  if (lock_manager_) {
    lock_manager_->ReleaseAll(txn->txn_id_);
  }
  registry_->Unregister(txn->txn_id_);
}

Status TxnManager::ExecuteReadOnlyCommitFastPath(
    Transaction* txn, TxnCommitParticipant* participant, bool has_overlay) {
  if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_) {
    if (Status ssi_st = ssi_manager_->OnReadOnlyCommit(
            txn->txn_id_, watermark_->VisibleTs());
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  if (has_overlay && participant != nullptr) {
    participant->ApplyCommit(txn->txn_id_, /*plan=*/nullptr,
                             /*effective_commit_ts=*/0);
  }
  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

Status TxnManager::StageAndValidateTxnWrites(
    const Transaction& txn, uint64_t candidate_ts, rocksdb::WriteBatch* batch,
    const InBatchWriteMap* in_batch_writes, const TxnCommitPlan* plan,
    bool track_ssi, StagedTxnWrites* out) const {
  assert(batch != nullptr && out != nullptr);
  *out = StagedTxnWrites{};

  constexpr size_t kValidationChunkSize = 256;
  constexpr uint64_t kMaxUdtTs = std::numeric_limits<uint64_t>::max();

  std::string ts_buf;
  rocksdb::EncodeU64Ts(candidate_ts, &ts_buf);
  const rocksdb::Slice ts_slice(ts_buf);

  const uint64_t visible_ts = watermark_->VisibleTs();

  struct ChunkEntry {
    std::string logical_key;
    WriteEntry write_entry;
    uint64_t conflict_ts = 0;
    bool from_in_batch = false;
    bool in_batch_is_tombstone = false;
    uint64_t in_batch_commit_ts = 0;
  };

  std::vector<ChunkEntry> chunk;
  chunk.reserve(kValidationChunkSize);

  std::vector<size_t> db_item_indices;
  std::vector<std::string_view> db_lookup_keys;
  std::vector<uint64_t> db_commit_ts;
  std::vector<bool> db_found;

  auto decode_table_row_tid =
      [](std::string_view lk) noexcept -> std::optional<uint32_t> {
    if (lk.size() < 6 || static_cast<uint8_t>(lk[0]) != KeyCodec::kTablePrefix ||
        lk[5] != '\0') {
      return std::nullopt;
    }
    const uint32_t tid =
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[1])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[3])) << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(lk[4]));
    return tid;
  };

  // Validates the accumulated ascending-order chunk with ONE batched native
  // `DB::MultiGet` call and immediately appends validated writes into `batch`.
  auto flush_chunk = [&]() -> Status {
    if (chunk.empty()) {
      return Status::Ok();
    }

    db_item_indices.clear();
    db_lookup_keys.clear();
    db_item_indices.reserve(chunk.size());
    db_lookup_keys.reserve(chunk.size());

    for (size_t i = 0; i < chunk.size(); ++i) {
      if (!chunk[i].from_in_batch) {
        db_item_indices.push_back(i);
        db_lookup_keys.emplace_back(chunk[i].logical_key);
      }
    }

    if (!db_lookup_keys.empty()) {
      // `ForEachCommittedWrite` yields keys in strictly ascending order, so
      // `db_lookup_keys` is already sorted for `sorted_input = true`. Pass
      // `values_out = nullptr` to skip row-payload copies during validation.
      if (Status mg_st = engine_->MultiGetAtTimestamp(
              db_lookup_keys, kMaxUdtTs, /*values_out=*/nullptr, &db_commit_ts,
              &db_found);
          !mg_st.ok()) {
        return mg_st;
      }
    }

    size_t db_pos = 0;
    for (size_t i = 0; i < chunk.size(); ++i) {
      ChunkEntry& item = chunk[i];

      bool latest_exists = false;
      bool latest_is_tombstone = false;
      uint64_t latest_ts = 0;

      if (item.from_in_batch) {
        latest_exists = true;
        latest_is_tombstone = item.in_batch_is_tombstone;
        latest_ts = item.in_batch_commit_ts;
      } else {
        assert(db_pos < db_item_indices.size() && db_item_indices[db_pos] == i);
        if (db_found[db_pos]) {
          latest_exists = true;
          latest_is_tombstone = false;
          latest_ts = db_commit_ts[db_pos];
        }
        ++db_pos;
      }

      if (!item.write_entry.is_delete &&
          item.write_entry.intent == WriteIntent::INSERT) {
        // Concurrent INSERTs enforce uniqueness before timestamp checks so
        // PostgreSQL clients observe SQLSTATE 23505 (unique_violation), while
        // an INSERT following a tombstone succeeds at a newer commit_ts.
        if (latest_exists && !latest_is_tombstone) {
          return Status::Error(
              SqlState::UNIQUE_VIOLATION,
              "duplicate key value violates unique constraint");
        }
      } else {
        if (latest_exists) {
          // First-Committer-Wins: covers both live newer versions in RocksDB
          // and same-batch `in_batch_writes` live OR tombstone writes.
          if (latest_ts > item.conflict_ts) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        } else {
          // DB `MultiGet` returned NotFound: check whether a concurrent
          // `DELETE` committed strictly after `item.conflict_ts` (either
          // deleting a row live at `conflict_ts`, or inserting and deleting a
          // row inside `[conflict_ts + 1, visible_ts]`).
          auto snap_res = engine_->GetAtTimestamp(
              item.logical_key, item.conflict_ts, /*value_out=*/nullptr);
          if (!snap_res.ok()) {
            return snap_res.status();
          }
          if (snap_res.value()) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }

          if (visible_ts > item.conflict_ts) {
            auto post_put_res = engine_->HasPutInTimestampRange(
                item.logical_key, item.conflict_ts + 1, visible_ts);
            if (!post_put_res.ok()) {
              return post_put_res.status();
            }
            if (post_put_res.value()) {
              return Status::Error(
                  SqlState::SERIALIZATION_FAILURE,
                  "could not serialize access due to concurrent update");
            }
          }
        }
      }

      // Stage directly into `batch` in the same single pass.
      rocksdb::ColumnFamilyHandle* cf = engine_->DataCfForKey(item.logical_key);
      if (item.write_entry.is_delete) {
        batch->Delete(cf, item.logical_key, ts_slice);
      } else {
        batch->Put(cf, item.logical_key, ts_slice, item.write_entry.value);
      }

      if (track_ssi) {
        const uint32_t table_id = SsiManager::DecodeKeyTableId(item.logical_key);
        out->written_keys_by_table[table_id].push_back(item.logical_key);
      }

      if (const auto tid = decode_table_row_tid(item.logical_key);
          tid.has_value()) {
        // Always record `tid` for `TableWriteTsTracker` even when DDL skips
        // `AUTO-ANALYZE` counting (`TRUNCATE`, row-rewriting `ALTER TABLE`).
        out->written_table_ids.insert(*tid);
        if (plan == nullptr || (!plan->ClearedStatsTableIds().contains(*tid) &&
                                !plan->DroppedCommittedTableIds().contains(*tid))) {
          ++out->table_mutations[*tid];
        }
      }

      if (in_batch_writes != nullptr) {
        out->pending_in_batch_updates.emplace_back(std::move(item.logical_key),
                                                   item.write_entry.is_delete);
      }
    }

    chunk.clear();
    return Status::Ok();
  };

  // Mark a `WriteBatch` savepoint so any conflict, I/O error, or subsequent
  // SSI failure unwinds this transaction's staged writes in O(1) without
  // disturbing earlier accepted siblings in a coalesced Group Commit batch.
  batch->SetSavePoint();

  Status stage_status = Status::Ok();
  const Status scan_st = txn.write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry,
          std::optional<uint64_t> recorded_conflict_ts) -> bool {
        if (plan != nullptr && plan->IsKeyDropped(logical_key)) {
          return true;
        }
        out->has_surviving_data_writes = true;

        uint64_t conflict_ts = txn.read_ts_;
        if (txn.isolation_level_ == IsolationLevel::READ_COMMITTED &&
            recorded_conflict_ts.has_value()) {
          conflict_ts = *recorded_conflict_ts;
        }

        ChunkEntry item;
        item.logical_key.assign(logical_key.data(), logical_key.size());
        item.write_entry = entry;
        item.conflict_ts = conflict_ts;

        if (in_batch_writes != nullptr) {
          if (const auto batch_it = in_batch_writes->find(logical_key);
              batch_it != in_batch_writes->end()) {
            item.from_in_batch = true;
            item.in_batch_is_tombstone = batch_it->second.is_tombstone;
            item.in_batch_commit_ts = batch_it->second.commit_ts;
          }
        }

        chunk.push_back(std::move(item));
        if (chunk.size() >= kValidationChunkSize) {
          stage_status = flush_chunk();
          return stage_status.ok();
        }
        return true;
      });

  if (stage_status.ok() && scan_st.ok()) {
    stage_status = flush_chunk();
  }

  Status final_st = !stage_status.ok() ? std::move(stage_status) : scan_st;
  if (!final_st.ok()) {
    (void)batch->RollbackToSavePoint();
    return final_st;
  }

  return Status::Ok();
}

Status TxnManager::ExecuteDmlGroupBatch(CommitRequest* leader_req) {
  // Phase 1: Optional `delay_us` accumulation window + FIFO queue drain of
  // non-barrier, non-force_solo DML requests up to `max_batch_size` /
  // `max_batch_bytes`. Stops strictly before any barrier or `force_solo`
  // request so DDL, `CommitExternalBatch`, and spilled transactions always
  // execute solo on their own calling threads.
  std::vector<CommitRequest*> batch;
  batch.push_back(leader_req);
  uint64_t batch_bytes = leader_req->estimated_bytes;

  if (!leader_req->force_solo) {
    std::unique_lock<std::mutex> q_lock(commit_queue_mu_);
    if (group_commit_config_.delay_us > 0) {
      // Bound wait duration to avoid `steady_clock::time_point` overflow.
      constexpr uint64_t kMaxDelayUs = 60ULL * 1000ULL * 1000ULL;
      const uint64_t bounded_delay_us =
          std::min(group_commit_config_.delay_us, kMaxDelayUs);
      const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::microseconds(bounded_delay_us);
      auto ready_to_seal = [&]() -> bool {
        return queued_barrier_count_ > 0 || queued_force_solo_count_ > 0 ||
               queued_dml_count_ + 1 >= group_commit_config_.max_batch_size ||
               leader_req->estimated_bytes + queued_dml_bytes_ >=
                   group_commit_config_.max_batch_bytes;
      };
      if (!ready_to_seal()) {
        q_lock.unlock();
        {
          ScopedBlockingWait blocking_wait;
          q_lock.lock();
          (void)leader_wait_cv_.wait_until(q_lock, deadline, ready_to_seal);
          q_lock.unlock();
        }
        q_lock.lock();
      }
    }

    while (!commit_queue_.empty() && !commit_queue_.front()->is_barrier &&
           !commit_queue_.front()->force_solo &&
           batch.size() < group_commit_config_.max_batch_size) {
      CommitRequest* candidate = commit_queue_.front();
      if (batch_bytes > group_commit_config_.max_batch_bytes ||
          candidate->estimated_bytes >
              group_commit_config_.max_batch_bytes - batch_bytes) {
        break;
      }

      commit_queue_.pop_front();
      --queued_dml_count_;
      queued_dml_bytes_ -= candidate->estimated_bytes;
      batch_bytes += candidate->estimated_bytes;
      batch.push_back(candidate);
    }
  }

  // Phase 2: Sequential single-pass MVCC validation + UDT WriteBatch staging
  // + same-batch SSI validation across `batch`. Rejected transactions (`23505`
  // / `40001`) roll back their `WriteBatch` savepoint in O(1), leaving
  // `merged_batch`, `in_batch_writes`, and `SsiManager` untouched so innocent
  // siblings still commit together and consume no wasted timestamps.
  struct AcceptedTxn {
    CommitRequest* req = nullptr;
    uint64_t commit_ts = 0;
    bool track_ssi = false;
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table;
    std::vector<uint32_t> written_table_ids;
    SsiPreparedCommit ssi_prepared;
  };

  std::vector<AcceptedTxn> accepted_txns;
  accepted_txns.reserve(batch.size());

  // Owned `std::string` keys in `in_batch_writes` never dangle even if a
  // transaction's write buffer spilled; skipped entirely when `batch.size() == 1`.
  const bool track_in_batch = (batch.size() > 1);
  InBatchWriteMap in_batch_writes;
  rocksdb::WriteBatch merged_batch;

  // Only the active Leader ever allocates from `watermark_`, so `base_ts`
  // remains constant throughout this loop and `AllocateBatch(accepted_count)`
  // is guaranteed to return `[base_ts + 1, base_ts + accepted_count]`.
  const uint64_t base_ts = watermark_->AllocatedTs();

  // Track committed table-row mutations (`KeyCodec::kTablePrefix == 0x01` only,
  // excluding secondary index `0x02` keys) across all accepted transactions in
  // this group batch so `AUTO-ANALYZE` counts exact committed row changes.
  std::unordered_map<uint32_t, uint64_t> batch_table_mutations;

  for (CommitRequest* r : batch) {
    const uint64_t accepted_so_far = accepted_txns.size();
    if (base_ts == std::numeric_limits<uint64_t>::max() ||
        accepted_so_far >= std::numeric_limits<uint64_t>::max() - base_ts) {
      r->status = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit exhausted uint64_t commit timestamps");
      continue;
    }
    const uint64_t candidate_ts = base_ts + accepted_so_far + 1;

    const bool track_ssi =
        r->txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
        !r->txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;

    StagedTxnWrites staged;
    Status stage_st = StageAndValidateTxnWrites(
        *r->txn, candidate_ts, &merged_batch,
        track_in_batch ? &in_batch_writes : nullptr, /*plan=*/nullptr,
        track_ssi, &staged);
    if (!stage_st.ok()) {
      r->status = std::move(stage_st);
      continue;
    }

    SsiPreparedCommit ssi_prepared;
    if (track_ssi) {
      if (Status ssi_st = ssi_manager_->ValidateCommit(
              r->txn->txn_id_, candidate_ts, staged.written_keys_by_table,
              &ssi_prepared);
          !ssi_st.ok()) {
        (void)merged_batch.RollbackToSavePoint();
        r->status = std::move(ssi_st);
        continue;
      }
    }

    // Transaction accepted into the merged WAL batch: commit its savepoint and
    // publish its keys into `in_batch_writes` so later siblings observe them.
    (void)merged_batch.PopSavePoint();
    if (track_in_batch) {
      for (auto& [lk, is_del] : staged.pending_in_batch_updates) {
        in_batch_writes.insert_or_assign(
            std::move(lk), InBatchKeyState{
                               .commit_ts = candidate_ts,
                               .is_tombstone = is_del,
                           });
      }
    }

    for (const auto& [tid, cnt] : staged.table_mutations) {
      batch_table_mutations[tid] += cnt;
    }
    std::vector<uint32_t> txn_written_table_ids(
        staged.written_table_ids.begin(), staged.written_table_ids.end());

    r->status = Status::Ok();
    r->commit_ts = candidate_ts;
    r->bumped_ts = true;
    accepted_txns.push_back(AcceptedTxn{
        .req = r,
        .commit_ts = candidate_ts,
        .track_ssi = track_ssi,
        .written_keys_by_table = std::move(staged.written_keys_by_table),
        .written_table_ids = std::move(txn_written_table_ids),
        .ssi_prepared = std::move(ssi_prepared),
    });
  }

  // All-rejected batch (`accepted_count == 0`): skip timestamp allocation,
  // `before_write_batch_hook_`, and `engine_->WriteBatch` (0 fsyncs), release
  // or hand off leadership cleanly, and wake Followers with their per-txn
  // conflict errors.
  if (accepted_txns.empty()) {
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  // Phase 3: Allocate contiguous timestamps from `CommitWatermarkTracker`,
  // stamp ONE `meta:last_commit_ts` equal to `max_ts`, and execute ONE durable
  // RocksDB `WriteBatch`.
  const uint64_t accepted_count = accepted_txns.size();
  std::vector<uint64_t> pending_ssi_ids;
  pending_ssi_ids.reserve(accepted_count);
  for (const AcceptedTxn& item : accepted_txns) {
    if (item.track_ssi) {
      pending_ssi_ids.push_back(item.req->txn->txn_id_);
    }
  }

  auto first_ts_res = watermark_->AllocateBatch(accepted_count);
  if (!first_ts_res.ok()) {
    if (!pending_ssi_ids.empty() && ssi_manager_) {
      ssi_manager_->CancelPendingCommits(pending_ssi_ids);
    }
    for (AcceptedTxn& item : accepted_txns) {
      item.req->status = first_ts_res.status();
      item.req->commit_ts = 0;
      item.req->bumped_ts = false;
    }
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  const uint64_t first_ts = first_ts_res.value();
  assert(first_ts == base_ts + 1 &&
         "Active Leader timestamp allocation diverged from base_ts");
  const uint64_t max_ts = base_ts + accepted_count;
  merged_batch.Put(engine_->cf_sys(), kLastCommitTsMetaKey,
                   EncodeUint64BE(max_ts));

  Status write_status = InvokeBeforeWriteBatchHook(accepted_count);
  if (write_status.ok()) {
    write_status = engine_->WriteBatch(&merged_batch, sync_wal_);
  }

  // WriteBatch / hook failure: nothing entered RocksDB MemTable. Immediately
  // clear pending SSI `committing` state, rewind `watermark_` via
  // `RollbackOrSettle` (keeping `VisibleTs()` unchanged and reclaiming tail
  // timestamps), preserve per-txn `23505`/`40001` errors on rejected siblings,
  // and deliver `write_status` to every accepted member.
  if (!write_status.ok()) {
    if (!pending_ssi_ids.empty() && ssi_manager_) {
      ssi_manager_->CancelPendingCommits(pending_ssi_ids);
    }
    watermark_->RollbackOrSettle(first_ts, accepted_count);
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);

    for (AcceptedTxn& item : accepted_txns) {
      item.req->status = write_status;
      item.req->commit_ts = 0;
      item.req->bumped_ts = false;
    }

    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  // Phase 4: Strict publication & handoff order after durable `WriteBatch`:
  //   1. Record per-table `last_write_ts_` strictly BEFORE `watermark_->Complete()`
  //      so any concurrent reader observing `VisibleTs() >= commit_ts` or running
  //      `HasTableWritesAfter` immediately sees the committed writes.
  //   2. `watermark_->Complete()` publishes `visible_ts_ = max_ts`.
  //   3. `ssi_manager_->FinalizeCommitBatch()` finalizes all accepted
  //      `SERIALIZABLE` txns in ascending `commit_ts` order under one lock.
  //   4. `ReleaseOrHandoffLeader()` immediately promotes the next queued
  //      Leader (allowing the next batch to start draining in parallel).
  //   5. Notify all Followers so they release locks and unregister in parallel.
  //   6. Run the Leader's own post-commit cleanup if `leader_req` succeeded.
  if (table_write_ts_tracker_) {
    for (const AcceptedTxn& item : accepted_txns) {
      for (uint32_t tid : item.written_table_ids) {
        table_write_ts_tracker_->RecordTableWrite(tid, item.commit_ts);
      }
    }
  }
  watermark_->Complete(first_ts, accepted_count);

  if (!pending_ssi_ids.empty() && ssi_manager_) {
    std::vector<SsiBatchCommitItem> ssi_items;
    ssi_items.reserve(pending_ssi_ids.size());
    for (AcceptedTxn& item : accepted_txns) {
      if (item.track_ssi) {
        ssi_items.push_back(SsiBatchCommitItem{
            item.req->txn->txn_id_,
            item.commit_ts,
            std::move(item.written_keys_by_table),
            std::move(item.ssi_prepared),
            {},
        });
      }
    }
    ssi_manager_->FinalizeCommitBatch(std::move(ssi_items));
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  if (accepted_count >= 2) {
    stat_coalesced_batches_.fetch_add(1, std::memory_order_relaxed);
  }
  stat_committed_txns_.fetch_add(accepted_count, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(accepted_count);

  ReleaseOrHandoffLeader();

  for (size_t i = 1; i < batch.size(); ++i) {
    NotifyFollowerLocked(batch[i], batch[i]->status, batch[i]->commit_ts,
                         batch[i]->bumped_ts);
  }

  // Publish committed per-table row modification counts strictly AFTER leader
  // handoff so `Catalog::mutation_mu_` never contends with group commit.
  if (!batch_table_mutations.empty()) {
    PostCommitMutationCallback cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      cb = post_commit_mutation_cb_;
    }
    if (cb) {
      cb(batch_table_mutations);
    }
  }

  if (!leader_req->status.ok()) {
    return leader_req->status;
  }

  CompleteCommittedTransaction(leader_req->txn);
  return Status::Ok();
}

Status TxnManager::ExecuteBarrierDdlCommit(Transaction* txn,
                                           TxnCommitParticipant* participant,
                                           bool has_overlay,
                                           TxnCommitPlan* plan) {
  const TxnCommitPlan* active_plan = has_overlay ? plan : nullptr;
  const bool has_ddl_changes =
      (active_plan != nullptr && active_plan->HasDdlChanges());
  const bool participant_needs_bump =
      (active_plan != nullptr && active_plan->NeedsTimestampBump());

  const uint64_t current_ts = watermark_->AllocatedTs();
  const bool can_bump = (current_ts < std::numeric_limits<uint64_t>::max());
  const uint64_t commit_ts = can_bump ? (current_ts + 1) : current_ts;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;

  // Step 1: Single-pass MVCC validation + UDT WriteBatch staging across all
  // surviving buffered writes (`!plan->IsKeyDropped(lk)`).
  rocksdb::WriteBatch batch;
  StagedTxnWrites staged;
  Status stage_st = StageAndValidateTxnWrites(
      *txn, commit_ts, &batch, /*in_batch_writes=*/nullptr, active_plan,
      track_ssi, &staged);
  if (!stage_st.ok()) {
    ReleaseOrHandoffLeader();
    return stage_st;
  }

  // If every buffered write belonged to objects dropped (or rolled back) in the
  // same transaction AND no net DDL mutations survive, release leadership
  // strictly BEFORE calling `participant->ApplyCommit()` via the fast path.
  if (!staged.has_surviving_data_writes && !has_ddl_changes) {
    (void)batch.RollbackToSavePoint();
    ReleaseOrHandoffLeader();
    return ExecuteReadOnlyCommitFastPath(txn, participant, has_overlay);
  }

  const bool bump_global_ts =
      staged.has_surviving_data_writes || participant_needs_bump ||
      (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
       has_ddl_changes);
  if (bump_global_ts && !can_bump) {
    (void)batch.RollbackToSavePoint();
    ReleaseOrHandoffLeader();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit exhausted uint64_t commit timestamps");
  }
  const uint64_t effective_commit_ts = bump_global_ts ? commit_ts : current_ts;

  static const std::unordered_set<uint32_t> kEmptyTableIds;
  const std::unordered_set<uint32_t>& dropped_committed_table_ids =
      (active_plan != nullptr) ? active_plan->DroppedCommittedTableIds()
                               : kEmptyTableIds;
  const std::unordered_set<uint32_t>& cleared_stats_table_ids =
      (active_plan != nullptr) ? active_plan->ClearedStatsTableIds()
                               : kEmptyTableIds;

  // Step 2: Run pure SSI validation strictly BEFORE writing RocksDB (covering
  // ALL durable commits, including pure-metadata `SERIALIZABLE` DDL with zero
  // data writes).
  SsiPreparedCommit ssi_prepared;
  if (track_ssi) {
    if (Status ssi_st = ssi_manager_->ValidateCommit(
            txn->txn_id_, commit_ts, staged.written_keys_by_table,
            &ssi_prepared, dropped_committed_table_ids);
        !ssi_st.ok()) {
      (void)batch.RollbackToSavePoint();
      ReleaseOrHandoffLeader();
      return ssi_st;
    }
  }
  (void)batch.PopSavePoint();

  if (active_plan != nullptr) {
    for (uint32_t tid : active_plan->RewrittenTableIds()) {
      staged.written_table_ids.insert(tid);
    }
    for (uint32_t tid : cleared_stats_table_ids) {
      staged.written_table_ids.insert(tid);
    }
    for (uint32_t tid : dropped_committed_table_ids) {
      staged.written_table_ids.insert(tid);
    }
  }

  if (bump_global_ts) {
    auto alloc_res = watermark_->AllocateBatch(1);
    if (!alloc_res.ok()) {
      if (track_ssi) {
        ssi_manager_->OnAbort(txn->txn_id_);
      }
      ReleaseOrHandoffLeader();
      return alloc_res.status();
    }
    assert(alloc_res.value() == commit_ts);
    batch.Put(engine_->cf_sys(), kLastCommitTsMetaKey,
              EncodeUint64BE(commit_ts));
  }

  // Step 3: Persist to RocksDB BEFORE advancing `watermark_->VisibleTs()`.
  // Delegate participant metadata staging + atomic persistence lock wrapping
  // (e.g. `Catalog::meta_seq_persist_mu_`) through `StageAndWriteBatch()`.
  Status write_status = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
  if (write_status.ok()) {
    if (has_overlay && participant != nullptr && plan != nullptr) {
      write_status = participant->StageAndWriteBatch(
          plan, effective_commit_ts, &batch,
          [&]() { return engine_->WriteBatch(&batch, sync_wal_); });
    } else {
      write_status = engine_->WriteBatch(&batch, sync_wal_);
    }
  }
  if (!write_status.ok()) {
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    if (bump_global_ts) {
      watermark_->RollbackOrSettle(commit_ts, 1);
    }
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
    ReleaseOrHandoffLeader();
    return write_status;
  }

  // Step 4: Strict publish-before-handoff & release order:
  //   1. Record `table_write_ts_tracker_` and `watermark_->Complete()` BEFORE
  //      `SsiManager::FinalizeCommit()`.
  //   2. `ReleaseOrHandoffLeader()` strictly BEFORE
  //      `participant->ApplyCommit()` so `Catalog::cache_mu_` is NEVER
  //      acquired while holding the active Leader role.
  //   3. `LockManager::ReleaseAll()` strictly last inside
  //      `CompleteCommittedTransaction()`.
  if (table_write_ts_tracker_ && effective_commit_ts > 0) {
    for (uint32_t tid : staged.written_table_ids) {
      table_write_ts_tracker_->RecordTableWrite(tid, effective_commit_ts);
    }
  }
  if (bump_global_ts) {
    watermark_->Complete(commit_ts, 1);
  }
  if (track_ssi) {
    ssi_manager_->FinalizeCommit(txn->txn_id_, commit_ts,
                                 std::move(staged.written_keys_by_table),
                                 ssi_prepared, dropped_committed_table_ids);
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_barrier_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();

  if (has_overlay && participant != nullptr) {
    participant->ApplyCommit(txn->txn_id_, plan, effective_commit_ts);
  }
  if (!staged.table_mutations.empty()) {
    PostCommitMutationCallback cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      cb = post_commit_mutation_cb_;
    }
    if (cb) {
      cb(staged.table_mutations);
    }
  }
  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

Status TxnManager::Commit(Transaction* txn, TxnCommitParticipant* participant) {
  if (txn == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TxnManager::Commit called with null transaction");
  }
  if (!init_status_.ok()) {
    return init_status_;
  }
  if (txn->state_ != Transaction::State::ACTIVE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TxnManager::Commit called on non-active transaction");
  }
  if (txn->write_buffer_.HasUncommittedStatementWrites()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit called with uncommitted statement writes");
  }

  // Defense-in-depth: refuse to persist writes for a READ_ONLY transaction
  // even if a mutation bypassed upper-layer Session checks.
  if (txn->is_read_only() && !txn->write_buffer_.Empty()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute COMMIT with buffered writes in a read-only transaction");
  }

  // Extract any transactional DDL commit plan STRICTLY BEFORE entering the
  // commit pipeline so the global lock hierarchy (`LockManager` MDL ->
  // `Catalog::cache_mu_` -> `[Active Leader Role]`) is never inverted.
  const bool has_overlay =
      (participant != nullptr && participant->HasActiveOverlay(txn->txn_id_));
  std::unique_ptr<TxnCommitPlan> plan;
  if (has_overlay) {
    if (txn->is_read_only()) {
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute COMMIT with DDL changes in a read-only transaction");
    }
    auto plan_res = participant->PrepareCommit(txn->txn_id_);
    if (!plan_res.ok()) {
      return plan_res.status();
    }
    plan = std::move(plan_res).value();
  }

  // Always release any per-slot sequence/`_rowid` DDL barrier freezes installed
  // by `PrepareCommit()` on EVERY exit path (fast path, validation failure,
  // WAL failure, or post-commit cleanup; no-op once `ApplyCommit()` has
  // already applied and unfrozen them).
  struct ScopedOverlayBarrierRelease {
    TxnCommitParticipant* p = nullptr;
    uint64_t tid = 0;
    ~ScopedOverlayBarrierRelease() {
      if (p != nullptr) {
        p->ReleasePreparedBarriers(tid);
      }
    }
  } overlay_barrier_guard{has_overlay ? participant : nullptr, txn->txn_id_};

  // Read-only / net-empty fast path: skip commit pipeline, timestamp
  // increment, and WAL write when neither buffered `cf_data` writes nor
  // durable DDL mutations exist, while checking SSI read-only Pattern B
  // anomalies BEFORE clearing any no-op overlay.
  if (txn->write_buffer_.Empty() &&
      (!has_overlay || plan == nullptr || !plan->HasDdlChanges())) {
    return ExecuteReadOnlyCommitFastPath(txn, participant, has_overlay);
  }

  // Classify commit request:
  //   - `has_overlay == true`: solo barrier executed on the calling thread.
  //   - `!has_overlay && txn->write_buffer_.HasSpilledData()`: solo DML batch
  //     (no coalescing with concurrent writers).
  //   - `!has_overlay && !HasSpilledData()`: coalesced DML group commit.
  CommitRequest req;
  req.txn = txn;
  req.is_barrier = has_overlay;
  req.force_solo = (!has_overlay && txn->write_buffer_.HasSpilledData());
  req.estimated_bytes =
      has_overlay ? 0 : txn->write_buffer_.EstimatedWriteBytes();

  const bool is_leader = AcquireLeadershipOrWait(&req);
  if (has_overlay) {
    assert(is_leader &&
           "Barrier DDL CommitRequest must always wake as Leader");
    (void)is_leader;
    return ExecuteBarrierDdlCommit(txn, participant, has_overlay, plan.get());
  }

  if (is_leader) {
    return ExecuteDmlGroupBatch(&req);
  }

  // Woken as Follower (`req.role == DONE`): Leader already validated, persisted
  // to RocksDB, published `watermark_->Complete()`, and called
  // `SsiManager::FinalizeCommitBatch()`. Perform post-commit cleanup in
  // parallel on this caller's thread.
  if (!req.status.ok()) {
    return req.status;
  }

  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

Status TxnManager::CommitExternalBatch(
    const std::function<Status(uint64_t commit_ts, rocksdb::WriteBatch* batch)>&
        populate) {
  if (!init_status_.ok()) {
    return init_status_;
  }
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::CommitExternalBatch called with null RocksEngine");
  }
  if (!populate) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::CommitExternalBatch called with empty callback");
  }

  // Queue as a solo barrier so `populate` always runs on the caller's own
  // thread once promoted to the front of `commit_queue_`, preserving
  // `LockManager` MDL -> `Catalog::cache_mu_` -> `[Active Leader Role]`.
  CommitRequest req;
  req.is_barrier = true;
  const bool is_leader = AcquireLeadershipOrWait(&req);
  assert(is_leader &&
         "Barrier CommitExternalBatch must always wake as Leader on caller "
         "thread");
  (void)is_leader;

  const uint64_t current_ts = watermark_->AllocatedTs();
  if (current_ts == std::numeric_limits<uint64_t>::max()) {
    ReleaseOrHandoffLeader();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::CommitExternalBatch exhausted uint64_t commit timestamps");
  }
  const uint64_t commit_ts = current_ts + 1;

  rocksdb::WriteBatch batch;
  if (Status st = populate(commit_ts, &batch); !st.ok()) {
    // Return callback failures cleanly without touching RocksDB, allocating a
    // watermark span, or stalling subsequent queued commits.
    ReleaseOrHandoffLeader();
    return st;
  }

  auto alloc_res = watermark_->AllocateBatch(1);
  if (!alloc_res.ok()) {
    ReleaseOrHandoffLeader();
    return alloc_res.status();
  }
  assert(alloc_res.value() == commit_ts);

  batch.Put(engine_->cf_sys(), kLastCommitTsMetaKey,
            EncodeUint64BE(commit_ts));

  // Persist all cf_data/cf_index/cf_meta/cf_sys mutations together with
  // `meta:last_commit_ts` BEFORE calling `watermark_->Complete()` so concurrent
  // snapshots never race ahead of uncommitted or failed writes.
  Status write_status = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
  if (write_status.ok()) {
    write_status = engine_->WriteBatch(&batch, sync_wal_);
  }
  if (!write_status.ok()) {
    watermark_->RollbackOrSettle(commit_ts, 1);
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
    ReleaseOrHandoffLeader();
    return write_status;
  }

  watermark_->Complete(commit_ts, 1);
  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_barrier_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();
  return Status::Ok();
}

void TxnManager::Abort(Transaction* txn) {
  if (txn == nullptr || txn->state_ != Transaction::State::ACTIVE) {
    return;
  }

  txn->write_buffer_.Clear();
  txn->state_ = Transaction::State::ABORTED;
  // Clear SSI tracking BEFORE releasing row locks (mirroring Commit()'s
  // FinalizeCommit -> ReleaseAll ordering) so woken row-lock waiters never
  // observe a stale aborting transaction in SsiManager.
  if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_) {
    ssi_manager_->OnAbort(txn->txn_id_);
  }
  if (lock_manager_) {
    lock_manager_->ReleaseAll(txn->txn_id_);
  }
  registry_->Unregister(txn->txn_id_);
}

size_t TxnManager::ActiveTxnCount() const {
  return registry_->ActiveTxnCount();
}

uint64_t TxnManager::OldestActiveReadTs() const {
  return registry_->OldestActiveReadTs(watermark_->VisibleTs());
}

uint64_t TxnManager::TryAdvanceIdleWatermarkForGc(uint64_t expected_ts,
                                                  bool force_bump) {
  if (expected_ts > 0) {
    // Acquire `commit_queue_mu_` briefly so the idle watermark bump never races
    // with an active commit Leader allocating from `watermark_`. Lock order:
    // `commit_queue_mu_` -> `watermark_->mu_` (strict leaf).
    std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
    if (!active_leader_ && (force_bump || expected_ts != last_idle_gc_bumped_ts_) &&
        registry_->ActiveTxnCount() == 0) {
      if (watermark_->TryAdvanceIdleTs(expected_ts)) {
        last_idle_gc_bumped_ts_ = expected_ts + 1;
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
  };
}

void TxnManager::SetBeforeWriteBatchHookForTest(
    std::function<Status(size_t batch_txn_count)> hook) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  before_write_batch_hook_ = std::move(hook);
}

void TxnManager::SetPostCommitMutationCallback(PostCommitMutationCallback cb) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  post_commit_mutation_cb_ = std::move(cb);
}

size_t TxnManager::PendingCommitQueueSizeForTest() const {
  std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
  return commit_queue_.size();
}

}  // namespace rocksql
