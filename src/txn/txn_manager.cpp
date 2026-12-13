// =============================================================================
// txn/txn_manager.cpp — MVCC Timestamp Oracle, Watermark & Group Commit Manager
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/logging.hpp"
#include "runtime/observability/session_activity.hpp"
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

constexpr std::string_view kPendingLargeTxnPrefix = "pending_large_txn:";

// Cross-platform EMA-scaled adaptive WAL sync coalescing bounds:
//   - Below `kAdaptiveMinSyncUs` (e.g., fast local NVMe `fdatasync` at
//     100-250 us), adaptive coalescing stays completely disabled (`0 us`).
//   - Above `kAdaptiveMinSyncUs`, the coalesce budget is `min(ema / 16, 200 us)`
//     so slow fsync devices (cloud EBS, macOS APFS `F_FULLFSYNC`) break 2-wave
//     ping-pong phase-lock at <= ~5% of one fsync cost.
constexpr uint64_t kAdaptiveMinSyncUs = 300;
constexpr uint64_t kAdaptiveMaxDelayUs = 200;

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

// Formats `"pending_large_txn:<20-digit zero-padded ts>:"` for prefix scanning
// every manifest chunk belonging to `commit_ts`.
std::string PendingLargeTxnPrefixForTs(uint64_t commit_ts) {
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf), "pending_large_txn:%020llu:",
                              static_cast<unsigned long long>(commit_ts));
  return std::string(buf, static_cast<size_t>(n));
}

// Formats `"pending_large_txn:<20-digit zero-padded ts>:<10-digit chunk_idx>"`
// stored in `cf_sys` atomically alongside each intermediate chunk's UDT writes.
std::string PendingLargeTxnChunkKey(uint64_t commit_ts, size_t chunk_idx) {
  char buf[64];
  const int n = std::snprintf(buf, sizeof(buf),
                              "pending_large_txn:%020llu:%010zu",
                              static_cast<unsigned long long>(commit_ts),
                              chunk_idx);
  return std::string(buf, static_cast<size_t>(n));
}

bool ParsePendingLargeTxnKey(std::string_view key, uint64_t* commit_ts_out,
                             size_t* chunk_idx_out) noexcept {
  if (!key.starts_with(kPendingLargeTxnPrefix)) {
    return false;
  }
  const std::string_view rest = key.substr(kPendingLargeTxnPrefix.size());
  const size_t sep = rest.find(':');
  if (sep == std::string_view::npos || sep == 0 || sep + 1 >= rest.size()) {
    return false;
  }

  const std::string_view ts_part = rest.substr(0, sep);
  const std::string_view idx_part = rest.substr(sep + 1);

  uint64_t ts = 0;
  const auto ts_res =
      std::from_chars(ts_part.data(), ts_part.data() + ts_part.size(), ts);
  if (ts_res.ec != std::errc{} ||
      ts_res.ptr != ts_part.data() + ts_part.size()) {
    return false;
  }

  size_t idx = 0;
  const auto idx_res =
      std::from_chars(idx_part.data(), idx_part.data() + idx_part.size(), idx);
  if (idx_res.ec != std::errc{} ||
      idx_res.ptr != idx_part.data() + idx_part.size()) {
    return false;
  }

  if (commit_ts_out != nullptr) {
    *commit_ts_out = ts;
  }
  if (chunk_idx_out != nullptr) {
    *chunk_idx_out = idx;
  }
  return true;
}

// Manifest binary format:
//   [uint32_t count (4B BE)]
//   repeated `count` times:
//     [uint32_t key_len (4B BE)][raw logical key bytes]
// Records BOTH `PutUdt` and `DeleteUdt` keys across `cf_data` and `cf_index`
// so rollback never misses deletion tombstones.
void ResetChunkKeyManifest(std::string* manifest, uint32_t* count) {
  manifest->clear();
  manifest->resize(sizeof(uint32_t), '\0');
  *count = 0;
}

void AppendKeyToManifest(std::string* manifest, uint32_t* count,
                         std::string_view logical_key) {
  binary_codec::AppendU32Be(manifest, static_cast<uint32_t>(logical_key.size()));
  manifest->append(logical_key.data(), logical_key.size());
  ++(*count);
}

void FinalizeManifestCount(std::string* manifest, uint32_t count) {
  assert(manifest->size() >= sizeof(uint32_t));
  (*manifest)[0] = static_cast<char>((count >> 24) & 0xFFu);
  (*manifest)[1] = static_cast<char>((count >> 16) & 0xFFu);
  (*manifest)[2] = static_cast<char>((count >> 8) & 0xFFu);
  (*manifest)[3] = static_cast<char>(count & 0xFFu);
}

Status DecodeChunkKeyManifest(
    std::string_view payload,
    const std::function<Status(std::string_view)>& on_key) {
  if (payload.size() < sizeof(uint32_t)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pending_large_txn manifest truncated before key count");
  }
  const uint32_t count = binary_codec::DecodeU32Be(payload.data());
  size_t pos = sizeof(uint32_t);

  for (uint32_t i = 0; i < count; ++i) {
    if (pos + sizeof(uint32_t) > payload.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "pending_large_txn manifest truncated before key length");
    }
    const uint32_t key_len = binary_codec::DecodeU32Be(payload.data() + pos);
    pos += sizeof(uint32_t);
    if (key_len > payload.size() - pos) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "pending_large_txn manifest truncated inside key payload");
    }
    if (Status st = on_key(payload.substr(pos, key_len)); !st.ok()) {
      return st;
    }
    pos += key_len;
  }

  if (pos != payload.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "pending_large_txn manifest contains unexpected trailing bytes");
  }
  return Status::Ok();
}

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
  SessionActivity* activity = nullptr;
  bool is_barrier = false;
  bool force_solo = false;
  bool is_large_chunked = false;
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
  std::vector<StagedMetaWrite> meta_writes;
  std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table;
  std::unordered_set<uint32_t> escalated_write_tables;
  std::unordered_map<uint32_t, TableCommitStatsDelta> table_mutations;
  std::unordered_set<uint32_t> written_table_ids;
  std::vector<std::pair<std::string, bool>> pending_in_batch_updates;
  std::vector<ChangeEvent> change_events;
  size_t change_approx_bytes = 0;
  bool change_events_oversized = false;
  bool has_uncaptured_table_writes = false;
};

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
    recovered_ts = DecodeUint64BE(*sys_meta.value());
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
      post_abort_cb_, txn_buffer_config_, memory_pool_, spill_engine_));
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

    // Match Stage 1's active batch-size wakeup threshold: explicit `delay_us > 0`
    // wakes strictly at `max_batch_size`, whereas an active adaptive coalescing
    // window seals early once queued DML count reaches the observed wave size.
    uint64_t seal_size_threshold = group_commit_config_.max_batch_size;
    if (sync_wal_ && group_commit_config_.delay_us == 0 &&
        !has_test_hooks_.load(std::memory_order_acquire) &&
        adaptive_stage1_delay_us_.load(std::memory_order_acquire) > 0) {
      seal_size_threshold = std::min<uint64_t>(
          group_commit_config_.max_batch_size,
          adaptive_target_wave_txns_.load(std::memory_order_acquire));
    }

    // Wake a Leader sleeping inside `delay_us` (or an adaptive coalescing
    // window) immediately if a solo barrier or solo spilled txn arrives, or if
    // queued DML transactions saturate the active batch ceiling.
    if (req->is_barrier || req->force_solo ||
        queued_dml_count_ + 1 >= seal_size_threshold ||
        leader_dml_bytes_ + queued_dml_bytes_ >=
            group_commit_config_.max_batch_bytes) {
      leader_wait_cv_.notify_one();
    }
  }

  // Wait outside `commit_queue_mu_` so `commit_queue_mu_` and
  // `CommitRequest::mu` remain strictly independent leaf mutexes. Wrap the
  // contended sleep in `ScopedWaitEvent("WAL", "GroupCommit")` and
  // `ScopedBlockingWait` (strictly outside `req->mu`) so a follower waiting
  // behind a group-commit WAL fsync publishes live wait telemetry and never
  // pins a `CooperativeScheduler` compute slot.
  std::unique_lock<std::mutex> req_lock(req->mu);
  if (req->role == CommitRequest::Role::FOLLOWER) {
    req_lock.unlock();
    {
      ScopedWaitEvent wait_event(req->activity, "WAL", "GroupCommit");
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
  while (batch_size > cur &&
         !stat_max_batch_size_.compare_exchange_weak(
             cur, batch_size, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

void TxnManager::CompleteCommittedTransaction(Transaction* txn) {
  txn->write_buffer_.Clear();
  txn->ddl_journal_.Clear();
  txn->state_ = Transaction::State::COMMITTED;
  // Row locks and MDL locks MUST be released strictly AFTER
  // `watermark_->Complete()`, `SsiManager::FinalizeCommit*()`, and catalog
  // snapshot publication so woken waiters observe the committed state.
  if (lock_manager_) {
    lock_manager_->ReleaseAll(txn->txn_id_);
  }
  registry_->Unregister(txn->txn_id_);
}

Status TxnManager::ExecuteReadOnlyCommitFastPath(Transaction* txn) {
  if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_) {
    if (Status ssi_st = ssi_manager_->OnReadOnlyCommit(
            txn->txn_id_, watermark_->VisibleTs());
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  CompleteCommittedTransaction(txn);
  return Status::Ok();
}

Status TxnManager::StageAndValidateTxnWrites(
    const Transaction& txn, uint64_t candidate_ts, uint64_t base_ts,
    StorageWriteBatch* batch, const InBatchWriteMap* in_batch_writes,
    const std::unordered_map<uint32_t, uint64_t>* in_flight_table_write_ts,
    const TxnDdlJournal* ddl_journal,
    const std::unordered_set<uint32_t>* suppress_auto_analyze_tids,
    const std::unordered_set<uint32_t>* suppress_change_capture_tids,
    bool track_ssi, bool capture_changes, StagedTxnWrites* out) const {
  assert(out != nullptr);
  *out = StagedTxnWrites{};

  constexpr size_t kValidationChunkSize = 256;
  constexpr size_t kBulkTxnCacheBypassWrites = 1000;
  constexpr uint64_t kMaxUdtTs = std::numeric_limits<uint64_t>::max();
  const size_t ssi_write_escalation_limit =
      (ssi_manager_ != nullptr) ? ssi_manager_->max_write_locks_per_table()
                                : SsiManager::kDefaultMaxWriteLocksPerTable;

  const size_t max_change_ring_bytes =
      (change_stream_ != nullptr) ? change_stream_->config().max_ring_bytes
                                  : 0u;

  const ScanReadOptions validation_read_opts =
      (txn.write_count() >= kBulkTxnCacheBypassWrites)
          ? kOlapScanReadOptions
          : kOltpScanReadOptions;

  struct ChunkEntry {
    std::string logical_key;
    WriteEntry write_entry;
    uint64_t conflict_ts = 0;
    bool from_in_batch = false;
    bool in_batch_is_tombstone = false;
    uint64_t in_batch_commit_ts = 0;
    bool latest_was_live = false;
  };

  std::vector<ChunkEntry> chunk;
  chunk.reserve(kValidationChunkSize);

  std::vector<size_t> db_item_indices;
  std::vector<std::string_view> db_lookup_keys;
  std::vector<uint64_t> db_commit_ts;
  std::vector<bool> db_found;

  std::vector<size_t> notfound_indices;
  std::vector<std::string_view> nf_lookup_keys;
  std::vector<bool> nf_found;
  std::vector<std::string_view> range_probe_keys;
  std::vector<uint64_t> range_probe_start_ts;
  std::vector<bool> range_has_put;

  auto decode_table_row_tid =
      [&](std::string_view lk) noexcept -> std::optional<uint32_t> {
    if (lk.size() < 6 || static_cast<uint8_t>(lk[0]) != KeyCodec::kTablePrefix ||
        lk[5] != '\0') {
      return std::nullopt;
    }
    const uint32_t raw_id =
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[1])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[2])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[3])) << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(lk[4]));
    if (raw_id == 0) {
      return std::nullopt;
    }
    return txn.ResolveLogicalTableId(raw_id);
  };

  // Validates the accumulated ascending-order chunk with ONE batched native
  // `DB::MultiGet` call (plus batched NotFound conflict probes when needed)
  // and immediately appends validated writes into `batch`.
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
      // Reading at `kMaxUdtTs` observes prior Stage-1 batches already present
      // in RocksDB's MemTable.
      if (Status mg_st = engine_->MultiGetAtTimestamp(
              db_lookup_keys, kMaxUdtTs, /*values_out=*/nullptr, &db_commit_ts,
              &db_found, validation_read_opts);
          !mg_st.ok()) {
        return mg_st;
      }
    }

    notfound_indices.clear();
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

      // Preserve whether a committed non-tombstone version existed prior to
      // this write so `DELETE` decrements `net_row_delta` strictly when
      // deleting an actually live committed row (making same-txn
      // `INSERT -> DELETE` net 0 without touching `WriteEntry` layout).
      item.latest_was_live = (latest_exists && !latest_is_tombstone);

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
          // (including in-flight Stage 2 MemTable writes) and same-batch
          // `in_batch_writes` live OR tombstone writes.
          if (latest_ts > item.conflict_ts) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        } else {
          // Defer DB NotFound validation so all NotFound keys in this chunk
          // share batched `MultiGetAtTimestamp(..., conflict_ts)` and
          // `BatchHasPutInTimestampRange(..., base_ts)` calls.
          notfound_indices.push_back(i);
        }
      }
    }

    // Batched NotFound validation for UPDATE / DELETE keys absent at kMaxUdtTs:
    //   1. Detect rows live at `conflict_ts` and subsequently deleted (`40001`)
    //      via batched `MultiGetAtTimestamp` grouped by distinct `conflict_ts`.
    //   2. For keys still absent at `conflict_ts`, skip in O(1) whenever
    //      `max(TableWriteTsTracker::MaxWriteTs(tid),
    //      in_flight_table_write_ts[tid]) <= conflict_ts`.
    //   3. Probe remaining keys with ONE `BatchHasPutInTimestampRange` call
    //      bounded by `end_ts = base_ts` (`watermark_->AllocatedTs()`, NOT
    //      `VisibleTs()`, so in-flight Stage 2 MemTable writes are checked).
    if (!notfound_indices.empty()) {
      const uint64_t first_cts = chunk[notfound_indices[0]].conflict_ts;
      bool single_conflict_ts = true;
      for (size_t k = 1; k < notfound_indices.size(); ++k) {
        if (chunk[notfound_indices[k]].conflict_ts != first_cts) {
          single_conflict_ts = false;
          break;
        }
      }

      if (single_conflict_ts) {
        nf_lookup_keys.clear();
        nf_lookup_keys.reserve(notfound_indices.size());
        for (size_t idx : notfound_indices) {
          nf_lookup_keys.emplace_back(chunk[idx].logical_key);
        }
        if (Status mg_st = engine_->MultiGetAtTimestamp(
                nf_lookup_keys, first_cts, /*values_out=*/nullptr,
                /*commit_ts_out=*/nullptr, &nf_found, validation_read_opts);
            !mg_st.ok()) {
          return mg_st;
        }
        for (bool found_at_snap : nf_found) {
          if (found_at_snap) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        }
      } else {
        std::unordered_map<uint64_t, std::vector<std::string_view>> grouped;
        for (size_t idx : notfound_indices) {
          grouped[chunk[idx].conflict_ts].emplace_back(chunk[idx].logical_key);
        }
        for (const auto& [cts, group_keys] : grouped) {
          if (Status mg_st = engine_->MultiGetAtTimestamp(
                  group_keys, cts, /*values_out=*/nullptr,
                  /*commit_ts_out=*/nullptr, &nf_found, validation_read_opts);
              !mg_st.ok()) {
            return mg_st;
          }
          for (bool found_at_snap : nf_found) {
            if (found_at_snap) {
              return Status::Error(
                  SqlState::SERIALIZATION_FAILURE,
                  "could not serialize access due to concurrent update");
            }
          }
        }
      }

      range_probe_keys.clear();
      range_probe_start_ts.clear();
      range_probe_keys.reserve(notfound_indices.size());
      range_probe_start_ts.reserve(notfound_indices.size());

      for (size_t idx : notfound_indices) {
        const ChunkEntry& item = chunk[idx];
        if (base_ts <= item.conflict_ts) {
          continue;
        }

        // O(1) table-level skip for `0x01` row keys when neither committed
        // writes nor in-flight Stage 2 writes touched `tid` after
        // `conflict_ts`.
        if (const auto tid = decode_table_row_tid(item.logical_key);
            tid.has_value() && table_write_ts_tracker_ != nullptr) {
          uint64_t max_known_ts = table_write_ts_tracker_->MaxWriteTs(*tid);
          if (in_flight_table_write_ts != nullptr) {
            if (const auto it = in_flight_table_write_ts->find(*tid);
                it != in_flight_table_write_ts->end()) {
              max_known_ts = std::max(max_known_ts, it->second);
            }
          }
          if (max_known_ts <= item.conflict_ts) {
            continue;
          }
        }

        range_probe_keys.emplace_back(item.logical_key);
        range_probe_start_ts.push_back(item.conflict_ts + 1);
      }

      if (!range_probe_keys.empty()) {
        if (Status bp_st = engine_->BatchHasPutInTimestampRange(
                range_probe_keys, range_probe_start_ts, base_ts,
                &range_has_put);
            !bp_st.ok()) {
          return bp_st;
        }
        for (bool has_put : range_has_put) {
          if (has_put) {
            return Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
          }
        }
      }
    }

    // All entries in `chunk` passed validation: stage directly into `batch`
    // (when non-null), collect bounded-RAM SSI / mutation tracking metadata,
    // and optionally capture subscribed `ChangeStream` events.
    for (size_t i = 0; i < chunk.size(); ++i) {
      ChunkEntry& item = chunk[i];

      if (batch != nullptr) {
        if (item.write_entry.is_delete) {
          batch->DeleteUdt(item.logical_key, candidate_ts);
        } else {
          batch->PutUdt(item.logical_key, candidate_ts, item.write_entry.value);
        }
      }

      if (track_ssi) {
        const uint32_t raw_id = SsiManager::DecodeKeyTableId(item.logical_key);
        const uint32_t table_id = txn.ResolveLogicalTableId(raw_id);
        if (!out->escalated_write_tables.contains(table_id)) {
          auto& keys = out->written_keys_by_table[table_id];
          if (keys.size() + 1 >= ssi_write_escalation_limit) {
            // Escalate early in Pass 1 to bound RAM to O(1) per table even for
            // multi-million-row SERIALIZABLE transactions.
            out->written_keys_by_table.erase(table_id);
            out->escalated_write_tables.insert(table_id);
          } else if (raw_id != 0 && table_id != raw_id &&
                     item.logical_key.size() >= 5) {
            // Normalize physical `storage_id` prefix bytes `[1..4]` to logical
            // `table_id` so committed write keys match SIRead predicates
            // captured against pre-`TRUNCATE` storage generations.
            std::string norm_key = item.logical_key;
            norm_key[1] = static_cast<char>((table_id >> 24) & 0xFFu);
            norm_key[2] = static_cast<char>((table_id >> 16) & 0xFFu);
            norm_key[3] = static_cast<char>((table_id >> 8) & 0xFFu);
            norm_key[4] = static_cast<char>(table_id & 0xFFu);
            keys.push_back(std::move(norm_key));
          } else {
            keys.push_back(item.logical_key);
          }
        }
      }

      if (const auto tid = decode_table_row_tid(item.logical_key);
          tid.has_value()) {
        // Always record `tid` for `TableWriteTsTracker` even when DDL skips
        // `AUTO-ANALYZE` counting (`TRUNCATE`, `DROP TABLE`).
        out->written_table_ids.insert(*tid);
        if (suppress_auto_analyze_tids == nullptr ||
            !suppress_auto_analyze_tids->contains(*tid)) {
          TableCommitStatsDelta& delta = out->table_mutations[*tid];
          delta.commit_ts = candidate_ts;
          ++delta.total_modifications;

          if (!item.write_entry.is_delete &&
              item.write_entry.intent == WriteIntent::INSERT) {
            ++delta.net_row_delta;
          } else if (item.write_entry.is_delete && item.latest_was_live) {
            --delta.net_row_delta;
          }

          if (!item.write_entry.is_delete && item.logical_key.size() > 6) {
            const std::string_view pk_suffix(item.logical_key.data() + 6,
                                             item.logical_key.size() - 6);
            if (delta.min_pk_prefix.empty() ||
                pk_suffix < delta.min_pk_prefix) {
              delta.min_pk_prefix.assign(pk_suffix);
            }
            if (delta.max_pk_prefix.empty() ||
                pk_suffix > delta.max_pk_prefix) {
              delta.max_pk_prefix.assign(pk_suffix);
            }
          }
        }

        // Full-table DDL rewrites (`eff.mark_rewritten`) rebuild any attached
        // columnar replica directly from snapshot post-commit, so skip BOTH
        // `ChangeEvent` capture and `has_uncaptured_table_writes` to prevent
        // bulk rewrites from overflowing the bounded `ChangeStream` ring or
        // triggering spurious `RESYNC_REQUIRED` on concurrent subscribers.
        const bool suppress_change_capture =
            suppress_change_capture_tids != nullptr &&
            suppress_change_capture_tids->contains(*tid);
        if (!suppress_change_capture) {
          if (capture_changes && change_stream_ != nullptr &&
              change_stream_->IsTableSubscribed(*tid)) {
            if (!out->change_events_oversized) {
              ChangeEvent ev;
              ev.table_id = *tid;
              ev.commit_ts = candidate_ts;
              ev.op =
                  item.write_entry.is_delete ? ChangeOp::DELETE : ChangeOp::PUT;
              ev.logical_pk.assign(item.logical_key.data() + 6,
                                   item.logical_key.size() - 6);
              if (!item.write_entry.is_delete) {
                ev.row_payload = item.write_entry.value;
              }

              const size_t ev_bytes = ChangeStream::EstimateEventBytes(ev);
              if (out->change_approx_bytes + ev_bytes > max_change_ring_bytes) {
                out->change_events_oversized = true;
                out->change_events.clear();
                out->change_events.shrink_to_fit();
                out->change_approx_bytes = 0;
              } else {
                out->change_approx_bytes += ev_bytes;
                out->change_events.push_back(std::move(ev));
              }
            }
          } else {
            out->has_uncaptured_table_writes = true;
          }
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

  // Mark a `WriteBatch` savepoint when staging directly so any conflict, I/O
  // error, or subsequent SSI failure unwinds this transaction's staged writes
  // in O(1) without disturbing earlier accepted siblings in a coalesced Group
  // Commit batch. Validate-only mode (`batch == nullptr`) skips WriteBatch ops.
  if (batch != nullptr) {
    batch->SetSavePoint();
  }

  Status stage_status = Status::Ok();
  const Status scan_st = txn.write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry,
          std::optional<uint64_t> recorded_conflict_ts) -> bool {
        // Intercept `KeyCodec::kMetaPrefix (0x03)` keys strictly for
        // `Catalog`'s `SnapshotCatalog` DDL commit validation (never subjected
        // to `read_ts_` FCW, SSI write-key tracking, or `AUTO-ANALYZE`).
        if (!logical_key.empty() &&
            static_cast<uint8_t>(logical_key[0]) == KeyCodec::kMetaPrefix) {
          out->meta_writes.push_back(StagedMetaWrite{
              std::string(logical_key),
              entry.is_delete,
              entry.value,
          });
          return true;
        }

        if (ddl_journal != nullptr && ddl_journal->IsKeyDropped(logical_key)) {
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
    if (batch != nullptr) {
      (void)batch->RollbackToSavePoint();
    }
    return final_st;
  }

  return Status::Ok();
}

Status TxnManager::ExecuteDmlGroupBatch(CommitRequest* leader_req) {
  // ===========================================================================
  // Stage 1: Drain Queue -> Validate -> Encode -> Fast WAL Append (`sync=false`)
  // ===========================================================================
  // Optional `delay_us` accumulation window + FIFO queue drain of non-barrier,
  // non-force_solo DML requests up to `max_batch_size` / `max_batch_bytes`.
  // Stops strictly before any barrier or `force_solo` request so transactional
  // DDL and spilled transactions always execute solo on their calling threads.
  std::vector<CommitRequest*> batch;
  batch.push_back(leader_req);
  uint64_t batch_bytes = leader_req->estimated_bytes;

  if (!leader_req->force_solo) {
    std::unique_lock<std::mutex> q_lock(commit_queue_mu_);
    uint64_t eff_delay_us = 0;
    uint64_t seal_size_threshold = group_commit_config_.max_batch_size;
    if (group_commit_config_.delay_us > 0) {
      // Bound wait duration to avoid `steady_clock::time_point` overflow while
      // preserving exact explicit `delay_us` / `max_batch_size` semantics.
      constexpr uint64_t kMaxDelayUs = 60ULL * 1000ULL * 1000ULL;
      eff_delay_us = std::min(group_commit_config_.delay_us, kMaxDelayUs);
    } else if (sync_wal_ && group_commit_config_.max_batch_size >= 2 &&
               !has_test_hooks_.load(std::memory_order_acquire)) {
      eff_delay_us = adaptive_stage1_delay_us_.load(std::memory_order_acquire);
      if (eff_delay_us > 0) {
        seal_size_threshold = std::min<uint64_t>(
            group_commit_config_.max_batch_size,
            adaptive_target_wave_txns_.load(std::memory_order_acquire));
      }
    }

    if (eff_delay_us > 0) {
      const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::microseconds(eff_delay_us);
      auto ready_to_seal = [&]() -> bool {
        return queued_barrier_count_ > 0 || queued_force_solo_count_ > 0 ||
               queued_dml_count_ + 1 >= seal_size_threshold ||
               queued_dml_count_ + 1 >= group_commit_config_.max_batch_size ||
               leader_req->estimated_bytes + queued_dml_bytes_ >=
                   group_commit_config_.max_batch_bytes;
      };
      if (!ready_to_seal()) {
        q_lock.unlock();
        {
          ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                     "GroupCommit");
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

  // Determine up front whether any member requires `SsiManager` validation so
  // we drain in-flight `SERIALIZABLE` Stage 2/3 batches strictly BEFORE
  // staging or calling `SsiManager::ValidateCommit()`. Non-SSI batches
  // (`READ COMMITTED` / `REPEATABLE READ`) never wait.
  bool batch_has_any_ssi_candidate = false;
  if (ssi_manager_ != nullptr) {
    for (const CommitRequest* r : batch) {
      if (r->txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
          !r->txn->safe_snapshot_exempt_) {
        batch_has_any_ssi_candidate = true;
        break;
      }
    }
  }

  // Check fail-stop WAL poisoning, enforce the SSI exclusion gate if needed,
  // and snapshot conservative `in_flight_table_write_ts_` bounds for Stage 1's
  // O(1) deleted-key skip in one `publish_mu_` critical section.
  std::unordered_map<uint32_t, uint64_t> in_flight_table_ts_snapshot;
  Status pre_stage_poison_err = Status::Ok();
  bool pre_stage_poisoned = false;
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    if (batch_has_any_ssi_candidate && in_flight_ssi_batches_ > 0 &&
        !wal_sync_poisoned_) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                   "SsiPipelineDrain");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock, [&]() {
          return in_flight_ssi_batches_ == 0 || wal_sync_poisoned_;
        });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (wal_sync_poisoned_) {
      pre_stage_poisoned = true;
      pre_stage_poison_err = wal_sync_error_;
    } else {
      in_flight_table_ts_snapshot = in_flight_table_write_ts_;
    }
  }

  if (pre_stage_poisoned) {
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], pre_stage_poison_err, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return pre_stage_poison_err;
  }

  // Sequential single-pass MVCC validation + UDT WriteBatch staging +
  // same-batch SSI validation across `batch`. Rejected transactions (`23505` /
  // `40001`) roll back their `WriteBatch` savepoint in O(1), leaving
  // `merged_batch`, `in_batch_writes`, and `SsiManager` untouched so innocent
  // siblings still commit together and consume no wasted timestamps.
  struct AcceptedTxn {
    CommitRequest* req = nullptr;
    uint64_t commit_ts = 0;
    bool track_ssi = false;
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table;
    std::unordered_set<uint32_t> escalated_write_tables;
    SsiPreparedCommit ssi_prepared;
  };

  std::vector<AcceptedTxn> accepted_txns;
  accepted_txns.reserve(batch.size());

  // Owned `std::string` keys in `in_batch_writes` never dangle even if a
  // transaction's write buffer spilled; skipped entirely when `batch.size() == 1`.
  const bool track_in_batch = (batch.size() > 1);
  InBatchWriteMap in_batch_writes;
  StorageWriteBatch merged_batch = engine_->NewWriteBatch();

  // Only the active Stage 1 Leader ever allocates from `watermark_`, so
  // `base_ts` remains constant throughout this loop and
  // `AllocateBatch(accepted_count)` is guaranteed to return
  // `[base_ts + 1, base_ts + accepted_count]`.
  const uint64_t base_ts = watermark_->AllocatedTs();

  // Sample `SubscriptionEpoch()` (`seq_cst`) STRICTLY BEFORE checking
  // `HasAnySubscriber()` / `IsTableSubscribed()`. Paired with Stage 3's
  // post-`watermark_->Complete()` epoch check, this guarantees Dekker total
  // ordering so no subscriber attaching between Stage 1 and Stage 3 can ever
  // suffer a silent event gap.
  const uint64_t stage1_sub_epoch =
      (change_stream_ != nullptr) ? change_stream_->SubscriptionEpoch() : 0u;
  const bool capture_changes =
      change_stream_ != nullptr && change_stream_->HasAnySubscriber();
  const size_t max_change_ring_bytes =
      (change_stream_ != nullptr) ? change_stream_->config().max_ring_bytes
                                  : 0u;
  ChangeBatch staged_change_batch;
  bool batch_change_oversized = false;
  bool batch_has_uncaptured_table_writes = false;

  // Deduplicated per-table high-water commit timestamps and statistics deltas
  // across all accepted transactions in this atomically published group batch.
  std::unordered_map<uint32_t, TableCommitStatsDelta> batch_table_mutations;
  std::unordered_map<uint32_t, uint64_t> batch_written_table_max_ts;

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
        *r->txn, candidate_ts, base_ts, &merged_batch,
        track_in_batch ? &in_batch_writes : nullptr,
        &in_flight_table_ts_snapshot, /*ddl_journal=*/nullptr,
        /*suppress_auto_analyze_tids=*/nullptr,
        /*suppress_change_capture_tids=*/nullptr, track_ssi,
        capture_changes && !batch_change_oversized, &staged);
    if (!stage_st.ok()) {
      r->status = std::move(stage_st);
      continue;
    }

    SsiPreparedCommit ssi_prepared;
    if (track_ssi) {
      if (Status ssi_st = ssi_manager_->ValidateCommit(
              r->txn->txn_id_, candidate_ts, staged.written_keys_by_table,
              &ssi_prepared, /*dropped_table_ids=*/{},
              staged.escalated_write_tables);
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

    for (const auto& [tid, delta] : staged.table_mutations) {
      batch_table_mutations[tid].MergeFrom(delta);
    }
    for (uint32_t tid : staged.written_table_ids) {
      auto& max_slot = batch_written_table_max_ts[tid];
      if (candidate_ts > max_slot) {
        max_slot = candidate_ts;
      }
    }

    if (staged.has_uncaptured_table_writes) {
      batch_has_uncaptured_table_writes = true;
    }

    if (capture_changes && !batch_change_oversized) {
      if (staged.change_events_oversized ||
          staged_change_batch.approx_bytes + staged.change_approx_bytes >
              max_change_ring_bytes) {
        batch_change_oversized = true;
        staged_change_batch.events.clear();
        staged_change_batch.approx_bytes = 0;
      } else if (!staged.change_events.empty()) {
        staged_change_batch.approx_bytes += staged.change_approx_bytes;
        staged_change_batch.events.reserve(staged_change_batch.events.size() +
                                           staged.change_events.size());
        for (ChangeEvent& ev : staged.change_events) {
          staged_change_batch.events.push_back(std::move(ev));
        }
      }
    }

    r->status = Status::Ok();
    r->commit_ts = candidate_ts;
    r->bumped_ts = true;
    accepted_txns.push_back(AcceptedTxn{
        .req = r,
        .commit_ts = candidate_ts,
        .track_ssi = track_ssi,
        .written_keys_by_table = std::move(staged.written_keys_by_table),
        .escalated_write_tables = std::move(staged.escalated_write_tables),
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

  // Allocate contiguous timestamps from `CommitWatermarkTracker`, stamp ONE
  // `meta:last_commit_ts = max_ts`, and append the merged batch into RocksDB's
  // MemTable + WAL WITHOUT waiting for `fsync` (`sync_wal = false`).
  const uint64_t accepted_count = accepted_txns.size();
  std::vector<uint64_t> pending_ssi_ids;
  pending_ssi_ids.reserve(accepted_count);
  for (const AcceptedTxn& item : accepted_txns) {
    if (item.track_ssi) {
      pending_ssi_ids.push_back(item.req->txn->txn_id_);
    }
  }
  const bool batch_has_ssi = !pending_ssi_ids.empty();

  auto first_ts_res = watermark_->AllocateBatch(accepted_count);
  if (!first_ts_res.ok()) {
    if (batch_has_ssi && ssi_manager_) {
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
  merged_batch.PutSys(kLastCommitTsMetaKey, EncodeUint64BE(max_ts));

  Status write_status = InvokeBeforeWriteBatchHook(accepted_count);
  if (write_status.ok()) {
    write_status = engine_->WriteBatch(&merged_batch, /*sync_wal=*/false);
  }

  // Stage 1 pre-MemTable failure (hook or `WriteBatch(sync=false)` error):
  // zero bytes entered RocksDB MemTable, so unwind cleanly via
  // `RollbackOrSettle` without poisoning `TxnManager`.
  if (!write_status.ok()) {
    if (batch_has_ssi && ssi_manager_) {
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
    RSQL_LOG(TXN, ERROR, "group_commit_write_batch_failed",
             KV("first_ts", first_ts), KV("max_ts", max_ts),
             KV("accepted_count", accepted_count),
             KV("sqlstate", write_status.sql_state()),
             KV("msg", write_status.message()));
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  // Stage 1 succeeded: publish in-flight SSI and per-table write watermarks
  // under `publish_mu_`, release `written_to_wal_ts_`, and IMMEDIATELY hand
  // off Stage 1 leadership so the next queued batch begins draining,
  // validating, and appending to WAL concurrently with this batch's Stage 2
  // `SyncWAL()`.
  {
    std::lock_guard<std::mutex> p_lock(publish_mu_);
    if (batch_has_ssi) {
      ++in_flight_ssi_batches_;
    }
    for (const auto& [tid, max_tid_ts] : batch_written_table_max_ts) {
      auto& slot = in_flight_table_write_ts_[tid];
      if (max_tid_ts > slot) {
        slot = max_tid_ts;
      }
    }
  }
  written_to_wal_ts_.store(max_ts, std::memory_order_release);
  ReleaseOrHandoffLeader();
  InvokeBeforeStage2Hook(max_ts);

  // ===========================================================================
  // Stage 2: Decoupled Coalesced `SyncWAL()` (`wal_sync_mu_` + `wal_sync_cv_`)
  // ===========================================================================
  Status sync_status = Status::Ok();
  if (sync_wal_ && !wal_sync_poisoned_fast_.load(std::memory_order_acquire)) {
    // Lock-free fast path: `synced_ts_` only advances with `release` after
    // `engine_->SyncWAL()` returns `Status::Ok()`. Already-durable batches skip
    // `wal_sync_mu_` completely so they never suffer mutex-convoy stalls behind
    // an unrelated in-flight `SyncWAL()`.
    if (synced_ts_.load(std::memory_order_acquire) >= max_ts) {
      stat_coalesced_wal_syncs_.fetch_add(1, std::memory_order_relaxed);
    } else {
      std::unique_lock<std::mutex> sync_lock(wal_sync_mu_);
      for (;;) {
        // Strict check order:
        //   1. Already durably covered by a completed `SyncWAL()` (matches the
        //      lock-free fast path even if a subsequent batch failed).
        //   2. Earlier Stage-2 failure: propagate `wal_sync_fail_status_` so an
        //      out-of-order earlier batch (`first_ts < failed_batch.first_ts`)
        //      enters Stage 3 with `!sync_status.ok()`, poisons `publish_mu_`,
        //      and NEVER publishes unsynced MemTable writes!
        //   3. Stage-3 fail-stop poison already published under `publish_mu_`.
        //   4. Another Leader owns `SyncWAL()`: wait on `wal_sync_cv_` wrapped
        //      in `ScopedBlockingWait` so scheduler compute tokens stay free.
        //   5. Claim `wal_sync_in_progress_ = true` and execute `SyncWAL()`
        //      with `wal_sync_mu_` UNLOCKED.
        if (synced_ts_.load(std::memory_order_acquire) >= max_ts) {
          stat_coalesced_wal_syncs_.fetch_add(1, std::memory_order_relaxed);
          break;
        }
        if (wal_sync_failed_) {
          sync_status = wal_sync_fail_status_;
          break;
        }
        if (wal_sync_poisoned_fast_.load(std::memory_order_acquire)) {
          break;
        }
        if (wal_sync_in_progress_) {
          sync_lock.unlock();
          {
            ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                       "WalSyncWait");
            ScopedBlockingWait blocking_wait;
            sync_lock.lock();
            wal_sync_cv_.wait(sync_lock, [&]() {
              return !wal_sync_in_progress_ ||
                     synced_ts_.load(std::memory_order_acquire) >= max_ts ||
                     wal_sync_failed_ ||
                     wal_sync_poisoned_fast_.load(std::memory_order_acquire);
            });
            sync_lock.unlock();
          }
          sync_lock.lock();
          continue;
        }

        wal_sync_in_progress_ = true;

        // Optional Stage-2 straggler anti-ping-pong grace: if a partial wave
        // arrives right after `SyncWAL #K` woke a larger wave, sleep up to the
        // remaining EMA-scaled budget (`<= 200 us`) with zero mutexes held so
        // the woken wave appends to WAL before `SyncWAL #K+1`. Steady-state
        // full waves (`unsynced_txns >= last_synced_wave_txns_`) add 0 us.
        uint64_t stage2_grace_us = 0;
        std::chrono::steady_clock::time_point grace_deadline{};
        if (!leader_req->force_solo && group_commit_config_.delay_us == 0 &&
            group_commit_config_.max_batch_size >= 2 &&
            has_completed_wal_sync_ && last_synced_wave_txns_ >= 2u &&
            ema_wal_sync_us_ >= kAdaptiveMinSyncUs &&
            !has_test_hooks_.load(std::memory_order_acquire)) {
          const uint64_t cur_written =
              written_to_wal_ts_.load(std::memory_order_acquire);
          const uint64_t cur_synced =
              synced_ts_.load(std::memory_order_relaxed);
          const uint64_t unsynced_txns =
              (cur_written > cur_synced) ? (cur_written - cur_synced) : 0u;
          if (unsynced_txns < last_synced_wave_txns_) {
            const uint64_t budget_us =
                std::min(ema_wal_sync_us_ / 16u, kAdaptiveMaxDelayUs);
            const auto now = std::chrono::steady_clock::now();
            const uint64_t since_last_sync_us =
                (now > last_sync_complete_tp_)
                    ? static_cast<uint64_t>(
                          std::chrono::duration_cast<std::chrono::microseconds>(
                              now - last_sync_complete_tp_)
                              .count())
                    : 0u;
            if (since_last_sync_us < budget_us) {
              stage2_grace_us = budget_us - since_last_sync_us;
              grace_deadline =
                  now + std::chrono::microseconds(stage2_grace_us);
            }
          }
        }

        // Release `wal_sync_mu_` BEFORE any grace sleep, test hook, or
        // `engine_->SyncWAL()` syscall.
        sync_lock.unlock();

        uint64_t target_sync_ts = 0;
        uint64_t sync_elapsed_us = 0;
        {
          ScopedWaitEvent wait_event(leader_req->activity, "WAL", "WalSync");
          ScopedBlockingWait blocking_wait;
          if (stage2_grace_us > 0) {
            std::this_thread::sleep_until(grace_deadline);
          }
          sync_status = InvokeBeforeWalSyncHook(max_ts);
          if (sync_status.ok()) {
            // Snapshot `written_to_wal_ts_` right before `SyncWAL()` so every
            // overlapping Stage 1 batch whose `WriteBatch(sync=false)` already
            // returned is durably covered by this single fsync.
            target_sync_ts =
                written_to_wal_ts_.load(std::memory_order_acquire);
            const auto sync_start = std::chrono::steady_clock::now();
            sync_status = engine_->SyncWAL();
            const auto sync_end = std::chrono::steady_clock::now();
            if (sync_end > sync_start) {
              sync_elapsed_us = static_cast<uint64_t>(
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      sync_end - sync_start)
                      .count());
            }

            // Surface severe WAL fsync stalls (>= 50 ms) strictly outside
            // `wal_sync_mu_` so disk I/O latency spikes are visible in ops logs.
            constexpr uint64_t kSlowWalSyncThresholdUs = 50'000u;
            if (sync_status.ok() &&
                sync_elapsed_us >= kSlowWalSyncThresholdUs) {
              RecordFlightEvent(LogComp::TXN, FlightEvent::WAL_SYNC_SLOW,
                                static_cast<int64_t>(sync_elapsed_us),
                                static_cast<int64_t>(first_ts),
                                static_cast<int64_t>(accepted_count));
              RSQL_LOG_EVERY_N_MS(
                  TXN, WARN, 5000, "wal_sync_slow",
                  KV("elapsed_ms",
                     LogFixed2{static_cast<double>(sync_elapsed_us) / 1000.0}),
                  KV("first_ts", first_ts), KV("max_ts", max_ts),
                  KV("batch_txns", accepted_count));
            }
          }
        }

        sync_lock.lock();
        wal_sync_in_progress_ = false;
        stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);
        if (sync_status.ok()) {
          const uint64_t prev_synced =
              synced_ts_.load(std::memory_order_relaxed);
          const uint64_t new_synced = std::max(prev_synced, target_sync_ts);
          synced_ts_.store(new_synced, std::memory_order_release);

          ema_wal_sync_us_ =
              has_completed_wal_sync_
                  ? ((ema_wal_sync_us_ * 3u + sync_elapsed_us) / 4u)
                  : sync_elapsed_us;
          last_synced_wave_txns_ =
              (new_synced > prev_synced) ? (new_synced - prev_synced) : 0u;
          last_sync_complete_tp_ = std::chrono::steady_clock::now();
          has_completed_wal_sync_ = true;

          const uint64_t budget_us =
              std::min(ema_wal_sync_us_ / 16u, kAdaptiveMaxDelayUs);
          const bool multi_writer =
              (last_synced_wave_txns_ >= 2u) ||
              (in_flight_dml_commits_.load(std::memory_order_relaxed) >= 2u);
          const bool enable_adaptive =
              (group_commit_config_.max_batch_size >= 2u) && multi_writer &&
              (ema_wal_sync_us_ >= kAdaptiveMinSyncUs);
          // Safe even when `max_batch_size == 1` (avoids `std::clamp` UB).
          const uint64_t target_wave = std::min<uint64_t>(
              std::max<uint64_t>(last_synced_wave_txns_, uint64_t{2}),
              uint64_t{group_commit_config_.max_batch_size});
          adaptive_target_wave_txns_.store(target_wave,
                                           std::memory_order_release);
          adaptive_stage1_delay_us_.store(enable_adaptive ? budget_us : 0u,
                                          std::memory_order_release);
        } else {
          if (!wal_sync_failed_) {
            wal_sync_failed_ = true;
            wal_sync_fail_status_ = sync_status;
          }
          adaptive_stage1_delay_us_.store(0u, std::memory_order_release);
        }
        wal_sync_cv_.notify_all();
        sync_lock.unlock();
        break;
      }
    }
  }

  // ===========================================================================
  // Stage 3: Strictly Ordered Publication (`publish_mu_`)
  // ===========================================================================
  bool published_ok = false;
  bool became_poisoned = false;
  Status publish_error = Status::Ok();
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    if (next_publish_ts_ != first_ts) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                   "CommitPublishOrder");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock,
                         [&]() { return next_publish_ts_ == first_ts; });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (!sync_status.ok() || wal_sync_poisoned_) {
      // Fail-stop WAL durability poisoning: Stage 1 already inserted writes
      // into RocksDB's MemTable, so we MUST freeze `VisibleTs()` strictly at
      // its pre-failure value (NEVER calling `watermark_->Complete()` or
      // `RollbackOrSettle()` or `ChangeStream::Publish()`), while still
      // advancing `next_publish_ts_` and notifying `publish_cv_` so every
      // subsequent pipelined batch and waiting Stage 1 barrier wakes cleanly.
      if (!wal_sync_poisoned_) {
        wal_sync_poisoned_ = true;
        wal_sync_error_ = sync_status;
        wal_sync_poisoned_fast_.store(true, std::memory_order_release);
        became_poisoned = true;
      }
      publish_error = wal_sync_error_;

      if (batch_has_ssi && ssi_manager_) {
        ssi_manager_->CancelPendingCommits(pending_ssi_ids);
      }
      if (batch_has_ssi) {
        assert(in_flight_ssi_batches_ > 0);
        --in_flight_ssi_batches_;
      }

      next_publish_ts_ = max_ts + 1;
      publish_cv_.notify_all();
    } else {
      // 1. Issue ONE deduplicated `RecordTableWrite` per distinct table
      //    strictly BEFORE `watermark_->Complete()`.
      if (table_write_ts_tracker_) {
        for (const auto& [tid, max_tid_ts] : batch_written_table_max_ts) {
          table_write_ts_tracker_->RecordTableWrite(tid, max_tid_ts);
        }
      }

      // 2. Atomically expose `[first_ts, max_ts]` to MVCC readers.
      watermark_->Complete(first_ts, accepted_count);

      // 3. Finalize accepted `SERIALIZABLE` txns in ascending `commit_ts`
      //    order and release the SSI pipeline gate.
      if (batch_has_ssi && ssi_manager_) {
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
                std::move(item.escalated_write_tables),
            });
          }
        }
        ssi_manager_->FinalizeCommitBatch(std::move(ssi_items));
      }
      if (batch_has_ssi) {
        assert(in_flight_ssi_batches_ > 0);
        --in_flight_ssi_batches_;
      }

      // 4. Publish subscribed post-commit `ChangeStream` deltas (strictly
      //    after `watermark_->Complete()`, leaf lock `ChangeStream::State::mu`).
      //    If any table write was skipped during Stage 1 and a new subscriber
      //    attached before Stage 3 (`SubscriptionEpoch() != stage1_sub_epoch`),
      //    emit `PublishOversized` so the new subscriber cleanly receives
      //    `RESYNC_REQUIRED` instead of a silent gap.
      if (change_stream_ != nullptr) {
        const bool sub_epoch_changed =
            batch_has_uncaptured_table_writes &&
            change_stream_->SubscriptionEpoch() != stage1_sub_epoch;
        if (batch_change_oversized || sub_epoch_changed) {
          change_stream_->PublishOversized(first_ts, max_ts);
        } else if (!staged_change_batch.events.empty()) {
          staged_change_batch.min_commit_ts = first_ts;
          staged_change_batch.max_commit_ts = max_ts;
          change_stream_->Publish(std::move(staged_change_batch));
        }
      }

      // 5. Prune `in_flight_table_write_ts_` entries now covered by
      //    `table_write_ts_tracker_` and advance `next_publish_ts_`.
      for (auto it = in_flight_table_write_ts_.begin();
           it != in_flight_table_write_ts_.end();) {
        if (it->second <= max_ts) {
          it = in_flight_table_write_ts_.erase(it);
        } else {
          ++it;
        }
      }

      next_publish_ts_ = max_ts + 1;
      published_ok = true;
      publish_cv_.notify_all();
    }
  }

  if (!published_ok) {
    // Emit synchronous CRITICAL diagnostics strictly outside `publish_mu_` and
    // `wal_sync_mu_` so emergency log flushing never nests inside commit locks.
    if (became_poisoned) {
      RecordFlightEvent(LogComp::TXN, FlightEvent::WAL_SYNC_POISONED,
                        static_cast<int64_t>(first_ts),
                        static_cast<int64_t>(max_ts),
                        static_cast<int64_t>(accepted_count));
      RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned",
               KV("source", "group_commit"), KV("first_ts", first_ts),
               KV("max_ts", max_ts), KV("accepted_count", accepted_count),
               KV("sqlstate", publish_error.sql_state()),
               KV("msg", publish_error.message()));
    }

    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
    for (AcceptedTxn& item : accepted_txns) {
      item.req->status = publish_error;
      item.req->commit_ts = 0;
      item.req->bumped_ts = false;
    }
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], batch[i]->status, /*commit_ts=*/0,
                           /*bumped_ts=*/false);
    }
    return leader_req->status;
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  if (accepted_count >= 2) {
    stat_coalesced_batches_.fetch_add(1, std::memory_order_relaxed);
  }
  stat_committed_txns_.fetch_add(accepted_count, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(accepted_count);

  for (size_t i = 1; i < batch.size(); ++i) {
    NotifyFollowerLocked(batch[i], batch[i]->status, batch[i]->commit_ts,
                         batch[i]->bumped_ts);
  }

  // Publish committed per-table statistics deltas strictly AFTER Stage 3
  // publication so stats shard locks never contend with commit stages. Because
  // `watermark_->Complete(first_ts, accepted_count)` exposes `[first_ts,
  // max_ts]` atomically, every MVCC snapshot's `read_ts` lies strictly below
  // `first_ts` or at/above `max_ts`, so stamping `max_ts` preserves exact
  // `ANALYZE` linearizability for every merged table delta.
  if (!batch_table_mutations.empty()) {
    for (auto& [_, delta] : batch_table_mutations) {
      delta.commit_ts = max_ts;
    }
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

Status TxnManager::CommitChunkedWriteStream(
    const Transaction& txn, uint64_t commit_ts,
    const TxnDdlJournal* ddl_journal,
    const StorageWriteBatch* ddl_final_meta_batch,
    size_t* flushed_intermediate_chunks_out) {
  assert(flushed_intermediate_chunks_out != nullptr);
  *flushed_intermediate_chunks_out = 0;

  const uint64_t chunk_limit_bytes =
      (txn_buffer_config_.commit_chunk_bytes > 0)
          ? txn_buffer_config_.commit_chunk_bytes
          : kDefaultTxnCommitChunkBytes;

  StorageWriteBatch chunk_batch = engine_->NewWriteBatch();
  std::string chunk_key_manifest;
  uint32_t chunk_key_count = 0;
  ResetChunkKeyManifest(&chunk_key_manifest, &chunk_key_count);

  size_t chunk_idx = 0;
  size_t flushed_intermediate = 0;
  Status stream_status = Status::Ok();

  const Status scan_st = txn.write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry,
          std::optional<uint64_t> /*recorded_conflict_ts*/) -> bool {
        // `0x03` metadata writes are staged exclusively into
        // `ddl_final_meta_batch` and written atomically in the final chunk.
        if (!logical_key.empty() &&
            static_cast<uint8_t>(logical_key[0]) == KeyCodec::kMetaPrefix) {
          return true;
        }
        if (ddl_journal != nullptr && ddl_journal->IsKeyDropped(logical_key)) {
          return true;
        }

        // Flush the accumulated batch as an intermediate chunk strictly BEFORE
        // appending the next surviving key so we always know at least one more
        // key belongs to a subsequent chunk (avoiding empty trailing chunks).
        if (chunk_batch.Count() > 0 &&
            chunk_batch.ApproximateDataSize() >= chunk_limit_bytes) {
          FinalizeManifestCount(&chunk_key_manifest, chunk_key_count);
          chunk_batch.PutSys(PendingLargeTxnChunkKey(commit_ts, chunk_idx),
                             chunk_key_manifest);

          Status chunk_st = InvokeLargeTxnChunkHook(chunk_idx);
          if (chunk_st.ok()) {
            chunk_st = engine_->WriteBatch(&chunk_batch, /*sync_wal=*/false);
          }
          if (!chunk_st.ok()) {
            stream_status = std::move(chunk_st);
            return false;
          }

          ++flushed_intermediate;
          *flushed_intermediate_chunks_out = flushed_intermediate;
          ++chunk_idx;

          chunk_batch.Clear();
          ResetChunkKeyManifest(&chunk_key_manifest, &chunk_key_count);
        }

        if (entry.is_delete) {
          chunk_batch.DeleteUdt(logical_key, commit_ts);
        } else {
          chunk_batch.PutUdt(logical_key, commit_ts, entry.value);
        }
        AppendKeyToManifest(&chunk_key_manifest, &chunk_key_count, logical_key);
        return true;
      });

  if (!stream_status.ok()) {
    return stream_status;
  }
  if (!scan_st.ok()) {
    return scan_st;
  }

  // Final atomic chunk: merges any remaining `0x01`/`0x02` mutations, ALL
  // pre-staged DDL `cf_meta` (`0x03`) & DDL `cf_sys` entries, the durable
  // `meta:last_commit_ts = commit_ts` watermark, and deletions for every
  // intermediate `pending_large_txn:<commit_ts>:*` manifest.
  if (ddl_final_meta_batch != nullptr && ddl_final_meta_batch->Count() > 0) {
    if (Status app_st = chunk_batch.AppendFrom(*ddl_final_meta_batch);
        !app_st.ok()) {
      return app_st;
    }
  }

  chunk_batch.PutSys(kLastCommitTsMetaKey, EncodeUint64BE(commit_ts));
  for (size_t j = 0; j < flushed_intermediate; ++j) {
    chunk_batch.DeleteSys(PendingLargeTxnChunkKey(commit_ts, j));
  }

  Status final_st = InvokeLargeTxnChunkHook(chunk_idx);
  if (final_st.ok()) {
    final_st = engine_->WriteBatch(&chunk_batch, sync_wal_);
    if (sync_wal_) {
      stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return final_st;
}

Status TxnManager::RollbackPendingLargeTxn(uint64_t pending_ts,
                                           uint64_t restore_ts) {
  if (pending_ts == 0 || restore_ts <= pending_ts) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "RollbackPendingLargeTxn invalid timestamps (pending_ts={}, "
        "restore_ts={})",
        pending_ts, restore_ts);
  }

  constexpr size_t kRollbackMultiGetBatchSize = 256;
  const uint64_t chunk_limit_bytes =
      (txn_buffer_config_.commit_chunk_bytes > 0)
          ? txn_buffer_config_.commit_chunk_bytes
          : kDefaultTxnCommitChunkBytes;

  StorageWriteBatch restore_batch = engine_->NewWriteBatch();
  size_t recovery_chunk_idx = 0;
  std::vector<std::string> manifest_keys;
  std::vector<std::string> key_batch;
  key_batch.reserve(kRollbackMultiGetBatchSize);

  std::vector<std::string_view> lookup_views;
  std::vector<std::optional<std::string>> prev_vals;
  std::vector<bool> prev_found;

  auto flush_key_batch = [&]() -> Status {
    if (key_batch.empty()) {
      return Status::Ok();
    }

    // Sort & deduplicate for `MultiGetAtTimestamp(..., sorted_input = true)`.
    std::sort(key_batch.begin(), key_batch.end());
    key_batch.erase(std::unique(key_batch.begin(), key_batch.end()),
                    key_batch.end());

    lookup_views.clear();
    lookup_views.reserve(key_batch.size());
    for (const std::string& k : key_batch) {
      lookup_views.emplace_back(k);
    }

    if (Status mg_st = engine_->MultiGetAtTimestamp(
            lookup_views, pending_ts - 1, &prev_vals,
            /*commit_ts_out=*/nullptr, &prev_found, kOlapScanReadOptions);
        !mg_st.ok()) {
      return mg_st;
    }

    for (size_t i = 0; i < key_batch.size(); ++i) {
      if (restore_batch.Count() > 0 &&
          restore_batch.ApproximateDataSize() >= chunk_limit_bytes) {
        Status hook_st = InvokeRecoveryChunkHook(recovery_chunk_idx);
        if (hook_st.ok()) {
          hook_st = engine_->WriteBatch(&restore_batch, /*sync_wal=*/false);
        }
        if (!hook_st.ok()) {
          return hook_st;
        }
        ++recovery_chunk_idx;
        restore_batch.Clear();
      }

      if (prev_found[i] && prev_vals[i].has_value()) {
        restore_batch.PutUdt(key_batch[i], restore_ts, *prev_vals[i]);
      } else {
        restore_batch.DeleteUdt(key_batch[i], restore_ts);
      }
    }

    key_batch.clear();
    return Status::Ok();
  };

  // Stream every `cf_sys["pending_large_txn:<pending_ts>:*"]` manifest in
  // ascending chunk order, bounding key-lookup and restore-batch memory.
  const std::string prefix = PendingLargeTxnPrefixForTs(pending_ts);
  {
    auto it = engine_->NewSysPrefixIterator(prefix);
    for (it->Seek(prefix); it->Valid(); it->Next()) {
      const std::string_view mkey = it->Key();
      if (!mkey.starts_with(prefix)) {
        break;
      }
      manifest_keys.emplace_back(mkey.data(), mkey.size());

      Status dec_st = DecodeChunkKeyManifest(
          it->Value(), [&](std::string_view logical_key) -> Status {
            key_batch.emplace_back(logical_key.data(), logical_key.size());
            if (key_batch.size() >= kRollbackMultiGetBatchSize) {
              return flush_key_batch();
            }
            return Status::Ok();
          });
      if (!dec_st.ok()) {
        return dec_st;
      }
    }
    if (!it->status().ok()) {
      return it->status();
    }
  }

  if (Status tail_st = flush_key_batch(); !tail_st.ok()) {
    return tail_st;
  }

  // Final atomic restore batch: persists remaining restorations, advances
  // `meta:last_commit_ts = restore_ts`, and deletes all pending manifests with
  // `sync_wal = true`. Leaving manifests untouched until this final batch
  // guarantees 100% idempotence across repeated crashes during recovery.
  restore_batch.PutSys(kLastCommitTsMetaKey, EncodeUint64BE(restore_ts));
  for (const std::string& mk : manifest_keys) {
    restore_batch.DeleteSys(mk);
  }

  Status final_st = InvokeRecoveryChunkHook(recovery_chunk_idx);
  if (final_st.ok()) {
    final_st = engine_->WriteBatch(&restore_batch, /*sync_wal=*/true);
  }
  return final_st;
}

Status TxnManager::RecoverPendingLargeTxns(uint64_t* recovered_ts) {
  assert(recovered_ts != nullptr);

  const auto t0 = std::chrono::steady_clock::now();
  std::set<uint64_t> active_pending_ts;
  std::vector<std::string> stale_manifest_keys;

  {
    auto it = engine_->NewSysPrefixIterator(kPendingLargeTxnPrefix);
    for (it->Seek(kPendingLargeTxnPrefix); it->Valid(); it->Next()) {
      const std::string_view key = it->Key();
      if (!key.starts_with(kPendingLargeTxnPrefix)) {
        break;
      }
      uint64_t pending_ts = 0;
      size_t chunk_idx = 0;
      if (!ParsePendingLargeTxnKey(key, &pending_ts, &chunk_idx)) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "TxnManager recovery encountered malformed pending_large_txn key: {}",
            key);
      }
      if (pending_ts <= *recovered_ts) {
        stale_manifest_keys.emplace_back(key.data(), key.size());
      } else {
        active_pending_ts.insert(pending_ts);
      }
    }
    if (!it->status().ok()) {
      return it->status();
    }
  }

  // Defensively clean up any stale manifests whose `pending_ts <= recovered_ts`
  // (already committed transactions).
  if (!stale_manifest_keys.empty()) {
    StorageWriteBatch cleanup_batch = engine_->NewWriteBatch();
    for (const std::string& mk : stale_manifest_keys) {
      cleanup_batch.DeleteSys(mk);
    }
    if (Status st = engine_->WriteBatch(&cleanup_batch, /*sync_wal=*/true);
        !st.ok()) {
      return st;
    }
  }

  // Roll back every uncommitted pending large transaction in ascending
  // `pending_ts` order, advancing `*recovered_ts = restore_ts`.
  for (uint64_t pending_ts : active_pending_ts) {
    const uint64_t high = std::max(*recovered_ts, pending_ts);
    if (high == std::numeric_limits<uint64_t>::max()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager recovery exhausted uint64_t timestamps during rollback");
    }
    const uint64_t restore_ts = high + 1;
    if (Status st = RollbackPendingLargeTxn(pending_ts, restore_ts); !st.ok()) {
      return st;
    }

    RSQL_LOG(TXN, WARN, "large_txn_recovery_rollback",
             KV("pending_ts", pending_ts), KV("restore_ts", restore_ts));
    *recovered_ts = restore_ts;
  }

  if (!stale_manifest_keys.empty() || !active_pending_ts.empty()) {
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count();
    RSQL_LOG(TXN, INFO, "large_txn_recovery_complete",
             KV("rolled_back", active_pending_ts.size()),
             KV("stale_cleaned", stale_manifest_keys.size()),
             KV("final_ts", *recovered_ts),
             KV("elapsed_ms", LogFixed2{elapsed_ms}));
  }

  return Status::Ok();
}

Status TxnManager::ExecuteLargeTxnChunkedCommit(CommitRequest* leader_req) {
  Transaction* txn = leader_req->txn;

  // Drain every in-flight Stage 2/3 DML batch while holding `[Stage 1 Leader
  // Role]` exclusively so `VisibleTs() == AllocatedTs() == base_ts`,
  // `in_flight_ssi_batches_ == 0`, and no concurrent commit can allocate a
  // timestamp between `commit_ts` and any runtime `restore_ts`.
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    const uint64_t target_ts = watermark_->AllocatedTs();
    if ((next_publish_ts_ - 1) != target_ts && !wal_sync_poisoned_) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(leader_req->activity, "WAL",
                                   "PipelineBarrierDrain");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock, [&]() {
          return (next_publish_ts_ - 1) == target_ts || wal_sync_poisoned_;
        });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (wal_sync_poisoned_) {
      const Status err = wal_sync_error_;
      p_lock.unlock();
      ReleaseOrHandoffLeader();
      return err;
    }
  }

  const uint64_t base_ts = watermark_->AllocatedTs();
  // Reserve headroom for both `commit_ts = base_ts + 1` and a potential runtime
  // rollback timestamp `restore_ts = commit_ts + 1`.
  if (base_ts > std::numeric_limits<uint64_t>::max() - 2) {
    ReleaseOrHandoffLeader();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit exhausted uint64_t commit timestamps");
  }
  const uint64_t commit_ts = base_ts + 1;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;
  const uint64_t stage1_sub_epoch =
      (change_stream_ != nullptr) ? change_stream_->SubscriptionEpoch() : 0u;
  const bool capture_changes =
      change_stream_ != nullptr && change_stream_->HasAnySubscriber();

  // Pass 1: Validate-only streaming scan (`batch == nullptr`, zero monolithic
  // WriteBatch allocation, O(1)-RAM per-table SSI write-set escalation).
  StagedTxnWrites staged;
  if (Status stage_st = StageAndValidateTxnWrites(
          *txn, commit_ts, base_ts, /*batch=*/nullptr,
          /*in_batch_writes=*/nullptr, /*in_flight_table_write_ts=*/nullptr,
          /*ddl_journal=*/nullptr, /*suppress_auto_analyze_tids=*/nullptr,
          /*suppress_change_capture_tids=*/nullptr, track_ssi, capture_changes,
          &staged);
      !stage_st.ok()) {
    ReleaseOrHandoffLeader();
    return stage_st;
  }

  if (!staged.has_surviving_data_writes) {
    ReleaseOrHandoffLeader();
    return ExecuteReadOnlyCommitFastPath(txn);
  }

  SsiPreparedCommit ssi_prepared;
  if (track_ssi) {
    if (Status ssi_st = ssi_manager_->ValidateCommit(
            txn->txn_id_, commit_ts, staged.written_keys_by_table,
            &ssi_prepared, /*dropped_table_ids=*/{},
            staged.escalated_write_tables);
        !ssi_st.ok()) {
      ReleaseOrHandoffLeader();
      return ssi_st;
    }
  }

  if (Status hook_st = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
      !hook_st.ok()) {
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
    ReleaseOrHandoffLeader();
    return hook_st;
  }

  // Pass 2: Allocate `commit_ts` (keeping `VisibleTs() == base_ts` so readers
  // remain 100% non-blocking and never observe uncommitted pre-written keys)
  // and stream bounded `commit_chunk_bytes` chunks into RocksDB.
  auto alloc_res = watermark_->AllocateBatch(1);
  if (!alloc_res.ok()) {
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    ReleaseOrHandoffLeader();
    return alloc_res.status();
  }
  assert(alloc_res.value() == commit_ts);

  size_t flushed_intermediate_chunks = 0;
  Status stream_st = CommitChunkedWriteStream(
      *txn, commit_ts, /*ddl_journal=*/nullptr,
      /*ddl_final_meta_batch=*/nullptr, &flushed_intermediate_chunks);

  if (!stream_st.ok()) {
    stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);

    if (flushed_intermediate_chunks == 0) {
      // Chunk 0 failed before entering RocksDB: zero bytes persisted, unwind
      // cleanly without requiring `RollbackPendingLargeTxn`.
      if (track_ssi) {
        ssi_manager_->OnAbort(txn->txn_id_);
      }
      watermark_->RollbackOrSettle(commit_ts, 1);
      ReleaseOrHandoffLeader();
      return stream_st;
    }

    // Chunks `0 .. flushed_intermediate_chunks - 1` entered RocksDB at
    // `commit_ts`: allocate `restore_ts = commit_ts + 1` while still holding
    // exclusive Stage 1 leadership, restore all keys to `commit_ts - 1`, and
    // atomically advance `VisibleTs()` from `base_ts` to `restore_ts`.
    auto restore_alloc = watermark_->AllocateBatch(1);
    assert(restore_alloc.ok() && restore_alloc.value() == commit_ts + 1);
    const uint64_t restore_ts = restore_alloc.value();

    const auto rb_t0 = std::chrono::steady_clock::now();
    Status rb_st = RollbackPendingLargeTxn(commit_ts, restore_ts);
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }

    if (rb_st.ok()) {
      if (table_write_ts_tracker_) {
        for (uint32_t tid : staged.written_table_ids) {
          table_write_ts_tracker_->RecordTableWrite(tid, restore_ts);
        }
      }
      watermark_->CompleteContiguous(commit_ts, 1, 1);
      written_to_wal_ts_.store(restore_ts, std::memory_order_release);
      {
        std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
        assert(!wal_sync_in_progress_);
        if (sync_wal_) {
          const uint64_t prev_synced =
              synced_ts_.load(std::memory_order_relaxed);
          synced_ts_.store(std::max(prev_synced, restore_ts),
                           std::memory_order_release);
        }
        std::lock_guard<std::mutex> p_lock(publish_mu_);
        next_publish_ts_ = restore_ts + 1;
        publish_cv_.notify_all();
      }
      ReleaseOrHandoffLeader();

      const double rb_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - rb_t0)
              .count();
      RSQL_LOG(TXN, WARN, "chunked_commit_emergency_rollback",
               KV("source", "large_txn"), KV("txn_id", txn->txn_id_),
               KV("commit_ts", commit_ts), KV("restore_ts", restore_ts),
               KV("chunks_flushed", flushed_intermediate_chunks),
               KV("sqlstate", stream_st.sql_state()),
               KV("msg", stream_st.message()),
               KV("elapsed_ms", LogFixed2{rb_ms}));
      return stream_st;
    }

    // Rollback itself failed (storage unrecoverable): poison `TxnManager`
    // fail-stop without advancing `VisibleTs()`, acquiring `wal_sync_mu_`
    // strictly before `publish_mu_`.
    bool became_poisoned = false;
    {
      std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
      assert(!wal_sync_in_progress_);
      if (!wal_sync_failed_) {
        wal_sync_failed_ = true;
        wal_sync_fail_status_ = rb_st;
      }
      adaptive_stage1_delay_us_.store(0u, std::memory_order_release);
      wal_sync_cv_.notify_all();
      std::lock_guard<std::mutex> p_lock(publish_mu_);
      if (!wal_sync_poisoned_) {
        wal_sync_poisoned_ = true;
        wal_sync_error_ = rb_st;
        wal_sync_poisoned_fast_.store(true, std::memory_order_release);
        became_poisoned = true;
      }
      next_publish_ts_ = restore_ts + 1;
      publish_cv_.notify_all();
    }
    ReleaseOrHandoffLeader();

    // Emit synchronous CRITICAL log strictly outside `wal_sync_mu_` and
    // `publish_mu_`.
    if (became_poisoned) {
      RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned",
               KV("source", "large_txn_rollback"), KV("first_ts", commit_ts),
               KV("max_ts", restore_ts), KV("accepted_count", 1u),
               KV("sqlstate", rb_st.sql_state()), KV("msg", rb_st.message()));
    }
    return rb_st;
  }

  // Final chunk committed durably: publish table write watermarks, reader
  // visibility, SSI state, and `ChangeStream` deltas.
  if (table_write_ts_tracker_) {
    for (uint32_t tid : staged.written_table_ids) {
      table_write_ts_tracker_->RecordTableWrite(tid, commit_ts);
    }
  }
  watermark_->Complete(commit_ts, 1);
  if (track_ssi) {
    ssi_manager_->FinalizeCommit(txn->txn_id_, commit_ts,
                                 std::move(staged.written_keys_by_table),
                                 ssi_prepared, /*dropped_table_ids=*/{},
                                 staged.escalated_write_tables);
  }

  if (change_stream_ != nullptr) {
    const bool sub_epoch_changed =
        staged.has_uncaptured_table_writes &&
        change_stream_->SubscriptionEpoch() != stage1_sub_epoch;
    if (staged.change_events_oversized || sub_epoch_changed) {
      change_stream_->PublishOversized(commit_ts, commit_ts);
    } else if (!staged.change_events.empty()) {
      ChangeBatch cb;
      cb.min_commit_ts = commit_ts;
      cb.max_commit_ts = commit_ts;
      cb.approx_bytes = staged.change_approx_bytes;
      cb.events = std::move(staged.change_events);
      change_stream_->Publish(std::move(cb));
    }
  }

  written_to_wal_ts_.store(commit_ts, std::memory_order_release);
  {
    std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
    assert(!wal_sync_in_progress_);
    if (sync_wal_) {
      const uint64_t prev_synced = synced_ts_.load(std::memory_order_relaxed);
      synced_ts_.store(std::max(prev_synced, commit_ts),
                       std::memory_order_release);
    }
    std::lock_guard<std::mutex> p_lock(publish_mu_);
    next_publish_ts_ = commit_ts + 1;
    publish_cv_.notify_all();
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();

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

Status TxnManager::ExecuteBarrierDdlCommit(Transaction* txn,
                                           TxnCommitParticipant* participant,
                                           SessionActivity* activity) {
  // Drain every in-flight Stage 2/3 DML batch before running a solo DDL
  // barrier so `VisibleTs() == AllocatedTs()` and `in_flight_ssi_batches_ == 0`.
  // Observe fail-stop WAL poisoning immediately if an earlier batch failed
  // `SyncWAL()`.
  {
    std::unique_lock<std::mutex> p_lock(publish_mu_);
    const uint64_t target_ts = watermark_->AllocatedTs();
    if ((next_publish_ts_ - 1) != target_ts && !wal_sync_poisoned_) {
      p_lock.unlock();
      {
        ScopedWaitEvent wait_event(activity, "WAL", "PipelineBarrierDrain");
        ScopedBlockingWait blocking_wait;
        p_lock.lock();
        publish_cv_.wait(p_lock, [&]() {
          return (next_publish_ts_ - 1) == target_ts || wal_sync_poisoned_;
        });
        p_lock.unlock();
      }
      p_lock.lock();
    }

    if (wal_sync_poisoned_) {
      const Status err = wal_sync_error_;
      p_lock.unlock();
      ReleaseOrHandoffLeader();
      return err;
    }
  }

  const uint64_t current_ts = watermark_->AllocatedTs();
  const bool use_chunked_stream =
      txn_buffer_config_.commit_chunk_bytes > 0 &&
      txn->write_buffer_.EstimatedWriteBytes() >
          txn_buffer_config_.commit_chunk_bytes;
  const bool can_bump =
      use_chunked_stream
          ? (current_ts <= std::numeric_limits<uint64_t>::max() - 2)
          : (current_ts < std::numeric_limits<uint64_t>::max());
  const uint64_t commit_ts = can_bump ? (current_ts + 1) : current_ts;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;
  const uint64_t stage1_sub_epoch =
      (change_stream_ != nullptr) ? change_stream_->SubscriptionEpoch() : 0u;
  const bool capture_changes =
      change_stream_ != nullptr && change_stream_->HasAnySubscriber();

  const TxnDdlJournal& journal = txn->ddl_journal_;

  // Derive committed-table drop set and per-table write/stats effects from the
  // transaction's `TxnDdlJournal`. Suppress `AUTO-ANALYZE` mutation counting
  // strictly for dropped tables and pure `TRUNCATE` (`clear_stats &&
  // !mark_rewritten`), matching PostgreSQL semantics.
  std::unordered_set<uint32_t> dropped_committed_table_ids;
  for (const TxnDdlJournal::DeferredDropOp& drop : journal.deferred_drops()) {
    if (drop.dropped_committed_table_id != 0) {
      dropped_committed_table_ids.insert(drop.dropped_committed_table_id);
    }
  }

  struct AggTableEffect {
    bool clear_stats = false;
    bool mark_rewritten = false;
  };
  std::unordered_map<uint32_t, AggTableEffect> table_effects;
  for (const TxnDdlJournal::TableWriteEffect& eff :
       journal.table_write_effects()) {
    auto& slot = table_effects[eff.table_id];
    slot.clear_stats = slot.clear_stats || eff.clear_stats;
    slot.mark_rewritten = slot.mark_rewritten || eff.mark_rewritten;
  }

  // Coalesce `columnar_replica_ops_` per `table_id` using `first_old_rid` and
  // `final_new_rid` (mirroring `Database`'s post-commit coalescing): a table's
  // columnar replica is preserved (and therefore MUST retain `ChangeStream`
  // capture for any same-txn DML) ONLY when `first_old_rid != 0 &&
  // first_old_rid == final_new_rid` across the entire transaction. If ANY
  // action in the same transaction rotated `replica_id` (e.g., a full-table
  // rewrite followed by an O(1) `ADD`/`DROP COLUMN`), post-commit rebuilds the
  // new replica from scratch and bulk-rewrite capture remains suppressed!
  struct CoalescedReplicaTransition {
    uint64_t first_old_rid = 0;
    uint64_t final_new_rid = 0;
    bool initialized = false;
  };
  std::unordered_map<uint32_t, CoalescedReplicaTransition> replica_transitions;
  for (const TxnDdlJournal::ColumnarReplicaDdlOp& op :
       journal.columnar_replica_ops()) {
    auto& tr = replica_transitions[op.table_id];
    if (!tr.initialized) {
      tr.first_old_rid = op.old_replica_id;
      tr.initialized = true;
    }
    tr.final_new_rid = op.new_replica_id;
  }

  std::unordered_set<uint32_t> suppress_auto_analyze_tids =
      dropped_committed_table_ids;
  std::unordered_set<uint32_t> suppress_change_capture_tids;
  for (const auto& [tid, eff] : table_effects) {
    if (eff.clear_stats && !eff.mark_rewritten) {
      suppress_auto_analyze_tids.insert(tid);
    }
    if (eff.mark_rewritten) {
      const auto trit = replica_transitions.find(tid);
      const bool replica_preserved_across_txn =
          (trit != replica_transitions.end() && trit->second.initialized &&
           trit->second.first_old_rid != 0 &&
           trit->second.first_old_rid == trit->second.final_new_rid);
      if (!replica_preserved_across_txn) {
        suppress_change_capture_tids.insert(tid);
      }
    }
  }

  // Step 1: Single-pass MVCC validation + UDT WriteBatch staging across all
  // surviving `0x01`/`0x02` buffered writes while collecting `0x03` metadata
  // mutations into `staged.meta_writes`. When `use_chunked_stream` is true,
  // run Pass 1 in validate-only mode (`batch == nullptr`) so `batch` holds ONLY
  // the compact `cf_meta` (`0x03`) + DDL `cf_sys` mutations merged atomically
  // into the final Pass 2 chunk.
  StorageWriteBatch batch = engine_->NewWriteBatch();
  StagedTxnWrites staged;
  Status stage_st = StageAndValidateTxnWrites(
      *txn, commit_ts, current_ts, use_chunked_stream ? nullptr : &batch,
      /*in_batch_writes=*/nullptr, /*in_flight_table_write_ts=*/nullptr,
      &journal, &suppress_auto_analyze_tids, &suppress_change_capture_tids,
      track_ssi, capture_changes, &staged);
  if (!stage_st.ok()) {
    ReleaseOrHandoffLeader();
    return stage_st;
  }

  for (const auto& [tid, eff] : table_effects) {
    (void)eff;
    staged.written_table_ids.insert(tid);
  }
  for (uint32_t tid : dropped_committed_table_ids) {
    staged.written_table_ids.insert(tid);
  }

  // Collect all `table_id`s deleted in `staged.meta_writes` (both committed
  // drops and never-committed `CREATE -> TRUNCATE -> DROP` tables) so we never
  // emit a phantom `ChangeOp::TRUNCATE` event for a table that does not survive
  // the transaction.
  std::unordered_set<uint32_t> deleted_meta_table_ids;
  for (const StagedMetaWrite& mw : staged.meta_writes) {
    if (!mw.is_delete) {
      continue;
    }
    char kind = 0;
    uint32_t obj_id = 0;
    if (KeyCodec::DecodeMetaKey(mw.key, &kind, &obj_id) &&
        kind == KeyCodec::kMetaTableKind && obj_id != 0) {
      deleted_meta_table_ids.insert(obj_id);
    }
  }

  // Treat every truncated table as a whole-table write in `SsiManager`
  // (alongside dropped committed tables) so `SERIALIZABLE` transactions reading
  // pre-truncate rows from `old_storage_id` detect `rw`-antidependencies
  // reliably, and prepend `ChangeOp::TRUNCATE` events ahead of any post-
  // truncate row writes from the same transaction.
  std::unordered_set<uint32_t> ssi_whole_table_write_ids =
      dropped_committed_table_ids;
  if (!journal.truncated_table_ids().empty()) {
    const size_t max_change_ring_bytes =
        (change_stream_ != nullptr) ? change_stream_->config().max_ring_bytes
                                    : 0u;
    std::vector<ChangeEvent> truncate_events;
    std::unordered_set<uint32_t> seen_truncated;
    for (uint32_t tid : journal.truncated_table_ids()) {
      if (tid == 0 || !seen_truncated.insert(tid).second) {
        continue;
      }
      if (dropped_committed_table_ids.contains(tid) ||
          deleted_meta_table_ids.contains(tid)) {
        continue;
      }

      staged.written_table_ids.insert(tid);
      ssi_whole_table_write_ids.insert(tid);

      if (capture_changes && change_stream_ != nullptr &&
          change_stream_->IsTableSubscribed(tid)) {
        if (!staged.change_events_oversized) {
          ChangeEvent ev;
          ev.table_id = tid;
          ev.commit_ts = commit_ts;
          ev.op = ChangeOp::TRUNCATE;
          const size_t ev_bytes = ChangeStream::EstimateEventBytes(ev);
          if (staged.change_approx_bytes + ev_bytes > max_change_ring_bytes) {
            staged.change_events_oversized = true;
            staged.change_events.clear();
            staged.change_events.shrink_to_fit();
            staged.change_approx_bytes = 0;
            truncate_events.clear();
          } else {
            staged.change_approx_bytes += ev_bytes;
            truncate_events.push_back(std::move(ev));
          }
        }
      } else {
        staged.has_uncaptured_table_writes = true;
      }
    }

    if (!truncate_events.empty() && !staged.change_events_oversized) {
      truncate_events.reserve(truncate_events.size() +
                              staged.change_events.size());
      for (ChangeEvent& ev : staged.change_events) {
        truncate_events.push_back(std::move(ev));
      }
      staged.change_events = std::move(truncate_events);
    }
  }

  // Helper executed under `[Stage 1 Leader Role]` (and any sorted
  // `SequenceManager` slot locks held by `participant`) once all `cf_meta` and
  // `cf_sys` mutations have been validated and staged into `batch`.
  bool did_durable_write = false;
  auto write_and_publish_fn =
      [&](bool has_surviving_ddl_writes) -> Status {
    if (!staged.has_surviving_data_writes && !has_surviving_ddl_writes) {
      return Status::Ok();
    }

    // Mandatory `commit_ts` bump for every durable UDT `cf_data`/`cf_index`/
    // `cf_meta` or `cf_sys` DDL commit so `write_ts > full_history_ts_low`
    // always holds after GC and consecutive DDLs receive strictly increasing
    // timestamps.
    if (!can_bump) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit exhausted uint64_t commit timestamps");
    }

    SsiPreparedCommit ssi_prepared;
    if (track_ssi) {
      if (Status ssi_st = ssi_manager_->ValidateCommit(
              txn->txn_id_, commit_ts, staged.written_keys_by_table,
              &ssi_prepared, ssi_whole_table_write_ids,
              staged.escalated_write_tables);
          !ssi_st.ok()) {
        return ssi_st;
      }
    }

    if (use_chunked_stream) {
      if (Status hook_st = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
          !hook_st.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
        return hook_st;
      }

      auto alloc_res = watermark_->AllocateBatch(1);
      if (!alloc_res.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        return alloc_res.status();
      }
      assert(alloc_res.value() == commit_ts);

      size_t flushed_intermediate_chunks = 0;
      Status stream_st = CommitChunkedWriteStream(
          *txn, commit_ts, &journal, &batch, &flushed_intermediate_chunks);
      if (!stream_st.ok()) {
        stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
        if (flushed_intermediate_chunks == 0) {
          if (track_ssi) {
            ssi_manager_->OnAbort(txn->txn_id_);
          }
          watermark_->RollbackOrSettle(commit_ts, 1);
          return stream_st;
        }

        auto restore_alloc = watermark_->AllocateBatch(1);
        assert(restore_alloc.ok() && restore_alloc.value() == commit_ts + 1);
        const uint64_t restore_ts = restore_alloc.value();

        const auto rb_t0 = std::chrono::steady_clock::now();
        Status rb_st = RollbackPendingLargeTxn(commit_ts, restore_ts);
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }

        if (rb_st.ok()) {
          if (table_write_ts_tracker_) {
            for (uint32_t tid : staged.written_table_ids) {
              table_write_ts_tracker_->RecordTableWrite(tid, restore_ts);
            }
          }
          watermark_->CompleteContiguous(commit_ts, 1, 1);
          written_to_wal_ts_.store(restore_ts, std::memory_order_release);
          {
            std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
            assert(!wal_sync_in_progress_);
            if (sync_wal_) {
              const uint64_t prev_synced =
                  synced_ts_.load(std::memory_order_relaxed);
              synced_ts_.store(std::max(prev_synced, restore_ts),
                               std::memory_order_release);
            }
            std::lock_guard<std::mutex> p_lock(publish_mu_);
            next_publish_ts_ = restore_ts + 1;
            publish_cv_.notify_all();
          }

          const double rb_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - rb_t0)
                  .count();
          RSQL_LOG(TXN, WARN, "chunked_commit_emergency_rollback",
                   KV("source", "barrier_ddl"), KV("txn_id", txn->txn_id_),
                   KV("commit_ts", commit_ts), KV("restore_ts", restore_ts),
                   KV("chunks_flushed", flushed_intermediate_chunks),
                   KV("sqlstate", stream_st.sql_state()),
                   KV("msg", stream_st.message()),
                   KV("elapsed_ms", LogFixed2{rb_ms}));
          return stream_st;
        }

        bool became_poisoned = false;
        {
          std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
          assert(!wal_sync_in_progress_);
          if (!wal_sync_failed_) {
            wal_sync_failed_ = true;
            wal_sync_fail_status_ = rb_st;
          }
          adaptive_stage1_delay_us_.store(0u, std::memory_order_release);
          wal_sync_cv_.notify_all();
          std::lock_guard<std::mutex> p_lock(publish_mu_);
          if (!wal_sync_poisoned_) {
            wal_sync_poisoned_ = true;
            wal_sync_error_ = rb_st;
            wal_sync_poisoned_fast_.store(true, std::memory_order_release);
            became_poisoned = true;
          }
          next_publish_ts_ = restore_ts + 1;
          publish_cv_.notify_all();
        }

        // Emit synchronous CRITICAL log strictly outside `wal_sync_mu_` and
        // `publish_mu_`.
        if (became_poisoned) {
          RSQL_LOG(TXN, CRITICAL, "wal_sync_poisoned",
                   KV("source", "barrier_ddl_rollback"),
                   KV("first_ts", commit_ts), KV("max_ts", restore_ts),
                   KV("accepted_count", 1u), KV("sqlstate", rb_st.sql_state()),
                   KV("msg", rb_st.message()));
        }
        return rb_st;
      }
    } else {
      (void)batch.PopSavePoint();

      auto alloc_res = watermark_->AllocateBatch(1);
      if (!alloc_res.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        return alloc_res.status();
      }
      assert(alloc_res.value() == commit_ts);
      batch.PutSys(kLastCommitTsMetaKey, EncodeUint64BE(commit_ts));

      Status write_status = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
      if (write_status.ok()) {
        write_status = engine_->WriteBatch(&batch, sync_wal_);
        if (sync_wal_) {
          stat_wal_sync_calls_.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (!write_status.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        watermark_->RollbackOrSettle(commit_ts, 1);
        stat_failed_batches_.fetch_add(1, std::memory_order_relaxed);
        return write_status;
      }
    }

    if (table_write_ts_tracker_) {
      for (uint32_t tid : staged.written_table_ids) {
        table_write_ts_tracker_->RecordTableWrite(tid, commit_ts);
      }
    }
    watermark_->Complete(commit_ts, 1);
    if (track_ssi) {
      ssi_manager_->FinalizeCommit(txn->txn_id_, commit_ts,
                                   std::move(staged.written_keys_by_table),
                                   ssi_prepared, ssi_whole_table_write_ids,
                                   staged.escalated_write_tables);
    }

    if (change_stream_ != nullptr) {
      const bool sub_epoch_changed =
          staged.has_uncaptured_table_writes &&
          change_stream_->SubscriptionEpoch() != stage1_sub_epoch;
      if (staged.change_events_oversized || sub_epoch_changed) {
        change_stream_->PublishOversized(commit_ts, commit_ts);
      } else if (!staged.change_events.empty()) {
        ChangeBatch cb;
        cb.min_commit_ts = commit_ts;
        cb.max_commit_ts = commit_ts;
        cb.approx_bytes = staged.change_approx_bytes;
        cb.events = std::move(staged.change_events);
        change_stream_->Publish(std::move(cb));
      }
    }

    // Keep Stage 2 / Stage 3 watermarks synchronized past the solo durable DDL
    // commit so subsequent pipelined DML batches publish cleanly.
    written_to_wal_ts_.store(commit_ts, std::memory_order_release);
    {
      std::lock_guard<std::mutex> sync_lock(wal_sync_mu_);
      assert(!wal_sync_in_progress_);
      if (sync_wal_) {
        const uint64_t prev_synced = synced_ts_.load(std::memory_order_relaxed);
        synced_ts_.store(std::max(prev_synced, commit_ts),
                         std::memory_order_release);
      }
      std::lock_guard<std::mutex> p_lock(publish_mu_);
      next_publish_ts_ = commit_ts + 1;
      publish_cv_.notify_all();
    }

    did_durable_write = true;
    return Status::Ok();
  };

  // Step 2: Validate, stamp, stage, persist, and publish catalog + subsystem
  // metadata atomically via `participant` (or stage raw `0x03` keys directly
  // when standalone `TxnManager` unit tests pass `participant == nullptr`).
  bool has_surviving_ddl_writes = false;
  Status commit_st = Status::Ok();
  if (participant != nullptr) {
    commit_st = participant->ValidateStageAndCommitDdl(
        txn->txn_id_, txn->read_ts_,
        txn->isolation_level_ != IsolationLevel::READ_COMMITTED, commit_ts,
        staged.meta_writes, journal, &batch, &has_surviving_ddl_writes,
        write_and_publish_fn);
  } else {
    has_surviving_ddl_writes = !staged.meta_writes.empty() || !journal.Empty();
    for (const StagedMetaWrite& mw : staged.meta_writes) {
      if (mw.is_delete) {
        batch.DeleteUdt(mw.key, commit_ts);
      } else {
        batch.PutUdt(mw.key, commit_ts, mw.value);
      }
    }
    commit_st = write_and_publish_fn(has_surviving_ddl_writes);
  }

  if (!commit_st.ok()) {
    if (!did_durable_write && !use_chunked_stream) {
      (void)batch.RollbackToSavePoint();
    }
    ReleaseOrHandoffLeader();
    return commit_st;
  }

  // If every buffered write belonged to objects dropped (or rolled back) in the
  // same transaction AND zero net DDL mutations survived, release leadership
  // and complete via the read-only fast path without bumping `commit_ts`.
  if (!did_durable_write) {
    if (!use_chunked_stream) {
      (void)batch.RollbackToSavePoint();
    }
    ReleaseOrHandoffLeader();
    return ExecuteReadOnlyCommitFastPath(txn);
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_barrier_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();

  if (!journal.columnar_replica_ops().empty()) {
    PostCommitColumnarDdlCallback col_cb;
    {
      std::lock_guard<std::mutex> lock(test_hook_mu_);
      col_cb = post_commit_columnar_ddl_cb_;
    }
    if (col_cb) {
      col_cb(journal.columnar_replica_ops(), commit_ts);
    }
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
  if (txn->write_buffer_.HasUncommittedStatementWrites()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit called with uncommitted statement writes");
  }

  const bool has_ddl = txn->HasMetaWrites() || !txn->ddl_journal_.Empty();

  // Defense-in-depth: refuse to persist writes or DDL side effects for a
  // `READ_ONLY` transaction even if a mutation bypassed Session checks.
  if (txn->is_read_only() && (!txn->write_buffer_.Empty() || has_ddl)) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute COMMIT with buffered writes in a read-only transaction");
  }

  // Read-only / net-empty fast path: skip commit pipeline, timestamp
  // increment, and WAL write when neither buffered writes nor DDL journal
  // entries exist, while checking SSI read-only Pattern B anomalies.
  if (txn->write_buffer_.Empty() && !has_ddl) {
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

  const ScopedInFlightDmlGuard in_flight_dml_guard(
      &in_flight_dml_commits_, !has_ddl && !req.force_solo);

  const bool is_leader = AcquireLeadershipOrWait(&req);
  if (has_ddl) {
    assert(is_leader &&
           "Barrier DDL CommitRequest must always wake as Leader");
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

  txn->write_buffer_.Clear();
  txn->ddl_journal_.Clear();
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
    if (!active_leader_ && (force_bump || expected_ts != last_idle_gc_bumped_ts_) &&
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

void TxnManager::SetPostCommitColumnarDdlCallback(
    PostCommitColumnarDdlCallback cb) {
  std::lock_guard<std::mutex> lock(test_hook_mu_);
  post_commit_columnar_ddl_cb_ = std::move(cb);
}

void TxnManager::SetPostAbortCallback(PostAbortCallback cb) {
  std::lock_guard<std::mutex> lock(post_abort_cb_->mu);
  post_abort_cb_->cb = std::move(cb);
}

size_t TxnManager::PendingCommitQueueSizeForTest() const {
  std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
  return commit_queue_.size();
}

}  // namespace rocksql
