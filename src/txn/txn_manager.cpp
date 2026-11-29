// =============================================================================
// txn/txn_manager.cpp — MVCC Transaction, Manager & Atomic Commit Protocol
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "catalog/catalog.hpp"
#include "catalog/catalog_codec.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/mvcc_gc.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace detail {

// Tracks active transactions' `read_ts` values safely across `TxnManager` and
// `Transaction` lifetimes, and continuously publishes `GcState::live_safe_gc_ts`
// under `mu`.
//
// Concurrency Proof (No Overshoot):
//   Every `TxnManager::Begin()` acquires `mu`, loads `watermark_->VisibleTs()`,
//   inserts `(txn_id, read_ts)` into `active_read_ts`, and updates
//   `latest_global_ts`. Every watermark publication (`PublishWatermarkLocked()`)
//   runs under the exact same `mu` using `min(latest_global_ts,
//   active_read_ts...)` where `latest_global_ts <= watermark_->VisibleTs()` by
//   invariant:
//     1. Any active reader that entered `mu` before `PublishWatermarkLocked()`
//        is already present in `active_read_ts`, so `live_safe_gc_ts <= read_ts`.
//     2. Any future `Begin()` entering `mu` after `PublishWatermarkLocked()`
//        releases `mu` observes `VisibleTs() >= latest_global_ts >=
//        live_safe_gc_ts` (mutex unlock->lock happens-before).
//   Consequently, `live_safe_gc_ts` can never overshoot any active or future
//   snapshot, and `ActiveTxnRegistry` holds only `std::shared_ptr<GcState>`
//   (no raw pointer back to `TxnManager`) so `~Transaction()` remains safe
//   regardless of destruction order.
struct ActiveTxnRegistry {
  std::mutex mu;
  std::unordered_map<uint64_t, uint64_t> active_read_ts;
  uint64_t latest_global_ts = 0;
  std::shared_ptr<GcState> gc_state;

  // Computes `min(latest_global_ts, active_read_ts...)` and publishes it to
  // `gc_state->live_safe_gc_ts` with `release` semantics while `mu` is held.
  // Pairs with `acquire` loads in `GcState::EffectiveSafeGcTs()`.
  void PublishWatermarkLocked() noexcept {
    if (!gc_state) {
      return;
    }

    uint64_t oldest = latest_global_ts;
    for (const auto& [txn_id, read_ts] : active_read_ts) {
      (void)txn_id;
      oldest = std::min(oldest, read_ts);
    }

    gc_state->live_safe_gc_ts.store(oldest, std::memory_order_release);
  }

  void Initialize(uint64_t recovered_ts, std::shared_ptr<GcState> state) {
    std::lock_guard<std::mutex> lock(mu);
    gc_state = std::move(state);
    latest_global_ts = recovered_ts;
    PublishWatermarkLocked();
  }

  void Unregister(uint64_t txn_id) {
    std::lock_guard<std::mutex> lock(mu);
    active_read_ts.erase(txn_id);
    PublishWatermarkLocked();
  }

  void OnCommit(uint64_t txn_id, uint64_t commit_ts) {
    std::lock_guard<std::mutex> lock(mu);
    latest_global_ts = std::max(latest_global_ts, commit_ts);
    active_read_ts.erase(txn_id);
    PublishWatermarkLocked();
  }

  void OnExternalCommit(uint64_t commit_ts) {
    std::lock_guard<std::mutex> lock(mu);
    latest_global_ts = std::max(latest_global_ts, commit_ts);
    PublishWatermarkLocked();
  }
};

}  // namespace detail

namespace {

std::string EncodeUint64BE(uint64_t value) {
  std::string out(8, '\0');
  for (size_t i = 0; i < 8; ++i) {
    out[i] = static_cast<char>((value >> ((7u - i) * 8u)) & 0xFFu);
  }
  return out;
}

uint64_t DecodeUint64BE(std::string_view bytes) {
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value = (value << 8u) | static_cast<uint8_t>(bytes[i]);
  }
  return value;
}

// Returns true iff `lk` belongs to a table or secondary index dropped (or rolled
// back via savepoint) in the same DDL transaction, so `Commit()` neither
// validates stale entries nor emits `Put` after `DeleteRange`.
bool IsKeyDroppedByPlan(std::string_view lk, bool has_overlay,
                        const CatalogCommitPlan& plan) {
  if (!has_overlay) {
    return false;
  }

  const uint32_t tid = SsiManager::DecodeKeyTableId(lk);
  if (plan.dropped_table_ids.contains(tid)) {
    return true;
  }

  if (lk.size() >= 9 &&
      static_cast<uint8_t>(lk[0]) == KeyCodec::kIndexPrefix) {
    const uint32_t iid =
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[5])) << 24) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[6])) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(lk[7])) << 8) |
        static_cast<uint32_t>(static_cast<uint8_t>(lk[8]));
    const uint64_t idx_key = (static_cast<uint64_t>(tid) << 32) | iid;
    if (plan.dropped_index_keys.contains(idx_key)) {
      return true;
    }
  }
  return false;
}

}  // namespace

// =============================================================================
// Transaction
// =============================================================================

Transaction::Transaction(uint64_t txn_id, uint64_t read_ts,
                         IsolationLevel isolation_level, AccessMode access_mode,
                         bool deferrable, uint32_t session_pid,
                         RocksEngine* engine,
                         std::shared_ptr<CommitWatermarkTracker> watermark,
                         std::shared_ptr<detail::ActiveTxnRegistry> registry,
                         std::shared_ptr<LockManager> lock_manager,
                         std::shared_ptr<SsiManager> ssi_manager,
                         TxnBufferConfig txn_buffer_config)
    : txn_id_(txn_id),
      read_ts_(read_ts),
      isolation_level_(isolation_level),
      access_mode_(access_mode),
      deferrable_(deferrable),
      session_pid_(session_pid),
      engine_(engine),
      watermark_(std::move(watermark)),
      registry_(std::move(registry)),
      lock_manager_(std::move(lock_manager)),
      ssi_manager_(std::move(ssi_manager)),
      write_buffer_(txn_id, std::move(txn_buffer_config)) {}

Transaction::~Transaction() {
  if (state_ == State::ACTIVE) {
    // Clear SSI tracking BEFORE releasing row locks (mirroring Commit()'s
    // FinalizeCommit -> ReleaseAll ordering) so woken row-lock waiters and
    // DEFERRABLE readers never observe a stale aborting transaction, then
    // unregister from the active-txn registry.
    if (isolation_level_ == IsolationLevel::SERIALIZABLE &&
        !safe_snapshot_exempt_ && ssi_manager_) {
      ssi_manager_->OnAbort(txn_id_);
    }
    if (lock_manager_) {
      lock_manager_->ReleaseAll(txn_id_);
    }
    if (registry_) {
      registry_->Unregister(txn_id_);
    }
  }
}

Status Transaction::BufferPut(std::string logical_key,
                              std::string encoded_value, WriteIntent intent) {
  // Defense-in-depth: Session enforces SQLSTATE 25006 before planning/executing
  // writes, so reaching BufferPut in READ_ONLY mode indicates a missed guard.
  assert(!is_read_only() && "Transaction::BufferPut called on READ_ONLY txn");
  if (is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute BufferPut in a read-only transaction");
  }

  return write_buffer_.BufferPut(std::move(logical_key),
                                 std::move(encoded_value), intent);
}

Status Transaction::BufferDelete(std::string logical_key) {
  // Defense-in-depth: mirror BufferPut's READ_ONLY invariant check.
  assert(!is_read_only() &&
         "Transaction::BufferDelete called on READ_ONLY txn");
  if (is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute BufferDelete in a read-only transaction");
  }

  return write_buffer_.BufferDelete(std::move(logical_key));
}

Status Transaction::CommitStatement() {
  if (Status st = write_buffer_.CommitStatement(read_ts_, isolation_level_);
      !st.ok()) {
    return st;
  }
  if (lock_manager_) {
    lock_manager_->CommitStatement(txn_id_);
  }
  return Status::Ok();
}

void Transaction::RollbackStatement() {
  write_buffer_.RollbackStatement();
  if (lock_manager_) {
    lock_manager_->RollbackStatement(txn_id_);
  }
  // SIRead predicate locks in `ssi_manager_` are intentionally NOT released on
  // statement rollback per PostgreSQL SSI semantics.
}

Result<bool> Transaction::HasPendingStatementWrite(
    std::string_view logical_key) const {
  return write_buffer_.HasPendingStatementWrite(logical_key);
}

void Transaction::Savepoint(std::string name) {
  write_buffer_.Savepoint(std::move(name));
  if (lock_manager_) {
    lock_manager_->Savepoint(txn_id_);
  }
}

Status Transaction::RollbackToSavepoint(std::string_view name) {
  const std::optional<size_t> sp_idx = write_buffer_.FindSavepointIndex(name);
  Status st = write_buffer_.RollbackToSavepoint(name);
  if (!st.ok()) {
    return st;
  }
  if (lock_manager_ && sp_idx.has_value()) {
    lock_manager_->RollbackToSavepoint(txn_id_, *sp_idx);
  }
  // SIRead predicate locks in `ssi_manager_` are intentionally retained across
  // `ROLLBACK TO SAVEPOINT` because the outer transaction already observed the
  // read values.
  return Status::Ok();
}

Status Transaction::ReleaseSavepoint(std::string_view name) {
  const std::optional<size_t> sp_idx = write_buffer_.FindSavepointIndex(name);
  Status st = write_buffer_.ReleaseSavepoint(name);
  if (!st.ok()) {
    return st;
  }
  if (lock_manager_ && sp_idx.has_value()) {
    lock_manager_->ReleaseSavepoint(txn_id_, *sp_idx);
  }
  return Status::Ok();
}

std::optional<size_t> Transaction::FindSavepointIndex(
    std::string_view name) const {
  return write_buffer_.FindSavepointIndex(name);
}

Result<LockAcquireOutcome> Transaction::AcquireRowLock(
    std::string_view logical_key, uint32_t table_id, RowLockMode mode,
    LockWaitPolicy wait_policy, SessionActivity* activity,
    uint64_t lock_timeout_ms) {
  if (state_ != State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::AcquireRowLock called on non-active transaction");
  }
  if (!lock_manager_) {
    return LockAcquireOutcome::ACQUIRED;
  }
  const uint32_t session_pid =
      activity != nullptr ? activity->pid() : session_pid_;
  return lock_manager_->Acquire(txn_id_, session_pid, table_id, logical_key,
                                mode, wait_policy, activity, lock_timeout_ms);
}

void Transaction::ReleaseLastRowLockIfNew(std::string_view logical_key) {
  if (lock_manager_) {
    lock_manager_->RollbackUncommittedLock(txn_id_, logical_key);
  }
}

size_t Transaction::CaptureLockUndoMark() const {
  return lock_manager_ ? lock_manager_->CaptureUndoMark(txn_id_) : 0;
}

void Transaction::RollbackLocksToMark(size_t mark) {
  if (lock_manager_) {
    lock_manager_->RollbackToUndoMark(txn_id_, mark);
  }
}

Result<Transaction::LatestCommittedRow> Transaction::GetLatestCommittedRow(
    std::string_view logical_key) const {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetLatestCommittedRow called with null RocksEngine");
  }

  // Bound the lookup strictly to the contiguous published commit watermark
  // (`watermark_->VisibleTs()`) so EPQ / conflict re-checks observe all
  // durably published versions (whose holders already released row locks after
  // `watermark_->Complete()`), while never peeking at unpublished in-flight
  // writes above `VisibleTs()`.
  const uint64_t visible_ts =
      watermark_ ? watermark_->VisibleTs()
                 : std::numeric_limits<uint64_t>::max();
  const std::string seek_key = KeyCodec::EncodeMvccKey(logical_key, visible_ts);
  const std::string upper_bound = KeyCodec::PrefixUpperBound(logical_key);

  rocksdb::ReadOptions read_opts;
  rocksdb::Slice upper_slice(upper_bound.data(), upper_bound.size());
  if (!upper_bound.empty()) {
    read_opts.iterate_upper_bound = &upper_slice;
  }

  auto db_iter = engine_->NewDataIterator(read_opts);
  if (!db_iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetLatestCommittedRow failed to allocate RocksDB "
        "iterator");
  }

  db_iter->Seek(seek_key);
  if (!db_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetLatestCommittedRow RocksDB seek failed: " +
            db_iter->status().ToString());
  }

  if (!db_iter->Valid()) {
    return LatestCommittedRow{};
  }

  const rocksdb::Slice raw_key_slice = db_iter->key();
  const std::string_view raw_key(raw_key_slice.data(), raw_key_slice.size());
  std::string_view decoded_lk;
  uint64_t commit_ts = 0;
  if (!KeyCodec::DecodeMvccKey(raw_key, &decoded_lk, &commit_ts)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetLatestCommittedRow encountered malformed MVCC key");
  }

  if (decoded_lk != logical_key || commit_ts > visible_ts) {
    return LatestCommittedRow{};
  }

  const rocksdb::Slice val_slice = db_iter->value();
  const std::string_view val_view(val_slice.data(), val_slice.size());

  LatestCommittedRow result;
  result.exists = true;
  result.commit_ts = commit_ts;
  result.is_tombstone = RowCodec::IsTombstone(val_view);
  if (!result.is_tombstone) {
    result.value.assign(val_view.data(), val_view.size());
  }
  return result;
}

Result<bool> Transaction::HasLocalWrite(std::string_view logical_key) const {
  return write_buffer_.HasCommitted(logical_key);
}

Status Transaction::RecordReadCommittedConflictTs(
    std::string_view logical_key, uint64_t conflict_ts) {
  return write_buffer_.RecordReadCommittedConflictTs(logical_key, conflict_ts);
}

Result<std::optional<std::string>> Transaction::Get(
    std::string_view logical_key) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Transaction::Get called with null RocksEngine");
  }

  // Record point SIRead predicate lock BEFORE consulting `write_buffer_` or
  // RocksDB so empty lookups are tracked (phantom skew detection) and doomed /
  // Pattern B conflicts raise SQLSTATE 40001 immediately.
  if (isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    if (Status st = ssi_manager_->OnReadPoint(txn_id_, logical_key); !st.ok()) {
      return st;
    }
  }

  // 1. Check `write_buffer_`'s committed-statement tier first (Read-Your-Own-
  // Writes). The statement tier is intentionally excluded so a running DML
  // statement observes a stable pre-statement snapshot.
  auto local_res = write_buffer_.FindCommitted(logical_key);
  if (!local_res.ok()) {
    return local_res.status();
  }
  if (local_res.value().has_value()) {
    if (local_res.value()->is_delete) {
      return std::optional<std::string>{std::nullopt};
    }
    return std::optional<std::string>{std::move(local_res.value()->value)};
  }

  // 2. Query RocksDB `cf_data` at `(logical_key || ~read_ts_)`. Because MVCC
  // versions for the same logical key are ordered newest-first via `~commit_ts`,
  // seeking to `~read_ts_` lands directly on the newest committed version with
  // `commit_ts <= read_ts_`.
  const std::string seek_key = KeyCodec::EncodeMvccKey(logical_key, read_ts_);
  const std::string upper_bound = KeyCodec::PrefixUpperBound(logical_key);

  rocksdb::ReadOptions read_opts;
  rocksdb::Slice upper_slice(upper_bound.data(), upper_bound.size());
  if (!upper_bound.empty()) {
    read_opts.iterate_upper_bound = &upper_slice;
  }

  auto db_iter = engine_->NewDataIterator(read_opts);
  if (!db_iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Transaction::Get failed to allocate RocksDB iterator");
  }

  db_iter->Seek(seek_key);
  if (!db_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::Get RocksDB seek failed: " + db_iter->status().ToString());
  }

  if (!db_iter->Valid()) {
    return std::optional<std::string>{std::nullopt};
  }

  const rocksdb::Slice raw_key_slice = db_iter->key();
  const std::string_view raw_key(raw_key_slice.data(), raw_key_slice.size());
  std::string_view decoded_lk;
  uint64_t commit_ts = 0;
  if (!KeyCodec::DecodeMvccKey(raw_key, &decoded_lk, &commit_ts)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::Get encountered malformed MVCC key shorter than 8 bytes");
  }

  if (decoded_lk != logical_key || commit_ts > read_ts_) {
    return std::optional<std::string>{std::nullopt};
  }

  const rocksdb::Slice val_slice = db_iter->value();
  const std::string_view val_view(val_slice.data(), val_slice.size());
  if (RowCodec::IsTombstone(val_view)) {
    // Newest visible version is a tombstone: suppress without falling through
    // to any older live version underneath.
    return std::optional<std::string>{std::nullopt};
  }

  return std::optional<std::string>{
      std::string(val_view.data(), val_view.size())};
}

std::unique_ptr<TxnIterator> Transaction::ScanRange(
    std::string_view start_key, std::string_view end_key) const {
  if (engine_ != nullptr &&
      isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    if (Status st = ssi_manager_->OnReadRange(txn_id_, start_key, end_key);
        !st.ok()) {
      return TxnIterator::FromError(std::move(st));
    }
  }

  return std::make_unique<TxnIterator>(
      engine_, write_buffer_.NewCommittedIterator(start_key, end_key), read_ts_,
      start_key, end_key);
}

std::unique_ptr<TxnIterator> Transaction::ScanPrefix(
    std::string_view prefix) const {
  return ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix));
}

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

TxnManager::TxnManager(RocksEngine* engine, bool sync_wal,
                       GroupCommitConfig group_commit_config,
                       TxnBufferConfig txn_buffer_config)
    : engine_(engine),
      sync_wal_(sync_wal),
      group_commit_config_(group_commit_config),
      txn_buffer_config_(std::move(txn_buffer_config)),
      watermark_(std::make_shared<CommitWatermarkTracker>(0)),
      registry_(std::make_shared<detail::ActiveTxnRegistry>()),
      lock_manager_(std::make_shared<LockManager>()),
      ssi_manager_(std::make_shared<SsiManager>()) {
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

  // Recover the monotonic commit watermark from `cf_meta`. On a fresh database
  // the key is absent and `watermark_` starts at 0 so the first read-write
  // commit receives `commit_ts = 1`.
  auto meta = engine_->GetMeta(kLastCommitTsMetaKey);
  if (!meta.ok()) {
    init_status_ = meta.status();
    return;
  }

  uint64_t recovered_ts = 0;
  if (meta.value().has_value()) {
    if (meta.value()->size() != sizeof(uint64_t)) {
      init_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager recovery failed: invalid meta:last_commit_ts length");
      return;
    }
    recovered_ts = DecodeUint64BE(*meta.value());
  }

  watermark_ = std::make_shared<CommitWatermarkTracker>(recovered_ts);

  // Publish the recovered timestamp (0 on a fresh DB) into `GcState` so
  // background compactions transition from the safe boot value (0) to the
  // true recovered watermark as soon as initialization succeeds.
  registry_->Initialize(recovered_ts, engine_->gc_state());
}

std::unique_ptr<Transaction> TxnManager::Begin(
    IsolationLevel iso, AccessMode mode, bool deferrable, uint32_t session_pid,
    std::optional<uint64_t> preallocated_txn_id) {
  const uint64_t txn_id =
      (preallocated_txn_id.has_value() && *preallocated_txn_id != 0)
          ? *preallocated_txn_id
          : next_txn_id_.fetch_add(1, std::memory_order_relaxed);

  // Pin `read_ts` and publish the active entry atomically under `registry_->mu`.
  // For `SERIALIZABLE`, run sampling inside `RegisterTxnWithSnapshot` so
  // `SsiManager::State::mu -> ActiveTxnRegistry::mu` serializes snapshot
  // selection against `FinalizeCommitBatch()` / `watermark_->VisibleTs()`
  // publication (eliminating any Begin/Commit retention race).
  uint64_t read_ts = 0;
  if (iso == IsolationLevel::SERIALIZABLE && ssi_manager_) {
    ssi_manager_->RegisterTxnWithSnapshot(
        txn_id, session_pid, mode == AccessMode::READ_ONLY, deferrable,
        [&]() -> uint64_t {
          std::lock_guard<std::mutex> lock(registry_->mu);
          read_ts = watermark_->VisibleTs();
          registry_->active_read_ts.emplace(txn_id, read_ts);
          registry_->latest_global_ts =
              std::max(registry_->latest_global_ts, read_ts);
          return read_ts;
        });
  } else {
    std::lock_guard<std::mutex> lock(registry_->mu);
    read_ts = watermark_->VisibleTs();
    registry_->active_read_ts.emplace(txn_id, read_ts);
    // Keep `latest_global_ts` monotonically synced with the observed
    // `VisibleTs()` under `mu`. Adding a reader at `VisibleTs()` cannot
    // overshoot `live_safe_gc_ts` because `read_ts >= latest_global_ts >=
    // live_safe_gc_ts` holds by invariant, and keeping `latest_global_ts` fresh
    // prevents stale fallback if a concurrent commit already published a newer
    // watermark.
    registry_->latest_global_ts =
        std::max(registry_->latest_global_ts, read_ts);
  }

  return std::unique_ptr<Transaction>(new Transaction(
      txn_id, read_ts, iso, mode, deferrable, session_pid, engine_, watermark_,
      registry_, lock_manager_, ssi_manager_, txn_buffer_config_));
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

  // Refreshes `txn->read_ts_` and publishes the GC watermark atomically under
  // `registry_->mu`. When invoked from inside `SsiManager::RegisterTxnWithSnapshot`
  // or `UpdateTxnModes`, this maintains `SsiManager::State::mu ->
  // ActiveTxnRegistry::mu`.
  auto refresh_snapshot_fn = [&]() -> uint64_t {
    std::lock_guard<std::mutex> lock(registry_->mu);
    const uint64_t refreshed_ts = watermark_->VisibleTs();
    txn->read_ts_ = refreshed_ts;
    registry_->latest_global_ts =
        std::max(registry_->latest_global_ts, refreshed_ts);
    registry_->active_read_ts[txn->txn_id_] =
        std::min(refreshed_ts, txn->write_buffer_.MinWriteConflictTs());
    registry_->PublishWatermarkLocked();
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
  // `SsiManager::State::mu -> ActiveTxnRegistry::mu`, pinning `S` against
  // MVCC GC across waits and retries.
  Status st = ssi_manager_->AcquireSafeSnapshot(
      txn->txn_id_, activity, [&]() -> uint64_t {
        std::lock_guard<std::mutex> lock(registry_->mu);
        const uint64_t sampled = watermark_->VisibleTs();
        txn->read_ts_ = sampled;
        registry_->latest_global_ts =
            std::max(registry_->latest_global_ts, sampled);
        registry_->active_read_ts[txn->txn_id_] =
            std::min(sampled, txn->write_buffer_.MinWriteConflictTs());
        registry_->PublishWatermarkLocked();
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

  std::lock_guard<std::mutex> lock(registry_->mu);
  const uint64_t new_read_ts = watermark_->VisibleTs();
  txn->read_ts_ = new_read_ts;
  registry_->latest_global_ts =
      std::max(registry_->latest_global_ts, new_read_ts);
  // Pin the GC watermark to `min(new_read_ts, MinWriteConflictTs())` so
  // read-only READ COMMITTED transactions (or ones whose savepoint rollback
  // restored `MinWriteConflictTs()` to `UINT64_MAX`) advance freely while
  // write-bearing ones retain concurrent tombstones for conflict checks.
  registry_->active_read_ts[txn->txn_id_] =
      std::min(new_read_ts, txn->write_buffer_.MinWriteConflictTs());
  registry_->PublishWatermarkLocked();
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
  // `CommitRequest::mu` remain strictly independent leaf mutexes.
  std::unique_lock<std::mutex> req_lock(req->mu);
  req->cv.wait(req_lock, [&]() {
    return req->role != CommitRequest::Role::FOLLOWER;
  });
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

void TxnManager::CompleteCommittedTransaction(Transaction* txn,
                                              uint64_t commit_ts,
                                              bool bumped_ts) {
  txn->write_buffer_.Clear();
  txn->state_ = Transaction::State::COMMITTED;
  // Row locks MUST be released strictly AFTER `watermark_->Complete()` AND
  // `SsiManager::FinalizeCommitBatch()` / `FinalizeCommit()`, guaranteeing that
  // any woken row-lock waiter observes the committed row in RocksDB,
  // `CurrentTimestamp()`, `GetLatestCommittedRow()`, and `SsiManager`.
  if (lock_manager_) {
    lock_manager_->ReleaseAll(txn->txn_id_);
  }
  // Atomically advance `latest_global_ts` (if bumped), drop `txn_id_`, and
  // publish the updated `live_safe_gc_ts` watermark under `registry_->mu`.
  if (bumped_ts) {
    registry_->OnCommit(txn->txn_id_, commit_ts);
  } else {
    registry_->Unregister(txn->txn_id_);
  }
}

Status TxnManager::ExecuteReadOnlyCommitFastPath(Transaction* txn,
                                                 Catalog* catalog,
                                                 bool has_overlay) {
  if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_) {
    if (Status ssi_st = ssi_manager_->OnReadOnlyCommit(
            txn->txn_id_, watermark_->VisibleTs());
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  if (has_overlay) {
    catalog->ApplyTxnOverlayCommit(txn->txn_id_);
  }
  CompleteCommittedTransaction(txn, /*commit_ts=*/0, /*bumped_ts=*/false);
  return Status::Ok();
}

Status TxnManager::ValidateTxnMvccWrites(
    const Transaction& txn, rocksdb::Iterator* iter,
    const InBatchWriteMap* in_batch_writes,
    const std::function<bool(std::string_view)>& skip_key_fn,
    bool* has_surviving_data_writes) {
  if (has_surviving_data_writes != nullptr) {
    *has_surviving_data_writes = false;
  }

  Status validation_status = Status::Ok();
  const Status scan_st = txn.write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry,
          std::optional<uint64_t> recorded_conflict_ts) -> bool {
        if (skip_key_fn && skip_key_fn(logical_key)) {
          return true;
        }
        if (has_surviving_data_writes != nullptr) {
          *has_surviving_data_writes = true;
        }

        bool latest_exists = false;
        bool latest_is_tombstone = false;
        uint64_t latest_ts = 0;

        // Check earlier accepted transactions in the same coalesced batch
        // first so same-batch duplicate INSERTs (23505), conflicting
        // UPDATE/DELETEs (40001), and post-tombstone re-INSERTs resolve
        // accurately without writing uncommitted mutations to RocksDB.
        if (in_batch_writes != nullptr) {
          if (const auto batch_it = in_batch_writes->find(logical_key);
              batch_it != in_batch_writes->end()) {
            latest_exists = true;
            latest_is_tombstone = batch_it->second.is_tombstone;
            latest_ts = batch_it->second.commit_ts;
          }
        }

        if (!latest_exists) {
          const std::string latest_seek = KeyCodec::EncodeMvccKey(
              logical_key, std::numeric_limits<uint64_t>::max());
          iter->Seek(latest_seek);

          if (!iter->status().ok()) {
            validation_status = Status::Error(
                SqlState::INTERNAL_ERROR,
                "TxnManager::Commit conflict check failed: " +
                    iter->status().ToString());
            return false;
          }

          if (iter->Valid()) {
            const rocksdb::Slice raw_slice = iter->key();
            const std::string_view raw_key(raw_slice.data(), raw_slice.size());
            std::string_view lk;
            uint64_t db_ts = 0;
            if (!KeyCodec::DecodeMvccKey(raw_key, &lk, &db_ts)) {
              validation_status = Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "TxnManager::Commit encountered malformed MVCC key");
              return false;
            }
            if (lk == logical_key) {
              latest_exists = true;
              latest_ts = db_ts;
              const rocksdb::Slice val_slice = iter->value();
              latest_is_tombstone = RowCodec::IsTombstone(
                  std::string_view(val_slice.data(), val_slice.size()));
            }
          }
        }

        if (!latest_exists) {
          return true;
        }

        if (!entry.is_delete && entry.intent == WriteIntent::INSERT) {
          // Concurrent INSERTs enforce uniqueness before timestamp checks so
          // PostgreSQL clients observe SQLSTATE 23505 (unique_violation), while
          // an INSERT following a tombstone succeeds at a newer commit_ts.
          if (!latest_is_tombstone) {
            validation_status = Status::Error(
                SqlState::UNIQUE_VIOLATION,
                "duplicate key value violates unique constraint");
            return false;
          }
        } else {
          uint64_t conflict_ts = txn.read_ts_;
          if (txn.isolation_level_ == IsolationLevel::READ_COMMITTED &&
              recorded_conflict_ts.has_value()) {
            conflict_ts = *recorded_conflict_ts;
          }
          if (latest_ts > conflict_ts) {
            // First-Committer-Wins: another transaction (prior or earlier in
            // this batch) committed a newer version after our snapshot began
            // (SQLSTATE 40001).
            validation_status = Status::Error(
                SqlState::SERIALIZATION_FAILURE,
                "could not serialize access due to concurrent update");
            return false;
          }
        }
        return true;
      });

  if (!validation_status.ok()) {
    return validation_status;
  }
  return scan_st;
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
        (void)leader_wait_cv_.wait_until(q_lock, deadline, ready_to_seal);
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

  // Phase 2: Sequential MVCC + same-batch SSI validation across `batch`.
  // Accepted transactions append into `merged_batch` and update the in-batch
  // key overlay (`in_batch_writes`), while rejected transactions (`23505` /
  // `40001`) leave `merged_batch`, `in_batch_writes`, and `SsiManager`
  // untouched so innocent siblings still commit together and consume no wasted
  // timestamps.
  auto iter = engine_->NewDataIterator();
  if (!iter) {
    Status err = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit failed to allocate conflict-check iterator");
    ReleaseOrHandoffLeader();
    for (size_t i = 1; i < batch.size(); ++i) {
      NotifyFollowerLocked(batch[i], err, /*commit_ts=*/0, /*bumped_ts=*/false);
    }
    return err;
  }

  struct AcceptedTxn {
    CommitRequest* req = nullptr;
    uint64_t commit_ts = 0;
    bool track_ssi = false;
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table;
    SsiPreparedCommit ssi_prepared;
  };

  std::vector<AcceptedTxn> accepted_txns;
  accepted_txns.reserve(batch.size());

  // Owned `std::string` keys in `in_batch_writes` never dangle even if a
  // transaction's write buffer spilled; skipped entirely when `batch.size() == 1`.
  const bool track_in_batch = (batch.size() > 1);
  InBatchWriteMap in_batch_writes;
  rocksdb::WriteBatch merged_batch;
  const std::string fallback_tombstone = RowCodec::EncodeTombstone();

  // Only the active Leader ever allocates from `watermark_`, so `base_ts`
  // remains constant throughout this loop and `AllocateBatch(accepted_count)`
  // is guaranteed to return `[base_ts + 1, base_ts + accepted_count]`.
  const uint64_t base_ts = watermark_->AllocatedTs();

  for (CommitRequest* r : batch) {
    Status mvcc_st = ValidateTxnMvccWrites(
        *r->txn, iter.get(), track_in_batch ? &in_batch_writes : nullptr,
        /*skip_key_fn=*/nullptr, /*has_surviving_data_writes=*/nullptr);
    if (!mvcc_st.ok()) {
      r->status = std::move(mvcc_st);
      continue;
    }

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
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table;
    SsiPreparedCommit ssi_prepared;
    if (track_ssi) {
      const Status ssi_scan_st = r->txn->write_buffer_.ForEachCommittedWrite(
          [&](std::string_view logical_key, const WriteEntry& entry) -> bool {
            (void)entry;
            const uint32_t table_id = SsiManager::DecodeKeyTableId(logical_key);
            written_keys_by_table[table_id].emplace_back(logical_key);
            return true;
          });
      if (!ssi_scan_st.ok()) {
        r->status = ssi_scan_st;
        continue;
      }

      if (Status ssi_st = ssi_manager_->ValidateCommit(
              r->txn->txn_id_, candidate_ts, written_keys_by_table,
              &ssi_prepared);
          !ssi_st.ok()) {
        r->status = std::move(ssi_st);
        continue;
      }
    }

    // Transaction accepted into the merged WAL batch. Append its MVCC keys and
    // update `in_batch_writes` (for multi-txn batches) so later transactions
    // in `batch` observe them.
    merged_batch.SetSavePoint();
    const Status emit_st = r->txn->write_buffer_.ForEachCommittedWrite(
        [&](std::string_view logical_key, const WriteEntry& entry) -> bool {
          const std::string mvcc_key =
              KeyCodec::EncodeMvccKey(logical_key, candidate_ts);
          const std::string& payload =
              entry.is_delete
                  ? (entry.value.empty() ? fallback_tombstone : entry.value)
                  : entry.value;
          merged_batch.Put(engine_->cf_data(), mvcc_key, payload);
          if (track_in_batch) {
            in_batch_writes.insert_or_assign(
                std::string(logical_key),
                InBatchKeyState{
                    .commit_ts = candidate_ts,
                    .is_tombstone = entry.is_delete,
                });
          }
          return true;
        });
    if (!emit_st.ok()) {
      (void)merged_batch.RollbackToSavePoint();
      if (track_ssi) {
        ssi_manager_->CancelPendingCommits({r->txn->txn_id_});
      }
      r->status = emit_st;
      continue;
    }
    (void)merged_batch.PopSavePoint();

    r->status = Status::Ok();
    r->commit_ts = candidate_ts;
    r->bumped_ts = true;
    accepted_txns.push_back(AcceptedTxn{
        .req = r,
        .commit_ts = candidate_ts,
        .track_ssi = track_ssi,
        .written_keys_by_table = std::move(written_keys_by_table),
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
  merged_batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey,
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
  //   1. `watermark_->Complete()` publishes `visible_ts_ = max_ts`.
  //   2. `ssi_manager_->FinalizeCommitBatch()` finalizes all accepted
  //      `SERIALIZABLE` txns in ascending `commit_ts` order under one lock.
  //   3. `ReleaseOrHandoffLeader()` immediately promotes the next queued
  //      Leader (allowing the next batch to start draining in parallel).
  //   4. Notify all Followers so they release locks and unregister in parallel.
  //   5. Run the Leader's own post-commit cleanup if `leader_req` succeeded.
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

  if (!leader_req->status.ok()) {
    return leader_req->status;
  }

  CompleteCommittedTransaction(leader_req->txn, leader_req->commit_ts,
                               leader_req->bumped_ts);
  return Status::Ok();
}

Status TxnManager::ExecuteBarrierDdlCommit(Transaction* txn, Catalog* catalog,
                                           bool has_overlay,
                                           const CatalogCommitPlan& plan) {
  auto is_key_dropped = [&](std::string_view lk) -> bool {
    return IsKeyDroppedByPlan(lk, has_overlay, plan);
  };

  // Step 1: Validate every surviving written logical key against RocksDB.
  bool has_surviving_data_writes = false;
  {
    auto iter = engine_->NewDataIterator();
    if (!iter) {
      ReleaseOrHandoffLeader();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit failed to allocate conflict-check iterator");
    }

    Status validation_status = ValidateTxnMvccWrites(
        *txn, iter.get(), /*in_batch_writes=*/nullptr, is_key_dropped,
        &has_surviving_data_writes);
    if (!validation_status.ok()) {
      ReleaseOrHandoffLeader();
      return validation_status;
    }
  }

  // If every buffered write belonged to objects dropped (or rolled back) in the
  // same transaction AND no net DDL mutations survive, release leadership
  // strictly BEFORE calling `ApplyTxnOverlayCommit` via the fast path.
  const bool has_ddl_changes = (has_overlay && plan.has_ddl_changes);
  if (!has_surviving_data_writes && !has_ddl_changes) {
    ReleaseOrHandoffLeader();
    return ExecuteReadOnlyCommitFastPath(txn, catalog, has_overlay);
  }

  // Step 1.5: Assign candidate `commit_ts` and perform pure SSI validation
  // strictly BEFORE writing RocksDB (covering ALL durable commits, including
  // pure-metadata `SERIALIZABLE` DDL with zero `cf_data` writes).
  //
  // Why deferred drops MUST force `bump_global_ts = true`:
  //   Any pre-existing active transaction `T1` holds `T1.read_ts < commit_ts ==
  //   drop_ts`, so `OldestActiveReadTs() < drop_ts` guarantees `ReclaimDeferredDrops`
  //   never emits `DeleteRange(cf_data)` while `T1` is open, even with zero
  //   intervening DML writes. Once `T1` closes, `safe_gc_ts` advances to
  //   `>= drop_ts` and unlocks physical reclamation immediately.
  const bool has_deferred_drops =
      has_overlay && !plan.deferred_drop_ranges.empty();
  const bool bump_global_ts =
      has_surviving_data_writes || has_deferred_drops ||
      (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
       has_ddl_changes);
  const uint64_t current_ts = watermark_->AllocatedTs();
  if (bump_global_ts && current_ts == std::numeric_limits<uint64_t>::max()) {
    ReleaseOrHandoffLeader();
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit exhausted uint64_t commit timestamps");
  }
  const uint64_t commit_ts = current_ts + 1;
  const uint64_t effective_commit_ts = bump_global_ts ? commit_ts : current_ts;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;
  std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table;
  SsiPreparedCommit ssi_prepared;
  if (track_ssi) {
    const Status ssi_scan_st = txn->write_buffer_.ForEachCommittedWrite(
        [&](std::string_view logical_key, const WriteEntry& entry) -> bool {
          (void)entry;
          if (is_key_dropped(logical_key)) {
            return true;
          }
          const uint32_t table_id = SsiManager::DecodeKeyTableId(logical_key);
          written_keys_by_table[table_id].emplace_back(logical_key);
          return true;
        });
    if (!ssi_scan_st.ok()) {
      ReleaseOrHandoffLeader();
      return ssi_scan_st;
    }

    if (Status ssi_st = ssi_manager_->ValidateCommit(
            txn->txn_id_, commit_ts, written_keys_by_table, &ssi_prepared,
            plan.dropped_committed_table_ids);
        !ssi_st.ok()) {
      ReleaseOrHandoffLeader();
      return ssi_st;
    }
  }

  // Step 2: Assemble ONE single atomic WAL `WriteBatch` across both CFs:
  //   2a. Surviving `cf_data` MVCC puts/tombstones (NO `cf_data` `DeleteRange`
  //       is emitted during commit — drops enqueue `cf_meta["gc_drop:<id>"]`).
  //   2b. `cf_meta` deletes, puts, stamped `table:<tid>` entries, and
  //       `cf_meta["gc_drop:<20-digit-id>"]`.
  //   2c. `cf_meta["meta:last_commit_ts"]` when `bump_global_ts` is true.
  const std::string fallback_tombstone = RowCodec::EncodeTombstone();

  rocksdb::WriteBatch batch;
  const Status emit_st = txn->write_buffer_.ForEachCommittedWrite(
      [&](std::string_view logical_key, const WriteEntry& entry) -> bool {
        if (is_key_dropped(logical_key)) {
          return true;
        }
        const std::string mvcc_key =
            KeyCodec::EncodeMvccKey(logical_key, commit_ts);
        const std::string& payload =
            entry.is_delete
                ? (entry.value.empty() ? fallback_tombstone : entry.value)
                : entry.value;
        batch.Put(engine_->cf_data(), mvcc_key, payload);
        return true;
      });
  if (!emit_st.ok()) {
    if (track_ssi) {
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    ReleaseOrHandoffLeader();
    return emit_st;
  }

  std::optional<DeferredDropEntry> committed_drop;
  if (has_overlay) {
    for (const std::string& meta_del_key : plan.meta_deletes) {
      batch.Delete(engine_->cf_meta(), meta_del_key);
    }
    for (const auto& [meta_key, meta_val] : plan.meta_puts) {
      batch.Put(engine_->cf_meta(), meta_key, meta_val);
    }

    for (const std::shared_ptr<const TableCatalogEntry>& tbl_ptr :
         plan.tables_with_created_indexes) {
      auto stamped_json = Catalog::BuildTableMetaJsonWithStampedIndexes(
          *tbl_ptr, plan.created_index_keys, effective_commit_ts);
      if (!stamped_json.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        ReleaseOrHandoffLeader();
        return stamped_json.status();
      }
      batch.Put(engine_->cf_meta(),
                std::string(Catalog::kTableKeyPrefix) +
                    std::to_string(tbl_ptr->table_id),
                stamped_json.value());
    }

    if (has_deferred_drops) {
      const uint64_t drop_id = catalog->AllocateDeferredDropId();
      DeferredDropEntry drop_entry{drop_id, effective_commit_ts,
                                   plan.deferred_drop_ranges};
      auto drop_json = catalog_detail::SerializeDeferredDropJson(drop_entry);
      if (!drop_json.ok()) {
        if (track_ssi) {
          ssi_manager_->OnAbort(txn->txn_id_);
        }
        ReleaseOrHandoffLeader();
        return drop_json.status();
      }
      batch.Put(engine_->cf_meta(), Catalog::GcDropMetaKey(drop_id),
                drop_json.value());
      committed_drop = std::move(drop_entry);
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
    batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey,
              EncodeUint64BE(commit_ts));
  }

  // Step 3: Persist to RocksDB BEFORE advancing `watermark_->VisibleTs()`.
  // When persisting `seq:next_table_id` / `seq:next_index_id`, serialize
  // `(ComputeMonotonicNext*IdToPersist + batch.Put + WriteBatch)` under
  // `Catalog::meta_seq_persist_mu_` so concurrent out-of-order commits or
  // `Catalog::CreateTable` calls never regress persisted sequence high-water
  // marks on disk.
  Status write_status = InvokeBeforeWriteBatchHook(/*batch_txn_count=*/1);
  if (write_status.ok()) {
    if (has_overlay && catalog != nullptr &&
        (plan.min_next_table_id > 0 || plan.min_next_index_id > 0)) {
      auto persist_lock = catalog->AcquireMetaSeqPersistLock();
      if (plan.min_next_table_id > 0) {
        const uint32_t next_tid =
            catalog->ComputeMonotonicNextTableIdToPersist(
                plan.min_next_table_id);
        batch.Put(engine_->cf_meta(), Catalog::kNextTableIdKey,
                  std::to_string(next_tid));
      }
      if (plan.min_next_index_id > 0) {
        const uint32_t next_iid =
            catalog->ComputeMonotonicNextIndexIdToPersist(
                plan.min_next_index_id);
        batch.Put(engine_->cf_meta(), Catalog::kNextIndexIdKey,
                  std::to_string(next_iid));
      }
      write_status = engine_->WriteBatch(&batch, sync_wal_);
    } else {
      write_status = engine_->WriteBatch(&batch, sync_wal_);
    }
  }
  if (!write_status.ok()) {
    if (track_ssi) {
      // Clear `committing` immediately so concurrent read-only commits or
      // deferrable waiters do not observe stale in-flight commit state.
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
  //   1. `watermark_->Complete()` BEFORE `SsiManager::FinalizeCommit()`.
  //   2. `ReleaseOrHandoffLeader()` strictly BEFORE
  //      `catalog->ApplyTxnOverlayCommit()` so `Catalog::cache_mu_` is NEVER
  //      acquired while holding the active Leader role.
  //   3. `LockManager::ReleaseAll()` strictly last inside
  //      `CompleteCommittedTransaction()`.
  if (bump_global_ts) {
    watermark_->Complete(commit_ts, 1);
  }
  if (track_ssi) {
    ssi_manager_->FinalizeCommit(txn->txn_id_, commit_ts,
                                 std::move(written_keys_by_table), ssi_prepared,
                                 plan.dropped_committed_table_ids);
  }

  stat_total_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_barrier_batches_.fetch_add(1, std::memory_order_relaxed);
  stat_committed_txns_.fetch_add(1, std::memory_order_relaxed);
  UpdateMaxBatchSizeStat(1);

  ReleaseOrHandoffLeader();

  if (has_overlay) {
    catalog->ApplyTxnOverlayCommit(txn->txn_id_, effective_commit_ts,
                                   std::move(committed_drop));
  }
  CompleteCommittedTransaction(txn, commit_ts, bump_global_ts);
  return Status::Ok();
}

Status TxnManager::Commit(Transaction* txn, Catalog* catalog) {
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
  // commit pipeline so the global lock hierarchy (`Catalog::schema_lock_ ->
  // Catalog::cache_mu_ -> [Active Leader Role]`) is never inverted.
  const bool has_overlay =
      (catalog != nullptr && catalog->HasActiveTxnOverlay(txn->txn_id_));
  CatalogCommitPlan plan;
  if (has_overlay) {
    if (txn->is_read_only()) {
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute COMMIT with DDL changes in a read-only transaction");
    }
    auto plan_res = catalog->PrepareTxnOverlayCommit(txn->txn_id_);
    if (!plan_res.ok()) {
      return plan_res.status();
    }
    plan = std::move(plan_res).value();
  }

  // Read-only / net-empty fast path: skip commit pipeline, timestamp
  // increment, and WAL write when neither buffered `cf_data` writes nor
  // durable DDL mutations exist, while checking SSI read-only Pattern B
  // anomalies BEFORE clearing any no-op overlay.
  if (txn->write_buffer_.Empty() && (!has_overlay || !plan.has_ddl_changes)) {
    return ExecuteReadOnlyCommitFastPath(txn, catalog, has_overlay);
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
    return ExecuteBarrierDdlCommit(txn, catalog, has_overlay, plan);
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

  CompleteCommittedTransaction(txn, req.commit_ts, req.bumped_ts);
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
  // `Catalog::schema_lock_ -> Catalog::cache_mu_ -> [Active Leader Role]`.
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

  batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey,
            EncodeUint64BE(commit_ts));

  // Persist all cf_data/cf_meta mutations together with `meta:last_commit_ts`
  // BEFORE calling `watermark_->Complete()` so concurrent snapshots never race
  // ahead of uncommitted or failed writes.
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

  // External batches (e.g., DDL index backfill) advance `VisibleTs()` without
  // an active `Transaction`, so publish the new GC watermark explicitly.
  registry_->OnExternalCommit(commit_ts);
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
  std::lock_guard<std::mutex> lock(registry_->mu);
  return registry_->active_read_ts.size();
}

uint64_t TxnManager::OldestActiveReadTs() const {
  std::lock_guard<std::mutex> lock(registry_->mu);
  uint64_t oldest = watermark_->VisibleTs();
  for (const auto& [txn_id, read_ts] : registry_->active_read_ts) {
    (void)txn_id;
    oldest = std::min(oldest, read_ts);
  }
  return oldest;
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

size_t TxnManager::PendingCommitQueueSizeForTest() const {
  std::lock_guard<std::mutex> q_lock(commit_queue_mu_);
  return commit_queue_.size();
}

}  // namespace rocksql
