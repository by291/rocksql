// =============================================================================
// txn/txn_manager.cpp — MVCC Transaction, Manager & Atomic Commit Protocol
// =============================================================================

#include "txn/txn_manager.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/write_batch.h>

#include "catalog/catalog.hpp"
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
//   Every `TxnManager::Begin()` acquires `mu`, loads `global_ts_`, inserts
//   `(txn_id, read_ts)` into `active_read_ts`, and updates `latest_global_ts`.
//   Every watermark publication (`PublishWatermarkLocked()`) runs under the
//   exact same `mu` using `min(latest_global_ts, active_read_ts...)` where
//   `latest_global_ts <= global_ts_` by invariant:
//     1. Any active reader that entered `mu` before `PublishWatermarkLocked()`
//        is already present in `active_read_ts`, so `live_safe_gc_ts <= read_ts`.
//     2. Any future `Begin()` entering `mu` after `PublishWatermarkLocked()`
//        releases `mu` observes `global_ts_ >= latest_global_ts >=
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

}  // namespace

// =============================================================================
// Transaction
// =============================================================================

Transaction::Transaction(uint64_t txn_id, uint64_t read_ts,
                         IsolationLevel isolation_level, AccessMode access_mode,
                         bool deferrable, uint32_t session_pid,
                         RocksEngine* engine,
                         std::shared_ptr<detail::ActiveTxnRegistry> registry,
                         std::shared_ptr<LockManager> lock_manager,
                         std::shared_ptr<SsiManager> ssi_manager)
    : txn_id_(txn_id),
      read_ts_(read_ts),
      isolation_level_(isolation_level),
      access_mode_(access_mode),
      deferrable_(deferrable),
      session_pid_(session_pid),
      engine_(engine),
      registry_(std::move(registry)),
      lock_manager_(std::move(lock_manager)),
      ssi_manager_(std::move(ssi_manager)) {}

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

void Transaction::BufferPut(std::string logical_key, std::string encoded_value,
                            WriteIntent intent) {
  // Defense-in-depth: Session enforces SQLSTATE 25006 before planning/executing
  // writes, so reaching BufferPut in READ_ONLY mode indicates a missed guard.
  assert(!is_read_only() && "Transaction::BufferPut called on READ_ONLY txn");
  if (is_read_only()) {
    return;
  }

  write_buffer_.BufferPut(std::move(logical_key), std::move(encoded_value),
                          intent);
}

void Transaction::BufferDelete(std::string logical_key) {
  // Defense-in-depth: mirror BufferPut's READ_ONLY invariant check.
  assert(!is_read_only() &&
         "Transaction::BufferDelete called on READ_ONLY txn");
  if (is_read_only()) {
    return;
  }

  write_buffer_.BufferDelete(std::move(logical_key));
}

void Transaction::CommitStatement() {
  write_buffer_.CommitStatement(read_ts_, isolation_level_);
  if (lock_manager_) {
    lock_manager_->CommitStatement(txn_id_);
  }
}

void Transaction::RollbackStatement() {
  write_buffer_.RollbackStatement();
  if (lock_manager_) {
    lock_manager_->RollbackStatement(txn_id_);
  }
  // SIRead predicate locks in `ssi_manager_` are intentionally NOT released on
  // statement rollback per PostgreSQL SSI semantics.
}

bool Transaction::HasPendingStatementWrite(std::string_view logical_key) const {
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

  // Seek to `(logical_key || ~UINT64_MAX)` so RocksDB lands directly on the
  // newest committed MVCC version (live row or tombstone) regardless of
  // `read_ts_`. Keep `upper_bound` alive past `db_iter` destruction.
  const std::string seek_key =
      KeyCodec::EncodeMvccKey(logical_key, std::numeric_limits<uint64_t>::max());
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

  if (decoded_lk != logical_key) {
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

bool Transaction::HasLocalWrite(std::string_view logical_key) const {
  return write_buffer_.FindCommitted(logical_key) != nullptr;
}

void Transaction::RecordReadCommittedConflictTs(std::string_view logical_key,
                                                uint64_t conflict_ts) {
  write_buffer_.RecordReadCommittedConflictTs(logical_key, conflict_ts);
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

  // 1. Check `write_buffer_`'s committed-statement map first (Read-Your-Own-
  // Writes). `stmt_write_set_` is intentionally excluded so a running DML
  // statement observes a stable pre-statement snapshot.
  if (const WriteEntry* entry = write_buffer_.FindCommitted(logical_key);
      entry != nullptr) {
    if (entry->is_delete) {
      return std::optional<std::string>{std::nullopt};
    }
    return std::optional<std::string>{entry->value};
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
// TxnManager
// =============================================================================

TxnManager::TxnManager(RocksEngine* engine, bool sync_wal)
    : engine_(engine),
      sync_wal_(sync_wal),
      registry_(std::make_shared<detail::ActiveTxnRegistry>()),
      lock_manager_(std::make_shared<LockManager>()),
      ssi_manager_(std::make_shared<SsiManager>()) {
  if (engine_ == nullptr) {
    init_status_ = Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager initialized with null RocksEngine");
    assert(false && "TxnManager requires non-null RocksEngine");
    return;
  }

  // Recover the monotonic commit timestamp oracle from `cf_meta`. On a fresh
  // database the key is absent and `global_ts_` starts at 0 so the first
  // read-write commit receives `commit_ts = 1`.
  auto meta = engine_->GetMeta(kLastCommitTsMetaKey);
  if (!meta.ok()) {
    init_status_ = meta.status();
    return;
  }

  if (meta.value().has_value()) {
    if (meta.value()->size() != sizeof(uint64_t)) {
      init_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager recovery failed: invalid meta:last_commit_ts length");
      return;
    }
    global_ts_.store(DecodeUint64BE(*meta.value()), std::memory_order_release);
  }

  // Publish the recovered timestamp (0 on a fresh DB) into `GcState` so
  // background compactions transition from the safe boot value (0) to the
  // true recovered watermark as soon as initialization succeeds.
  registry_->Initialize(global_ts_.load(std::memory_order_relaxed),
                        engine_->gc_state());
}

std::unique_ptr<Transaction> TxnManager::Begin(IsolationLevel iso,
                                               AccessMode mode,
                                               bool deferrable,
                                               uint32_t session_pid) {
  const uint64_t txn_id = next_txn_id_.fetch_add(1, std::memory_order_relaxed);

  // Pin `read_ts` and publish the active entry atomically under `registry_->mu`.
  // For `SERIALIZABLE`, run sampling inside `RegisterTxnWithSnapshot` so
  // `SsiManager::State::mu -> ActiveTxnRegistry::mu` serializes snapshot
  // selection against `FinalizeCommit`'s `global_ts_` store (eliminating any
  // Begin/Commit retention race). Non-SERIALIZABLE levels skip SsiManager.
  uint64_t read_ts = 0;
  if (iso == IsolationLevel::SERIALIZABLE && ssi_manager_) {
    ssi_manager_->RegisterTxnWithSnapshot(
        txn_id, session_pid, mode == AccessMode::READ_ONLY, deferrable,
        [&]() -> uint64_t {
          std::lock_guard<std::mutex> lock(registry_->mu);
          read_ts = global_ts_.load(std::memory_order_acquire);
          registry_->active_read_ts.emplace(txn_id, read_ts);
          registry_->latest_global_ts =
              std::max(registry_->latest_global_ts, read_ts);
          return read_ts;
        });
  } else {
    std::lock_guard<std::mutex> lock(registry_->mu);
    read_ts = global_ts_.load(std::memory_order_acquire);
    registry_->active_read_ts.emplace(txn_id, read_ts);
    // Keep `latest_global_ts` monotonically synced with the observed
    // `global_ts_` under `mu`. Adding a reader at `global_ts_` cannot overshoot
    // `live_safe_gc_ts` because `read_ts >= latest_global_ts >= live_safe_gc_ts`
    // holds by invariant, and keeping `latest_global_ts` fresh prevents stale
    // fallback if a concurrent commit already published `global_ts_`.
    registry_->latest_global_ts =
        std::max(registry_->latest_global_ts, read_ts);
  }

  return std::unique_ptr<Transaction>(
      new Transaction(txn_id, read_ts, iso, mode, deferrable, session_pid,
                      engine_, registry_, lock_manager_, ssi_manager_));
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
    const uint64_t refreshed_ts = global_ts_.load(std::memory_order_acquire);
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
        const uint64_t sampled = global_ts_.load(std::memory_order_acquire);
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
  const uint64_t new_read_ts = global_ts_.load(std::memory_order_acquire);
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

  // Extract any transactional DDL commit plan STRICTLY BEFORE acquiring
  // `commit_mutex_` so the global lock hierarchy (`schema_lock_ -> cache_mu_
  // -> commit_mutex_`) is never inverted.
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

  // Filter skipping buffered writes belonging to tables or secondary indexes
  // that were dropped (or rolled back via savepoint) in the same transaction
  // so `Commit()` never validates stale entries or emits `Put` after
  // `DeleteRange`.
  auto is_key_dropped = [&](std::string_view lk) -> bool {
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
  };

  auto run_read_only_fast_path = [&]() -> Status {
    if (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
        !txn->safe_snapshot_exempt_ && ssi_manager_) {
      if (Status ssi_st = ssi_manager_->OnReadOnlyCommit(
              txn->txn_id_, global_ts_.load(std::memory_order_acquire));
          !ssi_st.ok()) {
        return ssi_st;
      }
    }

    if (has_overlay) {
      catalog->ApplyTxnOverlayCommit(txn->txn_id_);
    }
    txn->state_ = Transaction::State::COMMITTED;
    if (lock_manager_) {
      lock_manager_->ReleaseAll(txn->txn_id_);
    }
    registry_->Unregister(txn->txn_id_);
    return Status::Ok();
  };

  // Read-only / net-empty fast path: skip commit lock, timestamp increment,
  // and WAL write when neither buffered `cf_data` writes nor durable DDL
  // mutations exist, while checking SSI read-only Pattern B anomalies BEFORE
  // clearing any no-op overlay.
  if (txn->write_buffer_.Empty() && (!has_overlay || !plan.has_ddl_changes)) {
    return run_read_only_fast_path();
  }

  std::unique_lock<std::mutex> commit_lock(commit_mutex_);

  // Step 1: Validate every surviving written logical key against the latest
  // committed version in RocksDB `cf_data`.
  bool has_surviving_data_writes = false;
  {
    auto iter = engine_->NewDataIterator();
    if (!iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "TxnManager::Commit failed to allocate conflict-check iterator");
    }

    Status validation_status = Status::Ok();
    txn->write_buffer_.ForEachCommittedWrite(
        [&](std::string_view logical_key, const WriteEntry& entry) -> bool {
          if (is_key_dropped(logical_key)) {
            return true;
          }
          has_surviving_data_writes = true;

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

          if (!iter->Valid()) {
            return true;
          }

          const rocksdb::Slice raw_slice = iter->key();
          const std::string_view raw_key(raw_slice.data(), raw_slice.size());
          std::string_view lk;
          uint64_t latest_ts = 0;
          if (!KeyCodec::DecodeMvccKey(raw_key, &lk, &latest_ts)) {
            validation_status = Status::Error(
                SqlState::INTERNAL_ERROR,
                "TxnManager::Commit encountered malformed MVCC key");
            return false;
          }

          if (lk != logical_key) {
            return true;
          }

          if (!entry.is_delete && entry.intent == WriteIntent::INSERT) {
            // Concurrent INSERTs enforce uniqueness before timestamp checks so
            // PostgreSQL clients observe SQLSTATE 23505 (unique_violation).
            const rocksdb::Slice val_slice = iter->value();
            if (!RowCodec::IsTombstone(
                    std::string_view(val_slice.data(), val_slice.size()))) {
              validation_status = Status::Error(
                  SqlState::UNIQUE_VIOLATION,
                  "duplicate key value violates unique constraint");
              return false;
            }
          } else {
            uint64_t conflict_ts = txn->read_ts_;
            if (txn->isolation_level_ == IsolationLevel::READ_COMMITTED) {
              if (const std::optional<uint64_t> recorded_ts =
                      txn->write_buffer_.LookupWriteConflictTs(logical_key);
                  recorded_ts.has_value()) {
                conflict_ts = *recorded_ts;
              }
            }
            if (latest_ts > conflict_ts) {
              // First-Committer-Wins: another transaction committed a newer
              // version after our snapshot began (SQLSTATE 40001).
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
  }

  // If every buffered write belonged to objects dropped (or rolled back) in the
  // same transaction AND no net DDL mutations survive, unlock `commit_mutex_`
  // and complete via the zero-WAL read-only fast path.
  const bool has_ddl_changes = (has_overlay && plan.has_ddl_changes);
  if (!has_surviving_data_writes && !has_ddl_changes) {
    commit_lock.unlock();
    return run_read_only_fast_path();
  }

  // Step 1.5: Assign candidate `commit_ts` and perform pure SSI validation
  // strictly BEFORE writing RocksDB (covering ALL durable commits, including
  // pure-metadata `SERIALIZABLE` DDL with zero `cf_data` writes).
  const bool bump_global_ts =
      has_surviving_data_writes ||
      (txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
       has_ddl_changes);
  const uint64_t current_ts = global_ts_.load(std::memory_order_relaxed);
  if (bump_global_ts && current_ts == std::numeric_limits<uint64_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::Commit exhausted uint64_t commit timestamps");
  }
  const uint64_t commit_ts = current_ts + 1;

  const bool track_ssi =
      txn->isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !txn->safe_snapshot_exempt_ && ssi_manager_ != nullptr;
  std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table;
  SsiPreparedCommit ssi_prepared;
  if (track_ssi) {
    txn->write_buffer_.ForEachCommittedWrite(
        [&](std::string_view logical_key, const WriteEntry& entry) -> bool {
          (void)entry;
          if (is_key_dropped(logical_key)) {
            return true;
          }
          const uint32_t table_id = SsiManager::DecodeKeyTableId(logical_key);
          written_keys_by_table[table_id].emplace_back(logical_key);
          return true;
        });

    if (Status ssi_st = ssi_manager_->ValidateCommit(
            txn->txn_id_, commit_ts, written_keys_by_table, &ssi_prepared,
            plan.dropped_committed_table_ids);
        !ssi_st.ok()) {
      return ssi_st;
    }
  }

  // Step 2: Assemble ONE single atomic WAL `WriteBatch` across both CFs:
  //   2a. `cf_data` `DeleteRange`s for pre-existing dropped tables/indexes.
  //   2b. Surviving `cf_data` MVCC puts/tombstones (never after `DeleteRange`).
  //   2c. `cf_meta` deletes (`table:<id>`, `stats:<id>`, `seq:rowid:<id>`) and
  //       puts (`table:<id>`, `seq:rowid:<id>`, `seq:next_*_id`).
  //   2d. `cf_meta["meta:last_commit_ts"]` when `bump_global_ts` is true.
  const std::string fallback_tombstone = RowCodec::EncodeTombstone();

  rocksdb::WriteBatch batch;
  if (has_overlay) {
    for (const auto& [range_start, range_end] : plan.data_delete_ranges) {
      batch.DeleteRange(engine_->cf_data(), range_start, range_end);
    }
  }

  txn->write_buffer_.ForEachCommittedWrite(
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

  if (has_overlay) {
    for (const std::string& meta_del_key : plan.meta_deletes) {
      batch.Delete(engine_->cf_meta(), meta_del_key);
    }
    for (const auto& [meta_key, meta_val] : plan.meta_puts) {
      batch.Put(engine_->cf_meta(), meta_key, meta_val);
    }
  }

  if (bump_global_ts) {
    batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey,
              EncodeUint64BE(commit_ts));
  }

  // Step 3: Commit to RocksDB BEFORE publishing `global_ts_` so concurrent
  // `Begin()` calls reading `read_ts = commit_ts` never race ahead of the write.
  Status write_status = engine_->WriteBatch(&batch, sync_wal_);
  if (!write_status.ok()) {
    if (track_ssi) {
      // Clear `committing` immediately so concurrent read-only commits or
      // deferrable waiters do not observe stale in-flight commit state.
      ssi_manager_->OnAbort(txn->txn_id_);
    }
    return write_status;
  }

  // Step 4: Strict publish-before-unlock invariant:
  //   1. `WriteBatch` MUST be durable in RocksDB.
  //   2. `global_ts_` MUST be published BEFORE `SsiManager::FinalizeCommit()`.
  //   3. `FinalizeCommit()` transitions the `SsiTxn` to `COMMITTED`, prunes
  //      obsolete records, and notifies `READ ONLY DEFERRABLE` waiters.
  //   4. Unlock `commit_mutex_` strictly BEFORE calling
  //      `ApplyTxnOverlayCommit()` so `Catalog::cache_mu_` is NEVER acquired
  //      while holding `commit_mutex_` (`Session` still holds exclusive
  //      `schema_lock_` so no reader can inspect `Catalog` in between).
  //   5. `LockManager::ReleaseAll()` runs strictly last so woken row-lock
  //      waiters observe `commit_ts` in RocksDB, `global_ts_`, AND `SsiManager`.
  if (bump_global_ts) {
    global_ts_.store(commit_ts, std::memory_order_release);
  }
  if (track_ssi) {
    ssi_manager_->FinalizeCommit(txn->txn_id_, commit_ts,
                                 std::move(written_keys_by_table), ssi_prepared,
                                 plan.dropped_committed_table_ids);
  }
  commit_lock.unlock();

  if (has_overlay) {
    catalog->ApplyTxnOverlayCommit(txn->txn_id_);
  }
  txn->state_ = Transaction::State::COMMITTED;
  if (lock_manager_) {
    lock_manager_->ReleaseAll(txn->txn_id_);
  }
  // Atomically advance `latest_global_ts` (if bumped), drop `txn_id_`, and
  // publish the updated `live_safe_gc_ts` watermark under `registry_->mu`.
  if (bump_global_ts) {
    registry_->OnCommit(txn->txn_id_, commit_ts);
  } else {
    registry_->Unregister(txn->txn_id_);
  }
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

  std::lock_guard<std::mutex> lock(commit_mutex_);

  const uint64_t current_ts = global_ts_.load(std::memory_order_relaxed);
  if (current_ts == std::numeric_limits<uint64_t>::max()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnManager::CommitExternalBatch exhausted uint64_t commit timestamps");
  }
  const uint64_t commit_ts = current_ts + 1;

  rocksdb::WriteBatch batch;
  if (Status st = populate(commit_ts, &batch); !st.ok()) {
    // Return callback failures (e.g., validation/write build errors) cleanly
    // without touching RocksDB or publishing `commit_ts`.
    return st;
  }

  batch.Put(engine_->cf_meta(), kLastCommitTsMetaKey,
            EncodeUint64BE(commit_ts));

  // Persist all cf_data/cf_meta mutations together with `meta:last_commit_ts`
  // BEFORE publishing `global_ts_` so concurrent snapshots never race ahead of
  // uncommitted or failed writes.
  Status write_status = engine_->WriteBatch(&batch, sync_wal_);
  if (!write_status.ok()) {
    return write_status;
  }

  global_ts_.store(commit_ts, std::memory_order_release);
  // External batches (e.g., DDL index backfill) advance `global_ts_` without an
  // active `Transaction`, so publish the new watermark explicitly.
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
  uint64_t oldest = global_ts_.load(std::memory_order_acquire);
  for (const auto& [txn_id, read_ts] : registry_->active_read_ts) {
    (void)txn_id;
    oldest = std::min(oldest, read_ts);
  }
  return oldest;
}

}  // namespace rocksql
