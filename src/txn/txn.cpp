// =============================================================================
// txn/txn.cpp — MVCC Transaction Handle & Write-Buffer / Savepoint Facade
// =============================================================================

#include "txn/txn.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <rocksdb/iterator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>

#include "common/session_activity.hpp"
#include "common/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/active_txn_registry.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {

Transaction::Transaction(
    uint64_t txn_id, uint64_t read_ts, IsolationLevel isolation_level,
    AccessMode access_mode, bool deferrable, uint32_t session_pid,
    RocksEngine* engine, std::shared_ptr<CommitWatermarkTracker> watermark,
    std::shared_ptr<detail::ActiveTxnRegistry> registry,
    std::shared_ptr<LockManager> lock_manager,
    std::shared_ptr<SsiManager> ssi_manager,
    std::shared_ptr<TableWriteTsTracker> table_write_ts_tracker,
    TxnBufferConfig txn_buffer_config,
    std::shared_ptr<TxnWriteMemoryCounter> write_mem_counter)
    : txn_id_(txn_id),
      read_ts_(read_ts),
      start_pg_usecs_(datetime_utils::CurrentUtcPgUsecs()),
      isolation_level_(isolation_level),
      access_mode_(access_mode),
      deferrable_(deferrable),
      session_pid_(session_pid),
      engine_(engine),
      watermark_(std::move(watermark)),
      registry_(std::move(registry)),
      lock_manager_(std::move(lock_manager)),
      ssi_manager_(std::move(ssi_manager)),
      table_write_ts_tracker_(std::move(table_write_ts_tracker)),
      write_buffer_(txn_id, std::move(txn_buffer_config),
                    std::move(write_mem_counter)) {}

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

StorageAccess* Transaction::storage_access() const noexcept { return engine_; }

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

  // Use `NewPointDataIterator()` (`prefix_same_as_start = true`, no
  // cross-prefix `iterate_upper_bound`) to leverage `cf_data`'s MVCC logical-
  // key Prefix Bloom Filter while verifying `decoded_lk == logical_key`.
  auto db_iter = engine_->NewPointDataIterator();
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

  // 2. Query RocksDB `cf_data` at `(logical_key || ~read_ts_)` via
  // `NewPointDataIterator()` (`prefix_same_as_start = true`, prefix Bloom
  // enabled, no cross-prefix `iterate_upper_bound`). Because MVCC versions for
  // the same logical key are ordered newest-first via `~commit_ts`, seeking to
  // `~read_ts_` lands directly on the newest committed version with
  // `commit_ts <= read_ts_`.
  const std::string seek_key = KeyCodec::EncodeMvccKey(logical_key, read_ts_);

  auto db_iter = engine_->NewPointDataIterator();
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

Result<std::vector<std::optional<std::string>>> Transaction::MultiGet(
    std::span<const std::string_view> logical_keys) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Transaction::MultiGet called with null RocksEngine");
  }

  std::vector<std::optional<std::string>> results(logical_keys.size());
  if (logical_keys.empty()) {
    return results;
  }

  struct PendingLookup {
    std::string_view key;
    size_t orig_idx = 0;
  };

  std::vector<PendingLookup> pending;
  pending.reserve(logical_keys.size());

  const bool track_ssi = (isolation_level_ == IsolationLevel::SERIALIZABLE &&
                          !safe_snapshot_exempt_ && ssi_manager_ != nullptr);

  // 1. Batch-record point SIRead predicate locks in a single `SsiManager`
  //    round-trip (`OnReadPoints`), then resolve Read-Your-Own-Writes
  //    (committed-statement tier only, preserving pre-statement snapshot
  //    isolation identically to `Transaction::Get`).
  if (track_ssi) {
    if (Status st = ssi_manager_->OnReadPoints(txn_id_, logical_keys);
        !st.ok()) {
      return st;
    }
  }

  for (size_t i = 0; i < logical_keys.size(); ++i) {
    const std::string_view lk = logical_keys[i];

    auto local_res = write_buffer_.FindCommitted(lk);
    if (!local_res.ok()) {
      return local_res.status();
    }
    if (local_res.value().has_value()) {
      if (!local_res.value()->is_delete) {
        results[i] = std::move(local_res.value()->value);
      }
      continue;
    }

    pending.push_back(PendingLookup{lk, i});
  }

  if (pending.empty()) {
    return results;
  }

  // 2. Sort RocksDB-bound keys ascending so duplicate keys coalesce into a
  //    single seek and adjacent keys inside the same SST data block hit
  //    RocksDB's same-block forward-seek fast path.
  std::sort(pending.begin(), pending.end(),
            [](const PendingLookup& a, const PendingLookup& b) {
              if (a.key != b.key) {
                return a.key < b.key;
              }
              return a.orig_idx < b.orig_idx;
            });

  // 3. Execute all unique sorted MVCC point seeks through ONE shared
  //    `NewPointDataIterator()` (1 `SuperVersion` acquisition + Prefix Bloom
  //    SST skipping across the entire batch).
  auto db_iter = engine_->NewPointDataIterator();
  if (!db_iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::MultiGet failed to allocate RocksDB iterator");
  }

  size_t group_start = 0;
  while (group_start < pending.size()) {
    const std::string_view lk = pending[group_start].key;
    size_t group_end = group_start + 1;
    while (group_end < pending.size() && pending[group_end].key == lk) {
      ++group_end;
    }

    const std::string seek_key = KeyCodec::EncodeMvccKey(lk, read_ts_);
    db_iter->Seek(seek_key);
    if (!db_iter->status().ok()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Transaction::MultiGet RocksDB seek failed: " +
              db_iter->status().ToString());
    }

    std::optional<std::string> resolved;
    if (db_iter->Valid()) {
      const rocksdb::Slice raw_key_slice = db_iter->key();
      const std::string_view raw_key(raw_key_slice.data(),
                                     raw_key_slice.size());
      std::string_view decoded_lk;
      uint64_t commit_ts = 0;
      if (!KeyCodec::DecodeMvccKey(raw_key, &decoded_lk, &commit_ts)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Transaction::MultiGet encountered malformed MVCC key shorter "
            "than 8 bytes");
      }

      if (decoded_lk == lk && commit_ts <= read_ts_) {
        const rocksdb::Slice val_slice = db_iter->value();
        const std::string_view val_view(val_slice.data(), val_slice.size());
        if (!RowCodec::IsTombstone(val_view)) {
          resolved.emplace(val_view.data(), val_view.size());
        }
      }
    }

    if (resolved.has_value()) {
      for (size_t p = group_start; p + 1 < group_end; ++p) {
        results[pending[p].orig_idx] = *resolved;
      }
      results[pending[group_end - 1].orig_idx] = std::move(resolved);
    }

    group_start = group_end;
  }

  return results;
}

Status Transaction::RecordSsiReadRange(std::string_view start_key,
                                       std::string_view end_key) const {
  if (engine_ != nullptr &&
      isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    return ssi_manager_->OnReadRange(txn_id_, start_key, end_key);
  }
  return Status::Ok();
}

std::unique_ptr<TxnIterator> Transaction::ScanRangeNoSsi(
    std::string_view start_key, std::string_view end_key, ScanDirection dir,
    ScanReadOptions read_opts) const {
  return std::make_unique<TxnIterator>(
      engine_, write_buffer_.NewCommittedIterator(start_key, end_key, dir),
      read_ts_, start_key, end_key, dir, read_opts);
}

std::unique_ptr<TxnIterator> Transaction::ScanRange(
    std::string_view start_key, std::string_view end_key, ScanDirection dir,
    ScanReadOptions read_opts) const {
  // Register the identical half-open `[start_key, end_key)` SIRead range lock
  // regardless of scan direction so SSI conflict detection is direction-invariant.
  if (Status st = RecordSsiReadRange(start_key, end_key); !st.ok()) {
    return TxnIterator::FromError(std::move(st));
  }

  return ScanRangeNoSsi(start_key, end_key, dir, read_opts);
}

std::unique_ptr<TxnIterator> Transaction::ScanPrefix(
    std::string_view prefix, ScanReadOptions read_opts) const {
  return ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix),
                   ScanDirection::FORWARD, read_opts);
}

Result<std::optional<std::string>> Transaction::GetIncludingStatement(
    std::string_view logical_key) const {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetIncludingStatement called with null RocksEngine");
  }

  if (isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    if (Status st = ssi_manager_->OnReadPoint(txn_id_, logical_key); !st.ok()) {
      return st;
    }
  }

  auto local_res = write_buffer_.FindIncludingStatement(logical_key);
  if (!local_res.ok()) {
    return local_res.status();
  }
  if (local_res.value().has_value()) {
    if (local_res.value()->is_delete) {
      return std::optional<std::string>{std::nullopt};
    }
    return std::optional<std::string>{std::move(local_res.value()->value)};
  }

  // Fall back to RocksDB at `read_ts_` (same prefix-Bloom point seek as
  // `Transaction::Get`).
  const std::string seek_key = KeyCodec::EncodeMvccKey(logical_key, read_ts_);

  auto db_iter = engine_->NewPointDataIterator();
  if (!db_iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetIncludingStatement failed to allocate RocksDB iter");
  }

  db_iter->Seek(seek_key);
  if (!db_iter->status().ok()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetIncludingStatement RocksDB seek failed: " +
            db_iter->status().ToString());
  }
  if (!db_iter->Valid()) {
    return std::optional<std::string>{std::nullopt};
  }

  const rocksdb::Slice raw_key_slice = db_iter->key();
  std::string_view decoded_lk;
  uint64_t commit_ts = 0;
  if (!KeyCodec::DecodeMvccKey(
          std::string_view(raw_key_slice.data(), raw_key_slice.size()),
          &decoded_lk, &commit_ts)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetIncludingStatement encountered malformed MVCC key");
  }
  if (decoded_lk != logical_key || commit_ts > read_ts_) {
    return std::optional<std::string>{std::nullopt};
  }

  const rocksdb::Slice val_slice = db_iter->value();
  const std::string_view val_view(val_slice.data(), val_slice.size());
  if (RowCodec::IsTombstone(val_view)) {
    return std::optional<std::string>{std::nullopt};
  }
  return std::optional<std::string>{
      std::string(val_view.data(), val_view.size())};
}

Result<std::vector<Transaction::LatestMergedEntry>>
Transaction::ScanPrefixIncludingLatest(std::string_view prefix) const {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::ScanPrefixIncludingLatest called with null RocksEngine");
  }

  const std::string upper_bound = KeyCodec::PrefixUpperBound(prefix);
  if (isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    if (Status st = ssi_manager_->OnReadRange(txn_id_, prefix, upper_bound);
        !st.ok()) {
      return st;
    }
  }

  auto local_res = write_buffer_.CollectEffectiveRange(prefix, upper_bound);
  if (!local_res.ok()) {
    return local_res.status();
  }
  const auto& local_map = local_res.value();

  const uint64_t visible_ts = (watermark_ != nullptr)
                                  ? watermark_->VisibleTs()
                                  : std::numeric_limits<uint64_t>::max();

  rocksdb::ReadOptions read_opts;
  rocksdb::Slice upper_slice(upper_bound.data(), upper_bound.size());
  if (!upper_bound.empty()) {
    read_opts.iterate_upper_bound = &upper_slice;
  }

  auto db_iter = engine_->NewDataIterator(read_opts);
  if (!db_iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::ScanPrefixIncludingLatest failed to open RocksDB iter");
  }

  // Helper advancing `db_iter` to the newest published version
  // (`commit_ts <= visible_ts`) of the next distinct logical key in
  // `[prefix, upper_bound)`.
  struct DbEntry {
    bool valid = false;
    std::string logical_key;
    std::string value;
    bool is_tombstone = false;
    uint64_t commit_ts = 0;
  };

  auto next_db_key = [&](bool first, const std::string& skip_key)
      -> Result<DbEntry> {
    if (first) {
      db_iter->Seek(prefix);
    } else {
      // Skip all older MVCC versions of `skip_key`.
      while (db_iter->Valid()) {
        const rocksdb::Slice rk = db_iter->key();
        std::string_view lk;
        uint64_t ts = 0;
        if (!KeyCodec::DecodeMvccKey(std::string_view(rk.data(), rk.size()),
                                     &lk, &ts)) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "ScanPrefixIncludingLatest malformed MVCC key");
        }
        if (lk != skip_key) {
          break;
        }
        db_iter->Next();
      }
    }

    while (db_iter->Valid()) {
      const rocksdb::Slice rk = db_iter->key();
      std::string_view lk;
      uint64_t ts = 0;
      if (!KeyCodec::DecodeMvccKey(std::string_view(rk.data(), rk.size()), &lk,
                                   &ts)) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "ScanPrefixIncludingLatest malformed MVCC key");
      }
      if (lk < prefix) {
        db_iter->Next();
        continue;
      }
      if (!upper_bound.empty() && lk >= upper_bound) {
        break;
      }
      if (ts > visible_ts) {
        // Unpublished in-flight commit: skip to older version of same key.
        db_iter->Next();
        continue;
      }

      const rocksdb::Slice vs = db_iter->value();
      const std::string_view vv(vs.data(), vs.size());
      DbEntry out;
      out.valid = true;
      out.logical_key.assign(lk.data(), lk.size());
      out.commit_ts = ts;
      out.is_tombstone = RowCodec::IsTombstone(vv);
      if (!out.is_tombstone) {
        out.value.assign(vv.data(), vv.size());
      }
      return out;
    }

    if (!db_iter->status().ok()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ScanPrefixIncludingLatest RocksDB scan failed: " +
                               db_iter->status().ToString());
    }
    return DbEntry{};
  };

  auto db_res = next_db_key(/*first=*/true, {});
  if (!db_res.ok()) {
    return db_res.status();
  }
  DbEntry cur_db = std::move(db_res).value();

  std::vector<LatestMergedEntry> merged;
  auto local_it = local_map.begin();

  while (local_it != local_map.end() || cur_db.valid) {
    if (local_it != local_map.end() &&
        (!cur_db.valid || local_it->first < cur_db.logical_key)) {
      if (!local_it->second.is_delete) {
        merged.push_back(LatestMergedEntry{local_it->first,
                                           local_it->second.value,
                                           /*from_post_snapshot_commit=*/false,
                                           /*commit_ts=*/0});
      }
      ++local_it;
    } else if (cur_db.valid &&
               (local_it == local_map.end() ||
                cur_db.logical_key < local_it->first)) {
      if (!cur_db.is_tombstone) {
        merged.push_back(LatestMergedEntry{
            cur_db.logical_key, std::move(cur_db.value),
            /*from_post_snapshot_commit=*/cur_db.commit_ts > read_ts_,
            cur_db.commit_ts});
      }
      const std::string prev_key = std::move(cur_db.logical_key);
      db_res = next_db_key(/*first=*/false, prev_key);
      if (!db_res.ok()) {
        return db_res.status();
      }
      cur_db = std::move(db_res).value();
    } else {
      // Equal keys: local write buffer (`stmt_` over `committed_`) wins.
      if (!local_it->second.is_delete) {
        merged.push_back(LatestMergedEntry{local_it->first,
                                           local_it->second.value,
                                           /*from_post_snapshot_commit=*/false,
                                           /*commit_ts=*/0});
      }
      ++local_it;
      const std::string prev_key = std::move(cur_db.logical_key);
      db_res = next_db_key(/*first=*/false, prev_key);
      if (!db_res.ok()) {
        return db_res.status();
      }
      cur_db = std::move(db_res).value();
    }
  }

  return merged;
}

bool Transaction::HasTableWritesAfter(uint32_t table_id) const {
  return table_write_ts_tracker_ != nullptr &&
         table_write_ts_tracker_->HasWritesAfter(table_id, read_ts_);
}

}  // namespace rocksql
