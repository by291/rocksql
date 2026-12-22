// =============================================================================
// txn/txn.cpp — MVCC Transaction Handle & Write-Buffer / Savepoint Facade
// =============================================================================

#include "txn/txn.hpp"

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/obs/session_activity.hpp"
#include "common/types/value.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/storage_access.hpp"
#include "txn/active_txn_registry.hpp"
#include "txn/lock_manager.hpp"
#include "txn/ssi_manager.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {

namespace detail {

void PaxOrphanCleanupSlot::Invoke(
    std::span<const std::string> orphan_paths) const noexcept {
  if (orphan_paths.empty()) {
    return;
  }

  std::function<void(std::span<const std::string>)> local_cb;
  {
    std::lock_guard<std::mutex> lock(mu);
    local_cb = cb;
  }
  if (local_cb) {
    local_cb(orphan_paths);
    return;
  }

  // Default best-effort cleanup when no custom callback is installed: unlink
  // every unwound staging `.pax` file immediately so aborted statements never
  // leak disk space.
  for (const std::string& path : orphan_paths) {
    if (path.empty()) {
      continue;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
}

}  // namespace detail

Transaction::Transaction(
    uint64_t txn_id, uint64_t read_ts, IsolationLevel isolation_level,
    AccessMode access_mode, bool deferrable, uint32_t session_pid,
    RocksEngine* engine, std::shared_ptr<CommitWatermarkTracker> watermark,
    std::shared_ptr<detail::ActiveTxnRegistry> registry,
    std::shared_ptr<LockManager> lock_manager,
    std::shared_ptr<SsiManager> ssi_manager,
    std::shared_ptr<TableWriteTsTracker> table_write_ts_tracker,
    std::shared_ptr<detail::PostAbortCallbackSlot> post_abort_cb,
    std::shared_ptr<detail::PaxOrphanCleanupSlot> pax_orphan_cb,
    TxnBufferConfig txn_buffer_config, RootMemoryPool* memory_pool,
    SpillEngine* spill_engine, int64_t start_pg_usecs)
    : txn_id_(txn_id),
      read_ts_(read_ts),
      start_pg_usecs_((start_pg_usecs != 0)
                          ? start_pg_usecs
                          : datetime_utils::CurrentUtcPgUsecs()),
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
      post_abort_cb_(std::move(post_abort_cb)),
      pax_orphan_cb_(std::move(pax_orphan_cb)),
      write_buffer_(txn_id, std::move(txn_buffer_config), memory_pool,
                    spill_engine) {}

Transaction::~Transaction() {
  if (state_ == State::ACTIVE) {
    const bool had_meta_writes = write_buffer_.HasMetaWrites();

    std::vector<std::string> orphan_pax_paths;
    pax_write_buffer_.TakeAllUncommittedOrphanPaths(&orphan_pax_paths);
    ddl_journal_.CollectUncommittedPaxOrphanPaths(&orphan_pax_paths);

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
    if (had_meta_writes && post_abort_cb_) {
      post_abort_cb_->Invoke(txn_id_);
    }
    if (!pax_submitted_to_wal_.load(std::memory_order_acquire)) {
      CleanupOrphanPaxFiles(orphan_pax_paths);
    }
  }
}

void Transaction::CleanupOrphanPaxFiles(
    std::span<const std::string> orphan_paths) const noexcept {
  if (orphan_paths.empty()) {
    return;
  }
  if (pax_orphan_cb_) {
    pax_orphan_cb_->Invoke(orphan_paths);
    return;
  }
  for (const std::string& path : orphan_paths) {
    if (path.empty()) {
      continue;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
}

StorageAccess* Transaction::storage_access() const noexcept {
  return engine_;
}

void Transaction::RecordStorageTableMapping(uint32_t storage_id,
                                            uint32_t table_id) const {
  if (storage_id == table_id || storage_id == 0 || table_id == 0) {
    return;
  }

  // Fast shared-lock check so repeated rows/batches on an already-mapped
  // truncated table never contend on an exclusive lock across parallel workers.
  if (has_storage_table_mappings_.load(std::memory_order_acquire)) {
    std::shared_lock<std::shared_mutex> rlock(storage_table_map_mu_);
    if (const auto it = storage_to_table_id_.find(storage_id);
        it != storage_to_table_id_.end() && it->second == table_id) {
      return;
    }
  }

  std::unique_lock<std::shared_mutex> wlock(storage_table_map_mu_);
  storage_to_table_id_[storage_id] = table_id;
  has_storage_table_mappings_.store(true, std::memory_order_release);
}

uint32_t Transaction::ResolveLogicalTableId(uint32_t raw_id) const noexcept {
  if (raw_id == 0 ||
      !has_storage_table_mappings_.load(std::memory_order_acquire)) {
    return raw_id;
  }

  std::shared_lock<std::shared_mutex> rlock(storage_table_map_mu_);
  const auto it = storage_to_table_id_.find(raw_id);
  return (it != storage_to_table_id_.end()) ? it->second : raw_id;
}

std::vector<uint32_t> Transaction::GetWrittenStorageIdsForTable(
    uint32_t table_id) const {
  std::vector<uint32_t> out;
  if (table_id == 0 ||
      !has_storage_table_mappings_.load(std::memory_order_acquire)) {
    return out;
  }

  {
    std::shared_lock<std::shared_mutex> rlock(storage_table_map_mu_);
    for (const auto& [sid, tid] : storage_to_table_id_) {
      if (tid == table_id) {
        out.push_back(sid);
      }
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

Status Transaction::ForEachCommittedLocalWriteInPrefix(
    std::string_view prefix,
    const std::function<Status(std::string_view key, std::string_view value)>&
        cb) const {
  if (!cb) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::ForEachCommittedLocalWriteInPrefix called with null "
        "callback");
  }
  return write_buffer_.ForEachCommittedInPrefix(
      prefix, [&](std::string_view key, const WriteEntry& entry) -> Status {
        if (entry.is_delete) {
          return Status::Ok();
        }
        return cb(key, entry.value);
      });
}

Status Transaction::BufferPut(std::string logical_key,
                              std::string encoded_value, WriteIntent intent) {
  // Defense-in-depth: Session enforces SQLSTATE 25006 before planning/executing
  // writes, so reaching BufferPut in READ_ONLY mode indicates a missed guard.
  assert(!is_read_only() && "Transaction::BufferPut called on READ_ONLY txn");
  if (is_read_only()) {
    return Status::Error(SqlState::READ_ONLY_SQL_TRANSACTION,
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

Status Transaction::ApplyMetaPut(const std::string& logical_key,
                                 std::string encoded_value) {
  assert(!is_read_only() &&
         "Transaction::ApplyMetaPut called on READ_ONLY txn");
  if (is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute DDL metadata mutation in a read-only transaction");
  }

  return write_buffer_.ApplyMetaPut(logical_key, std::move(encoded_value));
}

Status Transaction::ApplyMetaDelete(const std::string& logical_key) {
  assert(!is_read_only() &&
         "Transaction::ApplyMetaDelete called on READ_ONLY txn");
  if (is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot execute DDL metadata deletion in a read-only transaction");
  }

  return write_buffer_.ApplyMetaDelete(logical_key);
}

Status Transaction::StagePaxSegmentOp(StagedPaxSegmentOp op) {
  assert(!is_read_only() &&
         "Transaction::StagePaxSegmentOp called on READ_ONLY txn");
  if (is_read_only()) {
    return Status::Error(
        SqlState::READ_ONLY_SQL_TRANSACTION,
        "cannot stage PAX segment write in a read-only transaction");
  }
  if (op.op != PaxLedgerOpKind::REGISTER_SEGMENT) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::StagePaxSegmentOp accepts REGISTER_SEGMENT only; "
        "use ddl_journal().RecordPaxSegmentOp() for barrier retirements");
  }

  pax_write_buffer_.StageOp(std::move(op));
  return Status::Ok();
}

Status Transaction::CommitStatement() {
  if (Status st = write_buffer_.CommitStatement(read_ts_, isolation_level_);
      !st.ok()) {
    return st;
  }
  pax_write_buffer_.CommitStatement();
  cagg_dirty_tracker_.CommitStatement();
  if (lock_manager_) {
    lock_manager_->CommitStatement(txn_id_);
  }
  return Status::Ok();
}

void Transaction::RollbackStatement() {
  write_buffer_.RollbackStatement();
  std::vector<std::string> orphan_pax_paths;
  pax_write_buffer_.RollbackStatement(&orphan_pax_paths);
  cagg_dirty_tracker_.RollbackStatement();
  if (lock_manager_) {
    lock_manager_->RollbackStatement(txn_id_);
  }
  CleanupOrphanPaxFiles(orphan_pax_paths);
  // SIRead predicate locks in `ssi_manager_` are intentionally NOT released on
  // statement rollback per PostgreSQL SSI semantics.
}

Result<bool> Transaction::HasPendingStatementWrite(
    std::string_view logical_key) const {
  return write_buffer_.HasPendingStatementWrite(logical_key);
}

Result<PendingWriteKind> Transaction::GetPendingStatementWriteState(
    std::string_view logical_key) const {
  return write_buffer_.GetPendingStatementWriteState(logical_key);
}

void Transaction::Savepoint(std::string name) {
  write_buffer_.Savepoint(std::move(name));
  ddl_journal_.PushSavepoint();
  pax_write_buffer_.PushSavepoint();
  cagg_dirty_tracker_.PushSavepoint();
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
  std::vector<std::string> orphan_pax_paths;
  if (sp_idx.has_value()) {
    ddl_journal_.RollbackToSavepoint(*sp_idx, &orphan_pax_paths);
    pax_write_buffer_.RollbackToSavepoint(*sp_idx, &orphan_pax_paths);
    cagg_dirty_tracker_.RollbackToSavepoint(*sp_idx);
  }
  if (lock_manager_ && sp_idx.has_value()) {
    lock_manager_->RollbackToSavepoint(txn_id_, *sp_idx);
  }
  CleanupOrphanPaxFiles(orphan_pax_paths);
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
  if (sp_idx.has_value()) {
    ddl_journal_.ReleaseSavepoint(*sp_idx);
    pax_write_buffer_.ReleaseSavepoint(*sp_idx);
    cagg_dirty_tracker_.ReleaseSavepoint(*sp_idx);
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
  const uint64_t visible_ts = watermark_ ? watermark_->VisibleTs()
                                         : std::numeric_limits<uint64_t>::max();

  std::string value;
  uint64_t commit_ts = 0;
  auto found_res =
      engine_->GetAtTimestamp(logical_key, visible_ts, &value, &commit_ts);
  if (!found_res.ok()) {
    return found_res.status();
  }

  if (found_res.value()) {
    LatestCommittedRow result;
    result.exists = true;
    result.is_tombstone = false;
    result.commit_ts = commit_ts;
    result.value = std::move(value);
    return result;
  }

  // `GetAtTimestamp(visible_ts)` returned NotFound: either `logical_key` never
  // existed, or a deletion committed on or before `visible_ts`. When
  // `visible_ts <= read_ts_`, no post-snapshot write is possible.
  if (visible_ts <= read_ts_) {
    return LatestCommittedRow{};
  }

  // Probe 1: Check whether `logical_key` was live at our snapshot (`read_ts_`).
  // If so, its absence at `visible_ts` proves a concurrent `DELETE` committed
  // in `(read_ts_, visible_ts]`.
  auto snap_res =
      engine_->GetAtTimestamp(logical_key, read_ts_, /*value_out=*/nullptr);
  if (!snap_res.ok()) {
    return snap_res.status();
  }
  if (snap_res.value()) {
    LatestCommittedRow result;
    result.exists = true;
    result.is_tombstone = true;
    result.commit_ts = visible_ts;
    return result;
  }

  // Probe 2: `logical_key` is absent at BOTH `read_ts_` and `visible_ts` while
  // `visible_ts > read_ts_`. Check whether a concurrent transaction inserted and
  // subsequently deleted `logical_key` inside `[read_ts_ + 1, visible_ts]` so
  // `REPEATABLE READ` / `SERIALIZABLE` `ON CONFLICT DO UPDATE` and `FkEnforcer`
  // preserve exact 40001 parity. Because this transaction is active at
  // `read_ts_ >= full_history_ts_low`, `read_ts_ + 1` strictly satisfies
  // RocksDB's `iter_start_ts >= full_history_ts_low` invariant.
  auto post_put_res =
      engine_->HasPutInTimestampRange(logical_key, read_ts_ + 1, visible_ts);
  if (!post_put_res.ok()) {
    return post_put_res.status();
  }
  if (post_put_res.value()) {
    LatestCommittedRow result;
    result.exists = true;
    result.is_tombstone = true;
    result.commit_ts = visible_ts;
    return result;
  }

  return LatestCommittedRow{};
}

Result<bool> Transaction::HasLocalWrite(std::string_view logical_key) const {
  return write_buffer_.HasCommitted(logical_key);
}

Status Transaction::RecordReadCommittedConflictTs(std::string_view logical_key,
                                                  uint64_t conflict_ts) {
  return write_buffer_.RecordReadCommittedConflictTs(logical_key, conflict_ts);
}

Result<std::optional<std::string>> Transaction::Get(
    std::string_view logical_key, ScanReadOptions read_opts) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Transaction::Get called with null RocksEngine");
  }

  // Record point SIRead predicate lock BEFORE consulting `write_buffer_` or
  // RocksDB so empty lookups are tracked (phantom skew detection) and doomed /
  // Pattern B conflicts raise SQLSTATE 40001 immediately.
  if (isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    const uint32_t logical_tid =
        ResolveLogicalTableId(SsiManager::DecodeKeyTableId(logical_key));
    if (Status st =
            ssi_manager_->OnReadPoint(txn_id_, logical_key, logical_tid);
        !st.ok()) {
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

  // 2. Point-read directly via RocksDB UDT `DB::Get` at `read_ts_` (zero
  // iterator allocation, leveraging Whole-Key Full Bloom Filters on `cf_data`
  // / `cf_index` with native tombstone suppression).
  std::string value;
  auto found_res = engine_->GetAtTimestamp(
      logical_key, read_ts_, &value, /*commit_ts_out=*/nullptr, read_opts);
  if (!found_res.ok()) {
    return found_res.status();
  }
  if (!found_res.value()) {
    return std::optional<std::string>{std::nullopt};
  }
  return std::optional<std::string>{std::move(value)};
}

Result<std::vector<std::optional<std::string>>> Transaction::MultiGet(
    std::span<const std::string_view> logical_keys,
    ScanReadOptions read_opts) const {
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
    if (has_storage_table_mappings_.load(std::memory_order_acquire)) {
      std::vector<uint32_t> logical_tids;
      logical_tids.reserve(logical_keys.size());
      for (std::string_view lk : logical_keys) {
        logical_tids.push_back(
            ResolveLogicalTableId(SsiManager::DecodeKeyTableId(lk)));
      }
      if (Status st =
              ssi_manager_->OnReadPoints(txn_id_, logical_keys, logical_tids);
          !st.ok()) {
        return st;
      }
    } else if (Status st = ssi_manager_->OnReadPoints(txn_id_, logical_keys);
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

  // 2. Sort and deduplicate RocksDB-bound keys ascending so duplicate lookups
  //    coalesce into one probe and `DB::MultiGet(..., sorted_input = true)`
  //    engages RocksDB's Whole-Key Full Bloom Filter and block-pinning path.
  std::sort(pending.begin(), pending.end(),
            [](const PendingLookup& a, const PendingLookup& b) {
              if (a.key != b.key) {
                return a.key < b.key;
              }
              return a.orig_idx < b.orig_idx;
            });

  std::vector<std::string_view> unique_keys;
  unique_keys.reserve(pending.size());
  for (const PendingLookup& p : pending) {
    if (unique_keys.empty() || unique_keys.back() != p.key) {
      unique_keys.push_back(p.key);
    }
  }

  std::vector<std::optional<std::string>> unique_values;
  if (Status st = engine_->MultiGetAtTimestamp(
          unique_keys, read_ts_, &unique_values,
          /*commit_ts_out=*/nullptr, /*found_out=*/nullptr, read_opts);
      !st.ok()) {
    return st;
  }

  // 3. Scatter resolved values back to every original caller index, moving the
  //    payload on the final occurrence of each unique key.
  size_t unique_idx = 0;
  size_t group_start = 0;
  while (group_start < pending.size()) {
    const std::string_view lk = pending[group_start].key;
    size_t group_end = group_start + 1;
    while (group_end < pending.size() && pending[group_end].key == lk) {
      ++group_end;
    }

    if (unique_values[unique_idx].has_value()) {
      for (size_t p = group_start; p + 1 < group_end; ++p) {
        results[pending[p].orig_idx] = *unique_values[unique_idx];
      }
      results[pending[group_end - 1].orig_idx] =
          std::move(unique_values[unique_idx]);
    }

    ++unique_idx;
    group_start = group_end;
  }

  return results;
}

Result<std::optional<std::string>> Transaction::GetBlob(
    std::string_view blob_key, bool include_statement,
    ScanReadOptions read_opts) const {
  if (engine_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Transaction::GetBlob called with null RocksEngine");
  }
  if (!KeyCodec::IsBlobKey(blob_key)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::GetBlob: key does not have 0x04 blob prefix");
  }

  // Deliberately bypass `SsiManager::OnReadPoint` for `0x04` blob keys:
  // blobs are strictly single-owner and protected by their owning `0x01` row's
  // SIRead predicate locks (`SsiManager::DecodeKeyTableId` returns 0 for 0x04).
  auto local_res = include_statement
                       ? write_buffer_.FindIncludingStatement(blob_key)
                       : write_buffer_.FindCommitted(blob_key);
  if (!local_res.ok()) {
    return local_res.status();
  }
  if (local_res.value().has_value()) {
    if (local_res.value()->is_delete) {
      return std::optional<std::string>{std::nullopt};
    }
    return std::optional<std::string>{std::move(local_res.value()->value)};
  }

  return engine_->GetBlobAtTimestamp(blob_key, read_ts_, read_opts);
}

Result<std::vector<std::optional<std::string>>> Transaction::MultiGetBlobs(
    std::span<const std::string_view> blob_keys, bool include_statement,
    ScanReadOptions read_opts) const {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::MultiGetBlobs called with null RocksEngine");
  }

  std::vector<std::optional<std::string>> results(blob_keys.size());
  if (blob_keys.empty()) {
    return results;
  }

  std::vector<std::string_view> pending_keys;
  std::vector<size_t> pending_indices;
  pending_keys.reserve(blob_keys.size());
  pending_indices.reserve(blob_keys.size());

  // 1. Resolve local write-buffer entries first (RYOW; never registers SSI
  //    predicate locks on `0x04` blob keys).
  for (size_t i = 0; i < blob_keys.size(); ++i) {
    const std::string_view bk = blob_keys[i];
    if (!KeyCodec::IsBlobKey(bk)) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Transaction::MultiGetBlobs: key does not have 0x04 blob prefix");
    }

    auto local_res = include_statement
                         ? write_buffer_.FindIncludingStatement(bk)
                         : write_buffer_.FindCommitted(bk);
    if (!local_res.ok()) {
      return local_res.status();
    }
    if (local_res.value().has_value()) {
      if (!local_res.value()->is_delete) {
        results[i] = std::move(local_res.value()->value);
      }
      continue;
    }

    pending_keys.push_back(bk);
    pending_indices.push_back(i);
  }

  if (pending_keys.empty()) {
    return results;
  }

  // 2. Fetch remaining keys in a single sorted/deduplicated `cf_blob` MultiGet.
  auto db_res =
      engine_->MultiGetBlobsAtTimestamp(pending_keys, read_ts_, read_opts);
  if (!db_res.ok()) {
    return db_res.status();
  }

  auto& db_vals = db_res.value();
  for (size_t j = 0; j < pending_indices.size(); ++j) {
    results[pending_indices[j]] = std::move(db_vals[j]);
  }

  return results;
}

Result<std::optional<std::string>> TxnToastResolver::GetBlob(
    std::string_view blob_key) const {
  if (txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TxnToastResolver::GetBlob: null Transaction");
  }
  return txn_->GetBlob(blob_key, include_statement_, scan_opts_);
}

Result<std::vector<std::optional<std::string>>> TxnToastResolver::MultiGetBlobs(
    std::span<const std::string_view> blob_keys) const {
  if (txn_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TxnToastResolver::MultiGetBlobs: null Transaction");
  }
  return txn_->MultiGetBlobs(blob_keys, include_statement_, scan_opts_);
}

Status Transaction::RecordSsiReadRange(std::string_view start_key,
                                       std::string_view end_key) const {
  if (engine_ != nullptr && isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    const uint32_t logical_tid =
        ResolveLogicalTableId(SsiManager::DecodeKeyTableId(start_key));
    return ssi_manager_->OnReadRange(txn_id_, start_key, end_key, logical_tid);
  }
  return Status::Ok();
}

std::unique_ptr<TxnIterator> Transaction::ScanRangeNoSsi(
    std::string_view start_key, std::string_view end_key, ScanDirection dir,
    ScanReadOptions read_opts, const SessionActivity* activity) const {
  return std::make_unique<TxnIterator>(
      engine_, write_buffer_.NewCommittedIterator(start_key, end_key, dir),
      read_ts_, start_key, end_key, dir, read_opts, activity);
}

std::unique_ptr<TxnIterator> Transaction::ScanRange(
    std::string_view start_key, std::string_view end_key, ScanDirection dir,
    ScanReadOptions read_opts, const SessionActivity* activity) const {
  // Register the identical half-open `[start_key, end_key)` SIRead range lock
  // regardless of scan direction so SSI conflict detection is direction-invariant.
  if (Status st = RecordSsiReadRange(start_key, end_key); !st.ok()) {
    return TxnIterator::FromError(std::move(st));
  }

  return ScanRangeNoSsi(start_key, end_key, dir, read_opts, activity);
}

std::unique_ptr<TxnIterator> Transaction::ScanPrefix(
    std::string_view prefix, ScanReadOptions read_opts,
    const SessionActivity* activity) const {
  return ScanRange(prefix, KeyCodec::PrefixUpperBound(prefix),
                   ScanDirection::FORWARD, read_opts, activity);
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
    const uint32_t logical_tid =
        ResolveLogicalTableId(SsiManager::DecodeKeyTableId(logical_key));
    if (Status st =
            ssi_manager_->OnReadPoint(txn_id_, logical_key, logical_tid);
        !st.ok()) {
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

  // Fall back to RocksDB UDT `DB::Get` at `read_ts_`.
  std::string value;
  auto found_res = engine_->GetAtTimestamp(logical_key, read_ts_, &value);
  if (!found_res.ok()) {
    return found_res.status();
  }
  if (!found_res.value()) {
    return std::optional<std::string>{std::nullopt};
  }
  return std::optional<std::string>{std::move(value)};
}

Status Transaction::ForEachPrefixIncludingLatest(
    std::string_view prefix,
    const std::function<Result<bool>(const LatestMergedEntryView&)>& callback,
    ScanReadOptions read_opts, const SessionActivity* activity) const {
  if (engine_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::ForEachPrefixIncludingLatest called with null "
        "RocksEngine");
  }

  const std::string upper_bound = KeyCodec::PrefixUpperBound(prefix);
  if (isolation_level_ == IsolationLevel::SERIALIZABLE &&
      !safe_snapshot_exempt_ && ssi_manager_) {
    const uint32_t logical_tid =
        ResolveLogicalTableId(SsiManager::DecodeKeyTableId(prefix));
    if (Status st = ssi_manager_->OnReadRange(txn_id_, prefix, upper_bound,
                                              logical_tid);
        !st.ok()) {
      return st;
    }
  }

  const uint64_t visible_ts = (watermark_ != nullptr)
                                  ? watermark_->VisibleTs()
                                  : std::numeric_limits<uint64_t>::max();

  auto local_it =
      write_buffer_.NewIncludingStatementIterator(prefix, upper_bound);
  if (!local_it.status().ok()) {
    return local_it.status();
  }

  auto db_iter =
      engine_->NewStorageIterator(prefix, visible_ts, prefix, upper_bound,
                                  read_opts, ScanDirection::FORWARD);
  if (!db_iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Transaction::ForEachPrefixIncludingLatest failed to open storage "
        "iterator");
  }
  if (prefix.empty()) {
    db_iter->SeekToFirst();
  } else {
    db_iter->Seek(prefix);
  }
  if (Status db_st = db_iter->status(); !db_st.ok()) {
    return db_st;
  }

  // Stream a pure 2-way merge between `local_it` (`stmt_` > `committed_`) and
  // `db_iter` (UDT `@ visible_ts`) in strictly O(1) RAM with early termination
  // whenever `callback` returns `false`, checking cooperative cancellation
  // every 1,024 skipped local tombstones.
  uint64_t skipped_tombstones = 0;
  while (true) {
    const bool has_local = local_it.Valid();
    const bool has_db = db_iter->Valid() &&
                        (upper_bound.empty() || db_iter->Key() < upper_bound);

    if (!has_local && !has_db) {
      break;
    }

    if (has_local && (!has_db || local_it.Key() < db_iter->Key())) {
      if (!local_it.Entry().is_delete) {
        const LatestMergedEntryView view{
            local_it.Key(),
            local_it.Entry().value,
            /*from_post_snapshot_commit=*/false,
            /*commit_ts=*/0,
        };
        auto cont = callback(view);
        if (!cont.ok()) {
          return cont.status();
        }
        if (!cont.value()) {
          return Status::Ok();
        }
      } else if (activity != nullptr && (++skipped_tombstones & 1023u) == 0u) {
        if (Status cancel_st = activity->CheckCancelled(); !cancel_st.ok()) {
          return cancel_st;
        }
      }
      local_it.Next();
      if (!local_it.status().ok()) {
        return local_it.status();
      }
      continue;
    }

    if (has_local && has_db && local_it.Key() == db_iter->Key()) {
      // Equal keys: local write buffer (`stmt_` over `committed_`) wins.
      if (!local_it.Entry().is_delete) {
        const LatestMergedEntryView view{
            local_it.Key(),
            local_it.Entry().value,
            /*from_post_snapshot_commit=*/false,
            /*commit_ts=*/0,
        };
        auto cont = callback(view);
        if (!cont.ok()) {
          return cont.status();
        }
        if (!cont.value()) {
          return Status::Ok();
        }
      } else if (activity != nullptr && (++skipped_tombstones & 1023u) == 0u) {
        if (Status cancel_st = activity->CheckCancelled(); !cancel_st.ok()) {
          return cancel_st;
        }
      }
      local_it.Next();
      if (!local_it.status().ok()) {
        return local_it.status();
      }
      db_iter->Next();
      if (Status db_st = db_iter->status(); !db_st.ok()) {
        return db_st;
      }
      continue;
    }

    // Storage entry strictly precedes local cursor (or local cursor exhausted).
    const uint64_t db_ts = db_iter->Timestamp();
    const LatestMergedEntryView view{
        db_iter->Key(),
        db_iter->Value(),
        /*from_post_snapshot_commit=*/db_ts > read_ts_,
        db_ts,
    };
    auto cont = callback(view);
    if (!cont.ok()) {
      return cont.status();
    }
    if (!cont.value()) {
      return Status::Ok();
    }
    db_iter->Next();
    if (Status db_st = db_iter->status(); !db_st.ok()) {
      return db_st;
    }
  }

  if (!local_it.status().ok()) {
    return local_it.status();
  }
  return db_iter->status();
}

bool Transaction::HasTableWritesAfter(uint32_t table_id) const {
  return table_write_ts_tracker_ != nullptr &&
         table_write_ts_tracker_->HasWritesAfter(table_id, read_ts_);
}

}  // namespace rocksql
