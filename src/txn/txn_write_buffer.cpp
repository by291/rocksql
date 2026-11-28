// =============================================================================
// txn/txn_write_buffer.cpp — Two-Tier Write Buffer & Undo-Log Savepoint Stack
// =============================================================================

#include "txn/txn_write_buffer.hpp"

#include <algorithm>
#include <cassert>
#include <utility>

#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// Merges `incoming` statement mutation into `existing` write-set entry while
// preserving accurate MVCC commit-time conflict semantics:
//   - DELETE -> INSERT in the same transaction overwrote a pre-existing live
//     row from the transaction's snapshot, so from RocksDB's perspective at
//     commit time it is an UPDATE_OR_DELETE replacement (must NOT trip 23505
//     unique_violation against the prior committed row we deleted).
//   - INSERT -> UPDATE in the same transaction still targets a key that did
//     not exist at our snapshot, so keep `INSERT` intent to enforce 23505
//     uniqueness against concurrent inserters.
//   - ANY -> DELETE always produces the tombstone (`is_delete = true`).
WriteEntry MergeStatementEntry(const WriteEntry* existing,
                               WriteEntry incoming) {
  if (existing == nullptr) {
    return incoming;
  }

  if (incoming.is_delete) {
    return incoming;
  }

  if (existing->is_delete && incoming.intent == WriteIntent::INSERT) {
    incoming.intent = WriteIntent::UPDATE_OR_DELETE;
  } else if (!existing->is_delete &&
             existing->intent == WriteIntent::INSERT &&
             incoming.intent == WriteIntent::UPDATE_OR_DELETE) {
    incoming.intent = WriteIntent::INSERT;
  }

  return incoming;
}

// Computes the estimated serialized WriteBatch footprint for one MVCC entry:
// `logical_key` + 8-byte trailing `~commit_ts` suffix + encoded value (or
// 1-byte tombstone). Maintained incrementally in `committed_bytes_` across all
// `committed_` mutations so batch-byte sizing stays O(1).
[[nodiscard]] size_t EntryEstimatedBytes(std::string_view logical_key,
                                         const WriteEntry& entry) noexcept {
  return logical_key.size() + entry.value.size() + sizeof(uint64_t);
}

}  // namespace

// =============================================================================
// TxnWriteBuffer::Iterator
// =============================================================================

TxnWriteBuffer::Iterator::Iterator(WriteMap::const_iterator cur,
                                   WriteMap::const_iterator end,
                                   std::string end_key)
    : cur_(cur), end_(end), end_key_(std::move(end_key)) {
  // Snap `cur_` to `end_` immediately when the first candidate already lies at
  // or past the half-open upper bound so `Valid()` reduces to `cur_ != end_`.
  if (cur_ != end_ && !end_key_.empty() && !(cur_->first < end_key_)) {
    cur_ = end_;
  }
}

bool TxnWriteBuffer::Iterator::Valid() const noexcept {
  return cur_ != end_;
}

void TxnWriteBuffer::Iterator::Next() {
  if (!Valid()) {
    return;
  }

  ++cur_;
  if (cur_ != end_ && !end_key_.empty() && !(cur_->first < end_key_)) {
    cur_ = end_;
  }
}

std::string_view TxnWriteBuffer::Iterator::Key() const {
  assert(Valid() &&
         "TxnWriteBuffer::Iterator::Key() called on invalid iterator");
  if (!Valid()) {
    return {};
  }
  return cur_->first;
}

const WriteEntry& TxnWriteBuffer::Iterator::Entry() const {
  assert(Valid() &&
         "TxnWriteBuffer::Iterator::Entry() called on invalid iterator");
  if (!Valid()) {
    static const WriteEntry kEmptyEntry{};
    return kEmptyEntry;
  }
  return cur_->second;
}

// =============================================================================
// TxnWriteBuffer
// =============================================================================

void TxnWriteBuffer::BufferPut(std::string logical_key,
                               std::string encoded_value, WriteIntent intent) {
  WriteEntry incoming{
      /*is_delete=*/false,
      intent,
      std::move(encoded_value),
  };

  auto it = stmt_write_set_.find(logical_key);
  if (it != stmt_write_set_.end()) {
    it->second = MergeStatementEntry(&it->second, std::move(incoming));
  } else {
    stmt_write_set_.emplace(std::move(logical_key), std::move(incoming));
  }
}

void TxnWriteBuffer::BufferDelete(std::string logical_key) {
  WriteEntry tombstone{
      /*is_delete=*/true,
      WriteIntent::UPDATE_OR_DELETE,
      RowCodec::EncodeTombstone(),
  };

  stmt_write_set_.insert_or_assign(std::move(logical_key),
                                   std::move(tombstone));
}

bool TxnWriteBuffer::HasPendingStatementWrite(
    std::string_view logical_key) const {
  return stmt_write_set_.find(logical_key) != stmt_write_set_.end();
}

void TxnWriteBuffer::RecordReadCommittedConflictTs(std::string_view logical_key,
                                                   uint64_t conflict_ts) {
  const auto it = stmt_conflict_ts_overrides_.find(logical_key);
  if (it != stmt_conflict_ts_overrides_.end()) {
    it->second = std::max(it->second, conflict_ts);
  } else {
    stmt_conflict_ts_overrides_.emplace(std::string(logical_key), conflict_ts);
  }
}

void TxnWriteBuffer::CommitStatement(uint64_t stmt_read_ts,
                                     IsolationLevel iso) {
  if (stmt_write_set_.empty()) {
    // Clear statement-scoped EPQ overrides even for write-free statements such
    // as `SELECT ... FOR UPDATE` so overrides never leak into the next query.
    stmt_conflict_ts_overrides_.clear();
    return;
  }

  auto effective_conflict_ts_for = [&](std::string_view key) -> uint64_t {
    const auto ov = stmt_conflict_ts_overrides_.find(key);
    if (ov == stmt_conflict_ts_overrides_.end()) {
      return stmt_read_ts;
    }
    return std::max(stmt_read_ts, ov->second);
  };

  // Capture the pre-statement GC watermark before clamping it down with this
  // statement's snapshot timestamp. Under READ COMMITTED, `TxnManager` uses
  // `min_write_conflict_ts_` to keep MVCC GC from purging tombstones needed by
  // commit-time First-Committer-Wins checks.
  const uint64_t pre_stmt_min_ts = min_write_conflict_ts_;
  min_write_conflict_ts_ = std::min(min_write_conflict_ts_, stmt_read_ts);

  // Zero-overhead fast path: when no savepoints are active, promote writes
  // directly into `committed_` without touching `undo_log_`.
  if (savepoints_.empty()) {
    for (auto& [key, entry] : stmt_write_set_) {
      if (iso == IsolationLevel::READ_COMMITTED) {
        // Preserve the earliest statement snapshot (or EPQ post-lock floor) at
        // which this transaction first modified `key` so subsequent
        // BeginStatement() refreshes cannot mask a lost update while serialized
        // EPQ updates commit cleanly.
        write_conflict_ts_.try_emplace(key, effective_conflict_ts_for(key));
      }

      auto it = committed_.find(key);
      if (it != committed_.end()) {
        const size_t prev_bytes = EntryEstimatedBytes(it->first, it->second);
        it->second = MergeStatementEntry(&it->second, std::move(entry));
        const size_t next_bytes = EntryEstimatedBytes(it->first, it->second);
        assert(committed_bytes_ >= prev_bytes &&
               "committed_bytes_ underflow on fast-path overwrite");
        committed_bytes_ = (committed_bytes_ - prev_bytes) + next_bytes;
      } else {
        committed_bytes_ += EntryEstimatedBytes(key, entry);
        committed_.emplace(key, std::move(entry));
      }
    }
    stmt_write_set_.clear();
    stmt_conflict_ts_overrides_.clear();
    assert((!committed_.empty() || committed_bytes_ == 0) &&
           "committed_bytes_ must be zero when committed_ is empty");
    return;
  }

  // Savepoint-active path: snapshot each touched key's prior entry, conflict
  // timestamp, and pre-statement watermark onto `undo_log_` BEFORE applying the
  // statement's changes.
  for (auto& [key, entry] : stmt_write_set_) {
    UndoRecord rec;
    rec.key = key;
    rec.prev_min_write_conflict_ts = pre_stmt_min_ts;

    const auto conflict_it = write_conflict_ts_.find(key);
    if (conflict_it != write_conflict_ts_.end()) {
      rec.prev_conflict_ts = conflict_it->second;
    } else if (iso == IsolationLevel::READ_COMMITTED) {
      write_conflict_ts_.emplace(key, effective_conflict_ts_for(key));
    }

    auto committed_it = committed_.find(key);
    if (committed_it != committed_.end()) {
      const size_t prev_bytes =
          EntryEstimatedBytes(committed_it->first, committed_it->second);
      // Compute the merged WriteIntent BEFORE moving the old entry into
      // `rec.prev_entry`, so `MergeStatementEntry` sees the intact prior state.
      WriteEntry merged =
          MergeStatementEntry(&committed_it->second, std::move(entry));
      rec.prev_entry = std::move(committed_it->second);
      committed_it->second = std::move(merged);
      const size_t next_bytes =
          EntryEstimatedBytes(committed_it->first, committed_it->second);
      assert(committed_bytes_ >= prev_bytes &&
             "committed_bytes_ underflow on savepoint overwrite");
      committed_bytes_ = (committed_bytes_ - prev_bytes) + next_bytes;
    } else {
      committed_bytes_ += EntryEstimatedBytes(key, entry);
      committed_.emplace(key, std::move(entry));
    }

    undo_log_.push_back(std::move(rec));
  }

  stmt_write_set_.clear();
  stmt_conflict_ts_overrides_.clear();
  assert((!committed_.empty() || committed_bytes_ == 0) &&
         "committed_bytes_ must be zero when committed_ is empty");
}

void TxnWriteBuffer::RollbackStatement() {
  stmt_write_set_.clear();
  stmt_conflict_ts_overrides_.clear();
}

void TxnWriteBuffer::Savepoint(std::string name) {
  savepoints_.push_back(SavepointEntry{
      std::move(name),
      undo_log_.size(),
      min_write_conflict_ts_,
  });
}

Status TxnWriteBuffer::RollbackToSavepoint(std::string_view name) {
  const std::optional<size_t> sp_idx = FindSavepointIndex(name);
  if (!sp_idx.has_value()) {
    return Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                          "savepoint \"{}\" does not exist", name);
  }

  stmt_write_set_.clear();
  stmt_conflict_ts_overrides_.clear();

  const SavepointEntry& target = savepoints_[*sp_idx];
  const size_t target_undo_pos = target.undo_pos;
  const uint64_t expected_min_ts = target.saved_min_write_conflict_ts;

  // Unwind mutations strictly in reverse (LIFO) order so keys modified multiple
  // times after the savepoint converge back to their exact pre-savepoint
  // `WriteEntry`, `WriteIntent`, and `READ COMMITTED` conflict timestamp.
  while (undo_log_.size() > target_undo_pos) {
    UndoRecord rec = std::move(undo_log_.back());
    undo_log_.pop_back();

    auto committed_it = committed_.find(rec.key);
    assert(committed_it != committed_.end() &&
           "UndoRecord key missing from committed_ during savepoint rollback");
    if (committed_it != committed_.end()) {
      const size_t cur_bytes =
          EntryEstimatedBytes(committed_it->first, committed_it->second);
      assert(committed_bytes_ >= cur_bytes &&
             "committed_bytes_ underflow during savepoint rollback");
      committed_bytes_ -= cur_bytes;
    }

    if (rec.prev_entry.has_value()) {
      committed_bytes_ += EntryEstimatedBytes(rec.key, *rec.prev_entry);
      if (committed_it != committed_.end()) {
        committed_it->second = std::move(*rec.prev_entry);
      } else {
        committed_.emplace(rec.key, std::move(*rec.prev_entry));
      }
    } else if (committed_it != committed_.end()) {
      committed_.erase(committed_it);
    }

    if (rec.prev_conflict_ts.has_value()) {
      write_conflict_ts_.insert_or_assign(rec.key, *rec.prev_conflict_ts);
    } else {
      write_conflict_ts_.erase(rec.key);
    }

    min_write_conflict_ts_ = rec.prev_min_write_conflict_ts;
  }

  assert((!committed_.empty() || committed_bytes_ == 0) &&
         "committed_bytes_ must be zero when committed_ is empty");
  assert(min_write_conflict_ts_ == expected_min_ts &&
         "GC watermark mismatch after unwinding savepoint undo log");
  min_write_conflict_ts_ = expected_min_ts;

  // PostgreSQL semantics: destroy any inner savepoints created AFTER `target`,
  // while keeping `target` itself alive on the stack for subsequent rollbacks.
  savepoints_.resize(*sp_idx + 1);
  return Status::Ok();
}

Status TxnWriteBuffer::ReleaseSavepoint(std::string_view name) {
  const std::optional<size_t> sp_idx = FindSavepointIndex(name);
  if (!sp_idx.has_value()) {
    return Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                          "savepoint \"{}\" does not exist", name);
  }

  // PostgreSQL semantics: releasing a savepoint destroys it and all inner
  // savepoints without undoing any mutations. Retain `undo_log_` only while
  // an outer savepoint remains active to roll back to.
  savepoints_.resize(*sp_idx);
  if (savepoints_.empty()) {
    undo_log_.clear();
  }

  return Status::Ok();
}

std::optional<size_t> TxnWriteBuffer::FindSavepointIndex(
    std::string_view name) const {
  for (size_t i = savepoints_.size(); i > 0; --i) {
    if (savepoints_[i - 1].name == name) {
      return i - 1;
    }
  }
  return std::nullopt;
}

const WriteEntry* TxnWriteBuffer::FindCommitted(
    std::string_view logical_key) const {
  const auto it = committed_.find(logical_key);
  if (it == committed_.end()) {
    return nullptr;
  }
  return &it->second;
}

TxnWriteBuffer::Iterator TxnWriteBuffer::NewCommittedIterator(
    std::string_view start_key, std::string_view end_key) const {
  // Fast-path when the buffer has no committed writes (the common read-only
  // scan case) or the half-open interval `[start_key, end_key)` is empty/
  // inverted — avoids allocating `std::string(end_key)` on the read hot path.
  if (committed_.empty() || (!end_key.empty() && start_key >= end_key)) {
    return Iterator(committed_.end(), committed_.end(), {});
  }

  return Iterator(committed_.lower_bound(start_key), committed_.end(),
                  std::string(end_key));
}

std::optional<uint64_t> TxnWriteBuffer::LookupWriteConflictTs(
    std::string_view logical_key) const {
  const auto it = write_conflict_ts_.find(logical_key);
  if (it == write_conflict_ts_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void TxnWriteBuffer::ForEachCommittedWrite(
    const std::function<bool(std::string_view, const WriteEntry&)>& fn) const {
  if (!fn) {
    return;
  }

  for (const auto& [key, entry] : committed_) {
    if (!fn(key, entry)) {
      break;
    }
  }
}

void TxnWriteBuffer::Clear() {
  stmt_write_set_.clear();
  stmt_conflict_ts_overrides_.clear();
  committed_.clear();
  committed_bytes_ = 0;
  write_conflict_ts_.clear();
  min_write_conflict_ts_ = std::numeric_limits<uint64_t>::max();
  undo_log_.clear();
  savepoints_.clear();
  assert(committed_.empty() && committed_bytes_ == 0 &&
         "committed_bytes_ must be zero after Clear()");
}

}  // namespace rocksql
