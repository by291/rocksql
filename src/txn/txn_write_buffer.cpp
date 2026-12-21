// =============================================================================
// txn/txn_write_buffer.cpp — Two-Tier Spillable Write Buffer & Savepoint Stack
// =============================================================================

#include "txn/txn_write_buffer.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cassert>
#include <utility>

#include "common/base/binary_codec.hpp"
#include "common/obs/logging.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn_write_buffer_codec.hpp"

namespace rocksql {

using txn_write_buffer_detail::TxnWriteBufferCodec;

namespace {

[[nodiscard]] std::string EncodeU64LeString(uint64_t value) {
  std::string out(sizeof(uint64_t), '\0');
  binary_codec::EncodeU64Le(value, out.data());
  return out;
}

[[nodiscard]] bool IsMetaLogicalKey(std::string_view key) noexcept {
  return !key.empty() && static_cast<uint8_t>(key[0]) == KeyCodec::kMetaPrefix;
}

// -----------------------------------------------------------------------------
// MVCC Write-Intent Merging
// -----------------------------------------------------------------------------

// Merges `incoming` statement mutation into `existing` write-set entry while
// preserving accurate MVCC commit-time conflict semantics:
//   - DELETE (or `COLD_DELETE`) -> INSERT in the same transaction overwrote a
//     pre-existing live row from the transaction's snapshot, so from RocksDB's
//     perspective at commit time it is an UPDATE_OR_DELETE replacement (must
//     NOT trip 23505 unique_violation against the prior committed row).
//   - `COLD_DELETE_NEW` -> INSERT in the same transaction still targets a key
//     that did not exist live at our snapshot, so keep `INSERT` intent to
//     enforce 23505 uniqueness against concurrent inserters.
//   - INSERT -> UPDATE in the same transaction still targets a key that did
//     not exist at our snapshot, so keep `INSERT` intent.
//   - INSERT -> `COLD_DELETE` produces `COLD_DELETE_NEW` (preserves `{0x00,
//     0x00}` in `S_patch` without resurrecting an older cold row, never
//     promotes to `INSERT`, and yields `net_row_delta == 0`).
//   - ANY -> hard DELETE always produces the tombstone (`is_delete = true`).
WriteEntry MergeStatementEntry(const WriteEntry* existing,
                               WriteEntry incoming) {
  if (existing == nullptr) {
    return incoming;
  }

  if (incoming.is_delete) {
    return incoming;
  }

  if (IsColdDeleteIntent(incoming.intent)) {
    if (!existing->is_delete &&
        (existing->intent == WriteIntent::INSERT ||
         existing->intent == WriteIntent::COLD_DELETE_NEW)) {
      incoming.intent = WriteIntent::COLD_DELETE_NEW;
    } else {
      incoming.intent = WriteIntent::COLD_DELETE;
    }
    return incoming;
  }

  if (existing->is_delete || existing->intent == WriteIntent::COLD_DELETE) {
    if (incoming.intent == WriteIntent::INSERT) {
      incoming.intent = WriteIntent::UPDATE_OR_DELETE;
    }
  } else if (existing->intent == WriteIntent::COLD_DELETE_NEW) {
    if (incoming.intent == WriteIntent::UPDATE_OR_DELETE) {
      incoming.intent = WriteIntent::INSERT;
    }
  } else if (existing->intent == WriteIntent::INSERT &&
             incoming.intent == WriteIntent::UPDATE_OR_DELETE) {
    incoming.intent = WriteIntent::INSERT;
  }

  return incoming;
}

// -----------------------------------------------------------------------------
// Statement-Tier K-Way Merge Cursors (Backed by `SpillMergeCursor`)
// -----------------------------------------------------------------------------

// Iterates and folds staged statement writes across `stmt_spill_` runs and
// `stmt_mem_` in ascending key order (`OLDEST_FIRST`), combining multi-run
// updates to the same key via `MergeStatementEntry`.
class StmtEntryCursor {
 public:
  StmtEntryCursor(std::map<std::string, WriteEntry, std::less<>>* mem,
                  const SortedSpillFile& spill)
      : mem_src_{mem->begin(), mem->end()},
        cursor_(spill, MergeOrder::OLDEST_FIRST, {}, {}, &mem_src_) {}

  StmtEntryCursor(const StmtEntryCursor&) = delete;
  StmtEntryCursor& operator=(const StmtEntryCursor&) = delete;
  StmtEntryCursor(StmtEntryCursor&&) = delete;
  StmtEntryCursor& operator=(StmtEntryCursor&&) = delete;

  [[nodiscard]] const Status& status() const noexcept {
    return cursor_.status();
  }

  // Advances to the next distinct key, folding all generations oldest-to-newest
  // into `*out_entry`. Returns false on clean EOF or error (setting `*out_st`
  // on error).
  [[nodiscard]] bool NextKey(std::string* out_key, WriteEntry* out_entry,
                             Status* out_st) {
    if (!cursor_.status().ok()) {
      *out_st = cursor_.status();
      return false;
    }
    if (!cursor_.Valid()) {
      return false;
    }

    // Materialize the key BEFORE calling `cursor_.Next()`, since advancing the
    // winning `RunCursor` overwrites its internal `cur_key_` buffer.
    out_key->assign(cursor_.Key());
    if (!ReadCurrentAndAdvance(out_entry, out_st)) {
      return false;
    }

    while (cursor_.Valid() && cursor_.Key() == *out_key) {
      WriteEntry next_entry;
      if (!ReadCurrentAndAdvance(&next_entry, out_st)) {
        return false;
      }
      *out_entry = MergeStatementEntry(out_entry, std::move(next_entry));
    }

    if (!cursor_.status().ok()) {
      *out_st = cursor_.status();
      return false;
    }
    return true;
  }

 private:
  struct StmtMemSource final : SpillMergeCursor::MemorySource {
    StmtMemSource(std::map<std::string, WriteEntry, std::less<>>::iterator b,
                  std::map<std::string, WriteEntry, std::less<>>::iterator e)
        : it(b), end(e) {}

    std::map<std::string, WriteEntry, std::less<>>::iterator it;
    std::map<std::string, WriteEntry, std::less<>>::iterator end;

    [[nodiscard]] bool Valid() const noexcept override { return it != end; }
    [[nodiscard]] std::string_view Key() const noexcept override {
      return it->first;
    }
    void Next() override { ++it; }
  };

  bool ReadCurrentAndAdvance(WriteEntry* out_entry, Status* out_st) {
    if (cursor_.IsMemory()) {
      *out_entry = std::move(mem_src_.it->second);
    } else {
      if (Status st =
              TxnWriteBufferCodec::DecodeStmtEntry(cursor_.Value(), out_entry);
          !st.ok()) {
        *out_st = std::move(st);
        return false;
      }
    }
    cursor_.Next();
    if (!cursor_.status().ok()) {
      *out_st = cursor_.status();
      return false;
    }
    return true;
  }

  StmtMemSource mem_src_;
  SpillMergeCursor cursor_;
};

// Iterates and max-merges `stmt_conflict_ts_overrides_` across
// `stmt_override_spill_` runs + in-memory map in ascending key order during
// `CommitStatement()`.
class StmtOverrideCursor {
 public:
  StmtOverrideCursor(const std::map<std::string, uint64_t, std::less<>>& mem,
                     const SortedSpillFile& spill)
      : mem_src_{mem.begin(), mem.end()},
        has_any_(!mem.empty() || spill.HasRuns()) {
    if (has_any_) {
      cursor_ =
          SpillMergeCursor(spill, MergeOrder::OLDEST_FIRST, {}, {}, &mem_src_);
      if (!cursor_.status().ok()) {
        status_ = cursor_.status();
      }
    }
  }

  StmtOverrideCursor(const StmtOverrideCursor&) = delete;
  StmtOverrideCursor& operator=(const StmtOverrideCursor&) = delete;
  StmtOverrideCursor(StmtOverrideCursor&&) = delete;
  StmtOverrideCursor& operator=(StmtOverrideCursor&&) = delete;

  [[nodiscard]] const Status& status() const noexcept { return status_; }

  [[nodiscard]] std::optional<uint64_t> TakeOverrideFor(std::string_view key,
                                                        Status* out_st) {
    if (!status_.ok()) {
      *out_st = status_;
      return std::nullopt;
    }
    if (!has_any_) {
      return std::nullopt;
    }

    while (cursor_.Valid() && cursor_.Key() < key) {
      cursor_.Next();
    }

    std::optional<uint64_t> result;
    while (cursor_.Valid() && cursor_.Key() == key) {
      uint64_t ts = 0;
      if (cursor_.IsMemory()) {
        ts = mem_src_.it->second;
      } else {
        if (cursor_.Value().size() != sizeof(uint64_t)) {
          status_ = Status::Error(
              SqlState::INTERNAL_ERROR,
              "corrupted statement conflict_ts spill record length");
          *out_st = status_;
          return std::nullopt;
        }
        ts = binary_codec::DecodeU64Le(cursor_.Value().data());
      }
      result = result.has_value() ? std::max(*result, ts) : ts;
      cursor_.Next();
    }

    if (!cursor_.status().ok()) {
      status_ = cursor_.status();
      *out_st = status_;
      return std::nullopt;
    }
    return result;
  }

 private:
  struct OverrideMemSource final : SpillMergeCursor::MemorySource {
    OverrideMemSource(
        std::map<std::string, uint64_t, std::less<>>::const_iterator b,
        std::map<std::string, uint64_t, std::less<>>::const_iterator e)
        : it(b), end(e) {}

    std::map<std::string, uint64_t, std::less<>>::const_iterator it;
    std::map<std::string, uint64_t, std::less<>>::const_iterator end;

    [[nodiscard]] bool Valid() const noexcept override { return it != end; }
    [[nodiscard]] std::string_view Key() const noexcept override {
      return it->first;
    }
    void Next() override { ++it; }
  };

  OverrideMemSource mem_src_;
  SpillMergeCursor cursor_;
  bool has_any_ = false;
  Status status_ = Status::Ok();
};

}  // namespace

// =============================================================================
// TxnWriteBuffer::Iterator
// =============================================================================

struct TxnWriteBuffer::Iterator::MergeState {
  struct CommittedMemSource final : SpillMergeCursor::MemorySource {
    ScanDirection dir = ScanDirection::FORWARD;
    const CommittedMap* map = nullptr;
    CommittedMap::const_iterator cur;
    CommittedMap::const_iterator end;
    CommittedMap::const_reverse_iterator rcur;
    CommittedMap::const_reverse_iterator rend;

    [[nodiscard]] bool Valid() const noexcept override {
      return (dir == ScanDirection::FORWARD) ? (cur != end) : (rcur != rend);
    }

    [[nodiscard]] std::string_view Key() const noexcept override {
      return (dir == ScanDirection::FORWARD) ? std::string_view(cur->first)
                                             : std::string_view(rcur->first);
    }

    [[nodiscard]] const InternalCommittedEntry& CurrentEntry() const noexcept {
      return (dir == ScanDirection::FORWARD) ? cur->second : rcur->second;
    }

    void Next() override {
      if (dir == ScanDirection::FORWARD) {
        ++cur;
      } else {
        ++rcur;
      }
    }

    void Seek(std::string_view target_key) override {
      if (dir == ScanDirection::FORWARD && map != nullptr && cur != end &&
          std::string_view(cur->first) < target_key) {
        cur = map->lower_bound(target_key);
      }
    }
  };

  CommittedMemSource mem_source;
  SpillMergeCursor cursor;

  std::string cur_key;
  WriteEntry cur_entry;
  std::optional<uint64_t> cur_conflict_ts;
};

TxnWriteBuffer::Iterator::Iterator() noexcept = default;

TxnWriteBuffer::Iterator::Iterator(const TxnWriteBuffer* owner) noexcept
    : owner_(owner), valid_(false) {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_add(1, std::memory_order_relaxed);
  }
}

TxnWriteBuffer::Iterator::Iterator(const TxnWriteBuffer* owner,
                                   CommittedMap::const_iterator cur,
                                   CommittedMap::const_iterator end,
                                   std::string end_key)
    : owner_(owner),
      dir_(ScanDirection::FORWARD),
      cur_(cur),
      end_(end),
      end_key_(std::move(end_key)) {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_add(1, std::memory_order_relaxed);
  }
  AdvanceMemoryPastErased();
}

TxnWriteBuffer::Iterator::Iterator(const TxnWriteBuffer* owner,
                                   CommittedMap::const_reverse_iterator rcur,
                                   CommittedMap::const_reverse_iterator rend)
    : owner_(owner), dir_(ScanDirection::BACKWARD), rcur_(rcur), rend_(rend) {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_add(1, std::memory_order_relaxed);
  }
  AdvanceMemoryBackwardPastErased();
}

TxnWriteBuffer::Iterator::Iterator(const TxnWriteBuffer* owner,
                                   std::string_view start_key,
                                   std::string_view end_key, ScanDirection dir)
    : owner_(owner),
      dir_(dir),
      end_key_(end_key),
      merge_(std::make_unique<MergeState>()) {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_add(1, std::memory_order_relaxed);
  }

  merge_->mem_source.dir = dir;
  merge_->mem_source.map = &owner->committed_mem_;
  if (dir == ScanDirection::FORWARD) {
    merge_->mem_source.cur = owner->committed_mem_.lower_bound(start_key);
    merge_->mem_source.end = owner->committed_mem_.end();
  } else {
    const auto end_it = end_key.empty()
                            ? owner->committed_mem_.end()
                            : owner->committed_mem_.lower_bound(end_key);
    const auto begin_it = start_key.empty()
                              ? owner->committed_mem_.begin()
                              : owner->committed_mem_.lower_bound(start_key);
    merge_->mem_source.rcur = std::make_reverse_iterator(end_it);
    merge_->mem_source.rend = std::make_reverse_iterator(begin_it);
  }

  merge_->cursor =
      SpillMergeCursor(owner->committed_spill_, MergeOrder::NEWEST_FIRST,
                       start_key, end_key_, &merge_->mem_source, dir);
  if (!merge_->cursor.status().ok()) {
    status_ = merge_->cursor.status();
    valid_ = false;
    return;
  }

  AdvanceMerge();
}

TxnWriteBuffer::Iterator::~Iterator() noexcept {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_sub(1, std::memory_order_relaxed);
  }
}

TxnWriteBuffer::Iterator::Iterator(Iterator&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      dir_(other.dir_),
      cur_(other.cur_),
      end_(other.end_),
      rcur_(other.rcur_),
      rend_(other.rend_),
      end_key_(std::move(other.end_key_)),
      merge_(std::move(other.merge_)),
      valid_(std::exchange(other.valid_, false)),
      status_(std::move(other.status_)) {}

TxnWriteBuffer::Iterator& TxnWriteBuffer::Iterator::operator=(
    Iterator&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_sub(1, std::memory_order_relaxed);
  }
  owner_ = std::exchange(other.owner_, nullptr);
  dir_ = other.dir_;
  cur_ = other.cur_;
  end_ = other.end_;
  rcur_ = other.rcur_;
  rend_ = other.rend_;
  end_key_ = std::move(other.end_key_);
  merge_ = std::move(other.merge_);
  valid_ = std::exchange(other.valid_, false);
  status_ = std::move(other.status_);
  return *this;
}

void TxnWriteBuffer::Iterator::AdvanceMemoryPastErased() {
  valid_ = false;
  while (cur_ != end_) {
    if (!end_key_.empty() && !(cur_->first < end_key_)) {
      cur_ = end_;
      return;
    }
    if (cur_->second.kind != CommittedEntryKind::ERASED) {
      valid_ = true;
      return;
    }
    ++cur_;
  }
}

void TxnWriteBuffer::Iterator::AdvanceMemoryBackwardPastErased() {
  valid_ = false;
  while (rcur_ != rend_) {
    if (rcur_->second.kind != CommittedEntryKind::ERASED) {
      valid_ = true;
      return;
    }
    ++rcur_;
  }
}

void TxnWriteBuffer::Iterator::AdvanceMerge() {
  valid_ = false;
  while (status_.ok() && merge_->cursor.Valid()) {
    // Copy the winning key and entry BEFORE calling `Next()` on the merge
    // cursor because `RunCursor::Next()` mutates `cur_key_` in place.
    const std::string_view top_key = merge_->cursor.Key();
    merge_->cur_key.assign(top_key.data(), top_key.size());
    CommittedEntryKind top_kind = CommittedEntryKind::PUT;

    if (merge_->cursor.IsMemory()) {
      const InternalCommittedEntry& entry = merge_->mem_source.CurrentEntry();
      top_kind = entry.kind;
      merge_->cur_conflict_ts = entry.conflict_ts;
      if (top_kind != CommittedEntryKind::ERASED) {
        merge_->cur_entry = entry.write_entry;
      }
    } else {
      InternalCommittedEntry decoded;
      const Status dec_st = TxnWriteBufferCodec::DecodeCommittedEntry(
          merge_->cursor.Value(), &decoded);
      if (!dec_st.ok()) {
        status_ = dec_st;
        return;
      }
      top_kind = decoded.kind;
      merge_->cur_conflict_ts = decoded.conflict_ts;
      if (top_kind != CommittedEntryKind::ERASED) {
        merge_->cur_entry = std::move(decoded.write_entry);
      }
    }

    // Advance past the winning entry and drain strictly older generations of
    // `merge_->cur_key`.
    merge_->cursor.Next();
    while (merge_->cursor.Valid() && merge_->cursor.Key() == merge_->cur_key) {
      merge_->cursor.Next();
    }
    if (!merge_->cursor.status().ok()) {
      status_ = merge_->cursor.status();
      return;
    }

    if (top_kind == CommittedEntryKind::ERASED) {
      continue;
    }

    valid_ = true;
    return;
  }
}

bool TxnWriteBuffer::Iterator::Valid() const noexcept {
  return valid_ && status_.ok();
}

void TxnWriteBuffer::Iterator::Seek(std::string_view target_key) {
  assert(dir_ == ScanDirection::FORWARD &&
         "TxnWriteBuffer::Iterator::Seek is only supported for FORWARD scans");
  if (!Valid() || dir_ != ScanDirection::FORWARD) {
    return;
  }
  if (target_key <= Key()) {
    return;  // Monotonic no-op
  }
  if (!end_key_.empty() && target_key >= end_key_) {
    valid_ = false;
    return;
  }

  if (merge_ == nullptr) {
    // Unspilled fast path: O(log K) lookup directly in `committed_mem_`.
    cur_ = owner_->committed_mem_.lower_bound(target_key);
    AdvanceMemoryPastErased();
    return;
  }

  // Spilled path: `AdvanceMerge()` eagerly drained `merge_->cursor` ahead of
  // `merge_->cur_key`. Seek the underlying K-Way cursor (a clean no-op if it is
  // already >= target_key) and unconditionally re-run `AdvanceMerge()` to
  // refresh `merge_->cur_key` / `cur_entry` and skip any `ERASED` tombstones.
  merge_->cursor.Seek(target_key);
  if (!merge_->cursor.status().ok()) {
    status_ = merge_->cursor.status();
    valid_ = false;
    return;
  }
  AdvanceMerge();
}

void TxnWriteBuffer::Iterator::Next() {
  if (!Valid()) {
    return;
  }

  if (merge_ != nullptr) {
    AdvanceMerge();
    return;
  }

  if (dir_ == ScanDirection::BACKWARD) {
    ++rcur_;
    AdvanceMemoryBackwardPastErased();
    return;
  }

  ++cur_;
  AdvanceMemoryPastErased();
}

std::string_view TxnWriteBuffer::Iterator::Key() const {
  assert(Valid() &&
         "TxnWriteBuffer::Iterator::Key() called on invalid iterator");
  if (!Valid()) {
    return {};
  }
  if (merge_ != nullptr) {
    return std::string_view(merge_->cur_key);
  }
  return (dir_ == ScanDirection::BACKWARD) ? std::string_view(rcur_->first)
                                           : std::string_view(cur_->first);
}

const WriteEntry& TxnWriteBuffer::Iterator::Entry() const {
  assert(Valid() &&
         "TxnWriteBuffer::Iterator::Entry() called on invalid iterator");
  if (!Valid()) {
    static const WriteEntry kEmptyEntry{};
    return kEmptyEntry;
  }
  if (merge_ != nullptr) {
    return merge_->cur_entry;
  }
  return (dir_ == ScanDirection::BACKWARD) ? rcur_->second.write_entry
                                           : cur_->second.write_entry;
}

std::optional<uint64_t> TxnWriteBuffer::Iterator::ConflictTs() const noexcept {
  if (!Valid()) {
    return std::nullopt;
  }
  if (merge_ != nullptr) {
    return merge_->cur_conflict_ts;
  }
  return (dir_ == ScanDirection::BACKWARD) ? rcur_->second.conflict_ts
                                           : cur_->second.conflict_ts;
}

// =============================================================================
// TxnWriteBuffer
// =============================================================================

TxnWriteBuffer::TxnWriteBuffer(uint64_t txn_id, TxnBufferConfig config,
                               RootMemoryPool* root_pool,
                               SpillEngine* spill_engine)
    : txn_id_(txn_id),
      config_(std::move(config)),
      root_pool_(root_pool),
      spill_engine_(spill_engine) {
  // Spill stores are configured lazily in `EnsureSpillStoresConfigured()` on
  // first spill, eliminating 4 `spill_dir` string copies and
  // 4 `fmt::format` allocations on every read-only and non-spilling OLTP txn.
}

TxnWriteBuffer::~TxnWriteBuffer() noexcept {
  Clear();
}

TxnWriteBuffer::TxnWriteBuffer(TxnWriteBuffer&& other) noexcept
    : txn_id_(other.txn_id_),
      config_(std::move(other.config_)),
      root_pool_(other.root_pool_),
      spill_engine_(other.spill_engine_),
      tracked_resident_bytes_(std::exchange(other.tracked_resident_bytes_, 0)),
      stmt_mem_(std::move(other.stmt_mem_)),
      stmt_mem_bytes_(std::exchange(other.stmt_mem_bytes_, 0)),
      stmt_spill_(std::move(other.stmt_spill_)),
      stmt_payload_bytes_(std::exchange(other.stmt_payload_bytes_, 0)),
      stmt_conflict_ts_overrides_(std::move(other.stmt_conflict_ts_overrides_)),
      stmt_override_mem_bytes_(
          std::exchange(other.stmt_override_mem_bytes_, 0)),
      stmt_override_spill_(std::move(other.stmt_override_spill_)),
      committed_mem_(std::move(other.committed_mem_)),
      committed_mem_bytes_(std::exchange(other.committed_mem_bytes_, 0)),
      committed_spill_(std::move(other.committed_spill_)),
      live_committed_count_(std::exchange(other.live_committed_count_, 0)),
      committed_bytes_(std::exchange(other.committed_bytes_, 0)),
      min_write_conflict_ts_(std::exchange(
          other.min_write_conflict_ts_, std::numeric_limits<uint64_t>::max())),
      undo_mem_(std::move(other.undo_mem_)),
      undo_mem_bytes_(std::exchange(other.undo_mem_bytes_, 0)),
      undo_total_bytes_(std::exchange(other.undo_total_bytes_, 0)),
      undo_spill_(std::move(other.undo_spill_)),
      savepoints_(std::move(other.savepoints_)),
      spill_count_(std::exchange(other.spill_count_, 0)),
      spill_stores_configured_(
          std::exchange(other.spill_stores_configured_, false)),
      stmt_has_meta_writes_(std::exchange(other.stmt_has_meta_writes_, false)),
      committed_meta_write_count_(
          std::exchange(other.committed_meta_write_count_, 0)),
      meta_mutation_epoch_(std::exchange(other.meta_mutation_epoch_, 0)) {
  assert(other.active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "Cannot move TxnWriteBuffer while TxnIterator is active");
}

TxnWriteBuffer& TxnWriteBuffer::operator=(TxnWriteBuffer&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "Cannot overwrite TxnWriteBuffer while TxnIterator is active");
  assert(other.active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "Cannot move TxnWriteBuffer while TxnIterator is active");
  Clear();
  txn_id_ = other.txn_id_;
  config_ = std::move(other.config_);
  root_pool_ = other.root_pool_;
  spill_engine_ = other.spill_engine_;
  tracked_resident_bytes_ = std::exchange(other.tracked_resident_bytes_, 0);
  stmt_mem_ = std::move(other.stmt_mem_);
  stmt_mem_bytes_ = std::exchange(other.stmt_mem_bytes_, 0);
  stmt_spill_ = std::move(other.stmt_spill_);
  stmt_payload_bytes_ = std::exchange(other.stmt_payload_bytes_, 0);
  stmt_conflict_ts_overrides_ = std::move(other.stmt_conflict_ts_overrides_);
  stmt_override_mem_bytes_ = std::exchange(other.stmt_override_mem_bytes_, 0);
  stmt_override_spill_ = std::move(other.stmt_override_spill_);
  committed_mem_ = std::move(other.committed_mem_);
  committed_mem_bytes_ = std::exchange(other.committed_mem_bytes_, 0);
  committed_spill_ = std::move(other.committed_spill_);
  live_committed_count_ = std::exchange(other.live_committed_count_, 0);
  committed_bytes_ = std::exchange(other.committed_bytes_, 0);
  min_write_conflict_ts_ = std::exchange(other.min_write_conflict_ts_,
                                         std::numeric_limits<uint64_t>::max());
  undo_mem_ = std::move(other.undo_mem_);
  undo_mem_bytes_ = std::exchange(other.undo_mem_bytes_, 0);
  undo_total_bytes_ = std::exchange(other.undo_total_bytes_, 0);
  undo_spill_ = std::move(other.undo_spill_);
  savepoints_ = std::move(other.savepoints_);
  spill_count_ = std::exchange(other.spill_count_, 0);
  spill_stores_configured_ =
      std::exchange(other.spill_stores_configured_, false);
  stmt_has_meta_writes_ = std::exchange(other.stmt_has_meta_writes_, false);
  committed_meta_write_count_ =
      std::exchange(other.committed_meta_write_count_, 0);
  meta_mutation_epoch_ = std::exchange(other.meta_mutation_epoch_, 0);
  return *this;
}

void TxnWriteBuffer::EnsureSpillStoresConfigured() noexcept {
  if (spill_stores_configured_) {
    return;
  }
  stmt_spill_.Configure(config_.spill_dir, fmt::format("txn_{}_stmt", txn_id_),
                        spill_engine_);
  stmt_override_spill_.Configure(
      config_.spill_dir, fmt::format("txn_{}_stmt_ts", txn_id_), spill_engine_);
  committed_spill_.Configure(config_.spill_dir,
                             fmt::format("txn_{}_committed", txn_id_),
                             spill_engine_);
  undo_spill_.Configure(config_.spill_dir, fmt::format("txn_{}_undo", txn_id_),
                        spill_engine_);
  spill_stores_configured_ = true;
}

Status TxnWriteBuffer::CheckMaxWriteCap(size_t base_stmt_bytes,
                                        size_t new_entry_bytes) const {
  if (config_.max_write_bytes == 0) {
    return Status::Ok();
  }
  const uint64_t base_total =
      static_cast<uint64_t>(committed_bytes_) + base_stmt_bytes;
  if (base_total > config_.max_write_bytes ||
      new_entry_bytes > config_.max_write_bytes - base_total) {
    return Status::Errorf(SqlState::CONFIGURATION_LIMIT_EXCEEDED,
                          "transaction write buffer exceeded "
                          "txn_max_write_bytes limit ({} bytes)",
                          config_.max_write_bytes);
  }
  return Status::Ok();
}

uint64_t TxnWriteBuffer::EffectiveSpillThresholdBytes() const noexcept {
  if (config_.spill_bytes == 0) {
    return 0;
  }

  // Cooperatively tighten per-transaction spill thresholds when aggregate
  // `RootMemoryPool` resident RAM reaches 50% of `MaxQueryMemoryBytes()` so
  // concurrent bulk writers flush early rather than starving query memory.
  // Always clamped `<= config_.spill_bytes` so tiny configured thresholds are
  // never inflated.
  if (root_pool_ != nullptr && root_pool_->MaxQueryMemoryBytes() > 0u &&
      root_pool_->TotalTrackedBytes() >=
          (root_pool_->MaxQueryMemoryBytes() / 2u)) {
    constexpr uint64_t kTightFloor = 256ULL * 1024ULL;
    return std::min<uint64_t>(
        config_.spill_bytes,
        std::max<uint64_t>(kTightFloor, config_.spill_bytes / 4u));
  }
  return config_.spill_bytes;
}

void TxnWriteBuffer::SyncGlobalMemoryAccounting() noexcept {
  if (root_pool_ == nullptr) {
    tracked_resident_bytes_ = 0;
    return;
  }

  const size_t cur = stmt_mem_bytes_ + stmt_override_mem_bytes_ +
                     committed_mem_bytes_ + undo_mem_bytes_;
  if (cur > tracked_resident_bytes_) {
    root_pool_->ForceReserve(
        static_cast<uint64_t>(cur - tracked_resident_bytes_),
        MemoryPoolKind::TXN_WRITE);
  } else if (tracked_resident_bytes_ > cur) {
    root_pool_->Release(static_cast<uint64_t>(tracked_resident_bytes_ - cur),
                        MemoryPoolKind::TXN_WRITE);
  }
  tracked_resident_bytes_ = cur;
}

Status TxnWriteBuffer::MaybeSpillStatement() {
  const uint64_t threshold = EffectiveSpillThresholdBytes();
  if (threshold == 0) {
    return Status::Ok();
  }

  // Phase-restricted spilling: during active statement execution, ONLY flush
  // statement tiers so live `TxnIterator`s reading `committed_mem_` /
  // `committed_spill_` are never invalidated.
  while ((stmt_mem_bytes_ + stmt_override_mem_bytes_) >= threshold) {
    if (!stmt_mem_.empty() && (stmt_mem_bytes_ >= stmt_override_mem_bytes_ ||
                               stmt_conflict_ts_overrides_.empty())) {
      if (Status st = FlushStmt(); !st.ok()) {
        return st;
      }
    } else if (!stmt_conflict_ts_overrides_.empty()) {
      if (Status st = FlushStmtOverrides(); !st.ok()) {
        return st;
      }
    } else {
      break;
    }
  }
  return Status::Ok();
}

Status TxnWriteBuffer::MaybeSpillBoundary() {
  const uint64_t threshold = EffectiveSpillThresholdBytes();
  if (threshold == 0) {
    return Status::Ok();
  }

  while ((committed_mem_bytes_ + undo_mem_bytes_) >= threshold) {
    if (!committed_mem_.empty() &&
        (committed_mem_bytes_ >= undo_mem_bytes_ || undo_mem_.empty())) {
      if (Status st = FlushCommitted(); !st.ok()) {
        return st;
      }
    } else if (!undo_mem_.empty()) {
      if (Status st = FlushUndo(); !st.ok()) {
        return st;
      }
    } else {
      break;
    }
  }
  return Status::Ok();
}

Status TxnWriteBuffer::FlushStmt() {
  if (stmt_mem_.empty()) {
    return Status::Ok();
  }
  EnsureSpillStoresConfigured();

  auto it = stmt_mem_.begin();
  std::string encoded_val;
  Status append_st = stmt_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == stmt_mem_.end()) {
          return false;
        }
        encoded_val = TxnWriteBufferCodec::EncodeStmtEntry(it->second);
        *out_key = it->first;
        *out_val = encoded_val;
        ++it;
        return true;
      });
  if (!append_st.ok()) {
    return append_st;
  }

  stmt_mem_.clear();
  stmt_mem_bytes_ = 0;
  SyncGlobalMemoryAccounting();
  ++spill_count_;

  if (stmt_spill_.RunCount() >= SortedSpillFile::kMaxRunsBeforeCompaction) {
    Status compact_err = Status::Ok();
    Status compact_st =
        stmt_spill_.CompactRuns([&](std::string_view existing_val,
                                    std::string_view newer_val) -> std::string {
          WriteEntry existing;
          WriteEntry newer;
          if (Status s1 =
                  TxnWriteBufferCodec::DecodeStmtEntry(existing_val, &existing);
              !s1.ok()) {
            compact_err = std::move(s1);
            return {};
          }
          if (Status s2 =
                  TxnWriteBufferCodec::DecodeStmtEntry(newer_val, &newer);
              !s2.ok()) {
            compact_err = std::move(s2);
            return {};
          }
          return TxnWriteBufferCodec::EncodeStmtEntry(
              MergeStatementEntry(&existing, std::move(newer)));
        });
    if (!compact_err.ok()) {
      return compact_err;
    }
    if (!compact_st.ok()) {
      return compact_st;
    }
  }

  return Status::Ok();
}

Status TxnWriteBuffer::FlushStmtOverrides() {
  if (stmt_conflict_ts_overrides_.empty()) {
    return Status::Ok();
  }
  EnsureSpillStoresConfigured();

  auto it = stmt_conflict_ts_overrides_.begin();
  std::string encoded_val;
  Status append_st = stmt_override_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == stmt_conflict_ts_overrides_.end()) {
          return false;
        }
        encoded_val = EncodeU64LeString(it->second);
        *out_key = it->first;
        *out_val = encoded_val;
        ++it;
        return true;
      });
  if (!append_st.ok()) {
    return append_st;
  }

  stmt_conflict_ts_overrides_.clear();
  stmt_override_mem_bytes_ = 0;
  SyncGlobalMemoryAccounting();
  ++spill_count_;

  if (stmt_override_spill_.RunCount() >=
      SortedSpillFile::kMaxRunsBeforeCompaction) {
    Status compact_err = Status::Ok();
    Status compact_st = stmt_override_spill_.CompactRuns(
        [&](std::string_view existing_val,
            std::string_view newer_val) -> std::string {
          if (existing_val.size() != sizeof(uint64_t) ||
              newer_val.size() != sizeof(uint64_t)) {
            compact_err = Status::Error(
                SqlState::INTERNAL_ERROR,
                "corrupted statement conflict_ts override during compaction");
            return {};
          }
          const uint64_t a = binary_codec::DecodeU64Le(existing_val.data());
          const uint64_t b = binary_codec::DecodeU64Le(newer_val.data());
          return EncodeU64LeString(std::max(a, b));
        });
    if (!compact_err.ok()) {
      return compact_err;
    }
    if (!compact_st.ok()) {
      return compact_st;
    }
  }

  return Status::Ok();
}

Status TxnWriteBuffer::FlushCommitted() {
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "FlushCommitted called while TxnIterator is active");
  if (committed_mem_.empty()) {
    return Status::Ok();
  }
  EnsureSpillStoresConfigured();

  auto it = committed_mem_.begin();
  std::string encoded_val;
  Status append_st = committed_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == committed_mem_.end()) {
          return false;
        }
        encoded_val = TxnWriteBufferCodec::EncodeCommittedEntry(it->second);
        *out_key = it->first;
        *out_val = encoded_val;
        ++it;
        return true;
      });
  if (!append_st.ok()) {
    return append_st;
  }

  committed_mem_.clear();
  committed_mem_bytes_ = 0;
  SyncGlobalMemoryAccounting();
  ++spill_count_;

  if (committed_spill_.RunCount() >=
      SortedSpillFile::kMaxRunsBeforeCompaction) {
    // Because every write into `committed_mem_` is pre-merged against older
    // runs and `CompactRuns` merges ALL runs into one, newest wins (`merge_fn =
    // nullptr`) and `ERASED` markers can be stripped completely (`drop_fn`).
    Status compact_err = Status::Ok();
    Status compact_st = committed_spill_.CompactRuns(
        /*merge_fn=*/nullptr,
        /*drop_fn=*/[&](std::string_view val) -> bool {
          CommittedEntryKind kind{};
          if (Status st = TxnWriteBufferCodec::DecodeCommittedHeader(
                  val, &kind, nullptr, nullptr, nullptr);
              !st.ok()) {
            compact_err = std::move(st);
            return false;
          }
          return kind == CommittedEntryKind::ERASED;
        });
    if (!compact_err.ok()) {
      return compact_err;
    }
    if (!compact_st.ok()) {
      return compact_st;
    }
  }

  return Status::Ok();
}

Status TxnWriteBuffer::FlushUndo() {
  if (undo_mem_.empty()) {
    return Status::Ok();
  }
  EnsureSpillStoresConfigured();

  std::string serialized_chunk;
  if (Status st =
          TxnWriteBufferCodec::EncodeUndoChunk(undo_mem_, &serialized_chunk);
      !st.ok()) {
    return st;
  }

  if (Status st = undo_spill_.PushChunk(serialized_chunk, undo_mem_.size());
      !st.ok()) {
    return st;
  }

  undo_mem_.clear();
  undo_mem_bytes_ = 0;
  SyncGlobalMemoryAccounting();
  ++spill_count_;
  return Status::Ok();
}

Status TxnWriteBuffer::PopUndoChunk() {
  std::string chunk;
  size_t count = 0;
  if (Status st = undo_spill_.PopChunk(&chunk, &count); !st.ok()) {
    return st;
  }
  Status st = TxnWriteBufferCodec::DecodeUndoChunk(chunk, count, &undo_mem_,
                                                   &undo_mem_bytes_);
  SyncGlobalMemoryAccounting();
  return st;
}

Result<std::optional<TxnWriteBuffer::InternalCommittedEntry>>
TxnWriteBuffer::FindCommittedInternal(std::string_view logical_key) const {
  if (const auto it = committed_mem_.find(logical_key);
      it != committed_mem_.end()) {
    if (it->second.kind == CommittedEntryKind::ERASED) {
      return std::optional<InternalCommittedEntry>{std::nullopt};
    }
    return std::optional<InternalCommittedEntry>{it->second};
  }

  if (!committed_spill_.HasRuns()) {
    return std::optional<InternalCommittedEntry>{std::nullopt};
  }

  auto spilled = committed_spill_.FindNewest(logical_key);
  if (!spilled.ok()) {
    return spilled.status();
  }
  if (!spilled.value().has_value()) {
    return std::optional<InternalCommittedEntry>{std::nullopt};
  }

  InternalCommittedEntry decoded;
  if (Status st =
          TxnWriteBufferCodec::DecodeCommittedEntry(*spilled.value(), &decoded);
      !st.ok()) {
    return st;
  }
  if (decoded.kind == CommittedEntryKind::ERASED) {
    return std::optional<InternalCommittedEntry>{std::nullopt};
  }
  return std::optional<InternalCommittedEntry>{std::move(decoded)};
}

Status TxnWriteBuffer::BufferPut(std::string logical_key,
                                 std::string encoded_value,
                                 WriteIntent intent) {
  const bool is_meta = IsMetaLogicalKey(logical_key);
  WriteEntry incoming{
      /*is_delete=*/false,
      intent,
      std::move(encoded_value),
  };

  auto it = stmt_mem_.find(logical_key);
  if (it != stmt_mem_.end()) {
    const size_t old_payload =
        TxnWriteBufferCodec::EntryEstimatedBytes(it->first, it->second);
    const size_t new_payload =
        TxnWriteBufferCodec::EntryEstimatedBytes(it->first, incoming);
    assert(stmt_payload_bytes_ >= old_payload &&
           "stmt_payload_bytes_ underflow on BufferPut overwrite");
    const size_t base_stmt = stmt_payload_bytes_ - old_payload;
    if (Status cap_st = CheckMaxWriteCap(base_stmt, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t old_mem =
        TxnWriteBufferCodec::StmtMemEntryBytes(it->first, it->second);
    it->second = MergeStatementEntry(&it->second, std::move(incoming));
    const size_t new_mem =
        TxnWriteBufferCodec::StmtMemEntryBytes(it->first, it->second);
    assert(stmt_mem_bytes_ >= old_mem &&
           "stmt_mem_bytes_ underflow on BufferPut overwrite");
    stmt_mem_bytes_ = (stmt_mem_bytes_ - old_mem) + new_mem;
    stmt_payload_bytes_ = base_stmt + new_payload;
  } else {
    const size_t new_payload =
        TxnWriteBufferCodec::EntryEstimatedBytes(logical_key, incoming);
    if (Status cap_st = CheckMaxWriteCap(stmt_payload_bytes_, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t new_mem =
        TxnWriteBufferCodec::StmtMemEntryBytes(logical_key, incoming);
    stmt_mem_.emplace(std::move(logical_key), std::move(incoming));
    stmt_mem_bytes_ += new_mem;
    stmt_payload_bytes_ += new_payload;
  }

  if (is_meta) {
    stmt_has_meta_writes_ = true;
    ++meta_mutation_epoch_;
  }
  SyncGlobalMemoryAccounting();
  return MaybeSpillStatement();
}

Status TxnWriteBuffer::BufferDelete(std::string logical_key) {
  const bool is_meta = IsMetaLogicalKey(logical_key);
  // Under RocksDB UDT, deletions are persisted via `WriteBatch::Delete(cf, key,
  // ts)` rather than sentinel value bytes, so buffered deletes carry an empty
  // value payload.
  WriteEntry tombstone{
      /*is_delete=*/true,
      WriteIntent::UPDATE_OR_DELETE,
      std::string{},
  };

  auto it = stmt_mem_.find(logical_key);
  if (it != stmt_mem_.end()) {
    const size_t old_payload =
        TxnWriteBufferCodec::EntryEstimatedBytes(it->first, it->second);
    const size_t new_payload =
        TxnWriteBufferCodec::EntryEstimatedBytes(it->first, tombstone);
    assert(stmt_payload_bytes_ >= old_payload &&
           "stmt_payload_bytes_ underflow on BufferDelete overwrite");
    const size_t base_stmt = stmt_payload_bytes_ - old_payload;
    if (Status cap_st = CheckMaxWriteCap(base_stmt, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t old_mem =
        TxnWriteBufferCodec::StmtMemEntryBytes(it->first, it->second);
    const size_t new_mem =
        TxnWriteBufferCodec::StmtMemEntryBytes(it->first, tombstone);
    assert(stmt_mem_bytes_ >= old_mem &&
           "stmt_mem_bytes_ underflow on BufferDelete overwrite");
    it->second = std::move(tombstone);
    stmt_mem_bytes_ = (stmt_mem_bytes_ - old_mem) + new_mem;
    stmt_payload_bytes_ = base_stmt + new_payload;
  } else {
    const size_t new_payload =
        TxnWriteBufferCodec::EntryEstimatedBytes(logical_key, tombstone);
    if (Status cap_st = CheckMaxWriteCap(stmt_payload_bytes_, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t new_mem =
        TxnWriteBufferCodec::StmtMemEntryBytes(logical_key, tombstone);
    stmt_mem_.emplace(std::move(logical_key), std::move(tombstone));
    stmt_mem_bytes_ += new_mem;
    stmt_payload_bytes_ += new_payload;
  }

  if (is_meta) {
    stmt_has_meta_writes_ = true;
    ++meta_mutation_epoch_;
  }
  SyncGlobalMemoryAccounting();
  return MaybeSpillStatement();
}

Status TxnWriteBuffer::ApplyMetaPut(const std::string& logical_key,
                                    std::string encoded_value) {
  assert(IsMetaLogicalKey(logical_key) &&
         "ApplyMetaPut requires a KeyCodec::kMetaPrefix (0x03) key");
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "ApplyMetaPut called while TxnIterator is active");

  WriteEntry incoming{
      /*is_delete=*/false,
      WriteIntent::UPDATE_OR_DELETE,
      std::move(encoded_value),
  };
  return PromoteStatementEntry(
      logical_key, std::move(incoming),
      /*override_ts=*/std::nullopt, min_write_conflict_ts_,
      IsolationLevel::REPEATABLE_READ, min_write_conflict_ts_);
}

Status TxnWriteBuffer::ApplyMetaDelete(const std::string& logical_key) {
  assert(IsMetaLogicalKey(logical_key) &&
         "ApplyMetaDelete requires a KeyCodec::kMetaPrefix (0x03) key");
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "ApplyMetaDelete called while TxnIterator is active");

  WriteEntry tombstone{
      /*is_delete=*/true,
      WriteIntent::UPDATE_OR_DELETE,
      std::string{},
  };
  return PromoteStatementEntry(
      logical_key, std::move(tombstone),
      /*override_ts=*/std::nullopt, min_write_conflict_ts_,
      IsolationLevel::REPEATABLE_READ, min_write_conflict_ts_);
}

Status TxnWriteBuffer::ForEachMetaWriteIncludingStatement(
    const std::function<bool(std::string_view, const WriteEntry&)>& fn) const {
  if (!fn || !HasMetaWrites()) {
    return Status::Ok();
  }

  const std::string meta_start = KeyCodec::EncodeMetaPrefix();
  const std::string meta_end = KeyCodec::EncodeMetaPrefixUpperBound();
  IncludingStatementIterator it =
      NewIncludingStatementIterator(meta_start, meta_end);
  while (it.Valid()) {
    if (!fn(it.Key(), it.Entry())) {
      break;
    }
    it.Next();
  }
  return it.status();
}

Result<bool> TxnWriteBuffer::HasPendingStatementWrite(
    std::string_view logical_key) const {
  if (stmt_mem_.find(logical_key) != stmt_mem_.end()) {
    return true;
  }
  if (!stmt_spill_.HasRuns()) {
    return false;
  }
  return stmt_spill_.Contains(logical_key);
}

Result<PendingWriteKind> TxnWriteBuffer::GetPendingStatementWriteState(
    std::string_view logical_key) const {
  if (const auto it = stmt_mem_.find(logical_key); it != stmt_mem_.end()) {
    return (it->second.is_delete || IsColdDeleteIntent(it->second.intent))
               ? PendingWriteKind::DELETE
               : PendingWriteKind::PUT;
  }

  if (!stmt_spill_.HasRuns()) {
    return PendingWriteKind::NONE;
  }

  auto spilled = stmt_spill_.FindNewest(logical_key);
  if (!spilled.ok()) {
    return spilled.status();
  }
  if (!spilled.value().has_value()) {
    return PendingWriteKind::NONE;
  }

  WriteEntry decoded;
  if (Status st =
          TxnWriteBufferCodec::DecodeStmtEntry(*spilled.value(), &decoded);
      !st.ok()) {
    return st;
  }
  return (decoded.is_delete || IsColdDeleteIntent(decoded.intent))
             ? PendingWriteKind::DELETE
             : PendingWriteKind::PUT;
}

Status TxnWriteBuffer::RecordReadCommittedConflictTs(
    std::string_view logical_key, uint64_t conflict_ts) {
  const auto it = stmt_conflict_ts_overrides_.find(logical_key);
  if (it != stmt_conflict_ts_overrides_.end()) {
    it->second = std::max(it->second, conflict_ts);
    return Status::Ok();
  }

  const size_t add_mem =
      TxnWriteBufferCodec::OverrideMemEntryBytes(logical_key);
  stmt_conflict_ts_overrides_.emplace(std::string(logical_key), conflict_ts);
  stmt_override_mem_bytes_ += add_mem;
  SyncGlobalMemoryAccounting();
  return MaybeSpillStatement();
}

Status TxnWriteBuffer::PromoteStatementEntry(
    const std::string& key, WriteEntry entry,
    std::optional<uint64_t> override_ts, uint64_t stmt_read_ts,
    IsolationLevel iso, uint64_t pre_stmt_min_ts) {
  const uint64_t eff_ts = override_ts.has_value()
                              ? std::max(stmt_read_ts, *override_ts)
                              : stmt_read_ts;

  auto prior_res = FindCommittedInternal(key);
  if (!prior_res.ok()) {
    return prior_res.status();
  }
  std::optional<InternalCommittedEntry> prior = std::move(prior_res).value();
  const bool had_live = prior.has_value();
  const size_t prior_est_bytes =
      had_live
          ? TxnWriteBufferCodec::EntryEstimatedBytes(key, prior->write_entry)
          : 0;

  WriteEntry merged_we = MergeStatementEntry(
      had_live ? &prior->write_entry : nullptr, std::move(entry));

  InternalCommittedEntry next_entry;
  next_entry.kind = merged_we.is_delete ? CommittedEntryKind::DELETE
                                        : CommittedEntryKind::PUT;
  if (had_live && prior->conflict_ts.has_value()) {
    next_entry.conflict_ts = prior->conflict_ts;
  } else if (iso == IsolationLevel::READ_COMMITTED) {
    next_entry.conflict_ts = eff_ts;
  }
  next_entry.write_entry = std::move(merged_we);

  // Capture undo record and enforce `2 * max_write_bytes` undo ceiling BEFORE
  // mutating `committed_` or `undo_mem_`.
  if (!savepoints_.empty()) {
    UndoRecord rec;
    rec.key = key;
    rec.prev_entry = std::move(prior);
    rec.prev_min_write_conflict_ts = pre_stmt_min_ts;

    const size_t rec_ser = TxnWriteBufferCodec::SerializedUndoRecordSize(rec);
    if (config_.max_write_bytes > 0) {
      constexpr uint64_t kMaxHalfU64 = std::numeric_limits<uint64_t>::max() / 2;
      const uint64_t undo_cap = (config_.max_write_bytes > kMaxHalfU64)
                                    ? std::numeric_limits<uint64_t>::max()
                                    : (2ULL * config_.max_write_bytes);
      if (undo_total_bytes_ > undo_cap ||
          rec_ser > undo_cap - undo_total_bytes_) {
        return Status::Errorf(
            SqlState::CONFIGURATION_LIMIT_EXCEEDED,
            "transaction savepoint undo log exceeded limit ({} bytes)",
            undo_cap);
      }
    }

    const size_t rec_mem = TxnWriteBufferCodec::UndoMemRecordBytes(rec);
    undo_mem_.push_back(std::move(rec));
    undo_mem_bytes_ += rec_mem;
    undo_total_bytes_ += rec_ser;
  }

  const size_t next_est_bytes =
      TxnWriteBufferCodec::EntryEstimatedBytes(key, next_entry.write_entry);
  const size_t next_mem_bytes =
      TxnWriteBufferCodec::CommittedMemEntryBytes(key, next_entry);

  auto mem_it = committed_mem_.find(key);
  if (mem_it != committed_mem_.end()) {
    const size_t old_mem_bytes = TxnWriteBufferCodec::CommittedMemEntryBytes(
        mem_it->first, mem_it->second);
    assert(committed_mem_bytes_ >= old_mem_bytes &&
           "committed_mem_bytes_ underflow on overwrite");
    committed_mem_bytes_ =
        (committed_mem_bytes_ - old_mem_bytes) + next_mem_bytes;
    mem_it->second = std::move(next_entry);
  } else {
    committed_mem_bytes_ += next_mem_bytes;
    committed_mem_.emplace(key, std::move(next_entry));
  }

  assert(committed_bytes_ >= prior_est_bytes &&
         "committed_bytes_ underflow on CommitStatement overwrite");
  committed_bytes_ = (committed_bytes_ - prior_est_bytes) + next_est_bytes;
  if (!had_live) {
    ++live_committed_count_;
    if (IsMetaLogicalKey(key)) {
      ++committed_meta_write_count_;
    }
  }
  if (IsMetaLogicalKey(key)) {
    ++meta_mutation_epoch_;
  }

  SyncGlobalMemoryAccounting();
  return MaybeSpillBoundary();
}

Status TxnWriteBuffer::CommitStatement(uint64_t stmt_read_ts,
                                       IsolationLevel iso) {
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "CommitStatement called while TxnIterator is active");

  if (stmt_mem_.empty() && !stmt_spill_.HasRuns()) {
    // Clear statement-scoped EPQ overrides even for write-free statements such
    // as `SELECT ... FOR UPDATE` so overrides never leak into the next query.
    stmt_conflict_ts_overrides_.clear();
    stmt_override_mem_bytes_ = 0;
    stmt_override_spill_.Reset();
    stmt_payload_bytes_ = 0;
    SyncGlobalMemoryAccounting();
    return Status::Ok();
  }

  // Capture pre-statement GC watermark and undo position BEFORE applying any
  // statement mutation so any mid-promotion failure (53400 undo cap or spill
  // I/O error) unwinds atomically when savepoints are active.
  const uint64_t pre_stmt_min_ts = min_write_conflict_ts_;
  const size_t pre_stmt_undo_pos = UndoLogSize();
  min_write_conflict_ts_ = std::min(min_write_conflict_ts_, stmt_read_ts);

  auto abort_partial_commit = [&](const Status& err) -> Status {
    if (!savepoints_.empty()) {
      const Status unwind_st = UnwindUndoTo(pre_stmt_undo_pos);
      LogIfError(LogComp::TXN, LogLevel::ERROR,
                 "txn_write_buffer_unwind_failed", unwind_st,
                 KV("target_undo_pos", pre_stmt_undo_pos));
      if (live_committed_count_ == 0) {
        committed_mem_.clear();
        committed_mem_bytes_ = 0;
        committed_spill_.Reset();
        SyncGlobalMemoryAccounting();
      } else if (err.sql_state() == SqlState::CONFIGURATION_LIMIT_EXCEEDED) {
        const Status spill_st = MaybeSpillBoundary();
        LogIfError(LogComp::TXN, LogLevel::WARN,
                   "txn_write_buffer_spill_boundary_failed", spill_st);
      }
    }
    min_write_conflict_ts_ = pre_stmt_min_ts;
    RollbackStatement();
    return err;
  };

  StmtOverrideCursor override_cursor(stmt_conflict_ts_overrides_,
                                     stmt_override_spill_);
  if (!override_cursor.status().ok()) {
    return abort_partial_commit(override_cursor.status());
  }

  if (!stmt_spill_.HasRuns()) {
    for (auto& [key, entry] : stmt_mem_) {
      Status ov_st = Status::Ok();
      std::optional<uint64_t> ov_ts =
          override_cursor.TakeOverrideFor(key, &ov_st);
      if (!ov_st.ok()) {
        return abort_partial_commit(ov_st);
      }

      if (Status st = PromoteStatementEntry(key, std::move(entry), ov_ts,
                                            stmt_read_ts, iso, pre_stmt_min_ts);
          !st.ok()) {
        return abort_partial_commit(st);
      }
    }
  } else {
    // K-Way merge across `stmt_spill_` runs + `stmt_mem_` in ascending key
    // order, folding duplicate keys oldest-to-newest (`run_0 -> ... ->
    // stmt_mem_`) to compute the net statement mutation per key.
    StmtEntryCursor entry_cursor(&stmt_mem_, stmt_spill_);
    if (!entry_cursor.status().ok()) {
      return abort_partial_commit(entry_cursor.status());
    }

    std::string cur_key;
    WriteEntry acc_entry;
    Status entry_st = Status::Ok();
    while (entry_cursor.NextKey(&cur_key, &acc_entry, &entry_st)) {
      Status ov_st = Status::Ok();
      std::optional<uint64_t> ov_ts =
          override_cursor.TakeOverrideFor(cur_key, &ov_st);
      if (!ov_st.ok()) {
        return abort_partial_commit(ov_st);
      }

      if (Status st =
              PromoteStatementEntry(cur_key, std::move(acc_entry), ov_ts,
                                    stmt_read_ts, iso, pre_stmt_min_ts);
          !st.ok()) {
        return abort_partial_commit(st);
      }
    }
    if (!entry_st.ok()) {
      return abort_partial_commit(entry_st);
    }
  }

  RollbackStatement();
  if (Status st = MaybeSpillBoundary(); !st.ok()) {
    return st;
  }
  assert((live_committed_count_ > 0 || committed_bytes_ == 0) &&
         "committed_bytes_ must be zero when live committed state is empty");
  return Status::Ok();
}

void TxnWriteBuffer::RollbackStatement() noexcept {
  stmt_mem_.clear();
  stmt_mem_bytes_ = 0;
  stmt_spill_.Reset();
  stmt_conflict_ts_overrides_.clear();
  stmt_override_mem_bytes_ = 0;
  stmt_override_spill_.Reset();
  stmt_payload_bytes_ = 0;
  if (stmt_has_meta_writes_) {
    stmt_has_meta_writes_ = false;
    ++meta_mutation_epoch_;
  }
  SyncGlobalMemoryAccounting();
}

void TxnWriteBuffer::Savepoint(std::string name) {
  savepoints_.push_back(SavepointEntry{
      std::move(name),
      UndoLogSize(),
      min_write_conflict_ts_,
  });
}

Status TxnWriteBuffer::UnwindUndoTo(size_t target_undo_pos) {
  struct SyncGuard {
    TxnWriteBuffer* self;
    ~SyncGuard() noexcept { self->SyncGlobalMemoryAccounting(); }
  } sync_guard{this};

  while (UndoLogSize() > target_undo_pos) {
    if (undo_mem_.empty()) {
      if (Status st = PopUndoChunk(); !st.ok()) {
        return st;
      }
    }

    UndoRecord rec = std::move(undo_mem_.back());
    undo_mem_.pop_back();
    const size_t rec_mem = TxnWriteBufferCodec::UndoMemRecordBytes(rec);
    const size_t rec_ser = TxnWriteBufferCodec::SerializedUndoRecordSize(rec);
    assert(undo_mem_bytes_ >= rec_mem &&
           "undo_mem_bytes_ underflow during unwind");
    assert(undo_total_bytes_ >= rec_ser &&
           "undo_total_bytes_ underflow during unwind");
    undo_mem_bytes_ -= rec_mem;
    undo_total_bytes_ -= rec_ser;

    auto mem_it = committed_mem_.find(rec.key);
    if (mem_it != committed_mem_.end()) {
      assert(mem_it->second.kind != CommittedEntryKind::ERASED &&
             "UndoRecord key cannot currently be ERASED");
      const size_t cur_est = TxnWriteBufferCodec::EntryEstimatedBytes(
          mem_it->first, mem_it->second.write_entry);
      assert(committed_bytes_ >= cur_est &&
             "committed_bytes_ underflow during savepoint rollback");
      committed_bytes_ -= cur_est;
    } else if (committed_spill_.HasRuns()) {
      auto spilled = committed_spill_.FindNewest(rec.key);
      if (!spilled.ok()) {
        return spilled.status();
      }
      assert(spilled.value().has_value() &&
             "UndoRecord key missing from committed_spill_ during rollback");
      if (spilled.value().has_value()) {
        InternalCommittedEntry decoded;
        if (Status st = TxnWriteBufferCodec::DecodeCommittedEntry(
                *spilled.value(), &decoded);
            !st.ok()) {
          return st;
        }
        assert(decoded.kind != CommittedEntryKind::ERASED &&
               "UndoRecord spilled key cannot currently be ERASED");
        const size_t cur_est = TxnWriteBufferCodec::EntryEstimatedBytes(
            rec.key, decoded.write_entry);
        assert(committed_bytes_ >= cur_est &&
               "committed_bytes_ underflow during savepoint rollback");
        committed_bytes_ -= cur_est;
      }
    } else {
      assert(false &&
             "UndoRecord key missing from committed state during rollback");
    }

    if (rec.prev_entry.has_value()) {
      const size_t prev_est = TxnWriteBufferCodec::EntryEstimatedBytes(
          rec.key, rec.prev_entry->write_entry);
      committed_bytes_ += prev_est;
      const size_t next_mem_bytes =
          TxnWriteBufferCodec::CommittedMemEntryBytes(rec.key, *rec.prev_entry);
      if (mem_it != committed_mem_.end()) {
        const size_t old_mem_bytes =
            TxnWriteBufferCodec::CommittedMemEntryBytes(mem_it->first,
                                                        mem_it->second);
        assert(committed_mem_bytes_ >= old_mem_bytes);
        committed_mem_bytes_ =
            (committed_mem_bytes_ - old_mem_bytes) + next_mem_bytes;
        mem_it->second = std::move(*rec.prev_entry);
      } else {
        committed_mem_bytes_ += next_mem_bytes;
        committed_mem_.emplace(rec.key, std::move(*rec.prev_entry));
      }
    } else {
      assert(live_committed_count_ > 0 &&
             "live_committed_count_ underflow during savepoint rollback");
      --live_committed_count_;
      if (IsMetaLogicalKey(rec.key)) {
        assert(committed_meta_write_count_ > 0 &&
               "committed_meta_write_count_ underflow during savepoint "
               "rollback");
        --committed_meta_write_count_;
      }
      if (!committed_spill_.HasRuns()) {
        if (mem_it != committed_mem_.end()) {
          const size_t old_mem_bytes =
              TxnWriteBufferCodec::CommittedMemEntryBytes(mem_it->first,
                                                          mem_it->second);
          assert(committed_mem_bytes_ >= old_mem_bytes);
          committed_mem_bytes_ -= old_mem_bytes;
          committed_mem_.erase(mem_it);
        }
      } else {
        // An older spilled run may hold an entry for `rec.key` (or `rec.key`
        // might only exist in older runs if flushed earlier), so write an
        // `ERASED` tombstone into `committed_mem_` to shadow all older runs.
        InternalCommittedEntry erased;
        erased.kind = CommittedEntryKind::ERASED;
        const size_t next_mem_bytes =
            TxnWriteBufferCodec::CommittedMemEntryBytes(rec.key, erased);
        if (mem_it != committed_mem_.end()) {
          const size_t old_mem_bytes =
              TxnWriteBufferCodec::CommittedMemEntryBytes(mem_it->first,
                                                          mem_it->second);
          assert(committed_mem_bytes_ >= old_mem_bytes);
          committed_mem_bytes_ =
              (committed_mem_bytes_ - old_mem_bytes) + next_mem_bytes;
          mem_it->second = std::move(erased);
        } else {
          committed_mem_bytes_ += next_mem_bytes;
          committed_mem_.emplace(rec.key, std::move(erased));
        }
      }
    }

    if (IsMetaLogicalKey(rec.key)) {
      ++meta_mutation_epoch_;
    }
    min_write_conflict_ts_ = rec.prev_min_write_conflict_ts;
  }

  return Status::Ok();
}

Status TxnWriteBuffer::RollbackToSavepoint(std::string_view name) {
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "RollbackToSavepoint called while TxnIterator is active");

  const std::optional<size_t> sp_idx = FindSavepointIndex(name);
  if (!sp_idx.has_value()) {
    return Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                          "savepoint \"{}\" does not exist", name);
  }

  RollbackStatement();

  const SavepointEntry& target = savepoints_[*sp_idx];
  const size_t target_undo_pos = target.undo_pos;
  const uint64_t expected_min_ts = target.saved_min_write_conflict_ts;

  if (Status st = UnwindUndoTo(target_undo_pos); !st.ok()) {
    return st;
  }

  assert((live_committed_count_ > 0 || committed_bytes_ == 0) &&
         "committed_bytes_ must be zero when live committed state is empty");
  assert(min_write_conflict_ts_ == expected_min_ts &&
         "GC watermark mismatch after unwinding savepoint undo log");
  min_write_conflict_ts_ = expected_min_ts;

  // PostgreSQL semantics: destroy any inner savepoints created AFTER `target`,
  // while keeping `target` itself alive on the stack for subsequent rollbacks.
  savepoints_.resize(*sp_idx + 1);

  if (live_committed_count_ == 0) {
    committed_mem_.clear();
    committed_mem_bytes_ = 0;
    committed_spill_.Reset();
    SyncGlobalMemoryAccounting();
  }

  return MaybeSpillBoundary();
}

Status TxnWriteBuffer::ReleaseSavepoint(std::string_view name) {
  const std::optional<size_t> sp_idx = FindSavepointIndex(name);
  if (!sp_idx.has_value()) {
    return Status::Errorf(SqlState::INVALID_SAVEPOINT_SPECIFICATION,
                          "savepoint \"{}\" does not exist", name);
  }

  // PostgreSQL semantics: releasing a savepoint destroys it and all inner
  // savepoints without undoing any mutations. Retain undo records only while
  // an outer savepoint remains active to roll back to.
  savepoints_.resize(*sp_idx);
  if (savepoints_.empty()) {
    undo_mem_.clear();
    undo_mem_bytes_ = 0;
    undo_total_bytes_ = 0;
    undo_spill_.Reset();
    SyncGlobalMemoryAccounting();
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

Result<std::optional<WriteEntry>> TxnWriteBuffer::FindCommitted(
    std::string_view logical_key) const {
  if (live_committed_count_ == 0) {
    return std::optional<WriteEntry>{std::nullopt};
  }

  if (const auto it = committed_mem_.find(logical_key);
      it != committed_mem_.end()) {
    if (it->second.kind == CommittedEntryKind::ERASED) {
      return std::optional<WriteEntry>{std::nullopt};
    }
    return std::optional<WriteEntry>{it->second.write_entry};
  }

  if (!committed_spill_.HasRuns()) {
    return std::optional<WriteEntry>{std::nullopt};
  }

  auto spilled = committed_spill_.FindNewest(logical_key);
  if (!spilled.ok()) {
    return spilled.status();
  }
  if (!spilled.value().has_value()) {
    return std::optional<WriteEntry>{std::nullopt};
  }

  InternalCommittedEntry decoded;
  if (Status st =
          TxnWriteBufferCodec::DecodeCommittedEntry(*spilled.value(), &decoded);
      !st.ok()) {
    return st;
  }
  if (decoded.kind == CommittedEntryKind::ERASED) {
    return std::optional<WriteEntry>{std::nullopt};
  }
  return std::optional<WriteEntry>{std::move(decoded.write_entry)};
}

Result<std::optional<WriteEntry>> TxnWriteBuffer::FindIncludingStatement(
    std::string_view logical_key) const {
  // 1. Check in-memory active statement writes first (newest generation).
  if (const auto it = stmt_mem_.find(logical_key); it != stmt_mem_.end()) {
    return std::optional<WriteEntry>{it->second};
  }

  // 2. Check spilled active statement runs (if any).
  if (stmt_spill_.HasRuns()) {
    auto spilled = stmt_spill_.FindNewest(logical_key);
    if (!spilled.ok()) {
      return spilled.status();
    }
    if (spilled.value().has_value()) {
      WriteEntry decoded;
      if (Status st =
              TxnWriteBufferCodec::DecodeStmtEntry(*spilled.value(), &decoded);
          !st.ok()) {
        return st;
      }
      return std::optional<WriteEntry>{std::move(decoded)};
    }
  }

  // 3. Fall back to committed-statement tier.
  return FindCommitted(logical_key);
}

// =============================================================================
// TxnWriteBuffer::IncludingStatementIterator
// =============================================================================

TxnWriteBuffer::IncludingStatementIterator::
    IncludingStatementIterator() noexcept = default;

TxnWriteBuffer::IncludingStatementIterator::
    ~IncludingStatementIterator() noexcept = default;

TxnWriteBuffer::IncludingStatementIterator::IncludingStatementIterator(
    IncludingStatementIterator&& other) noexcept = default;

TxnWriteBuffer::IncludingStatementIterator&
TxnWriteBuffer::IncludingStatementIterator::operator=(
    IncludingStatementIterator&& other) noexcept = default;

TxnWriteBuffer::IncludingStatementIterator::IncludingStatementIterator(
    const TxnWriteBuffer* owner, std::string_view start_key,
    std::string_view end_key)
    : committed_it_(owner->NewCommittedIterator(start_key, end_key,
                                                ScanDirection::FORWARD)),
      stmt_cur_(owner->stmt_mem_.lower_bound(start_key)),
      stmt_end_(owner->stmt_mem_.end()),
      end_key_(end_key) {
  if (!end_key_.empty() && start_key >= end_key_) {
    stmt_cur_ = stmt_end_;
    return;
  }

  if (!committed_it_.status().ok()) {
    status_ = committed_it_.status();
    return;
  }

  if (owner->stmt_spill_.HasRuns()) {
    stmt_spill_cur_ = std::make_unique<SpillMergeCursor>(
        owner->stmt_spill_, MergeOrder::NEWEST_FIRST, start_key, end_key,
        /*mem=*/nullptr, ScanDirection::FORWARD);
    if (!stmt_spill_cur_->status().ok()) {
      status_ = stmt_spill_cur_->status();
      return;
    }
  }

  Advance();
}

void TxnWriteBuffer::IncludingStatementIterator::Advance() {
  valid_ = false;
  if (!status_.ok()) {
    return;
  }

  const bool has_mem =
      stmt_cur_ != stmt_end_ &&
      (end_key_.empty() || std::string_view(stmt_cur_->first) < end_key_);
  const bool has_spill = stmt_spill_cur_ != nullptr && stmt_spill_cur_->Valid();
  const bool has_comm = committed_it_.Valid();

  if (!has_mem && !has_spill && !has_comm) {
    if (stmt_spill_cur_ != nullptr && !stmt_spill_cur_->status().ok()) {
      status_ = stmt_spill_cur_->status();
    } else if (!committed_it_.status().ok()) {
      status_ = committed_it_.status();
    }
    return;
  }

  // Pick the lexicographically smallest key across the three sorted tiers.
  std::string_view min_key;
  bool have_min = false;
  auto consider = [&](std::string_view k) {
    if (!have_min || k < min_key) {
      min_key = k;
      have_min = true;
    }
  };
  if (has_mem) {
    consider(stmt_cur_->first);
  }
  if (has_spill) {
    consider(stmt_spill_cur_->Key());
  }
  if (has_comm) {
    consider(committed_it_.Key());
  }

  // Materialize `cur_key_` before advancing cursors (spill/merge cursors
  // overwrite their internal key buffer on `Next()`).
  cur_key_.assign(min_key.data(), min_key.size());

  // Resolve value using strict tier precedence: `stmt_mem_` > `stmt_spill_` >
  // `committed_`.
  if (has_mem && stmt_cur_->first == cur_key_) {
    cur_entry_ = stmt_cur_->second;
  } else if (has_spill && stmt_spill_cur_->Key() == cur_key_) {
    if (Status st = TxnWriteBufferCodec::DecodeStmtEntry(
            stmt_spill_cur_->Value(), &cur_entry_);
        !st.ok()) {
      status_ = std::move(st);
      return;
    }
  } else {
    cur_entry_ = committed_it_.Entry();
  }

  // Advance every tier matching `cur_key_` (draining older spilled statement
  // runs of the same key).
  if (has_mem && stmt_cur_->first == cur_key_) {
    ++stmt_cur_;
  }
  if (has_spill) {
    while (stmt_spill_cur_->Valid() && stmt_spill_cur_->Key() == cur_key_) {
      stmt_spill_cur_->Next();
    }
    if (!stmt_spill_cur_->status().ok()) {
      status_ = stmt_spill_cur_->status();
      return;
    }
  }
  if (has_comm && committed_it_.Key() == cur_key_) {
    committed_it_.Next();
    if (!committed_it_.status().ok()) {
      status_ = committed_it_.status();
      return;
    }
  }

  valid_ = true;
}

bool TxnWriteBuffer::IncludingStatementIterator::Valid() const noexcept {
  return valid_ && status_.ok();
}

void TxnWriteBuffer::IncludingStatementIterator::Next() {
  if (!Valid()) {
    return;
  }
  Advance();
}

std::string_view TxnWriteBuffer::IncludingStatementIterator::Key()
    const noexcept {
  return cur_key_;
}

const WriteEntry& TxnWriteBuffer::IncludingStatementIterator::Entry()
    const noexcept {
  return cur_entry_;
}

TxnWriteBuffer::IncludingStatementIterator
TxnWriteBuffer::NewIncludingStatementIterator(std::string_view start_key,
                                              std::string_view end_key) const {
  return IncludingStatementIterator(this, start_key, end_key);
}

Result<bool> TxnWriteBuffer::HasCommitted(std::string_view logical_key) const {
  if (live_committed_count_ == 0) {
    return false;
  }

  if (const auto it = committed_mem_.find(logical_key);
      it != committed_mem_.end()) {
    return it->second.kind != CommittedEntryKind::ERASED;
  }

  if (!committed_spill_.HasRuns()) {
    return false;
  }

  auto spilled = committed_spill_.FindNewest(logical_key);
  if (!spilled.ok()) {
    return spilled.status();
  }
  if (!spilled.value().has_value()) {
    return false;
  }

  CommittedEntryKind kind{};
  if (Status st = TxnWriteBufferCodec::DecodeCommittedHeader(
          *spilled.value(), &kind, nullptr, nullptr, nullptr);
      !st.ok()) {
    return st;
  }
  return kind != CommittedEntryKind::ERASED;
}

Result<bool> TxnWriteBuffer::HasWritesInPrefix(std::string_view prefix) const {
  if (live_committed_count_ == 0) {
    return false;
  }

  if (!committed_spill_.HasRuns()) {
    for (auto it = committed_mem_.lower_bound(prefix);
         it != committed_mem_.end(); ++it) {
      if (!it->first.starts_with(prefix)) {
        return false;
      }
      if (it->second.kind != CommittedEntryKind::ERASED) {
        return true;
      }
    }
    return false;
  }

  Iterator it = NewCommittedIterator(prefix, "", ScanDirection::FORWARD);
  if (!it.status().ok()) {
    return it.status();
  }
  return it.Valid() && it.Key().starts_with(prefix);
}

Status TxnWriteBuffer::ForEachCommittedInPrefix(
    std::string_view prefix,
    const std::function<Status(std::string_view key, const WriteEntry& entry)>&
        cb) const {
  if (!cb) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TxnWriteBuffer::ForEachCommittedInPrefix called with null callback");
  }
  if (live_committed_count_ == 0) {
    return Status::Ok();
  }

  Iterator it = NewCommittedIterator(prefix, "", ScanDirection::FORWARD);
  for (; it.Valid(); it.Next()) {
    const std::string_view key = it.Key();
    if (!key.starts_with(prefix)) {
      break;
    }
    if (Status st = cb(key, it.Entry()); !st.ok()) {
      return st;
    }
  }
  return it.status();
}

TxnWriteBuffer::Iterator TxnWriteBuffer::NewCommittedIterator(
    std::string_view start_key, std::string_view end_key,
    ScanDirection dir) const {
  if (live_committed_count_ == 0 ||
      (!end_key.empty() && start_key >= end_key)) {
    return Iterator(this);
  }

  if (!committed_spill_.HasRuns()) {
    if (dir == ScanDirection::BACKWARD) {
      const auto end_it = end_key.empty() ? committed_mem_.end()
                                          : committed_mem_.lower_bound(end_key);
      const auto begin_it = start_key.empty()
                                ? committed_mem_.begin()
                                : committed_mem_.lower_bound(start_key);
      return Iterator(this, std::make_reverse_iterator(end_it),
                      std::make_reverse_iterator(begin_it));
    }
    return Iterator(this, committed_mem_.lower_bound(start_key),
                    committed_mem_.end(), std::string(end_key));
  }

  return Iterator(this, start_key, end_key, dir);
}

Result<std::optional<uint64_t>> TxnWriteBuffer::LookupWriteConflictTs(
    std::string_view logical_key) const {
  if (live_committed_count_ == 0) {
    return std::optional<uint64_t>{std::nullopt};
  }

  if (const auto it = committed_mem_.find(logical_key);
      it != committed_mem_.end()) {
    if (it->second.kind == CommittedEntryKind::ERASED) {
      return std::optional<uint64_t>{std::nullopt};
    }
    return it->second.conflict_ts;
  }

  if (!committed_spill_.HasRuns()) {
    return std::optional<uint64_t>{std::nullopt};
  }

  auto spilled = committed_spill_.FindNewest(logical_key);
  if (!spilled.ok()) {
    return spilled.status();
  }
  if (!spilled.value().has_value()) {
    return std::optional<uint64_t>{std::nullopt};
  }

  CommittedEntryKind kind{};
  std::optional<uint64_t> ts;
  if (Status st = TxnWriteBufferCodec::DecodeCommittedHeader(
          *spilled.value(), &kind, nullptr, &ts, nullptr);
      !st.ok()) {
    return st;
  }
  if (kind == CommittedEntryKind::ERASED) {
    return std::optional<uint64_t>{std::nullopt};
  }
  return ts;
}

Status TxnWriteBuffer::ForEachCommittedWrite(
    const std::function<bool(std::string_view, const WriteEntry&,
                             std::optional<uint64_t>)>& fn) const {
  if (!fn || live_committed_count_ == 0) {
    return Status::Ok();
  }

  if (!committed_spill_.HasRuns()) {
    for (const auto& [key, entry] : committed_mem_) {
      if (entry.kind == CommittedEntryKind::ERASED) {
        continue;
      }
      if (!fn(key, entry.write_entry, entry.conflict_ts)) {
        break;
      }
    }
    return Status::Ok();
  }

  Iterator it = NewCommittedIterator("", "");
  while (it.Valid()) {
    if (!fn(it.Key(), it.Entry(), it.ConflictTs())) {
      break;
    }
    it.Next();
  }
  return it.status();
}

Status TxnWriteBuffer::ForEachCommittedWrite(
    const std::function<bool(std::string_view, const WriteEntry&)>& fn) const {
  if (!fn) {
    return Status::Ok();
  }
  return ForEachCommittedWrite(
      [&](std::string_view key, const WriteEntry& entry,
          std::optional<uint64_t> conflict_ts) -> bool {
        (void)conflict_ts;
        return fn(key, entry);
      });
}

TxnBufferStats TxnWriteBuffer::GetStats() const noexcept {
  const size_t resident = stmt_mem_bytes_ + stmt_override_mem_bytes_ +
                          committed_mem_bytes_ + undo_mem_bytes_;
  const size_t disk = static_cast<size_t>(
      stmt_spill_.TotalDiskBytes() + stmt_override_spill_.TotalDiskBytes() +
      committed_spill_.TotalDiskBytes() + undo_spill_.TotalDiskBytes());
  return TxnBufferStats{
      .resident_mem_bytes = resident,
      .spilled_disk_bytes = disk,
      .spill_count = spill_count_,
      .committed_count = live_committed_count_,
      .estimated_write_bytes = committed_bytes_,
      .has_spilled = HasSpilledData(),
  };
}

void TxnWriteBuffer::Clear() noexcept {
  assert(active_iterators_.load(std::memory_order_relaxed) == 0 &&
         "TxnWriteBuffer::Clear called while TxnIterator is active");
  RollbackStatement();
  committed_mem_.clear();
  committed_mem_bytes_ = 0;
  committed_spill_.Reset();
  live_committed_count_ = 0;
  committed_bytes_ = 0;
  min_write_conflict_ts_ = std::numeric_limits<uint64_t>::max();
  undo_mem_.clear();
  undo_mem_bytes_ = 0;
  undo_total_bytes_ = 0;
  undo_spill_.Reset();
  savepoints_.clear();
  spill_count_ = 0;
  stmt_has_meta_writes_ = false;
  committed_meta_write_count_ = 0;
  ++meta_mutation_epoch_;
  SyncGlobalMemoryAccounting();
  assert(committed_mem_.empty() && committed_bytes_ == 0 &&
         "committed_bytes_ must be zero after Clear()");
}

}  // namespace rocksql
