// =============================================================================
// txn/txn_write_buffer.cpp — Two-Tier Spillable Write Buffer & Savepoint Stack
// =============================================================================

#include "txn/txn_write_buffer.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cassert>
#include <cstring>
#include <queue>
#include <utility>

#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Little-Endian Fixed-Width Serialization Helpers
// -----------------------------------------------------------------------------

void AppendU32Le(uint32_t value, std::string* dst) {
  const uint8_t bytes[4] = {
      static_cast<uint8_t>(value & 0xFFU),
      static_cast<uint8_t>((value >> 8) & 0xFFU),
      static_cast<uint8_t>((value >> 16) & 0xFFU),
      static_cast<uint8_t>((value >> 24) & 0xFFU),
  };
  dst->append(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

uint32_t DecodeU32Le(const char* src) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(src);
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

void AppendU64Le(uint64_t value, std::string* dst) {
  uint8_t bytes[8];
  for (size_t i = 0; i < 8; ++i) {
    bytes[i] = static_cast<uint8_t>((value >> (i * 8U)) & 0xFFU);
  }
  dst->append(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

uint64_t DecodeU64Le(const char* src) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(src);
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value |= static_cast<uint64_t>(p[i]) << (i * 8U);
  }
  return value;
}

std::string EncodeU64Le(uint64_t value) {
  std::string out;
  out.reserve(sizeof(uint64_t));
  AppendU64Le(value, &out);
  return out;
}

// -----------------------------------------------------------------------------
// MVCC Write-Intent Merging & Payload Byte Estimators
// -----------------------------------------------------------------------------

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
// live committed entries so batch-byte sizing and `max_write_bytes` stay O(1).
[[nodiscard]] size_t EntryEstimatedBytes(std::string_view logical_key,
                                         const WriteEntry& entry) noexcept {
  return logical_key.size() + entry.value.size() + sizeof(uint64_t);
}

[[nodiscard]] size_t StmtMemEntryBytes(std::string_view key,
                                       const WriteEntry& entry) noexcept {
  return TxnWriteBuffer::kMapNodeOverheadBytes + key.size() +
         entry.value.size();
}

[[nodiscard]] size_t OverrideMemEntryBytes(std::string_view key) noexcept {
  return TxnWriteBuffer::kMapNodeOverheadBytes + key.size() + sizeof(uint64_t);
}

// -----------------------------------------------------------------------------
// Binary Record Codecs for `stmt_spill_` and `stmt_override_spill_`
// -----------------------------------------------------------------------------

std::string EncodeStmtEntry(const WriteEntry& entry) {
  std::string out;
  out.reserve(2 + entry.value.size());
  out.push_back(static_cast<char>(entry.is_delete ? 1 : 0));
  out.push_back(static_cast<char>(
      entry.intent == WriteIntent::INSERT ? 0 : 1));
  out.append(entry.value);
  return out;
}

Status DecodeStmtEntry(std::string_view payload, WriteEntry* out) {
  if (payload.size() < 2) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted statement spill record: truncated header");
  }
  const uint8_t del_flag = static_cast<uint8_t>(payload[0]);
  const uint8_t intent_flag = static_cast<uint8_t>(payload[1]);
  if (del_flag > 1 || intent_flag > 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted statement spill record: invalid flags");
  }
  out->is_delete = (del_flag == 1);
  out->intent = (intent_flag == 0) ? WriteIntent::INSERT
                                   : WriteIntent::UPDATE_OR_DELETE;
  out->value.assign(payload.data() + 2, payload.size() - 2);
  return Status::Ok();
}

// Helper for iterating and max-merging `stmt_conflict_ts_overrides_` across
// `stmt_override_spill_` runs + `stmt_conflict_ts_overrides_` in ascending key
// order during `CommitStatement()`.
class StmtOverrideCursor {
 public:
  StmtOverrideCursor(const std::map<std::string, uint64_t, std::less<>>& mem,
                     const SortedSpillStore& spill)
      : mem_it_(mem.begin()),
        mem_end_(mem.end()),
        has_any_(!mem.empty() || spill.HasRuns()) {
    if (!spill.HasRuns()) {
      return;
    }
    cursors_.reserve(spill.RunCount());
    for (size_t r = 0; r < spill.RunCount(); ++r) {
      SortedSpillStore::RunCursor rc = spill.NewRunCursor(r, {}, {});
      if (!rc.status().ok()) {
        status_ = rc.status();
        return;
      }
      cursors_.push_back(std::move(rc));
    }
    for (size_t r = 0; r < cursors_.size(); ++r) {
      if (cursors_[r].Valid()) {
        heap_.push(HeapItem{r, cursors_[r].Key()});
      }
    }
  }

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

    while (mem_it_ != mem_end_ && mem_it_->first < key) {
      ++mem_it_;
    }

    while (!heap_.empty() && heap_.top().key < key) {
      if (!PopAndAdvanceTop(nullptr)) {
        *out_st = status_;
        return std::nullopt;
      }
    }

    std::optional<uint64_t> result;
    if (mem_it_ != mem_end_ && mem_it_->first == key) {
      result = mem_it_->second;
      ++mem_it_;
    }

    while (!heap_.empty() && heap_.top().key == key) {
      uint64_t run_ts = 0;
      if (!PopAndAdvanceTop(&run_ts)) {
        *out_st = status_;
        return std::nullopt;
      }
      result = result.has_value() ? std::max(*result, run_ts) : run_ts;
    }

    return result;
  }

 private:
  struct HeapItem {
    size_t run_idx = 0;
    std::string_view key;
  };
  struct HeapCompare {
    bool operator()(const HeapItem& lhs, const HeapItem& rhs) const noexcept {
      return lhs.key > rhs.key;
    }
  };

  bool PopAndAdvanceTop(uint64_t* out_ts) {
    const size_t r = heap_.top().run_idx;
    heap_.pop();
    SortedSpillStore::RunCursor& rc = cursors_[r];
    if (out_ts != nullptr) {
      if (rc.Value().size() != sizeof(uint64_t)) {
        status_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "corrupted statement conflict_ts spill record length");
        return false;
      }
      *out_ts = DecodeU64Le(rc.Value().data());
    }
    rc.Next();
    if (!rc.status().ok()) {
      status_ = rc.status();
      return false;
    }
    if (rc.Valid()) {
      heap_.push(HeapItem{r, rc.Key()});
    }
    return true;
  }

  std::map<std::string, uint64_t, std::less<>>::const_iterator mem_it_;
  std::map<std::string, uint64_t, std::less<>>::const_iterator mem_end_;
  std::vector<SortedSpillStore::RunCursor> cursors_;
  std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCompare> heap_;
  bool has_any_ = false;
  Status status_ = Status::Ok();
};

}  // namespace

// =============================================================================
// Internal Committed & Undo Binary Codecs (Nested-Type Helpers)
// =============================================================================
//
// Declared as static file-scope helpers friend/nested via `TxnWriteBuffer`
// private types inside `rocksql` using an internal helper struct.

struct TxnWriteBufferCodec {
  static size_t CommittedMemEntryBytes(
      std::string_view key,
      const TxnWriteBuffer::InternalCommittedEntry& entry) noexcept {
    return TxnWriteBuffer::kMapNodeOverheadBytes + key.size() +
           entry.write_entry.value.size();
  }

  static size_t UndoMemRecordBytes(
      const TxnWriteBuffer::UndoRecord& rec) noexcept {
    return TxnWriteBuffer::kMapNodeOverheadBytes + rec.key.size() +
           (rec.prev_entry.has_value() ? rec.prev_entry->write_entry.value.size()
                                       : 0);
  }

  static size_t SerializedUndoRecordSize(
      const TxnWriteBuffer::UndoRecord& rec) noexcept {
    size_t sz = sizeof(uint32_t) + rec.key.size() + sizeof(uint64_t) + 1;
    if (rec.prev_entry.has_value()) {
      sz += 3;
      if (rec.prev_entry->conflict_ts.has_value()) {
        sz += sizeof(uint64_t);
      }
      sz += sizeof(uint32_t) + rec.prev_entry->write_entry.value.size();
    }
    return sz;
  }

  static std::string EncodeCommittedEntry(
      const TxnWriteBuffer::InternalCommittedEntry& entry) {
    std::string out;
    out.reserve(3 + (entry.conflict_ts.has_value() ? sizeof(uint64_t) : 0) +
                entry.write_entry.value.size());
    out.push_back(static_cast<char>(static_cast<uint8_t>(entry.kind)));
    out.push_back(static_cast<char>(
        entry.write_entry.intent == WriteIntent::INSERT ? 0 : 1));
    out.push_back(static_cast<char>(entry.conflict_ts.has_value() ? 1 : 0));
    if (entry.conflict_ts.has_value()) {
      AppendU64Le(*entry.conflict_ts, &out);
    }
    out.append(entry.write_entry.value);
    return out;
  }

  static Status DecodeCommittedHeader(
      std::string_view payload, TxnWriteBuffer::CommittedEntryKind* out_kind,
      WriteIntent* out_intent, std::optional<uint64_t>* out_conflict_ts,
      size_t* out_header_len) {
    if (payload.size() < 3) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted committed spill record: truncated header");
    }
    const uint8_t kind_raw = static_cast<uint8_t>(payload[0]);
    const uint8_t intent_raw = static_cast<uint8_t>(payload[1]);
    const uint8_t has_ts_raw = static_cast<uint8_t>(payload[2]);
    if (kind_raw > 2 || intent_raw > 1 || has_ts_raw > 1) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupted committed spill record: invalid header");
    }

    size_t hdr_len = 3;
    std::optional<uint64_t> ts;
    if (has_ts_raw == 1) {
      if (payload.size() < 3 + sizeof(uint64_t)) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "corrupted committed spill record: truncated conflict_ts");
      }
      ts = DecodeU64Le(payload.data() + 3);
      hdr_len += sizeof(uint64_t);
    }

    *out_kind = static_cast<TxnWriteBuffer::CommittedEntryKind>(kind_raw);
    if (out_intent != nullptr) {
      *out_intent = (intent_raw == 0) ? WriteIntent::INSERT
                                      : WriteIntent::UPDATE_OR_DELETE;
    }
    if (out_conflict_ts != nullptr) {
      *out_conflict_ts = ts;
    }
    if (out_header_len != nullptr) {
      *out_header_len = hdr_len;
    }
    return Status::Ok();
  }

  static Status DecodeCommittedEntry(
      std::string_view payload, TxnWriteBuffer::InternalCommittedEntry* out) {
    TxnWriteBuffer::CommittedEntryKind kind{};
    WriteIntent intent = WriteIntent::UPDATE_OR_DELETE;
    std::optional<uint64_t> conflict_ts;
    size_t hdr_len = 0;
    if (Status st = DecodeCommittedHeader(payload, &kind, &intent,
                                          &conflict_ts, &hdr_len);
        !st.ok()) {
      return st;
    }

    out->kind = kind;
    out->conflict_ts = conflict_ts;
    out->write_entry.is_delete =
        (kind == TxnWriteBuffer::CommittedEntryKind::DELETE);
    out->write_entry.intent = intent;
    out->write_entry.value.assign(payload.data() + hdr_len,
                                  payload.size() - hdr_len);
    return Status::Ok();
  }

  static Status AppendUndoRecord(const TxnWriteBuffer::UndoRecord& rec,
                                 std::string* dst) {
    if (rec.key.size() > std::numeric_limits<uint32_t>::max()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "undo record key exceeds uint32 length limit");
    }
    AppendU32Le(static_cast<uint32_t>(rec.key.size()), dst);
    dst->append(rec.key);
    AppendU64Le(rec.prev_min_write_conflict_ts, dst);
    dst->push_back(static_cast<char>(rec.prev_entry.has_value() ? 1 : 0));

    if (rec.prev_entry.has_value()) {
      const TxnWriteBuffer::InternalCommittedEntry& prev = *rec.prev_entry;
      if (prev.write_entry.value.size() >
          std::numeric_limits<uint32_t>::max()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "undo record value exceeds uint32 length limit");
      }
      dst->push_back(static_cast<char>(static_cast<uint8_t>(prev.kind)));
      dst->push_back(static_cast<char>(
          prev.write_entry.intent == WriteIntent::INSERT ? 0 : 1));
      dst->push_back(static_cast<char>(prev.conflict_ts.has_value() ? 1 : 0));
      if (prev.conflict_ts.has_value()) {
        AppendU64Le(*prev.conflict_ts, dst);
      }
      AppendU32Le(static_cast<uint32_t>(prev.write_entry.value.size()), dst);
      dst->append(prev.write_entry.value);
    }
    return Status::Ok();
  }

  static Status DecodeUndoRecords(std::string_view chunk, size_t expected_count,
                                  std::vector<TxnWriteBuffer::UndoRecord>* out,
                                  size_t* out_mem_bytes) {
    size_t pos = 0;
    const size_t start_size = out->size();
    out->reserve(start_size + expected_count);
    size_t added_mem_bytes = 0;

    for (size_t i = 0; i < expected_count; ++i) {
      if (pos + sizeof(uint32_t) > chunk.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupted undo spill chunk: truncated key_len");
      }
      const uint32_t key_len = DecodeU32Le(chunk.data() + pos);
      pos += sizeof(uint32_t);
      if (pos + key_len + sizeof(uint64_t) + 1 > chunk.size()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupted undo spill chunk: truncated header");
      }

      TxnWriteBuffer::UndoRecord rec;
      rec.key.assign(chunk.data() + pos, key_len);
      pos += key_len;
      rec.prev_min_write_conflict_ts = DecodeU64Le(chunk.data() + pos);
      pos += sizeof(uint64_t);
      const uint8_t has_prev = static_cast<uint8_t>(chunk[pos]);
      pos += 1;
      if (has_prev > 1) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupted undo spill chunk: invalid has_prev");
      }

      if (has_prev == 1) {
        if (pos + 3 > chunk.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "corrupted undo spill chunk: truncated prev_entry flags");
        }
        const uint8_t kind_raw = static_cast<uint8_t>(chunk[pos]);
        const uint8_t intent_raw = static_cast<uint8_t>(chunk[pos + 1]);
        const uint8_t has_ts_raw = static_cast<uint8_t>(chunk[pos + 2]);
        pos += 3;
        if (kind_raw > 1 || intent_raw > 1 || has_ts_raw > 1) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "corrupted undo spill chunk: invalid prev_entry flags");
        }

        TxnWriteBuffer::InternalCommittedEntry prev;
        prev.kind =
            static_cast<TxnWriteBuffer::CommittedEntryKind>(kind_raw);
        prev.write_entry.is_delete =
            (prev.kind == TxnWriteBuffer::CommittedEntryKind::DELETE);
        prev.write_entry.intent = (intent_raw == 0)
                                      ? WriteIntent::INSERT
                                      : WriteIntent::UPDATE_OR_DELETE;
        if (has_ts_raw == 1) {
          if (pos + sizeof(uint64_t) > chunk.size()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "corrupted undo spill chunk: truncated prev conflict_ts");
          }
          prev.conflict_ts = DecodeU64Le(chunk.data() + pos);
          pos += sizeof(uint64_t);
        }

        if (pos + sizeof(uint32_t) > chunk.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "corrupted undo spill chunk: truncated prev value_len");
        }
        const uint32_t val_len = DecodeU32Le(chunk.data() + pos);
        pos += sizeof(uint32_t);
        if (pos + val_len > chunk.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "corrupted undo spill chunk: truncated prev value");
        }
        prev.write_entry.value.assign(chunk.data() + pos, val_len);
        pos += val_len;
        rec.prev_entry = std::move(prev);
      }

      added_mem_bytes += UndoMemRecordBytes(rec);
      out->push_back(std::move(rec));
    }

    if (pos != chunk.size()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupted undo spill chunk: trailing bytes");
    }
    *out_mem_bytes += added_mem_bytes;
    return Status::Ok();
  }
};

// =============================================================================
// TxnWriteBuffer::Iterator
// =============================================================================

struct TxnWriteBuffer::Iterator::MergeState {
  struct HeapItem {
    size_t gen = 0;  // 0..run_count-1 for spill runs, run_count for memory.
    std::string_view key;
  };

  struct HeapCompare {
    bool operator()(const HeapItem& lhs, const HeapItem& rhs) const noexcept {
      if (lhs.key != rhs.key) {
        return lhs.key > rhs.key;  // Min-heap by ascending key.
      }
      return lhs.gen < rhs.gen;  // Max-heap by generation so newest wins.
    }
  };

  std::vector<SortedSpillStore::RunCursor> run_cursors;
  CommittedMap::const_iterator mem_cur{};
  CommittedMap::const_iterator mem_end{};
  size_t mem_gen = 0;
  std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCompare> heap;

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
    : owner_(owner), cur_(cur), end_(end), end_key_(std::move(end_key)) {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_add(1, std::memory_order_relaxed);
  }
  AdvanceMemoryPastErased();
}

TxnWriteBuffer::Iterator::Iterator(const TxnWriteBuffer* owner,
                                   std::string_view start_key,
                                   std::string_view end_key)
    : owner_(owner),
      end_key_(end_key),
      merge_(std::make_unique<MergeState>()) {
  if (owner_ != nullptr) {
    owner_->active_iterators_.fetch_add(1, std::memory_order_relaxed);
  }

  const size_t run_count = owner->committed_spill_.RunCount();
  merge_->mem_gen = run_count;
  merge_->mem_cur = owner->committed_mem_.lower_bound(start_key);
  merge_->mem_end = owner->committed_mem_.end();
  if (merge_->mem_cur != merge_->mem_end &&
      (end_key_.empty() || merge_->mem_cur->first < end_key_)) {
    merge_->heap.push(
        MergeState::HeapItem{merge_->mem_gen, merge_->mem_cur->first});
  }

  merge_->run_cursors.reserve(run_count);
  for (size_t r = 0; r < run_count; ++r) {
    SortedSpillStore::RunCursor rc =
        owner->committed_spill_.NewRunCursor(r, start_key, end_key_);
    if (!rc.status().ok()) {
      status_ = rc.status();
      valid_ = false;
      return;
    }
    merge_->run_cursors.push_back(std::move(rc));
  }

  for (size_t r = 0; r < run_count; ++r) {
    if (merge_->run_cursors[r].Valid()) {
      merge_->heap.push(
          MergeState::HeapItem{r, merge_->run_cursors[r].Key()});
    }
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
      cur_(std::move(other.cur_)),
      end_(std::move(other.end_)),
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
  cur_ = std::move(other.cur_);
  end_ = std::move(other.end_);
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

void TxnWriteBuffer::Iterator::AdvanceMerge() {
  valid_ = false;
  while (status_.ok() && !merge_->heap.empty()) {
    const MergeState::HeapItem top = merge_->heap.top();
    merge_->heap.pop();

    // Copy the winning key and entry BEFORE calling `Next()` on the underlying
    // cursor because `RunCursor::Next()` mutates `cur_key_` in place.
    merge_->cur_key.assign(top.key.data(), top.key.size());
    CommittedEntryKind top_kind = CommittedEntryKind::PUT;

    if (top.gen == merge_->mem_gen) {
      const InternalCommittedEntry& entry = merge_->mem_cur->second;
      top_kind = entry.kind;
      merge_->cur_conflict_ts = entry.conflict_ts;
      if (top_kind != CommittedEntryKind::ERASED) {
        merge_->cur_entry = entry.write_entry;
      }
      ++merge_->mem_cur;
      if (merge_->mem_cur != merge_->mem_end &&
          (end_key_.empty() || merge_->mem_cur->first < end_key_)) {
        merge_->heap.push(
            MergeState::HeapItem{merge_->mem_gen, merge_->mem_cur->first});
      }
    } else {
      SortedSpillStore::RunCursor& rc = merge_->run_cursors[top.gen];
      InternalCommittedEntry decoded;
      const Status dec_st =
          TxnWriteBufferCodec::DecodeCommittedEntry(rc.Value(), &decoded);
      if (!dec_st.ok()) {
        status_ = dec_st;
        return;
      }
      top_kind = decoded.kind;
      merge_->cur_conflict_ts = decoded.conflict_ts;
      if (top_kind != CommittedEntryKind::ERASED) {
        merge_->cur_entry = std::move(decoded.write_entry);
      }
      rc.Next();
      if (!rc.status().ok()) {
        status_ = rc.status();
        return;
      }
      if (rc.Valid()) {
        merge_->heap.push(MergeState::HeapItem{top.gen, rc.Key()});
      }
    }

    // Drain strictly older generations of `merge_->cur_key`.
    while (!merge_->heap.empty() &&
           merge_->heap.top().key == merge_->cur_key) {
      const MergeState::HeapItem dup = merge_->heap.top();
      merge_->heap.pop();
      if (dup.gen == merge_->mem_gen) {
        ++merge_->mem_cur;
        if (merge_->mem_cur != merge_->mem_end &&
            (end_key_.empty() || merge_->mem_cur->first < end_key_)) {
          merge_->heap.push(
              MergeState::HeapItem{merge_->mem_gen, merge_->mem_cur->first});
        }
      } else {
        SortedSpillStore::RunCursor& rc = merge_->run_cursors[dup.gen];
        rc.Next();
        if (!rc.status().ok()) {
          status_ = rc.status();
          return;
        }
        if (rc.Valid()) {
          merge_->heap.push(MergeState::HeapItem{dup.gen, rc.Key()});
        }
      }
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

void TxnWriteBuffer::Iterator::Next() {
  if (!Valid()) {
    return;
  }

  if (merge_ != nullptr) {
    AdvanceMerge();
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
  return (merge_ != nullptr) ? std::string_view(merge_->cur_key)
                             : std::string_view(cur_->first);
}

const WriteEntry& TxnWriteBuffer::Iterator::Entry() const {
  assert(Valid() &&
         "TxnWriteBuffer::Iterator::Entry() called on invalid iterator");
  if (!Valid()) {
    static const WriteEntry kEmptyEntry{};
    return kEmptyEntry;
  }
  return (merge_ != nullptr) ? merge_->cur_entry : cur_->second.write_entry;
}

std::optional<uint64_t> TxnWriteBuffer::Iterator::ConflictTs() const noexcept {
  if (!Valid()) {
    return std::nullopt;
  }
  return (merge_ != nullptr) ? merge_->cur_conflict_ts
                             : cur_->second.conflict_ts;
}

// =============================================================================
// TxnWriteBuffer
// =============================================================================

TxnWriteBuffer::TxnWriteBuffer(uint64_t txn_id, TxnBufferConfig config)
    : txn_id_(txn_id), config_(std::move(config)) {
  ConfigureSpillStores();
}

TxnWriteBuffer::~TxnWriteBuffer() noexcept { Clear(); }

TxnWriteBuffer::TxnWriteBuffer(TxnWriteBuffer&& other) noexcept
    : txn_id_(other.txn_id_),
      config_(std::move(other.config_)),
      stmt_mem_(std::move(other.stmt_mem_)),
      stmt_mem_bytes_(std::exchange(other.stmt_mem_bytes_, 0)),
      stmt_spill_(std::move(other.stmt_spill_)),
      stmt_payload_bytes_(std::exchange(other.stmt_payload_bytes_, 0)),
      stmt_conflict_ts_overrides_(std::move(other.stmt_conflict_ts_overrides_)),
      stmt_override_mem_bytes_(std::exchange(other.stmt_override_mem_bytes_, 0)),
      stmt_override_spill_(std::move(other.stmt_override_spill_)),
      committed_mem_(std::move(other.committed_mem_)),
      committed_mem_bytes_(std::exchange(other.committed_mem_bytes_, 0)),
      committed_spill_(std::move(other.committed_spill_)),
      live_committed_count_(std::exchange(other.live_committed_count_, 0)),
      committed_bytes_(std::exchange(other.committed_bytes_, 0)),
      min_write_conflict_ts_(
          std::exchange(other.min_write_conflict_ts_,
                        std::numeric_limits<uint64_t>::max())),
      undo_mem_(std::move(other.undo_mem_)),
      undo_mem_bytes_(std::exchange(other.undo_mem_bytes_, 0)),
      undo_total_bytes_(std::exchange(other.undo_total_bytes_, 0)),
      undo_spill_(std::move(other.undo_spill_)),
      savepoints_(std::move(other.savepoints_)),
      spill_count_(std::exchange(other.spill_count_, 0)) {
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
  return *this;
}

void TxnWriteBuffer::ConfigureSpillStores() noexcept {
  stmt_spill_.Configure(config_.spill_dir,
                        fmt::format("txn_{}_stmt", txn_id_));
  stmt_override_spill_.Configure(config_.spill_dir,
                                 fmt::format("txn_{}_stmt_ts", txn_id_));
  committed_spill_.Configure(config_.spill_dir,
                             fmt::format("txn_{}_committed", txn_id_));
  undo_spill_.Configure(config_.spill_dir,
                        fmt::format("txn_{}_undo", txn_id_));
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
    return Status::Errorf(
        SqlState::CONFIGURATION_LIMIT_EXCEEDED,
        "transaction write buffer exceeded txn_max_write_bytes limit ({} bytes)",
        config_.max_write_bytes);
  }
  return Status::Ok();
}

Status TxnWriteBuffer::MaybeSpillStatement() {
  if (config_.spill_bytes == 0) {
    return Status::Ok();
  }

  // Phase-restricted spilling: during active statement execution, ONLY flush
  // statement tiers so live `TxnIterator`s reading `committed_mem_` /
  // `committed_spill_` are never invalidated.
  while ((stmt_mem_bytes_ + stmt_override_mem_bytes_) >= config_.spill_bytes) {
    if (!stmt_mem_.empty() &&
        (stmt_mem_bytes_ >= stmt_override_mem_bytes_ ||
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
  if (config_.spill_bytes == 0) {
    return Status::Ok();
  }

  while ((committed_mem_bytes_ + undo_mem_bytes_) >= config_.spill_bytes) {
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

  auto it = stmt_mem_.begin();
  std::string encoded_val;
  const Status append_st = stmt_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == stmt_mem_.end()) {
          return false;
        }
        encoded_val = EncodeStmtEntry(it->second);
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
  ++spill_count_;

  if (stmt_spill_.RunCount() >= SortedSpillStore::kMaxRunsBeforeCompaction) {
    Status compact_err = Status::Ok();
    const Status compact_st = stmt_spill_.CompactRuns(
        [&](std::string_view existing_val,
            std::string_view newer_val) -> std::string {
          WriteEntry existing;
          WriteEntry newer;
          if (Status s1 = DecodeStmtEntry(existing_val, &existing); !s1.ok()) {
            compact_err = s1;
            return {};
          }
          if (Status s2 = DecodeStmtEntry(newer_val, &newer); !s2.ok()) {
            compact_err = s2;
            return {};
          }
          return EncodeStmtEntry(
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

  auto it = stmt_conflict_ts_overrides_.begin();
  std::string encoded_val;
  const Status append_st = stmt_override_spill_.AppendSortedRun(
      [&](std::string_view* out_key, std::string_view* out_val) -> bool {
        if (it == stmt_conflict_ts_overrides_.end()) {
          return false;
        }
        encoded_val = EncodeU64Le(it->second);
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
  ++spill_count_;

  if (stmt_override_spill_.RunCount() >=
      SortedSpillStore::kMaxRunsBeforeCompaction) {
    Status compact_err = Status::Ok();
    const Status compact_st = stmt_override_spill_.CompactRuns(
        [&](std::string_view existing_val,
            std::string_view newer_val) -> std::string {
          if (existing_val.size() != sizeof(uint64_t) ||
              newer_val.size() != sizeof(uint64_t)) {
            compact_err = Status::Error(
                SqlState::INTERNAL_ERROR,
                "corrupted statement conflict_ts override during compaction");
            return {};
          }
          const uint64_t a = DecodeU64Le(existing_val.data());
          const uint64_t b = DecodeU64Le(newer_val.data());
          return EncodeU64Le(std::max(a, b));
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

  auto it = committed_mem_.begin();
  std::string encoded_val;
  const Status append_st = committed_spill_.AppendSortedRun(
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
  ++spill_count_;

  if (committed_spill_.RunCount() >=
      SortedSpillStore::kMaxRunsBeforeCompaction) {
    // Because every write into `committed_mem_` is pre-merged against older
    // runs and `CompactRuns` merges ALL runs into one, newest wins (`merge_fn =
    // nullptr`) and `ERASED` markers can be stripped completely (`drop_fn`).
    Status compact_err = Status::Ok();
    const Status compact_st = committed_spill_.CompactRuns(
        /*merge_fn=*/nullptr,
        /*drop_fn=*/[&](std::string_view val) -> bool {
          CommittedEntryKind kind{};
          if (Status st = TxnWriteBufferCodec::DecodeCommittedHeader(
                  val, &kind, nullptr, nullptr, nullptr);
              !st.ok()) {
            compact_err = st;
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

  std::string serialized_chunk;
  size_t total_chunk_bytes = 0;
  for (const UndoRecord& rec : undo_mem_) {
    total_chunk_bytes += TxnWriteBufferCodec::SerializedUndoRecordSize(rec);
  }
  serialized_chunk.reserve(total_chunk_bytes);

  for (const UndoRecord& rec : undo_mem_) {
    if (Status st =
            TxnWriteBufferCodec::AppendUndoRecord(rec, &serialized_chunk);
        !st.ok()) {
      return st;
    }
  }

  if (Status st = undo_spill_.PushChunk(serialized_chunk, undo_mem_.size());
      !st.ok()) {
    return st;
  }

  undo_mem_.clear();
  undo_mem_bytes_ = 0;
  ++spill_count_;
  return Status::Ok();
}

Status TxnWriteBuffer::PopUndoChunk() {
  std::string chunk;
  size_t count = 0;
  if (Status st = undo_spill_.PopChunk(&chunk, &count); !st.ok()) {
    return st;
  }
  return TxnWriteBufferCodec::DecodeUndoRecords(chunk, count, &undo_mem_,
                                                  &undo_mem_bytes_);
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
  WriteEntry incoming{
      /*is_delete=*/false,
      intent,
      std::move(encoded_value),
  };

  auto it = stmt_mem_.find(logical_key);
  if (it != stmt_mem_.end()) {
    const size_t old_payload = EntryEstimatedBytes(it->first, it->second);
    const size_t new_payload = EntryEstimatedBytes(it->first, incoming);
    assert(stmt_payload_bytes_ >= old_payload &&
           "stmt_payload_bytes_ underflow on BufferPut overwrite");
    const size_t base_stmt = stmt_payload_bytes_ - old_payload;
    if (Status cap_st = CheckMaxWriteCap(base_stmt, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t old_mem = StmtMemEntryBytes(it->first, it->second);
    it->second = MergeStatementEntry(&it->second, std::move(incoming));
    const size_t new_mem = StmtMemEntryBytes(it->first, it->second);
    assert(stmt_mem_bytes_ >= old_mem &&
           "stmt_mem_bytes_ underflow on BufferPut overwrite");
    stmt_mem_bytes_ = (stmt_mem_bytes_ - old_mem) + new_mem;
    stmt_payload_bytes_ = base_stmt + new_payload;
  } else {
    const size_t new_payload = EntryEstimatedBytes(logical_key, incoming);
    if (Status cap_st = CheckMaxWriteCap(stmt_payload_bytes_, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t new_mem = StmtMemEntryBytes(logical_key, incoming);
    stmt_mem_.emplace(std::move(logical_key), std::move(incoming));
    stmt_mem_bytes_ += new_mem;
    stmt_payload_bytes_ += new_payload;
  }

  return MaybeSpillStatement();
}

Status TxnWriteBuffer::BufferDelete(std::string logical_key) {
  WriteEntry tombstone{
      /*is_delete=*/true,
      WriteIntent::UPDATE_OR_DELETE,
      RowCodec::EncodeTombstone(),
  };

  auto it = stmt_mem_.find(logical_key);
  if (it != stmt_mem_.end()) {
    const size_t old_payload = EntryEstimatedBytes(it->first, it->second);
    const size_t new_payload = EntryEstimatedBytes(it->first, tombstone);
    assert(stmt_payload_bytes_ >= old_payload &&
           "stmt_payload_bytes_ underflow on BufferDelete overwrite");
    const size_t base_stmt = stmt_payload_bytes_ - old_payload;
    if (Status cap_st = CheckMaxWriteCap(base_stmt, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t old_mem = StmtMemEntryBytes(it->first, it->second);
    const size_t new_mem = StmtMemEntryBytes(it->first, tombstone);
    assert(stmt_mem_bytes_ >= old_mem &&
           "stmt_mem_bytes_ underflow on BufferDelete overwrite");
    it->second = std::move(tombstone);
    stmt_mem_bytes_ = (stmt_mem_bytes_ - old_mem) + new_mem;
    stmt_payload_bytes_ = base_stmt + new_payload;
  } else {
    const size_t new_payload = EntryEstimatedBytes(logical_key, tombstone);
    if (Status cap_st = CheckMaxWriteCap(stmt_payload_bytes_, new_payload);
        !cap_st.ok()) {
      return cap_st;
    }

    const size_t new_mem = StmtMemEntryBytes(logical_key, tombstone);
    stmt_mem_.emplace(std::move(logical_key), std::move(tombstone));
    stmt_mem_bytes_ += new_mem;
    stmt_payload_bytes_ += new_payload;
  }

  return MaybeSpillStatement();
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

Status TxnWriteBuffer::RecordReadCommittedConflictTs(
    std::string_view logical_key, uint64_t conflict_ts) {
  const auto it = stmt_conflict_ts_overrides_.find(logical_key);
  if (it != stmt_conflict_ts_overrides_.end()) {
    it->second = std::max(it->second, conflict_ts);
    return Status::Ok();
  }

  const size_t add_mem = OverrideMemEntryBytes(logical_key);
  stmt_conflict_ts_overrides_.emplace(std::string(logical_key), conflict_ts);
  stmt_override_mem_bytes_ += add_mem;
  return MaybeSpillStatement();
}

Status TxnWriteBuffer::PromoteStatementEntry(
    const std::string& key, WriteEntry entry,
    std::optional<uint64_t> override_ts, uint64_t stmt_read_ts,
    IsolationLevel iso, uint64_t pre_stmt_min_ts) {
  const uint64_t eff_ts =
      override_ts.has_value() ? std::max(stmt_read_ts, *override_ts)
                              : stmt_read_ts;

  auto prior_res = FindCommittedInternal(key);
  if (!prior_res.ok()) {
    return prior_res.status();
  }
  std::optional<InternalCommittedEntry> prior = std::move(prior_res).value();
  const bool had_live = prior.has_value();
  const size_t prior_est_bytes =
      had_live ? EntryEstimatedBytes(key, prior->write_entry) : 0;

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
      const uint64_t undo_cap =
          (config_.max_write_bytes > kMaxHalfU64)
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
      EntryEstimatedBytes(key, next_entry.write_entry);
  const size_t next_mem_bytes =
      TxnWriteBufferCodec::CommittedMemEntryBytes(key, next_entry);

  auto mem_it = committed_mem_.find(key);
  if (mem_it != committed_mem_.end()) {
    const size_t old_mem_bytes =
        TxnWriteBufferCodec::CommittedMemEntryBytes(mem_it->first, mem_it->second);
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
  }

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
      (void)UnwindUndoTo(pre_stmt_undo_pos);
      if (live_committed_count_ == 0) {
        committed_mem_.clear();
        committed_mem_bytes_ = 0;
        committed_spill_.Reset();
      } else if (err.sql_state() == SqlState::CONFIGURATION_LIMIT_EXCEEDED) {
        (void)MaybeSpillBoundary();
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
    struct StmtHeapItem {
      size_t gen = 0;  // 0..run_count-1 for spill runs, run_count for stmt_mem_
      std::string_view key;
    };
    struct StmtHeapCompare {
      bool operator()(const StmtHeapItem& lhs,
                      const StmtHeapItem& rhs) const noexcept {
        if (lhs.key != rhs.key) {
          return lhs.key > rhs.key;
        }
        return lhs.gen > rhs.gen;  // Oldest generation first for folding.
      }
    };

    const size_t run_count = stmt_spill_.RunCount();
    const size_t mem_gen = run_count;
    std::vector<SortedSpillStore::RunCursor> cursors;
    cursors.reserve(run_count);
    for (size_t r = 0; r < run_count; ++r) {
      SortedSpillStore::RunCursor rc = stmt_spill_.NewRunCursor(r, {}, {});
      if (!rc.status().ok()) {
        return abort_partial_commit(rc.status());
      }
      cursors.push_back(std::move(rc));
    }

    std::priority_queue<StmtHeapItem, std::vector<StmtHeapItem>,
                        StmtHeapCompare>
        heap;
    for (size_t r = 0; r < run_count; ++r) {
      if (cursors[r].Valid()) {
        heap.push(StmtHeapItem{r, cursors[r].Key()});
      }
    }
    auto mem_it = stmt_mem_.begin();
    if (mem_it != stmt_mem_.end()) {
      heap.push(StmtHeapItem{mem_gen, mem_it->first});
    }

    auto read_and_advance = [&](size_t gen, WriteEntry* out_entry) -> Status {
      if (gen == mem_gen) {
        *out_entry = std::move(mem_it->second);
        ++mem_it;
        if (mem_it != stmt_mem_.end()) {
          heap.push(StmtHeapItem{mem_gen, mem_it->first});
        }
        return Status::Ok();
      }
      SortedSpillStore::RunCursor& rc = cursors[gen];
      if (Status st = DecodeStmtEntry(rc.Value(), out_entry); !st.ok()) {
        return st;
      }
      rc.Next();
      if (!rc.status().ok()) {
        return rc.status();
      }
      if (rc.Valid()) {
        heap.push(StmtHeapItem{gen, rc.Key()});
      }
      return Status::Ok();
    };

    std::string cur_key;
    while (!heap.empty()) {
      const StmtHeapItem first = heap.top();
      heap.pop();
      cur_key.assign(first.key.data(), first.key.size());

      WriteEntry acc_entry;
      if (Status st = read_and_advance(first.gen, &acc_entry); !st.ok()) {
        return abort_partial_commit(st);
      }

      while (!heap.empty() && heap.top().key == cur_key) {
        const size_t next_gen = heap.top().gen;
        heap.pop();
        WriteEntry next_entry;
        if (Status st = read_and_advance(next_gen, &next_entry); !st.ok()) {
          return abort_partial_commit(st);
        }
        acc_entry = MergeStatementEntry(&acc_entry, std::move(next_entry));
      }

      Status ov_st = Status::Ok();
      std::optional<uint64_t> ov_ts =
          override_cursor.TakeOverrideFor(cur_key, &ov_st);
      if (!ov_st.ok()) {
        return abort_partial_commit(ov_st);
      }

      if (Status st = PromoteStatementEntry(cur_key, std::move(acc_entry),
                                            ov_ts, stmt_read_ts, iso,
                                            pre_stmt_min_ts);
          !st.ok()) {
        return abort_partial_commit(st);
      }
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
}

void TxnWriteBuffer::Savepoint(std::string name) {
  savepoints_.push_back(SavepointEntry{
      std::move(name),
      UndoLogSize(),
      min_write_conflict_ts_,
  });
}

Status TxnWriteBuffer::UnwindUndoTo(size_t target_undo_pos) {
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
      const size_t cur_est =
          EntryEstimatedBytes(mem_it->first, mem_it->second.write_entry);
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
        const size_t cur_est =
            EntryEstimatedBytes(rec.key, decoded.write_entry);
        assert(committed_bytes_ >= cur_est &&
               "committed_bytes_ underflow during savepoint rollback");
        committed_bytes_ -= cur_est;
      }
    } else {
      assert(false &&
             "UndoRecord key missing from committed state during rollback");
    }

    if (rec.prev_entry.has_value()) {
      const size_t prev_est =
          EntryEstimatedBytes(rec.key, rec.prev_entry->write_entry);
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

TxnWriteBuffer::Iterator TxnWriteBuffer::NewCommittedIterator(
    std::string_view start_key, std::string_view end_key) const {
  if (live_committed_count_ == 0 || (!end_key.empty() && start_key >= end_key)) {
    return Iterator(this);
  }

  if (!committed_spill_.HasRuns()) {
    return Iterator(this, committed_mem_.lower_bound(start_key),
                    committed_mem_.end(), std::string(end_key));
  }

  return Iterator(this, start_key, end_key);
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
  assert(committed_mem_.empty() && committed_bytes_ == 0 &&
         "committed_bytes_ must be zero after Clear()");
}

}  // namespace rocksql
