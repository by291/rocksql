// =============================================================================
// txn/txn_write_buffer_codec.cpp — Internal Write-Buffer Spill Binary Codecs
// =============================================================================

#include "txn/txn_write_buffer_codec.hpp"

#include <limits>
#include <utility>

namespace rocksql::txn_write_buffer_detail {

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

std::string EncodeU32Le(uint32_t value) {
  std::string out;
  out.reserve(sizeof(uint32_t));
  AppendU32Le(value, &out);
  return out;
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

std::string EncodeU64Le(uint64_t value) {
  std::string out;
  out.reserve(sizeof(uint64_t));
  AppendU64Le(value, &out);
  return out;
}

uint64_t DecodeU64Le(const char* src) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(src);
  uint64_t value = 0;
  for (size_t i = 0; i < 8; ++i) {
    value |= static_cast<uint64_t>(p[i]) << (i * 8U);
  }
  return value;
}

// -----------------------------------------------------------------------------
// Byte Footprint Estimators
// -----------------------------------------------------------------------------

size_t TxnWriteBufferCodec::EntryEstimatedBytes(
    std::string_view logical_key, const WriteEntry& entry) noexcept {
  return logical_key.size() + entry.value.size() + sizeof(uint64_t);
}

size_t TxnWriteBufferCodec::StmtMemEntryBytes(
    std::string_view key, const WriteEntry& entry) noexcept {
  return TxnWriteBuffer::kMapNodeOverheadBytes + key.size() +
         entry.value.size();
}

size_t TxnWriteBufferCodec::OverrideMemEntryBytes(
    std::string_view key) noexcept {
  return TxnWriteBuffer::kMapNodeOverheadBytes + key.size() + sizeof(uint64_t);
}

size_t TxnWriteBufferCodec::CommittedMemEntryBytes(
    std::string_view key,
    const TxnWriteBuffer::InternalCommittedEntry& entry) noexcept {
  return TxnWriteBuffer::kMapNodeOverheadBytes + key.size() +
         entry.write_entry.value.size();
}

size_t TxnWriteBufferCodec::UndoMemRecordBytes(
    const TxnWriteBuffer::UndoRecord& rec) noexcept {
  return TxnWriteBuffer::kMapNodeOverheadBytes + rec.key.size() +
         (rec.prev_entry.has_value() ? rec.prev_entry->write_entry.value.size()
                                     : 0);
}

size_t TxnWriteBufferCodec::SerializedUndoRecordSize(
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

// -----------------------------------------------------------------------------
// Statement & Committed Entry Codecs
// -----------------------------------------------------------------------------

std::string TxnWriteBufferCodec::EncodeStmtEntry(const WriteEntry& entry) {
  std::string out;
  out.reserve(2 + entry.value.size());
  out.push_back(static_cast<char>(entry.is_delete ? 1 : 0));
  out.push_back(
      static_cast<char>(entry.intent == WriteIntent::INSERT ? 0 : 1));
  out.append(entry.value);
  return out;
}

Status TxnWriteBufferCodec::DecodeStmtEntry(std::string_view payload,
                                            WriteEntry* out) {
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

std::string TxnWriteBufferCodec::EncodeCommittedEntry(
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

Status TxnWriteBufferCodec::DecodeCommittedHeader(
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

Status TxnWriteBufferCodec::DecodeCommittedEntry(
    std::string_view payload, TxnWriteBuffer::InternalCommittedEntry* out) {
  TxnWriteBuffer::CommittedEntryKind kind{};
  WriteIntent intent = WriteIntent::UPDATE_OR_DELETE;
  std::optional<uint64_t> conflict_ts;
  size_t hdr_len = 0;
  if (Status st = DecodeCommittedHeader(payload, &kind, &intent, &conflict_ts,
                                        &hdr_len);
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

// -----------------------------------------------------------------------------
// Undo Record & Chunk Codecs
// -----------------------------------------------------------------------------

Status TxnWriteBufferCodec::EncodeUndoRecord(
    const TxnWriteBuffer::UndoRecord& rec, std::string* dst) {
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

Status TxnWriteBufferCodec::DecodeUndoRecord(std::string_view chunk,
                                             size_t* pos,
                                             TxnWriteBuffer::UndoRecord* out) {
  if (*pos + sizeof(uint32_t) > chunk.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted undo spill chunk: truncated key_len");
  }
  const uint32_t key_len = DecodeU32Le(chunk.data() + *pos);
  *pos += sizeof(uint32_t);
  if (*pos + key_len + sizeof(uint64_t) + 1 > chunk.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted undo spill chunk: truncated header");
  }

  out->key.assign(chunk.data() + *pos, key_len);
  *pos += key_len;
  out->prev_min_write_conflict_ts = DecodeU64Le(chunk.data() + *pos);
  *pos += sizeof(uint64_t);
  const uint8_t has_prev = static_cast<uint8_t>(chunk[*pos]);
  *pos += 1;
  if (has_prev > 1) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted undo spill chunk: invalid has_prev");
  }

  out->prev_entry.reset();
  if (has_prev == 0) {
    return Status::Ok();
  }

  if (*pos + 3 > chunk.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted undo spill chunk: truncated prev_entry flags");
  }
  const uint8_t kind_raw = static_cast<uint8_t>(chunk[*pos]);
  const uint8_t intent_raw = static_cast<uint8_t>(chunk[*pos + 1]);
  const uint8_t has_ts_raw = static_cast<uint8_t>(chunk[*pos + 2]);
  *pos += 3;
  // Undo records capture only pre-existing live PUT/DELETE entries, never
  // ERASED shadow markers.
  if (kind_raw > 1 || intent_raw > 1 || has_ts_raw > 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "corrupted undo spill chunk: invalid prev_entry flags");
  }

  TxnWriteBuffer::InternalCommittedEntry prev;
  prev.kind = static_cast<TxnWriteBuffer::CommittedEntryKind>(kind_raw);
  prev.write_entry.is_delete =
      (prev.kind == TxnWriteBuffer::CommittedEntryKind::DELETE);
  prev.write_entry.intent = (intent_raw == 0) ? WriteIntent::INSERT
                                              : WriteIntent::UPDATE_OR_DELETE;
  if (has_ts_raw == 1) {
    if (*pos + sizeof(uint64_t) > chunk.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "corrupted undo spill chunk: truncated prev conflict_ts");
    }
    prev.conflict_ts = DecodeU64Le(chunk.data() + *pos);
    *pos += sizeof(uint64_t);
  }

  if (*pos + sizeof(uint32_t) > chunk.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted undo spill chunk: truncated prev value_len");
  }
  const uint32_t val_len = DecodeU32Le(chunk.data() + *pos);
  *pos += sizeof(uint32_t);
  if (*pos + val_len > chunk.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupted undo spill chunk: truncated prev value");
  }
  prev.write_entry.value.assign(chunk.data() + *pos, val_len);
  *pos += val_len;
  out->prev_entry = std::move(prev);
  return Status::Ok();
}

Status TxnWriteBufferCodec::EncodeUndoChunk(
    const std::vector<TxnWriteBuffer::UndoRecord>& records,
    std::string* out_chunk) {
  out_chunk->clear();
  size_t total_chunk_bytes = 0;
  for (const TxnWriteBuffer::UndoRecord& rec : records) {
    total_chunk_bytes += SerializedUndoRecordSize(rec);
  }
  out_chunk->reserve(total_chunk_bytes);

  for (const TxnWriteBuffer::UndoRecord& rec : records) {
    if (Status st = EncodeUndoRecord(rec, out_chunk); !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

Status TxnWriteBufferCodec::DecodeUndoChunk(
    std::string_view chunk, size_t expected_count,
    std::vector<TxnWriteBuffer::UndoRecord>* out, size_t* out_mem_bytes) {
  size_t pos = 0;
  out->reserve(out->size() + expected_count);
  size_t added_mem_bytes = 0;

  for (size_t i = 0; i < expected_count; ++i) {
    TxnWriteBuffer::UndoRecord rec;
    if (Status st = DecodeUndoRecord(chunk, &pos, &rec); !st.ok()) {
      return st;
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

}  // namespace rocksql::txn_write_buffer_detail
