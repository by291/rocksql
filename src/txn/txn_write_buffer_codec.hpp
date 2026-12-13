#pragma once

// =============================================================================
// txn/txn_write_buffer_codec.hpp — Internal Write-Buffer Spill Binary Codecs
// =============================================================================
//
// Private serialization, deserialization, and heap/batch byte estimators shared
// strictly by `TxnWriteBuffer` (`src/txn/txn_write_buffer.cpp`) for spilling
// statement mutations, EPQ conflict-timestamp overrides, committed mutations,
// and savepoint undo chunks to POSIX spill files.
//
// Binary Record Layouts (all fixed-width integers little-endian):
//   - Statement entry (`stmt_spill_`):
//       [is_delete: 1B][intent: 1B][value_bytes...]
//   - Conflict-ts override (`stmt_override_spill_`):
//       [conflict_ts: uint64 LE]
//   - Committed entry (`committed_spill_`):
//       [kind: 1B][intent: 1B][has_ts: 1B][conflict_ts?: uint64 LE][value_bytes...]
//   - Undo chunk (`undo_spill_`, concatenated `record_count` records):
//       [key_len: uint32 LE][key_bytes][prev_min_write_conflict_ts: uint64 LE]
//       [has_prev: 1B]
//       if has_prev == 1:
//         [kind: 1B (0|1)][intent: 1B][has_ts: 1B][conflict_ts?: uint64 LE]
//         [val_len: uint32 LE][val_bytes]
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "txn/txn_write_buffer.hpp"

namespace rocksql::txn_write_buffer_detail {

// -----------------------------------------------------------------------------
// Little-Endian Fixed-Width Serialization Helpers
// -----------------------------------------------------------------------------

void AppendU32Le(uint32_t value, std::string* dst);
[[nodiscard]] std::string EncodeU32Le(uint32_t value);
[[nodiscard]] uint32_t DecodeU32Le(const char* src) noexcept;

void AppendU64Le(uint64_t value, std::string* dst);
[[nodiscard]] std::string EncodeU64Le(uint64_t value);
[[nodiscard]] uint64_t DecodeU64Le(const char* src) noexcept;

// -----------------------------------------------------------------------------
// TxnWriteBufferCodec — Internal Binary Codecs & Memory/Batch Estimators
// -----------------------------------------------------------------------------
//
// Declared as a `friend` of `TxnWriteBuffer` so `CommittedEntryKind`,
// `InternalCommittedEntry`, and `UndoRecord` remain encapsulated private types
// without changing `TxnWriteBuffer`'s public API.
struct TxnWriteBufferCodec {
  // Estimated serialized RocksDB WriteBatch footprint for one MVCC entry:
  // `logical_key` + trailing 8-byte `~commit_ts` suffix + value/tombstone.
  [[nodiscard]] static size_t EntryEstimatedBytes(
      std::string_view logical_key, const WriteEntry& entry) noexcept;

  [[nodiscard]] static size_t StmtMemEntryBytes(
      std::string_view key, const WriteEntry& entry) noexcept;

  [[nodiscard]] static size_t OverrideMemEntryBytes(
      std::string_view key) noexcept;

  [[nodiscard]] static size_t CommittedMemEntryBytes(
      std::string_view key,
      const TxnWriteBuffer::InternalCommittedEntry& entry) noexcept;

  [[nodiscard]] static size_t UndoMemRecordBytes(
      const TxnWriteBuffer::UndoRecord& rec) noexcept;

  // Exact byte length of `rec` when serialized via `EncodeUndoRecord()`.
  [[nodiscard]] static size_t SerializedUndoRecordSize(
      const TxnWriteBuffer::UndoRecord& rec) noexcept;

  [[nodiscard]] static std::string EncodeStmtEntry(const WriteEntry& entry);
  [[nodiscard]] static Status DecodeStmtEntry(std::string_view payload,
                                              WriteEntry* out);

  [[nodiscard]] static std::string EncodeCommittedEntry(
      const TxnWriteBuffer::InternalCommittedEntry& entry);

  // Validates and parses only the fixed+optional header prefix of a committed
  // spill payload so `ERASED` checks, conflict-ts lookups, and compaction
  // drop filters avoid copying large row values.
  [[nodiscard]] static Status DecodeCommittedHeader(
      std::string_view payload, TxnWriteBuffer::CommittedEntryKind* out_kind,
      WriteIntent* out_intent, std::optional<uint64_t>* out_conflict_ts,
      size_t* out_header_len);

  [[nodiscard]] static Status DecodeCommittedEntry(
      std::string_view payload, TxnWriteBuffer::InternalCommittedEntry* out);

  [[nodiscard]] static Status EncodeUndoRecord(
      const TxnWriteBuffer::UndoRecord& rec, std::string* dst);

  [[nodiscard]] static Status DecodeUndoRecord(std::string_view chunk,
                                               size_t* pos,
                                               TxnWriteBuffer::UndoRecord* out);

  // Serializes an entire `undo_mem_` batch into a single pre-sized chunk for
  // positional `UndoSpillLog::PushChunk()`.
  [[nodiscard]] static Status EncodeUndoChunk(
      const std::vector<TxnWriteBuffer::UndoRecord>& records,
      std::string* out_chunk);

  // Decodes `expected_count` undo records from `chunk`, appending to `*out` and
  // adding decoded resident bytes to `*out_mem_bytes` only after the full chunk
  // validates with zero trailing bytes.
  [[nodiscard]] static Status DecodeUndoChunk(
      std::string_view chunk, size_t expected_count,
      std::vector<TxnWriteBuffer::UndoRecord>* out, size_t* out_mem_bytes);
};

}  // namespace rocksql::txn_write_buffer_detail
