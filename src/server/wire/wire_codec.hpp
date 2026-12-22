#pragma once

// =============================================================================
// server/wire/wire_codec.hpp — Low-Level PostgreSQL Wire Framing & Socket I/O
// =============================================================================
//
// Private framing and binary codec primitives shared strictly inside
// `src/server/` (`pg_wire.cpp` and future wire extensions such as SCRAM
// authentication, `COPY`, or binary parameter/result codecs):
//
//   1. `PacketBuffer`: big-endian outbound frame builder with length-patching
//      (`BeginFrame` / `FinishFrame`).
//   2. `PayloadReader`: bounds-checked big-endian inbound payload cursor that
//      maps every truncation or trailing-byte error to `08P01`
//      (`SqlState::PROTOCOL_VIOLATION`) while keeping stream framing aligned.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "server/session.hpp"

namespace rocksql {
class DataChunk;
class TimeZoneSpec;
class Value;
}  // namespace rocksql

namespace rocksql::wire_detail {

// Target per-hop wire batch limits between `CooperativeScheduler` and Asio
// `async_write`: bounds server RAM per connection while amortizing
// coroutine/scheduler switches.
inline constexpr size_t kWireStreamBatchMaxRows = 4096;
inline constexpr size_t kWireStreamBatchTargetBytes = 64u * 1024u;

// Formats a thread-safe errno diagnostic for socket option errors.
[[nodiscard]] Status IoError(std::string_view context, int errnum);

// -----------------------------------------------------------------------------
// Outbound Big-Endian Frame Builder
// -----------------------------------------------------------------------------

class PacketBuffer {
 public:
  void Reserve(size_t bytes) { buf_.reserve(bytes); }

  [[nodiscard]] size_t size() const noexcept { return buf_.size(); }
  [[nodiscard]] size_t capacity() const noexcept { return buf_.capacity(); }
  [[nodiscard]] bool empty() const noexcept { return buf_.empty(); }
  [[nodiscard]] const std::string& data() const noexcept { return buf_; }
  [[nodiscard]] std::string_view view() const noexcept { return buf_; }
  [[nodiscard]] std::string TakeData() noexcept { return std::move(buf_); }
  void Swap(PacketBuffer& other) noexcept { buf_.swap(other.buf_); }
  void Clear() noexcept { buf_.clear(); }
  void ResetAndShrinkIfLarge(size_t max_retained_bytes,
                             size_t reserve_bytes = 0) {
    if (buf_.capacity() > max_retained_bytes) {
      std::string{}.swap(buf_);
      if (reserve_bytes > 0) {
        buf_.reserve(reserve_bytes);
      }
    } else {
      buf_.clear();
    }
  }

  void AppendByte(char c) { buf_.push_back(c); }
  void AppendBytes(std::string_view sv) { buf_.append(sv.data(), sv.size()); }

  void AppendCString(std::string_view sv) {
    buf_.append(sv.data(), sv.size());
    buf_.push_back('\0');
  }

  void AppendUInt16(uint16_t v);
  void AppendInt16(int16_t v);
  void AppendUInt32(uint32_t v);
  void AppendInt32(int32_t v);

  // Begins a typed backend frame (`[char type][uint32 len=0 placeholder]`).
  // Must be closed with `FinishFrame(offset)` once the frame body is written.
  [[nodiscard]] size_t BeginFrame(char type);

  // Patches the 4-byte length field at `header_offset + 1` with the total byte
  // count of `[len][body]` (excluding the 1-byte message tag).
  void FinishFrame(size_t header_offset);

 private:
  std::string buf_;
};

// -----------------------------------------------------------------------------
// Bounds-Checked Inbound Payload Cursor
// -----------------------------------------------------------------------------

// Reads typed big-endian fields sequentially from an already-framed message
// payload buffer. Every boundary violation returns `SqlState::PROTOCOL_VIOLATION`
// (`08P01`) without desynchronizing the underlying socket stream.
class PayloadReader {
 public:
  PayloadReader(std::string_view payload, std::string_view msg_name) noexcept
      : payload_(payload), msg_name_(msg_name) {}

  [[nodiscard]] size_t Remaining() const noexcept {
    return payload_.size() - pos_;
  }

  [[nodiscard]] Status ReadByte(char* out);
  [[nodiscard]] Status ReadInt16(int16_t* out);
  [[nodiscard]] Status ReadUInt32(uint32_t* out);
  [[nodiscard]] Status ReadInt32(int32_t* out);
  [[nodiscard]] Status ReadCString(std::string* out);
  [[nodiscard]] Status ReadBytes(size_t len, std::string* out);
  [[nodiscard]] Status EnsureFullyConsumed() const;

 private:
  [[nodiscard]] Status Truncated(std::string_view field) const;

  std::string_view payload_;
  std::string_view msg_name_;
  size_t pos_ = 0;
};

// -----------------------------------------------------------------------------
// Shared Backend Result Frame Encoders (defined in pg_wire.cpp)
// -----------------------------------------------------------------------------

// Appends one PostgreSQL v3 `DataRow` ('D') frame from a materialized row.
// When `tz != nullptr`, `TIMESTAMPTZ` values format in `*tz` (async-safe on
// shared `io_context` threads without relying on `thread_local`).
void AppendDataRow(PacketBuffer* buf, std::span<const Value> row,
                   const TimeZoneSpec* tz = nullptr);

inline void AppendDataRow(PacketBuffer* buf, const std::vector<Value>& row,
                          const TimeZoneSpec* tz = nullptr) {
  AppendDataRow(buf, std::span<const Value>(row), tz);
}

// Encodes rows `[start_row, end_row)` directly from columnar `DataChunk`
// `Vector`s as PostgreSQL v3 `DataRow` ('D') frames without allocating
// intermediate `std::vector<Value>` row tuples.
void AppendDataChunkRows(PacketBuffer* buf, const DataChunk& chunk,
                         size_t start_row, size_t end_row,
                         const TimeZoneSpec* tz = nullptr);

// Appends a `CommandComplete` ('C') frame carrying `tag`.
void AppendCommandComplete(PacketBuffer* buf, std::string_view tag);

// Appends a `PortalSuspended` ('s') frame.
void AppendPortalSuspended(PacketBuffer* buf);

// -----------------------------------------------------------------------------
// PostgreSQL v3 Streaming Result Batch Sink
// -----------------------------------------------------------------------------

// Protocol-specific `ResultBatchSink` implementation encoding zero-copy
// `DataChunk` slices and terminal `'C'`/`'s'` frames directly into a
// `PacketBuffer` inside `CooperativeScheduler` tasks (keeping `io_thread_`
// free of wire-formatting CPU while enforcing exact 64 KiB / 4096-row flush
// bounds).
class PgWireBatchSink final : public ResultBatchSink {
 public:
  explicit PgWireBatchSink(size_t max_rows = kWireStreamBatchMaxRows,
                           size_t target_bytes = kWireStreamBatchTargetBytes,
                           size_t initial_reserve_bytes = 4096);

  void ConsumeChunkSlice(const DataChunk& chunk, size_t start_row,
                         size_t row_count, const TimeZoneSpec* tz) override;

  void ConsumeSingleRow(std::span<const Value> row,
                        const TimeZoneSpec* tz) override;

  [[nodiscard]] bool ShouldYieldBatch() const noexcept override;
  [[nodiscard]] size_t MaxRowsRemaining() const noexcept override;

  void OnPortalSuspended() override;
  void OnCommandComplete(std::string_view command_tag) override;

  // Upper bound above which `Reset()` releases oversized buffer capacity so
  // idle connections never hoard multi-megabyte buffers after a large result.
  static constexpr size_t kMaxRetainedBufferBytes = 1024u * 1024u;
  // Minimum payload size eligible for zero-copy buffer swap into an empty
  // destination `PacketBuffer` in `DrainTo()`.
  static constexpr size_t kSwapMinBytes = 16u * 1024u;

  // Resets row counter and clears the internal `PacketBuffer` for reuse across
  // queries/batches while preserving allocated capacity (shrinking only when
  // capacity exceeds `kMaxRetainedBufferBytes`).
  void Reset(size_t max_rows = kWireStreamBatchMaxRows,
             size_t target_bytes = kWireStreamBatchTargetBytes);

  // Transfers all accumulated PostgreSQL v3 wire bytes into `dst` and resets
  // this sink for reuse. Swaps storage zero-copy when `dst` is empty and the
  // batch size lies in `[kSwapMinBytes, kMaxRetainedBufferBytes]`; otherwise
  // appends in place so small OLTP replies keep `pkt_` capacity warm.
  void DrainTo(PacketBuffer* dst);

  // Moves accumulated encoded PostgreSQL v3 wire bytes out of the internal
  // `PacketBuffer` and resets the row counter for reuse.
  [[nodiscard]] std::string TakeWireBytes() noexcept;

  [[nodiscard]] size_t rows_emitted() const noexcept { return rows_emitted_; }
  [[nodiscard]] size_t buffered_bytes() const noexcept { return pkt_.size(); }

 private:
  size_t max_rows_;
  size_t target_bytes_;
  PacketBuffer pkt_;
  size_t rows_emitted_ = 0;
};

// -----------------------------------------------------------------------------
// PostgreSQL v3 Bind Parameter & Format-Code Decoder
// -----------------------------------------------------------------------------

// Validates PostgreSQL v3 `param_formats` and `result_formats` (including exact
// `result_formats` arity validation against `result_column_count` -> `08P01`)
// and decodes `param_values` (both text and supported binary wire encodings:
// `BYTEA`, `UUID`, `JSONB`, `TIMESTAMPTZ`, `INTERVAL`) against `param_types`
// using the explicit session `tz` (defaulting to UTC when null).
[[nodiscard]] Result<std::vector<Value>> DecodeBindParams(
    std::span<const LogicalType> param_types, size_t result_column_count,
    const std::vector<int16_t>& param_formats,
    const std::vector<std::optional<std::string>>& param_values,
    const std::vector<int16_t>& result_formats,
    const TimeZoneSpec* tz = nullptr);

}  // namespace rocksql::wire_detail
