#pragma once

// =============================================================================
// server/wire/wire_codec.hpp — Low-Level PostgreSQL Wire Framing & Socket I/O
// =============================================================================
//
// Private framing and binary codec primitives shared strictly inside
// `src/server/` (`pg_wire.cpp` and future wire extensions such as SCRAM
// authentication, `COPY`, or binary parameter/result codecs):
//
//   1. Exact blocking socket I/O (`ReadExact`, `ReadTypeByteOrEof`, `WriteAll`,
//      `DrainBytes`) handling partial reads/writes, `EINTR`, and SIGPIPE.
//   2. `PacketBuffer`: big-endian outbound frame builder with length-patching
//      (`BeginFrame` / `FinishFrame`) and buffered `Flush`.
//   3. `PayloadReader`: bounds-checked big-endian inbound payload cursor that
//      maps every truncation or trailing-byte error to `08P01`
//      (`SqlState::PROTOCOL_VIOLATION`) while keeping stream framing aligned.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/status.hpp"

namespace rocksql {
class DataChunk;
class TimeZoneSpec;
class Value;
}  // namespace rocksql

namespace rocksql::wire_detail {

// -----------------------------------------------------------------------------
// Exact Blocking Socket I/O Helpers
// -----------------------------------------------------------------------------

// Formats a thread-safe errno diagnostic for socket read/write/option errors.
[[nodiscard]] Status IoError(std::string_view context, int errnum);

// Reads exactly `len` bytes from `fd`, looping across partial reads and `EINTR`.
// Returns an error on unexpected EOF (`read() == 0`) or socket failure.
[[nodiscard]] Status ReadExact(int fd, void* dst, size_t len);

// Reads the first byte (`msg_type`) of a post-startup frontend message while
// distinguishing clean EOF at the message boundary from mid-stream errors.
// Sets `*out_eof = true` iff `read()` returns 0 before any byte is received.
[[nodiscard]] Status ReadTypeByteOrEof(int fd, char* out_type, bool* out_eof);

// Writes all `len` bytes to `fd`, handling partial writes, `EINTR`, and
// SIGPIPE suppression (`MSG_NOSIGNAL` on Linux; `SO_NOSIGPIPE`/`SIG_IGN` on
// macOS). Falls back to `::write` on non-socket fds (`ENOTSOCK`) in tests.
[[nodiscard]] Status WriteAll(int fd, const void* src, size_t len);

// Drains `len` bytes from `fd` into a fixed stack buffer so unsupported or
// rejected frames do not allocate large heap buffers or break stream framing.
[[nodiscard]] Status DrainBytes(int fd, size_t len);

// -----------------------------------------------------------------------------
// Outbound Big-Endian Frame Builder
// -----------------------------------------------------------------------------

class PacketBuffer {
 public:
  void Reserve(size_t bytes) { buf_.reserve(bytes); }

  [[nodiscard]] size_t size() const noexcept { return buf_.size(); }
  [[nodiscard]] bool empty() const noexcept { return buf_.empty(); }
  [[nodiscard]] const std::string& data() const noexcept { return buf_; }
  [[nodiscard]] std::string TakeData() noexcept { return std::move(buf_); }
  void Clear() noexcept { buf_.clear(); }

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

  // Writes all buffered bytes to `fd` and clears the internal buffer.
  [[nodiscard]] Status Flush(int fd);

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
void AppendDataRow(PacketBuffer* buf, const std::vector<Value>& row,
                   const TimeZoneSpec* tz = nullptr);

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

}  // namespace rocksql::wire_detail
