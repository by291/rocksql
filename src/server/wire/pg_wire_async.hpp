#pragma once

// =============================================================================
// server/wire/pg_wire_async.hpp — Buffered Async Coroutine PostgreSQL v3 Codec
// =============================================================================
//
// Private header shared strictly inside `src/server/wire/` (`pg_wire.cpp`,
// `pg_connection.{hpp,cpp}`, `pg_server.cpp`). Isolates `<asio/...>` from
// public headers (`pg_wire.hpp`, `pg_server.hpp`) while providing a single
// unified buffered async wire I/O layer (`BufferedAsyncStream`) over
// `asio::awaitable`:
//
//   - Inbound `8 KiB` read buffer batches pipelined PostgreSQL v3 frontend
//     frames into a single `async_read_some()` syscall and enables zero-syscall
//     non-blocking lookahead (`TryReadBufferedMessage()`) for pipelined
//     `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` fusion.
//   - Outbound `8 KiB` write buffer (`wire_detail::PacketBuffer`) coalesces
//     multi-frame replies (`'1'`, `'2'`, `'T'`, `'D'`, `'C'`, `'Z'`) into a
//     single `async_write()` syscall with automatic threshold flushing and
//     explicit PostgreSQL `pq_flush()` flushes before socket reads, on
//     `FlushMsg` ('H'), between streaming batches, and on startup/fatal paths.
//   - All async operations use `asio::as_tuple(asio::use_awaitable)` so socket
//     EOF, peer resets, and graceful-shutdown cancellations return structured
//     `Status` or `EofMsg` without throwing exceptions on normal disconnects.
// =============================================================================

#include <asio/awaitable.hpp>
#include <asio/generic/stream_protocol.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql::wire_async {

// Unified async stream socket supporting both IPv4/IPv6 TCP sockets accepted
// by `PgServer` and `AF_UNIX` `socketpair()` descriptors used in unit tests.
using AsyncStream = asio::generic::stream_protocol::socket;

// Lock-free relaxed-atomic counters tracking real socket read/write syscalls,
// `CooperativeScheduler` submissions, and fused Extended Query pipeline hops.
// Aligned to 128 bytes (covering both 64-byte x86 and 128-byte Apple Silicon
// coherence lines) to prevent false sharing across reactors and workers.
struct alignas(128) WireIoCounters {
  std::atomic<uint64_t> read_syscalls{0};
  std::atomic<uint64_t> write_syscalls{0};
  std::atomic<uint64_t> scheduler_hops{0};
  std::atomic<uint64_t> fused_pipeline_hops{0};
};

// Outcome of a zero-byte socket readability wait (`WaitReadable()`).
enum class WaitReadableStatus : uint8_t {
  READY,      // Bytes are already buffered or the socket is readable / EOF.
  CANCELLED,  // Cancelled via `CancelSocket()` (notify wakeup, terminate, stop).
  ERROR,      // Non-cancel socket error.
};

// Unified buffered async stream wrapping `AsyncStream` with an `8 KiB` inbound
// read buffer and an `8 KiB` outbound write buffer.
class BufferedAsyncStream {
 public:
  static constexpr size_t kReadBufferBytes = 8192;
  static constexpr size_t kWriteFlushThresholdBytes = 8192;

  explicit BufferedAsyncStream(
      std::shared_ptr<AsyncStream> stream,
      std::shared_ptr<WireIoCounters> counters = nullptr);

  BufferedAsyncStream(const BufferedAsyncStream&) = delete;
  BufferedAsyncStream& operator=(const BufferedAsyncStream&) = delete;

  // Reads exactly `len` bytes into `dst`, draining `read_buf_` first and
  // issuing `async_read_some()` only when `read_buf_` is empty. For large
  // payloads (`len >= kReadBufferBytes`) when `read_buf_` is empty, reads
  // directly into `dst` to avoid an extra copy.
  [[nodiscard]] asio::awaitable<Status> ReadExact(void* dst, size_t len);

  // Drains and discards `len` bytes from `read_buf_` and the underlying socket.
  [[nodiscard]] asio::awaitable<Status> DrainBytes(size_t len);

  // Compacts any unread tail to the front of `read_buf_` and issues one
  // `async_read_some()` appending into the remaining free space. Returns the
  // number of bytes appended (`0` on clean EOF).
  [[nodiscard]] asio::awaitable<Result<size_t>> AppendToReadBuffer();

  // Pure non-blocking synchronous decoder over bytes already resident in
  // `read_buf_` (zero syscalls):
  //   - Returns `std::nullopt` without advancing `read_pos_` if fewer than 5
  //     header bytes or fewer than `5 + body_len` bytes are buffered.
  //   - Returns a decoded `FrontendMessage` (or protocol/length error `Status`)
  //     and advances `read_pos_` when a complete frame or invalid header length
  //     is buffered.
  [[nodiscard]] std::optional<Result<FrontendMessage>> TryReadBufferedMessage();

  // Peeks the 5-byte PG v3 frontend header at `read_buf_[read_pos_]`.
  // Precondition: `BufferedInputBytes() >= 5`.
  void PeekBufferedHeader(char* out_type, uint32_t* out_len) const noexcept;

  // Advances `read_pos_` by `n` bytes (precondition: `n <= BufferedInputBytes()`).
  void ConsumeBufferedBytes(size_t n) noexcept;

  [[nodiscard]] bool HasBufferedInput() const noexcept {
    return read_pos_ < read_end_;
  }
  [[nodiscard]] size_t BufferedInputBytes() const noexcept {
    return read_end_ - read_pos_;
  }

  // Outbound write buffer accessors and flush primitives:
  [[nodiscard]] wire_detail::PacketBuffer& write_buf() noexcept {
    return write_buf_;
  }
  [[nodiscard]] const wire_detail::PacketBuffer& write_buf() const noexcept {
    return write_buf_;
  }
  [[nodiscard]] bool HasBufferedOutput() const noexcept {
    return !write_buf_.empty();
  }
  [[nodiscard]] bool ShouldFlushOutput() const noexcept {
    return write_buf_.size() >= kWriteFlushThresholdBytes;
  }

  // Writes all buffered outbound bytes in a single `asio::async_write()` call
  // and clears `write_buf_`. No-op if `write_buf_` is empty.
  [[nodiscard]] asio::awaitable<Status> Flush();

  // Flushes `write_buf_` iff `write_buf_.size() >= kWriteFlushThresholdBytes`.
  [[nodiscard]] asio::awaitable<Status> FlushIfAboveThreshold();

  // Non-blocking zero-byte probe returning true if `read_buf_` has unread bytes
  // or the underlying socket already has inbound data / EOF queued in the
  // kernel receive buffer. Used by `PgConnection::Serve()` so high-rate
  // `LISTEN / NOTIFY` floods never starve inbound client commands (`UNLISTEN`,
  // `Terminate`, queries).
  [[nodiscard]] bool IsSocketReadableNow() const noexcept;

  // Waits without consuming any bytes until `read_buf_` is non-empty or the
  // underlying socket becomes readable (or is cancelled). Used strictly while
  // the session is `IDLE` so asynchronous `NotificationResponse` ('A') wakeups
  // can cancel the wait and flush `'A'` frames without ever cancelling a
  // multi-chunk `ReadMessage()` mid-frame.
  [[nodiscard]] asio::awaitable<WaitReadableStatus> WaitReadable();

  // Cancels any in-flight async socket operation (used by `TerminateCallback`
  // and `LISTEN / NOTIFY` idle wakeups).
  void CancelSocket() noexcept;

  [[nodiscard]] const std::shared_ptr<AsyncStream>& raw_stream()
      const noexcept {
    return stream_;
  }

  [[nodiscard]] uint64_t read_syscalls() const noexcept {
    return read_syscalls_;
  }
  [[nodiscard]] uint64_t write_syscalls() const noexcept {
    return write_syscalls_;
  }

 private:
  std::shared_ptr<AsyncStream> stream_;
  std::shared_ptr<WireIoCounters> counters_;
  std::array<uint8_t, kReadBufferBytes> read_buf_{};
  size_t read_pos_ = 0;
  size_t read_end_ = 0;
  wire_detail::PacketBuffer write_buf_;
  uint64_t read_syscalls_ = 0;
  uint64_t write_syscalls_ = 0;
};

// -----------------------------------------------------------------------------
// Zero-Syscall Frame Appenders (write directly into `stream.write_buf()`)
// -----------------------------------------------------------------------------

void AppendStartupOk(BufferedAsyncStream& stream, uint32_t backend_pid,
                     uint32_t secret_key, std::string_view timezone = "UTC");

void AppendParameterStatus(BufferedAsyncStream& stream, std::string_view key,
                           std::string_view val);

void AppendRawBytes(BufferedAsyncStream& stream, std::string_view bytes);

void AppendParseComplete(BufferedAsyncStream& stream);
void AppendBindComplete(BufferedAsyncStream& stream);
void AppendCloseComplete(BufferedAsyncStream& stream);

[[nodiscard]] Status AppendParameterDescription(
    BufferedAsyncStream& stream, const std::vector<LogicalType>& param_types);

void AppendRowDescription(BufferedAsyncStream& stream,
                          const std::vector<ColumnSchema>& columns);

void AppendNoData(BufferedAsyncStream& stream);
void AppendEmptyQueryResponse(BufferedAsyncStream& stream);
void AppendErrorResponse(BufferedAsyncStream& stream, const Status& err);
void AppendFatalErrorResponse(BufferedAsyncStream& stream, const Status& err);
void AppendNotificationResponse(BufferedAsyncStream& stream,
                                uint32_t sender_pid, std::string_view channel,
                                std::string_view payload);
void AppendCopyInResponse(BufferedAsyncStream& stream, uint8_t overall_format,
                          uint16_t num_cols);
void AppendCopyOutResponse(BufferedAsyncStream& stream, uint8_t overall_format,
                           uint16_t num_cols);
void AppendCopyData(BufferedAsyncStream& stream, std::string_view payload);
void AppendCopyDone(BufferedAsyncStream& stream);
void AppendCommandComplete(BufferedAsyncStream& stream, std::string_view tag);
void AppendReadyForQuery(BufferedAsyncStream& stream, char txn_status = 'I');

// -----------------------------------------------------------------------------
// Buffered Async Coroutine Read / Write Primitives (implemented in pg_wire.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] asio::awaitable<Result<StartupOutcome>> ReadStartupOrCancel(
    BufferedAsyncStream& stream);

// Appends `StartupOk` frames and flushes immediately so the client receives
// `ReadyForQuery` ('Z') before sending its first SQL statement.
[[nodiscard]] asio::awaitable<Status> SendStartupOk(
    BufferedAsyncStream& stream, uint32_t backend_pid, uint32_t secret_key,
    std::string_view timezone = "UTC");

[[nodiscard]] asio::awaitable<Status> SendParameterStatus(
    BufferedAsyncStream& stream, std::string_view key, std::string_view val);

// Reads the next PostgreSQL v3 frontend message from `stream`, consuming
// already-buffered frames from `read_buf_` before issuing `async_read_some()`.
[[nodiscard]] asio::awaitable<Result<FrontendMessage>> ReadMessage(
    BufferedAsyncStream& stream);

[[nodiscard]] asio::awaitable<Status> SendQueryResult(
    BufferedAsyncStream& stream, const QueryResult& res,
    const TimeZoneSpec* tz = nullptr);

// Appends pre-encoded PostgreSQL v3 backend frames (`DataRow`s plus optional
// `CommandComplete` / `PortalSuspended`) into `stream.write_buf()` and flushes
// if the outbound threshold is reached.
[[nodiscard]] asio::awaitable<Status> SendRawBytes(BufferedAsyncStream& stream,
                                                   std::string_view bytes);

[[nodiscard]] asio::awaitable<Status> SendParseComplete(
    BufferedAsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendBindComplete(
    BufferedAsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendCloseComplete(
    BufferedAsyncStream& stream);

[[nodiscard]] asio::awaitable<Status> SendParameterDescription(
    BufferedAsyncStream& stream, const std::vector<LogicalType>& param_types);

[[nodiscard]] asio::awaitable<Status> SendRowDescription(
    BufferedAsyncStream& stream, const std::vector<ColumnSchema>& columns);

[[nodiscard]] asio::awaitable<Status> SendNoData(BufferedAsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendEmptyQueryResponse(
    BufferedAsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendErrorResponse(
    BufferedAsyncStream& stream, const Status& err);

// Appends a `FATAL` `ErrorResponse` ('E') and flushes immediately prior to
// tearing down the connection.
[[nodiscard]] asio::awaitable<Status> SendFatalErrorResponse(
    BufferedAsyncStream& stream, const Status& err);

[[nodiscard]] asio::awaitable<Status> SendReadyForQuery(
    BufferedAsyncStream& stream, char txn_status = 'I');

}  // namespace rocksql::wire_async
