// =============================================================================
// server/wire/wire_codec.cpp — Low-Level PostgreSQL Wire Framing & Socket I/O
// =============================================================================
//
// Implements exact blocking socket I/O, `PacketBuffer`, and `PayloadReader`
// declared in `server/wire/wire_codec.hpp`.
// =============================================================================

#include "server/wire/wire_codec.hpp"

#include <arpa/inet.h>

#include <cstring>
#include <string>
#include <string_view>
#include <system_error>

namespace rocksql::wire_detail {

Status IoError(std::string_view context, int errnum) {
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      std::string(context) + ": " +
          std::error_code(errnum, std::generic_category()).message());
}

// -----------------------------------------------------------------------------
// PacketBuffer Implementation
// -----------------------------------------------------------------------------

void PacketBuffer::AppendUInt16(uint16_t v) {
  const uint16_t be = htons(v);
  const auto* p = reinterpret_cast<const char*>(&be);
  buf_.append(p, sizeof(be));
}

void PacketBuffer::AppendInt16(int16_t v) {
  AppendUInt16(static_cast<uint16_t>(v));
}

void PacketBuffer::AppendUInt32(uint32_t v) {
  const uint32_t be = htonl(v);
  const auto* p = reinterpret_cast<const char*>(&be);
  buf_.append(p, sizeof(be));
}

void PacketBuffer::AppendInt32(int32_t v) {
  AppendUInt32(static_cast<uint32_t>(v));
}

size_t PacketBuffer::BeginFrame(char type) {
  const size_t header_offset = buf_.size();
  AppendByte(type);
  AppendUInt32(0);
  return header_offset;
}

void PacketBuffer::FinishFrame(size_t header_offset) {
  const uint32_t frame_len =
      static_cast<uint32_t>(buf_.size() - header_offset - 1);
  const uint32_t be = htonl(frame_len);
  std::memcpy(buf_.data() + header_offset + 1, &be, sizeof(be));
}

// -----------------------------------------------------------------------------
// PayloadReader Implementation
// -----------------------------------------------------------------------------

Status PayloadReader::ReadByte(char* out) {
  if (Remaining() < 1) {
    return Truncated("byte");
  }
  *out = payload_[pos_++];
  return Status::Ok();
}

Status PayloadReader::ReadInt16(int16_t* out) {
  if (Remaining() < sizeof(uint16_t)) {
    return Truncated("int16");
  }
  uint16_t be = 0;
  std::memcpy(&be, payload_.data() + pos_, sizeof(be));
  pos_ += sizeof(be);
  *out = static_cast<int16_t>(ntohs(be));
  return Status::Ok();
}

Status PayloadReader::ReadUInt32(uint32_t* out) {
  if (Remaining() < sizeof(uint32_t)) {
    return Truncated("uint32");
  }
  uint32_t be = 0;
  std::memcpy(&be, payload_.data() + pos_, sizeof(be));
  pos_ += sizeof(be);
  *out = ntohl(be);
  return Status::Ok();
}

Status PayloadReader::ReadInt32(int32_t* out) {
  uint32_t u = 0;
  if (Status st = ReadUInt32(&u); !st.ok()) {
    return st;
  }
  *out = static_cast<int32_t>(u);
  return Status::Ok();
}

Status PayloadReader::ReadCString(std::string* out) {
  const size_t nul = payload_.find('\0', pos_);
  if (nul == std::string_view::npos) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "malformed PostgreSQL " + std::string(msg_name_) +
            " message: unterminated string");
  }
  out->assign(payload_.data() + pos_, nul - pos_);
  pos_ = nul + 1;
  return Status::Ok();
}

Status PayloadReader::ReadBytes(size_t len, std::string* out) {
  if (Remaining() < len) {
    return Truncated("payload bytes");
  }
  out->assign(payload_.data() + pos_, len);
  pos_ += len;
  return Status::Ok();
}

Status PayloadReader::EnsureFullyConsumed() const {
  if (pos_ != payload_.size()) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "malformed PostgreSQL " + std::string(msg_name_) +
            " message: unexpected trailing bytes");
  }
  return Status::Ok();
}

Status PayloadReader::Truncated(std::string_view field) const {
  return Status::Error(
      SqlState::PROTOCOL_VIOLATION,
      "truncated PostgreSQL " + std::string(msg_name_) +
          " message while reading " + std::string(field));
}

// -----------------------------------------------------------------------------
// PgWireBatchSink Implementation
// -----------------------------------------------------------------------------

PgWireBatchSink::PgWireBatchSink(size_t max_rows, size_t target_bytes,
                                 size_t initial_reserve_bytes)
    : max_rows_(max_rows), target_bytes_(target_bytes) {
  if (initial_reserve_bytes > 0) {
    pkt_.Reserve(initial_reserve_bytes);
  }
}

void PgWireBatchSink::ConsumeChunkSlice(const DataChunk& chunk,
                                        size_t start_row, size_t row_count,
                                        const TimeZoneSpec* tz) {
  if (row_count == 0) {
    return;
  }
  AppendDataChunkRows(&pkt_, chunk, start_row, start_row + row_count, tz);
  rows_emitted_ += row_count;
}

bool PgWireBatchSink::ShouldYieldBatch() const noexcept {
  return rows_emitted_ >= max_rows_ || pkt_.size() >= target_bytes_;
}

size_t PgWireBatchSink::MaxRowsRemaining() const noexcept {
  return (rows_emitted_ < max_rows_) ? (max_rows_ - rows_emitted_) : 0;
}

void PgWireBatchSink::OnPortalSuspended() { AppendPortalSuspended(&pkt_); }

void PgWireBatchSink::OnCommandComplete(std::string_view command_tag) {
  AppendCommandComplete(&pkt_, command_tag);
}

std::string PgWireBatchSink::TakeWireBytes() noexcept {
  rows_emitted_ = 0;
  return pkt_.TakeData();
}

}  // namespace rocksql::wire_detail
