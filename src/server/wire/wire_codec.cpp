// =============================================================================
// server/wire/wire_codec.cpp — Low-Level PostgreSQL Wire Framing & Socket I/O
// =============================================================================
//
// Implements exact blocking socket I/O, `PacketBuffer`, and `PayloadReader`
// declared in `server/wire/wire_codec.hpp`.
// =============================================================================

#include "server/wire/wire_codec.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>

namespace rocksql::wire_detail {

// -----------------------------------------------------------------------------
// Exact Blocking Socket I/O Helpers
// -----------------------------------------------------------------------------

Status IoError(std::string_view context, int errnum) {
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      std::string(context) + ": " +
          std::error_code(errnum, std::generic_category()).message());
}

Status ReadExact(int fd, void* dst, size_t len) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t offset = 0;

  while (offset < len) {
    const ssize_t n = ::read(fd, out + offset, len - offset);
    if (n > 0) {
      offset += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "unexpected EOF while reading from client socket");
    }
    if (errno == EINTR) {
      continue;
    }
    return IoError("socket read failed", errno);
  }

  return Status::Ok();
}

Status ReadTypeByteOrEof(int fd, char* out_type, bool* out_eof) {
  *out_eof = false;

  while (true) {
    uint8_t byte = 0;
    const ssize_t n = ::read(fd, &byte, 1);
    if (n == 1) {
      *out_type = static_cast<char>(byte);
      return Status::Ok();
    }
    if (n == 0) {
      *out_eof = true;
      return Status::Ok();
    }
    if (errno == EINTR) {
      continue;
    }
    return IoError("socket read failed", errno);
  }
}

Status WriteAll(int fd, const void* src, size_t len) {
  const auto* in = static_cast<const uint8_t*>(src);
  size_t offset = 0;

  while (offset < len) {
#ifdef MSG_NOSIGNAL
    ssize_t n = ::send(fd, in + offset, len - offset, MSG_NOSIGNAL);
    if (n < 0 && errno == ENOTSOCK) {
      n = ::write(fd, in + offset, len - offset);
    }
#else
    const ssize_t n = ::write(fd, in + offset, len - offset);
#endif

    if (n > 0) {
      offset += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "socket write returned 0 bytes");
    }
    if (errno == EINTR) {
      continue;
    }
    return IoError("socket write failed", errno);
  }

  return Status::Ok();
}

Status DrainBytes(int fd, size_t len) {
  std::array<uint8_t, 4096> scratch{};
  size_t remaining = len;

  while (remaining > 0) {
    const size_t chunk =
        remaining < scratch.size() ? remaining : scratch.size();
    if (Status st = ReadExact(fd, scratch.data(), chunk); !st.ok()) {
      return st;
    }
    remaining -= chunk;
  }

  return Status::Ok();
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

Status PacketBuffer::Flush(int fd) {
  if (buf_.empty()) {
    return Status::Ok();
  }
  Status st = WriteAll(fd, buf_.data(), buf_.size());
  buf_.clear();
  return st;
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

}  // namespace rocksql::wire_detail
