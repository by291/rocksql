// =============================================================================
// server/pg_wire.cpp — PostgreSQL v3 Wire Protocol Framing & Packet Codec
// =============================================================================
//
// All integer fields in PostgreSQL v3 messages are big-endian (network byte
// order). Lengths ALWAYS include the 4 bytes of the length field itself, but
// exclude any 1-byte message type tag.
// =============================================================================

#include "server/pg_wire.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <string_view>
#include <system_error>

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Low-Level Exact Socket I/O Helpers
// -----------------------------------------------------------------------------

// Formats a thread-safe errno diagnostic cleanly for IO errors.
Status IoError(std::string_view context, int errnum) {
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      std::string(context) + ": " +
          std::error_code(errnum, std::generic_category()).message());
}

// Reads exactly `len` bytes from `fd`, looping across partial reads and `EINTR`.
// Returns an error on unexpected EOF (`read() == 0`) or socket failure.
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

// Reads the first byte (`msg_type`) of a post-startup frontend message while
// distinguishing clean EOF at the message boundary from mid-stream errors.
// Sets `*out_eof = true` iff `read()` returns 0 before any byte is received.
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

// Writes all `len` bytes to `fd`, handling partial writes, `EINTR`, and
// SIGPIPE suppression (`MSG_NOSIGNAL` on Linux; `SO_NOSIGPIPE` / `SIG_IGN` on
// macOS). Falls back to `::write` if `send` rejects a non-socket fd (`ENOTSOCK`)
// such as a pipe in tests.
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

// Drains `len` bytes from `fd` into a fixed stack buffer so unsupported or
// rejected frames do not allocate large heap buffers or break stream framing.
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
// Big-Endian Wire Packet Serialization Helpers
// -----------------------------------------------------------------------------

class PacketBuffer {
 public:
  void Reserve(size_t bytes) { buf_.reserve(bytes); }

  size_t size() const noexcept { return buf_.size(); }
  bool empty() const noexcept { return buf_.empty(); }

  void AppendByte(char c) { buf_.push_back(c); }

  void AppendBytes(std::string_view sv) { buf_.append(sv.data(), sv.size()); }

  void AppendCString(std::string_view sv) {
    buf_.append(sv.data(), sv.size());
    buf_.push_back('\0');
  }

  void AppendUInt16(uint16_t v) {
    const uint16_t be = htons(v);
    const auto* p = reinterpret_cast<const char*>(&be);
    buf_.append(p, sizeof(be));
  }

  void AppendInt16(int16_t v) { AppendUInt16(static_cast<uint16_t>(v)); }

  void AppendUInt32(uint32_t v) {
    const uint32_t be = htonl(v);
    const auto* p = reinterpret_cast<const char*>(&be);
    buf_.append(p, sizeof(be));
  }

  void AppendInt32(int32_t v) { AppendUInt32(static_cast<uint32_t>(v)); }

  // Begins a typed backend frame (`[char type][uint32 len=0 placeholder]`).
  // Must be closed with `FinishFrame(offset)` once the frame body is written.
  size_t BeginFrame(char type) {
    const size_t header_offset = buf_.size();
    AppendByte(type);
    AppendUInt32(0);
    return header_offset;
  }

  // Patches the 4-byte length field at `header_offset + 1` with the total byte
  // count of `[len][body]` (excluding the 1-byte message tag).
  void FinishFrame(size_t header_offset) {
    const uint32_t frame_len =
        static_cast<uint32_t>(buf_.size() - header_offset - 1);
    const uint32_t be = htonl(frame_len);
    std::memcpy(buf_.data() + header_offset + 1, &be, sizeof(be));
  }

  Status Flush(int fd) {
    if (buf_.empty()) {
      return Status::Ok();
    }
    Status st = WriteAll(fd, buf_.data(), buf_.size());
    buf_.clear();
    return st;
  }

 private:
  std::string buf_;
};

// Maps RockSQL LogicalType to PostgreSQL `pg_type.typlen` for RowDescription.
constexpr int16_t PgTypeSize(LogicalType type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
      return 8;
    case TypeId::TEXT:
    case TypeId::NUMERIC:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return -1;
  }
  return -1;
}

// Parses NUL-terminated `"key\0value\0"` parameter pairs terminated by an empty
// key (`'\0'`) from a StartupMessage payload.
Status ParseStartupParameters(std::string_view payload, StartupPacket* out) {
  size_t pos = 0;

  while (pos < payload.size()) {
    if (payload[pos] == '\0') {
      // Standard PostgreSQL StartupMessage ends with an extra NUL byte after
      // the final key/value pair. Reject unexpected trailing garbage bytes.
      if (pos + 1 != payload.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "malformed startup packet: trailing bytes after parameter terminator");
      }
      return Status::Ok();
    }

    const size_t key_end = payload.find('\0', pos);
    if (key_end == std::string_view::npos) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "malformed startup packet: unterminated parameter key");
    }
    const std::string_view key = payload.substr(pos, key_end - pos);
    pos = key_end + 1;

    const size_t val_end = payload.find('\0', pos);
    if (val_end == std::string_view::npos) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "malformed startup packet: unterminated parameter value");
    }
    const std::string_view val = payload.substr(pos, val_end - pos);
    pos = val_end + 1;

    if (key == "user") {
      out->user = std::string(val);
    } else if (key == "database") {
      out->database = std::string(val);
    }
    out->parameters.emplace(std::string(key), std::string(val));
  }

  return Status::Ok();
}

}  // namespace

Status PgWire::DisableSigpipe(int fd) {
#ifdef SO_NOSIGPIPE
  int one = 1;
  if (::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) {
    return IoError("setsockopt(SO_NOSIGPIPE) failed", errno);
  }
#else
  (void)fd;
#endif
  return Status::Ok();
}

Result<StartupPacket> PgWire::ReadStartup(int fd) {
  bool saw_ssl_request = false;
  bool saw_gss_request = false;

  // Clients such as `psql` / `libpq` optionally probe GSSAPI (`80877104`)
  // and/or TLS (`80877103`) before sending the real v3.0 `StartupMessage`
  // (`196608`). We reply `'N'` (unsupported) to each probe once and loop.
  for (int attempt = 0; attempt < 4; ++attempt) {
    uint32_t net_len = 0;
    if (Status st = ReadExact(fd, &net_len, sizeof(net_len)); !st.ok()) {
      return st;
    }
    const uint32_t packet_len = ntohl(net_len);

    if (packet_len < 8u || packet_len > kMaxStartupPacketLen) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "invalid PostgreSQL startup packet length: " +
              std::to_string(packet_len));
    }

    uint32_t net_code = 0;
    if (Status st = ReadExact(fd, &net_code, sizeof(net_code)); !st.ok()) {
      return st;
    }
    const uint32_t code = ntohl(net_code);

    // SSLRequest: [len=8][code=80877103] -> respond single byte 'N' (no SSL).
    if (packet_len == 8u && code == kSslRequestCode) {
      if (saw_ssl_request) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "duplicate SSLRequest in startup handshake");
      }
      saw_ssl_request = true;
      const char decline = 'N';
      if (Status st = WriteAll(fd, &decline, 1); !st.ok()) {
        return st;
      }
      continue;
    }

    // GSSENCRequest: [len=8][code=80877104] -> respond single byte 'N' (no GSS).
    if (packet_len == 8u && code == kGssEncRequestCode) {
      if (saw_gss_request) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "duplicate GSSENCRequest in startup handshake");
      }
      saw_gss_request = true;
      const char decline = 'N';
      if (Status st = WriteAll(fd, &decline, 1); !st.ok()) {
        return st;
      }
      continue;
    }

    const size_t payload_len = static_cast<size_t>(packet_len - 8u);

    if (code == kCancelRequestCode) {
      (void)DrainBytes(fd, payload_len);
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "query cancellation is not supported in M1");
    }

    if (code != kProtocolV3) {
      (void)DrainBytes(fd, payload_len);
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported PostgreSQL protocol version: " + std::to_string(code));
    }

    std::string payload(payload_len, '\0');
    if (payload_len > 0) {
      if (Status st = ReadExact(fd, payload.data(), payload_len); !st.ok()) {
        return st;
      }
    }

    StartupPacket packet;
    packet.protocol_version = code;
    if (Status st = ParseStartupParameters(payload, &packet); !st.ok()) {
      return st;
    }
    return packet;
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "too many negotiation probes before StartupMessage");
}

Status PgWire::SendStartupOk(int fd, uint32_t backend_pid) {
  PacketBuffer buf;
  buf.Reserve(256);

  // 1. AuthenticationOk ('R'): [type='R'][len=8][auth_status=0]
  {
    const size_t f = buf.BeginFrame('R');
    buf.AppendInt32(0);
    buf.FinishFrame(f);
  }

  // 2. ParameterStatus ('S'): [type='S'][len][name\0][value\0]
  //    Informing libpq/psql of UTF8 encodings and standard_conforming_strings
  //    prevents unnecessary client-side encoding conversion queries.
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 6>
      kStartupParams = {{
          {"server_version", "16.0 (RockSQL)"},
          {"client_encoding", "UTF8"},
          {"server_encoding", "UTF8"},
          {"DateStyle", "ISO, MDY"},
          {"TimeZone", "UTC"},
          {"standard_conforming_strings", "on"},
      }};

  for (const auto& [key, val] : kStartupParams) {
    const size_t f = buf.BeginFrame('S');
    buf.AppendCString(key);
    buf.AppendCString(val);
    buf.FinishFrame(f);
  }

  // 3. BackendKeyData ('K'): [type='K'][len=12][int32 pid][int32 secret_key]
  {
    const size_t f = buf.BeginFrame('K');
    buf.AppendUInt32(backend_pid);
    buf.AppendUInt32(backend_pid ^ 0x524f434bU);  // "ROCK"
    buf.FinishFrame(f);
  }

  // 4. ReadyForQuery ('Z'): [type='Z'][len=5]['I']
  {
    const size_t f = buf.BeginFrame('Z');
    buf.AppendByte('I');
    buf.FinishFrame(f);
  }

  return buf.Flush(fd);
}

Result<FrontendMessage> PgWire::ReadMessage(int fd) {
  char msg_type = '\0';
  bool is_eof = false;
  if (Status st = ReadTypeByteOrEof(fd, &msg_type, &is_eof); !st.ok()) {
    return st;
  }

  if (is_eof) {
    FrontendMessage msg;
    msg.type = '\0';
    msg.is_eof = true;
    return msg;
  }

  uint32_t net_len = 0;
  if (Status st = ReadExact(fd, &net_len, sizeof(net_len)); !st.ok()) {
    return st;
  }
  const uint32_t msg_len = ntohl(net_len);

  if (msg_len < 4u || msg_len > kMaxMessageLen) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "invalid PostgreSQL frontend message length: " +
            std::to_string(msg_len));
  }

  const size_t body_len = static_cast<size_t>(msg_len - 4u);

  if (msg_type == 'Q') {
    std::string sql(body_len, '\0');
    if (body_len > 0) {
      if (Status st = ReadExact(fd, sql.data(), body_len); !st.ok()) {
        return st;
      }
    }
    // SimpleQuery payloads end with a single trailing NUL byte; strip it while
    // preserving any embedded NUL so Parser::Parse catches invalid NULs.
    if (!sql.empty() && sql.back() == '\0') {
      sql.pop_back();
    }

    FrontendMessage msg;
    msg.type = 'Q';
    msg.query = std::move(sql);
    return msg;
  }

  // Drain remaining bytes for 'X' (Terminate) or unsupported message types
  // (e.g., Extended Query 'P'/'B'/'E') so stream framing stays intact.
  if (body_len > 0) {
    if (Status st = DrainBytes(fd, body_len); !st.ok()) {
      return st;
    }
  }

  FrontendMessage msg;
  msg.type = msg_type;
  return msg;
}

Status PgWire::SendQueryResult(int fd, const QueryResult& res) {
  PacketBuffer buf;
  buf.Reserve(256);

  // Flush periodically on large result sets so memory stays bounded while
  // coalescing small messages into minimal TCP writes.
  static constexpr size_t kFlushThresholdBytes = 64u * 1024u;

  if (!res.columns.empty()) {
    // RowDescription ('T'):
    //   [type='T'][int32 len][int16 num_cols]
    //   For each column:
    //     [name\0][int32 table_oid=0][int16 col_attr=0][int32 type_oid]
    //     [int16 type_size][int32 type_mod=-1][int16 format_code=0 (text)]
    const size_t rd_frame = buf.BeginFrame('T');
    buf.AppendUInt16(static_cast<uint16_t>(res.columns.size()));

    for (const ColumnSchema& col : res.columns) {
      buf.AppendCString(col.name);
      buf.AppendInt32(0);                        // table OID (0 = computed/none)
      buf.AppendInt16(0);                        // column attribute number
      buf.AppendUInt32(col.type.PgOid());        // pg_type OID
      buf.AppendInt16(PgTypeSize(col.type));     // typlen (1 / 4 / 8 / -1)
      buf.AppendInt32(-1);                       // atttypmod (-1 = none)
      buf.AppendInt16(0);                        // format code (0 = text)
    }
    buf.FinishFrame(rd_frame);

    // DataRow ('D') for each result row:
    //   [type='D'][int32 len][int16 num_cols]
    //   For each value:
    //     NULL     -> [int32 -1]
    //     non-NULL -> [int32 byte_len][raw text bytes without NUL]
    for (const std::vector<Value>& row : res.rows) {
      const size_t row_frame = buf.BeginFrame('D');
      buf.AppendUInt16(static_cast<uint16_t>(row.size()));

      for (const Value& val : row) {
        if (val.IsNull()) {
          buf.AppendInt32(-1);
        } else {
          const std::string text = val.ToPgText();
          buf.AppendInt32(static_cast<int32_t>(text.size()));
          buf.AppendBytes(text);
        }
      }
      buf.FinishFrame(row_frame);

      if (buf.size() >= kFlushThresholdBytes) {
        if (Status st = buf.Flush(fd); !st.ok()) {
          return st;
        }
      }
    }
  }

  // CommandComplete ('C'): [type='C'][int32 len][command_tag\0]
  {
    const size_t cc_frame = buf.BeginFrame('C');
    buf.AppendCString(res.command_tag);
    buf.FinishFrame(cc_frame);
  }

  return buf.Flush(fd);
}

Status PgWire::SendEmptyQueryResponse(int fd) {
  PacketBuffer buf;
  const size_t f = buf.BeginFrame('I');
  buf.FinishFrame(f);
  return buf.Flush(fd);
}

Status PgWire::SendErrorResponse(int fd, const Status& err) {
  PacketBuffer buf;
  buf.Reserve(128);

  // ErrorResponse ('E'):
  //   [type='E'][int32 len]
  //   ['S' + "ERROR\0"]     (localized severity)
  //   ['V' + "ERROR\0"]     (non-localized severity, PG 9.6+)
  //   ['C' + SQLSTATE\0]    (5-char SQLSTATE code)
  //   ['M' + message\0]     (primary error message)
  //   ['\0']                (field list terminator)
  const size_t f = buf.BeginFrame('E');
  buf.AppendByte('S');
  buf.AppendCString("ERROR");
  buf.AppendByte('V');
  buf.AppendCString("ERROR");
  buf.AppendByte('C');
  buf.AppendCString(SqlStateCode(err.sql_state()));
  buf.AppendByte('M');
  buf.AppendCString(err.message());
  buf.AppendByte('\0');
  buf.FinishFrame(f);

  return buf.Flush(fd);
}

Status PgWire::SendReadyForQuery(int fd, char txn_status) {
  PacketBuffer buf;
  const size_t f = buf.BeginFrame('Z');
  buf.AppendByte(txn_status);
  buf.FinishFrame(f);
  return buf.Flush(fd);
}

}  // namespace rocksql
