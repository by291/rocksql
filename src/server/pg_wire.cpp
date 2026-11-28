// =============================================================================
// server/pg_wire.cpp — PostgreSQL v3 Message Decoders & Backend Frame Encoders
// =============================================================================
//
// Implements PostgreSQL v3.0 startup negotiation, typed frontend message
// decoding (`ReadMessage` -> `FrontendMessage` variant), and backend response
// frame serialization on top of `server/wire_codec.hpp`.
//
// All integer fields are big-endian (network byte order). Lengths ALWAYS
// include the 4 bytes of the length field itself, but exclude any 1-byte tag.
// =============================================================================

#include "server/pg_wire.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "server/wire_codec.hpp"

namespace rocksql {
namespace {

using wire_detail::DrainBytes;
using wire_detail::IoError;
using wire_detail::PacketBuffer;
using wire_detail::PayloadReader;
using wire_detail::ReadExact;
using wire_detail::ReadTypeByteOrEof;
using wire_detail::WriteAll;

// -----------------------------------------------------------------------------
// Shared Backend Frame Builders
// -----------------------------------------------------------------------------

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

// Appends a RowDescription ('T') frame to `buf`:
//   [type='T'][int32 len][int16 num_cols]
//   For each column:
//     [name\0][int32 table_oid=0][int16 col_attr=0][int32 type_oid]
//     [int16 type_size][int32 type_mod=-1][int16 format_code=0 (text)]
void AppendRowDescription(PacketBuffer* buf,
                          const std::vector<ColumnSchema>& columns) {
  const size_t rd_frame = buf->BeginFrame('T');
  buf->AppendUInt16(static_cast<uint16_t>(columns.size()));

  for (const ColumnSchema& col : columns) {
    buf->AppendCString(col.name);
    buf->AppendInt32(0);                     // table OID (0 = computed/none)
    buf->AppendInt16(0);                     // column attribute number
    buf->AppendUInt32(col.type.PgOid());     // pg_type OID
    buf->AppendInt16(PgTypeSize(col.type));  // typlen (1 / 4 / 8 / -1)
    buf->AppendInt32(-1);                    // atttypmod (-1 = none)
    buf->AppendInt16(0);                     // format code (0 = text)
  }
  buf->FinishFrame(rd_frame);
}

// Appends a DataRow ('D') frame to `buf`:
//   [type='D'][int32 len][int16 num_cols]
//   For each value:
//     NULL     -> [int32 -1]
//     non-NULL -> [int32 byte_len][raw text bytes without NUL]
void AppendDataRow(PacketBuffer* buf, const std::vector<Value>& row) {
  const size_t row_frame = buf->BeginFrame('D');
  buf->AppendUInt16(static_cast<uint16_t>(row.size()));

  for (const Value& val : row) {
    if (val.IsNull()) {
      buf->AppendInt32(-1);
    } else {
      const std::string text = val.ToPgText();
      buf->AppendInt32(static_cast<int32_t>(text.size()));
      buf->AppendBytes(text);
    }
  }
  buf->FinishFrame(row_frame);
}

// Appends a CommandComplete ('C') frame to `buf`:
//   [type='C'][int32 len][command_tag\0]
void AppendCommandComplete(PacketBuffer* buf, std::string_view tag) {
  const size_t cc_frame = buf->BeginFrame('C');
  buf->AppendCString(tag);
  buf->FinishFrame(cc_frame);
}

// Emits a 5-byte fixed header-only backend frame (`'1'`, `'2'`, `'3'`, `'n'`,
// `'s'`, or `'I'`).
Status SendEmptyFrame(int fd, char type) {
  PacketBuffer buf;
  const size_t f = buf.BeginFrame(type);
  buf.FinishFrame(f);
  return buf.Flush(fd);
}

// -----------------------------------------------------------------------------
// Startup & Frontend Message Payload Decoders
// -----------------------------------------------------------------------------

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
            "malformed startup packet: trailing bytes after parameter "
            "terminator");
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

// Decodes `'P'` (Parse):
//   [NUL stmt_name][NUL query][int16 num_param_oids][int32 oid * N]
Result<FrontendMessage> DecodeParseMessage(std::string_view payload) {
  PayloadReader r(payload, "Parse");
  ParseMsg msg;

  if (Status st = r.ReadCString(&msg.stmt_name); !st.ok()) {
    return st;
  }
  if (Status st = r.ReadCString(&msg.query); !st.ok()) {
    return st;
  }

  int16_t num_param_oids = 0;
  if (Status st = r.ReadInt16(&num_param_oids); !st.ok()) {
    return st;
  }
  if (num_param_oids < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative parameter OID count in Parse message");
  }

  msg.param_oids.reserve(static_cast<size_t>(num_param_oids));
  for (int16_t i = 0; i < num_param_oids; ++i) {
    uint32_t oid = 0;
    if (Status st = r.ReadUInt32(&oid); !st.ok()) {
      return st;
    }
    msg.param_oids.push_back(oid);
  }

  if (Status st = r.EnsureFullyConsumed(); !st.ok()) {
    return st;
  }
  return FrontendMessage{std::move(msg)};
}

// Decodes `'B'` (Bind):
//   [NUL portal_name][NUL stmt_name]
//   [int16 num_param_fmts][int16 fmt * F]
//   [int16 num_params][{int32 len; bytes if len >= 0} * P]
//   [int16 num_res_fmts][int16 fmt * R]
Result<FrontendMessage> DecodeBindMessage(std::string_view payload) {
  PayloadReader r(payload, "Bind");
  BindMsg msg;

  if (Status st = r.ReadCString(&msg.portal_name); !st.ok()) {
    return st;
  }
  if (Status st = r.ReadCString(&msg.stmt_name); !st.ok()) {
    return st;
  }

  // 1. Parameter format codes.
  int16_t num_param_fmts = 0;
  if (Status st = r.ReadInt16(&num_param_fmts); !st.ok()) {
    return st;
  }
  if (num_param_fmts < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative parameter format count in Bind message");
  }
  msg.param_formats.reserve(static_cast<size_t>(num_param_fmts));
  for (int16_t i = 0; i < num_param_fmts; ++i) {
    int16_t fmt = 0;
    if (Status st = r.ReadInt16(&fmt); !st.ok()) {
      return st;
    }
    msg.param_formats.push_back(fmt);
  }

  // 2. Parameter values (`-1` encodes SQL NULL).
  int16_t num_params = 0;
  if (Status st = r.ReadInt16(&num_params); !st.ok()) {
    return st;
  }
  if (num_params < 0) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "invalid negative parameter count in Bind message");
  }
  msg.param_values.reserve(static_cast<size_t>(num_params));
  for (int16_t i = 0; i < num_params; ++i) {
    int32_t val_len = 0;
    if (Status st = r.ReadInt32(&val_len); !st.ok()) {
      return st;
    }
    if (val_len == -1) {
      msg.param_values.emplace_back(std::nullopt);
    } else if (val_len < -1) {
      return Status::Error(
          SqlState::PROTOCOL_VIOLATION,
          "invalid negative parameter value length in Bind message");
    } else {
      std::string bytes;
      if (Status st = r.ReadBytes(static_cast<size_t>(val_len), &bytes);
          !st.ok()) {
        return st;
      }
      msg.param_values.emplace_back(std::move(bytes));
    }
  }

  // 3. Result format codes.
  int16_t num_res_fmts = 0;
  if (Status st = r.ReadInt16(&num_res_fmts); !st.ok()) {
    return st;
  }
  if (num_res_fmts < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative result format count in Bind message");
  }
  msg.result_formats.reserve(static_cast<size_t>(num_res_fmts));
  for (int16_t i = 0; i < num_res_fmts; ++i) {
    int16_t fmt = 0;
    if (Status st = r.ReadInt16(&fmt); !st.ok()) {
      return st;
    }
    msg.result_formats.push_back(fmt);
  }

  if (Status st = r.EnsureFullyConsumed(); !st.ok()) {
    return st;
  }
  return FrontendMessage{std::move(msg)};
}

// Decodes `'D'` (Describe) or `'C'` (Close):
//   [char target ('S'|'P')][NUL name]
template <typename MsgT>
Result<FrontendMessage> DecodeTargetNameMessage(std::string_view msg_name,
                                                std::string_view payload) {
  PayloadReader r(payload, msg_name);
  MsgT msg;

  if (Status st = r.ReadByte(&msg.target); !st.ok()) {
    return st;
  }
  if (msg.target != 'S' && msg.target != 'P') {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid PostgreSQL " + std::string(msg_name) + " target byte");
  }

  if (Status st = r.ReadCString(&msg.name); !st.ok()) {
    return st;
  }
  if (Status st = r.EnsureFullyConsumed(); !st.ok()) {
    return st;
  }
  return FrontendMessage{std::move(msg)};
}

// Decodes `'E'` (Execute):
//   [NUL portal_name][int32 max_rows]
Result<FrontendMessage> DecodeExecuteMessage(std::string_view payload) {
  PayloadReader r(payload, "Execute");
  ExecuteMsg msg;

  if (Status st = r.ReadCString(&msg.portal_name); !st.ok()) {
    return st;
  }

  int32_t max_rows = 0;
  if (Status st = r.ReadInt32(&max_rows); !st.ok()) {
    return st;
  }
  if (max_rows < 0) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "invalid negative max_rows in Execute message");
  }
  msg.max_rows = static_cast<uint32_t>(max_rows);

  if (Status st = r.EnsureFullyConsumed(); !st.ok()) {
    return st;
  }
  return FrontendMessage{std::move(msg)};
}

}  // namespace

// -----------------------------------------------------------------------------
// PgWire Public Entry Points
// -----------------------------------------------------------------------------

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
                           "query cancellation is not supported");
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
    return FrontendMessage{EofMsg{}};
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

  // Simple Query (`'Q'`): read SQL text and strip the single trailing NUL byte
  // while preserving any embedded NUL so `Parser::Parse` rejects it cleanly.
  if (msg_type == 'Q') {
    std::string sql(body_len, '\0');
    if (body_len > 0) {
      if (Status st = ReadExact(fd, sql.data(), body_len); !st.ok()) {
        return st;
      }
    }
    if (!sql.empty() && sql.back() == '\0') {
      sql.pop_back();
    }
    return FrontendMessage{SimpleQueryMsg{std::move(sql)}};
  }

  // Payload-bearing Extended Query frames (`'P'`, `'B'`, `'D'`, `'E'`, `'C'`):
  // always read the full frame body first so malformed payloads returning
  // `08P01` keep the TCP stream aligned at the next frame boundary.
  if (msg_type == 'P' || msg_type == 'B' || msg_type == 'D' ||
      msg_type == 'E' || msg_type == 'C') {
    std::string payload(body_len, '\0');
    if (body_len > 0) {
      if (Status st = ReadExact(fd, payload.data(), body_len); !st.ok()) {
        return st;
      }
    }

    switch (msg_type) {
      case 'P':
        return DecodeParseMessage(payload);
      case 'B':
        return DecodeBindMessage(payload);
      case 'D':
        return DecodeTargetNameMessage<DescribeMsg>("Describe", payload);
      case 'C':
        return DecodeTargetNameMessage<CloseMsg>("Close", payload);
      case 'E':
        return DecodeExecuteMessage(payload);
      default:
        break;
    }
  }

  // Empty-payload Extended Query frames (`'H'` Flush, `'S'` Sync).
  if (msg_type == 'H' || msg_type == 'S') {
    if (body_len > 0) {
      if (Status st = DrainBytes(fd, body_len); !st.ok()) {
        return st;
      }
      return Status::Error(
          SqlState::PROTOCOL_VIOLATION,
          std::string("unexpected payload in PostgreSQL ") +
              (msg_type == 'H' ? "Flush" : "Sync") + " message");
    }
    if (msg_type == 'H') {
      return FrontendMessage{FlushMsg{}};
    }
    return FrontendMessage{SyncMsg{}};
  }

  // Drain remaining bytes for `'X'` (Terminate) or any unsupported message tag
  // so TCP framing stays intact.
  if (body_len > 0) {
    if (Status st = DrainBytes(fd, body_len); !st.ok()) {
      return st;
    }
  }

  if (msg_type == 'X') {
    return FrontendMessage{TerminateMsg{}};
  }
  return FrontendMessage{UnknownMsg{msg_type}};
}

Status PgWire::SendQueryResult(int fd, const QueryResult& res) {
  PacketBuffer buf;
  buf.Reserve(256);

  // Flush periodically on large result sets so memory stays bounded while
  // coalescing small messages into minimal TCP writes.
  static constexpr size_t kFlushThresholdBytes = 64u * 1024u;

  if (!res.columns.empty()) {
    AppendRowDescription(&buf, res.columns);

    for (const std::vector<Value>& row : res.rows) {
      AppendDataRow(&buf, row);

      if (buf.size() >= kFlushThresholdBytes) {
        if (Status st = buf.Flush(fd); !st.ok()) {
          return st;
        }
      }
    }
  }

  AppendCommandComplete(&buf, res.command_tag);
  return buf.Flush(fd);
}

Status PgWire::SendPortalExecuteResult(int fd, const PortalExecuteResult& res) {
  if (res.empty_query) {
    return SendEmptyQueryResponse(fd);
  }

  PacketBuffer buf;
  buf.Reserve(256);

  // Per PG v3 Extended Query protocol, Execute ('E') emits ONLY DataRow ('D')
  // packets (RowDescription 'T' is emitted only by Describe), followed by
  // PortalSuspended ('s') or CommandComplete ('C').
  static constexpr size_t kFlushThresholdBytes = 64u * 1024u;

  for (const std::vector<Value>& row : res.rows) {
    AppendDataRow(&buf, row);

    if (buf.size() >= kFlushThresholdBytes) {
      if (Status st = buf.Flush(fd); !st.ok()) {
        return st;
      }
    }
  }

  if (res.suspended) {
    const size_t f = buf.BeginFrame('s');
    buf.FinishFrame(f);
  } else {
    AppendCommandComplete(&buf, res.command_tag);
  }

  return buf.Flush(fd);
}

Status PgWire::SendParseComplete(int fd) { return SendEmptyFrame(fd, '1'); }

Status PgWire::SendBindComplete(int fd) { return SendEmptyFrame(fd, '2'); }

Status PgWire::SendCloseComplete(int fd) { return SendEmptyFrame(fd, '3'); }

Status PgWire::SendParameterDescription(
    int fd, const std::vector<LogicalType>& param_types) {
  if (param_types.size() >
      static_cast<size_t>(std::numeric_limits<int16_t>::max())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "too many parameters for PostgreSQL ParameterDescription");
  }

  PacketBuffer buf;
  buf.Reserve(8u + param_types.size() * 4u);

  // ParameterDescription ('t'):
  //   [type='t'][int32 len][int16 num_params][int32 param_oid * num_params]
  const size_t f = buf.BeginFrame('t');
  buf.AppendInt16(static_cast<int16_t>(param_types.size()));
  for (const LogicalType& t : param_types) {
    buf.AppendUInt32(t.PgOid());
  }
  buf.FinishFrame(f);
  return buf.Flush(fd);
}

Status PgWire::SendRowDescription(int fd,
                                  const std::vector<ColumnSchema>& columns) {
  PacketBuffer buf;
  buf.Reserve(64u + columns.size() * 32u);
  AppendRowDescription(&buf, columns);
  return buf.Flush(fd);
}

Status PgWire::SendNoData(int fd) { return SendEmptyFrame(fd, 'n'); }

Status PgWire::SendDataRow(int fd, const std::vector<Value>& row) {
  PacketBuffer buf;
  buf.Reserve(64);
  AppendDataRow(&buf, row);
  return buf.Flush(fd);
}

Status PgWire::SendCommandComplete(int fd, std::string_view tag) {
  PacketBuffer buf;
  buf.Reserve(16u + tag.size());
  AppendCommandComplete(&buf, tag);
  return buf.Flush(fd);
}

Status PgWire::SendPortalSuspended(int fd) { return SendEmptyFrame(fd, 's'); }

Status PgWire::SendEmptyQueryResponse(int fd) {
  return SendEmptyFrame(fd, 'I');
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
