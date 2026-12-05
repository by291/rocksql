// =============================================================================
// server/wire/pg_wire.cpp — PostgreSQL v3 Message Decoders & Backend Frame Encoders
// =============================================================================
//
// Implements PostgreSQL v3.0 startup negotiation, typed frontend message
// decoding (`ReadMessage` -> `FrontendMessage` variant), and backend response
// frame serialization on top of `server/wire/wire_codec.hpp`.
//
// Both the synchronous `PgWire` fd API (used directly by unit tests) and the
// asynchronous C++20 coroutine `wire_async` API (used by `PgConnection` and
// `PgServer`) share 100% of the pure in-memory frame builders and payload
// decoders below.
//
// All integer fields are big-endian (network byte order). Lengths ALWAYS
// include the 4 bytes of the length field itself, but exclude any 1-byte tag.
// =============================================================================

#include "server/wire/pg_wire.hpp"
#include "server/wire/pg_wire_async.hpp"

#include <arpa/inet.h>
#include <asio/as_tuple.hpp>
#include <asio/buffer.hpp>
#include <asio/read.hpp>
#include <asio/use_awaitable.hpp>
#include <asio/write.hpp>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "execution/data_chunk.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

using wire_detail::AppendCommandComplete;
using wire_detail::AppendDataRow;
using wire_detail::AppendPortalSuspended;
using wire_detail::DrainBytes;
using wire_detail::IoError;
using wire_detail::PacketBuffer;
using wire_detail::PayloadReader;
using wire_detail::ReadExact;
using wire_detail::ReadTypeByteOrEof;
using wire_detail::WriteAll;

constexpr auto kAsTuple = asio::as_tuple(asio::use_awaitable);
constexpr size_t kFlushThresholdBytes = 64u * 1024u;

// -----------------------------------------------------------------------------
// Shared Pure-Memory Backend Frame Builders
// -----------------------------------------------------------------------------

// Maps RockSQL LogicalType to PostgreSQL `pg_type.typlen` for RowDescription.
int16_t PgTypeSize(const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return 8;
    case TypeId::INTERVAL:
    case TypeId::UUID:
      return 16;
    case TypeId::TEXT:
    case TypeId::NUMERIC:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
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

PacketBuffer BuildStartupOkPacket(uint32_t backend_pid, uint32_t secret_key,
                                  std::string_view timezone = "UTC") {
  PacketBuffer buf;
  buf.Reserve(256);

  // 1. AuthenticationOk ('R'): [type='R'][len=8][auth_status=0]
  {
    const size_t f = buf.BeginFrame('R');
    buf.AppendInt32(0);
    buf.FinishFrame(f);
  }

  // 2. ParameterStatus ('S'): [type='S'][len][name\0][value\0]
  const std::string_view eff_tz = timezone.empty() ? "UTC" : timezone;
  const std::array<std::pair<std::string_view, std::string_view>, 6>
      kStartupParams = {{
          {"server_version", "16.0 (RockSQL)"},
          {"client_encoding", "UTF8"},
          {"server_encoding", "UTF8"},
          {"DateStyle", "ISO, MDY"},
          {"TimeZone", eff_tz},
          {"standard_conforming_strings", "on"},
      }};

  for (const auto& [key, val] : kStartupParams) {
    const size_t f = buf.BeginFrame('S');
    buf.AppendCString(key);
    buf.AppendCString(val);
    buf.FinishFrame(f);
  }

  // 3. BackendKeyData ('K'): [type='K'][len=12][int32 pid][int32 secret_key]
  // Preserve the deterministic fallback when legacy callers omit `secret_key`
  // (`0`), while `PgServer` supplies a non-zero per-connection random key.
  const uint32_t effective_secret =
      (secret_key != 0) ? secret_key : (backend_pid ^ 0x524f434bU);  // "ROCK"
  {
    const size_t f = buf.BeginFrame('K');
    buf.AppendUInt32(backend_pid);
    buf.AppendUInt32(effective_secret);
    buf.FinishFrame(f);
  }

  // 4. ReadyForQuery ('Z'): [type='Z'][len=5]['I']
  {
    const size_t f = buf.BeginFrame('Z');
    buf.AppendByte('I');
    buf.FinishFrame(f);
  }

  return buf;
}

PacketBuffer BuildEmptyFramePacket(char type) {
  PacketBuffer buf;
  const size_t f = buf.BeginFrame(type);
  buf.FinishFrame(f);
  return buf;
}

Result<PacketBuffer> BuildParameterDescriptionPacket(
    const std::vector<LogicalType>& param_types) {
  if (param_types.size() >
      static_cast<size_t>(std::numeric_limits<int16_t>::max())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "too many parameters for PostgreSQL ParameterDescription");
  }

  PacketBuffer buf;
  buf.Reserve(8u + param_types.size() * 4u);

  const size_t f = buf.BeginFrame('t');
  buf.AppendInt16(static_cast<int16_t>(param_types.size()));
  for (const LogicalType& t : param_types) {
    buf.AppendUInt32(t.PgOid());
  }
  buf.FinishFrame(f);
  return buf;
}

PacketBuffer BuildErrorResponsePacket(const Status& err,
                                      std::string_view severity = "ERROR") {
  PacketBuffer buf;
  buf.Reserve(128);

  const size_t f = buf.BeginFrame('E');
  buf.AppendByte('S');
  buf.AppendCString(severity);
  buf.AppendByte('V');
  buf.AppendCString(severity);
  buf.AppendByte('C');
  buf.AppendCString(SqlStateCode(err.sql_state()));
  buf.AppendByte('M');
  buf.AppendCString(err.message());
  buf.AppendByte('\0');
  buf.FinishFrame(f);
  return buf;
}

PacketBuffer BuildReadyForQueryPacket(char txn_status) {
  PacketBuffer buf;
  const size_t f = buf.BeginFrame('Z');
  buf.AppendByte(txn_status);
  buf.FinishFrame(f);
  return buf;
}

// -----------------------------------------------------------------------------
// Shared Startup & Frontend Message Payload Decoders
// -----------------------------------------------------------------------------

// Decodes the 8-byte payload of a 16-byte PostgreSQL v3 `CancelRequest`:
//   [uint32 target_backend_pid][uint32 secret_key]
Result<StartupOutcome> DecodeCancelRequestPayload(std::string_view payload) {
  PayloadReader r(payload, "CancelRequest");
  CancelRequestPacket cancel;

  if (Status st = r.ReadUInt32(&cancel.backend_pid); !st.ok()) {
    return st;
  }
  if (Status st = r.ReadUInt32(&cancel.secret_key); !st.ok()) {
    return st;
  }
  if (Status st = r.EnsureFullyConsumed(); !st.ok()) {
    return st;
  }

  return StartupOutcome{cancel};
}

// Parses NUL-terminated `"key\0value\0"` parameter pairs terminated by an empty
// key (`'\0'`) from a StartupMessage payload.
Status ParseStartupParameters(std::string_view payload, StartupPacket* out) {
  size_t pos = 0;

  while (pos < payload.size()) {
    if (payload[pos] == '\0') {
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

  if (Status st = r.ReadCString(&msg.stmt_name); !st.ok()) return st;
  if (Status st = r.ReadCString(&msg.query); !st.ok()) return st;

  int16_t num_param_oids = 0;
  if (Status st = r.ReadInt16(&num_param_oids); !st.ok()) return st;
  if (num_param_oids < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative parameter OID count in Parse message");
  }

  msg.param_oids.reserve(static_cast<size_t>(num_param_oids));
  for (int16_t i = 0; i < num_param_oids; ++i) {
    uint32_t oid = 0;
    if (Status st = r.ReadUInt32(&oid); !st.ok()) return st;
    msg.param_oids.push_back(oid);
  }

  if (Status st = r.EnsureFullyConsumed(); !st.ok()) return st;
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

  if (Status st = r.ReadCString(&msg.portal_name); !st.ok()) return st;
  if (Status st = r.ReadCString(&msg.stmt_name); !st.ok()) return st;

  // 1. Parameter format codes.
  int16_t num_param_fmts = 0;
  if (Status st = r.ReadInt16(&num_param_fmts); !st.ok()) return st;
  if (num_param_fmts < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative parameter format count in Bind message");
  }
  msg.param_formats.reserve(static_cast<size_t>(num_param_fmts));
  for (int16_t i = 0; i < num_param_fmts; ++i) {
    int16_t fmt = 0;
    if (Status st = r.ReadInt16(&fmt); !st.ok()) return st;
    msg.param_formats.push_back(fmt);
  }

  // 2. Parameter values (`-1` encodes SQL NULL).
  int16_t num_params = 0;
  if (Status st = r.ReadInt16(&num_params); !st.ok()) return st;
  if (num_params < 0) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "invalid negative parameter count in Bind message");
  }
  msg.param_values.reserve(static_cast<size_t>(num_params));
  for (int16_t i = 0; i < num_params; ++i) {
    int32_t val_len = 0;
    if (Status st = r.ReadInt32(&val_len); !st.ok()) return st;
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
  if (Status st = r.ReadInt16(&num_res_fmts); !st.ok()) return st;
  if (num_res_fmts < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative result format count in Bind message");
  }
  msg.result_formats.reserve(static_cast<size_t>(num_res_fmts));
  for (int16_t i = 0; i < num_res_fmts; ++i) {
    int16_t fmt = 0;
    if (Status st = r.ReadInt16(&fmt); !st.ok()) return st;
    msg.result_formats.push_back(fmt);
  }

  if (Status st = r.EnsureFullyConsumed(); !st.ok()) return st;
  return FrontendMessage{std::move(msg)};
}

// Decodes `'D'` (Describe) or `'C'` (Close):
//   [char target ('S'|'P')][NUL name]
template <typename MsgT>
Result<FrontendMessage> DecodeTargetNameMessage(std::string_view msg_name,
                                                std::string_view payload) {
  PayloadReader r(payload, msg_name);
  MsgT msg;

  if (Status st = r.ReadByte(&msg.target); !st.ok()) return st;
  if (msg.target != 'S' && msg.target != 'P') {
    return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                          "invalid PostgreSQL {} target byte", msg_name);
  }

  if (Status st = r.ReadCString(&msg.name); !st.ok()) return st;
  if (Status st = r.EnsureFullyConsumed(); !st.ok()) return st;
  return FrontendMessage{std::move(msg)};
}

// Decodes `'E'` (Execute):
//   [NUL portal_name][int32 max_rows]
Result<FrontendMessage> DecodeExecuteMessage(std::string_view payload) {
  PayloadReader r(payload, "Execute");
  ExecuteMsg msg;

  if (Status st = r.ReadCString(&msg.portal_name); !st.ok()) return st;

  int32_t max_rows = 0;
  if (Status st = r.ReadInt32(&max_rows); !st.ok()) return st;
  if (max_rows < 0) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "invalid negative max_rows in Execute message");
  }
  msg.max_rows = static_cast<uint32_t>(max_rows);

  if (Status st = r.EnsureFullyConsumed(); !st.ok()) return st;
  return FrontendMessage{std::move(msg)};
}

// Dispatches an already-read Extended Query payload body (`'P'`, `'B'`, `'D'`,
// `'C'`, `'E'`) to its typed decoder.
Result<FrontendMessage> DecodeExtendedPayload(char msg_type,
                                              std::string_view payload) {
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
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "unexpected extended query message tag");
  }
}

// -----------------------------------------------------------------------------
// Async Asio Stream Primitives (used by `wire_async::*`)
// -----------------------------------------------------------------------------

Status AsioError(std::string_view context, const asio::error_code& ec) {
  if (ec == asio::error::eof) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "unexpected EOF while reading from client socket");
  }
  return Status::Errorf(SqlState::INTERNAL_ERROR, "{}: {}", context,
                        ec.message());
}

asio::awaitable<Status> AsyncReadExact(wire_async::AsyncStream& stream,
                                       void* dst, size_t len) {
  if (len == 0) {
    co_return Status::Ok();
  }
  auto [ec, n] =
      co_await asio::async_read(stream, asio::buffer(dst, len), kAsTuple);
  (void)n;
  if (ec) {
    co_return AsioError("socket read failed", ec);
  }
  co_return Status::Ok();
}

asio::awaitable<Status> AsyncWriteAll(wire_async::AsyncStream& stream,
                                      const void* src, size_t len) {
  if (len == 0) {
    co_return Status::Ok();
  }
  auto [ec, n] =
      co_await asio::async_write(stream, asio::buffer(src, len), kAsTuple);
  (void)n;
  if (ec) {
    co_return AsioError("socket write failed", ec);
  }
  co_return Status::Ok();
}

asio::awaitable<Status> AsyncFlushPacket(wire_async::AsyncStream& stream,
                                         PacketBuffer* buf) {
  if (buf->empty()) {
    co_return Status::Ok();
  }
  Status st =
      co_await AsyncWriteAll(stream, buf->data().data(), buf->data().size());
  buf->Clear();
  co_return st;
}

asio::awaitable<Status> AsyncDrainBytes(wire_async::AsyncStream& stream,
                                        size_t len) {
  std::array<uint8_t, 4096> scratch{};
  size_t remaining = len;

  while (remaining > 0) {
    const size_t chunk =
        remaining < scratch.size() ? remaining : scratch.size();
    if (Status st = co_await AsyncReadExact(stream, scratch.data(), chunk);
        !st.ok()) {
      co_return st;
    }
    remaining -= chunk;
  }

  co_return Status::Ok();
}

}  // namespace

namespace wire_detail {

// Appends a DataRow ('D') frame from a materialized row tuple:
//   [type='D'][int32 len][int16 num_cols]
//   For each value:
//     NULL     -> [int32 -1]
//     non-NULL -> [int32 byte_len][raw text bytes without NUL]
void AppendDataRow(PacketBuffer* buf, const std::vector<Value>& row,
                   const TimeZoneSpec* tz) {
  const size_t row_frame = buf->BeginFrame('D');
  buf->AppendUInt16(static_cast<uint16_t>(row.size()));

  for (const Value& val : row) {
    if (val.IsNull()) {
      buf->AppendInt32(-1);
    } else {
      const std::string text = val.ToPgText(tz);
      buf->AppendInt32(static_cast<int32_t>(text.size()));
      buf->AppendBytes(text);
    }
  }
  buf->FinishFrame(row_frame);
}

void AppendDataChunkRows(PacketBuffer* buf, const DataChunk& chunk,
                         size_t start_row, size_t end_row,
                         const TimeZoneSpec* tz) {
  const size_t col_count = chunk.column_count();
  const size_t clamped_end = std::min(end_row, chunk.size());

  // Stack scratch buffer for zero-allocation `INT4` / `INT8` formatting.
  char int_buf[32];

  for (size_t r = start_row; r < clamped_end; ++r) {
    const size_t row_frame = buf->BeginFrame('D');
    buf->AppendUInt16(static_cast<uint16_t>(col_count));

    for (size_t c = 0; c < col_count; ++c) {
      const Vector& vec = chunk.data(c);
      if (vec.IsNull(r)) {
        buf->AppendInt32(-1);
        continue;
      }

      switch (vec.type().id) {
        case TypeId::BOOLEAN:
          buf->AppendInt32(1);
          buf->AppendByte(vec.GetBool(r) ? 't' : 'f');
          break;

        case TypeId::INT4: {
          const auto [ptr, ec] =
              std::to_chars(int_buf, int_buf + sizeof(int_buf), vec.GetInt4(r));
          (void)ec;
          const size_t len = static_cast<size_t>(ptr - int_buf);
          buf->AppendInt32(static_cast<int32_t>(len));
          buf->AppendBytes(std::string_view(int_buf, len));
          break;
        }

        case TypeId::INT8: {
          const auto [ptr, ec] =
              std::to_chars(int_buf, int_buf + sizeof(int_buf), vec.GetInt8(r));
          (void)ec;
          const size_t len = static_cast<size_t>(ptr - int_buf);
          buf->AppendInt32(static_cast<int32_t>(len));
          buf->AppendBytes(std::string_view(int_buf, len));
          break;
        }

        case TypeId::TEXT: {
          const std::string_view sv = vec.GetText(r);
          buf->AppendInt32(static_cast<int32_t>(sv.size()));
          buf->AppendBytes(sv);
          break;
        }

        case TypeId::JSONB: {
          // Canonical PG JSONB text is stored directly in `StringHeap`, so we
          // stream it zero-copy without allocating an intermediate `Value`.
          const std::string_view sv = vec.GetJsonb(r);
          buf->AppendInt32(static_cast<int32_t>(sv.size()));
          buf->AppendBytes(sv);
          break;
        }

        case TypeId::FLOAT8:
        case TypeId::NUMERIC:
        case TypeId::DATE:
        case TypeId::TIMESTAMP:
        case TypeId::TIMESTAMPTZ:
        case TypeId::INTERVAL:
        case TypeId::UUID:
        case TypeId::BYTEA:
        case TypeId::ARRAY:
        case TypeId::STRUCT:
        case TypeId::SQL_NULL:
        case TypeId::INVALID: {
          const std::string text = vec.GetValue(r).ToPgText(tz);
          buf->AppendInt32(static_cast<int32_t>(text.size()));
          buf->AppendBytes(text);
          break;
        }
      }
    }

    buf->FinishFrame(row_frame);
  }
}

void AppendCommandComplete(PacketBuffer* buf, std::string_view tag) {
  const size_t cc_frame = buf->BeginFrame('C');
  buf->AppendCString(tag);
  buf->FinishFrame(cc_frame);
}

void AppendPortalSuspended(PacketBuffer* buf) {
  const size_t ps_frame = buf->BeginFrame('s');
  buf->FinishFrame(ps_frame);
}

}  // namespace wire_detail

// -----------------------------------------------------------------------------
// Synchronous `PgWire` Public Entry Points (used by fd unit tests)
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

Result<StartupOutcome> PgWire::ReadStartupOrCancel(int fd) {
  bool saw_ssl_request = false;
  bool saw_gss_request = false;

  for (int attempt = 0; attempt < 4; ++attempt) {
    uint32_t net_len = 0;
    if (Status st = ReadExact(fd, &net_len, sizeof(net_len)); !st.ok()) {
      return st;
    }
    const uint32_t packet_len = ntohl(net_len);

    if (packet_len < 8u || packet_len > kMaxStartupPacketLen) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "invalid PostgreSQL startup packet length: {}",
                            packet_len);
    }

    uint32_t net_code = 0;
    if (Status st = ReadExact(fd, &net_code, sizeof(net_code)); !st.ok()) {
      return st;
    }
    const uint32_t code = ntohl(net_code);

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
      // PG v3 CancelRequest frames are strictly 16 bytes:
      // [int32 len=16][int32 code=80877102][uint32 pid][uint32 secret_key].
      if (packet_len != 16u) {
        (void)DrainBytes(fd, payload_len);
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "invalid PostgreSQL CancelRequest packet length: {}", packet_len);
      }

      std::string payload(payload_len, '\0');
      if (Status st = ReadExact(fd, payload.data(), payload_len); !st.ok()) {
        return st;
      }
      return DecodeCancelRequestPayload(payload);
    }

    if (code != kProtocolV3) {
      (void)DrainBytes(fd, payload_len);
      return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                            "unsupported PostgreSQL protocol version: {}",
                            code);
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
    return StartupOutcome{std::move(packet)};
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "too many negotiation probes before StartupMessage");
}

Result<StartupPacket> PgWire::ReadStartup(int fd) {
  auto outcome_res = ReadStartupOrCancel(fd);
  if (!outcome_res.ok()) {
    return outcome_res.status();
  }
  if (std::holds_alternative<CancelRequestPacket>(outcome_res.value())) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "query cancellation is not supported");
  }
  return std::get<StartupPacket>(std::move(outcome_res).value());
}

Status PgWire::SendStartupOk(int fd, uint32_t backend_pid,
                             uint32_t secret_key) {
  PacketBuffer buf = BuildStartupOkPacket(backend_pid, secret_key);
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
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "invalid PostgreSQL frontend message length: {}",
                          msg_len);
  }

  const size_t body_len = static_cast<size_t>(msg_len - 4u);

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

  if (msg_type == 'P' || msg_type == 'B' || msg_type == 'D' ||
      msg_type == 'E' || msg_type == 'C') {
    std::string payload(body_len, '\0');
    if (body_len > 0) {
      if (Status st = ReadExact(fd, payload.data(), body_len); !st.ok()) {
        return st;
      }
    }
    return DecodeExtendedPayload(msg_type, payload);
  }

  if (msg_type == 'H' || msg_type == 'S') {
    if (body_len > 0) {
      if (Status st = DrainBytes(fd, body_len); !st.ok()) {
        return st;
      }
      return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                            "unexpected payload in PostgreSQL {} message",
                            msg_type == 'H' ? "Flush" : "Sync");
    }
    return (msg_type == 'H') ? FrontendMessage{FlushMsg{}}
                             : FrontendMessage{SyncMsg{}};
  }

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

Status PgWire::SendQueryResult(int fd, const QueryResult& res,
                               const TimeZoneSpec* tz) {
  PacketBuffer buf;
  buf.Reserve(256);

  if (!res.columns.empty()) {
    AppendRowDescription(&buf, res.columns);

    if (!res.chunks.empty()) {
      // Zero-copy columnar encoding path: emit `DataRow` frames directly from
      // owned `DataChunk`s in bounded slices without boxing `Value`s.
      constexpr size_t kSliceRows = 64;
      for (const DataChunk& chunk : res.chunks) {
        const size_t n = chunk.size();
        for (size_t off = 0; off < n;) {
          const size_t end = std::min(n, off + kSliceRows);
          wire_detail::AppendDataChunkRows(&buf, chunk, off, end, tz);
          off = end;

          if (buf.size() >= kFlushThresholdBytes) {
            if (Status st = buf.Flush(fd); !st.ok()) {
              return st;
            }
          }
        }
      }
    } else {
      for (const std::vector<Value>& row : res.rows) {
        AppendDataRow(&buf, row, tz);

        if (buf.size() >= kFlushThresholdBytes) {
          if (Status st = buf.Flush(fd); !st.ok()) {
            return st;
          }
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

Status PgWire::SendParseComplete(int fd) {
  PacketBuffer buf = BuildEmptyFramePacket('1');
  return buf.Flush(fd);
}

Status PgWire::SendBindComplete(int fd) {
  PacketBuffer buf = BuildEmptyFramePacket('2');
  return buf.Flush(fd);
}

Status PgWire::SendCloseComplete(int fd) {
  PacketBuffer buf = BuildEmptyFramePacket('3');
  return buf.Flush(fd);
}

Status PgWire::SendParameterDescription(
    int fd, const std::vector<LogicalType>& param_types) {
  auto buf_res = BuildParameterDescriptionPacket(param_types);
  if (!buf_res.ok()) {
    return buf_res.status();
  }
  return buf_res.value().Flush(fd);
}

Status PgWire::SendRowDescription(int fd,
                                  const std::vector<ColumnSchema>& columns) {
  PacketBuffer buf;
  buf.Reserve(64u + columns.size() * 32u);
  AppendRowDescription(&buf, columns);
  return buf.Flush(fd);
}

Status PgWire::SendNoData(int fd) {
  PacketBuffer buf = BuildEmptyFramePacket('n');
  return buf.Flush(fd);
}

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

Status PgWire::SendPortalSuspended(int fd) {
  PacketBuffer buf = BuildEmptyFramePacket('s');
  return buf.Flush(fd);
}

Status PgWire::SendEmptyQueryResponse(int fd) {
  PacketBuffer buf = BuildEmptyFramePacket('I');
  return buf.Flush(fd);
}

Status PgWire::SendErrorResponse(int fd, const Status& err) {
  PacketBuffer buf = BuildErrorResponsePacket(err, "ERROR");
  return buf.Flush(fd);
}

Status PgWire::SendFatalErrorResponse(int fd, const Status& err) {
  PacketBuffer buf = BuildErrorResponsePacket(err, "FATAL");
  return buf.Flush(fd);
}

Status PgWire::SendReadyForQuery(int fd, char txn_status) {
  PacketBuffer buf = BuildReadyForQueryPacket(txn_status);
  return buf.Flush(fd);
}

// -----------------------------------------------------------------------------
// Asynchronous `wire_async` Coroutine Entry Points (used by `PgConnection`)
// -----------------------------------------------------------------------------

namespace wire_async {

asio::awaitable<Result<StartupOutcome>> ReadStartupOrCancel(
    AsyncStream& stream) {
  bool saw_ssl_request = false;
  bool saw_gss_request = false;

  for (int attempt = 0; attempt < 4; ++attempt) {
    uint32_t net_len = 0;
    if (Status st = co_await AsyncReadExact(stream, &net_len, sizeof(net_len));
        !st.ok()) {
      co_return st;
    }
    const uint32_t packet_len = ntohl(net_len);

    if (packet_len < 8u || packet_len > PgWire::kMaxStartupPacketLen) {
      co_return Status::Errorf(SqlState::INTERNAL_ERROR,
                               "invalid PostgreSQL startup packet length: {}",
                               packet_len);
    }

    uint32_t net_code = 0;
    if (Status st =
            co_await AsyncReadExact(stream, &net_code, sizeof(net_code));
        !st.ok()) {
      co_return st;
    }
    const uint32_t code = ntohl(net_code);

    if (packet_len == 8u && code == PgWire::kSslRequestCode) {
      if (saw_ssl_request) {
        co_return Status::Error(SqlState::INTERNAL_ERROR,
                                "duplicate SSLRequest in startup handshake");
      }
      saw_ssl_request = true;
      const char decline = 'N';
      if (Status st = co_await AsyncWriteAll(stream, &decline, 1); !st.ok()) {
        co_return st;
      }
      continue;
    }

    if (packet_len == 8u && code == PgWire::kGssEncRequestCode) {
      if (saw_gss_request) {
        co_return Status::Error(SqlState::INTERNAL_ERROR,
                                "duplicate GSSENCRequest in startup handshake");
      }
      saw_gss_request = true;
      const char decline = 'N';
      if (Status st = co_await AsyncWriteAll(stream, &decline, 1); !st.ok()) {
        co_return st;
      }
      continue;
    }

    const size_t payload_len = static_cast<size_t>(packet_len - 8u);

    if (code == PgWire::kCancelRequestCode) {
      // PG v3 CancelRequest frames are strictly 16 bytes:
      // [int32 len=16][int32 code=80877102][uint32 pid][uint32 secret_key].
      if (packet_len != 16u) {
        (void)co_await AsyncDrainBytes(stream, payload_len);
        co_return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "invalid PostgreSQL CancelRequest packet length: {}", packet_len);
      }

      std::string payload(payload_len, '\0');
      if (Status st =
              co_await AsyncReadExact(stream, payload.data(), payload_len);
          !st.ok()) {
        co_return st;
      }
      co_return DecodeCancelRequestPayload(payload);
    }

    if (code != PgWire::kProtocolV3) {
      (void)co_await AsyncDrainBytes(stream, payload_len);
      co_return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                               "unsupported PostgreSQL protocol version: {}",
                               code);
    }

    std::string payload(payload_len, '\0');
    if (payload_len > 0) {
      if (Status st =
              co_await AsyncReadExact(stream, payload.data(), payload_len);
          !st.ok()) {
        co_return st;
      }
    }

    StartupPacket packet;
    packet.protocol_version = code;
    if (Status st = ParseStartupParameters(payload, &packet); !st.ok()) {
      co_return st;
    }
    co_return StartupOutcome{std::move(packet)};
  }

  co_return Status::Error(SqlState::INTERNAL_ERROR,
                          "too many negotiation probes before StartupMessage");
}

asio::awaitable<Result<StartupPacket>> ReadStartup(AsyncStream& stream) {
  auto outcome_res = co_await ReadStartupOrCancel(stream);
  if (!outcome_res.ok()) {
    co_return outcome_res.status();
  }
  if (std::holds_alternative<CancelRequestPacket>(outcome_res.value())) {
    co_return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                            "query cancellation is not supported");
  }
  co_return std::get<StartupPacket>(std::move(outcome_res).value());
}

asio::awaitable<Status> SendStartupOk(AsyncStream& stream, uint32_t backend_pid,
                                      uint32_t secret_key,
                                      std::string_view timezone) {
  PacketBuffer buf = BuildStartupOkPacket(backend_pid, secret_key, timezone);
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendParameterStatus(AsyncStream& stream,
                                            std::string_view key,
                                            std::string_view val) {
  PacketBuffer buf;
  const size_t f = buf.BeginFrame('S');
  buf.AppendCString(key);
  buf.AppendCString(val);
  buf.FinishFrame(f);
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Result<FrontendMessage>> ReadMessage(AsyncStream& stream) {
  uint8_t raw_type = 0;
  auto [ec, n] =
      co_await asio::async_read(stream, asio::buffer(&raw_type, 1), kAsTuple);
  if (ec == asio::error::eof && n == 0) {
    co_return FrontendMessage{EofMsg{}};
  }
  if (ec) {
    co_return AsioError("socket read failed", ec);
  }
  const char msg_type = static_cast<char>(raw_type);

  uint32_t net_len = 0;
  if (Status st = co_await AsyncReadExact(stream, &net_len, sizeof(net_len));
      !st.ok()) {
    co_return st;
  }
  const uint32_t msg_len = ntohl(net_len);

  if (msg_len < 4u || msg_len > PgWire::kMaxMessageLen) {
    co_return Status::Errorf(SqlState::INTERNAL_ERROR,
                             "invalid PostgreSQL frontend message length: {}",
                             msg_len);
  }

  const size_t body_len = static_cast<size_t>(msg_len - 4u);

  if (msg_type == 'Q') {
    std::string sql(body_len, '\0');
    if (body_len > 0) {
      if (Status st = co_await AsyncReadExact(stream, sql.data(), body_len);
          !st.ok()) {
        co_return st;
      }
    }
    if (!sql.empty() && sql.back() == '\0') {
      sql.pop_back();
    }
    co_return FrontendMessage{SimpleQueryMsg{std::move(sql)}};
  }

  if (msg_type == 'P' || msg_type == 'B' || msg_type == 'D' ||
      msg_type == 'E' || msg_type == 'C') {
    std::string payload(body_len, '\0');
    if (body_len > 0) {
      if (Status st = co_await AsyncReadExact(stream, payload.data(), body_len);
          !st.ok()) {
        co_return st;
      }
    }
    co_return DecodeExtendedPayload(msg_type, payload);
  }

  if (msg_type == 'H' || msg_type == 'S') {
    if (body_len > 0) {
      if (Status st = co_await AsyncDrainBytes(stream, body_len); !st.ok()) {
        co_return st;
      }
      co_return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                               "unexpected payload in PostgreSQL {} message",
                               msg_type == 'H' ? "Flush" : "Sync");
    }
    co_return (msg_type == 'H') ? FrontendMessage{FlushMsg{}}
                                : FrontendMessage{SyncMsg{}};
  }

  if (body_len > 0) {
    if (Status st = co_await AsyncDrainBytes(stream, body_len); !st.ok()) {
      co_return st;
    }
  }

  if (msg_type == 'X') {
    co_return FrontendMessage{TerminateMsg{}};
  }
  co_return FrontendMessage{UnknownMsg{msg_type}};
}

asio::awaitable<Status> SendQueryResult(AsyncStream& stream,
                                        const QueryResult& res,
                                        const TimeZoneSpec* tz) {
  PacketBuffer buf;
  buf.Reserve(256);

  if (!res.columns.empty()) {
    AppendRowDescription(&buf, res.columns);

    if (!res.chunks.empty()) {
      // Zero-copy columnar encoding path: emit `DataRow` frames directly from
      // owned `DataChunk`s in bounded slices without boxing `Value`s.
      constexpr size_t kSliceRows = 64;
      for (const DataChunk& chunk : res.chunks) {
        const size_t n = chunk.size();
        for (size_t off = 0; off < n;) {
          const size_t end = std::min(n, off + kSliceRows);
          wire_detail::AppendDataChunkRows(&buf, chunk, off, end, tz);
          off = end;

          if (buf.size() >= kFlushThresholdBytes) {
            if (Status st = co_await AsyncFlushPacket(stream, &buf); !st.ok()) {
              co_return st;
            }
          }
        }
      }
    } else {
      for (const std::vector<Value>& row : res.rows) {
        AppendDataRow(&buf, row, tz);

        if (buf.size() >= kFlushThresholdBytes) {
          if (Status st = co_await AsyncFlushPacket(stream, &buf); !st.ok()) {
            co_return st;
          }
        }
      }
    }
  }

  AppendCommandComplete(&buf, res.command_tag);
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendPortalExecuteResult(
    AsyncStream& stream, const PortalExecuteResult& res,
    const TimeZoneSpec* tz) {
  if (res.empty_query) {
    co_return co_await SendEmptyQueryResponse(stream);
  }

  PacketBuffer buf;
  buf.Reserve(256);

  for (const std::vector<Value>& row : res.rows) {
    AppendDataRow(&buf, row, tz);

    if (buf.size() >= kFlushThresholdBytes) {
      if (Status st = co_await AsyncFlushPacket(stream, &buf); !st.ok()) {
        co_return st;
      }
    }
  }

  if (res.suspended) {
    const size_t f = buf.BeginFrame('s');
    buf.FinishFrame(f);
  } else {
    AppendCommandComplete(&buf, res.command_tag);
  }

  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendRawBytes(AsyncStream& stream,
                                     std::string_view bytes) {
  if (bytes.empty()) {
    co_return Status::Ok();
  }
  co_return co_await AsyncWriteAll(stream, bytes.data(), bytes.size());
}

asio::awaitable<Status> SendParseComplete(AsyncStream& stream) {
  PacketBuffer buf = BuildEmptyFramePacket('1');
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendBindComplete(AsyncStream& stream) {
  PacketBuffer buf = BuildEmptyFramePacket('2');
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendCloseComplete(AsyncStream& stream) {
  PacketBuffer buf = BuildEmptyFramePacket('3');
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendParameterDescription(
    AsyncStream& stream, const std::vector<LogicalType>& param_types) {
  auto buf_res = BuildParameterDescriptionPacket(param_types);
  if (!buf_res.ok()) {
    co_return buf_res.status();
  }
  co_return co_await AsyncFlushPacket(stream, &buf_res.value());
}

asio::awaitable<Status> SendRowDescription(
    AsyncStream& stream, const std::vector<ColumnSchema>& columns) {
  PacketBuffer buf;
  buf.Reserve(64u + columns.size() * 32u);
  AppendRowDescription(&buf, columns);
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendNoData(AsyncStream& stream) {
  PacketBuffer buf = BuildEmptyFramePacket('n');
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendEmptyQueryResponse(AsyncStream& stream) {
  PacketBuffer buf = BuildEmptyFramePacket('I');
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendErrorResponse(AsyncStream& stream,
                                          const Status& err) {
  PacketBuffer buf = BuildErrorResponsePacket(err, "ERROR");
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendFatalErrorResponse(AsyncStream& stream,
                                               const Status& err) {
  PacketBuffer buf = BuildErrorResponsePacket(err, "FATAL");
  co_return co_await AsyncFlushPacket(stream, &buf);
}

asio::awaitable<Status> SendReadyForQuery(AsyncStream& stream,
                                          char txn_status) {
  PacketBuffer buf = BuildReadyForQueryPacket(txn_status);
  co_return co_await AsyncFlushPacket(stream, &buf);
}

}  // namespace wire_async
}  // namespace rocksql
