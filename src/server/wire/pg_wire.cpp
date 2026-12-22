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
#include <poll.h>
#include <sys/socket.h>
#include <asio/as_tuple.hpp>
#include <asio/buffer.hpp>
#include <asio/error.hpp>
#include <asio/socket_base.hpp>
#include <asio/use_awaitable.hpp>
#include <asio/write.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/vector_codec.hpp"
#include "common/vector/data_chunk.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {
namespace {

using wire_detail::IoError;
using wire_detail::PacketBuffer;
using wire_detail::PayloadReader;

constexpr auto kAsTuple = asio::as_tuple(asio::use_awaitable);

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
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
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
void AppendRowDescriptionToBuffer(PacketBuffer* buf,
                                  const std::vector<ColumnSchema>& columns) {
  const size_t rd_frame = buf->BeginFrame('T');
  buf->AppendUInt16(static_cast<uint16_t>(columns.size()));

  for (const ColumnSchema& col : columns) {
    buf->AppendCString(col.name);
    buf->AppendInt32(0);                     // table OID (0 = computed/none)
    buf->AppendInt16(0);                     // column attribute number
    buf->AppendUInt32(col.type.PgOid());     // pg_type OID
    buf->AppendInt16(PgTypeSize(col.type));  // typlen (1 / 4 / 8 / -1)
    int32_t type_mod = -1;
    if (col.type.id == TypeId::VECTOR && col.type.vector_dim > 0) {
      type_mod = static_cast<int32_t>(col.type.vector_dim);
    } else if (col.type.id == TypeId::GEOMETRY) {
      type_mod =
          EncodeGeometryTypmod(col.type.GeomSubtype(), col.type.GeomSrid());
    }
    buf->AppendInt32(type_mod);  // atttypmod (-1 = none)
    buf->AppendInt16(0);         // format code (0 = text)
  }
  buf->FinishFrame(rd_frame);
}

void AppendStartupOkToBuffer(PacketBuffer* buf, uint32_t backend_pid,
                             uint32_t secret_key,
                             std::string_view timezone = "UTC") {
  // 1. AuthenticationOk ('R'): [type='R'][len=8][auth_status=0]
  {
    const size_t f = buf->BeginFrame('R');
    buf->AppendInt32(0);
    buf->FinishFrame(f);
  }

  // 2. ParameterStatus ('S'): [type='S'][len][name\0][value\0]
  const std::string_view eff_tz = timezone.empty() ? "UTC" : timezone;
  const std::array<std::pair<std::string_view, std::string_view>, 6>
      kStartupParams = {{
          {"server_version", "16.0 (RockSQL 0.2.0)"},
          {"client_encoding", "UTF8"},
          {"server_encoding", "UTF8"},
          {"DateStyle", "ISO, MDY"},
          {"TimeZone", eff_tz},
          {"standard_conforming_strings", "on"},
      }};

  for (const auto& [key, val] : kStartupParams) {
    const size_t f = buf->BeginFrame('S');
    buf->AppendCString(key);
    buf->AppendCString(val);
    buf->FinishFrame(f);
  }

  // 3. BackendKeyData ('K'): [type='K'][len=12][int32 pid][int32 secret_key]
  {
    const size_t f = buf->BeginFrame('K');
    buf->AppendUInt32(backend_pid);
    buf->AppendUInt32(secret_key);
    buf->FinishFrame(f);
  }

  // 4. ReadyForQuery ('Z'): [type='Z'][len=5]['I']
  {
    const size_t f = buf->BeginFrame('Z');
    buf->AppendByte('I');
    buf->FinishFrame(f);
  }
}

void AppendEmptyFrameToBuffer(PacketBuffer* buf, char type) {
  const size_t f = buf->BeginFrame(type);
  buf->FinishFrame(f);
}

Status AppendParameterDescriptionToBuffer(
    PacketBuffer* buf, const std::vector<LogicalType>& param_types) {
  if (param_types.size() >
      static_cast<size_t>(std::numeric_limits<int16_t>::max())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "too many parameters for PostgreSQL ParameterDescription");
  }

  const size_t f = buf->BeginFrame('t');
  buf->AppendInt16(static_cast<int16_t>(param_types.size()));
  for (const LogicalType& t : param_types) {
    buf->AppendUInt32(t.PgOid());
  }
  buf->FinishFrame(f);
  return Status::Ok();
}

void AppendErrorResponseToBuffer(PacketBuffer* buf, const Status& err,
                                 std::string_view severity = "ERROR") {
  const size_t f = buf->BeginFrame('E');
  buf->AppendByte('S');
  buf->AppendCString(severity);
  buf->AppendByte('V');
  buf->AppendCString(severity);
  buf->AppendByte('C');
  buf->AppendCString(SqlStateCode(err.sql_state()));
  buf->AppendByte('M');
  buf->AppendCString(err.message());
  buf->AppendByte('\0');
  buf->FinishFrame(f);
}

void AppendReadyForQueryToBuffer(PacketBuffer* buf, char txn_status) {
  const size_t f = buf->BeginFrame('Z');
  buf->AppendByte(txn_status);
  buf->FinishFrame(f);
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

  if (Status st = r.ReadCString(&msg.stmt_name); !st.ok())
    return st;
  if (Status st = r.ReadCString(&msg.query); !st.ok())
    return st;

  int16_t num_param_oids = 0;
  if (Status st = r.ReadInt16(&num_param_oids); !st.ok())
    return st;
  if (num_param_oids < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative parameter OID count in Parse message");
  }

  msg.param_oids.reserve(static_cast<size_t>(num_param_oids));
  for (int16_t i = 0; i < num_param_oids; ++i) {
    uint32_t oid = 0;
    if (Status st = r.ReadUInt32(&oid); !st.ok())
      return st;
    msg.param_oids.push_back(oid);
  }

  if (Status st = r.EnsureFullyConsumed(); !st.ok())
    return st;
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

  if (Status st = r.ReadCString(&msg.portal_name); !st.ok())
    return st;
  if (Status st = r.ReadCString(&msg.stmt_name); !st.ok())
    return st;

  // 1. Parameter format codes.
  int16_t num_param_fmts = 0;
  if (Status st = r.ReadInt16(&num_param_fmts); !st.ok())
    return st;
  if (num_param_fmts < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative parameter format count in Bind message");
  }
  msg.param_formats.reserve(static_cast<size_t>(num_param_fmts));
  for (int16_t i = 0; i < num_param_fmts; ++i) {
    int16_t fmt = 0;
    if (Status st = r.ReadInt16(&fmt); !st.ok())
      return st;
    msg.param_formats.push_back(fmt);
  }

  // 2. Parameter values (`-1` encodes SQL NULL).
  int16_t num_params = 0;
  if (Status st = r.ReadInt16(&num_params); !st.ok())
    return st;
  if (num_params < 0) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "invalid negative parameter count in Bind message");
  }
  msg.param_values.reserve(static_cast<size_t>(num_params));
  for (int16_t i = 0; i < num_params; ++i) {
    int32_t val_len = 0;
    if (Status st = r.ReadInt32(&val_len); !st.ok())
      return st;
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
  if (Status st = r.ReadInt16(&num_res_fmts); !st.ok())
    return st;
  if (num_res_fmts < 0) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "invalid negative result format count in Bind message");
  }
  msg.result_formats.reserve(static_cast<size_t>(num_res_fmts));
  for (int16_t i = 0; i < num_res_fmts; ++i) {
    int16_t fmt = 0;
    if (Status st = r.ReadInt16(&fmt); !st.ok())
      return st;
    msg.result_formats.push_back(fmt);
  }

  if (Status st = r.EnsureFullyConsumed(); !st.ok())
    return st;
  return FrontendMessage{std::move(msg)};
}

// Decodes `'D'` (Describe) or `'C'` (Close):
//   [char target ('S'|'P')][NUL name]
template <typename MsgT>
Result<FrontendMessage> DecodeTargetNameMessage(std::string_view msg_name,
                                                std::string_view payload) {
  PayloadReader r(payload, msg_name);
  MsgT msg;

  if (Status st = r.ReadByte(&msg.target); !st.ok())
    return st;
  if (msg.target != 'S' && msg.target != 'P') {
    return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                          "invalid PostgreSQL {} target byte", msg_name);
  }

  if (Status st = r.ReadCString(&msg.name); !st.ok())
    return st;
  if (Status st = r.EnsureFullyConsumed(); !st.ok())
    return st;
  return FrontendMessage{std::move(msg)};
}

// Decodes `'E'` (Execute):
//   [NUL portal_name][int32 max_rows]
Result<FrontendMessage> DecodeExecuteMessage(std::string_view payload) {
  PayloadReader r(payload, "Execute");
  ExecuteMsg msg;

  if (Status st = r.ReadCString(&msg.portal_name); !st.ok())
    return st;

  int32_t max_rows = 0;
  if (Status st = r.ReadInt32(&max_rows); !st.ok())
    return st;
  if (max_rows < 0) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "invalid negative max_rows in Execute message");
  }
  msg.max_rows = static_cast<uint32_t>(max_rows);

  if (Status st = r.EnsureFullyConsumed(); !st.ok())
    return st;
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

// Decodes any already-framed PostgreSQL v3 frontend message from its tag byte
// and payload slice. Shared identically by `BufferedAsyncStream::TryReadBufferedMessage`
// and `wire_async::ReadMessage`.
Result<FrontendMessage> DecodeFrontendFrame(char msg_type,
                                            std::string_view payload) {
  if (msg_type == 'Q') {
    std::string sql(payload);
    if (!sql.empty() && sql.back() == '\0') {
      sql.pop_back();
    }
    return FrontendMessage{SimpleQueryMsg{std::move(sql)}};
  }

  if (msg_type == 'P' || msg_type == 'B' || msg_type == 'D' ||
      msg_type == 'E' || msg_type == 'C') {
    return DecodeExtendedPayload(msg_type, payload);
  }

  if (msg_type == 'H' || msg_type == 'S') {
    if (!payload.empty()) {
      return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                            "unexpected payload in PostgreSQL {} message",
                            msg_type == 'H' ? "Flush" : "Sync");
    }
    return (msg_type == 'H') ? FrontendMessage{FlushMsg{}}
                             : FrontendMessage{SyncMsg{}};
  }

  if (msg_type == 'd') {
    return FrontendMessage{CopyDataMsg{std::string(payload)}};
  }

  if (msg_type == 'c') {
    if (!payload.empty()) {
      return Status::Error(SqlState::PROTOCOL_VIOLATION,
                           "unexpected payload in PostgreSQL CopyDone message");
    }
    return FrontendMessage{CopyDoneMsg{}};
  }

  if (msg_type == 'f') {
    std::string reason(payload);
    if (!reason.empty() && reason.back() == '\0') {
      reason.pop_back();
    }
    return FrontendMessage{CopyFailMsg{std::move(reason)}};
  }

  if (msg_type == 'X') {
    return FrontendMessage{TerminateMsg{}};
  }

  return FrontendMessage{UnknownMsg{msg_type}};
}

// -----------------------------------------------------------------------------
// Async Asio Error Formatting & Oversized Frame Reader
// -----------------------------------------------------------------------------

Status AsioError(std::string_view context, const asio::error_code& ec) {
  if (ec == asio::error::eof) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "unexpected EOF while reading from client socket");
  }
  return Status::Errorf(SqlState::INTERNAL_ERROR, "{}: {}", context,
                        ec.message());
}

// Reads and decodes a frontend message body whose 5-byte header has already
// been consumed (used for large payloads exceeding `kReadBufferBytes`).
asio::awaitable<Result<FrontendMessage>> ReadOversizedMessageBody(
    wire_async::BufferedAsyncStream& stream, char msg_type, size_t body_len) {
  if (msg_type == 'Q') {
    std::string sql(body_len, '\0');
    if (body_len > 0) {
      if (Status st = co_await stream.ReadExact(sql.data(), body_len);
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
      if (Status st = co_await stream.ReadExact(payload.data(), body_len);
          !st.ok()) {
        co_return st;
      }
    }
    co_return DecodeExtendedPayload(msg_type, payload);
  }

  if (msg_type == 'H' || msg_type == 'S') {
    if (body_len > 0) {
      if (Status st = co_await stream.DrainBytes(body_len); !st.ok()) {
        co_return st;
      }
      co_return Status::Errorf(SqlState::PROTOCOL_VIOLATION,
                               "unexpected payload in PostgreSQL {} message",
                               msg_type == 'H' ? "Flush" : "Sync");
    }
    co_return (msg_type == 'H') ? FrontendMessage{FlushMsg{}}
                                : FrontendMessage{SyncMsg{}};
  }

  if (msg_type == 'd') {
    std::string data(body_len, '\0');
    if (body_len > 0) {
      if (Status st = co_await stream.ReadExact(data.data(), body_len);
          !st.ok()) {
        co_return st;
      }
    }
    co_return FrontendMessage{CopyDataMsg{std::move(data)}};
  }

  if (msg_type == 'c') {
    if (body_len > 0) {
      if (Status st = co_await stream.DrainBytes(body_len); !st.ok()) {
        co_return st;
      }
      co_return Status::Error(
          SqlState::PROTOCOL_VIOLATION,
          "unexpected payload in PostgreSQL CopyDone message");
    }
    co_return FrontendMessage{CopyDoneMsg{}};
  }

  if (msg_type == 'f') {
    std::string reason(body_len, '\0');
    if (body_len > 0) {
      if (Status st = co_await stream.ReadExact(reason.data(), body_len);
          !st.ok()) {
        co_return st;
      }
    }
    if (!reason.empty() && reason.back() == '\0') {
      reason.pop_back();
    }
    co_return FrontendMessage{CopyFailMsg{std::move(reason)}};
  }

  if (body_len > 0) {
    if (Status st = co_await stream.DrainBytes(body_len); !st.ok()) {
      co_return st;
    }
  }

  if (msg_type == 'X') {
    co_return FrontendMessage{TerminateMsg{}};
  }
  co_return FrontendMessage{UnknownMsg{msg_type}};
}

}  // namespace

namespace wire_detail {

// Appends a DataRow ('D') frame from a materialized row tuple:
//   [type='D'][int32 len][int16 num_cols]
//   For each value:
//     NULL     -> [int32 -1]
//     non-NULL -> [int32 byte_len][raw text bytes without NUL]
void AppendDataRow(PacketBuffer* buf, std::span<const Value> row,
                   const TimeZoneSpec* tz) {
  const size_t row_frame = buf->BeginFrame('D');
  buf->AppendUInt16(static_cast<uint16_t>(row.size()));

  // Stack scratch buffer for zero-allocation INT4 / INT8 / FLOAT8 / NUMERIC
  // formatting.
  char fmt_buf[64];
  for (const Value& val : row) {
    if (val.IsNull()) {
      buf->AppendInt32(-1);
      continue;
    }

    switch (val.Type().id) {
      case TypeId::BOOLEAN:
        buf->AppendInt32(1);
        buf->AppendByte(val.GetBool() ? 't' : 'f');
        break;

      case TypeId::INT4: {
        const auto [ptr, ec] =
            std::to_chars(fmt_buf, fmt_buf + sizeof(fmt_buf), val.GetInt4());
        (void)ec;
        const size_t len = static_cast<size_t>(ptr - fmt_buf);
        buf->AppendInt32(static_cast<int32_t>(len));
        buf->AppendBytes(std::string_view(fmt_buf, len));
        break;
      }

      case TypeId::INT8: {
        const auto [ptr, ec] =
            std::to_chars(fmt_buf, fmt_buf + sizeof(fmt_buf), val.GetInt8());
        (void)ec;
        const size_t len = static_cast<size_t>(ptr - fmt_buf);
        buf->AppendInt32(static_cast<int32_t>(len));
        buf->AppendBytes(std::string_view(fmt_buf, len));
        break;
      }

      case TypeId::FLOAT8: {
        const std::string_view sv =
            scalar_cast::FormatFloat8ToBuf(val.GetFloat8(), fmt_buf);
        buf->AppendInt32(static_cast<int32_t>(sv.size()));
        buf->AppendBytes(sv);
        break;
      }

      case TypeId::NUMERIC: {
        const std::string_view sv = scalar_cast::FormatNumericToBuf(
            val.GetNumeric(), val.Type().scale, fmt_buf);
        buf->AppendInt32(static_cast<int32_t>(sv.size()));
        buf->AppendBytes(sv);
        break;
      }

      case TypeId::TEXT: {
        const std::string& s = val.GetText();
        buf->AppendInt32(static_cast<int32_t>(s.size()));
        buf->AppendBytes(s);
        break;
      }

      default: {
        const std::string text = val.ToPgText(tz);
        buf->AppendInt32(static_cast<int32_t>(text.size()));
        buf->AppendBytes(text);
        break;
      }
    }
  }
  buf->FinishFrame(row_frame);
}

void AppendDataChunkRows(PacketBuffer* buf, const DataChunk& chunk,
                         size_t start_row, size_t end_row,
                         const TimeZoneSpec* tz) {
  const size_t col_count = chunk.column_count();
  const size_t clamped_end = std::min(end_row, chunk.size());

  // Stack scratch buffer for zero-allocation INT4 / INT8 / FLOAT8 / NUMERIC
  // formatting.
  char fmt_buf[64];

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
              std::to_chars(fmt_buf, fmt_buf + sizeof(fmt_buf), vec.GetInt4(r));
          (void)ec;
          const size_t len = static_cast<size_t>(ptr - fmt_buf);
          buf->AppendInt32(static_cast<int32_t>(len));
          buf->AppendBytes(std::string_view(fmt_buf, len));
          break;
        }

        case TypeId::INT8: {
          const auto [ptr, ec] =
              std::to_chars(fmt_buf, fmt_buf + sizeof(fmt_buf), vec.GetInt8(r));
          (void)ec;
          const size_t len = static_cast<size_t>(ptr - fmt_buf);
          buf->AppendInt32(static_cast<int32_t>(len));
          buf->AppendBytes(std::string_view(fmt_buf, len));
          break;
        }

        case TypeId::FLOAT8: {
          const std::string_view sv =
              scalar_cast::FormatFloat8ToBuf(vec.GetFloat8(r), fmt_buf);
          buf->AppendInt32(static_cast<int32_t>(sv.size()));
          buf->AppendBytes(sv);
          break;
        }

        case TypeId::NUMERIC: {
          const std::string_view sv = scalar_cast::FormatNumericToBuf(
              vec.GetNumeric(r), vec.type().scale, fmt_buf);
          buf->AppendInt32(static_cast<int32_t>(sv.size()));
          buf->AppendBytes(sv);
          break;
        }

        case TypeId::TEXT: {
          const std::string_view sv = vec.GetText(r);
          buf->AppendInt32(static_cast<int32_t>(sv.size()));
          buf->AppendBytes(sv);
          break;
        }

        case TypeId::JSONB: {
          // `TypeId::JSONB` stores self-contained Binary JSONB bytes in the
          // vector's `StringHeap`; format directly to canonical PostgreSQL
          // text without constructing an intermediate `Value` or DOM.
          const std::string text = jsonb::FormatBinaryToText(vec.GetJsonb(r));
          buf->AppendInt32(static_cast<int32_t>(text.size()));
          buf->AppendBytes(text);
          break;
        }

        case TypeId::JSONPATH: {
          const std::string_view sv = vec.GetJsonpath(r);
          buf->AppendInt32(static_cast<int32_t>(sv.size()));
          buf->AppendBytes(sv);
          break;
        }

        case TypeId::VECTOR: {
          // Format packed little-endian `float32` vectors directly to
          // `pgvector` text without constructing an intermediate `Value`.
          const std::string text =
              vector_codec::FormatVectorText(vec.GetVectorBytes(r));
          buf->AppendInt32(static_cast<int32_t>(text.size()));
          buf->AppendBytes(text);
          break;
        }

        case TypeId::GEOMETRY: {
          // Format `RSG1` geometries directly to PostGIS uppercase EWKB hex.
          auto hex = geometry_codec::FormatEwkbHex(vec.GetGeometryBytes(r));
          const std::string text =
              hex.ok() ? std::move(hex).value() : std::string{};
          buf->AppendInt32(static_cast<int32_t>(text.size()));
          buf->AppendBytes(text);
          break;
        }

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
// Socket Option Helper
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

// -----------------------------------------------------------------------------
// Buffered Asynchronous `wire_async` Stream & Coroutine Entry Points
// -----------------------------------------------------------------------------

namespace wire_async {

BufferedAsyncStream::BufferedAsyncStream(
    std::shared_ptr<AsyncStream> stream,
    std::shared_ptr<WireIoCounters> counters)
    : stream_(std::move(stream)), counters_(std::move(counters)) {
  write_buf_.Reserve(kWriteFlushThresholdBytes);
}

asio::awaitable<Result<size_t>> BufferedAsyncStream::AppendToReadBuffer() {
  if (read_pos_ == read_end_) {
    read_pos_ = 0;
    read_end_ = 0;
  } else if (read_pos_ > 0) {
    const size_t avail = read_end_ - read_pos_;
    std::memmove(read_buf_.data(), read_buf_.data() + read_pos_, avail);
    read_pos_ = 0;
    read_end_ = avail;
  }

  const size_t free_space = read_buf_.size() - read_end_;
  if (free_space == 0) {
    co_return size_t{0};
  }

  auto [ec, n] = co_await stream_->async_read_some(
      asio::buffer(read_buf_.data() + read_end_, free_space), kAsTuple);

  // Increment read syscall counters strictly upon completion (when data arrived
  // or EOF settled) so idle parked reads never distort per-query deltas.
  if (n > 0) {
    ++read_syscalls_;
    if (counters_ != nullptr) {
      counters_->read_syscalls.fetch_add(1, std::memory_order_relaxed);
    }
    read_end_ += n;
    co_return n;
  }

  if (ec == asio::error::eof) {
    co_return size_t{0};
  }
  if (ec) {
    co_return AsioError("socket read failed", ec);
  }
  co_return size_t{0};
}

asio::awaitable<Status> BufferedAsyncStream::ReadExact(void* dst, size_t len) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t remaining = len;

  while (remaining > 0) {
    // 1. Drain any already-buffered bytes first (zero syscalls).
    if (read_pos_ < read_end_) {
      const size_t take = std::min(remaining, read_end_ - read_pos_);
      std::memcpy(out, read_buf_.data() + read_pos_, take);
      read_pos_ += take;
      if (read_pos_ == read_end_) {
        read_pos_ = 0;
        read_end_ = 0;
      }
      out += take;
      remaining -= take;
      continue;
    }

    // 2. When `read_buf_` is empty and `remaining >= kReadBufferBytes`, read
    //    directly into `out` to avoid an unnecessary intermediate copy.
    if (remaining >= kReadBufferBytes) {
      auto [ec, n] = co_await stream_->async_read_some(
          asio::buffer(out, remaining), kAsTuple);
      if (n > 0) {
        ++read_syscalls_;
        if (counters_ != nullptr) {
          counters_->read_syscalls.fetch_add(1, std::memory_order_relaxed);
        }
        out += n;
        remaining -= n;
        continue;
      }
      if (ec) {
        co_return AsioError("socket read failed", ec);
      }
      co_return AsioError("socket read failed", asio::error::eof);
    }

    // 3. Otherwise refill `read_buf_` to batch small pipelined frames.
    auto n_res = co_await AppendToReadBuffer();
    if (!n_res.ok()) {
      co_return n_res.status();
    }
    if (n_res.value() == 0) {
      co_return AsioError("socket read failed", asio::error::eof);
    }
  }

  co_return Status::Ok();
}

asio::awaitable<Status> BufferedAsyncStream::DrainBytes(size_t len) {
  size_t remaining = len;

  while (remaining > 0) {
    if (read_pos_ < read_end_) {
      const size_t skip = std::min(remaining, read_end_ - read_pos_);
      read_pos_ += skip;
      if (read_pos_ == read_end_) {
        read_pos_ = 0;
        read_end_ = 0;
      }
      remaining -= skip;
      continue;
    }

    auto n_res = co_await AppendToReadBuffer();
    if (!n_res.ok()) {
      co_return n_res.status();
    }
    if (n_res.value() == 0) {
      co_return AsioError("socket read failed", asio::error::eof);
    }
  }

  co_return Status::Ok();
}

void BufferedAsyncStream::PeekBufferedHeader(char* out_type,
                                             uint32_t* out_len) const noexcept {
  *out_type = static_cast<char>(read_buf_[read_pos_]);
  uint32_t net_len = 0;
  std::memcpy(&net_len, read_buf_.data() + read_pos_ + 1u, sizeof(net_len));
  *out_len = ntohl(net_len);
}

void BufferedAsyncStream::ConsumeBufferedBytes(size_t n) noexcept {
  read_pos_ += n;
  if (read_pos_ == read_end_) {
    read_pos_ = 0;
    read_end_ = 0;
  }
}

std::optional<Result<FrontendMessage>>
BufferedAsyncStream::TryReadBufferedMessage() {
  const size_t avail = read_end_ - read_pos_;
  if (avail < 5u) {
    return std::nullopt;
  }

  char msg_type = '\0';
  uint32_t msg_len = 0;
  PeekBufferedHeader(&msg_type, &msg_len);

  if (msg_len < 4u || msg_len > PgWire::kMaxMessageLen) {
    ConsumeBufferedBytes(5u);
    return Result<FrontendMessage>(Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "invalid PostgreSQL frontend message length: {}", msg_len));
  }

  const size_t body_len = static_cast<size_t>(msg_len - 4u);
  if (avail - 5u < body_len) {
    // Frame is incomplete in `read_buf_`; leave `read_pos_` untouched.
    return std::nullopt;
  }

  const std::string_view payload(
      reinterpret_cast<const char*>(read_buf_.data() + read_pos_ + 5u),
      body_len);
  ConsumeBufferedBytes(5u + body_len);
  return DecodeFrontendFrame(msg_type, payload);
}

asio::awaitable<Status> BufferedAsyncStream::Flush() {
  if (write_buf_.empty()) {
    co_return Status::Ok();
  }

  // Increment write syscall counters immediately before `asio::async_write()`
  // so clients reading the flushed bytes immediately observe the updated count.
  ++write_syscalls_;
  if (counters_ != nullptr) {
    counters_->write_syscalls.fetch_add(1, std::memory_order_relaxed);
  }

  auto [ec, n] = co_await asio::async_write(
      *stream_, asio::buffer(write_buf_.data().data(), write_buf_.size()),
      kAsTuple);
  (void)n;
  write_buf_.Clear();
  if (ec) {
    co_return AsioError("socket write failed", ec);
  }
  co_return Status::Ok();
}

asio::awaitable<Status> BufferedAsyncStream::FlushIfAboveThreshold() {
  if (write_buf_.size() < kWriteFlushThresholdBytes) {
    co_return Status::Ok();
  }
  co_return co_await Flush();
}

bool BufferedAsyncStream::IsSocketReadableNow() const noexcept {
  if (HasBufferedInput()) {
    return true;
  }
  if (!stream_ || !stream_->is_open()) {
    return false;
  }
  struct pollfd pfd{};
  pfd.fd = stream_->native_handle();
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, 0);
  return rc > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0;
}

asio::awaitable<WaitReadableStatus> BufferedAsyncStream::WaitReadable() {
  if (HasBufferedInput()) {
    co_return WaitReadableStatus::READY;
  }

  auto [ec] =
      co_await stream_->async_wait(asio::socket_base::wait_read, kAsTuple);
  if (!ec) {
    co_return WaitReadableStatus::READY;
  }
  if (ec == asio::error::operation_aborted) {
    co_return WaitReadableStatus::CANCELLED;
  }
  co_return WaitReadableStatus::ERROR;
}

void BufferedAsyncStream::CancelSocket() noexcept {
  if (stream_) {
    asio::error_code ec;
    (void)stream_->cancel(ec);
  }
}

// -----------------------------------------------------------------------------
// Zero-Syscall Frame Appenders
// -----------------------------------------------------------------------------

void AppendStartupOk(BufferedAsyncStream& stream, uint32_t backend_pid,
                     uint32_t secret_key, std::string_view timezone) {
  AppendStartupOkToBuffer(&stream.write_buf(), backend_pid, secret_key,
                          timezone);
}

void AppendParameterStatus(BufferedAsyncStream& stream, std::string_view key,
                           std::string_view val) {
  PacketBuffer& buf = stream.write_buf();
  const size_t f = buf.BeginFrame('S');
  buf.AppendCString(key);
  buf.AppendCString(val);
  buf.FinishFrame(f);
}

void AppendRawBytes(BufferedAsyncStream& stream, std::string_view bytes) {
  if (!bytes.empty()) {
    stream.write_buf().AppendBytes(bytes);
  }
}

void AppendParseComplete(BufferedAsyncStream& stream) {
  AppendEmptyFrameToBuffer(&stream.write_buf(), '1');
}

void AppendBindComplete(BufferedAsyncStream& stream) {
  AppendEmptyFrameToBuffer(&stream.write_buf(), '2');
}

void AppendCloseComplete(BufferedAsyncStream& stream) {
  AppendEmptyFrameToBuffer(&stream.write_buf(), '3');
}

Status AppendParameterDescription(BufferedAsyncStream& stream,
                                  const std::vector<LogicalType>& param_types) {
  return AppendParameterDescriptionToBuffer(&stream.write_buf(), param_types);
}

void AppendRowDescription(BufferedAsyncStream& stream,
                          const std::vector<ColumnSchema>& columns) {
  AppendRowDescriptionToBuffer(&stream.write_buf(), columns);
}

void AppendNoData(BufferedAsyncStream& stream) {
  AppendEmptyFrameToBuffer(&stream.write_buf(), 'n');
}

void AppendEmptyQueryResponse(BufferedAsyncStream& stream) {
  AppendEmptyFrameToBuffer(&stream.write_buf(), 'I');
}

void AppendErrorResponse(BufferedAsyncStream& stream, const Status& err) {
  AppendErrorResponseToBuffer(&stream.write_buf(), err, "ERROR");
}

void AppendFatalErrorResponse(BufferedAsyncStream& stream, const Status& err) {
  AppendErrorResponseToBuffer(&stream.write_buf(), err, "FATAL");
}

void AppendNotificationResponse(BufferedAsyncStream& stream,
                                uint32_t sender_pid, std::string_view channel,
                                std::string_view payload) {
  PacketBuffer& buf = stream.write_buf();
  const size_t f = buf.BeginFrame('A');
  buf.AppendInt32(static_cast<int32_t>(sender_pid));
  buf.AppendCString(channel);
  buf.AppendCString(payload);
  buf.FinishFrame(f);
}

void AppendCopyInResponse(BufferedAsyncStream& stream, uint8_t overall_format,
                          uint16_t num_cols) {
  PacketBuffer& buf = stream.write_buf();
  const size_t f = buf.BeginFrame('G');
  buf.AppendByte(static_cast<char>(overall_format));
  buf.AppendUInt16(num_cols);
  for (uint16_t i = 0; i < num_cols; ++i) {
    buf.AppendInt16(static_cast<int16_t>(overall_format));
  }
  buf.FinishFrame(f);
}

void AppendCopyOutResponse(BufferedAsyncStream& stream, uint8_t overall_format,
                           uint16_t num_cols) {
  PacketBuffer& buf = stream.write_buf();
  const size_t f = buf.BeginFrame('H');
  buf.AppendByte(static_cast<char>(overall_format));
  buf.AppendUInt16(num_cols);
  for (uint16_t i = 0; i < num_cols; ++i) {
    buf.AppendInt16(static_cast<int16_t>(overall_format));
  }
  buf.FinishFrame(f);
}

void AppendCopyData(BufferedAsyncStream& stream, std::string_view payload) {
  PacketBuffer& buf = stream.write_buf();
  const size_t f = buf.BeginFrame('d');
  if (!payload.empty()) {
    buf.AppendBytes(payload);
  }
  buf.FinishFrame(f);
}

void AppendCopyDone(BufferedAsyncStream& stream) {
  AppendEmptyFrameToBuffer(&stream.write_buf(), 'c');
}

void AppendCommandComplete(BufferedAsyncStream& stream, std::string_view tag) {
  wire_detail::AppendCommandComplete(&stream.write_buf(), tag);
}

void AppendReadyForQuery(BufferedAsyncStream& stream, char txn_status) {
  AppendReadyForQueryToBuffer(&stream.write_buf(), txn_status);
}

// -----------------------------------------------------------------------------
// Buffered Async Coroutine Read / Write Primitives
// -----------------------------------------------------------------------------

asio::awaitable<Result<StartupOutcome>> ReadStartupOrCancel(
    BufferedAsyncStream& stream) {
  bool saw_ssl_request = false;
  bool saw_gss_request = false;

  for (int attempt = 0; attempt < 4; ++attempt) {
    uint32_t net_len = 0;
    if (Status st = co_await stream.ReadExact(&net_len, sizeof(net_len));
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
    if (Status st = co_await stream.ReadExact(&net_code, sizeof(net_code));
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
      stream.write_buf().AppendByte('N');
      if (Status st = co_await stream.Flush(); !st.ok()) {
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
      stream.write_buf().AppendByte('N');
      if (Status st = co_await stream.Flush(); !st.ok()) {
        co_return st;
      }
      continue;
    }

    const size_t payload_len = static_cast<size_t>(packet_len - 8u);

    if (code == PgWire::kCancelRequestCode) {
      // PG v3 CancelRequest frames are strictly 16 bytes:
      // [int32 len=16][int32 code=80877102][uint32 pid][uint32 secret_key].
      if (packet_len != 16u) {
        (void)co_await stream.DrainBytes(payload_len);
        co_return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "invalid PostgreSQL CancelRequest packet length: {}", packet_len);
      }

      std::string payload(payload_len, '\0');
      if (Status st = co_await stream.ReadExact(payload.data(), payload_len);
          !st.ok()) {
        co_return st;
      }
      co_return DecodeCancelRequestPayload(payload);
    }

    if (code != PgWire::kProtocolV3) {
      (void)co_await stream.DrainBytes(payload_len);
      co_return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                               "unsupported PostgreSQL protocol version: {}",
                               code);
    }

    std::string payload(payload_len, '\0');
    if (payload_len > 0) {
      if (Status st = co_await stream.ReadExact(payload.data(), payload_len);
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

asio::awaitable<Status> SendStartupOk(BufferedAsyncStream& stream,
                                      uint32_t backend_pid, uint32_t secret_key,
                                      std::string_view timezone) {
  AppendStartupOk(stream, backend_pid, secret_key, timezone);
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendParameterStatus(BufferedAsyncStream& stream,
                                            std::string_view key,
                                            std::string_view val) {
  AppendParameterStatus(stream, key, val);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Result<FrontendMessage>> ReadMessage(
    BufferedAsyncStream& stream) {
  while (true) {
    if (auto buffered = stream.TryReadBufferedMessage(); buffered.has_value()) {
      co_return std::move(*buffered);
    }

    // If a valid 5-byte header is already buffered and the complete frame
    // cannot fit inside the `8 KiB` read buffer, consume the header and stream
    // the oversized body directly into the destination string (or drain it).
    if (stream.BufferedInputBytes() >= 5u) {
      char msg_type = '\0';
      uint32_t msg_len = 0;
      stream.PeekBufferedHeader(&msg_type, &msg_len);
      const size_t body_len = static_cast<size_t>(msg_len - 4u);
      if (5u + body_len > BufferedAsyncStream::kReadBufferBytes) {
        stream.ConsumeBufferedBytes(5u);
        co_return co_await ReadOversizedMessageBody(stream, msg_type, body_len);
      }
    }

    auto n_res = co_await stream.AppendToReadBuffer();
    if (!n_res.ok()) {
      co_return n_res.status();
    }
    if (n_res.value() == 0) {
      if (!stream.HasBufferedInput()) {
        co_return FrontendMessage{EofMsg{}};
      }
      co_return AsioError("socket read failed", asio::error::eof);
    }
  }
}

asio::awaitable<Status> SendQueryResult(BufferedAsyncStream& stream,
                                        const QueryResult& res,
                                        const TimeZoneSpec* tz) {
  PacketBuffer& buf = stream.write_buf();

  if (!res.columns.empty()) {
    AppendRowDescriptionToBuffer(&buf, res.columns);

    // Pure zero-copy columnar encoding path: emit `DataRow` frames directly
    // from owned `DataChunk`s in bounded slices without boxing `Value`s.
    constexpr size_t kSliceRows = 64;
    for (const DataChunk& chunk : res.chunks) {
      const size_t n = chunk.size();
      for (size_t off = 0; off < n;) {
        const size_t end = std::min(n, off + kSliceRows);
        wire_detail::AppendDataChunkRows(&buf, chunk, off, end, tz);
        off = end;

        if (stream.ShouldFlushOutput()) {
          if (Status st = co_await stream.Flush(); !st.ok()) {
            co_return st;
          }
        }
      }
    }
  }

  wire_detail::AppendCommandComplete(&buf, res.command_tag);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendRawBytes(BufferedAsyncStream& stream,
                                     std::string_view bytes) {
  if (bytes.empty()) {
    co_return Status::Ok();
  }
  AppendRawBytes(stream, bytes);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendParseComplete(BufferedAsyncStream& stream) {
  AppendParseComplete(stream);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendBindComplete(BufferedAsyncStream& stream) {
  AppendBindComplete(stream);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendCloseComplete(BufferedAsyncStream& stream) {
  AppendCloseComplete(stream);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendParameterDescription(
    BufferedAsyncStream& stream, const std::vector<LogicalType>& param_types) {
  if (Status st = AppendParameterDescription(stream, param_types); !st.ok()) {
    co_return st;
  }
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendRowDescription(
    BufferedAsyncStream& stream, const std::vector<ColumnSchema>& columns) {
  AppendRowDescription(stream, columns);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendNoData(BufferedAsyncStream& stream) {
  AppendNoData(stream);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendEmptyQueryResponse(BufferedAsyncStream& stream) {
  AppendEmptyQueryResponse(stream);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendErrorResponse(BufferedAsyncStream& stream,
                                          const Status& err) {
  AppendErrorResponse(stream, err);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendFatalErrorResponse(BufferedAsyncStream& stream,
                                               const Status& err) {
  AppendFatalErrorResponse(stream, err);
  co_return co_await stream.Flush();
}

asio::awaitable<Status> SendReadyForQuery(BufferedAsyncStream& stream,
                                          char txn_status) {
  AppendReadyForQuery(stream, txn_status);
  if (!stream.ShouldFlushOutput()) {
    co_return Status::Ok();
  }
  co_return co_await stream.Flush();
}

}  // namespace wire_async
}  // namespace rocksql
