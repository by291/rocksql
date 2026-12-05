#pragma once

// =============================================================================
// server/wire/pg_wire.hpp — PostgreSQL v3 Wire Protocol Messages & Codec Entry Points
// =============================================================================
//
// Declares strongly-typed per-message structs for every PostgreSQL v3.0
// frontend frame (`FrontendMessage = std::variant<...>`) and stateless big-
// endian protocol encoders/decoders on `PgWire`:
//
//   Startup Phase (un-typed header: [int32 len][int32 code][payload]):
//     - SSLRequest    (len=8, code=80877103) -> replies 'N' (SSL disabled), loops
//     - GSSENCRequest (len=8, code=80877104) -> replies 'N' (GSS disabled), loops
//     - StartupMessage (code=196608 = v3.0)  -> parses NUL-separated key/value
//                                               parameters (`user`, `database`)
//     - Server replies: AuthenticationOk ('R'), ParameterStatus ('S'),
//       BackendKeyData ('K'), ReadyForQuery ('Z', 'I').
//
//   Simple & Extended Query Phase (typed header: [char type][int32 len][body]):
//     - Frontend -> Backend (`FrontendMessage` variant alternatives):
//         'Q' SimpleQueryMsg   'P' ParseMsg      'B' BindMsg
//         'D' DescribeMsg      'E' ExecuteMsg    'C' CloseMsg
//         'H' FlushMsg         'S' SyncMsg       'X' TerminateMsg
//         EOF EofMsg           other UnknownMsg
//     - Backend -> Frontend:
//         '1' ParseComplete       '2' BindComplete       '3' CloseComplete
//         't' ParameterDescription 'T' RowDescription    'n' NoData
//         'D' DataRow             'C' CommandComplete    's' PortalSuspended
//         'I' EmptyQueryResponse  'E' ErrorResponse      'Z' ReadyForQuery
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "common/status.hpp"
#include "server/session.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// Decoded Startup & Typed Frontend Protocol Messages
// -----------------------------------------------------------------------------

// Decoded PostgreSQL v3 StartupMessage payload.
struct StartupPacket {
  uint32_t protocol_version = 0;
  std::string user;
  std::string database;
  std::unordered_map<std::string, std::string> parameters;
};

// Decoded PostgreSQL v3 CancelRequest payload (16-byte standalone frame
// carrying the target backend's PID and BackendKeyData secret key).
struct CancelRequestPacket {
  uint32_t backend_pid = 0;
  uint32_t secret_key = 0;
};

// Startup phase outcome: either a full v3.0 StartupMessage or a CancelRequest.
using StartupOutcome = std::variant<StartupPacket, CancelRequestPacket>;

// Clean EOF detected at a frontend message boundary.
struct EofMsg {};

// `'Q'` Simple Query message carrying raw SQL text (trailing NUL stripped).
struct SimpleQueryMsg {
  std::string query;
};

// `'P'` Extended Query Parse message.
struct ParseMsg {
  std::string stmt_name;
  std::string query;
  std::vector<uint32_t> param_oids;
};

// `'B'` Extended Query Bind message (`std::nullopt` in `param_values` = SQL NULL).
struct BindMsg {
  std::string portal_name;
  std::string stmt_name;
  std::vector<int16_t> param_formats;
  std::vector<std::optional<std::string>> param_values;
  std::vector<int16_t> result_formats;
};

// `'D'` Extended Query Describe message (`target` is `'S'` or `'P'`).
struct DescribeMsg {
  char target = '\0';
  std::string name;
};

// `'E'` Extended Query Execute message (`max_rows == 0` means unlimited).
struct ExecuteMsg {
  std::string portal_name;
  uint32_t max_rows = 0;
};

// `'C'` Extended Query Close message (`target` is `'S'` or `'P'`).
struct CloseMsg {
  char target = '\0';
  std::string name;
};

// `'H'` Extended Query Flush message (empty payload).
struct FlushMsg {};

// `'S'` Extended Query Sync message (empty payload).
struct SyncMsg {};

// `'X'` Client Terminate message.
struct TerminateMsg {};

// Any unsupported frontend message tag (whose payload has already been drained
// cleanly to keep TCP stream framing aligned).
struct UnknownMsg {
  char type = '\0';
};

// Type-safe sum type representing one decoded post-startup frontend message.
using FrontendMessage =
    std::variant<EofMsg, SimpleQueryMsg, ParseMsg, BindMsg, DescribeMsg,
                 ExecuteMsg, CloseMsg, FlushMsg, SyncMsg, TerminateMsg,
                 UnknownMsg>;

// -----------------------------------------------------------------------------
// Stateless PostgreSQL v3 Wire Protocol Codec
// -----------------------------------------------------------------------------

class PgWire {
 public:
  // Protocol magic numbers defined by the PostgreSQL v3 specification.
  static constexpr uint32_t kProtocolV3 = 196608;           // (3 << 16) | 0
  static constexpr uint32_t kCancelRequestCode = 80877102;  // (1234 << 16) | 5678
  static constexpr uint32_t kSslRequestCode = 80877103;     // (1234 << 16) | 5679
  static constexpr uint32_t kGssEncRequestCode = 80877104;  // (1234 << 16) | 5680

  // Defensive packet-size caps preventing OOM on corrupt or hostile frames.
  static constexpr uint32_t kMaxStartupPacketLen = 64u * 1024u;     // 64 KiB
  static constexpr uint32_t kMaxMessageLen = 16u * 1024u * 1024u;   // 16 MiB

  // Reads the connection startup sequence on `fd`. Handles optional
  // `SSLRequest` and `GSSENCRequest` probes by replying `'N'` and looping until
  // either a `StartupMessage` (v3.0) or a 16-byte `CancelRequest` arrives.
  [[nodiscard]] static Result<StartupOutcome> ReadStartupOrCancel(int fd);

  // Legacy startup helper that returns `StartupPacket` and rejects any
  // `CancelRequest` with `SqlState::FEATURE_NOT_SUPPORTED`.
  [[nodiscard]] static Result<StartupPacket> ReadStartup(int fd);

  // Sends the post-startup handshake: `AuthenticationOk` ('R'), standard
  // `ParameterStatus` ('S') entries (`server_version=16.0 (RockSQL)`, UTF8,
  // DateStyle, TimeZone, standard_conforming_strings), `BackendKeyData` ('K'),
  // and `ReadyForQuery` ('Z', 'I'). Uses `secret_key` when non-zero, falling
  // back to `backend_pid ^ 0x524f434bU` for legacy callers omitting it.
  [[nodiscard]] static Status SendStartupOk(int fd, uint32_t backend_pid,
                                            uint32_t secret_key = 0);

  // Reads and decodes the next post-startup frontend frame into its typed
  // `FrontendMessage` variant alternative. Clean EOF at a message boundary
  // yields `EofMsg{}`. Malformed Extended Query payloads consume their full
  // frame length before returning `SqlState::PROTOCOL_VIOLATION` (`08P01`) so
  // stream framing stays aligned; unknown message types drain safely and yield
  // `UnknownMsg{type}`.
  [[nodiscard]] static Result<FrontendMessage> ReadMessage(int fd);

  // Emits Simple Query `RowDescription` ('T') + `DataRow` ('D') frames when
  // `res.columns` is non-empty, followed unconditionally by `CommandComplete`
  // ('C'). When `res.chunks` is non-empty, encodes directly from columnar
  // `DataChunk`s with zero `Value` boxing; `tz` overrides thread-local timezone
  // formatting for `TIMESTAMPTZ`.
  [[nodiscard]] static Status SendQueryResult(int fd, const QueryResult& res,
                                              const TimeZoneSpec* tz = nullptr);

  // Emits Extended Query `Execute` ('E') output: zero or more `DataRow` ('D')
  // frames (NEVER `RowDescription` 'T'), followed by either `EmptyQueryResponse`
  // ('I'), `PortalSuspended` ('s'), or `CommandComplete` ('C').
  [[nodiscard]] static Status SendPortalExecuteResult(
      int fd, const PortalExecuteResult& res);

  // Individual Extended Query & Simple Query backend frame encoders:
  [[nodiscard]] static Status SendParseComplete(int fd);
  [[nodiscard]] static Status SendBindComplete(int fd);
  [[nodiscard]] static Status SendCloseComplete(int fd);
  [[nodiscard]] static Status SendParameterDescription(
      int fd, const std::vector<LogicalType>& param_types);
  [[nodiscard]] static Status SendRowDescription(
      int fd, const std::vector<ColumnSchema>& columns);
  [[nodiscard]] static Status SendNoData(int fd);
  [[nodiscard]] static Status SendDataRow(int fd,
                                          const std::vector<Value>& row);
  [[nodiscard]] static Status SendCommandComplete(int fd, std::string_view tag);
  [[nodiscard]] static Status SendPortalSuspended(int fd);

  // Emits `EmptyQueryResponse` ('I', length 4) when SQL parses to 0 statements.
  [[nodiscard]] static Status SendEmptyQueryResponse(int fd);

  // Emits `ErrorResponse` ('E') carrying severity ('S'/'V' = `"ERROR"`),
  // 5-char PG SQLSTATE ('C'), and human-readable message ('M').
  [[nodiscard]] static Status SendErrorResponse(int fd, const Status& err);

  // Emits `ErrorResponse` ('E') with severity `'S'`/`'V'` set to `"FATAL"`
  // prior to closing the connection (must NOT be followed by `ReadyForQuery`).
  [[nodiscard]] static Status SendFatalErrorResponse(int fd, const Status& err);

  // Emits `ReadyForQuery` ('Z', length 5, txn_status) e.g. 'I' / 'T' / 'E'.
  [[nodiscard]] static Status SendReadyForQuery(int fd, char txn_status = 'I');

  // Suppresses SIGPIPE on BSD/macOS sockets via `SO_NOSIGPIPE` (no-op on Linux,
  // where `WriteAll` passes `MSG_NOSIGNAL` to `send()`).
  [[nodiscard]] static Status DisableSigpipe(int fd);
};

}  // namespace rocksql
