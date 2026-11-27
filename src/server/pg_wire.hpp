#pragma once

// =============================================================================
// server/pg_wire.hpp — PostgreSQL v3 Wire Protocol Framing & Packet Codec
// =============================================================================
//
// Implements stateless big-endian (network byte order) packet encoding and
// decoding for the PostgreSQL v3.0 frontend/backend protocol:
//
//   Startup Phase (un-typed header: [int32 len][int32 code][payload]):
//     - SSLRequest    (len=8, code=80877103) -> replies 'N' (SSL disabled), loops
//     - GSSENCRequest (len=8, code=80877104) -> replies 'N' (GSS disabled), loops
//     - StartupMessage (code=196608 = v3.0)  -> parses NUL-separated key/value
//                                               parameters (`user`, `database`)
//     - Server replies: AuthenticationOk ('R'), ParameterStatus ('S'),
//       BackendKeyData ('K'), ReadyForQuery ('Z', 'I').
//
//   Simple & Extended Query Phase (typed header: [char type][int32 len][payload]):
//     - Frontend -> Backend:
//         'Q' SimpleQuery (NUL-terminated SQL string)
//         'P' Parse       (stmt_name\0, query\0, int16 count, int32 oids[])
//         'B' Bind        (portal\0, stmt\0, fmts[], params[], res_fmts[])
//         'D' Describe    ('S'|'P', name\0)
//         'E' Execute     (portal\0, int32 max_rows)
//         'C' Close       ('S'|'P', name\0)
//         'H' Flush       (empty)
//         'S' Sync        (empty)
//         'X' Terminate   (empty)
//     - Backend -> Frontend:
//         '1' ParseComplete       (len 4)
//         '2' BindComplete        (len 4)
//         '3' CloseComplete       (len 4)
//         't' ParameterDescription (int16 count, int32 oids[])
//         'T' RowDescription      (column metadata & PG type OIDs)
//         'n' NoData              (len 4)
//         'D' DataRow             (text-formatted values; int32 -1 for NULL)
//         'C' CommandComplete     (command tag, e.g. "SELECT 2", "INSERT 0 1")
//         's' PortalSuspended     (len 4)
//         'I' EmptyQueryResponse  (len 4)
//         'E' ErrorResponse       ('S', 'V', 'C'=SQLSTATE, 'M'=message)
//         'Z' ReadyForQuery       ('I'=idle, 'T'=in txn, 'E'=failed txn)
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/status.hpp"
#include "server/session.hpp"

namespace rocksql {

// Decoded PostgreSQL v3 StartupMessage payload.
struct StartupPacket {
  uint32_t protocol_version = 0;
  std::string user;
  std::string database;
  std::unordered_map<std::string, std::string> parameters;
};

// Decoded post-startup frontend message (or clean EOF on socket close).
struct FrontendMessage {
  char type = '\0';     // 'Q', 'P', 'B', 'D', 'E', 'C', 'H', 'S', 'X', or '\0'
  bool is_eof = false;  // True when peer closed cleanly before next header
  std::string query;    // For 'Q' and 'P': SQL text

  // Extended Query decoded fields:
  std::string stmt_name;                                // 'P', 'B'
  std::vector<uint32_t> param_oids;                     // 'P'
  std::string portal_name;                              // 'B', 'E'
  std::vector<int16_t> param_formats;                   // 'B'
  std::vector<std::optional<std::string>> param_values; // 'B' (nullopt = -1)
  std::vector<int16_t> result_formats;                  // 'B'
  char describe_target = '\0';                          // 'D' ('S' | 'P')
  char close_target = '\0';                             // 'C' ('S' | 'P')
  std::string target_name;                              // 'D', 'C'
  uint32_t max_rows = 0;                                // 'E' (0 = unlimited)
};

class PgWire {
 public:
  // Protocol magic numbers defined by the PostgreSQL v3 specification.
  static constexpr uint32_t kProtocolV3 = 196608;         // (3 << 16) | 0
  static constexpr uint32_t kCancelRequestCode = 80877102;  // (1234 << 16) | 5678
  static constexpr uint32_t kSslRequestCode = 80877103;     // (1234 << 16) | 5679
  static constexpr uint32_t kGssEncRequestCode = 80877104;  // (1234 << 16) | 5680

  // Defensive packet-size caps preventing OOM on corrupt or hostile frames.
  static constexpr uint32_t kMaxStartupPacketLen = 64u * 1024u;         // 64 KiB
  static constexpr uint32_t kMaxMessageLen = 16u * 1024u * 1024u;       // 16 MiB

  // Reads the connection startup sequence on `fd`. Handles optional
  // `SSLRequest` and `GSSENCRequest` probes by replying `'N'` and looping until
  // the `StartupMessage` (v3.0) arrives.
  [[nodiscard]] static Result<StartupPacket> ReadStartup(int fd);

  // Sends the post-startup handshake: `AuthenticationOk` ('R'), standard
  // `ParameterStatus` ('S') entries (`server_version=16.0 (RockSQL)`, UTF8,
  // DateStyle, TimeZone, standard_conforming_strings), `BackendKeyData` ('K'),
  // and `ReadyForQuery` ('Z', 'I').
  [[nodiscard]] static Status SendStartupOk(int fd, uint32_t backend_pid);

  // Reads and decodes the next post-startup frontend frame. Clean EOF at a
  // message boundary yields `FrontendMessage{ .is_eof = true }`.
  // Malformed Extended Query payloads consume their full frame length before
  // returning `SqlState::PROTOCOL_VIOLATION` (`08P01`) so stream framing stays
  // aligned; unknown message types drain safely and return their raw `type`.
  [[nodiscard]] static Result<FrontendMessage> ReadMessage(int fd);

  // Emits Simple Query `RowDescription` ('T') + `DataRow` ('D') frames when
  // `res.columns` is non-empty, followed unconditionally by `CommandComplete`
  // ('C').
  [[nodiscard]] static Status SendQueryResult(int fd, const QueryResult& res);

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

  // Emits `ErrorResponse` ('E') carrying severity ('S'/'V'), 5-char PG
  // SQLSTATE ('C'), and human-readable message ('M').
  [[nodiscard]] static Status SendErrorResponse(int fd, const Status& err);

  // Emits `ReadyForQuery` ('Z', length 5, txn_status) e.g. 'I' / 'T' / 'E'.
  [[nodiscard]] static Status SendReadyForQuery(int fd, char txn_status = 'I');

  // Suppresses SIGPIPE on BSD/macOS sockets via `SO_NOSIGPIPE` (no-op on Linux,
  // where `WriteAll` passes `MSG_NOSIGNAL` to `send()`).
  [[nodiscard]] static Status DisableSigpipe(int fd);
};

}  // namespace rocksql
