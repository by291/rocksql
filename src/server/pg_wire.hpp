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
//   Simple Query Phase (typed header: [char type][int32 len][payload]):
//     - Frontend -> Backend:
//         'Q' SimpleQuery (NUL-terminated SQL string)
//         'X' Terminate
//     - Backend -> Frontend:
//         'T' RowDescription (column metadata & PG type OIDs)
//         'D' DataRow (text-formatted values; int32 -1 for NULL)
//         'C' CommandComplete (command tag, e.g. "SELECT 2", "INSERT 0 1")
//         'I' EmptyQueryResponse (for empty/semicolon-only SimpleQuery)
//         'E' ErrorResponse ('S', 'V', 'C'=SQLSTATE, 'M'=message)
//         'Z' ReadyForQuery ('I'=idle)
// =============================================================================

#include <cstdint>
#include <string>
#include <unordered_map>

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
  char type = '\0';      // 'Q' SimpleQuery, 'X' Terminate, '\0' EOF, or raw tag
  bool is_eof = false;   // True when peer closed cleanly before next header
  std::string query;     // For 'Q': SQL text with trailing NUL stripped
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

  // Reads the next post-startup frontend frame. Clean EOF at a message boundary
  // yields `FrontendMessage{ .is_eof = true }`. Unsupported message types (e.g.
  // Extended Query `'P'`) have their payload drained safely so stream framing
  // stays synchronized, and are returned with their raw `type` byte.
  [[nodiscard]] static Result<FrontendMessage> ReadMessage(int fd);

  // Emits `RowDescription` ('T') + `DataRow` ('D') frames when `res.columns`
  // is non-empty, followed unconditionally by `CommandComplete` ('C').
  [[nodiscard]] static Status SendQueryResult(int fd, const QueryResult& res);

  // Emits `EmptyQueryResponse` ('I', length 4) when SQL parses to 0 statements.
  [[nodiscard]] static Status SendEmptyQueryResponse(int fd);

  // Emits `ErrorResponse` ('E') carrying severity ('S'/'V'), 5-char PG
  // SQLSTATE ('C'), and human-readable message ('M').
  [[nodiscard]] static Status SendErrorResponse(int fd, const Status& err);

  // Emits `ReadyForQuery` ('Z', length 5, txn_status) e.g. 'I' (idle).
  [[nodiscard]] static Status SendReadyForQuery(int fd, char txn_status = 'I');

  // Suppresses SIGPIPE on BSD/macOS sockets via `SO_NOSIGPIPE` (no-op on Linux,
  // where `WriteAll` passes `MSG_NOSIGNAL` to `send()`).
  [[nodiscard]] static Status DisableSigpipe(int fd);
};

}  // namespace rocksql
