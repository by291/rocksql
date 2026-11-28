#pragma once

// =============================================================================
// server/pg_connection.hpp — Per-Connection PostgreSQL v3 Protocol Handler
// =============================================================================
//
// Encapsulates the full startup handshake and Simple/Extended Query message
// loop for a single connected PostgreSQL client, cleanly separated from
// `PgServer`'s TCP listening and worker-thread lifecycle management.
//
// Each `FrontendMessage` variant alternative is dispatched via `std::visit` to
// a dedicated, single-responsibility `Handle(...)` method while maintaining
// PostgreSQL v3 pipelined Extended Query error-recovery state (`Sync` skip).
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "server/pg_wire.hpp"

namespace rocksql {

class Database;
class Session;

class PgConnection {
 public:
  // Runs the full PostgreSQL v3 startup handshake and message loop on
  // `client_fd` until `'X'` (Terminate), clean EOF, I/O failure, or
  // `stop_requested` becomes true. Never closes `client_fd` (caller owns fd).
  static void Serve(int client_fd, uint32_t backend_pid,
                    std::string_view peer_addr, Database* db,
                    const std::atomic<bool>& stop_requested);

 private:
  PgConnection(int client_fd, uint32_t conn_id, std::string peer_addr,
               std::unique_ptr<Session> session) noexcept;

  // Emits one `ErrorResponse` ('E') and enters Extended Query skip-until-Sync
  // mode; returns false iff writing to the client socket fails.
  [[nodiscard]] bool EmitExtendedError(const Status& err);

  // Returns false iff the connection loop should terminate (EOF, `'X'`, or
  // fatal socket write error).
  [[nodiscard]] bool DispatchMessage(const FrontendMessage& msg);

  // Per-message handlers invoked via `std::visit`:
  [[nodiscard]] bool Handle(const EofMsg& msg);
  [[nodiscard]] bool Handle(const TerminateMsg& msg);
  [[nodiscard]] bool Handle(const SimpleQueryMsg& msg);
  [[nodiscard]] bool Handle(const ParseMsg& msg);
  [[nodiscard]] bool Handle(const BindMsg& msg);
  [[nodiscard]] bool Handle(const DescribeMsg& msg);
  [[nodiscard]] bool Handle(const ExecuteMsg& msg);
  [[nodiscard]] bool Handle(const CloseMsg& msg);
  [[nodiscard]] bool Handle(const FlushMsg& msg);
  [[nodiscard]] bool Handle(const SyncMsg& msg);
  [[nodiscard]] bool Handle(const UnknownMsg& msg);

  int client_fd_ = -1;
  uint32_t conn_id_ = 0;
  std::string peer_addr_;
  std::unique_ptr<Session> session_;
  bool in_extended_error_ = false;
  std::string_view disconnect_reason_ = "io_error";
};

}  // namespace rocksql
