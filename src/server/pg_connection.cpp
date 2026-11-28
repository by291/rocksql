// =============================================================================
// server/pg_connection.cpp — Per-Connection PostgreSQL v3 Protocol Handler
// =============================================================================
//
// Implements `PgConnection::Serve` and the per-message `std::visit` handlers
// declared in `server/pg_connection.hpp`.
// =============================================================================

#include "server/pg_connection.hpp"

#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

// Formats a frontend message type byte safely for wire error responses.
// Printable ASCII characters render as `'X'`, whereas control bytes (including
// `'\0'`) are hex-escaped as `0xNN` so a NUL byte can never corrupt the
// NUL-terminated fields inside an `ErrorResponse` ('E') frame.
std::string FormatWireMessageType(char msg_type) {
  const unsigned char byte = static_cast<unsigned char>(msg_type);
  if (byte >= 0x20 && byte <= 0x7e) {
    return std::string("'") + static_cast<char>(byte) + "'";
  }

  static constexpr char kHexDigits[] = "0123456789abcdef";
  std::string out = "0x";
  out.push_back(kHexDigits[(byte >> 4) & 0x0f]);
  out.push_back(kHexDigits[byte & 0x0f]);
  return out;
}

}  // namespace

PgConnection::PgConnection(int client_fd,
                           std::unique_ptr<Session> session) noexcept
    : client_fd_(client_fd), session_(std::move(session)) {}

void PgConnection::Serve(int client_fd, uint32_t backend_pid, Database* db,
                         const std::atomic<bool>& stop_requested) {
  if (db == nullptr) {
    return;
  }

  // 1. Startup handshake (SSLRequest/GSSENCRequest negotiation + StartupMessage).
  auto startup_res = PgWire::ReadStartup(client_fd);
  if (!startup_res.ok()) {
    if (startup_res.status().sql_state() == SqlState::FEATURE_NOT_SUPPORTED) {
      (void)PgWire::SendErrorResponse(client_fd, startup_res.status());
    }
    return;
  }

  if (!PgWire::SendStartupOk(client_fd, backend_pid).ok()) {
    return;
  }

  // 2. Per-connection SQL session loop until 'X' (Terminate), EOF, or Stop().
  PgConnection conn(client_fd, db->CreateSession());

  while (!stop_requested.load(std::memory_order_acquire)) {
    auto msg_res = PgWire::ReadMessage(client_fd);
    if (!msg_res.ok()) {
      if (msg_res.status().sql_state() == SqlState::PROTOCOL_VIOLATION) {
        conn.session_->OnProtocolError();
        if (!conn.in_extended_error_) {
          if (!conn.EmitExtendedError(msg_res.status())) {
            break;
          }
        }
        continue;
      }
      break;
    }

    if (!conn.DispatchMessage(msg_res.value())) {
      break;
    }
  }
}

bool PgConnection::EmitExtendedError(const Status& err) {
  in_extended_error_ = true;
  return PgWire::SendErrorResponse(client_fd_, err).ok();
}

bool PgConnection::DispatchMessage(const FrontendMessage& msg) {
  // Always exit cleanly on EOF or Terminate, even in Extended Query error mode.
  if (std::holds_alternative<EofMsg>(msg) ||
      std::holds_alternative<TerminateMsg>(msg)) {
    return false;
  }

  // PostgreSQL v3 pipelined Extended Query recovery: after any error in
  // Parse/Bind/Describe/Execute/Close (or 08P01 decode failure), discard all
  // subsequent Extended Query frames until Sync ('S') arrives and emits
  // ReadyForQuery ('Z') — or a Simple Query ('Q') resets the cycle.
  if (in_extended_error_) {
    if (std::holds_alternative<SyncMsg>(msg)) {
      in_extended_error_ = false;
      return Handle(std::get<SyncMsg>(msg));
    }
    if (!std::holds_alternative<SimpleQueryMsg>(msg)) {
      return true;
    }
    in_extended_error_ = false;
  }

  return std::visit([this](const auto& m) { return Handle(m); }, msg);
}

// -----------------------------------------------------------------------------
// Per-Message Handlers
// -----------------------------------------------------------------------------

bool PgConnection::Handle(const EofMsg& /*msg*/) { return false; }

bool PgConnection::Handle(const TerminateMsg& /*msg*/) { return false; }

bool PgConnection::Handle(const ParseMsg& msg) {
  Status st = session_->Parse(msg.stmt_name, msg.query, msg.param_oids);
  if (!st.ok()) {
    return EmitExtendedError(st);
  }
  return PgWire::SendParseComplete(client_fd_).ok();
}

bool PgConnection::Handle(const BindMsg& msg) {
  Status st = session_->Bind(msg.portal_name, msg.stmt_name, msg.param_formats,
                             msg.param_values, msg.result_formats);
  if (!st.ok()) {
    return EmitExtendedError(st);
  }
  return PgWire::SendBindComplete(client_fd_).ok();
}

bool PgConnection::Handle(const DescribeMsg& msg) {
  auto desc_res = (msg.target == 'S') ? session_->DescribeStatement(msg.name)
                                      : session_->DescribePortal(msg.name);
  if (!desc_res.ok()) {
    return EmitExtendedError(desc_res.status());
  }

  const StatementDescription& desc = desc_res.value();
  if (msg.target == 'S' &&
      !PgWire::SendParameterDescription(client_fd_, desc.param_types).ok()) {
    return false;
  }

  const Status row_st =
      desc.returns_rows ? PgWire::SendRowDescription(client_fd_, desc.columns)
                        : PgWire::SendNoData(client_fd_);
  return row_st.ok();
}

bool PgConnection::Handle(const ExecuteMsg& msg) {
  auto exec_res = session_->ExecutePortal(msg.portal_name, msg.max_rows);
  if (!exec_res.ok()) {
    return EmitExtendedError(exec_res.status());
  }
  return PgWire::SendPortalExecuteResult(client_fd_, exec_res.value()).ok();
}

bool PgConnection::Handle(const CloseMsg& msg) {
  Status st = (msg.target == 'S') ? session_->CloseStatement(msg.name)
                                  : session_->ClosePortal(msg.name);
  if (!st.ok()) {
    return EmitExtendedError(st);
  }
  return PgWire::SendCloseComplete(client_fd_).ok();
}

bool PgConnection::Handle(const FlushMsg& /*msg*/) {
  // All prior responses are already flushed eagerly to `client_fd_`.
  return true;
}

bool PgConnection::Handle(const SyncMsg& /*msg*/) {
  session_->Sync();
  return PgWire::SendReadyForQuery(client_fd_, session_->TransactionStatusChar())
      .ok();
}

bool PgConnection::Handle(const SimpleQueryMsg& msg) {
  auto exec_res = session_->Execute(msg.query);
  if (!exec_res.ok()) {
    // Keep the TCP session open after SQL errors so subsequent queries work
    // (including `ROLLBACK` / `COMMIT` when `ReadyForQuery` is `'E'`).
    return PgWire::SendErrorResponse(client_fd_, exec_res.status()).ok() &&
           PgWire::SendReadyForQuery(client_fd_,
                                     session_->TransactionStatusChar())
               .ok();
  }

  const std::vector<QueryResult>& results = exec_res.value();
  if (results.empty()) {
    return PgWire::SendEmptyQueryResponse(client_fd_).ok() &&
           PgWire::SendReadyForQuery(client_fd_,
                                     session_->TransactionStatusChar())
               .ok();
  }

  for (const QueryResult& res : results) {
    if (!PgWire::SendQueryResult(client_fd_, res).ok()) {
      return false;
    }
  }

  return PgWire::SendReadyForQuery(client_fd_, session_->TransactionStatusChar())
      .ok();
}

bool PgConnection::Handle(const UnknownMsg& msg) {
  const Status unsupported =
      Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                    "unsupported PostgreSQL frontend message type " +
                        FormatWireMessageType(msg.type));
  return PgWire::SendErrorResponse(client_fd_, unsupported).ok() &&
         PgWire::SendReadyForQuery(client_fd_,
                                   session_->TransactionStatusChar())
             .ok();
}

}  // namespace rocksql
