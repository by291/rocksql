#pragma once

// =============================================================================
// server/copy/session_copy_coordinator.hpp — Per-Session COPY Lifecycle Owner
// =============================================================================
//
// Owns a `Session`'s active wire `COPY ... FROM STDIN` / `COPY ... TO STDOUT`
// state and coordinates both server-side sandboxed file `COPY` and streaming
// PostgreSQL v3 wire `COPY` sub-protocols:
//   - File COPY (`ExecuteFileCopy`): deduplicates `COPY ... FROM/TO '<file>'`
//     execution across `IDLE` auto-commit and `IN_TXN` explicit transactions.
//   - Wire COPY (`StartWireCopy`, `FeedCopyInChunk`, `FinishCopyIn`,
//     `AbortCopyIn`, `PullCopyOutChunk`, `AbortCopyOut`, `AbortActiveCopy`):
//     tracks active `CopyInSession` / `CopyOutSession`, statement timing,
//     Simple vs. Extended protocol origin, and portal completion metadata.
//
// Compile-Firewall Invariant:
//   Depends ONLY on `copy_executor.hpp` (PIMPL) and forward-declared `Session`
//   / `ast::CopyStmt` — ZERO `txn/txn.hpp` or `server/session_internal.hpp`
//   includes.
// =============================================================================

#include <chrono>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/status.hpp"
#include "server/copy/copy_executor.hpp"

namespace rocksql {

struct QueryResult;
class Session;

namespace ast {
struct CopyStmt;
}  // namespace ast

namespace copy {

class SessionCopyCoordinator {
 public:
  SessionCopyCoordinator() noexcept = default;
  ~SessionCopyCoordinator() noexcept = default;

  SessionCopyCoordinator(const SessionCopyCoordinator&) = delete;
  SessionCopyCoordinator& operator=(const SessionCopyCoordinator&) = delete;
  SessionCopyCoordinator(SessionCopyCoordinator&&) = delete;
  SessionCopyCoordinator& operator=(SessionCopyCoordinator&&) = delete;

  // Returns true iff a wire `COPY IN` or `COPY OUT` stream is currently open.
  [[nodiscard]] bool HasActiveCopy() const noexcept {
    return active_copy_in_ != nullptr || active_copy_out_ != nullptr;
  }

  // Returns true iff an active wire COPY originated from `SimpleQueryStream`.
  [[nodiscard]] bool HasActiveSimpleCopy() const noexcept {
    return HasActiveCopy() && active_copy_from_simple_stream_;
  }

  // Returns true iff an active wire COPY is bound to Extended `portal_name`.
  [[nodiscard]] bool HasActivePortalCopy(
      std::string_view portal_name) const noexcept {
    return HasActiveCopy() && !active_copy_from_simple_stream_ &&
           active_copy_portal_name_ == portal_name;
  }

  // Executes a server-side sandboxed file `COPY ... FROM/TO '<file>'`
  // statement to completion (rejecting `STDIN`/`STDOUT` with `0A000`).
  [[nodiscard]] Result<QueryResult> ExecuteFileCopy(Session* session,
                                                    const ast::CopyStmt& stmt);

  // Opens a streaming wire `COPY ... FROM STDIN` or `COPY ... TO STDOUT`
  // session for either Simple Query (`from_simple_stream == true`) or Extended
  // Query (`from_simple_stream == false`, recording `portal_name`).
  [[nodiscard]] Result<CopyStartInfo> StartWireCopy(
      Session* session, const ast::CopyStmt& stmt, std::string_view sql,
      bool from_simple_stream, std::string_view portal_name,
      std::chrono::steady_clock::time_point started_at);

  // Validates and starts a wire `COPY` bound to an Extended Query portal.
  [[nodiscard]] Result<CopyStartInfo> StartPortalCopy(
      Session* session, const std::string& portal_name);

  // Feeds one incoming PostgreSQL v3 `CopyData` ('d') chunk into the active
  // `COPY IN` session.
  [[nodiscard]] Status FeedCopyInChunk(Session* session,
                                       std::string_view bytes);

  // Finalizes the active `COPY IN` stream, commits the statement/transaction,
  // updates Extended portal completion state, logs completion, and returns
  // `QueryResult{"COPY N"}`.
  [[nodiscard]] Result<QueryResult> FinishCopyIn(Session* session);

  // Aborts any active `COPY IN` session and tears down its lifecycle state.
  void AbortCopyIn(Session* session, bool fail_in_txn,
                   std::string_view reason = "copy_abort") noexcept;

  // Pulls the next bounded outbound `CopyData` ('d') payload chunk from the
  // active `COPY OUT` session. Returns `true` upon completion and sets
  // `*out_command_tag` to `"COPY N"`.
  [[nodiscard]] Result<bool> PullCopyOutChunk(Session* session,
                                              std::string* out_bytes,
                                              std::string* out_command_tag);

  // Aborts any active `COPY OUT` session and tears down its lifecycle state.
  void AbortCopyOut(Session* session, bool fail_in_txn) noexcept;

  // Aborts whichever wire COPY session (`COPY IN` or `COPY OUT`) is currently
  // active. Safe and idempotent; called during `~Session()` and explicit
  // transaction rollback strictly BEFORE destroying any `Transaction`.
  void AbortActiveCopy(Session* session, bool fail_in_txn) noexcept;

 private:
  void ClearMetadata() noexcept;

  std::unique_ptr<CopyInSession> active_copy_in_;
  std::unique_ptr<CopyOutSession> active_copy_out_;
  bool active_copy_from_simple_stream_ = false;
  std::string active_copy_sql_;
  std::string active_copy_portal_name_;
  std::chrono::steady_clock::time_point active_copy_started_at_{};
};

}  // namespace copy
}  // namespace rocksql
