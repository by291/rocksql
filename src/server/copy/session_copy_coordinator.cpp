// =============================================================================
// server/copy/session_copy_coordinator.cpp — Per-Session COPY Lifecycle Owner
// =============================================================================
//
// Implements `copy::SessionCopyCoordinator`, keeping all wire/file `COPY`
// session state, timing, error logging, and portal completion hooks cleanly
// isolated from `Session` without including `txn/txn.hpp` or
// `server/session_internal.hpp`.
// =============================================================================

#include "server/copy/session_copy_coordinator.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "common/obs/logging.hpp"
#include "parser/ast.hpp"
#include "server/session.hpp"

namespace rocksql::copy {

void SessionCopyCoordinator::ClearMetadata() noexcept {
  active_copy_from_simple_stream_ = false;
  active_copy_sql_.clear();
  active_copy_portal_name_.clear();
}

Result<QueryResult> SessionCopyCoordinator::ExecuteFileCopy(
    Session* session, const ast::CopyStmt& stmt) {
  if (stmt.is_from) {
    auto open_res =
        CopyInSession::Open(session, stmt, /*allow_wire_stdin=*/false);
    if (!open_res.ok()) {
      return open_res.status();
    }
    return open_res.value()->ExecuteFromFile();
  }

  auto open_res =
      CopyOutSession::Open(session, stmt, /*allow_wire_stdout=*/false);
  if (!open_res.ok()) {
    return open_res.status();
  }
  return open_res.value()->ExecuteToFile();
}

Result<CopyStartInfo> SessionCopyCoordinator::StartWireCopy(
    Session* session, const ast::CopyStmt& stmt, std::string_view sql,
    bool from_simple_stream, std::string_view portal_name,
    std::chrono::steady_clock::time_point started_at) {
  CopyStartInfo info;
  if (stmt.is_from) {
    auto open_res =
        CopyInSession::Open(session, stmt, /*allow_wire_stdin=*/true);
    if (!open_res.ok()) {
      return open_res.status();
    }
    info = open_res.value()->StartInfo();
    active_copy_in_ = std::move(open_res).value();
  } else {
    auto open_res =
        CopyOutSession::Open(session, stmt, /*allow_wire_stdout=*/true);
    if (!open_res.ok()) {
      return open_res.status();
    }
    info = open_res.value()->StartInfo();
    active_copy_out_ = std::move(open_res).value();
  }

  active_copy_from_simple_stream_ = from_simple_stream;
  active_copy_sql_.assign(sql);
  active_copy_portal_name_.assign(portal_name);
  active_copy_started_at_ = started_at;
  return info;
}

Result<CopyStartInfo> SessionCopyCoordinator::StartPortalCopy(
    Session* session, const std::string& portal_name) {
  session->active_query_id_ = NextQueryId();
  ScopedLogContext log_ctx_guard(
      session->MakeLogContext(session->active_query_id_));

  const uint64_t current_txn_id = session->active_txn_id();
  auto fail_early = [&](std::string_view sql_ctx, Status err) -> Status {
    session->OnNonQueryProtocolStepEnd();
    session->LogQueryError("extended", sql_ctx, current_txn_id, err, 0.0);
    return err;
  };

  if (Status alive_st = session->CheckSessionAliveAndIdleTimeout();
      !alive_st.ok()) {
    session->LogQueryError("extended", portal_name, current_txn_id, alive_st,
                           0.0);
    return alive_st;
  }

  auto* portal = session->extended_reg_.FindPortal(portal_name);
  if (portal == nullptr) {
    return fail_early(portal_name,
                      session->FailInTxn(Status::Errorf(
                          SqlState::INVALID_CURSOR_NAME,
                          "portal \"{}\" does not exist", portal_name)));
  }

  const std::string_view portal_sql = portal->meta != nullptr
                                          ? std::string_view{portal->meta->sql}
                                          : std::string_view{};
  if (session->txn_state() == Session::TxnState::FAILED_TXN) {
    return fail_early(
        portal_sql,
        Status::Error(SqlState::IN_FAILED_SQL_TRANSACTION,
                      "current transaction is aborted, commands ignored until "
                      "end of transaction block"));
  }

  if (portal->is_empty || portal->parsed_ast == nullptr ||
      portal->parsed_ast->kind != ast::StmtKind::COPY) {
    return fail_early(portal_sql, session->FailInTxn(Status::Error(
                                      SqlState::PROTOCOL_VIOLATION,
                                      "portal is not a COPY statement")));
  }

  const auto& copy_stmt =
      static_cast<const ast::CopyStmt&>(*portal->parsed_ast);
  const std::shared_ptr<const ExtendedQueryRegistry::PreparedStatementMeta>
      portal_meta = portal->meta;
  const std::string& sql = portal_meta->sql;
  const auto started_at = std::chrono::steady_clock::now();

  session->extended_reg_.ArmPortalExecActivity(sql);

  auto start_res =
      StartWireCopy(session, copy_stmt, sql,
                    /*from_simple_stream=*/false, portal_name, started_at);
  if (!start_res.ok()) {
    session->extended_reg_.MarkPortalCopyFailed(portal_name,
                                                start_res.status());
    session->extended_reg_.DisarmPortalExecActivityIfArmed();
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started_at)
                          .count();
    session->LogQueryError("extended", sql, session->last_txn_id_,
                           start_res.status(), ms);
    return start_res.status();
  }

  portal->executed = true;
  return start_res;
}

Status SessionCopyCoordinator::FeedCopyInChunk(Session* session,
                                               std::string_view bytes) {
  if (active_copy_in_ == nullptr) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "no active COPY FROM STDIN session");
  }

  Status st = active_copy_in_->FeedChunk(bytes);
  if (!st.ok()) {
    if (!active_copy_from_simple_stream_) {
      session->extended_reg_.MarkPortalCopyFailed(active_copy_portal_name_, st);
    }
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - active_copy_started_at_)
            .count();
    const std::string_view proto =
        active_copy_from_simple_stream_ ? "simple" : "extended";
    session->LogQueryError(proto, active_copy_sql_, session->last_txn_id_, st,
                           elapsed_ms);
  }
  return st;
}

Result<QueryResult> SessionCopyCoordinator::FinishCopyIn(Session* session) {
  if (active_copy_in_ == nullptr) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "no active COPY FROM STDIN session");
  }

  std::unique_ptr<CopyInSession> copy_in = std::move(active_copy_in_);
  auto res = copy_in->Finish();
  copy_in.reset();

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - active_copy_started_at_)
          .count();
  const bool from_simple = active_copy_from_simple_stream_;
  const std::string_view proto = from_simple ? "simple" : "extended";
  const std::string sql = std::move(active_copy_sql_);
  const std::string portal_name = std::move(active_copy_portal_name_);
  ClearMetadata();

  if (!res.ok()) {
    if (res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
      session->AbortForTermination();
    } else if (!from_simple) {
      session->extended_reg_.MarkPortalCopyFailed(portal_name, res.status());
    }
    session->LogQueryError(proto, sql, session->last_txn_id_, res.status(),
                           elapsed_ms);
    session->FinalizeActiveCopyLifecycle(from_simple,
                                         /*reset_simple_stream=*/true);
    return res.status();
  }

  if (!from_simple) {
    session->extended_reg_.MarkPortalCopyCompleted(portal_name,
                                                   res.value().command_tag);
  }

  if (session->ShouldLogQueryComplete(elapsed_ms)) {
    session->LogQueryComplete(proto, sql, session->last_txn_id_,
                              res.value().command_tag,
                              res.value().rows_affected, elapsed_ms);
  }
  session->FinalizeActiveCopyLifecycle(from_simple,
                                       /*reset_simple_stream=*/false);
  return res;
}

void SessionCopyCoordinator::AbortCopyIn(Session* session, bool fail_in_txn,
                                         std::string_view reason) noexcept {
  if (active_copy_in_ == nullptr) {
    return;
  }

  std::unique_ptr<CopyInSession> copy_in = std::move(active_copy_in_);
  const bool from_simple = active_copy_from_simple_stream_;
  const std::string portal_name = std::move(active_copy_portal_name_);
  ClearMetadata();

  copy_in->Abort(fail_in_txn, reason);
  copy_in.reset();
  if (!from_simple) {
    session->extended_reg_.MarkPortalCopyFailed(
        portal_name, Status::Errorf(SqlState::QUERY_CANCELED,
                                    "COPY from stdin failed: {}", reason));
  }
  session->FinalizeActiveCopyLifecycle(from_simple,
                                       /*reset_simple_stream=*/true);
}

Result<bool> SessionCopyCoordinator::PullCopyOutChunk(
    Session* session, std::string* out_bytes, std::string* out_command_tag) {
  if (active_copy_out_ == nullptr) {
    return Status::Error(SqlState::PROTOCOL_VIOLATION,
                         "no active COPY TO STDOUT session");
  }

  auto res = active_copy_out_->PullNextChunk(out_bytes, out_command_tag);
  if (!res.ok()) {
    active_copy_out_.reset();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - active_copy_started_at_)
            .count();
    const bool from_simple = active_copy_from_simple_stream_;
    const std::string_view proto = from_simple ? "simple" : "extended";
    const std::string sql = std::move(active_copy_sql_);
    const std::string portal_name = std::move(active_copy_portal_name_);
    ClearMetadata();

    if (res.status().sql_state() == SqlState::ADMIN_SHUTDOWN) {
      session->AbortForTermination();
    } else if (!from_simple) {
      session->extended_reg_.MarkPortalCopyFailed(portal_name, res.status());
    }
    session->LogQueryError(proto, sql, session->last_txn_id_, res.status(),
                           elapsed_ms);
    session->FinalizeActiveCopyLifecycle(from_simple,
                                         /*reset_simple_stream=*/true);
    return res.status();
  }

  if (res.value()) {
    active_copy_out_.reset();
    const std::string tag =
        (out_command_tag != nullptr) ? *out_command_tag : std::string("COPY 0");
    const bool from_simple = active_copy_from_simple_stream_;
    const std::string_view proto = from_simple ? "simple" : "extended";
    const std::string sql = std::move(active_copy_sql_);
    const std::string portal_name = std::move(active_copy_portal_name_);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - active_copy_started_at_)
            .count();
    ClearMetadata();

    if (!from_simple) {
      session->extended_reg_.MarkPortalCopyCompleted(portal_name, tag);
    }
    if (session->ShouldLogQueryComplete(elapsed_ms)) {
      session->LogQueryComplete(proto, sql, session->last_txn_id_, tag,
                                /*rows=*/0, elapsed_ms);
    }
    session->FinalizeActiveCopyLifecycle(from_simple,
                                         /*reset_simple_stream=*/false);
  }
  return res;
}

void SessionCopyCoordinator::AbortCopyOut(Session* session,
                                          bool fail_in_txn) noexcept {
  if (active_copy_out_ == nullptr) {
    return;
  }

  std::unique_ptr<CopyOutSession> copy_out = std::move(active_copy_out_);
  const bool from_simple = active_copy_from_simple_stream_;
  const std::string portal_name = std::move(active_copy_portal_name_);
  ClearMetadata();

  copy_out->Abort(fail_in_txn);
  copy_out.reset();
  if (!from_simple) {
    session->extended_reg_.MarkPortalCopyFailed(
        portal_name,
        Status::Error(SqlState::QUERY_CANCELED, "COPY to stdout aborted"));
  }
  session->FinalizeActiveCopyLifecycle(from_simple,
                                       /*reset_simple_stream=*/true);
}

void SessionCopyCoordinator::AbortActiveCopy(Session* session,
                                             bool fail_in_txn) noexcept {
  AbortCopyIn(session, fail_in_txn, "session_abort");
  AbortCopyOut(session, fail_in_txn);
}

}  // namespace rocksql::copy
