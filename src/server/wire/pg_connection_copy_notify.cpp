// =============================================================================
// server/wire/pg_connection_copy_notify.cpp — Wire COPY Loops & Async NOTIFY
// =============================================================================
//
// Implements `PgConnection`'s PostgreSQL v3 streaming `COPY IN` / `COPY OUT`
// sub-protocol loops, stray COPY frame rejections, and async `LISTEN / NOTIFY`
// ('A') delivery helpers:
//   - `AppendPendingNotificationsIfIdle`, `AppendNotificationsAndReadyForQuery`,
//     `SendNotificationsAndReadyForQuery`, `FlushPendingNotificationsIfIdle`
//     (enforcing delivery strictly when `IDLE` and strictly BEFORE `'Z'`).
//   - `RunCopyInLoop` ('G' -> 'd'* -> 'c'/'f' -> 'C'/'E'), `RunCopyOutLoop`
//     ('H' -> 'd'* [<= 64 KiB chunks] -> 'c' -> 'C'), and
//     `Handle(CopyDataMsg/CopyDoneMsg/CopyFailMsg)`.
// =============================================================================

#include "server/wire/pg_connection.hpp"
#include "server/wire/pg_connection_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "common/obs/session_activity.hpp"
#include "server/session.hpp"

namespace rocksql {

using wire_conn_detail::RunControlCleanupOnScheduler;
using wire_conn_detail::RunOnScheduler;

// -----------------------------------------------------------------------------
// Async `LISTEN / NOTIFY` Wire Delivery Helpers
// -----------------------------------------------------------------------------

void PgConnection::AppendPendingNotificationsIfIdle() {
  if (!session_ || session_->txn_state() != Session::TxnState::IDLE ||
      !session_->HasPendingNotifications()) {
    return;
  }
  const auto notifications = session_->DrainPendingNotifications();
  for (const auto& notif : notifications) {
    wire_async::AppendNotificationResponse(*stream_, notif.sender_pid,
                                           notif.channel, notif.payload);
  }
}

void PgConnection::AppendNotificationsAndReadyForQuery(char txn_status) {
  // PostgreSQL wire contract: deliver queued `NotificationResponse` ('A')
  // frames strictly when idle (`'I'`) and strictly BEFORE `ReadyForQuery` ('Z').
  if (txn_status == 'I') {
    AppendPendingNotificationsIfIdle();
  }
  wire_async::AppendReadyForQuery(*stream_, txn_status);
}

asio::awaitable<bool> PgConnection::SendNotificationsAndReadyForQuery(
    char txn_status) {
  AppendNotificationsAndReadyForQuery(txn_status);
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::FlushPendingNotificationsIfIdle() {
  AppendPendingNotificationsIfIdle();
  if (!stream_->HasBufferedOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

// -----------------------------------------------------------------------------
// PostgreSQL v3 Streaming `COPY IN` / `COPY OUT` Sub-Protocol Loops
// -----------------------------------------------------------------------------

asio::awaitable<PgConnection::SimpleStmtOutcome> PgConnection::RunCopyInLoop(
    const copy::CopyStartInfo& info, bool is_extended) {
  auto abort_copy = [this](bool fail_in_txn,
                           std::string reason) -> asio::awaitable<void> {
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this, fail_in_txn, r = std::move(reason)]() {
          session_->AbortCopyIn(fail_in_txn, r);
        });
  };

  auto finish_copy_error =
      [this,
       is_extended](const Status& err) -> asio::awaitable<SimpleStmtOutcome> {
    if (is_extended) {
      const bool ok = co_await EmitExtendedError(err);
      co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                   : SimpleStmtOutcome::DISCONNECT;
    }
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this]() { session_->AbortSimpleQueryStream(); });
    const bool ok = co_await EmitSimpleErrorAndReady(err);
    co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                 : SimpleStmtOutcome::DISCONNECT;
  };

  // Emit `CopyInResponse` ('G') and flush immediately so the client begins
  // streaming `CopyData` ('d') frames without deadlocking.
  wire_async::AppendCopyInResponse(*stream_, info.wire_format,
                                   info.num_columns);
  if (!(co_await stream_->Flush()).ok()) {
    co_await abort_copy(/*fail_in_txn=*/false, "io_error");
    disconnect_reason_ = "io_error";
    co_return SimpleStmtOutcome::DISCONNECT;
  }

  std::optional<Status> deferred_err;

  while (true) {
    if (stop_requested_ != nullptr &&
        stop_requested_->load(std::memory_order_acquire)) {
      co_await abort_copy(/*fail_in_txn=*/false, "shutdown");
      disconnect_reason_ = "shutdown";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (session_->activity() && session_->activity()->IsTerminated()) {
      co_await abort_copy(/*fail_in_txn=*/false, "terminated");
      co_await EmitTerminationFatalAndAbort();
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    auto msg_res = co_await ReadNextMessage();
    if (!msg_res.ok()) {
      co_await abort_copy(/*fail_in_txn=*/false, "io_error");
      if (session_->activity() && session_->activity()->IsTerminated()) {
        co_await EmitTerminationFatalAndAbort();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      disconnect_reason_ = (stop_requested_ != nullptr &&
                            stop_requested_->load(std::memory_order_acquire))
                               ? "shutdown"
                               : "io_error";
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    const FrontendMessage& msg = msg_res.value();

    if (std::holds_alternative<EofMsg>(msg)) {
      co_await abort_copy(/*fail_in_txn=*/false, "eof");
      disconnect_reason_ = "eof";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (std::holds_alternative<TerminateMsg>(msg)) {
      co_await abort_copy(/*fail_in_txn=*/false, "terminate");
      disconnect_reason_ = "terminate";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (std::holds_alternative<FlushMsg>(msg)) {
      if (stream_->HasBufferedOutput() && !(co_await stream_->Flush()).ok()) {
        co_await abort_copy(/*fail_in_txn=*/false, "io_error");
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      continue;
    }
    if (std::holds_alternative<SyncMsg>(msg)) {
      // Match PostgreSQL `copyfromparse.c`: ignore `Sync` frames that arrive
      // inside `COPY IN` mode rather than desynchronizing the wire stream.
      continue;
    }

    if (const auto* cd = std::get_if<CopyDataMsg>(&msg)) {
      if (deferred_err.has_value()) {
        // Mid-stream error already latched: drain remaining `CopyData` frames
        // until the client sends `CopyDone` ('c') or `CopyFail` ('f').
        continue;
      }
      Status feed_st = co_await RunOnScheduler(
          scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
          /*fair_key=*/0, /*bypass_queue_cap=*/true,
          [this, &cd]() { return session_->FeedCopyInChunk(cd->data); });
      if (ShouldTerminateForStatus(feed_st) &&
          co_await TerminateIfFatal(feed_st)) {
        co_await abort_copy(/*fail_in_txn=*/false, "terminated");
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      if (!feed_st.ok()) {
        co_await abort_copy(/*fail_in_txn=*/true, "feed_error");
        deferred_err = std::move(feed_st);
      }
      continue;
    }

    if (const auto* cf = std::get_if<CopyFailMsg>(&msg)) {
      if (!deferred_err.has_value()) {
        co_await abort_copy(/*fail_in_txn=*/true, cf->reason);
      }
      const Status err =
          deferred_err.has_value()
              ? *deferred_err
              : Status::Errorf(SqlState::QUERY_CANCELED,
                               "COPY from stdin failed: {}", cf->reason);
      co_return co_await finish_copy_error(err);
    }

    if (std::holds_alternative<CopyDoneMsg>(msg)) {
      if (deferred_err.has_value()) {
        co_return co_await finish_copy_error(*deferred_err);
      }
      auto fin_res = co_await RunOnScheduler(
          scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
          /*fair_key=*/0, /*bypass_queue_cap=*/true,
          [this]() { return session_->FinishCopyIn(); });
      if (ShouldTerminateForStatus(fin_res.status()) &&
          co_await TerminateIfFatal(fin_res.status())) {
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      if (!fin_res.ok()) {
        co_return co_await finish_copy_error(fin_res.status());
      }
      if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      wire_async::AppendCommandComplete(*stream_, fin_res.value().command_tag);
      if (stream_->ShouldFlushOutput() && !(co_await stream_->Flush()).ok()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      co_return SimpleStmtOutcome::OK;
    }

    // Unexpected non-COPY frontend frame inside COPY IN mode.
    if (!deferred_err.has_value()) {
      co_await abort_copy(/*fail_in_txn=*/true, "protocol_violation");
    }
    co_return co_await finish_copy_error(
        Status::Error(SqlState::PROTOCOL_VIOLATION,
                      "unexpected message type during COPY from stdin"));
  }
}

asio::awaitable<PgConnection::SimpleStmtOutcome> PgConnection::RunCopyOutLoop(
    const copy::CopyStartInfo& info, bool is_extended) {
  auto abort_copy = [this](bool fail_in_txn) -> asio::awaitable<void> {
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this, fail_in_txn]() { session_->AbortCopyOut(fail_in_txn); });
  };

  auto finish_copy_error =
      [this,
       is_extended](const Status& err) -> asio::awaitable<SimpleStmtOutcome> {
    if (is_extended) {
      const bool ok = co_await EmitExtendedError(err);
      co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                   : SimpleStmtOutcome::DISCONNECT;
    }
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this]() { session_->AbortSimpleQueryStream(); });
    const bool ok = co_await EmitSimpleErrorAndReady(err);
    co_return ok ? SimpleStmtOutcome::HANDLED_ERROR
                 : SimpleStmtOutcome::DISCONNECT;
  };

  // Emit `CopyOutResponse` ('H') before streaming `CopyData` ('d') chunks.
  wire_async::AppendCopyOutResponse(*stream_, info.wire_format,
                                    info.num_columns);
  if (!(co_await stream_->Flush()).ok()) {
    co_await abort_copy(/*fail_in_txn=*/false);
    disconnect_reason_ = "io_error";
    co_return SimpleStmtOutcome::DISCONNECT;
  }

  std::string chunk_bytes;
  std::string command_tag;

  while (true) {
    if (stop_requested_ != nullptr &&
        stop_requested_->load(std::memory_order_acquire)) {
      co_await abort_copy(/*fail_in_txn=*/false);
      disconnect_reason_ = "shutdown";
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (session_->activity() && session_->activity()->IsTerminated()) {
      co_await abort_copy(/*fail_in_txn=*/false);
      co_await EmitTerminationFatalAndAbort();
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    chunk_bytes.clear();
    command_tag.clear();
    auto pull_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
        /*fair_key=*/0, /*bypass_queue_cap=*/true,
        [this, &chunk_bytes, &command_tag]() {
          return session_->PullCopyOutChunk(&chunk_bytes, &command_tag);
        });
    if (ShouldTerminateForStatus(pull_res.status()) &&
        co_await TerminateIfFatal(pull_res.status())) {
      co_await abort_copy(/*fail_in_txn=*/false);
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (!pull_res.ok()) {
      // Mid-stream COPY OUT error: emit `ErrorResponse` ('E') without
      // `CopyDone` ('c') per PostgreSQL v3 specification.
      co_return co_await finish_copy_error(pull_res.status());
    }

    // Split outbound payload into bounded `<= 64 KiB` `CopyData` ('d') frames
    // so wide rows never emit oversized PG v3 frames or stall TCP backpressure.
    constexpr size_t kMaxCopyDataFrameBytes = 64u * 1024u;
    for (size_t off = 0; off < chunk_bytes.size();
         off += kMaxCopyDataFrameBytes) {
      const size_t n =
          std::min(kMaxCopyDataFrameBytes, chunk_bytes.size() - off);
      wire_async::AppendCopyData(*stream_,
                                 std::string_view(chunk_bytes).substr(off, n));
      if (!(co_await stream_->Flush()).ok()) {
        co_await abort_copy(/*fail_in_txn=*/false);
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
    }

    if (pull_res.value()) {
      if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      wire_async::AppendCopyDone(*stream_);
      wire_async::AppendCommandComplete(*stream_, command_tag);
      if (stream_->ShouldFlushOutput() && !(co_await stream_->Flush()).ok()) {
        disconnect_reason_ = "io_error";
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      co_return SimpleStmtOutcome::OK;
    }
  }
}

// -----------------------------------------------------------------------------
// Stray COPY Frontend Frame Rejections (Outside COPY Mode)
// -----------------------------------------------------------------------------

asio::awaitable<bool> PgConnection::Handle(const CopyDataMsg& /*msg*/) {
  session_->OnProtocolError();
  co_return co_await EmitSimpleErrorAndReady(Status::Error(
      SqlState::PROTOCOL_VIOLATION, "unexpected CopyData outside COPY mode"));
}

asio::awaitable<bool> PgConnection::Handle(const CopyDoneMsg& /*msg*/) {
  session_->OnProtocolError();
  co_return co_await EmitSimpleErrorAndReady(Status::Error(
      SqlState::PROTOCOL_VIOLATION, "unexpected CopyDone outside COPY mode"));
}

asio::awaitable<bool> PgConnection::Handle(const CopyFailMsg& /*msg*/) {
  session_->OnProtocolError();
  co_return co_await EmitSimpleErrorAndReady(Status::Error(
      SqlState::PROTOCOL_VIOLATION, "unexpected CopyFail outside COPY mode"));
}

}  // namespace rocksql
