// =============================================================================
// server/wire/pg_connection.cpp — Async C++20 Coroutine PostgreSQL v3 Connection
// =============================================================================
//
// Implements `PgConnection::Serve` and the per-message coroutine handlers
// declared in `server/wire/pg_connection.hpp`.
//
// Reactor / CooperativeScheduler Handoff:
//   `RunOnScheduler(scheduler_, tracker_, tier, fair_key, bypass_queue_cap, fn)`
//   bridges RockSQL's unified `CooperativeScheduler` into Asio C++20 coroutines
//   via `asio::async_initiate` + `asio::post(io_exec, ...)` so CPU- and
//   RocksDB-heavy `Session` operations (plus synchronous `LockManager` waits)
//   never stall the single-threaded network `io_context`:
//     - Explicit transaction control, `IN_TXN`/`FAILED_TXN` new statements,
//       in-transaction protocol metadata steps, and teardown/abort cleanups
//       dispatch on `WorkloadTier::L0_TXN_CONTROL` (bypasses queue caps and
//       owns elastic blocking compensation).
//     - Idle queries enter at `WorkloadTier::L0_OLTP` and obey queue
//       backpressure (`53300`).
//     - Streaming continuations (batches 2..N in Simple Query and Extended
//       Execute) dispatch at the stream's actual runtime-demoted tier
//       (`ActiveStreamWorkloadTier()` / `PortalWorkloadTier()`) with
//       `bypass_queue_cap = true` so active streams never abort mid-stream
//       with `53300` and never hijack `L0_TXN_CONTROL`.
//     - When `fn()` completes, `asio::post(io_exec, ...)` resumes the
//       connection coroutine back on the `io_context` executor for non-blocking
//       `async_write`, and `InflightWireTaskTracker::Leave()` fires strictly
//       after all Asio handles are released on the worker thread.
// =============================================================================

#include "server/wire/pg_connection.hpp"
#include "server/wire/pg_connection_internal.hpp"

#include <fmt/format.h>
#include <asio/post.hpp>
#include <asio/this_coro.hpp>
#include <asio/use_awaitable.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/base/scope_exit.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/logging.hpp"
#include "common/obs/session_activity.hpp"
#include "notify/notification_broker.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {

using wire_conn_detail::ArmLazyIdleTimer;
using wire_conn_detail::IdleTimerState;
using wire_conn_detail::NotifyWakeupGate;
using wire_conn_detail::RunControlCleanupOnScheduler;
using wire_conn_detail::RunOnScheduler;

namespace {

// Formats a frontend message type byte safely for wire error responses.
// Printable ASCII characters render as `'X'`, whereas control bytes (including
// `'\0'`) are hex-escaped as `0xNN` so a NUL byte can never corrupt the
// NUL-terminated fields inside an `ErrorResponse` ('E') frame.
std::string FormatWireMessageType(char msg_type) {
  const unsigned char byte = static_cast<unsigned char>(msg_type);
  if (byte >= 0x20 && byte <= 0x7e) {
    return fmt::format("'{}'", static_cast<char>(byte));
  }
  return fmt::format("0x{:02x}", byte);
}

// Lightweight zero-allocation classifier recognizing explicit transaction
// lifecycle commands (`COMMIT`, `ROLLBACK`, `ABORT`, `END`, `SAVEPOINT`,
// `RELEASE`) after skipping leading whitespace and SQL comments.
bool IsExplicitTxnControlSql(std::string_view sql) noexcept {
  size_t pos = 0;
  const size_t n = sql.size();

  while (pos < n) {
    const char ch = sql[pos];
    if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
        ch == '\v') {
      ++pos;
      continue;
    }
    if (ch == '-' && pos + 1 < n && sql[pos + 1] == '-') {
      pos += 2;
      while (pos < n && sql[pos] != '\n') {
        ++pos;
      }
      continue;
    }
    if (ch == '/' && pos + 1 < n && sql[pos + 1] == '*') {
      pos += 2;
      int depth = 1;
      while (pos < n && depth > 0) {
        if (sql[pos] == '/' && pos + 1 < n && sql[pos + 1] == '*') {
          ++depth;
          pos += 2;
        } else if (sql[pos] == '*' && pos + 1 < n && sql[pos + 1] == '/') {
          --depth;
          pos += 2;
        } else {
          ++pos;
        }
      }
      continue;
    }
    break;
  }

  std::array<char, 16> keyword{};
  size_t len = 0;
  while (pos < n) {
    const unsigned char c = static_cast<unsigned char>(sql[pos]);
    const bool is_alpha =
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    if (!is_alpha) {
      break;
    }
    if (len < keyword.size()) {
      keyword[len++] = text_utils::ToLowerAscii(static_cast<char>(c));
    } else {
      return false;
    }
    ++pos;
  }

  const std::string_view kw(keyword.data(), len);
  return kw == "commit" || kw == "rollback" || kw == "abort" || kw == "end" ||
         kw == "savepoint" || kw == "release";
}

}  // namespace

PgConnection::PgConnection(
    std::shared_ptr<wire_async::BufferedAsyncStream> stream, uint32_t conn_id,
    std::string peer_addr, std::unique_ptr<Session> session,
    CooperativeScheduler& scheduler, const std::atomic<bool>& stop_requested,
    std::shared_ptr<InflightWireTaskTracker> inflight_tracker,
    std::shared_ptr<wire_async::WireIoCounters> io_counters) noexcept
    : stream_(std::move(stream)),
      conn_id_(conn_id),
      peer_addr_(std::move(peer_addr)),
      session_(std::move(session)),
      scheduler_(scheduler),
      stop_requested_(&stop_requested),
      inflight_tracker_(std::move(inflight_tracker)),
      io_counters_(std::move(io_counters)) {}

WorkloadTier PgConnection::CurrentTaskTier() const noexcept {
  // Sessions in `IN_TXN` or `FAILED_TXN` may already hold row locks, shared/
  // exclusive schema locks, or SSI RW-conflict state; dispatching their new
  // statements at `L0_TXN_CONTROL` bypasses queue caps so lock holders never
  // deadlock, while `QueryExecutionBudget` still starts at `L0_OLTP` and
  // demotes heavy in-transaction queries to `L1_INTERACTIVE`/`L2_OLAP` within
  // 5ms / 4,096 rows.
  return (session_ && session_->txn_state() != Session::TxnState::IDLE)
             ? WorkloadTier::L0_TXN_CONTROL
             : WorkloadTier::L0_OLTP;
}

WorkloadTier PgConnection::TaskTierForSql(std::string_view sql) const noexcept {
  if (CurrentTaskTier() == WorkloadTier::L0_TXN_CONTROL ||
      IsExplicitTxnControlSql(sql)) {
    return WorkloadTier::L0_TXN_CONTROL;
  }
  return WorkloadTier::L0_OLTP;
}

asio::awaitable<void> PgConnection::Serve(
    std::shared_ptr<wire_async::AsyncStream> stream, uint32_t backend_pid,
    uint32_t secret_key, std::string peer_addr, Database* db,
    CooperativeScheduler& scheduler, const std::atomic<bool>& stop_requested,
    std::shared_ptr<InflightWireTaskTracker> inflight_tracker,
    std::shared_ptr<wire_async::WireIoCounters> io_counters) {
  if (db == nullptr || !stream) {
    co_return;
  }

  const auto connected_at = std::chrono::steady_clock::now();
  auto buffered_stream = std::make_shared<wire_async::BufferedAsyncStream>(
      std::move(stream), io_counters);

  try {
    // 1. Startup handshake (SSLRequest/GSSENCRequest + StartupMessage, or a
    //    standalone 16-byte CancelRequest). Runs through `BufferedAsyncStream`
    //    so any pipelined frontend frames arriving in the same TCP segment
    //    immediately after StartupMessage remain buffered cleanly in
    //    `read_buf_`.
    auto startup_res =
        co_await wire_async::ReadStartupOrCancel(*buffered_stream);
    if (!startup_res.ok()) {
      RSQL_LOG(AUDIT, WARN, "client_startup_failed", KV("conn_id", backend_pid),
               KV("peer", peer_addr),
               KV("sqlstate", startup_res.status().sql_state()),
               KV("msg", startup_res.status().message()));
      if (startup_res.status().sql_state() == SqlState::FEATURE_NOT_SUPPORTED) {
        (void)co_await wire_async::SendErrorResponse(*buffered_stream,
                                                     startup_res.status());
        (void)co_await buffered_stream->Flush();
      }
      co_return;
    }

    if (stop_requested.load(std::memory_order_acquire)) {
      co_return;
    }

    if (std::holds_alternative<CancelRequestPacket>(startup_res.value())) {
      // PostgreSQL v3 specification for CancelRequest: authenticate `(pid,
      // secret_key)` silently, interrupt any active query on that backend, and
      // close the cancel connection immediately with ZERO bytes written.
      const auto& cancel = std::get<CancelRequestPacket>(startup_res.value());
      const bool matched = (db->session_registry() != nullptr)
                               ? db->session_registry()->CancelBySecret(
                                     cancel.backend_pid, cancel.secret_key)
                               : false;
      RSQL_LOG(AUDIT, INFO, "cancel_request", KV("conn_id", backend_pid),
               KV("peer", peer_addr), KV("target_pid", cancel.backend_pid),
               KV("matched", matched));
      co_return;
    }

    const StartupPacket& startup = std::get<StartupPacket>(startup_res.value());
    std::string app_name;
    if (auto it = startup.parameters.find("application_name");
        it != startup.parameters.end()) {
      app_name = it->second;
    }
    std::string startup_tz = "UTC";
    if (auto it = startup.parameters.find("TimeZone");
        it != startup.parameters.end()) {
      startup_tz = it->second;
    } else if (auto it2 = startup.parameters.find("timezone");
               it2 != startup.parameters.end()) {
      startup_tz = it2->second;
    }
    const std::string user =
        startup.user.empty() ? std::string("rocksql") : startup.user;
    const std::string database =
        startup.database.empty() ? std::string("rocksql") : startup.database;

    // Register `Session` in `SessionRegistry` BEFORE sending `BackendKeyData`
    // + `ReadyForQuery` so an immediate post-handshake `CancelRequest` or
    // `pg_stat_activity` query on another connection never races registration.
    auto session = db->CreateSession(SessionInitInfo{backend_pid, secret_key,
                                                     user, database, app_name,
                                                     peer_addr, startup_tz});

    const std::string active_tz = session->effective_timezone_name();
    if (Status st = co_await wire_async::SendStartupOk(
            *buffered_stream, backend_pid, secret_key, active_tz);
        !st.ok()) {
      RSQL_LOG(AUDIT, WARN, "client_startup_write_failed",
               KV("conn_id", backend_pid), KV("peer", peer_addr),
               KV("sqlstate", st.sql_state()), KV("msg", st.message()));
      co_return;
    }

    RSQL_LOG(AUDIT, INFO, "client_connected", KV("conn_id", backend_pid),
             KV("peer", peer_addr), KV("user", FormatSqlForLog(user, 64)),
             KV("database", FormatSqlForLog(database, 64)));

    // 2. Per-connection SQL session loop until 'X', EOF, I/O error,
    //    `idle_in_transaction_session_timeout` (`25P03`), `pg_terminate_backend`
    //    (`57P01`), or `PgServer::Stop()`.
    PgConnection conn(std::move(buffered_stream), backend_pid,
                      std::move(peer_addr), std::move(session), scheduler,
                      stop_requested, std::move(inflight_tracker),
                      std::move(io_counters));
    conn.last_reported_timezone_ = active_tz;

    const auto exec = co_await asio::this_coro::executor;
    const std::weak_ptr<wire_async::BufferedAsyncStream> weak_stream =
        conn.stream_;
    auto idle_state = std::make_shared<IdleTimerState>(exec);

    // Post `CancelSocket()` directly onto the connection's `io_context`
    // executor so external `pg_terminate_backend(pid)` wakes both an idle read
    // loop and any stalled TCP `async_write` backpressure wait immediately
    // without waiting for a wake timer or peer receive-buffer drain.
    if (conn.session_->activity()) {
      conn.session_->activity()->SetTerminateCallback([exec, weak_stream]() {
        asio::post(exec, [weak_stream]() noexcept {
          if (auto s = weak_stream.lock()) {
            s->CancelSocket();
          }
        });
      });
    }

    // Post an idle-only wakeup onto the connection's reactor executor through
    // `notify_gate` so committed `NOTIFY` / `pg_notify` messages wake an
    // `IDLE` listener parked in `WaitReadable()` and push `'A'` frames
    // immediately without ever cancelling an in-flight multi-chunk
    // `ReadMessage()` or posting onto a destroyed `io_context` after teardown.
    auto notify_gate = std::make_shared<NotifyWakeupGate>();
    notify_gate->exec = exec;
    if (auto* notify_state = conn.session_->notify_state();
        notify_state != nullptr) {
      auto mailbox = notify_state->mailbox();
      notify_state->SetWakeupCallback([notify_gate, weak_stream, idle_state,
                                       mailbox = std::move(mailbox)]() {
        std::lock_guard<std::mutex> lk(notify_gate->mu);
        if (!notify_gate->exec.has_value()) {
          return;
        }
        asio::post(
            *notify_gate->exec, [weak_stream, idle_state, mailbox]() noexcept {
              if (idle_state->closed || !idle_state->waiting_for_notify ||
                  !mailbox || !mailbox->HasPending()) {
                return;
              }
              if (auto s = weak_stream.lock()) {
                idle_state->woken_for_notify = true;
                s->CancelSocket();
              }
            });
      });
    }

    // Clear the terminate and notify callbacks, disarm `notify_gate`, and
    // cancel `idle_state->timer` BEFORE destroying `conn.session_` or
    // returning from `Serve()` so no concurrent `TerminateByPid()` or
    // `NotificationBroker::Publish()` can invoke a stale wakeup hook on a
    // destroyed `io_context`, and no 300s idle timer keeps `io_ctx_` alive
    // past connection exit. On normal exit we offload `session_.reset()` onto
    // `scheduler` (`L0_TXN_CONTROL`) so `io_thread_` never blocks on RocksDB /
    // `LockManager` / spill teardown; `cleanup_session` stays as a fallback
    // backstop if an exception unwinds the coroutine early.
    {
      ScopeExit cleanup_session([&conn, idle_state, notify_gate]() noexcept {
        idle_state->closed = true;
        idle_state->waiting_for_notify = false;
        try {
          idle_state->timer.cancel();
        } catch (...) {}
        if (conn.session_) {
          if (conn.session_->activity()) {
            conn.session_->activity()->ClearTerminateCallback();
          }
          if (conn.session_->notify_state() != nullptr) {
            conn.session_->notify_state()->ClearWakeupCallback();
          }
        }
        {
          std::lock_guard<std::mutex> lk(notify_gate->mu);
          notify_gate->exec.reset();
        }
        conn.session_.reset();
      });

      while (!stop_requested.load(std::memory_order_acquire)) {
        if (conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.EmitTerminationFatalAndAbort();
          break;
        }

        // Fast path: dispatch any already-buffered message (from `lookahead_`
        // or `read_buf_`) without flushing, touching `idle_state->timer`, or
        // wrapping `Result<FrontendMessage>` in `std::optional`.
        if (!conn.lookahead_.empty()) {
          Result<FrontendMessage> msg_res = std::move(conn.lookahead_.front());
          conn.lookahead_.pop_front();
          if (!co_await conn.DispatchMessageResult(msg_res, stop_requested)) {
            break;
          }
          continue;
        }
        if (auto buffered = conn.stream_->TryReadBufferedMessage();
            buffered.has_value()) {
          if (!co_await conn.DispatchMessageResult(*buffered, stop_requested)) {
            break;
          }
          continue;
        }

        // PostgreSQL `pq_flush()` invariant: flush all coalesced outbound
        // frames strictly BEFORE suspending on socket read so clients never
        // stall waiting for a buffered reply. Skip entering `Flush()` when the
        // outbound buffer is already empty.
        if (conn.stream_->HasBufferedOutput()) {
          if (Status flush_st = co_await conn.stream_->Flush();
              !flush_st.ok()) {
            conn.disconnect_reason_ =
                stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                               : "io_error";
            break;
          }
        }

        if (stop_requested.load(std::memory_order_acquire)) {
          conn.disconnect_reason_ = "shutdown";
          break;
        }
        if (conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.EmitTerminationFatalAndAbort();
          break;
        }

        // Idle async `LISTEN / NOTIFY` delivery: when the session is `IDLE`
        // with no unread bytes buffered AND holds at least one committed
        // subscription (or already-queued notification), park in a zero-byte
        // `WaitReadable()` probe BEFORE entering `ReadMessage()`. Non-listening
        // OLTP connections skip `WaitReadable()` completely for zero overhead,
        // and inbound client traffic (`IsSocketReadableNow()`) always takes
        // priority over flushing additional `'A'` frames so sustained publisher
        // floods never starve `UNLISTEN`, `Terminate`, or queries.
        if (conn.session_->txn_state() == Session::TxnState::IDLE &&
            !conn.stream_->HasBufferedInput() &&
            (conn.session_->HasActiveSubscriptions() ||
             conn.session_->HasPendingNotifications()) &&
            !conn.stream_->IsSocketReadableNow()) {
          if (conn.session_->HasPendingNotifications()) {
            if (!co_await conn.FlushPendingNotificationsIfIdle()) {
              conn.disconnect_reason_ =
                  stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                                 : "io_error";
              break;
            }
            continue;
          }

          idle_state->woken_for_notify = false;
          idle_state->waiting_for_notify = true;
          // Re-check after arming to close the window between the initial
          // `HasPendingNotifications()` check and entering `WaitReadable()`.
          if (conn.session_->HasPendingNotifications()) {
            idle_state->waiting_for_notify = false;
            if (!conn.stream_->IsSocketReadableNow()) {
              if (!co_await conn.FlushPendingNotificationsIfIdle()) {
                conn.disconnect_reason_ =
                    stop_requested.load(std::memory_order_acquire) ? "shutdown"
                                                                   : "io_error";
                break;
              }
              continue;
            }
          } else {
            const wire_async::WaitReadableStatus wait_st =
                co_await conn.stream_->WaitReadable();
            idle_state->waiting_for_notify = false;

            if (stop_requested.load(std::memory_order_acquire)) {
              conn.disconnect_reason_ = "shutdown";
              break;
            }
            if (conn.session_->activity() &&
                conn.session_->activity()->IsTerminated()) {
              co_await conn.EmitTerminationFatalAndAbort();
              break;
            }
            if (wait_st == wire_async::WaitReadableStatus::CANCELLED) {
              if (idle_state->woken_for_notify) {
                idle_state->woken_for_notify = false;
                if (!conn.stream_->IsSocketReadableNow()) {
                  if (!co_await conn.FlushPendingNotificationsIfIdle()) {
                    conn.disconnect_reason_ =
                        stop_requested.load(std::memory_order_acquire)
                            ? "shutdown"
                            : "io_error";
                    break;
                  }
                  continue;
                }
              } else {
                conn.disconnect_reason_ = "io_error";
                break;
              }
            } else if (wait_st == wire_async::WaitReadableStatus::ERROR) {
              conn.disconnect_reason_ = "io_error";
              break;
            }
          }
        }

        const uint64_t idle_timeout_ms =
            (conn.session_->txn_state() != Session::TxnState::IDLE)
                ? conn.session_->idle_in_txn_timeout_ms()
                : 0;

        if (idle_timeout_ms > 0) {
          const uint64_t clamped_ms =
              std::min(idle_timeout_ms, kMaxPgTimeoutMs);
          idle_state->desired_deadline = std::chrono::steady_clock::now() +
                                         std::chrono::milliseconds(clamped_ms);
          idle_state->waiting_for_read = true;
          ArmLazyIdleTimer(idle_state, weak_stream);
        } else {
          idle_state->desired_deadline =
              std::chrono::steady_clock::time_point::max();
          idle_state->waiting_for_read = true;
        }

        auto msg_res = co_await wire_async::ReadMessage(*conn.stream_);
        idle_state->waiting_for_read = false;
        idle_state->desired_deadline =
            std::chrono::steady_clock::time_point::max();

        // Check wake reasons in strict priority order before handling `msg_res`:
        //   1. Server shutdown (`stop_requested`)
        //   2. Administrator termination (`57P01`)
        //   3. Lazy idle-in-transaction timeout (`25P03`)
        if (stop_requested.load(std::memory_order_acquire)) {
          conn.disconnect_reason_ = "shutdown";
          break;
        }

        const bool clean_eof_or_terminate =
            msg_res.ok() &&
            (std::holds_alternative<EofMsg>(msg_res.value()) ||
             std::holds_alternative<TerminateMsg>(msg_res.value()));
        if (!clean_eof_or_terminate && conn.session_->activity() &&
            conn.session_->activity()->IsTerminated()) {
          co_await conn.EmitTerminationFatalAndAbort();
          break;
        }

        if (idle_state->timed_out) {
          // Idle-in-transaction deadline elapsed: offload abort of the
          // explicit txn onto `scheduler` (releasing MVCC watermarks &
          // `LockManager` MDL/row locks), emit `FATAL 25P03` with NO
          // `ReadyForQuery`, and close the socket.
          co_await conn.OnIdleInTransactionTimeoutAsync();
          (void)co_await wire_async::SendFatalErrorResponse(
              *conn.stream_,
              Status::Error(SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
                            "terminating connection due to idle-in-transaction "
                            "timeout"));
          conn.disconnect_reason_ = "idle_in_transaction_timeout";
          break;
        }

        if (!co_await conn.DispatchMessageResult(msg_res, stop_requested)) {
          break;
        }
      }

      // Flush any buffered responses accumulated for pipelined requests
      // immediately preceding a clean `Terminate` ('X') or half-closed EOF.
      if ((conn.disconnect_reason_ == "terminate" ||
           conn.disconnect_reason_ == "eof") &&
          conn.stream_->HasBufferedOutput()) {
        (void)co_await conn.stream_->Flush();
      }

      // Offload session destruction (rollback of any open transaction, spill
      // unlink, MDL/row lock release, and SessionRegistry unregister) onto
      // `L0_TXN_CONTROL` so `io_thread_` stays strictly non-blocking.
      if (conn.session_) {
        idle_state->closed = true;
        idle_state->waiting_for_notify = false;
        if (conn.session_->activity()) {
          conn.session_->activity()->ClearTerminateCallback();
        }
        if (conn.session_->notify_state() != nullptr) {
          conn.session_->notify_state()->ClearWakeupCallback();
        }
        {
          std::lock_guard<std::mutex> lk(notify_gate->mu);
          notify_gate->exec.reset();
        }
        std::unique_ptr<Session> dying_session = std::move(conn.session_);
        co_await RunControlCleanupOnScheduler(
            scheduler, conn.inflight_tracker_,
            [&dying_session]() { dying_session.reset(); });
      }
    }

    if (stop_requested.load(std::memory_order_acquire) &&
        conn.disconnect_reason_ == "io_error") {
      conn.disconnect_reason_ = "shutdown";
    }

    const double duration_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - connected_at)
            .count();
    RSQL_LOG(AUDIT, INFO, "client_disconnected", KV("conn_id", conn.conn_id_),
             KV("peer", conn.peer_addr_), KV("reason", conn.disconnect_reason_),
             KV("duration_ms", LogFixed2{duration_ms}));
  } catch (const std::exception& ex) {
    RSQL_LOG(OPS, ERROR, "client_coroutine_error", KV("conn_id", backend_pid),
             KV("msg", ex.what()));
  }
}

asio::awaitable<bool> PgConnection::EmitExtendedError(const Status& err) {
  in_extended_error_ = true;
  if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
    co_return false;
  }
  wire_async::AppendErrorResponse(*stream_, err);
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::EmitSimpleErrorAndReady(const Status& err) {
  if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
    co_return false;
  }
  wire_async::AppendErrorResponse(*stream_, err);
  AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<Result<FrontendMessage>> PgConnection::ReadNextMessage() {
  if (!lookahead_.empty()) {
    Result<FrontendMessage> next = std::move(lookahead_.front());
    lookahead_.pop_front();
    co_return next;
  }
  co_return co_await wire_async::ReadMessage(*stream_);
}

asio::awaitable<PgConnection::SimpleStmtOutcome>
PgConnection::DrainSimpleStatement(const SimpleStatementStart& stmt,
                                   std::string first_wire_bytes,
                                   StreamBatchStatus first_status,
                                   bool has_pre_pulled_first_batch) {
  if (stmt.copy_start.mode == copy::CopyProtocolMode::COPY_IN) {
    co_return co_await RunCopyInLoop(stmt.copy_start, /*is_extended=*/false);
  }
  if (stmt.copy_start.mode == copy::CopyProtocolMode::COPY_OUT) {
    co_return co_await RunCopyOutLoop(stmt.copy_start, /*is_extended=*/false);
  }
  auto abort_simple_on_io_error = [this]() -> asio::awaitable<void> {
    co_await RunControlCleanupOnScheduler(
        scheduler_, inflight_tracker_,
        [this]() { session_->AbortSimpleQueryStream(); });
  };

  if (!stmt.is_streaming) {
    if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    if (!(co_await wire_async::SendQueryResult(
              *stream_, stmt.non_streaming_result,
              session_->effective_timezone().get()))
             .ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
    co_return SimpleStmtOutcome::OK;
  }

  bool sent_row_desc = false;
  if (has_pre_pulled_first_batch) {
    // First batch already succeeded inside `ExecuteSimpleQueryFirstStep`, so
    // error deferral is preserved: write `RowDescription` ('T') followed by
    // the pre-encoded first wire batch.
    wire_async::AppendRowDescription(*stream_, stmt.columns);
    sent_row_desc = true;

    if (!first_wire_bytes.empty()) {
      wire_async::AppendRawBytes(*stream_, first_wire_bytes);
    }

    if (first_status.finished) {
      if (stream_->ShouldFlushOutput() && !(co_await stream_->Flush()).ok()) {
        co_await abort_simple_on_io_error();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      co_return SimpleStmtOutcome::OK;
    }

    // Flush batch 1 immediately before pulling batch 2 to preserve genuine TCP
    // kernel send-buffer backpressure across multi-batch streaming queries.
    if (stream_->HasBufferedOutput() && !(co_await stream_->Flush()).ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
  }

  // Allocate one stable DRR `fair_key` for this streaming statement so
  // demoted batches (`L1_INTERACTIVE` / `L2_OLAP`) interleave fairly against
  // concurrent analytical streams.
  const uint64_t stream_fair_key = scheduler_.NextFairKey();

  while (true) {
    wire_detail::PgWireBatchSink batch_sink;

    // Dispatch streaming continuations at the query's ACTUAL runtime workload
    // tier (`L0_OLTP`, `L1_INTERACTIVE`, or `L2_OLAP`) with
    // `bypass_queue_cap = true`:
    //   - Already-admitted streams NEVER abort mid-stream with `53300`.
    //   - Demoted streams NEVER hijack `L0_TXN_CONTROL` or starve OLTP
    //     `COMMIT`s.
    const WorkloadTier cont_tier = session_->ActiveStreamWorkloadTier();
    auto batch_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, cont_tier, stream_fair_key,
        /*bypass_queue_cap=*/true,
        [&]() { return session_->FetchNextSimpleBatch(batch_sink); });
    if (ShouldTerminateForStatus(batch_res.status()) &&
        co_await TerminateIfFatal(batch_res.status())) {
      co_return SimpleStmtOutcome::DISCONNECT;
    }

    if (!batch_res.ok()) {
      co_await abort_simple_on_io_error();
      const bool write_ok =
          co_await EmitSimpleErrorAndReady(batch_res.status());
      co_return write_ok ? SimpleStmtOutcome::HANDLED_ERROR
                         : SimpleStmtOutcome::DISCONNECT;
    }

    if (!sent_row_desc) {
      wire_async::AppendRowDescription(*stream_, stmt.columns);
      sent_row_desc = true;
    }

    const std::string wire_bytes = batch_sink.TakeWireBytes();
    if (!wire_bytes.empty()) {
      wire_async::AppendRawBytes(*stream_, wire_bytes);
    }

    if (batch_res.value().finished) {
      if (stream_->ShouldFlushOutput() && !(co_await stream_->Flush()).ok()) {
        co_await abort_simple_on_io_error();
        co_return SimpleStmtOutcome::DISCONNECT;
      }
      co_return SimpleStmtOutcome::OK;
    }

    if (stream_->HasBufferedOutput() && !(co_await stream_->Flush()).ok()) {
      co_await abort_simple_on_io_error();
      co_return SimpleStmtOutcome::DISCONNECT;
    }
  }
}

asio::awaitable<void> PgConnection::AbortForTerminationAsync() {
  if (!session_) {
    co_return;
  }
  co_await RunControlCleanupOnScheduler(
      scheduler_, inflight_tracker_,
      [this]() { session_->AbortForTermination(); });
}

asio::awaitable<void> PgConnection::OnIdleInTransactionTimeoutAsync() {
  if (!session_) {
    co_return;
  }
  co_await RunControlCleanupOnScheduler(
      scheduler_, inflight_tracker_,
      [this]() { session_->OnIdleInTransactionTimeout(); });
}

asio::awaitable<void> PgConnection::EmitTerminationFatalAndAbort() {
  co_await AbortForTerminationAsync();
  (void)co_await wire_async::SendFatalErrorResponse(
      *stream_,
      Status::Error(SqlState::ADMIN_SHUTDOWN,
                    "terminating connection due to administrator command"));
  disconnect_reason_ = "terminated";
}

bool PgConnection::ShouldTerminateForStatus(const Status& st) const noexcept {
  return st.sql_state() == SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT ||
         st.sql_state() == SqlState::ADMIN_SHUTDOWN ||
         (session_->activity() && session_->activity()->IsTerminated());
}

asio::awaitable<bool> PgConnection::TerminateIfFatal(const Status& st) {
  // Check `25P03` before `IsTerminated()` because `OnIdleInTransactionTimeout`
  // also marks `SessionActivity` terminated; preserving `25P03` ensures clients
  // observe the exact idle-in-transaction SQLSTATE rather than `57P01`.
  if (st.sql_state() == SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT) {
    (void)co_await wire_async::SendFatalErrorResponse(*stream_, st);
    disconnect_reason_ = "idle_in_transaction_timeout";
    co_return true;
  }

  if (st.sql_state() == SqlState::ADMIN_SHUTDOWN ||
      (session_->activity() && session_->activity()->IsTerminated())) {
    // Emit `FATAL 57P01` with NO `ReadyForQuery` ('Z') and offload release of
    // any held explicit transaction/lock onto `scheduler_` immediately — even
    // when self-termination (`SELECT pg_terminate_backend(pg_backend_pid())`)
    // ran inside the query.
    co_await EmitTerminationFatalAndAbort();
    co_return true;
  }

  co_return false;
}

asio::awaitable<bool> PgConnection::DispatchMessageResult(
    const Result<FrontendMessage>& msg_res,
    const std::atomic<bool>& stop_requested) {
  if (!msg_res.ok()) {
    if (msg_res.status().sql_state() == SqlState::PROTOCOL_VIOLATION) {
      RSQL_LOG(SQL, WARN, "wire_protocol_error", KV("conn_id", conn_id_),
               KV("peer", peer_addr_),
               KV("sqlstate", msg_res.status().sql_state()),
               KV("msg", msg_res.status().message()));
      session_->OnProtocolError();
      if (!in_extended_error_) {
        if (!co_await EmitExtendedError(msg_res.status())) {
          disconnect_reason_ = "io_error";
          co_return false;
        }
      }
      co_return true;
    }

    disconnect_reason_ = stop_requested.load(std::memory_order_acquire)
                             ? "shutdown"
                             : "io_error";
    co_return false;
  }

  const FrontendMessage& msg = msg_res.value();

  // Always exit cleanly on EOF or Terminate, even in Extended Query error mode.
  if (std::holds_alternative<EofMsg>(msg)) {
    disconnect_reason_ = "eof";
    co_return false;
  }
  if (std::holds_alternative<TerminateMsg>(msg)) {
    disconnect_reason_ = "terminate";
    co_return false;
  }

  if (session_->activity() && session_->activity()->IsTerminated()) {
    co_await EmitTerminationFatalAndAbort();
    co_return false;
  }

  // PostgreSQL v3 pipelined Extended Query recovery: after any error in
  // Parse/Bind/Describe/Execute/Close (or 08P01 decode failure), discard all
  // subsequent Extended Query frames until Sync ('S') arrives and emits
  // ReadyForQuery ('Z') — or a Simple Query ('Q') resets the cycle.
  if (in_extended_error_) {
    if (std::holds_alternative<SyncMsg>(msg)) {
      in_extended_error_ = false;
      co_return co_await Handle(std::get<SyncMsg>(msg));
    }
    if (!std::holds_alternative<SimpleQueryMsg>(msg)) {
      co_return true;
    }
    in_extended_error_ = false;
  }

  co_return co_await std::visit(
      [this](const auto& m) -> asio::awaitable<bool> { return Handle(m); },
      msg);
}

// -----------------------------------------------------------------------------
// Per-Message Coroutine Handlers
// -----------------------------------------------------------------------------

bool PgConnection::NeedsTimeZoneSync() const noexcept {
  return session_->effective_timezone_name() != last_reported_timezone_;
}

asio::awaitable<bool> PgConnection::SyncReportedTimeZone() {
  const std::string& cur_tz = session_->effective_timezone_name();
  if (cur_tz == last_reported_timezone_) {
    co_return true;
  }
  if (!(co_await wire_async::SendParameterStatus(*stream_, "TimeZone", cur_tz))
           .ok()) {
    co_return false;
  }
  last_reported_timezone_ = cur_tz;
  co_return true;
}

asio::awaitable<bool> PgConnection::Handle(const EofMsg& /*msg*/) {
  disconnect_reason_ = "eof";
  co_return false;
}

asio::awaitable<bool> PgConnection::Handle(const TerminateMsg& /*msg*/) {
  disconnect_reason_ = "terminate";
  co_return false;
}

asio::awaitable<bool> PgConnection::Handle(const ParseMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_parse", KV("conn_id", conn_id_),
           KV("stmt", msg.stmt_name), KV("params", msg.param_oids.size()),
           KV("sql", LogSql{msg.query}));

  Status st = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return session_->Parse(msg.stmt_name, msg.query, msg.param_oids);
      });
  if (ShouldTerminateForStatus(st) && co_await TerminateIfFatal(st)) {
    co_return false;
  }
  if (!st.ok()) {
    co_return co_await EmitExtendedError(st);
  }
  wire_async::AppendParseComplete(*stream_);
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::ExecuteFusedBindExecuteSync(
    const BindMsg& msg, bool with_describe) {
  if (io_counters_ != nullptr) {
    io_counters_->fused_pipeline_hops.fetch_add(1, std::memory_order_relaxed);
  }

  struct FusedBindExecResult {
    bool bind_ok = false;
    bool describe_ok = false;
    StatementDescription describe_result;
    bool execute_ok = false;
    StreamBatchStatus batch_status;
    char txn_status = 'I';
    Status error = Status::Ok();
  };

  wire_detail::PgWireBatchSink first_sink;
  uint64_t rows_fetched = 0;

  auto hop_res = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false,
      [&]() -> Result<FusedBindExecResult> {
        FusedBindExecResult out;

        // 1. Bind portal parameters.
        Status bind_st = session_->BindWithDecoder(
            msg.portal_name, msg.stmt_name,
            [&](std::span<const LogicalType> param_types,
                size_t result_column_count, const TimeZoneSpec* tz) {
              return wire_detail::DecodeBindParams(
                  param_types, result_column_count, msg.param_formats,
                  msg.param_values, msg.result_formats, tz);
            });
        if (!bind_st.ok()) {
          out.error = std::move(bind_st);
          session_->Sync();
          out.txn_status = session_->TransactionStatusChar();
          return out;
        }
        out.bind_ok = true;

        // 2. Optional `Describe('P', portal_name)`.
        if (with_describe) {
          auto desc_res = session_->DescribePortal(msg.portal_name);
          if (!desc_res.ok()) {
            out.error = std::move(desc_res).status();
            session_->Sync();
            out.txn_status = session_->TransactionStatusChar();
            return out;
          }
          out.describe_result = std::move(desc_res).value();
          out.describe_ok = true;
        }

        // 3. First bounded batch of `Execute(portal_name, max_rows = 0)`.
        auto exec_res = session_->ExecutePortalBatch(
            msg.portal_name, /*max_rows=*/0, /*is_first_batch=*/true,
            &rows_fetched, first_sink);
        if (!exec_res.ok()) {
          out.error = std::move(exec_res).status();
          session_->Sync();
          out.txn_status = session_->TransactionStatusChar();
          return out;
        }
        out.execute_ok = true;
        out.batch_status = exec_res.value();

        // 4. Complete `Sync` inside the same worker hop whenever the query
        //    finished in a single batch (or was empty).
        if (out.batch_status.finished || out.batch_status.empty_query) {
          session_->Sync();
          out.txn_status = session_->TransactionStatusChar();
        }

        return out;
      });

  // Scheduler backpressure (`53300`) or fatal error before executing `Bind`:
  // emit `ErrorResponse` + `ReadyForQuery` since the fused `Sync` was already
  // consumed from `lookahead_`.
  if (!hop_res.ok()) {
    if (ShouldTerminateForStatus(hop_res.status()) &&
        co_await TerminateIfFatal(hop_res.status())) {
      co_return false;
    }
    if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
      co_return false;
    }
    wire_async::AppendErrorResponse(*stream_, hop_res.status());
    session_->Sync();
    in_extended_error_ = false;
    AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
    if (!stream_->ShouldFlushOutput()) {
      co_return true;
    }
    co_return (co_await stream_->Flush()).ok();
  }

  FusedBindExecResult res = std::move(hop_res).value();
  if (ShouldTerminateForStatus(res.error) &&
      co_await TerminateIfFatal(res.error)) {
    co_return false;
  }

  // Non-fatal Bind / Describe / Execute failure: emit every reply frame from
  // completed preceding steps (`'2'`, optional `'T'`/`'n'`), followed by
  // `TimeZone` sync, `ErrorResponse` ('E'), and `ReadyForQuery` ('Z').
  if (!res.error.ok()) {
    if (res.bind_ok) {
      wire_async::AppendBindComplete(*stream_);
    }
    if (res.describe_ok) {
      if (res.describe_result.returns_rows) {
        wire_async::AppendRowDescription(*stream_, res.describe_result.columns);
      } else {
        wire_async::AppendNoData(*stream_);
      }
    }
    if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
      co_return false;
    }
    wire_async::AppendErrorResponse(*stream_, res.error);
    in_extended_error_ = false;
    AppendNotificationsAndReadyForQuery(res.txn_status);
    if (!stream_->ShouldFlushOutput()) {
      co_return true;
    }
    co_return (co_await stream_->Flush()).ok();
  }

  wire_async::AppendBindComplete(*stream_);
  if (res.describe_ok) {
    if (res.describe_result.returns_rows) {
      wire_async::AppendRowDescription(*stream_, res.describe_result.columns);
    } else {
      wire_async::AppendNoData(*stream_);
    }
  }

  if (res.batch_status.empty_query) {
    wire_async::AppendEmptyQueryResponse(*stream_);
    if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
      co_return false;
    }
    AppendNotificationsAndReadyForQuery(res.txn_status);
    if (!stream_->ShouldFlushOutput()) {
      co_return true;
    }
    co_return (co_await stream_->Flush()).ok();
  }

  if (res.batch_status.finished) {
    // Fast single-batch completion: sync `TimeZone` strictly BEFORE the final
    // `CommandComplete` frame, then coalesce `'D'...'C'` + `'A'*` + `'Z'` into
    // `write_buf_` so the entire pipeline goes out in 1 `async_write` syscall.
    if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
      co_return false;
    }
    const std::string first_wire_bytes = first_sink.TakeWireBytes();
    wire_async::AppendRawBytes(*stream_, first_wire_bytes);
    AppendNotificationsAndReadyForQuery(res.txn_status);
    if (!stream_->ShouldFlushOutput()) {
      co_return true;
    }
    co_return (co_await stream_->Flush()).ok();
  }

  // Multi-batch streaming fallback (> 4,096 rows / 64 KiB): flush batch 1
  // immediately to enforce real TCP backpressure, then stream batches 2..N at
  // the portal's demoted `PortalWorkloadTier()` with `bypass_queue_cap = true`.
  const std::string first_wire_bytes = first_sink.TakeWireBytes();
  wire_async::AppendRawBytes(*stream_, first_wire_bytes);
  if (stream_->HasBufferedOutput() && !(co_await stream_->Flush()).ok()) {
    co_await RunControlCleanupOnScheduler(scheduler_, inflight_tracker_, [&]() {
      session_->AbortActivePortalExecute(msg.portal_name);
    });
    co_return false;
  }

  const uint64_t portal_fair_key = scheduler_.NextFairKey();
  while (true) {
    wire_detail::PgWireBatchSink sink;
    const WorkloadTier portal_tier =
        session_->PortalWorkloadTier(msg.portal_name);

    auto batch_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, portal_tier,
        portal_fair_key, /*bypass_queue_cap=*/true, [&]() {
          return session_->ExecutePortalBatch(msg.portal_name, /*max_rows=*/0,
                                              /*is_first_batch=*/false,
                                              &rows_fetched, sink);
        });

    if (ShouldTerminateForStatus(batch_res.status()) &&
        co_await TerminateIfFatal(batch_res.status())) {
      co_return false;
    }
    if (!batch_res.ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      if (NeedsTimeZoneSync() && !co_await SyncReportedTimeZone()) {
        co_return false;
      }
      wire_async::AppendErrorResponse(*stream_, batch_res.status());
      session_->Sync();
      in_extended_error_ = false;
      AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
      if (!stream_->ShouldFlushOutput()) {
        co_return true;
      }
      co_return (co_await stream_->Flush()).ok();
    }

    const StreamBatchStatus& status = batch_res.value();
    if (status.finished && NeedsTimeZoneSync() &&
        !co_await SyncReportedTimeZone()) {
      co_return false;
    }

    const std::string wire_bytes = sink.TakeWireBytes();
    wire_async::AppendRawBytes(*stream_, wire_bytes);

    if (status.finished) {
      session_->Sync();
      AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
      if (!stream_->ShouldFlushOutput()) {
        co_return true;
      }
      co_return (co_await stream_->Flush()).ok();
    }

    if (stream_->HasBufferedOutput() && !(co_await stream_->Flush()).ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      co_return false;
    }
  }
}

asio::awaitable<bool> PgConnection::Handle(const BindMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_bind", KV("conn_id", conn_id_),
           KV("portal", msg.portal_name), KV("stmt", msg.stmt_name),
           KV("params", msg.param_values.size()));

  // Non-blockingly inspect up to 3 already-buffered follow-up messages to check
  // for the two canonical pipelined Extended Query sequences:
  //   Pattern A: `Bind + Execute(portal, max_rows=0) + Sync`
  //   Pattern B: `Bind + Describe('P', portal) + Execute(portal, max_rows=0) + Sync`
  // Stop peeking as soon as an error entry is buffered at `lookahead_.back()`
  // so malformed framing is never read past. Any non-matching peeked messages
  // stay untouched in `lookahead_` for normal FIFO dispatch on subsequent loop
  // iterations.
  while (lookahead_.size() < 3u &&
         (lookahead_.empty() || lookahead_.back().ok())) {
    auto next = stream_->TryReadBufferedMessage();
    if (!next.has_value()) {
      break;
    }
    lookahead_.push_back(std::move(*next));
  }

  auto matches_exec0 = [&](const Result<FrontendMessage>& entry) -> bool {
    if (!entry.ok() || !std::holds_alternative<ExecuteMsg>(entry.value())) {
      return false;
    }
    const auto& exec = std::get<ExecuteMsg>(entry.value());
    return exec.portal_name == msg.portal_name && exec.max_rows == 0;
  };
  auto matches_sync = [](const Result<FrontendMessage>& entry) -> bool {
    return entry.ok() && std::holds_alternative<SyncMsg>(entry.value());
  };
  auto matches_desc_p = [&](const Result<FrontendMessage>& entry) -> bool {
    if (!entry.ok() || !std::holds_alternative<DescribeMsg>(entry.value())) {
      return false;
    }
    const auto& desc = std::get<DescribeMsg>(entry.value());
    return desc.target == 'P' && desc.name == msg.portal_name;
  };

  if (!session_->IsPreparedStatementCopy(msg.stmt_name)) {
    if (lookahead_.size() >= 2u && matches_exec0(lookahead_[0]) &&
        matches_sync(lookahead_[1])) {
      lookahead_.pop_front();
      lookahead_.pop_front();
      co_return co_await ExecuteFusedBindExecuteSync(msg,
                                                     /*with_describe=*/false);
    }

    if (lookahead_.size() >= 3u && matches_desc_p(lookahead_[0]) &&
        matches_exec0(lookahead_[1]) && matches_sync(lookahead_[2])) {
      lookahead_.pop_front();
      lookahead_.pop_front();
      lookahead_.pop_front();
      co_return co_await ExecuteFusedBindExecuteSync(msg,
                                                     /*with_describe=*/true);
    }
  }

  Status st = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return session_->BindWithDecoder(
            msg.portal_name, msg.stmt_name,
            [&](std::span<const LogicalType> param_types,
                size_t result_column_count, const TimeZoneSpec* tz) {
              return wire_detail::DecodeBindParams(
                  param_types, result_column_count, msg.param_formats,
                  msg.param_values, msg.result_formats, tz);
            });
      });
  if (ShouldTerminateForStatus(st) && co_await TerminateIfFatal(st)) {
    co_return false;
  }
  if (!st.ok()) {
    co_return co_await EmitExtendedError(st);
  }
  wire_async::AppendBindComplete(*stream_);
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const DescribeMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_describe", KV("conn_id", conn_id_),
           KV("target", msg.target), KV("name", msg.name));

  auto desc_res = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return (msg.target == 'S') ? session_->DescribeStatement(msg.name)
                                   : session_->DescribePortal(msg.name);
      });
  if (ShouldTerminateForStatus(desc_res.status()) &&
      co_await TerminateIfFatal(desc_res.status())) {
    co_return false;
  }
  if (!desc_res.ok()) {
    co_return co_await EmitExtendedError(desc_res.status());
  }

  const StatementDescription& desc = desc_res.value();
  if (msg.target == 'S') {
    if (Status param_st =
            wire_async::AppendParameterDescription(*stream_, desc.param_types);
        !param_st.ok()) {
      co_return false;
    }
  }

  if (desc.returns_rows) {
    wire_async::AppendRowDescription(*stream_, desc.columns);
  } else {
    wire_async::AppendNoData(*stream_);
  }
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const ExecuteMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_execute", KV("conn_id", conn_id_),
           KV("portal", msg.portal_name), KV("max_rows", msg.max_rows));

  if (session_->IsPortalCopy(msg.portal_name)) {
    auto start_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
        /*fair_key=*/0, /*bypass_queue_cap=*/false,
        [&]() { return session_->StartPortalCopy(msg.portal_name); });
    if (ShouldTerminateForStatus(start_res.status()) &&
        co_await TerminateIfFatal(start_res.status())) {
      co_return false;
    }
    if (!start_res.ok()) {
      co_return co_await EmitExtendedError(start_res.status());
    }
    const copy::CopyStartInfo info = start_res.value();
    const SimpleStmtOutcome outcome =
        (info.mode == copy::CopyProtocolMode::COPY_IN)
            ? co_await RunCopyInLoop(info, /*is_extended=*/true)
            : co_await RunCopyOutLoop(info, /*is_extended=*/true);
    co_return outcome != SimpleStmtOutcome::DISCONNECT;
  }

  uint64_t rows_fetched = 0;
  bool is_first_batch = true;
  const uint64_t portal_fair_key = scheduler_.NextFairKey();

  // Stream bounded wire-encoded batches from `CooperativeScheduler` -> Asio
  // `async_write` so large `Execute(max_rows=0)` or large `max_rows` fetches
  // apply genuine TCP backpressure without materializing full result sets in
  // server RAM.
  while (true) {
    wire_detail::PgWireBatchSink sink;
    const bool batch_is_first = is_first_batch;

    // Dispatch continuation batches (`!batch_is_first`) — and subsequent
    // cursor-style `Execute` calls on any already-open suspended portal
    // (`HasActivePortalStream`, whether still at `L0_OLTP` or already demoted
    // to `L1_INTERACTIVE`/`L2_OLAP`) — at `PortalWorkloadTier(msg.portal_name)`
    // with `bypass_queue_cap = true` so active cursors never abort mid-stream
    // with `53300` and never hijack `L0_TXN_CONTROL`.
    const bool active_portal_stream =
        session_->HasActivePortalStream(msg.portal_name);
    const WorkloadTier portal_tier =
        session_->PortalWorkloadTier(msg.portal_name);
    WorkloadTier dispatch_tier = CurrentTaskTier();
    bool bypass_cap = false;
    uint64_t fair_key = 0;
    if (!batch_is_first || active_portal_stream) {
      dispatch_tier = portal_tier;
      bypass_cap = true;
      fair_key = portal_fair_key;
    }

    auto batch_res =
        co_await RunOnScheduler(scheduler_, inflight_tracker_, io_counters_,
                                dispatch_tier, fair_key, bypass_cap, [&]() {
                                  return session_->ExecutePortalBatch(
                                      msg.portal_name, msg.max_rows,
                                      batch_is_first, &rows_fetched, sink);
                                });
    is_first_batch = false;

    if (ShouldTerminateForStatus(batch_res.status()) &&
        co_await TerminateIfFatal(batch_res.status())) {
      co_return false;
    }
    if (!batch_res.ok()) {
      if (!batch_is_first ||
          batch_res.status().sql_state() == SqlState::TOO_MANY_CONNECTIONS) {
        co_await RunControlCleanupOnScheduler(
            scheduler_, inflight_tracker_,
            [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      }
      co_return co_await EmitExtendedError(batch_res.status());
    }

    const StreamBatchStatus& status = batch_res.value();
    if (status.empty_query) {
      wire_async::AppendEmptyQueryResponse(*stream_);
      if (!stream_->ShouldFlushOutput()) {
        co_return true;
      }
      co_return (co_await stream_->Flush()).ok();
    }

    if (status.finished && NeedsTimeZoneSync() &&
        !co_await SyncReportedTimeZone()) {
      // Sync `ParameterStatus('TimeZone', ...)` strictly BEFORE flushing the
      // final `CommandComplete` frame so drivers observe the updated GUC ahead
      // of completion (matching PostgreSQL and `SimpleQueryMsg`).
      co_return false;
    }

    const std::string wire_bytes = sink.TakeWireBytes();
    if (!wire_bytes.empty()) {
      wire_async::AppendRawBytes(*stream_, wire_bytes);
    }

    if (status.finished) {
      if (!stream_->ShouldFlushOutput()) {
        co_return true;
      }
      if (!(co_await stream_->Flush()).ok()) {
        co_await RunControlCleanupOnScheduler(
            scheduler_, inflight_tracker_,
            [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
        co_return false;
      }
      co_return true;
    }

    // Flush intermediate batch immediately before pulling batch `k+1` to
    // preserve real TCP kernel send-buffer backpressure.
    if (stream_->HasBufferedOutput() && !(co_await stream_->Flush()).ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [&]() { session_->AbortActivePortalExecute(msg.portal_name); });
      co_return false;
    }
  }
}

asio::awaitable<bool> PgConnection::Handle(const CloseMsg& msg) {
  RSQL_LOG(SQL, TRACE, "wire_close", KV("conn_id", conn_id_),
           KV("target", msg.target), KV("name", msg.name));

  Status st = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return (msg.target == 'S') ? session_->CloseStatement(msg.name)
                                   : session_->ClosePortal(msg.name);
      });
  if (ShouldTerminateForStatus(st) && co_await TerminateIfFatal(st)) {
    co_return false;
  }
  if (!st.ok()) {
    co_return co_await EmitExtendedError(st);
  }
  wire_async::AppendCloseComplete(*stream_);
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const FlushMsg& /*msg*/) {
  if (!stream_->HasBufferedOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const SyncMsg& /*msg*/) {
  session_->Sync();
  const char txn_status = session_->TransactionStatusChar();
  RSQL_LOG(SQL, TRACE, "wire_sync", KV("conn_id", conn_id_),
           KV("txn_state", txn_status));
  AppendNotificationsAndReadyForQuery(txn_status);
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const SimpleQueryMsg& msg) {
  // Single-Hop Simple Query Fusion:
  //   Parse + start statement #1 + (for streaming `SELECT`/`RETURNING`) pull
  //   and wire-encode the first bounded batch inside ONE `CooperativeScheduler`
  //   task. Single-statement OLTP point `SELECT` and DML complete in 1 hop;
  //   multi-batch large `SELECT`s and multi-statement scripts reuse the exact
  //   same `DrainSimpleStatement` flow below.
  wire_detail::PgWireBatchSink first_sink;
  auto first_res = co_await RunOnScheduler(
      scheduler_, inflight_tracker_, io_counters_, TaskTierForSql(msg.query),
      /*fair_key=*/0, /*bypass_queue_cap=*/false, [&]() {
        return session_->ExecuteSimpleQueryFirstStep(msg.query, first_sink);
      });
  if (ShouldTerminateForStatus(first_res.status()) &&
      co_await TerminateIfFatal(first_res.status())) {
    co_return false;
  }

  if (!first_res.ok()) {
    co_return co_await EmitSimpleErrorAndReady(first_res.status());
  }

  SimpleFirstStepResult first = std::move(first_res).value();
  bool has_more_statements = first.has_more_statements;

  if (first.empty_query) {
    wire_async::AppendEmptyQueryResponse(*stream_);
    if (stream_->ShouldFlushOutput() && !(co_await stream_->Flush()).ok()) {
      co_return false;
    }
    has_more_statements = false;
  } else if (!first.done) {
    SimpleStatementStart stmt1;
    stmt1.is_streaming = first.is_streaming;
    stmt1.copy_start = first.copy_start;
    stmt1.columns = std::move(first.columns);
    stmt1.non_streaming_result = std::move(first.non_streaming_result);

    const SimpleStmtOutcome outcome = co_await DrainSimpleStatement(
        stmt1, first_sink.TakeWireBytes(), first.first_batch,
        /*has_pre_pulled_first_batch=*/true);
    if (outcome == SimpleStmtOutcome::DISCONNECT) {
      co_return false;
    }
    if (outcome == SimpleStmtOutcome::HANDLED_ERROR) {
      co_return true;
    }
  }

  // Continuation loop strictly for multi-statement Simple Query scripts
  // (`has_more_statements == true`), terminating immediately on the last
  // statement with zero trailing empty EOF hop. Uses `bypass_queue_cap = true`
  // because the client's Simple Query message is already admitted in-flight.
  while (has_more_statements) {
    auto start_res = co_await RunOnScheduler(
        scheduler_, inflight_tracker_, io_counters_, CurrentTaskTier(),
        /*fair_key=*/0, /*bypass_queue_cap=*/true,
        [&]() { return session_->StartNextSimpleStatement(); });
    if (ShouldTerminateForStatus(start_res.status()) &&
        co_await TerminateIfFatal(start_res.status())) {
      co_return false;
    }

    if (!start_res.ok()) {
      co_await RunControlCleanupOnScheduler(
          scheduler_, inflight_tracker_,
          [this]() { session_->AbortSimpleQueryStream(); });
      co_return co_await EmitSimpleErrorAndReady(start_res.status());
    }

    const SimpleStatementStart& start = start_res.value();
    has_more_statements = start.has_more_statements;
    if (start.empty_query) {
      wire_async::AppendEmptyQueryResponse(*stream_);
      if (stream_->ShouldFlushOutput() && !(co_await stream_->Flush()).ok()) {
        co_return false;
      }
      break;
    }
    if (start.done) {
      break;
    }

    const SimpleStmtOutcome outcome = co_await DrainSimpleStatement(
        start, /*first_wire_bytes=*/{}, StreamBatchStatus{},
        /*has_pre_pulled_first_batch=*/false);
    if (outcome == SimpleStmtOutcome::DISCONNECT) {
      co_return false;
    }
    if (outcome == SimpleStmtOutcome::HANDLED_ERROR) {
      co_return true;
    }
  }

  AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

asio::awaitable<bool> PgConnection::Handle(const UnknownMsg& msg) {
  const std::string formatted = FormatWireMessageType(msg.type);
  RSQL_LOG(SQL, WARN, "wire_unknown_message", KV("conn_id", conn_id_),
           KV("peer", peer_addr_), KV("type", formatted));

  const Status unsupported = Status::Errorf(
      SqlState::FEATURE_NOT_SUPPORTED,
      "unsupported PostgreSQL frontend message type {}", formatted);
  wire_async::AppendErrorResponse(*stream_, unsupported);
  AppendNotificationsAndReadyForQuery(session_->TransactionStatusChar());
  if (!stream_->ShouldFlushOutput()) {
    co_return true;
  }
  co_return (co_await stream_->Flush()).ok();
}

}  // namespace rocksql
