#pragma once

// =============================================================================
// server/wire/pg_connection.hpp — Async C++20 Coroutine PostgreSQL v3 Connection
// =============================================================================
//
// Encapsulates the full PostgreSQL v3 startup handshake and Simple/Extended
// Query message loop for a single connected client as an Asio C++20 coroutine
// (`asio::awaitable<void>`):
//   - Network reads and writes suspend non-blockingly on the Asio I/O reactor.
//   - Blocking SQL / RocksDB / catalog `Session` calls are offloaded to the
//     shared core-aligned `CooperativeScheduler` via `co_await`, keeping the
//     I/O reactor responsive while applying MLFQ tier discipline:
//       * `L0_TXN_CONTROL` (bypasses queue cap): explicit transaction control,
//         `IN_TXN`/`FAILED_TXN` new statements, in-transaction protocol steps
//         (`Parse`/`Bind`/`Describe`/`Close`), and disconnect/timeout cleanup.
//       * `L0_OLTP`: idle queries.
//       * Streaming continuations (batches 2..N in Simple Query and Extended
//         Execute): dispatched at the stream's actual demoted `WorkloadTier`
//         (`ActiveStreamWorkloadTier()` / `PortalWorkloadTier()`) with
//         `bypass_queue_cap = true` so active streams never abort mid-stream
//         with `53300` and never hijack `L0_TXN_CONTROL`.
// =============================================================================

#include <asio/awaitable.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "runtime/cooperative_scheduler.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/pg_wire_async.hpp"
#include "server/wire/wire_codec.hpp"

namespace rocksql {

class Database;
class Session;

// Lightweight lock-free reference-counted barrier tracking in-flight wire tasks
// posted onto a borrowed `CooperativeScheduler`. Allows `PgServer::Stop()` to
// wait until every worker lambda has exited `asio::post(io_exec, ...)` and
// released all handles to `io_ctx_` without stopping `Database`'s shared
// scheduler.
//
// Concurrency invariant:
//   - `Enter()` / `Leave()` are lock-free on the query hot path: `Leave()`
//     acquires `mu_` ONLY when `inflight_` transitions `1 -> 0` while
//     `WaitDrained()` is actively waiting (`waiting_ == true`).
//   - `seq_cst` ordering on `Leave()`'s `fetch_sub` / `waiting_.load` paired
//     with `WaitDrained()`'s `waiting_.store(true)` / `inflight_.load` closes
//     the StoreLoad Dekker window so `WaitDrained()` can never miss the final
//     `1 -> 0` wakeup on x86-64 or ARM64 (`RCpc`).
class InflightWireTaskTracker {
 public:
  void Enter() noexcept { inflight_.fetch_add(1, std::memory_order_relaxed); }

  void Leave() noexcept {
    if (inflight_.fetch_sub(1, std::memory_order_seq_cst) == 1 &&
        waiting_.load(std::memory_order_seq_cst)) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_.notify_all();
    }
  }

  void WaitDrained() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    waiting_.store(true, std::memory_order_seq_cst);
    cv_.wait(lk, [this]() {
      return inflight_.load(std::memory_order_seq_cst) == 0;
    });
    waiting_.store(false, std::memory_order_relaxed);
  }

 private:
  std::atomic<uint64_t> inflight_{0};
  std::atomic<bool> waiting_{false};
  std::mutex mu_;
  std::condition_variable cv_;
};

class PgConnection {
 public:
  // Runs the full PostgreSQL v3 startup handshake (or silent `CancelRequest`
  // dispatch) and message loop on `stream` until `'X'` (Terminate), clean EOF,
  // I/O error, idle-in-transaction timeout (`25P03`), administrator termination
  // (`57P01`), or `stop_requested` becomes true. Offloads blocking `Session`
  // operations onto `scheduler`.
  static asio::awaitable<void> Serve(
      std::shared_ptr<wire_async::AsyncStream> stream, uint32_t backend_pid,
      uint32_t secret_key, std::string peer_addr, Database* db,
      CooperativeScheduler& scheduler, const std::atomic<bool>& stop_requested,
      std::shared_ptr<InflightWireTaskTracker> inflight_tracker = nullptr,
      std::shared_ptr<wire_async::WireIoCounters> io_counters = nullptr);

 private:
  PgConnection(
      std::shared_ptr<wire_async::BufferedAsyncStream> stream, uint32_t conn_id,
      std::string peer_addr, std::unique_ptr<Session> session,
      CooperativeScheduler& scheduler, const std::atomic<bool>& stop_requested,
      std::shared_ptr<InflightWireTaskTracker> inflight_tracker,
      std::shared_ptr<wire_async::WireIoCounters> io_counters) noexcept;

  // Classifies the connection's next `Session` call for `CooperativeScheduler`:
  // active/aborted explicit transactions (`IN_TXN` / `FAILED_TXN`) may hold
  // row, schema, or SSI locks and therefore dispatch at `L0_TXN_CONTROL` (while
  // their `QueryExecutionBudget` still starts at `L0_OLTP` and demotes in
  // 5ms/4096 rows if heavy); idle sessions dispatch at `L0_OLTP`.
  [[nodiscard]] WorkloadTier CurrentTaskTier() const noexcept;

  // Classifies a new Simple Query SQL payload: returns `L0_TXN_CONTROL` when
  // the session is in `IN_TXN`/`FAILED_TXN` OR the leading command is explicit
  // transaction control (`COMMIT`, `ROLLBACK`, `ABORT`, `END`, `SAVEPOINT`,
  // `RELEASE`), else `L0_OLTP`.
  [[nodiscard]] WorkloadTier TaskTierForSql(
      std::string_view sql) const noexcept;

  // Emits one `ErrorResponse` ('E') and enters Extended Query skip-until-Sync
  // mode; returns false iff writing to the client socket fails.
  [[nodiscard]] asio::awaitable<bool> EmitExtendedError(const Status& err);

  // Emits `TimeZone` sync, `ErrorResponse` ('E'), and `ReadyForQuery` ('Z')
  // for a Simple Query failure; returns false iff writing to the socket fails.
  [[nodiscard]] asio::awaitable<bool> EmitSimpleErrorAndReady(
      const Status& err);

  enum class SimpleStmtOutcome {
    OK,
    HANDLED_ERROR,
    DISCONNECT,
  };

  // Drains a single Simple Query statement (non-streaming result, streaming
  // `RowDescription` + batches, or wire `COPY IN`/`COPY OUT` sub-protocol)
  // shared identically by statement #1 and statements #2..N. When
  // `has_pre_pulled_first_batch` is true, the first batch bytes reside in
  // `batch_sink_` (written strictly on the worker before returning to the
  // reactor) and are drained directly before issuing batch 2.
  [[nodiscard]] asio::awaitable<SimpleStmtOutcome> DrainSimpleStatement(
      const SimpleStatementStart& stmt, StreamBatchStatus first_status,
      bool has_pre_pulled_first_batch);

  // Reads the next frontend message, draining `lookahead_` strictly before
  // reading from `stream_`.
  [[nodiscard]] asio::awaitable<Result<FrontendMessage>> ReadNextMessage();

  // Executes the PostgreSQL v3 `COPY IN` (`'G'` -> `'d'*` -> `'c'|'f'`) and
  // `COPY OUT` (`'H'` -> `'d'*` -> `'c'`) sub-protocol loops for both Simple
  // Query (`is_extended == false`) and Extended Query (`is_extended == true`).
  // Never emits `ReadyForQuery` ('Z') on success; callers control `'Z'`.
  [[nodiscard]] asio::awaitable<SimpleStmtOutcome> RunCopyInLoop(
      const copy::CopyStartInfo& info, bool is_extended);
  [[nodiscard]] asio::awaitable<SimpleStmtOutcome> RunCopyOutLoop(
      const copy::CopyStartInfo& info, bool is_extended);

  // Emits `ParameterStatus('TimeZone', ...)` ('S') whenever `session_`'s
  // effective `TimeZone` changed (via `SET`, `RESET`, `ROLLBACK`, or savepoint
  // rollback), keeping wire drivers (`psql`/`psycopg`/JDBC) synchronized.
  // Callers guard the coroutine invocation with `NeedsTimeZoneSync()` so the
  // steady-state hot path allocates zero coroutine frames.
  [[nodiscard]] bool NeedsTimeZoneSync() const noexcept;
  [[nodiscard]] asio::awaitable<bool> SyncReportedTimeZone();

  // Drains queued `LISTEN / NOTIFY` messages and appends PostgreSQL v3
  // `NotificationResponse` ('A') frames to `stream_->write_buf()` strictly
  // when the session is `IDLE`.
  void AppendPendingNotificationsIfIdle();

  // Appends queued `'A'` frames (when `txn_status == 'I'`) strictly BEFORE
  // `ReadyForQuery` ('Z') into `stream_->write_buf()`.
  void AppendNotificationsAndReadyForQuery(char txn_status);

  // Appends queued `'A'` frames (when `txn_status == 'I'`) + `ReadyForQuery`
  // ('Z') and flushes if `write_buf_` exceeds the outbound threshold.
  [[nodiscard]] asio::awaitable<bool> SendNotificationsAndReadyForQuery(
      char txn_status);

  // Drains queued `'A'` frames (when `IDLE`) and flushes immediately to the
  // socket so idle listeners receive notifications in real time.
  [[nodiscard]] asio::awaitable<bool> FlushPendingNotificationsIfIdle();

  // Checks after a `scheduler_` operation whether `25P03` (idle-in-txn
  // timeout) or `57P01` / `activity_->IsTerminated()` (administrator terminate)
  // occurred. Callers guard `co_await TerminateIfFatal(st)` with the inline
  // `ShouldTerminateForStatus(st)` check so normal queries skip allocating a
  // child coroutine frame while still catching self-termination when `st.ok()`.
  [[nodiscard]] bool ShouldTerminateForStatus(const Status& st) const noexcept;
  [[nodiscard]] asio::awaitable<bool> TerminateIfFatal(const Status& st);

  // Emits `FATAL 57P01` after offloading `AbortForTerminationAsync()`, sets
  // `disconnect_reason_ = "terminated"`.
  [[nodiscard]] asio::awaitable<void> EmitTerminationFatalAndAbort();

  // Offloads `session_->AbortForTermination()` onto `scheduler_` at
  // `L0_TXN_CONTROL` (with synchronous fallback only if `Stop()` has already
  // begun) so `io_thread_` never blocks on lock/spill teardown.
  [[nodiscard]] asio::awaitable<void> AbortForTerminationAsync();

  // Offloads `session_->OnIdleInTransactionTimeout()` onto `scheduler_` at
  // `L0_TXN_CONTROL` so `io_thread_` never blocks on transaction abort.
  [[nodiscard]] asio::awaitable<void> OnIdleInTransactionTimeoutAsync();

  // Validates `msg_res` (handling `PROTOCOL_VIOLATION` / fatal I/O errors and
  // termination checks) and dispatches valid frontend messages. Returns false
  // iff the connection loop should terminate (EOF, `'X'`, termination, or fatal
  // socket error).
  [[nodiscard]] asio::awaitable<bool> DispatchMessageResult(
      const Result<FrontendMessage>& msg_res,
      const std::atomic<bool>& stop_requested);

  // Per-message coroutine handlers invoked via `std::visit`:
  [[nodiscard]] asio::awaitable<bool> Handle(const EofMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const TerminateMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const SimpleQueryMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const ParseMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const BindMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const DescribeMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const ExecuteMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const CloseMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const FlushMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const SyncMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const CopyDataMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const CopyDoneMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const CopyFailMsg& msg);
  [[nodiscard]] asio::awaitable<bool> Handle(const UnknownMsg& msg);

  // Attempts to execute a buffered pipelined
  // `Bind + [Describe('P')] + Execute(max_rows=0) + Sync` sequence in a single
  // `CooperativeScheduler` hop and coalesced outbound write.
  [[nodiscard]] asio::awaitable<bool> ExecuteFusedBindExecuteSync(
      const BindMsg& msg, bool with_describe);

  std::shared_ptr<wire_async::BufferedAsyncStream> stream_;
  uint32_t conn_id_ = 0;
  std::string peer_addr_;
  std::unique_ptr<Session> session_;
  CooperativeScheduler& scheduler_;
  const std::atomic<bool>* stop_requested_ = nullptr;
  std::shared_ptr<InflightWireTaskTracker> inflight_tracker_;
  std::shared_ptr<wire_async::WireIoCounters> io_counters_;
  std::deque<Result<FrontendMessage>> lookahead_;
  // Reusable per-connection wire batch encoder. Concurrency invariant: reset
  // strictly on the reactor before `RunOnScheduler(...)`, mutated exclusively
  // by the single active worker task, and drained/reset back on the reactor
  // strictly after `co_await RunOnScheduler(...)` resumes.
  wire_detail::PgWireBatchSink batch_sink_;
  bool in_extended_error_ = false;
  std::string last_reported_timezone_ = "UTC";
  std::string_view disconnect_reason_ = "io_error";
};

}  // namespace rocksql
