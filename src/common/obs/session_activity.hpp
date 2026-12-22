#pragma once

// =============================================================================
// common/obs/session_activity.hpp — Cancellation, Timeouts & pg_stat_activity
// =============================================================================
//
// Houses the acyclic core coordination primitives shared across `catalog/`,
// `execution/`, `function/`, and `server/`:
//   1. PostgreSQL duration parsing/formatting (`ParsePgTimeoutMs` and
//      `FormatPgTimeoutMs`) bounded to `[0, kMaxPgTimeoutMs]` (`INT32_MAX`).
//   2. PostgreSQL 2000-01-01 epoch timestamp helper (`CurrentPgTimestampUsecs`)
//      aligned 1:1 with `common/types/value.cpp`.
//   3. `SessionActivity`: lock-free atomic cancellation & statement-deadline
//      state checked on the execution hot path, paired with zero-polling
//      condition-variable sleep (`SleepUntilInterruptible`) and mutex-protected
//      `pg_stat_activity` metadata + wakeup hooks.
//   4. `SessionRegistry`: thread-safe live session index supporting wire
//      `CancelRequest` secret validation (`CancelBySecret`), SQL
//      `pg_cancel_backend` / `pg_terminate_backend`, graceful server shutdown
//      (`CancelAllForShutdown`), and sorted `pg_stat_activity` snapshots.
//
// Lock Hierarchy & Deadlock-Freedom:
//   - `SessionActivity::mu_` and `SessionRegistry::mu_` are strict leaf locks.
//   - `SessionRegistry` NEVER holds `SessionRegistry::mu_` while invoking
//     `SessionActivity` methods (`RequestCancel`, `RequestTerminate`,
//     `Snapshot`), and `SessionActivity` NEVER holds `SessionActivity::mu_`
//     while invoking external `wait_cancel_cb_` or `on_terminate_` callbacks.
// =============================================================================

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/timezone.hpp"

namespace rocksql {

// Maximum timeout accepted by PostgreSQL millisecond-based timeout GUCs
// (`statement_timeout`, `idle_in_transaction_session_timeout`), matching PG's
// `INT_MAX` millisecond ceiling (~24.85 days).
inline constexpr uint64_t kMaxPgTimeoutMs = 2147483647ULL;

// PostgreSQL DATE/TIMESTAMP epoch is `2000-01-01 00:00:00 UTC`, which sits
// exactly `kPgEpochUnixSec` seconds (10,957 days) after Unix epoch.
inline constexpr int64_t kPgUnixEpochOffsetUsecs =
    kPgEpochUnixSec * kUsecsPerSec;

// Returns the current UTC wall-clock time as microseconds relative to the
// PostgreSQL epoch (`2000-01-01 00:00:00 UTC`).
[[nodiscard]] int64_t CurrentPgTimestampUsecs() noexcept;

// Returns monotonic `steady_clock` nanoseconds since clock epoch.
[[nodiscard]] int64_t NowSteadyNs() noexcept;

// Parses a PostgreSQL timeout GUC string into milliseconds:
//   - Trims leading/trailing ASCII whitespace.
//   - Accepts bare unsigned integers (milliseconds) or `<digits>[ws]<unit>`
//     with case-insensitive units `ms`, `s`, `min`, `h`, `d`.
//   - Rejects empty inputs, negative/non-integer values, unknown units, and
//     values exceeding `kMaxPgTimeoutMs` with `SqlState::INVALID_PARAMETER_VALUE`
//     (`22023`).
[[nodiscard]] Result<uint64_t> ParsePgTimeoutMs(std::string_view raw);

// Formats a millisecond timeout in canonical PostgreSQL `SHOW` representation:
// `0` -> `"0"`, exact days -> `"<N>d"`, exact hours -> `"<N>h"`, exact
// minutes -> `"<N>min"`, exact seconds -> `"<N>s"`, otherwise `"<N>ms"`.
[[nodiscard]] std::string FormatPgTimeoutMs(uint64_t ms);

// Reason a statement or session was interrupted.
enum class CancelReason : uint8_t {
  NONE = 0,
  USER_CANCEL = 1,
  STATEMENT_TIMEOUT = 2,
  TERMINATE = 3,
};

// Immutable value-copy snapshot of one active session for `pg_stat_activity`.
struct SessionActivitySnapshot {
  uint32_t pid = 0;
  std::string user;
  std::string database;
  std::string application_name;
  std::string client_addr;
  std::string state;
  std::string query;
  int64_t backend_start_pg_usecs = 0;
  std::optional<int64_t> xact_start_pg_usecs;
  std::optional<int64_t> query_start_pg_usecs;
  int64_t state_change_pg_usecs = 0;
  std::optional<int64_t> backend_xid;
  std::optional<std::string> wait_event_type;
  std::optional<std::string> wait_event;
  std::optional<std::string> workload_tier;
  std::optional<int64_t> backend_xmin;
};

// Per-session cooperative cancellation, timeout, wakeup, and observability
// state shared between `Session`, `ExecContext`, `LockManager`, `PgConnection`,
// and `SessionRegistry`.
class SessionActivity {
 public:
  explicit SessionActivity(uint32_t pid, uint32_t secret_key = 0,
                           std::string user = "rocksql",
                           std::string database = "rocksql",
                           std::string application_name = {},
                           std::string client_addr = {});

  ~SessionActivity() = default;

  SessionActivity(const SessionActivity&) = delete;
  SessionActivity& operator=(const SessionActivity&) = delete;
  SessionActivity(SessionActivity&&) = delete;
  SessionActivity& operator=(SessionActivity&&) = delete;

  // Immutable session identity & connection start timestamp.
  [[nodiscard]] uint32_t pid() const noexcept { return pid_; }
  [[nodiscard]] uint32_t secret_key() const noexcept { return secret_key_; }
  [[nodiscard]] int64_t backend_start_pg_usecs() const noexcept {
    return backend_start_pg_usecs_;
  }

  // Arms per-statement cancellation state and optional deadline (`0` = no
  // `statement_timeout`). If the session is already terminated, preserves
  // `CancelReason::TERMINATE` without losing termination across a concurrent
  // `RequestTerminate()`.
  void BeginStatementExecution(uint64_t statement_timeout_ms) noexcept;

  // Disarms statement execution, clears the deadline, and resets `cancel_reason_`
  // to `NONE` unless the session has been terminated.
  void EndStatementExecution() noexcept;

  // Lock-free hot-path cancellation & timeout check.
  // Performs ONLY atomic loads (zero clock syscalls) when `statement_timeout`
  // is disabled (`statement_deadline_ns_ == 0`).
  [[nodiscard]] Status CheckCancelled() const noexcept;

  // Returns the armed statement deadline in `steady_clock` nanoseconds, or `0`
  // if `statement_timeout` is disabled for the current statement.
  [[nodiscard]] int64_t StatementDeadlineNs() const noexcept {
    return statement_deadline_ns_.load(std::memory_order_acquire);
  }

  // Returns true once `RequestTerminate()` or `MarkTerminated()` has been
  // called on this session.
  [[nodiscard]] bool IsTerminated() const noexcept {
    return terminated_.load(std::memory_order_acquire);
  }

  // Requests cancellation of the currently active statement (`USER_CANCEL`).
  // Ignored when no statement is active (`query_active_ == false`), matching
  // PostgreSQL's behavior where idle cancel requests are harmless no-ops.
  // Never downgrades `TERMINATE`. Wakes `cancel_cv_` and invokes any registered
  // `wait_cancel_cb_` strictly outside `mu_`.
  void RequestCancel() noexcept;

  // Marks the session permanently terminated (`TERMINATE`), wakes `cancel_cv_`,
  // and invokes any registered `wait_cancel_cb_` and `on_terminate_` strictly
  // outside `mu_`.
  void RequestTerminate();

  // Marks the session terminated locally (e.g., on `idle_in_transaction`
  // timeout) and notifies `cancel_cv_` without firing external wire hooks.
  void MarkTerminated() noexcept;

  // Zero-polling interruptible sleep until `wake_at` or the active
  // `statement_deadline_ns_` (whichever arrives earlier), waking immediately on
  // `RequestCancel()` or `RequestTerminate()`.
  [[nodiscard]] Status SleepUntilInterruptible(
      std::chrono::steady_clock::time_point wake_at) const;

  // Installs or clears the callback used by contended wait sites (such as
  // `LockManager`) to wake condition variables immediately upon cancel/terminate.
  void SetWaitCancelCallback(std::function<void()> cb);
  void ClearWaitCancelCallback() noexcept;

  // Installs or clears the callback invoked on `RequestTerminate()` (e.g. to
  // wake an idle Asio coroutine waiting in `PgConnection::Serve`).
  void SetTerminateCallback(std::function<void()> cb);
  void ClearTerminateCallback() noexcept;

  // Zero-allocation atomic wait-event, workload-tier, and snapshot-horizon
  // updaters for `pg_catalog.pg_stat_activity`. `type`, `event`, and `tier`
  // MUST point to static string literals (or `nullptr` to clear).
  void SetWaitEvent(const char* type, const char* event) noexcept;
  void ClearWaitEvent() noexcept;

  [[nodiscard]] const char* wait_event_type() const noexcept {
    return wait_event_type_.load(std::memory_order_acquire);
  }

  [[nodiscard]] const char* wait_event() const noexcept {
    return wait_event_.load(std::memory_order_acquire);
  }

  void SetWorkloadTier(const char* tier) noexcept {
    workload_tier_.store(tier, std::memory_order_release);
  }

  [[nodiscard]] const char* workload_tier() const noexcept {
    return workload_tier_.load(std::memory_order_acquire);
  }

  void SetBackendXmin(uint64_t read_ts) noexcept {
    backend_xmin_.store(read_ts, std::memory_order_release);
  }

  [[nodiscard]] uint64_t backend_xmin() const noexcept {
    return backend_xmin_.load(std::memory_order_acquire);
  }

  // Metadata updaters protected by `mu_` for `pg_catalog.pg_stat_activity`.
  void SetApplicationName(std::string app_name);
  void UpdateStateAndQuery(std::string_view state,
                           std::optional<std::string_view> query = std::nullopt,
                           bool update_query_start = true,
                           int64_t now_pg_usecs = 0);
  void OnTransactionStart(uint64_t backend_xid = 0, uint64_t backend_xmin = 0,
                          int64_t now_pg_usecs = 0);
  void OnTransactionEnd();

  // Returns a consistent point-in-time copy of all `pg_stat_activity` fields.
  [[nodiscard]] SessionActivitySnapshot Snapshot() const;

 private:
  const uint32_t pid_;
  const uint32_t secret_key_;
  const int64_t backend_start_pg_usecs_;

  // Lock-free atomic hot-path state.
  std::atomic<uint8_t> cancel_reason_{static_cast<uint8_t>(CancelReason::NONE)};
  std::atomic<int64_t> statement_deadline_ns_{0};
  std::atomic<bool> query_active_{false};
  std::atomic<bool> terminated_{false};

  // Lock-free zero-allocation observability pointers/watermarks (`const char*`
  // values must have static storage duration). `wait_event_*_` are `mutable`
  // so `SleepUntilInterruptible() const` can publish `("Timeout", "PgSleep")`.
  mutable std::atomic<const char*> wait_event_type_{nullptr};
  mutable std::atomic<const char*> wait_event_{nullptr};
  std::atomic<const char*> workload_tier_{nullptr};
  std::atomic<uint64_t> backend_xmin_{0};

  // Leaf mutex protecting `pg_stat_activity` metadata, `cancel_cv_`, and
  // wakeup callback slots. Never held while invoking callbacks.
  mutable std::mutex mu_;
  mutable std::condition_variable cancel_cv_;

  std::string user_;
  std::string database_;
  std::string application_name_;
  std::string client_addr_;
  std::string state_;
  std::string query_;
  std::optional<int64_t> xact_start_pg_usecs_;
  std::optional<int64_t> query_start_pg_usecs_;
  int64_t state_change_pg_usecs_ = 0;
  std::optional<int64_t> backend_xid_;

  std::function<void()> wait_cancel_cb_;
  std::function<void()> on_terminate_;
};

// RAII guard that publishes an atomic `(wait_event_type, wait_event)` pair on
// `SessionActivity` for the lifetime of a blocking or throttled wait, saving
// and restoring any enclosing wait event so nested waits remain exact.
//
// Zero heap allocation, zero mutex acquisition on entry or exit.
class ScopedWaitEvent {
 public:
  ScopedWaitEvent(SessionActivity* activity, const char* type,
                  const char* event) noexcept
      : activity_(activity) {
    if (activity_ != nullptr) {
      prev_type_ = activity_->wait_event_type();
      prev_event_ = activity_->wait_event();
      activity_->SetWaitEvent(type, event);
    }
  }

  ~ScopedWaitEvent() noexcept {
    if (activity_ != nullptr) {
      activity_->SetWaitEvent(prev_type_, prev_event_);
    }
  }

  ScopedWaitEvent(const ScopedWaitEvent&) = delete;
  ScopedWaitEvent& operator=(const ScopedWaitEvent&) = delete;
  ScopedWaitEvent(ScopedWaitEvent&&) = delete;
  ScopedWaitEvent& operator=(ScopedWaitEvent&&) = delete;

 private:
  SessionActivity* activity_ = nullptr;
  const char* prev_type_ = nullptr;
  const char* prev_event_ = nullptr;
};

// RAII guard that registers a wait-wakeup callback on `activity` before a
// contended wait and unconditionally clears it when leaving scope.
class ScopedWaitCancelCallback {
 public:
  ScopedWaitCancelCallback(SessionActivity* activity, std::function<void()> cb)
      : activity_(activity) {
    if (activity_ != nullptr) {
      activity_->SetWaitCancelCallback(std::move(cb));
    }
  }

  ~ScopedWaitCancelCallback() {
    if (activity_ != nullptr) {
      activity_->ClearWaitCancelCallback();
    }
  }

  ScopedWaitCancelCallback(const ScopedWaitCancelCallback&) = delete;
  ScopedWaitCancelCallback& operator=(const ScopedWaitCancelCallback&) = delete;
  ScopedWaitCancelCallback(ScopedWaitCancelCallback&&) = delete;
  ScopedWaitCancelCallback& operator=(ScopedWaitCancelCallback&&) = delete;

 private:
  SessionActivity* activity_ = nullptr;
};

// Thread-safe registry of all live `SessionActivity` instances owned by
// `Database`. Used by wire `CancelRequest`, `pg_cancel_backend()`,
// `pg_terminate_backend()`, `pg_stat_activity`, and `PgServer::Stop()`.
class SessionRegistry {
 public:
  SessionRegistry() = default;
  ~SessionRegistry() = default;

  SessionRegistry(const SessionRegistry&) = delete;
  SessionRegistry& operator=(const SessionRegistry&) = delete;
  SessionRegistry(SessionRegistry&&) = delete;
  SessionRegistry& operator=(SessionRegistry&&) = delete;

  // Allocates a monotonic PID starting at `1'000'000` for embedded sessions
  // (keeping embedded PIDs cleanly disjoint from TCP wire PIDs starting at
  // `1000`).
  [[nodiscard]] uint32_t AllocateEmbeddedPid() noexcept {
    return next_embedded_pid_.fetch_add(1, std::memory_order_relaxed);
  }

  void Register(std::shared_ptr<SessionActivity> activity);
  void Unregister(uint32_t pid);

  // Validates `secret_key != 0 && activity->secret_key() == secret_key` and
  // invokes `RequestCancel()` strictly outside `mu_`.
  [[nodiscard]] bool CancelBySecret(uint32_t pid, uint32_t secret_key);

  // Cancels or terminates a live session by `pid`, invoking `SessionActivity`
  // methods strictly outside `mu_`. Returns false if `pid` is not registered.
  [[nodiscard]] bool CancelByPid(uint32_t pid);
  [[nodiscard]] bool TerminateByPid(uint32_t pid);

  // Snapshots all live sessions under `mu_` and calls `RequestTerminate()` on
  // each outside `mu_` so active queries and blocked lock waiters abort rapidly
  // during server shutdown.
  void CancelAllForShutdown();

  // Returns snapshots of all registered sessions sorted by `pid` ascending,
  // taking snapshots outside `SessionRegistry::mu_` to preserve leaf-lock
  // ordering.
  [[nodiscard]] std::vector<SessionActivitySnapshot> Snapshot() const;

  [[nodiscard]] size_t Count() const;

 private:
  std::atomic<uint32_t> next_embedded_pid_{1'000'000};
  mutable std::mutex mu_;
  std::unordered_map<uint32_t, std::shared_ptr<SessionActivity>> sessions_;
};

}  // namespace rocksql
