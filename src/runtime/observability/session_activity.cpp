// =============================================================================
// runtime/observability/session_activity.cpp — Timeout Parsing, SessionActivity & Registry
// =============================================================================
//
// Implements PostgreSQL timeout GUC parsing/formatting, 2000-01-01 epoch UTC
// microsecond timestamps, `SessionActivity` cancellation/wakeup coordination,
// and `SessionRegistry` lock-safe dispatch.
// =============================================================================

#include "runtime/observability/session_activity.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <system_error>
#include <utility>

#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/observability/logging.hpp"
#include "common/base/text_utils.hpp"

namespace rocksql {
namespace {

constexpr bool IsAsciiWhitespace(char ch) noexcept {
  return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' ||
         ch == '\v';
}

constexpr bool IsAsciiDigit(char ch) noexcept {
  return ch >= '0' && ch <= '9';
}

std::string_view TrimAsciiWhitespace(std::string_view sv) noexcept {
  while (!sv.empty() && IsAsciiWhitespace(sv.front())) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && IsAsciiWhitespace(sv.back())) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (text_utils::ToLowerAscii(a[i]) != text_utils::ToLowerAscii(b[i])) {
      return false;
    }
  }
  return true;
}

Status StatusForCancelReason(CancelReason reason) noexcept {
  switch (reason) {
    case CancelReason::NONE:
      return Status::Ok();
    case CancelReason::USER_CANCEL:
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to user request");
    case CancelReason::STATEMENT_TIMEOUT:
      return Status::Error(SqlState::QUERY_CANCELED,
                           "canceling statement due to statement timeout");
    case CancelReason::TERMINATE:
      return Status::Error(SqlState::ADMIN_SHUTDOWN,
                           "terminating connection due to administrator command");
  }

  return Status::Error(SqlState::QUERY_CANCELED,
                       "canceling statement due to user request");
}

}  // namespace

// -----------------------------------------------------------------------------
// Epoch Timestamps & Timeout GUC Parsing / Formatting
// -----------------------------------------------------------------------------

int64_t CurrentPgTimestampUsecs() noexcept {
  const auto now_usecs = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count();
  return static_cast<int64_t>(now_usecs) - kPgUnixEpochOffsetUsecs;
}

int64_t NowSteadyNs() noexcept {
  return static_cast<int64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

Result<uint64_t> ParsePgTimeoutMs(std::string_view raw) {
  const std::string_view trimmed = TrimAsciiWhitespace(raw);
  if (trimmed.empty()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid value for parameter: \"\"");
  }

  // Reject negative signs and non-digit prefixes up front; PostgreSQL accepts
  // only non-negative integral durations in `[0, kMaxPgTimeoutMs]`.
  size_t digit_len = 0;
  while (digit_len < trimmed.size() && IsAsciiDigit(trimmed[digit_len])) {
    ++digit_len;
  }
  if (digit_len == 0) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid value for timeout parameter: \"{}\"", raw);
  }

  uint64_t base_value = 0;
  const std::string_view digits = trimmed.substr(0, digit_len);
  const auto [ptr, ec] =
      std::from_chars(digits.data(), digits.data() + digits.size(), base_value);
  if (ec != std::errc{} || ptr != digits.data() + digits.size()) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "timeout value out of range: \"{}\"", raw);
  }

  // Optional whitespace may appear between the integer and unit suffix
  // (e.g., `"5 s"` or `"100 ms"`). Trailing whitespace was already stripped.
  const std::string_view unit =
      TrimAsciiWhitespace(trimmed.substr(digit_len));

  uint64_t multiplier = 1;
  if (unit.empty() || EqualsIgnoreCaseAscii(unit, "ms")) {
    multiplier = 1ULL;
  } else if (EqualsIgnoreCaseAscii(unit, "s")) {
    multiplier = 1'000ULL;
  } else if (EqualsIgnoreCaseAscii(unit, "min")) {
    multiplier = 60'000ULL;
  } else if (EqualsIgnoreCaseAscii(unit, "h")) {
    multiplier = 3'600'000ULL;
  } else if (EqualsIgnoreCaseAscii(unit, "d")) {
    multiplier = 86'400'000ULL;
  } else {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "invalid units for timeout parameter: \"{}\"", raw);
  }

  // Check overflow and the PostgreSQL `INT32_MAX` ms ceiling prior to
  // multiplying so `base_value * multiplier` can never wrap `uint64_t`.
  if (base_value > kMaxPgTimeoutMs / multiplier) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "timeout value \"{}\" is outside valid range (0 .. {} ms)", raw,
        kMaxPgTimeoutMs);
  }

  return base_value * multiplier;
}

std::string FormatPgTimeoutMs(uint64_t ms) {
  if (ms == 0) {
    return "0";
  }

  constexpr uint64_t kMsPerDay = 86'400'000ULL;
  constexpr uint64_t kMsPerHour = 3'600'000ULL;
  constexpr uint64_t kMsPerMin = 60'000ULL;
  constexpr uint64_t kMsPerSec = 1'000ULL;

  if (ms % kMsPerDay == 0) {
    return std::to_string(ms / kMsPerDay) + "d";
  }
  if (ms % kMsPerHour == 0) {
    return std::to_string(ms / kMsPerHour) + "h";
  }
  if (ms % kMsPerMin == 0) {
    return std::to_string(ms / kMsPerMin) + "min";
  }
  if (ms % kMsPerSec == 0) {
    return std::to_string(ms / kMsPerSec) + "s";
  }
  return std::to_string(ms) + "ms";
}

// -----------------------------------------------------------------------------
// SessionActivity
// -----------------------------------------------------------------------------

SessionActivity::SessionActivity(uint32_t pid, uint32_t secret_key,
                                 std::string user, std::string database,
                                 std::string application_name,
                                 std::string client_addr)
    : pid_(pid),
      secret_key_(secret_key),
      backend_start_pg_usecs_(CurrentPgTimestampUsecs()),
      user_(user.empty() ? "rocksql" : std::move(user)),
      database_(database.empty() ? "rocksql" : std::move(database)),
      application_name_(std::move(application_name)),
      client_addr_(std::move(client_addr)),
      state_("idle"),
      state_change_pg_usecs_(backend_start_pg_usecs_) {}

void SessionActivity::BeginStatementExecution(
    uint64_t statement_timeout_ms) noexcept {
  int64_t deadline_ns = 0;
  if (statement_timeout_ms > 0) {
    const int64_t now_ns = NowSteadyNs();
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    const uint64_t timeout_ns =
        (statement_timeout_ms > static_cast<uint64_t>(kMaxI64) / 1'000'000ULL)
            ? static_cast<uint64_t>(kMaxI64)
            : statement_timeout_ms * 1'000'000ULL;

    if (now_ns >= kMaxI64 ||
        timeout_ns >= static_cast<uint64_t>(kMaxI64 - now_ns)) {
      deadline_ns = kMaxI64;
    } else {
      deadline_ns = now_ns + static_cast<int64_t>(timeout_ns);
    }

    // Reserve `0` exclusively for "statement_timeout disabled".
    if (deadline_ns <= 0) {
      deadline_ns = 1;
    }
  }

  statement_deadline_ns_.store(deadline_ns, std::memory_order_release);

  // Store `NONE` first, publish `query_active_ = true`, then re-check
  // `terminated_` under `seq_cst` so a concurrent `RequestTerminate()` can
  // never have its `TERMINATE` reason overwritten by `NONE`.
  cancel_reason_.store(static_cast<uint8_t>(CancelReason::NONE),
                       std::memory_order_seq_cst);
  query_active_.store(true, std::memory_order_seq_cst);

  if (terminated_.load(std::memory_order_seq_cst)) {
    cancel_reason_.store(static_cast<uint8_t>(CancelReason::TERMINATE),
                         std::memory_order_release);
  }
}

void SessionActivity::EndStatementExecution() noexcept {
  query_active_.store(false, std::memory_order_release);
  statement_deadline_ns_.store(0, std::memory_order_release);

  // Clear active execution observability fields so idle sessions report NULL
  // for `workload_tier`, `wait_event_type`, and `wait_event`.
  workload_tier_.store(nullptr, std::memory_order_release);
  ClearWaitEvent();

  cancel_reason_.store(static_cast<uint8_t>(CancelReason::NONE),
                       std::memory_order_seq_cst);
  if (terminated_.load(std::memory_order_seq_cst)) {
    cancel_reason_.store(static_cast<uint8_t>(CancelReason::TERMINATE),
                         std::memory_order_release);
  }
}

void SessionActivity::SetWaitEvent(const char* type,
                                   const char* event) noexcept {
  if (type == nullptr || event == nullptr || type[0] == '\0' ||
      event[0] == '\0') {
    ClearWaitEvent();
    return;
  }

  // Publish `wait_event_` before `wait_event_type_` so concurrent readers
  // acquiring `wait_event_type_` always observe a matching non-null `event`.
  wait_event_.store(event, std::memory_order_release);
  wait_event_type_.store(type, std::memory_order_release);
}

void SessionActivity::ClearWaitEvent() noexcept {
  // Clear `wait_event_type_` first so concurrent `Snapshot()` readers never
  // see a non-null type paired with a cleared null event.
  wait_event_type_.store(nullptr, std::memory_order_release);
  wait_event_.store(nullptr, std::memory_order_release);
}

Status SessionActivity::CheckCancelled() const noexcept {
  const uint8_t reason = cancel_reason_.load(std::memory_order_acquire);
  if (reason != static_cast<uint8_t>(CancelReason::NONE)) {
    return StatusForCancelReason(static_cast<CancelReason>(reason));
  }

  const int64_t deadline_ns =
      statement_deadline_ns_.load(std::memory_order_acquire);
  if (deadline_ns != 0 && NowSteadyNs() >= deadline_ns) {
    return StatusForCancelReason(CancelReason::STATEMENT_TIMEOUT);
  }

  return Status::Ok();
}

void SessionActivity::RequestCancel() noexcept {
  if (!query_active_.load(std::memory_order_acquire)) {
    return;
  }

  // Upgrade only `NONE -> USER_CANCEL`, never overwriting `TERMINATE`.
  uint8_t expected = static_cast<uint8_t>(CancelReason::NONE);
  if (!cancel_reason_.compare_exchange_strong(
          expected, static_cast<uint8_t>(CancelReason::USER_CANCEL),
          std::memory_order_acq_rel, std::memory_order_acquire)) {
    return;
  }

  std::function<void()> wait_cb;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancel_cv_.notify_all();
    wait_cb = wait_cancel_cb_;
  }

  // Invoke external wait hook strictly outside `mu_` to avoid lock inversion.
  if (wait_cb) {
    wait_cb();
  }
}

void SessionActivity::RequestTerminate() {
  terminated_.store(true, std::memory_order_seq_cst);
  cancel_reason_.store(static_cast<uint8_t>(CancelReason::TERMINATE),
                       std::memory_order_seq_cst);

  std::function<void()> wait_cb;
  std::function<void()> terminate_cb;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cancel_cv_.notify_all();
    wait_cb = wait_cancel_cb_;
    terminate_cb = on_terminate_;
  }

  // Both callbacks MUST run strictly outside `mu_` so callers can safely wake
  // `LockManager` or post onto an Asio executor without nesting locks.
  if (wait_cb) {
    wait_cb();
  }
  if (terminate_cb) {
    terminate_cb();
  }
}

void SessionActivity::MarkTerminated() noexcept {
  terminated_.store(true, std::memory_order_seq_cst);
  cancel_reason_.store(static_cast<uint8_t>(CancelReason::TERMINATE),
                       std::memory_order_seq_cst);

  std::lock_guard<std::mutex> lk(mu_);
  cancel_cv_.notify_all();
}

Status SessionActivity::SleepUntilInterruptible(
    std::chrono::steady_clock::time_point wake_at) const {
  if (Status st = CheckCancelled(); !st.ok()) {
    return st;
  }
  if (std::chrono::steady_clock::now() >= wake_at) {
    return Status::Ok();
  }

  std::unique_lock<std::mutex> lk(mu_);
  while (true) {
    if (Status st = CheckCancelled(); !st.ok()) {
      return st;
    }
    if (std::chrono::steady_clock::now() >= wake_at) {
      return Status::Ok();
    }

    auto target = wake_at;
    const int64_t dl_ns =
        statement_deadline_ns_.load(std::memory_order_acquire);
    if (dl_ns != 0) {
      const auto dl_tp = std::chrono::steady_clock::time_point(
          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::nanoseconds(dl_ns)));
      if (dl_tp < target) {
        target = dl_tp;
      }
    }

    // Zero-polling OS sleep: wakes immediately when `RequestCancel()` or
    // `RequestTerminate()` sets `cancel_reason_`/`terminated_` and notifies
    // `cancel_cv_`, or when `min(wake_at, statement_deadline)` elapses.
    // `ScopedBlockingWait` and `ScopedWaitEvent` sit strictly past the
    // zero-duration and pre-cancel fast paths above.
    {
      ScopedBlockingWait blocking_wait;
      const char* prev_type = wait_event_type_.load(std::memory_order_acquire);
      const char* prev_event = wait_event_.load(std::memory_order_acquire);
      wait_event_.store("PgSleep", std::memory_order_release);
      wait_event_type_.store("Timeout", std::memory_order_release);

      struct RestoreSleepWait {
        const SessionActivity* self;
        const char* prev_type;
        const char* prev_event;
        ~RestoreSleepWait() noexcept {
          if (prev_type == nullptr || prev_event == nullptr) {
            self->wait_event_type_.store(nullptr, std::memory_order_release);
            self->wait_event_.store(nullptr, std::memory_order_release);
          } else {
            self->wait_event_.store(prev_event, std::memory_order_release);
            self->wait_event_type_.store(prev_type, std::memory_order_release);
          }
        }
      } restore_wait{this, prev_type, prev_event};

      cancel_cv_.wait_until(lk, target, [this]() {
        return cancel_reason_.load(std::memory_order_acquire) !=
                   static_cast<uint8_t>(CancelReason::NONE) ||
               terminated_.load(std::memory_order_acquire);
      });
    }
  }
}

void SessionActivity::SetWaitCancelCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lk(mu_);
  wait_cancel_cb_ = std::move(cb);
}

void SessionActivity::ClearWaitCancelCallback() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  wait_cancel_cb_ = nullptr;
}

void SessionActivity::SetTerminateCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lk(mu_);
  on_terminate_ = std::move(cb);
}

void SessionActivity::ClearTerminateCallback() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  on_terminate_ = nullptr;
}

void SessionActivity::SetApplicationName(std::string app_name) {
  std::lock_guard<std::mutex> lk(mu_);
  application_name_ = std::move(app_name);
}

void SessionActivity::UpdateStateAndQuery(std::string_view state,
                                          std::optional<std::string_view> query,
                                          bool update_query_start) {
  const int64_t now_pg_usecs = CurrentPgTimestampUsecs();
  std::lock_guard<std::mutex> lk(mu_);

  if (state_ != state) {
    state_ = std::string(state);
    state_change_pg_usecs_ = now_pg_usecs;
  }

  if (query.has_value()) {
    query_.assign(query->data(), query->size());
    if (update_query_start) {
      query_start_pg_usecs_ = now_pg_usecs;
    }
  }
}

void SessionActivity::OnTransactionStart(uint64_t backend_xid,
                                         uint64_t backend_xmin) {
  const int64_t now_pg_usecs = CurrentPgTimestampUsecs();
  std::lock_guard<std::mutex> lk(mu_);
  xact_start_pg_usecs_ = now_pg_usecs;
  if (backend_xid != 0) {
    backend_xid_ = static_cast<int64_t>(backend_xid);
  } else {
    backend_xid_.reset();
  }
  backend_xmin_.store(backend_xmin, std::memory_order_release);
}

void SessionActivity::OnTransactionEnd() {
  std::lock_guard<std::mutex> lk(mu_);
  xact_start_pg_usecs_.reset();
  backend_xid_.reset();
  backend_xmin_.store(0, std::memory_order_release);
}

SessionActivitySnapshot SessionActivity::Snapshot() const {
  std::optional<std::string> wait_event_type_opt;
  std::optional<std::string> wait_event_opt;
  const char* we_type = wait_event_type_.load(std::memory_order_acquire);
  if (we_type != nullptr && we_type[0] != '\0') {
    const char* we_event = wait_event_.load(std::memory_order_acquire);
    if (we_event != nullptr && we_event[0] != '\0') {
      wait_event_type_opt.emplace(we_type);
      wait_event_opt.emplace(we_event);
    }
  }

  std::optional<std::string> workload_tier_opt;
  const char* tier = workload_tier_.load(std::memory_order_acquire);
  if (tier != nullptr && tier[0] != '\0') {
    workload_tier_opt.emplace(tier);
  }

  std::optional<int64_t> backend_xmin_opt;
  const uint64_t xmin = backend_xmin_.load(std::memory_order_acquire);
  if (xmin != 0) {
    backend_xmin_opt = static_cast<int64_t>(xmin);
  }

  std::lock_guard<std::mutex> lk(mu_);
  return SessionActivitySnapshot{
      pid_,
      user_,
      database_,
      application_name_,
      client_addr_,
      state_,
      query_,
      backend_start_pg_usecs_,
      xact_start_pg_usecs_,
      query_start_pg_usecs_,
      state_change_pg_usecs_,
      backend_xid_,
      std::move(wait_event_type_opt),
      std::move(wait_event_opt),
      std::move(workload_tier_opt),
      backend_xmin_opt,
  };
}

// -----------------------------------------------------------------------------
// SessionRegistry
// -----------------------------------------------------------------------------

void SessionRegistry::Register(std::shared_ptr<SessionActivity> activity) {
  if (!activity) {
    return;
  }
  const uint32_t pid = activity->pid();
  std::lock_guard<std::mutex> lk(mu_);
  sessions_.insert_or_assign(pid, std::move(activity));
}

void SessionRegistry::Unregister(uint32_t pid) {
  std::lock_guard<std::mutex> lk(mu_);
  sessions_.erase(pid);
}

bool SessionRegistry::CancelBySecret(uint32_t pid, uint32_t secret_key) {
  if (secret_key == 0) {
    return false;
  }

  std::shared_ptr<SessionActivity> target;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = sessions_.find(pid);
    if (it == sessions_.end() || it->second->secret_key() != secret_key) {
      return false;
    }
    target = it->second;
  }

  target->RequestCancel();
  return true;
}

bool SessionRegistry::CancelByPid(uint32_t pid) {
  std::shared_ptr<SessionActivity> target;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = sessions_.find(pid);
    if (it != sessions_.end()) {
      target = it->second;
    }
  }

  // Emit audit event strictly outside `mu_` so registry lookups never stall on
  // log formatting or sink IO.
  const bool found = (target != nullptr);
  if (found) {
    target->RequestCancel();
  }
  RSQL_LOG(AUDIT, INFO, "admin_cancel_backend", KV("target_pid", pid),
           KV("found", found));
  return found;
}

bool SessionRegistry::TerminateByPid(uint32_t pid) {
  std::shared_ptr<SessionActivity> target;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = sessions_.find(pid);
    if (it != sessions_.end()) {
      target = it->second;
    }
  }

  // Emit audit event strictly outside `mu_`.
  const bool found = (target != nullptr);
  if (found) {
    target->RequestTerminate();
  }
  RSQL_LOG(AUDIT, INFO, "admin_terminate_backend", KV("target_pid", pid),
           KV("found", found));
  return found;
}

void SessionRegistry::CancelAllForShutdown() {
  std::vector<std::shared_ptr<SessionActivity>> targets;
  {
    std::lock_guard<std::mutex> lk(mu_);
    targets.reserve(sessions_.size());
    for (const auto& [pid, activity] : sessions_) {
      (void)pid;
      targets.push_back(activity);
    }
  }

  for (const auto& activity : targets) {
    activity->RequestTerminate();
  }
}

std::vector<SessionActivitySnapshot> SessionRegistry::Snapshot() const {
  std::vector<std::shared_ptr<SessionActivity>> targets;
  {
    std::lock_guard<std::mutex> lk(mu_);
    targets.reserve(sessions_.size());
    for (const auto& [pid, activity] : sessions_) {
      (void)pid;
      targets.push_back(activity);
    }
  }

  // Snapshot each session outside `SessionRegistry::mu_` so `SessionRegistry::mu_`
  // and `SessionActivity::mu_` are never nested.
  std::vector<SessionActivitySnapshot> snapshots;
  snapshots.reserve(targets.size());
  for (const auto& activity : targets) {
    snapshots.push_back(activity->Snapshot());
  }

  std::sort(snapshots.begin(), snapshots.end(),
            [](const SessionActivitySnapshot& a,
               const SessionActivitySnapshot& b) { return a.pid < b.pid; });
  return snapshots;
}

size_t SessionRegistry::Count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return sessions_.size();
}

}  // namespace rocksql
