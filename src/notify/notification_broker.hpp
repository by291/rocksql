#pragma once

// =============================================================================
// notify/notification_broker.hpp — Transactional LISTEN / NOTIFY Pub/Sub Core
// =============================================================================
//
// Layer-neutral, zero-dependency transactional pub/sub infrastructure powering
// PostgreSQL-compatible `LISTEN`, `UNLISTEN`, `NOTIFY`, `pg_notify()`,
// `pg_listening_channels()`, `pg_catalog.rocksql_notify_stats`, and real-time
// PG v3 `'A'` (`NotificationResponse`) wire delivery:
//
//   1. `NotifyMailbox`: per-session bounded FIFO delivery queue with lock-free
//      `HasPending()` checks, `drop-oldest` slow-listener isolation, and an
//      external async wakeup callback (`on_notify_ready_`) invoked strictly
//      outside all locks.
//   2. `NotificationBroker`: database-scoped pub/sub router mapping channel
//      names to subscribed session PIDs and mailboxes, exposing live atomic
//      observability counters without nested locking (`NotificationBroker::mu_`
//      and `NotifyMailbox::mu_` are never held simultaneously).
//   3. `SessionNotifyState`: per-session transactional staging buffer and
//      savepoint stack (`OnBegin`, `OnSavepoint`, `OnRollbackToSavepoint`,
//      `OnReleaseSavepoint`, `OnCommit`, `OnRollback`, plus statement-level
//      `BeginStatement`/`CommitStatement`/`RollbackStatement`), protected by a
//      lightweight `stage_mu_` so parallel projection/filter workers calling
//      `pg_notify()` stay 100% thread-safe.
//
// Layer Boundary Invariant:
//   Standalone pub/sub module (`src/notify/`): depends strictly on
//   `common/base/`, `common/obs/`, and standard C++20 /
//   `ankerl::unordered_dense`. Contains zero `common/types/`, `common/vector/`,
//   `runtime/`, `text/`, `storage/`, `txn/`, `catalog/`, `server/`, or
//   `<asio/...>` dependencies.
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"

namespace rocksql {

// Validates a PostgreSQL `LISTEN` / `UNLISTEN` / `NOTIFY` channel identifier:
// must be non-empty, `<= kMaxNotifyChannelBytes` (63 bytes), and contain no
// embedded NUL byte (`'\0'`). Returns `22023` (`INVALID_PARAMETER_VALUE`) on
// violation.
[[nodiscard]] Status ValidateNotifyChannel(std::string_view channel);

// Validates a PostgreSQL `NOTIFY` / `pg_notify` payload string: must be
// `<= kMaxNotifyPayloadBytes` (8000 bytes) and contain no embedded NUL byte
// (`'\0'`). Returns `22023` (`INVALID_PARAMETER_VALUE`) on violation.
[[nodiscard]] Status ValidateNotifyPayload(std::string_view payload);

// One committed notification event delivered to a subscribed session mailbox.
struct NotificationEvent {
  uint32_t sender_pid = 0;
  std::string channel;
  std::string payload;

  // Approximate in-memory footprint used for mailbox byte-cap accounting.
  [[nodiscard]] size_t EstimatedBytes() const noexcept {
    return sizeof(NotificationEvent) + channel.size() + payload.size();
  }
};

// Runtime cap configuration for `NotificationBroker`'s per-session mailboxes.
struct NotificationBrokerConfig {
  size_t max_mailbox_messages = kDefaultNotifyMailboxMaxMessages;
  size_t max_mailbox_bytes = kDefaultNotifyMailboxMaxBytes;
};

// Point-in-time snapshot of global `NotificationBroker` telemetry.
struct NotifyBrokerStats {
  uint64_t active_listeners = 0;
  uint64_t active_channels = 0;
  uint64_t total_subscriptions = 0;
  uint64_t pending_notifications = 0;
  uint64_t pending_bytes = 0;
  uint64_t total_published = 0;
  uint64_t total_delivered = 0;
  uint64_t total_dropped = 0;
};

// One staged `LISTEN` / `UNLISTEN` / `UNLISTEN *` subscription mutation.
enum class ListenOpKind : uint8_t {
  LISTEN = 0,
  UNLISTEN = 1,
  UNLISTEN_ALL = 2,
};

struct ListenOp {
  ListenOpKind kind = ListenOpKind::LISTEN;
  std::string channel;  // Empty when `kind == ListenOpKind::UNLISTEN_ALL`.
};

// One staged outbound `(channel, payload)` notification awaiting commit.
struct PendingNotify {
  std::string channel;
  std::string payload;
};

// -----------------------------------------------------------------------------
// NotifyMailbox — Per-Session Bounded FIFO Notification Queue
// -----------------------------------------------------------------------------

class NotifyMailbox {
 public:
  explicit NotifyMailbox(uint32_t owner_pid) noexcept : owner_pid_(owner_pid) {}

  ~NotifyMailbox() = default;

  NotifyMailbox(const NotifyMailbox&) = delete;
  NotifyMailbox& operator=(const NotifyMailbox&) = delete;

  [[nodiscard]] uint32_t owner_pid() const noexcept { return owner_pid_; }

  // Lock-free fast-path check indicating whether at least one notification is
  // queued for delivery.
  [[nodiscard]] bool HasPending() const noexcept {
    return pending_count_.load(std::memory_order_acquire) > 0;
  }

  [[nodiscard]] size_t PendingCount() const noexcept {
    return pending_count_.load(std::memory_order_acquire);
  }

  // Lock-free fast-path check indicating whether the owning session holds at
  // least one committed `LISTEN` subscription. Lets `PgConnection::Serve()`
  // bypass `WaitReadable()` completely on non-listening `IDLE` OLTP sessions.
  [[nodiscard]] bool HasActiveSubscriptions() const noexcept {
    return active_subscription_count_.load(std::memory_order_acquire) > 0;
  }

  void SetSubscriptionCount(uint64_t count) noexcept {
    active_subscription_count_.store(count, std::memory_order_release);
  }

  // Appends `ev` to the bounded FIFO queue under `mu_`, dropping oldest
  // undelivered messages if `max_messages` or `max_bytes` would be exceeded.
  // No-ops cleanly if the mailbox has already been closed by session teardown.
  // Populates delta counters for `NotificationBroker` global accounting and
  // invokes `on_notify_ready_` strictly AFTER releasing `mu_`.
  void Enqueue(NotificationEvent ev, size_t max_messages, size_t max_bytes,
               uint64_t* out_dropped, int64_t* out_delta_msgs,
               int64_t* out_delta_bytes);

  // Moves all currently queued notifications into `*out` and returns the total
  // estimated bytes drained.
  uint64_t DrainAll(std::vector<NotificationEvent>* out);

  // Atomically marks the mailbox closed, clears any registered wakeup hook,
  // resets the subscription count to 0, and discards all queued notifications
  // (called on session teardown or duplicate-PID replacement). Reports the
  // discarded message/byte counts so `NotificationBroker` pending counters stay
  // exact even when concurrent publishers still hold a `shared_ptr` snapshot.
  void CloseAndClear(uint64_t* out_cleared_msgs, uint64_t* out_cleared_bytes);

  // Registers or clears the async connection wakeup hook (`PgConnection` posts
  // onto its `io_context` executor to cancel a zero-byte `WaitReadable()`).
  void SetWakeupCallback(std::function<void()> cb);
  void ClearWakeupCallback() noexcept;

 private:
  uint32_t owner_pid_ = 0;
  std::atomic<size_t> pending_count_{0};
  std::atomic<uint64_t> active_subscription_count_{0};

  mutable std::mutex mu_;
  bool closed_ = false;
  std::deque<NotificationEvent> queue_;
  size_t queued_bytes_ = 0;
  std::function<void()> on_notify_ready_;
};

// -----------------------------------------------------------------------------
// NotificationBroker — Database-Scoped Transactional Pub/Sub Router
// -----------------------------------------------------------------------------

class NotificationBroker {
 public:
  explicit NotificationBroker(
      NotificationBrokerConfig config = NotificationBrokerConfig{}) noexcept;

  ~NotificationBroker() = default;

  NotificationBroker(const NotificationBroker&) = delete;
  NotificationBroker& operator=(const NotificationBroker&) = delete;

  // Registers a live session PID and returns its shared delivery mailbox.
  [[nodiscard]] std::shared_ptr<NotifyMailbox> RegisterSession(uint32_t pid);

  // Unregisters `pid`, clears its wakeup callback, removes it from every
  // subscribed channel, and reconciles global pending counters for any
  // undrained notifications. Safe to call multiple times (idempotent).
  void UnregisterSession(uint32_t pid);

  // Atomically applies a committed sequence of `LISTEN` / `UNLISTEN` /
  // `UNLISTEN *` operations for `pid`.
  void ApplyListenOps(uint32_t pid, std::span<const ListenOp> ops);

  // Publishes a committed, already-deduplicated batch of notifications from
  // `sender_pid` to all currently subscribed listeners. Snapshots recipient
  // mailboxes under `shared_lock` and releases `mu_` BEFORE calling
  // `NotifyMailbox::Enqueue` so no nested locks or callbacks ever run under
  // `mu_`.
  void PublishBatch(uint32_t sender_pid,
                    std::span<const PendingNotify> notifies);

  // Returns the sorted list of committed channel names `pid` is currently
  // subscribed to (backs `pg_listening_channels()`).
  [[nodiscard]] std::vector<std::string> ListeningChannels(uint32_t pid) const;

  // Updates global delivery & pending counters after a session drains its
  // mailbox.
  void RecordDelivered(uint64_t count, uint64_t bytes) noexcept;

  // Returns a point-in-time snapshot of live broker telemetry (backs
  // `pg_catalog.rocksql_notify_stats`).
  [[nodiscard]] NotifyBrokerStats SnapshotStats() const;

 private:
  struct SessionEntry {
    std::shared_ptr<NotifyMailbox> mailbox;
    ankerl::unordered_dense::set<std::string> channels;
  };

  void AdjustPendingCounters(int64_t delta_msgs, int64_t delta_bytes) noexcept;

  NotificationBrokerConfig config_;

  mutable std::shared_mutex mu_;
  ankerl::unordered_dense::map<uint32_t, SessionEntry> sessions_;
  ankerl::unordered_dense::map<std::string,
                               ankerl::unordered_dense::set<uint32_t>>
      channel_subscribers_;

  // Signed atomics ensure commutative exact accounting under out-of-order
  // concurrent publish/drain/unregister interleavings (`(0 - 1) + 1 == 0`);
  // `SnapshotStats()` clamps transient negative observations to `0`.
  std::atomic<int64_t> pending_notifications_{0};
  std::atomic<int64_t> pending_bytes_{0};
  std::atomic<uint64_t> total_published_{0};
  std::atomic<uint64_t> total_delivered_{0};
  std::atomic<uint64_t> total_dropped_{0};
};

// -----------------------------------------------------------------------------
// SessionNotifyState — Per-Session Transactional Staging & Savepoint Stack
// -----------------------------------------------------------------------------

class SessionNotifyState {
 public:
  SessionNotifyState(uint32_t pid, NotificationBroker* broker);
  ~SessionNotifyState();

  SessionNotifyState(const SessionNotifyState&) = delete;
  SessionNotifyState& operator=(const SessionNotifyState&) = delete;

  // Explicitly unregisters from `NotificationBroker` and clears wakeup hooks
  // (idempotent; also invoked automatically by `~SessionNotifyState()`).
  void Shutdown() noexcept;

  [[nodiscard]] uint32_t pid() const noexcept { return pid_; }
  [[nodiscard]] std::shared_ptr<NotifyMailbox> mailbox() const noexcept {
    return mailbox_;
  }

  // --- Wire / Embedded Notification Consumption ----------------------------

  [[nodiscard]] bool HasPendingNotifications() const noexcept {
    return mailbox_ != nullptr && mailbox_->HasPending();
  }

  [[nodiscard]] bool HasActiveSubscriptions() const noexcept {
    return mailbox_ != nullptr && mailbox_->HasActiveSubscriptions();
  }

  [[nodiscard]] std::vector<NotificationEvent> DrainPendingNotifications();

  void SetWakeupCallback(std::function<void()> cb);
  void ClearWakeupCallback() noexcept;

  // --- SQL Statement & Built-In Staging ------------------------------------

  // Stages `LISTEN ch` when inside an explicit transaction (or active
  // statement scope), or applies it directly to `broker_` when `IDLE`.
  void StageOrApplyListen(std::string channel);

  // Stages `UNLISTEN ch` / `UNLISTEN *` when inside an explicit transaction,
  // or applies it directly to `broker_` when `IDLE`.
  void StageOrApplyUnlisten(std::string channel, bool unlisten_all);

  // Stages `NOTIFY ch, payload` when inside an explicit transaction, or
  // publishes it immediately to `broker_` when `IDLE`.
  void StageOrApplyNotify(std::string channel, std::string payload);

  // Stages one `pg_notify(channel, payload)` invocation inside the active
  // statement/transaction scope (thread-safe for parallel scans). If no
  // statement or transaction scope is active (e.g. standalone unit test),
  // publishes immediately.
  void StageNotify(std::string channel, std::string payload);

  // Returns the sorted list of committed channels for `pg_listening_channels()`.
  [[nodiscard]] std::vector<std::string> ListeningChannels() const;

  // --- Transactional, Statement & Savepoint Lifecycle Hooks ----------------

  void OnBegin();
  void OnSavepoint();
  void OnRollbackToSavepoint(size_t target_idx);
  void OnReleaseSavepoint(size_t target_idx);
  void OnCommit();
  void OnRollback();

  void BeginStatement();
  void CommitStatement();
  void RollbackStatement();

  [[nodiscard]] size_t savepoint_depth() const noexcept;

 private:
  struct SavepointMark {
    size_t listen_len = 0;
    size_t notify_len = 0;
  };

  // Deduplicates `raw` by `(channel, payload)` preserving first-occurrence
  // order, matching PostgreSQL's `AtCommit_Notify()` semantics.
  [[nodiscard]] static std::vector<PendingNotify> DeduplicateNotifies(
      std::vector<PendingNotify> raw);

  uint32_t pid_ = 0;
  NotificationBroker* broker_ = nullptr;
  std::shared_ptr<NotifyMailbox> mailbox_;

  // Protects all staging buffers and lifecycle markers so parallel
  // `PhysicalProjection` / `PhysicalFilter` workers invoking `pg_notify()`
  // concurrently remain 100% race-free.
  mutable std::mutex stage_mu_;
  std::vector<ListenOp> pending_listen_ops_;
  std::vector<PendingNotify> pending_notifies_;
  std::vector<SavepointMark> savepoints_;
  std::optional<SavepointMark> stmt_mark_;
  bool in_txn_ = false;
  bool shutdown_ = false;
};

}  // namespace rocksql
