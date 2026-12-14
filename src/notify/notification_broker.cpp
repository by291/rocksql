// =============================================================================
// notify/notification_broker.cpp — Transactional LISTEN / NOTIFY Implementation
// =============================================================================
//
// Implements channel/payload validation, `NotifyMailbox`, `NotificationBroker`,
// and `SessionNotifyState` declared in `notify/notification_broker.hpp`.
// =============================================================================

#include "notify/notification_broker.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/obs/logging.hpp"

namespace rocksql {
namespace {

struct ChannelPayloadKey {
  std::string_view channel;
  std::string_view payload;

  [[nodiscard]] bool operator==(const ChannelPayloadKey&) const noexcept =
      default;
};

struct ChannelPayloadKeyHash {
  using is_avalanching = void;

  [[nodiscard]] uint64_t operator()(const ChannelPayloadKey& k) const noexcept {
    const uint64_t h1 =
        ankerl::unordered_dense::hash<std::string_view>{}(k.channel);
    const uint64_t h2 =
        ankerl::unordered_dense::hash<std::string_view>{}(k.payload);
    // Standard 64-bit hash combine.
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

}  // namespace

// =============================================================================
// Channel & Payload Validation
// =============================================================================

Status ValidateNotifyChannel(std::string_view channel) {
  if (channel.empty()) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "channel name cannot be empty");
  }
  if (channel.size() > kMaxNotifyChannelBytes) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "channel name too long (max {} bytes)",
                          kMaxNotifyChannelBytes);
  }
  if (channel.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "channel name cannot contain NUL byte");
  }
  return Status::Ok();
}

Status ValidateNotifyPayload(std::string_view payload) {
  if (payload.size() > kMaxNotifyPayloadBytes) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "payload string too long (max {} bytes)",
                          kMaxNotifyPayloadBytes);
  }
  if (payload.find('\0') != std::string_view::npos) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "payload string cannot contain NUL byte");
  }
  return Status::Ok();
}

// =============================================================================
// NotifyMailbox
// =============================================================================

void NotifyMailbox::Enqueue(NotificationEvent ev, size_t max_messages,
                            size_t max_bytes, uint64_t* out_dropped,
                            int64_t* out_delta_msgs, int64_t* out_delta_bytes) {
  const size_t eff_max_msgs = std::max<size_t>(1u, max_messages);
  const size_t ev_bytes = ev.EstimatedBytes();

  uint64_t dropped = 0;
  int64_t delta_msgs = 0;
  int64_t delta_bytes = 0;
  std::function<void()> wakeup_cb;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) {
      // Session already unregistered while this publisher held a snapshot of
      // `shared_ptr<NotifyMailbox>`. Ignore cleanly so dead mailboxes never
      // leak global pending counters or emit spurious overflow logs.
      if (out_dropped != nullptr) {
        *out_dropped = 0;
      }
      if (out_delta_msgs != nullptr) {
        *out_delta_msgs = 0;
      }
      if (out_delta_bytes != nullptr) {
        *out_delta_bytes = 0;
      }
      return;
    }

    // Evict oldest undelivered events strictly from THIS slow listener's
    // mailbox whenever either the message cap or byte cap would be exceeded.
    while (!queue_.empty() &&
           (queue_.size() >= eff_max_msgs ||
            (max_bytes > 0 && queued_bytes_ + ev_bytes > max_bytes))) {
      const size_t victim_bytes = queue_.front().EstimatedBytes();
      queue_.pop_front();
      queued_bytes_ =
          (queued_bytes_ > victim_bytes) ? (queued_bytes_ - victim_bytes) : 0u;
      ++dropped;
      --delta_msgs;
      delta_bytes -= static_cast<int64_t>(victim_bytes);
    }

    queue_.push_back(std::move(ev));
    queued_bytes_ += ev_bytes;
    ++delta_msgs;
    delta_bytes += static_cast<int64_t>(ev_bytes);
    pending_count_.store(queue_.size(), std::memory_order_release);

    // Copy callback under lock and invoke strictly outside `mu_` so an
    // external executor can never deadlock with `NotifyMailbox`.
    wakeup_cb = on_notify_ready_;
  }

  if (out_dropped != nullptr) {
    *out_dropped = dropped;
  }
  if (out_delta_msgs != nullptr) {
    *out_delta_msgs = delta_msgs;
  }
  if (out_delta_bytes != nullptr) {
    *out_delta_bytes = delta_bytes;
  }

  if (dropped > 0) {
    RSQL_LOG(OPS, WARN, "notify_mailbox_overflow_drop_oldest",
             KV("owner_pid", owner_pid_), KV("dropped", dropped),
             KV("max_messages", eff_max_msgs), KV("max_bytes", max_bytes));
  }

  if (wakeup_cb) {
    wakeup_cb();
  }
}

uint64_t NotifyMailbox::DrainAll(std::vector<NotificationEvent>* out) {
  if (out == nullptr) {
    return 0;
  }

  uint64_t drained_bytes = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (queue_.empty()) {
      return 0;
    }
    out->reserve(out->size() + queue_.size());
    for (NotificationEvent& ev : queue_) {
      out->push_back(std::move(ev));
    }
    queue_.clear();
    drained_bytes = static_cast<uint64_t>(queued_bytes_);
    queued_bytes_ = 0;
    pending_count_.store(0, std::memory_order_release);
  }
  return drained_bytes;
}

void NotifyMailbox::CloseAndClear(uint64_t* out_cleared_msgs,
                                  uint64_t* out_cleared_bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  closed_ = true;
  on_notify_ready_ = nullptr;
  active_subscription_count_.store(0, std::memory_order_release);
  if (out_cleared_msgs != nullptr) {
    *out_cleared_msgs = static_cast<uint64_t>(queue_.size());
  }
  if (out_cleared_bytes != nullptr) {
    *out_cleared_bytes = static_cast<uint64_t>(queued_bytes_);
  }
  queue_.clear();
  queued_bytes_ = 0;
  pending_count_.store(0, std::memory_order_release);
}

void NotifyMailbox::SetWakeupCallback(std::function<void()> cb) {
  std::lock_guard<std::mutex> lk(mu_);
  if (closed_) {
    return;
  }
  on_notify_ready_ = std::move(cb);
}

void NotifyMailbox::ClearWakeupCallback() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  on_notify_ready_ = nullptr;
}

// =============================================================================
// NotificationBroker
// =============================================================================

NotificationBroker::NotificationBroker(NotificationBrokerConfig config) noexcept
    : config_(config) {}

std::shared_ptr<NotifyMailbox> NotificationBroker::RegisterSession(
    uint32_t pid) {
  auto mailbox = std::make_shared<NotifyMailbox>(pid);
  std::shared_ptr<NotifyMailbox> replaced_mailbox;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = sessions_.find(pid);
    if (it != sessions_.end()) {
      // Detach any stale subscriptions belonging to a replaced duplicate PID
      // so `channel_subscribers_` and pending counters never leak.
      replaced_mailbox = std::move(it->second.mailbox);
      for (const std::string& ch : it->second.channels) {
        auto cit = channel_subscribers_.find(ch);
        if (cit != channel_subscribers_.end()) {
          cit->second.erase(pid);
          if (cit->second.empty()) {
            channel_subscribers_.erase(cit);
          }
        }
      }
      it->second = SessionEntry{mailbox, {}};
    } else {
      sessions_.emplace(pid, SessionEntry{mailbox, {}});
    }
  }

  if (replaced_mailbox != nullptr) {
    uint64_t cleared_msgs = 0;
    uint64_t cleared_bytes = 0;
    replaced_mailbox->CloseAndClear(&cleared_msgs, &cleared_bytes);
    if (cleared_msgs > 0 || cleared_bytes > 0) {
      AdjustPendingCounters(-static_cast<int64_t>(cleared_msgs),
                            -static_cast<int64_t>(cleared_bytes));
    }
  }
  return mailbox;
}

void NotificationBroker::UnregisterSession(uint32_t pid) {
  std::shared_ptr<NotifyMailbox> removed_mailbox;
  {
    std::unique_lock<std::shared_mutex> lk(mu_);
    auto it = sessions_.find(pid);
    if (it == sessions_.end()) {
      return;
    }

    removed_mailbox = std::move(it->second.mailbox);
    for (const std::string& ch : it->second.channels) {
      auto cit = channel_subscribers_.find(ch);
      if (cit != channel_subscribers_.end()) {
        cit->second.erase(pid);
        if (cit->second.empty()) {
          channel_subscribers_.erase(cit);
        }
      }
    }
    sessions_.erase(it);
  }

  // Atomically close the mailbox, clear any wakeup hook, and reconcile
  // undrained pending counters strictly outside `mu_` (zero lock nesting).
  if (removed_mailbox != nullptr) {
    uint64_t cleared_msgs = 0;
    uint64_t cleared_bytes = 0;
    removed_mailbox->CloseAndClear(&cleared_msgs, &cleared_bytes);
    if (cleared_msgs > 0 || cleared_bytes > 0) {
      AdjustPendingCounters(-static_cast<int64_t>(cleared_msgs),
                            -static_cast<int64_t>(cleared_bytes));
    }
  }
}

void NotificationBroker::ApplyListenOps(uint32_t pid,
                                        std::span<const ListenOp> ops) {
  if (ops.empty()) {
    return;
  }

  std::unique_lock<std::shared_mutex> lk(mu_);
  auto sit = sessions_.find(pid);
  if (sit == sessions_.end()) {
    return;
  }

  SessionEntry& entry = sit->second;
  for (const ListenOp& op : ops) {
    switch (op.kind) {
      case ListenOpKind::LISTEN: {
        if (entry.channels.insert(op.channel).second) {
          channel_subscribers_[op.channel].insert(pid);
        }
        break;
      }
      case ListenOpKind::UNLISTEN: {
        if (entry.channels.erase(op.channel) > 0) {
          auto cit = channel_subscribers_.find(op.channel);
          if (cit != channel_subscribers_.end()) {
            cit->second.erase(pid);
            if (cit->second.empty()) {
              channel_subscribers_.erase(cit);
            }
          }
        }
        break;
      }
      case ListenOpKind::UNLISTEN_ALL: {
        for (const std::string& ch : entry.channels) {
          auto cit = channel_subscribers_.find(ch);
          if (cit != channel_subscribers_.end()) {
            cit->second.erase(pid);
            if (cit->second.empty()) {
              channel_subscribers_.erase(cit);
            }
          }
        }
        entry.channels.clear();
        break;
      }
    }
  }

  if (entry.mailbox != nullptr) {
    entry.mailbox->SetSubscriptionCount(
        static_cast<uint64_t>(entry.channels.size()));
  }
}

void NotificationBroker::PublishBatch(uint32_t sender_pid,
                                      std::span<const PendingNotify> notifies) {
  if (notifies.empty()) {
    return;
  }

  total_published_.fetch_add(static_cast<uint64_t>(notifies.size()),
                             std::memory_order_relaxed);

  // Snapshot recipient mailboxes under `shared_lock` and release `mu_` BEFORE
  // enqueueing into any mailbox so `NotificationBroker::mu_` and
  // `NotifyMailbox::mu_` are never nested and wakeups run lock-free.
  struct DeliveryTarget {
    size_t notify_idx = 0;
    std::vector<std::shared_ptr<NotifyMailbox>> mailboxes;
  };
  std::vector<DeliveryTarget> plan;
  plan.reserve(notifies.size());

  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    for (size_t i = 0; i < notifies.size(); ++i) {
      const auto cit = channel_subscribers_.find(notifies[i].channel);
      if (cit == channel_subscribers_.end() || cit->second.empty()) {
        continue;
      }
      DeliveryTarget dt;
      dt.notify_idx = i;
      dt.mailboxes.reserve(cit->second.size());
      for (uint32_t sub_pid : cit->second) {
        const auto sit = sessions_.find(sub_pid);
        if (sit != sessions_.end() && sit->second.mailbox != nullptr) {
          dt.mailboxes.push_back(sit->second.mailbox);
        }
      }
      if (!dt.mailboxes.empty()) {
        plan.push_back(std::move(dt));
      }
    }
  }

  uint64_t batch_dropped = 0;
  int64_t batch_delta_msgs = 0;
  int64_t batch_delta_bytes = 0;

  for (const DeliveryTarget& dt : plan) {
    const PendingNotify& pn = notifies[dt.notify_idx];
    for (const std::shared_ptr<NotifyMailbox>& mb : dt.mailboxes) {
      NotificationEvent ev{sender_pid, pn.channel, pn.payload};
      uint64_t dropped = 0;
      int64_t d_msgs = 0;
      int64_t d_bytes = 0;
      mb->Enqueue(std::move(ev), config_.max_mailbox_messages,
                  config_.max_mailbox_bytes, &dropped, &d_msgs, &d_bytes);
      batch_dropped += dropped;
      batch_delta_msgs += d_msgs;
      batch_delta_bytes += d_bytes;
    }
  }

  if (batch_dropped > 0) {
    total_dropped_.fetch_add(batch_dropped, std::memory_order_relaxed);
  }
  AdjustPendingCounters(batch_delta_msgs, batch_delta_bytes);
}

std::vector<std::string> NotificationBroker::ListeningChannels(
    uint32_t pid) const {
  std::vector<std::string> out;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    const auto sit = sessions_.find(pid);
    if (sit == sessions_.end()) {
      return out;
    }
    out.reserve(sit->second.channels.size());
    for (const std::string& ch : sit->second.channels) {
      out.push_back(ch);
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

void NotificationBroker::RecordDelivered(uint64_t count,
                                         uint64_t bytes) noexcept {
  if (count > 0) {
    total_delivered_.fetch_add(count, std::memory_order_relaxed);
  }
  AdjustPendingCounters(-static_cast<int64_t>(count),
                        -static_cast<int64_t>(bytes));
}

NotifyBrokerStats NotificationBroker::SnapshotStats() const {
  NotifyBrokerStats stats;
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    stats.active_channels = static_cast<uint64_t>(channel_subscribers_.size());
    for (const auto& [pid, entry] : sessions_) {
      (void)pid;
      if (!entry.channels.empty()) {
        ++stats.active_listeners;
        stats.total_subscriptions +=
            static_cast<uint64_t>(entry.channels.size());
      }
    }
  }
  const int64_t raw_pending_msgs =
      pending_notifications_.load(std::memory_order_relaxed);
  const int64_t raw_pending_bytes =
      pending_bytes_.load(std::memory_order_relaxed);
  stats.pending_notifications =
      static_cast<uint64_t>(std::max<int64_t>(0, raw_pending_msgs));
  stats.pending_bytes =
      static_cast<uint64_t>(std::max<int64_t>(0, raw_pending_bytes));
  stats.total_published = total_published_.load(std::memory_order_relaxed);
  stats.total_delivered = total_delivered_.load(std::memory_order_relaxed);
  stats.total_dropped = total_dropped_.load(std::memory_order_relaxed);
  return stats;
}

void NotificationBroker::AdjustPendingCounters(int64_t delta_msgs,
                                               int64_t delta_bytes) noexcept {
  if (delta_msgs != 0) {
    pending_notifications_.fetch_add(delta_msgs, std::memory_order_relaxed);
  }
  if (delta_bytes != 0) {
    pending_bytes_.fetch_add(delta_bytes, std::memory_order_relaxed);
  }
}

// =============================================================================
// SessionNotifyState
// =============================================================================

SessionNotifyState::SessionNotifyState(uint32_t pid, NotificationBroker* broker)
    : pid_(pid), broker_(broker) {
  if (broker_ != nullptr) {
    mailbox_ = broker_->RegisterSession(pid_);
  }
}

SessionNotifyState::~SessionNotifyState() {
  Shutdown();
}

void SessionNotifyState::Shutdown() noexcept {
  bool need_unregister = false;
  {
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (!shutdown_) {
      shutdown_ = true;
      need_unregister = (broker_ != nullptr);
      pending_listen_ops_.clear();
      pending_notifies_.clear();
      savepoints_.clear();
      stmt_mark_.reset();
      in_txn_ = false;
    }
  }
  if (mailbox_ != nullptr) {
    mailbox_->ClearWakeupCallback();
  }
  if (need_unregister) {
    broker_->UnregisterSession(pid_);
  }
}

std::vector<NotificationEvent> SessionNotifyState::DrainPendingNotifications() {
  std::vector<NotificationEvent> out;
  if (mailbox_ == nullptr) {
    return out;
  }
  const uint64_t drained_bytes = mailbox_->DrainAll(&out);
  if (broker_ != nullptr && (!out.empty() || drained_bytes > 0)) {
    broker_->RecordDelivered(static_cast<uint64_t>(out.size()), drained_bytes);
  }
  return out;
}

void SessionNotifyState::SetWakeupCallback(std::function<void()> cb) {
  if (mailbox_ != nullptr) {
    mailbox_->SetWakeupCallback(std::move(cb));
  }
}

void SessionNotifyState::ClearWakeupCallback() noexcept {
  if (mailbox_ != nullptr) {
    mailbox_->ClearWakeupCallback();
  }
}

void SessionNotifyState::StageOrApplyListen(std::string channel) {
  bool apply_immediately = false;
  {
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (in_txn_ || stmt_mark_.has_value()) {
      pending_listen_ops_.push_back(
          ListenOp{ListenOpKind::LISTEN, std::move(channel)});
      return;
    }
    apply_immediately = (broker_ != nullptr && !shutdown_);
  }
  if (apply_immediately) {
    const ListenOp op{ListenOpKind::LISTEN, std::move(channel)};
    broker_->ApplyListenOps(pid_, std::span<const ListenOp>(&op, 1u));
  }
}

void SessionNotifyState::StageOrApplyUnlisten(std::string channel,
                                              bool unlisten_all) {
  const ListenOpKind kind =
      unlisten_all ? ListenOpKind::UNLISTEN_ALL : ListenOpKind::UNLISTEN;
  if (unlisten_all) {
    channel.clear();
  }

  bool apply_immediately = false;
  {
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (in_txn_ || stmt_mark_.has_value()) {
      pending_listen_ops_.push_back(ListenOp{kind, std::move(channel)});
      return;
    }
    apply_immediately = (broker_ != nullptr && !shutdown_);
  }
  if (apply_immediately) {
    const ListenOp op{kind, std::move(channel)};
    broker_->ApplyListenOps(pid_, std::span<const ListenOp>(&op, 1u));
  }
}

void SessionNotifyState::StageOrApplyNotify(std::string channel,
                                            std::string payload) {
  bool publish_immediately = false;
  {
    std::lock_guard<std::mutex> lk(stage_mu_);
    if (in_txn_ || stmt_mark_.has_value()) {
      pending_notifies_.push_back(
          PendingNotify{std::move(channel), std::move(payload)});
      return;
    }
    publish_immediately = (broker_ != nullptr && !shutdown_);
  }
  if (publish_immediately) {
    const PendingNotify pn{std::move(channel), std::move(payload)};
    broker_->PublishBatch(pid_, std::span<const PendingNotify>(&pn, 1u));
  }
}

void SessionNotifyState::StageNotify(std::string channel, std::string payload) {
  StageOrApplyNotify(std::move(channel), std::move(payload));
}

std::vector<std::string> SessionNotifyState::ListeningChannels() const {
  if (broker_ == nullptr) {
    return {};
  }
  return broker_->ListeningChannels(pid_);
}

void SessionNotifyState::OnBegin() {
  std::lock_guard<std::mutex> lk(stage_mu_);
  pending_listen_ops_.clear();
  pending_notifies_.clear();
  savepoints_.clear();
  stmt_mark_.reset();
  in_txn_ = true;
}

void SessionNotifyState::OnSavepoint() {
  std::lock_guard<std::mutex> lk(stage_mu_);
  savepoints_.push_back(
      SavepointMark{pending_listen_ops_.size(), pending_notifies_.size()});
}

void SessionNotifyState::OnRollbackToSavepoint(size_t target_idx) {
  std::lock_guard<std::mutex> lk(stage_mu_);
  if (target_idx < savepoints_.size()) {
    const SavepointMark mark = savepoints_[target_idx];
    if (mark.listen_len <= pending_listen_ops_.size()) {
      pending_listen_ops_.resize(mark.listen_len);
    }
    if (mark.notify_len <= pending_notifies_.size()) {
      pending_notifies_.resize(mark.notify_len);
    }
    savepoints_.resize(target_idx + 1u);
  }
  stmt_mark_.reset();
}

void SessionNotifyState::OnReleaseSavepoint(size_t target_idx) {
  std::lock_guard<std::mutex> lk(stage_mu_);
  if (target_idx < savepoints_.size()) {
    savepoints_.resize(target_idx);
  }
}

void SessionNotifyState::OnCommit() {
  std::vector<ListenOp> listen_ops;
  std::vector<PendingNotify> notifies;
  bool can_publish = false;
  {
    std::lock_guard<std::mutex> lk(stage_mu_);
    listen_ops.swap(pending_listen_ops_);
    notifies.swap(pending_notifies_);
    savepoints_.clear();
    stmt_mark_.reset();
    in_txn_ = false;
    can_publish = (broker_ != nullptr && !shutdown_);
  }

  if (!can_publish) {
    return;
  }

  // Apply committed `LISTEN` / `UNLISTEN` ops strictly BEFORE broadcasting
  // committed `NOTIFY` events so `BEGIN; LISTEN ch; NOTIFY ch, 'x'; COMMIT;`
  // delivers `'x'` to the committing session itself (matching PostgreSQL).
  if (!listen_ops.empty()) {
    broker_->ApplyListenOps(pid_, listen_ops);
  }
  if (!notifies.empty()) {
    const std::vector<PendingNotify> deduped =
        DeduplicateNotifies(std::move(notifies));
    broker_->PublishBatch(pid_, deduped);
  }
}

void SessionNotifyState::OnRollback() {
  std::lock_guard<std::mutex> lk(stage_mu_);
  pending_listen_ops_.clear();
  pending_notifies_.clear();
  savepoints_.clear();
  stmt_mark_.reset();
  in_txn_ = false;
}

void SessionNotifyState::BeginStatement() {
  std::lock_guard<std::mutex> lk(stage_mu_);
  stmt_mark_ =
      SavepointMark{pending_listen_ops_.size(), pending_notifies_.size()};
}

void SessionNotifyState::CommitStatement() {
  std::lock_guard<std::mutex> lk(stage_mu_);
  stmt_mark_.reset();
}

void SessionNotifyState::RollbackStatement() {
  std::lock_guard<std::mutex> lk(stage_mu_);
  if (stmt_mark_.has_value()) {
    if (stmt_mark_->listen_len <= pending_listen_ops_.size()) {
      pending_listen_ops_.resize(stmt_mark_->listen_len);
    }
    if (stmt_mark_->notify_len <= pending_notifies_.size()) {
      pending_notifies_.resize(stmt_mark_->notify_len);
    }
    stmt_mark_.reset();
  }
}

size_t SessionNotifyState::savepoint_depth() const noexcept {
  std::lock_guard<std::mutex> lk(stage_mu_);
  return savepoints_.size();
}

std::vector<PendingNotify> SessionNotifyState::DeduplicateNotifies(
    std::vector<PendingNotify> raw) {
  if (raw.size() <= 1u) {
    return raw;
  }

  // Keep `raw` alive while hashing string_views into it, then compact unique
  // entries in first-occurrence order.
  ankerl::unordered_dense::set<ChannelPayloadKey, ChannelPayloadKeyHash> seen;
  seen.reserve(raw.size());

  std::vector<size_t> keep_indices;
  keep_indices.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    if (seen.emplace(ChannelPayloadKey{raw[i].channel, raw[i].payload})
            .second) {
      keep_indices.push_back(i);
    }
  }

  if (keep_indices.size() == raw.size()) {
    return raw;
  }

  std::vector<PendingNotify> out;
  out.reserve(keep_indices.size());
  for (size_t idx : keep_indices) {
    out.push_back(std::move(raw[idx]));
  }
  return out;
}

}  // namespace rocksql
