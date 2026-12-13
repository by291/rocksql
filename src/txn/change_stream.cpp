// =============================================================================
// txn/change_stream.cpp — Async Post-Commit Bounded Change Stream
// =============================================================================

#include "txn/change_stream.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "runtime/observability/logging.hpp"

namespace rocksql {

// =============================================================================
// ChangeStream::State — Shared Synchronized Ring & Atomic Subscriber Mask
// =============================================================================

struct ChangeStream::State {
  explicit State(ChangeStreamConfig cfg,
                 std::function<uint64_t()> ts_sampler)
      : config(cfg), visible_ts_sampler(std::move(ts_sampler)) {}

  // Recomputes lock-free hot-path subscriber atomics from the authoritative
  // `subscribers` registry. Caller MUST hold `mu`.
  void RebuildSubscriberMasksLocked() noexcept {
    uint32_t total = 0;
    uint32_t all_tables = 0;
    uint64_t mask = 0;

    for (const auto& [sub_id, table_set] : subscribers) {
      (void)sub_id;
      ++total;
      if (table_set.empty()) {
        ++all_tables;
      } else {
        for (uint32_t tid : table_set) {
          mask |= (uint64_t{1} << (tid & 63u));
        }
      }
    }

    all_table_subscribers.store(all_tables, std::memory_order_release);
    subscribed_table_mask.store(mask, std::memory_order_release);
    active_subscribers.store(total, std::memory_order_release);
  }

  void PublishOversizedLocked(uint64_t max_commit_ts) {
    if (closed) {
      return;
    }

    const uint64_t seq = next_seq_no++;
    ring.clear();
    ring_bytes = 0;
    evicted_through_seq_no = std::max(evicted_through_seq_no, seq);
    evicted_through_ts = std::max(evicted_through_ts, max_commit_ts);
    latest_published_ts = std::max(latest_published_ts, max_commit_ts);
    cv.notify_all();
  }

  ChangeStreamConfig config;
  std::function<uint64_t()> visible_ts_sampler;

  // Lock-free hot-path atomics read by `TxnManager` Stage 1/3.
  std::atomic<uint32_t> active_subscribers{0};
  std::atomic<uint32_t> all_table_subscribers{0};
  std::atomic<uint64_t> subscribed_table_mask{0};
  std::atomic<uint64_t> subscription_epoch{0};

  // Strict leaf mutex protecting the ring buffer, cursors, and subscriber map.
  std::mutex mu;
  std::condition_variable cv;
  bool closed = false;

  uint64_t next_sub_id = 1;
  uint64_t next_seq_no = 1;
  uint64_t evicted_through_seq_no = 0;
  uint64_t evicted_through_ts = 0;
  uint64_t latest_published_ts = 0;
  size_t ring_bytes = 0;

  std::deque<ChangeBatch> ring;
  std::unordered_map<uint64_t, std::unordered_set<uint32_t>> subscribers;
};

namespace {

size_t ComputeBatchBytes(const ChangeBatch& batch) noexcept {
  size_t total = 0;
  for (const ChangeEvent& ev : batch.events) {
    total += ChangeStream::EstimateEventBytes(ev);
  }
  return total;
}

}  // namespace

// =============================================================================
// ChangeStream::Subscription — RAII Subscriber Handle
// =============================================================================

ChangeStream::Subscription::Subscription(
    std::weak_ptr<State> state, uint64_t id, uint64_t next_seq_no,
    uint64_t attached_visible_ts, std::vector<uint32_t> table_ids,
    std::unordered_set<uint32_t> table_filter)
    : state_(std::move(state)),
      id_(id),
      next_seq_no_(next_seq_no),
      attached_visible_ts_(attached_visible_ts),
      table_ids_(std::move(table_ids)),
      table_filter_(std::move(table_filter)),
      open_(id != 0) {}

ChangeStream::Subscription::~Subscription() { Close(); }

ChangeStream::Subscription::Subscription(Subscription&& other) noexcept
    : state_(std::move(other.state_)),
      id_(other.id_),
      next_seq_no_(other.next_seq_no_),
      attached_visible_ts_(other.attached_visible_ts_),
      table_ids_(std::move(other.table_ids_)),
      table_filter_(std::move(other.table_filter_)),
      open_(other.open_) {
  other.id_ = 0;
  other.next_seq_no_ = 1;
  other.attached_visible_ts_ = 0;
  other.open_ = false;
  other.state_.reset();
}

ChangeStream::Subscription& ChangeStream::Subscription::operator=(
    Subscription&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Close();
  state_ = std::move(other.state_);
  id_ = other.id_;
  next_seq_no_ = other.next_seq_no_;
  attached_visible_ts_ = other.attached_visible_ts_;
  table_ids_ = std::move(other.table_ids_);
  table_filter_ = std::move(other.table_filter_);
  open_ = other.open_;

  other.id_ = 0;
  other.next_seq_no_ = 1;
  other.attached_visible_ts_ = 0;
  other.open_ = false;
  other.state_.reset();
  return *this;
}

void ChangeStream::Subscription::Close() {
  if (!open_) {
    return;
  }
  open_ = false;

  if (auto state = state_.lock()) {
    std::lock_guard<std::mutex> lock(state->mu);
    if (state->subscribers.erase(id_) > 0) {
      state->RebuildSubscriberMasksLocked();
    }
  }
  state_.reset();
}

// =============================================================================
// ChangeStream Implementation
// =============================================================================

ChangeStream::ChangeStream(ChangeStreamConfig config,
                           std::function<uint64_t()> visible_ts_sampler) {
  config.max_ring_bytes = std::max<size_t>(1u, config.max_ring_bytes);
  config.max_ring_batches = std::max<size_t>(1u, config.max_ring_batches);
  config_ = config;
  state_ = std::make_shared<State>(config_, std::move(visible_ts_sampler));
}

ChangeStream::~ChangeStream() { Close(); }

bool ChangeStream::HasAnySubscriber() const noexcept {
  return state_->active_subscribers.load(std::memory_order_acquire) > 0;
}

bool ChangeStream::IsTableSubscribed(uint32_t table_id) const noexcept {
  if (state_->all_table_subscribers.load(std::memory_order_acquire) > 0) {
    return true;
  }
  const uint64_t bit = uint64_t{1} << (table_id & 63u);
  return (state_->subscribed_table_mask.load(std::memory_order_acquire) &
          bit) != 0;
}

uint64_t ChangeStream::SubscriptionEpoch() const noexcept {
  return state_->subscription_epoch.load(std::memory_order_seq_cst);
}

ChangeStream::Subscription ChangeStream::Subscribe(
    std::vector<uint32_t> table_ids) {
  std::sort(table_ids.begin(), table_ids.end());
  table_ids.erase(std::unique(table_ids.begin(), table_ids.end()),
                  table_ids.end());

  std::unordered_set<uint32_t> filter_set(table_ids.begin(), table_ids.end());

  std::lock_guard<std::mutex> lock(state_->mu);
  if (state_->closed) {
    return Subscription();
  }

  const uint64_t sub_id = state_->next_sub_id++;
  const uint64_t start_seq = state_->next_seq_no;

  state_->subscribers.emplace(sub_id, filter_set);
  state_->RebuildSubscriberMasksLocked();

  // Dekker total-order fence paired with `TxnManager` Stage 1->3:
  //   1. Publish updated masks (`release`),
  //   2. Increment `subscription_epoch` (`seq_cst`),
  //   3. Sample `visible_ts_sampler()` (`CommitWatermarkTracker::VisibleTs()`,
  //      `seq_cst`).
  // Any concurrent commit either observes the new masks/epoch in Stage 1 or
  // Stage 3, or its `watermark_->Complete()` is already reflected in
  // `visible_ts`.
  state_->subscription_epoch.fetch_add(1, std::memory_order_seq_cst);
  const uint64_t visible_ts = state_->visible_ts_sampler
                                  ? state_->visible_ts_sampler()
                                  : state_->latest_published_ts;

  return Subscription(state_, sub_id, start_seq, visible_ts,
                      std::move(table_ids), std::move(filter_set));
}

void ChangeStream::Publish(ChangeBatch batch) {
  if (batch.events.empty()) {
    return;
  }

  if (batch.approx_bytes == 0) {
    batch.approx_bytes = ComputeBatchBytes(batch);
  }

  std::unique_lock<std::mutex> lock(state_->mu);
  if (state_->closed) {
    return;
  }

  // Never allow a single batch to breach `max_ring_bytes`; degrade cleanly to
  // `PublishOversized` so consumers resync from RocksDB with bounded RAM.
  if (batch.approx_bytes > state_->config.max_ring_bytes) {
    const uint64_t max_ts = batch.max_commit_ts;
    const size_t batch_bytes = batch.approx_bytes;
    const size_t max_ring = state_->config.max_ring_bytes;
    const size_t active_subs = state_->subscribers.size();
    state_->PublishOversizedLocked(max_ts);
    lock.unlock();

    RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "change_stream_oversized_reset",
                        KV("max_commit_ts", max_ts),
                        KV("batch_bytes", batch_bytes),
                        KV("max_ring_bytes", max_ring),
                        KV("active_subscribers", active_subs));
    return;
  }

  batch.seq_no = state_->next_seq_no++;
  state_->latest_published_ts =
      std::max(state_->latest_published_ts, batch.max_commit_ts);
  state_->ring_bytes += batch.approx_bytes;
  state_->ring.push_back(std::move(batch));

  // Enforce both byte and batch-count ring ceilings by evicting oldest front
  // entries and advancing the eviction horizon.
  while (!state_->ring.empty() &&
         (state_->ring_bytes > state_->config.max_ring_bytes ||
          state_->ring.size() > state_->config.max_ring_batches)) {
    const ChangeBatch& front = state_->ring.front();
    state_->evicted_through_seq_no =
        std::max(state_->evicted_through_seq_no, front.seq_no);
    state_->evicted_through_ts =
        std::max(state_->evicted_through_ts, front.max_commit_ts);
    state_->ring_bytes -= front.approx_bytes;
    state_->ring.pop_front();
  }

  state_->cv.notify_all();
}

void ChangeStream::PublishOversized(uint64_t min_commit_ts,
                                    uint64_t max_commit_ts) {
  (void)min_commit_ts;
  size_t max_ring = 0;
  size_t active_subs = 0;
  {
    std::lock_guard<std::mutex> lock(state_->mu);
    max_ring = state_->config.max_ring_bytes;
    active_subs = state_->subscribers.size();
    state_->PublishOversizedLocked(max_commit_ts);
  }

  RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "change_stream_oversized_reset",
                      KV("max_commit_ts", max_commit_ts),
                      KV("batch_bytes", 0u), KV("max_ring_bytes", max_ring),
                      KV("active_subscribers", active_subs));
}

ChangePollStatus ChangeStream::Poll(Subscription* sub, uint64_t timeout_ms,
                                    std::vector<ChangeBatch>* out,
                                    uint64_t* resync_through_ts_out) {
  if (out != nullptr) {
    out->clear();
  }
  if (resync_through_ts_out != nullptr) {
    *resync_through_ts_out = 0;
  }
  if (sub == nullptr || !sub->is_open()) {
    return ChangePollStatus::CLOSED;
  }

  const bool non_blocking = (timeout_ms == 0);
  // Clamp timeout to avoid steady_clock overflow on extreme callers.
  constexpr uint64_t kMaxPollTimeoutMs = 3600ULL * 1000ULL * 24ULL;
  const auto deadline =
      non_blocking
          ? std::chrono::steady_clock::time_point{}
          : (std::chrono::steady_clock::now() +
             std::chrono::milliseconds(std::min(timeout_ms, kMaxPollTimeoutMs)));

  std::unique_lock<std::mutex> lock(state_->mu);

  for (;;) {
    // Slow-consumer or oversized-commit eviction check always takes precedence
    // over returning partial post-gap batches.
    if (sub->next_seq_no_ <= state_->evicted_through_seq_no) {
      const uint64_t sub_id = sub->id();
      const uint64_t sub_next = sub->next_seq_no_;
      const uint64_t ev_seq = state_->evicted_through_seq_no;
      const uint64_t ev_ts = state_->evicted_through_ts;
      const uint64_t latest_ts = state_->latest_published_ts;
      if (resync_through_ts_out != nullptr) {
        *resync_through_ts_out = latest_ts;
      }
      lock.unlock();

      RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "change_stream_resync_required",
                          KV("sub_id", sub_id), KV("sub_next_seq", sub_next),
                          KV("evicted_seq", ev_seq), KV("evicted_ts", ev_ts),
                          KV("latest_ts", latest_ts));
      return ChangePollStatus::RESYNC_REQUIRED;
    }

    // Drain any buffered batches starting at `sub->next_seq_no_`.
    if (!state_->ring.empty() &&
        state_->ring.back().seq_no >= sub->next_seq_no_) {
      auto it = std::lower_bound(
          state_->ring.begin(), state_->ring.end(), sub->next_seq_no_,
          [](const ChangeBatch& b, uint64_t seq) { return b.seq_no < seq; });

      bool matched_any = false;
      for (; it != state_->ring.end(); ++it) {
        sub->next_seq_no_ = it->seq_no + 1;

        if (sub->table_filter_.empty()) {
          matched_any = true;
          if (out != nullptr) {
            out->push_back(*it);
          }
          continue;
        }

        ChangeBatch filtered;
        filtered.seq_no = it->seq_no;
        bool has_match = false;
        for (const ChangeEvent& ev : it->events) {
          if (sub->table_filter_.contains(ev.table_id)) {
            if (!has_match) {
              filtered.min_commit_ts = ev.commit_ts;
              filtered.max_commit_ts = ev.commit_ts;
              has_match = true;
            } else {
              filtered.min_commit_ts =
                  std::min(filtered.min_commit_ts, ev.commit_ts);
              filtered.max_commit_ts =
                  std::max(filtered.max_commit_ts, ev.commit_ts);
            }
            filtered.approx_bytes += EstimateEventBytes(ev);
            if (out != nullptr) {
              filtered.events.push_back(ev);
            }
          }
        }

        if (has_match) {
          matched_any = true;
          if (out != nullptr) {
            out->push_back(std::move(filtered));
          }
        }
      }

      if (matched_any) {
        return ChangePollStatus::OK;
      }
    }

    if (state_->closed) {
      return ChangePollStatus::CLOSED;
    }
    if (non_blocking) {
      return ChangePollStatus::TIMEOUT;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return ChangePollStatus::TIMEOUT;
    }

    const bool woke = state_->cv.wait_until(lock, deadline, [&]() {
      return state_->closed ||
             sub->next_seq_no_ <= state_->evicted_through_seq_no ||
             (!state_->ring.empty() &&
              state_->ring.back().seq_no >= sub->next_seq_no_);
    });
    if (!woke) {
      // Re-check eviction/close before reporting TIMEOUT in case of race.
      if (sub->next_seq_no_ <= state_->evicted_through_seq_no) {
        const uint64_t sub_id = sub->id();
        const uint64_t sub_next = sub->next_seq_no_;
        const uint64_t ev_seq = state_->evicted_through_seq_no;
        const uint64_t ev_ts = state_->evicted_through_ts;
        const uint64_t latest_ts = state_->latest_published_ts;
        if (resync_through_ts_out != nullptr) {
          *resync_through_ts_out = latest_ts;
        }
        lock.unlock();

        RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "change_stream_resync_required",
                            KV("sub_id", sub_id), KV("sub_next_seq", sub_next),
                            KV("evicted_seq", ev_seq), KV("evicted_ts", ev_ts),
                            KV("latest_ts", latest_ts));
        return ChangePollStatus::RESYNC_REQUIRED;
      }
      if (state_->closed) {
        return ChangePollStatus::CLOSED;
      }
      return ChangePollStatus::TIMEOUT;
    }
  }
}

uint64_t ChangeStream::ResetCursorToLatest(Subscription* sub) {
  if (sub == nullptr || !sub->is_open()) {
    return 0;
  }
  std::lock_guard<std::mutex> lock(state_->mu);
  sub->next_seq_no_ = state_->next_seq_no;
  return state_->visible_ts_sampler ? state_->visible_ts_sampler()
                                    : state_->latest_published_ts;
}

void ChangeStream::Close() {
  std::lock_guard<std::mutex> lock(state_->mu);
  if (state_->closed) {
    return;
  }
  state_->closed = true;
  state_->cv.notify_all();
}

}  // namespace rocksql
