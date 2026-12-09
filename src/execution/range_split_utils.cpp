// =============================================================================
// execution/range_split_utils.cpp — Prefix-Free Midpoint & Work-Stealing Ranges
// =============================================================================

#include "execution/range_split_utils.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

#include "execution/exec_context.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {

std::optional<std::string> ComputeMidpointKey(std::string_view lo,
                                              std::string_view hi) {
  return KeyCodec::ComputeMidpointKey(lo, hi);
}

void DynamicRangeQueue::Init(std::vector<KeyRange> initial_ranges,
                             uint32_t effective_workers, bool allow_wait,
                             const ExecContext* exec_ctx) {
  std::lock_guard<std::mutex> lk(mu_);
  pending_.clear();
  for (KeyRange& rng : initial_ranges) {
    if (rng.start_key < rng.end_key) {
      pending_.push_back(std::move(rng));
    }
  }
  pending_count_.store(pending_.size(), std::memory_order_release);

  effective_workers_ = std::max<uint32_t>(1, effective_workers);
  allow_wait_ = allow_wait;
  closed_ = false;
  exec_ctx_ = exec_ctx;

  slots_ = std::make_unique<ActiveSlot[]>(effective_workers_);
  slot_count_ = effective_workers_;
}

void DynamicRangeQueue::OverPartitionInitial(size_t target_morsels,
                                             uint32_t max_depth) {
  std::lock_guard<std::mutex> lk(mu_);
  if (pending_.empty() || pending_.size() >= target_morsels) {
    return;
  }

  // Breadth-first bisection rounds so all initial ranges split evenly without
  // over-splitting one narrow sub-range.
  for (uint32_t depth = 0;
       depth < max_depth && pending_.size() < target_morsels; ++depth) {
    const size_t round_count = pending_.size();
    bool any_split = false;

    for (size_t i = 0; i < round_count; ++i) {
      KeyRange cur = std::move(pending_.front());
      pending_.pop_front();

      if (pending_.size() + 1 < target_morsels) {
        auto mid = ComputeMidpointKey(cur.start_key, cur.end_key);
        if (mid.has_value()) {
          pending_.push_back(KeyRange{std::move(cur.start_key), *mid});
          pending_.push_back(
              KeyRange{std::move(*mid), std::move(cur.end_key)});
          any_split = true;
          continue;
        }
      }

      pending_.push_back(std::move(cur));
    }

    if (!any_split) {
      break;
    }
  }

  pending_count_.store(pending_.size(), std::memory_order_release);
}

bool DynamicRangeQueue::HasSplittableActiveVictimLocked(
    uint32_t self_worker_id, uint32_t* out_victim) const noexcept {
  uint32_t best_victim = 0;
  uint64_t best_rows = 0;
  bool found = false;

  for (uint32_t i = 0; i < slot_count_; ++i) {
    if (i == self_worker_id) {
      continue;
    }
    if (!slots_[i].active.load(std::memory_order_acquire)) {
      continue;
    }
    if (slots_[i].splits_done.load(std::memory_order_relaxed) >=
        kMaxDynamicSplitsPerWorker) {
      continue;
    }

    const uint64_t rows = slots_[i].rows_scanned.load(std::memory_order_relaxed);
    if (!found || rows > best_rows) {
      best_rows = rows;
      best_victim = i;
      found = true;
    }
  }

  if (found && out_victim != nullptr) {
    *out_victim = best_victim;
  }
  return found;
}

bool DynamicRangeQueue::ClaimRange(uint32_t worker_id, KeyRange* out_range) {
  if (out_range == nullptr) {
    return false;
  }

  std::unique_lock<std::mutex> lk(mu_);

  while (true) {
    if (closed_) {
      return false;
    }

    if (exec_ctx_ != nullptr && !exec_ctx_->CheckCancelled().ok()) {
      return false;
    }

    if (!pending_.empty()) {
      *out_range = std::move(pending_.front());
      pending_.pop_front();
      pending_count_.store(pending_.size(), std::memory_order_release);

      if (worker_id < slot_count_) {
        slots_[worker_id].rows_scanned.store(0, std::memory_order_relaxed);
        slots_[worker_id].steal_requested.store(false,
                                                std::memory_order_relaxed);
        slots_[worker_id].splits_done.store(0, std::memory_order_relaxed);
        slots_[worker_id].active.store(true, std::memory_order_release);
      }
      return true;
    }

    // Streaming Gather mode (`!allow_wait_`): NEVER block on `cv_`, ensuring
    // suspended portals hold zero pool threads.
    if (!allow_wait_) {
      return false;
    }

    uint32_t victim = 0;
    if (!HasSplittableActiveVictimLocked(worker_id, &victim)) {
      return false;
    }

    // Signal the busiest splittable active peer to split at its next 1024-row
    // chunk boundary and wait briefly with periodic cancellation checks.
    slots_[victim].steal_requested.store(true, std::memory_order_release);
    cv_.wait_for(lk, std::chrono::milliseconds(2), [&]() {
      return closed_ || !pending_.empty() ||
             !slots_[victim].active.load(std::memory_order_acquire) ||
             !slots_[victim].steal_requested.load(std::memory_order_acquire);
    });
  }
}

void DynamicRangeQueue::MaybeSplitActive(uint32_t worker_id,
                                         std::string_view next_key,
                                         std::string* local_end,
                                         uint64_t rows_in_range) {
  if (local_end == nullptr || worker_id >= slot_count_) {
    return;
  }

  ActiveSlot& slot = slots_[worker_id];
  slot.rows_scanned.store(rows_in_range, std::memory_order_relaxed);

  if (slot.splits_done.load(std::memory_order_relaxed) >=
      kMaxDynamicSplitsPerWorker) {
    if (slot.steal_requested.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(mu_);
      slot.steal_requested.store(false, std::memory_order_release);
      cv_.notify_all();
    }
    return;
  }

  const bool steal_req = slot.steal_requested.load(std::memory_order_acquire);
  const bool proactive =
      (rows_in_range >= kMinRowsBeforeSteal) &&
      (pending_count_.load(std::memory_order_relaxed) < effective_workers_);

  if (!steal_req && !proactive) {
    return;
  }

  auto mid = ComputeMidpointKey(next_key, *local_end);
  if (!mid.has_value()) {
    // Range cannot be split further (e.g. adjacent keys): bump `splits_done`
    // to cap so idle thieves stop targeting this range immediately.
    slot.splits_done.store(kMaxDynamicSplitsPerWorker,
                           std::memory_order_relaxed);
    if (steal_req) {
      std::lock_guard<std::mutex> lk(mu_);
      slot.steal_requested.store(false, std::memory_order_release);
      cv_.notify_all();
    }
    return;
  }

  // Victim shrinks its own exclusive upper bound to `mid` and publishes the
  // strictly disjoint tail `[mid, old_end)` onto `pending_`.
  std::string old_end = std::move(*local_end);
  *local_end = *mid;

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!closed_) {
      pending_.push_back(KeyRange{std::move(*mid), std::move(old_end)});
      pending_count_.store(pending_.size(), std::memory_order_release);
    }
    slot.splits_done.fetch_add(1, std::memory_order_relaxed);
    slot.steal_requested.store(false, std::memory_order_release);
    cv_.notify_all();
  }
}

void DynamicRangeQueue::MarkWorkerInactive(uint32_t worker_id) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (worker_id < slot_count_) {
    slots_[worker_id].active.store(false, std::memory_order_release);
    slots_[worker_id].steal_requested.store(false, std::memory_order_release);
  }
  cv_.notify_all();
}

void DynamicRangeQueue::Close() noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    pending_.clear();
    pending_count_.store(0, std::memory_order_release);
    for (size_t i = 0; i < slot_count_; ++i) {
      slots_[i].active.store(false, std::memory_order_release);
      slots_[i].steal_requested.store(false, std::memory_order_release);
    }
  }
  cv_.notify_all();
}

}  // namespace rocksql
