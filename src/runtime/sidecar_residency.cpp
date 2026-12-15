// =============================================================================
// runtime/sidecar_residency.cpp — Shared Sidecar Residency & LRU Eviction Gate
// =============================================================================

#include "runtime/sidecar_residency.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <utility>

#include "common/obs/blocking_wait_scope.hpp"

namespace rocksql {

// =============================================================================
// SidecarResidencyGate
// =============================================================================

uint64_t SidecarResidencyGate::current_epoch() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return epoch_;
}

uint64_t SidecarResidencyGate::evict_count() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return evict_count_;
}

uint64_t SidecarResidencyGate::reload_count() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return reload_count_;
}

std::string SidecarResidencyGate::last_error() const {
  std::lock_guard<std::mutex> lk(mu_);
  return last_error_;
}

void SidecarResidencyGate::TouchLru(uint64_t now_ns) noexcept {
  uint64_t prev = last_access_ns_.load(std::memory_order_relaxed);
  while (now_ns > prev && !last_access_ns_.compare_exchange_weak(
                              prev, now_ns, std::memory_order_relaxed,
                              std::memory_order_relaxed)) {}
}

void SidecarResidencyGate::InitializeEvicted() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  state_ = SidecarResidencyState::EVICTED;
  state_atomic_.store(state_, std::memory_order_release);
  ++epoch_;
}

bool SidecarResidencyGate::TryMarkEvicted(uint64_t expected_epoch,
                                          uint64_t* new_epoch) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (state_ != SidecarResidencyState::READY || epoch_ != expected_epoch) {
    return false;
  }

  state_ = SidecarResidencyState::EVICTED;
  state_atomic_.store(state_, std::memory_order_release);
  ++epoch_;
  ++evict_count_;
  if (new_epoch != nullptr) {
    *new_epoch = epoch_;
  }
  return true;
}

bool SidecarResidencyGate::TryBeginReload(uint64_t now_ns,
                                          uint64_t* reload_epoch_out) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (state_ != SidecarResidencyState::EVICTED) {
    return false;
  }
  if (now_ns < reload_backoff_until_ns_) {
    return false;
  }

  state_ = SidecarResidencyState::RELOADING;
  state_atomic_.store(state_, std::memory_order_release);
  ++epoch_;
  if (reload_epoch_out != nullptr) {
    *reload_epoch_out = epoch_;
  }
  return true;
}

bool SidecarResidencyGate::CompleteReload(uint64_t reload_epoch) noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (state_ != SidecarResidencyState::RELOADING || epoch_ != reload_epoch) {
      return false;
    }

    state_ = SidecarResidencyState::READY;
    state_atomic_.store(state_, std::memory_order_release);
    ++epoch_;
    ++reload_count_;
    reload_backoff_until_ns_ = 0;
    last_error_.clear();
  }

  // Always notify outside `mu_` to avoid waking threads onto a held mutex.
  cv_.notify_all();
  return true;
}

void SidecarResidencyGate::AbortReloadToEvicted(uint64_t reload_epoch,
                                                uint64_t now_ns,
                                                uint64_t backoff_ns,
                                                std::string err) noexcept {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (state_ == SidecarResidencyState::RELOADING && epoch_ == reload_epoch) {
      state_ = SidecarResidencyState::EVICTED;
      state_atomic_.store(state_, std::memory_order_release);
      ++epoch_;
      reload_backoff_until_ns_ =
          (backoff_ns > std::numeric_limits<uint64_t>::max() - now_ns)
              ? std::numeric_limits<uint64_t>::max()
              : (now_ns + backoff_ns);
      last_error_ = std::move(err);
      should_notify = true;
    }
  }

  if (should_notify) {
    cv_.notify_all();
  }
}

bool SidecarResidencyGate::TryBeginResync(uint64_t* resync_epoch_out) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (state_ != SidecarResidencyState::READY &&
      state_ != SidecarResidencyState::EVICTED) {
    return false;
  }

  state_ = SidecarResidencyState::RESYNCING;
  state_atomic_.store(state_, std::memory_order_release);
  ++epoch_;
  if (resync_epoch_out != nullptr) {
    *resync_epoch_out = epoch_;
  }
  return true;
}

bool SidecarResidencyGate::CompleteResync(uint64_t resync_epoch) noexcept {
  bool completed = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (state_ == SidecarResidencyState::RESYNCING && epoch_ == resync_epoch) {
      state_ = SidecarResidencyState::READY;
      state_atomic_.store(state_, std::memory_order_release);
      ++epoch_;
      reload_backoff_until_ns_ = 0;
      last_error_.clear();
      completed = true;
    }
  }

  if (completed) {
    cv_.notify_all();
  }
  return completed;
}

void SidecarResidencyGate::AbortResyncToEvicted(
    uint64_t resync_epoch) noexcept {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (state_ == SidecarResidencyState::RESYNCING && epoch_ == resync_epoch) {
      state_ = SidecarResidencyState::EVICTED;
      state_atomic_.store(state_, std::memory_order_release);
      ++epoch_;
      should_notify = true;
    }
  }

  if (should_notify) {
    cv_.notify_all();
  }
}

void SidecarResidencyGate::MarkFailed(std::string err) noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    state_ = SidecarResidencyState::FAILED;
    state_atomic_.store(state_, std::memory_order_release);
    ++epoch_;
    last_error_ = std::move(err);
  }

  cv_.notify_all();
}

Status SidecarResidencyGate::WaitWhileReloading(
    uint64_t timeout_ms, const std::function<Status()>& cancel_check) const {
  if (state_atomic_.load(std::memory_order_acquire) !=
      SidecarResidencyState::RELOADING) {
    return Status::Ok();
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  constexpr auto kPollSlice = std::chrono::milliseconds(10);

  for (;;) {
    // Poll caller cancellation strictly outside `mu_`.
    if (cancel_check) {
      if (Status st = cancel_check(); !st.ok()) {
        return st;
      }
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      if (state_atomic_.load(std::memory_order_acquire) !=
          SidecarResidencyState::RELOADING) {
        return Status::Ok();
      }
      return Status::Errorf(SqlState::QUERY_CANCELED,
                            "sidecar reload wait timed out after {} ms",
                            timeout_ms);
    }

    const auto remaining = deadline - now;
    const auto wait_for_dur = (remaining < kPollSlice) ? remaining : kPollSlice;

    std::unique_lock<std::mutex> lk(mu_);
    if (state_ != SidecarResidencyState::RELOADING) {
      return Status::Ok();
    }

    ScopedBlockingWait blocking_scope;
    const bool done = cv_.wait_for(lk, wait_for_dur, [this]() {
      return state_ != SidecarResidencyState::RELOADING;
    });
    if (done) {
      return Status::Ok();
    }
  }
}

// =============================================================================
// SelectLruEvictionVictims
// =============================================================================

std::vector<uint64_t> SelectLruEvictionVictims(
    std::span<const LruEvictionCandidate> candidates, uint64_t bytes_needed,
    uint64_t exclude_id) {
  if (bytes_needed == 0u || candidates.empty()) {
    return {};
  }

  std::vector<LruEvictionCandidate> eligible;
  eligible.reserve(candidates.size());
  for (const LruEvictionCandidate& c : candidates) {
    if (!c.evictable || c.resident_bytes == 0u || c.id == exclude_id) {
      continue;
    }
    eligible.push_back(c);
  }

  std::sort(eligible.begin(), eligible.end(),
            [](const LruEvictionCandidate& a, const LruEvictionCandidate& b) {
              if (a.last_access_ns != b.last_access_ns) {
                return a.last_access_ns < b.last_access_ns;
              }
              return a.id < b.id;
            });

  std::vector<uint64_t> victims;
  victims.reserve(eligible.size());
  uint64_t reclaimed = 0;
  for (const LruEvictionCandidate& c : eligible) {
    victims.push_back(c.id);
    if (c.resident_bytes >= bytes_needed - reclaimed) {
      break;
    }
    reclaimed += c.resident_bytes;
  }

  return victims;
}

}  // namespace rocksql
