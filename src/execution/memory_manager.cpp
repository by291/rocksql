// =============================================================================
// execution/memory_manager.cpp — Query Memory Manager & Per-Operator Tracker
// =============================================================================

#include "execution/memory_manager.hpp"

#include <algorithm>
#include <limits>

namespace rocksql {

// =============================================================================
// MemoryManager
// =============================================================================

MemoryManager::MemoryManager(uint64_t max_query_memory_bytes) noexcept
    : max_query_memory_bytes_(max_query_memory_bytes) {}

void MemoryManager::UpdatePeak(uint64_t candidate) noexcept {
  uint64_t observed = peak_bytes_.load(std::memory_order_relaxed);
  while (candidate > observed &&
         !peak_bytes_.compare_exchange_weak(
             observed, candidate, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

bool MemoryManager::TryReserve(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return true;
  }

  uint64_t current = current_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    // Guard against uint64_t wraparound before checking the configured ceiling.
    if (bytes > std::numeric_limits<uint64_t>::max() - current) {
      return false;
    }

    const uint64_t next = current + bytes;
    if (max_query_memory_bytes_ > 0 && next > max_query_memory_bytes_) {
      return false;
    }

    if (current_bytes_.compare_exchange_weak(current, next,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
      UpdatePeak(next);
      return true;
    }
  }
}

void MemoryManager::ForceReserve(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return;
  }

  uint64_t current = current_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next =
        (bytes > std::numeric_limits<uint64_t>::max() - current)
            ? std::numeric_limits<uint64_t>::max()
            : (current + bytes);

    if (current_bytes_.compare_exchange_weak(current, next,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
      UpdatePeak(next);
      return;
    }
  }
}

void MemoryManager::Release(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return;
  }

  // Use saturating CAS subtraction so even unexpected double-release bugs
  // cannot wrap `current_bytes_` to UINT64_MAX.
  uint64_t current = current_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next = (bytes >= current) ? 0 : (current - bytes);
    if (current_bytes_.compare_exchange_weak(current, next,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
      return;
    }
  }
}

bool MemoryManager::WouldExceedLimit(uint64_t additional_bytes) const noexcept {
  if (max_query_memory_bytes_ == 0) {
    return false;
  }

  const uint64_t current = current_bytes_.load(std::memory_order_relaxed);
  if (current > max_query_memory_bytes_) {
    return true;
  }

  return additional_bytes > (max_query_memory_bytes_ - current);
}

// =============================================================================
// MemoryTracker
// =============================================================================

MemoryTracker::~MemoryTracker() noexcept {
  if (used_bytes_ > 0) {
    if (manager_ != nullptr) {
      manager_->Release(used_bytes_);
    }
    used_bytes_ = 0;
  }
}

void MemoryTracker::Reserve(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return;
  }

  const uint64_t headroom =
      std::numeric_limits<uint64_t>::max() - used_bytes_;
  const uint64_t delta = std::min(bytes, headroom);
  used_bytes_ += delta;
  if (used_bytes_ > peak_bytes_) {
    peak_bytes_ = used_bytes_;
  }

  if (manager_ != nullptr) {
    manager_->ForceReserve(delta);
  }
}

bool MemoryTracker::TryReserve(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return true;
  }

  if (bytes > std::numeric_limits<uint64_t>::max() - used_bytes_) {
    return false;
  }

  if (work_mem_bytes_ > 0 && (used_bytes_ > work_mem_bytes_ ||
                              bytes > (work_mem_bytes_ - used_bytes_))) {
    return false;
  }

  if (manager_ != nullptr && !manager_->TryReserve(bytes)) {
    return false;
  }

  used_bytes_ += bytes;
  if (used_bytes_ > peak_bytes_) {
    peak_bytes_ = used_bytes_;
  }
  return true;
}

void MemoryTracker::Release(uint64_t bytes) noexcept {
  if (bytes == 0 || used_bytes_ == 0) {
    return;
  }

  const uint64_t delta = std::min(bytes, used_bytes_);
  used_bytes_ -= delta;

  if (manager_ != nullptr) {
    manager_->Release(delta);
  }
}

void MemoryTracker::RecordSpill(uint64_t bytes, uint32_t runs,
                                uint64_t uncompressed_bytes) noexcept {
  spilled_bytes_ += bytes;
  spilled_uncompressed_bytes_ +=
      (uncompressed_bytes > 0) ? uncompressed_bytes : bytes;
  spill_count_ += runs;
}

bool MemoryTracker::ShouldSpill(uint64_t additional_bytes) const noexcept {
  if (work_mem_bytes_ > 0) {
    if (used_bytes_ > work_mem_bytes_ ||
        additional_bytes > (work_mem_bytes_ - used_bytes_)) {
      return true;
    }
  }

  if (manager_ != nullptr && manager_->WouldExceedLimit(additional_bytes)) {
    return true;
  }

  return false;
}

}  // namespace rocksql
