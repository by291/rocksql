// =============================================================================
// execution/memory_manager.cpp — Query Memory Manager & Per-Operator Tracker
// =============================================================================
//
// Implements lock-free instance-wide query memory accounting with cooperative
// dynamic budget arbitration across concurrent spillable operators:
//   - Separate `spillable_bytes_` and `non_spillable_bytes_` atomics eliminate
//     torn cross-counter subtraction while keeping `CurrentBytes()` exact.
//   - Spillable `MemoryTracker`s register strictly on `0 -> >0` transitions
//     (after reservation succeeds) and unregister on `>0 -> 0` transitions,
//     avoiding leaked counts on failed `TryReserve()`.
//   - `ComputeArbitratedBudget()` guarantees a non-zero floor
//     `min(W, kMinArbitratedWorkMemBytes)` so concurrent saturation never
//     returns `0` (`UNLIMITED`) or triggers 1-row spill thrashing.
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

uint64_t MemoryManager::SaturatingAdd(std::atomic<uint64_t>* counter,
                                      uint64_t bytes) noexcept {
  uint64_t current = counter->load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next =
        (bytes > std::numeric_limits<uint64_t>::max() - current)
            ? std::numeric_limits<uint64_t>::max()
            : (current + bytes);

    if (counter->compare_exchange_weak(current, next, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
      return next;
    }
  }
}

void MemoryManager::SaturatingSub(std::atomic<uint64_t>* counter,
                                  uint64_t bytes) noexcept {
  uint64_t current = counter->load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next = (bytes >= current) ? 0 : (current - bytes);
    if (counter->compare_exchange_weak(current, next, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
      return;
    }
  }
}

bool MemoryManager::TryReserve(uint64_t bytes, bool is_spillable) noexcept {
  if (bytes == 0) {
    return true;
  }

  std::atomic<uint64_t>* target =
      is_spillable ? &spillable_bytes_ : &non_spillable_bytes_;
  const std::atomic<uint64_t>* other =
      is_spillable ? &non_spillable_bytes_ : &spillable_bytes_;

  uint64_t cur_target = target->load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t cur_other = other->load(std::memory_order_relaxed);
    if (cur_target > std::numeric_limits<uint64_t>::max() - cur_other) {
      return false;
    }

    const uint64_t cur_total = cur_target + cur_other;
    if (bytes > std::numeric_limits<uint64_t>::max() - cur_total) {
      return false;
    }

    const uint64_t next_total = cur_total + bytes;
    if (max_query_memory_bytes_ > 0 && next_total > max_query_memory_bytes_) {
      return false;
    }

    const uint64_t next_target = cur_target + bytes;
    if (target->compare_exchange_weak(cur_target, next_target,
                                      std::memory_order_relaxed,
                                      std::memory_order_relaxed)) {
      UpdatePeak(next_total);
      return true;
    }
  }
}

void MemoryManager::ForceReserve(uint64_t bytes, bool is_spillable) noexcept {
  if (bytes == 0) {
    return;
  }

  std::atomic<uint64_t>* target =
      is_spillable ? &spillable_bytes_ : &non_spillable_bytes_;
  const std::atomic<uint64_t>* other =
      is_spillable ? &non_spillable_bytes_ : &spillable_bytes_;

  const uint64_t next_target = SaturatingAdd(target, bytes);
  const uint64_t cur_other = other->load(std::memory_order_relaxed);
  const uint64_t total =
      (next_target > std::numeric_limits<uint64_t>::max() - cur_other)
          ? std::numeric_limits<uint64_t>::max()
          : (next_target + cur_other);
  UpdatePeak(total);
}

void MemoryManager::Release(uint64_t bytes, bool is_spillable) noexcept {
  if (bytes == 0) {
    return;
  }

  std::atomic<uint64_t>* target =
      is_spillable ? &spillable_bytes_ : &non_spillable_bytes_;
  SaturatingSub(target, bytes);
}

void MemoryManager::TransferCategoryBytes(uint64_t bytes, bool from_spillable,
                                          bool to_spillable) noexcept {
  if (bytes == 0 || from_spillable == to_spillable) {
    return;
  }

  // Subtract from the source bucket BEFORE adding to the destination bucket so
  // `CurrentBytes()` (`spillable + non_spillable`) never transiently exceeds
  // its true value or inflates `PeakBytes()`.
  std::atomic<uint64_t>* src =
      from_spillable ? &spillable_bytes_ : &non_spillable_bytes_;
  std::atomic<uint64_t>* dst =
      to_spillable ? &spillable_bytes_ : &non_spillable_bytes_;
  SaturatingSub(src, bytes);
  (void)SaturatingAdd(dst, bytes);
}

void MemoryManager::RegisterSpillableTracker() noexcept {
  active_spillable_trackers_.fetch_add(1u, std::memory_order_relaxed);
}

void MemoryManager::UnregisterSpillableTracker() noexcept {
  uint32_t current = active_spillable_trackers_.load(std::memory_order_relaxed);
  while (current > 0u &&
         !active_spillable_trackers_.compare_exchange_weak(
             current, current - 1u, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

uint64_t MemoryManager::ComputeArbitratedBudget(
    uint64_t work_mem_bytes, uint64_t /*self_used_bytes*/) const noexcept {
  // Fast path (G1): unlimited global pool or non-spillable tracker incurs zero
  // arbitration overhead and preserves configured `work_mem_bytes` verbatim.
  if (work_mem_bytes == 0 || max_query_memory_bytes_ == 0) {
    return work_mem_bytes;
  }

  // Guaranteed non-zero floor prevents returning `0` (`UNLIMITED` sentinel)
  // and protects against 1-row spill thrashing under tight global pressure.
  const uint64_t min_floor =
      std::min<uint64_t>(work_mem_bytes, kMinArbitratedWorkMemBytes);
  const uint64_t global_cap = max_query_memory_bytes_;
  const uint64_t non_spill =
      non_spillable_bytes_.load(std::memory_order_relaxed);
  const uint64_t spill = spillable_bytes_.load(std::memory_order_relaxed);
  const uint32_t active_n = std::max<uint32_t>(
      1u, active_spillable_trackers_.load(std::memory_order_relaxed));

  const uint64_t pool = (global_cap > non_spill) ? (global_cap - non_spill) : 0;

  if (active_n == 1u) {
    return std::clamp<uint64_t>(pool, min_floor, work_mem_bytes);
  }

  // Fair per-operator share across all active spillable trackers.
  const uint64_t fair_share =
      std::clamp<uint64_t>(pool / active_n, min_floor, work_mem_bytes);

  // Under low global utilization (< 50% of `global_cap`), allow elastic
  // borrowing up to half the spillable pool so an active heavy operator is not
  // prematurely throttled while plenty of RAM sits idle; once global usage
  // reaches 50%, tighten cleanly to `fair_share` so over-budget incumbents
  // spill proactively and release RAM for arriving peers.
  const uint64_t total_used =
      (spill > std::numeric_limits<uint64_t>::max() - non_spill)
          ? std::numeric_limits<uint64_t>::max()
          : (spill + non_spill);

  if (total_used < (global_cap / 2u)) {
    const uint64_t elastic = std::max<uint64_t>(fair_share, pool / 2u);
    return std::clamp<uint64_t>(elastic, min_floor, work_mem_bytes);
  }

  return fair_share;
}

bool MemoryManager::WouldExceedLimit(uint64_t additional_bytes) const noexcept {
  if (max_query_memory_bytes_ == 0) {
    return false;
  }

  const uint64_t current = CurrentBytes();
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
    const bool spillable = IsSpillableTracked();
    if (manager_ != nullptr) {
      manager_->Release(used_bytes_, spillable);
    }
    used_bytes_ = 0;
  }
  MaybeUnregisterSpillable();
}

void MemoryTracker::MaybeRegisterSpillable() noexcept {
  if (!registered_spillable_ && manager_ != nullptr &&
      manager_->MaxQueryMemoryBytes() > 0 && work_mem_bytes_ > 0 &&
      used_bytes_ > 0) {
    manager_->RegisterSpillableTracker();
    registered_spillable_ = true;
  }
}

void MemoryTracker::MaybeUnregisterSpillable() noexcept {
  if (registered_spillable_ && used_bytes_ == 0) {
    if (manager_ != nullptr) {
      manager_->UnregisterSpillableTracker();
    }
    registered_spillable_ = false;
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
    manager_->ForceReserve(delta, IsSpillableTracked());
    MaybeRegisterSpillable();
  }
}

bool MemoryTracker::TryReserve(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return true;
  }

  if (bytes > std::numeric_limits<uint64_t>::max() - used_bytes_) {
    return false;
  }

  if (work_mem_bytes_ > 0) {
    const uint64_t eff_budget = EffectiveWorkMemBytes();
    if (used_bytes_ > eff_budget || bytes > (eff_budget - used_bytes_)) {
      return false;
    }
  }

  const bool spillable = IsSpillableTracked();
  if (manager_ != nullptr && !manager_->TryReserve(bytes, spillable)) {
    return false;
  }

  used_bytes_ += bytes;
  if (used_bytes_ > peak_bytes_) {
    peak_bytes_ = used_bytes_;
  }
  MaybeRegisterSpillable();
  return true;
}

void MemoryTracker::Release(uint64_t bytes) noexcept {
  if (bytes == 0 || used_bytes_ == 0) {
    return;
  }

  const uint64_t delta = std::min(bytes, used_bytes_);
  used_bytes_ -= delta;

  if (manager_ != nullptr) {
    manager_->Release(delta, IsSpillableTracked());
  }
  MaybeUnregisterSpillable();
}

void MemoryTracker::TransferBytesTo(MemoryTracker* dst,
                                    uint64_t bytes) noexcept {
  if (dst == nullptr || dst == this || bytes == 0 || used_bytes_ == 0) {
    return;
  }

  const uint64_t delta = std::min(bytes, used_bytes_);

  if (manager_ != nullptr && manager_ == dst->manager_) {
    // Same-manager transfer: move bytes directly without touching global
    // `CurrentBytes()` sum or inflating `PeakBytes()`.
    const bool src_spillable = IsSpillableTracked();
    const bool dst_spillable = dst->IsSpillableTracked();

    used_bytes_ -= delta;
    const uint64_t dst_headroom =
        std::numeric_limits<uint64_t>::max() - dst->used_bytes_;
    const uint64_t dst_delta = std::min(delta, dst_headroom);
    dst->used_bytes_ += dst_delta;
    if (dst->used_bytes_ > dst->peak_bytes_) {
      dst->peak_bytes_ = dst->used_bytes_;
    }

    if (src_spillable != dst_spillable) {
      manager_->TransferCategoryBytes(dst_delta, src_spillable, dst_spillable);
    }

    // Register `dst` before unregistering `this` so `active_spillable_trackers_`
    // never transiently dips to 0 during a handoff.
    dst->MaybeRegisterSpillable();
    MaybeUnregisterSpillable();
    return;
  }

  // Distinct (or null) managers: reserve on `dst` then release from `this`.
  dst->Reserve(delta);
  Release(delta);
}

void MemoryTracker::RecordSpill(uint64_t bytes, uint32_t runs,
                                uint64_t uncompressed_bytes) noexcept {
  spilled_bytes_ += bytes;
  spilled_uncompressed_bytes_ +=
      (uncompressed_bytes > 0) ? uncompressed_bytes : bytes;
  spill_count_ += runs;
}

uint64_t MemoryTracker::EffectiveWorkMemBytes() const noexcept {
  if (work_mem_bytes_ == 0 || manager_ == nullptr ||
      manager_->MaxQueryMemoryBytes() == 0) {
    return work_mem_bytes_;
  }
  return manager_->ComputeArbitratedBudget(work_mem_bytes_, used_bytes_);
}

bool MemoryTracker::ShouldSpill(uint64_t additional_bytes) const noexcept {
  if (work_mem_bytes_ > 0) {
    const uint64_t eff_budget = EffectiveWorkMemBytes();
    if (used_bytes_ > eff_budget ||
        additional_bytes > (eff_budget - used_bytes_)) {
      return true;
    }

    // Protect the guaranteed `min_floor` (`min(work_mem, 64 KiB)`) against
    // transient global saturation (e.g. non-spillable result buffers or an
    // incumbent peer that has not yet reached its spill check), preventing
    // 1-row spill thrashing while still spilling promptly above `min_floor`.
    const uint64_t min_floor = std::min<uint64_t>(
        work_mem_bytes_, MemoryManager::kMinArbitratedWorkMemBytes);
    if (used_bytes_ <= min_floor &&
        additional_bytes <= (min_floor - used_bytes_)) {
      return false;
    }
  }

  if (manager_ != nullptr && manager_->WouldExceedLimit(additional_bytes)) {
    return true;
  }

  return false;
}

}  // namespace rocksql
