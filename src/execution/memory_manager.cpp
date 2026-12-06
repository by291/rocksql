// =============================================================================
// execution/memory_manager.cpp — Unified Query Memory Manager & Operator Tracker
// =============================================================================
//
// Implements lock-free instance-wide query memory accounting with:
//   - Three disjoint `alignas(64)` atomic buckets (`olap_spillable_bytes_`,
//     `oltp_shielded_bytes_`, `non_spillable_bytes_`) eliminating both
//     cache-line false sharing and overlapping-subset TOCTOU races.
//   - `SpillableStageGroup` binding parallel worker/partition child trackers
//     to one global arbitration slot (lock-free fast path for steady-state
//     members, `edge_mu` serializing `0 <-> 1` transitions so slot counts never
//     leak or dip transiently to 0) while dividing stage budget across active
//     members to prevent `W * pool` overshoot.
//   - Reserved `oltp_shield_bytes_` headroom shielding light OLTP operators
//     (`TopN`, `MultiIndexScan`, small `HashAgg`/`Distinct`) up to `512 KiB`
//     from concurrent OLAP saturation while allowing oversized queries to spill.
//   - Unified pressure awareness incorporating `TxnWriteMemoryCounter` bytes
//     without altering `CurrentBytes()` query-leak semantics.
// =============================================================================

#include "execution/memory_manager.hpp"

#include <algorithm>
#include <limits>

namespace rocksql {

// =============================================================================
// SpillableStageGroup
// =============================================================================

void SpillableStageGroup::OnMemberActivate() noexcept {
  // Lock-free fast path whenever at least one sibling member already keeps
  // this stage registered in `MemoryManager::active_spillable_trackers_`.
  uint32_t cur = active_members.load(std::memory_order_relaxed);
  while (cur >= 1u) {
    if (active_members.compare_exchange_weak(cur, cur + 1u,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      return;
    }
  }

  // Boundary `0 -> 1` transition (or race near 0): serialize under `edge_mu`
  // so `RegisterSpillableTracker()` strictly matches `active_members`.
  std::lock_guard<std::mutex> lk(edge_mu);
  const uint32_t prev =
      active_members.fetch_add(1u, std::memory_order_acq_rel);
  if (prev == 0u && manager != nullptr) {
    manager->RegisterSpillableTracker();
  }
}

void SpillableStageGroup::OnMemberDeactivate() noexcept {
  // Lock-free fast path whenever another sibling member keeps the stage active.
  uint32_t cur = active_members.load(std::memory_order_relaxed);
  while (cur >= 2u) {
    if (active_members.compare_exchange_weak(cur, cur - 1u,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      return;
    }
  }

  // Boundary `1 -> 0` transition (or race near 1): serialize under `edge_mu`
  // so `UnregisterSpillableTracker()` can never overtake a sibling's `0 -> 1`
  // registration and leave `active_spillable_trackers_` permanently leaked.
  std::lock_guard<std::mutex> lk(edge_mu);
  uint32_t latest = active_members.load(std::memory_order_relaxed);
  while (latest > 0u) {
    if (active_members.compare_exchange_weak(latest, latest - 1u,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      if (latest == 1u && manager != nullptr) {
        manager->UnregisterSpillableTracker();
      }
      return;
    }
  }
}

// =============================================================================
// MemoryManager
// =============================================================================

MemoryManager::MemoryManager(uint64_t max_query_memory_bytes,
                             uint64_t oltp_shield_bytes) noexcept
    : max_query_memory_bytes_(max_query_memory_bytes),
      oltp_shield_bytes_(
          (max_query_memory_bytes > 0)
              ? std::min<uint64_t>(oltp_shield_bytes,
                                   max_query_memory_bytes / 2u)
              : 0u),
      txn_write_counter_(std::make_shared<TxnWriteMemoryCounter>()) {
  txn_write_counter_->global_memory_cap_bytes = max_query_memory_bytes_;
}

uint64_t MemoryManager::SaturatingAddVal(uint64_t a, uint64_t b) noexcept {
  return (b > std::numeric_limits<uint64_t>::max() - a)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

std::atomic<uint64_t>* MemoryManager::BucketCounter(
    MemoryBucket bucket) noexcept {
  switch (bucket) {
    case MemoryBucket::OLAP_SPILLABLE:
      return &olap_spillable_bytes_;
    case MemoryBucket::OLTP_SHIELDED:
      return &oltp_shielded_bytes_;
    case MemoryBucket::NON_SPILLABLE:
      return &non_spillable_bytes_;
  }
  return &non_spillable_bytes_;
}

uint64_t MemoryManager::OtherBucketsSum(MemoryBucket exclude) const noexcept {
  uint64_t sum = 0;
  if (exclude != MemoryBucket::OLAP_SPILLABLE) {
    sum = SaturatingAddVal(
        sum, olap_spillable_bytes_.load(std::memory_order_relaxed));
  }
  if (exclude != MemoryBucket::OLTP_SHIELDED) {
    sum = SaturatingAddVal(
        sum, oltp_shielded_bytes_.load(std::memory_order_relaxed));
  }
  if (exclude != MemoryBucket::NON_SPILLABLE) {
    sum = SaturatingAddVal(
        sum, non_spillable_bytes_.load(std::memory_order_relaxed));
  }
  return sum;
}

uint64_t MemoryManager::EffectiveCapForClass(
    MemoryClass mem_class) const noexcept {
  if (max_query_memory_bytes_ == 0) {
    return 0;
  }
  if (mem_class == MemoryClass::STANDARD && oltp_shield_bytes_ > 0) {
    return (max_query_memory_bytes_ > oltp_shield_bytes_)
               ? (max_query_memory_bytes_ - oltp_shield_bytes_)
               : 0u;
  }
  return max_query_memory_bytes_;
}

uint64_t MemoryManager::OltpProtectedFloor(
    uint64_t work_mem_bytes) const noexcept {
  if (work_mem_bytes == 0) {
    return 0;
  }
  if (oltp_shield_bytes_ == 0) {
    return std::min<uint64_t>(work_mem_bytes, kMinArbitratedWorkMemBytes);
  }
  const uint64_t capped_shield = std::min<uint64_t>(
      kMaxOltpProtectedFloorBytes,
      std::max<uint64_t>(kMinArbitratedWorkMemBytes, oltp_shield_bytes_));
  return std::min<uint64_t>(work_mem_bytes, capped_shield);
}

uint64_t MemoryManager::TotalTrackedBytes() const noexcept {
  return SaturatingAddVal(CurrentBytes(), TxnWriteBytes());
}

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
    const uint64_t next = SaturatingAddVal(current, bytes);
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

bool MemoryManager::TryReserve(uint64_t bytes, MemoryBucket bucket,
                               bool allow_oltp_shield_bypass) noexcept {
  if (bytes == 0) {
    return true;
  }

  std::atomic<uint64_t>* target = BucketCounter(bucket);
  uint64_t cur_target = target->load(std::memory_order_relaxed);

  for (;;) {
    if (bytes > std::numeric_limits<uint64_t>::max() - cur_target) {
      return false;
    }

    const uint64_t next_target = cur_target + bytes;
    const uint64_t other_query = OtherBucketsSum(bucket);
    if (cur_target > std::numeric_limits<uint64_t>::max() - other_query) {
      return false;
    }

    const uint64_t cur_query_total = cur_target + other_query;
    if (bytes > std::numeric_limits<uint64_t>::max() - cur_query_total) {
      return false;
    }
    const uint64_t next_query_total = cur_query_total + bytes;

    if (max_query_memory_bytes_ > 0) {
      const uint64_t txn_bytes = TxnWriteBytes();
      const uint64_t next_unified =
          SaturatingAddVal(next_query_total, txn_bytes);

      bool permitted = false;
      if (bucket == MemoryBucket::OLAP_SPILLABLE) {
        const uint64_t olap_cap = EffectiveCapForClass(MemoryClass::STANDARD);
        permitted = (next_unified <= olap_cap);
      } else if (bucket == MemoryBucket::OLTP_SHIELDED) {
        // An OLTP-shielded reservation succeeds whenever total tracked RAM fits
        // in `max_query_memory_bytes_`, OR (when within the operator's OLTP
        // floor) whenever aggregate `oltp_shielded_bytes_` stays strictly
        // inside the reserved `oltp_shield_bytes_` slice.
        permitted = (next_unified <= max_query_memory_bytes_) ||
                    (allow_oltp_shield_bypass && oltp_shield_bytes_ > 0 &&
                     next_target <= oltp_shield_bytes_);
      } else {
        permitted = (next_unified <= max_query_memory_bytes_);
      }

      if (!permitted) {
        return false;
      }
    }

    if (target->compare_exchange_weak(cur_target, next_target,
                                      std::memory_order_relaxed,
                                      std::memory_order_relaxed)) {
      UpdatePeak(next_query_total);
      return true;
    }
  }
}

bool MemoryManager::TryReserveNonSpillable(uint64_t bytes,
                                           bool oltp_tiny_grace) noexcept {
  if (bytes == 0) {
    return true;
  }

  if (max_query_memory_bytes_ == 0) {
    ForceReserve(bytes, MemoryBucket::NON_SPILLABLE);
    return true;
  }

  // Check strictly against `non_spillable_bytes_` so concurrent spillable OLAP
  // operators do not trigger spurious `53200` OOMs on normal query results or
  // subquery caches, while runaway non-spillable buffers are bounded cleanly.
  const uint64_t hard_cap =
      oltp_tiny_grace
          ? SaturatingAddVal(max_query_memory_bytes_, kMinArbitratedWorkMemBytes)
          : max_query_memory_bytes_;

  uint64_t cur_non_spill = non_spillable_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    if (bytes > std::numeric_limits<uint64_t>::max() - cur_non_spill) {
      return false;
    }

    const uint64_t next_non_spill = cur_non_spill + bytes;
    if (next_non_spill > hard_cap) {
      return false;
    }

    if (non_spillable_bytes_.compare_exchange_weak(
            cur_non_spill, next_non_spill, std::memory_order_relaxed,
            std::memory_order_relaxed)) {
      const uint64_t other_query = OtherBucketsSum(MemoryBucket::NON_SPILLABLE);
      UpdatePeak(SaturatingAddVal(next_non_spill, other_query));
      return true;
    }
  }
}

void MemoryManager::ForceReserve(uint64_t bytes, MemoryBucket bucket) noexcept {
  if (bytes == 0) {
    return;
  }

  std::atomic<uint64_t>* target = BucketCounter(bucket);
  const uint64_t next_target = SaturatingAdd(target, bytes);
  const uint64_t other_query = OtherBucketsSum(bucket);
  UpdatePeak(SaturatingAddVal(next_target, other_query));
}

void MemoryManager::Release(uint64_t bytes, MemoryBucket bucket) noexcept {
  if (bytes == 0) {
    return;
  }

  SaturatingSub(BucketCounter(bucket), bytes);
}

void MemoryManager::TransferCategoryBytes(uint64_t bytes, MemoryBucket from,
                                          MemoryBucket to) noexcept {
  if (bytes == 0 || from == to) {
    return;
  }

  // Subtract from the source bucket BEFORE adding to the destination bucket so
  // `CurrentBytes()` never transiently exceeds its true value or inflates
  // `PeakBytes()`.
  SaturatingSub(BucketCounter(from), bytes);
  (void)SaturatingAdd(BucketCounter(to), bytes);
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
    uint64_t work_mem_bytes, uint64_t /*self_used_bytes*/,
    MemoryClass mem_class) const noexcept {
  // Fast path (G1): unlimited global pool or non-spillable tracker incurs zero
  // arbitration overhead and preserves configured `work_mem_bytes` verbatim.
  if (work_mem_bytes == 0 || max_query_memory_bytes_ == 0) {
    return work_mem_bytes;
  }

  // Guaranteed non-zero floor prevents returning `0` (`UNLIMITED` sentinel)
  // and protects against 1-row spill thrashing under tight global pressure.
  const uint64_t base_min_floor =
      std::min<uint64_t>(work_mem_bytes, kMinArbitratedWorkMemBytes);

  uint64_t eff_floor = base_min_floor;
  if (mem_class == MemoryClass::OLTP_SHIELDED && oltp_shield_bytes_ > 0 &&
      oltp_shielded_bytes_.load(std::memory_order_relaxed) <=
          oltp_shield_bytes_) {
    eff_floor = std::max<uint64_t>(base_min_floor,
                                   OltpProtectedFloor(work_mem_bytes));
  }

  const uint64_t eff_cap = EffectiveCapForClass(mem_class);
  const uint64_t non_spill =
      non_spillable_bytes_.load(std::memory_order_relaxed);
  const uint64_t txn_write = TxnWriteBytes();
  const uint64_t non_spill_pressure = SaturatingAddVal(non_spill, txn_write);
  const uint64_t spill = SpillableBytes();
  const uint32_t active_n = std::max<uint32_t>(
      1u, active_spillable_trackers_.load(std::memory_order_relaxed));

  const uint64_t pool =
      (eff_cap > non_spill_pressure) ? (eff_cap - non_spill_pressure) : 0u;

  if (active_n == 1u) {
    return std::clamp<uint64_t>(pool, eff_floor, work_mem_bytes);
  }

  // Fair per-stage share across all active spillable stages.
  const uint64_t fair_share =
      std::clamp<uint64_t>(pool / active_n, eff_floor, work_mem_bytes);

  // Under low global utilization (< 50% of `eff_cap`), allow elastic borrowing
  // up to half the spillable pool so an active operator is not prematurely
  // throttled while plenty of RAM sits idle; once usage reaches 50%, tighten
  // cleanly to `fair_share` so over-budget incumbents spill proactively.
  const uint64_t total_used = SaturatingAddVal(spill, non_spill_pressure);
  if (total_used < (eff_cap / 2u)) {
    const uint64_t elastic = std::max<uint64_t>(fair_share, pool / 2u);
    return std::clamp<uint64_t>(elastic, eff_floor, work_mem_bytes);
  }

  return fair_share;
}

bool MemoryManager::WouldExceedLimit(uint64_t additional_bytes,
                                     MemoryClass mem_class) const noexcept {
  if (max_query_memory_bytes_ == 0) {
    return false;
  }

  const uint64_t eff_cap = EffectiveCapForClass(mem_class);
  const uint64_t total = TotalTrackedBytes();
  if (total > eff_cap) {
    return true;
  }

  return additional_bytes > (eff_cap - total);
}

// =============================================================================
// MemoryTracker
// =============================================================================

MemoryTracker::~MemoryTracker() noexcept {
  if (used_bytes_ > 0) {
    const MemoryBucket bucket = Bucket();
    if (manager_ != nullptr) {
      manager_->Release(used_bytes_, bucket);
    }
    used_bytes_ = 0;
  }
  MaybeUnregisterSpillable();
}

void MemoryTracker::AttachStageGroup(
    std::shared_ptr<SpillableStageGroup> group) noexcept {
  if (group == stage_group_) {
    return;
  }

  if (registered_spillable_) {
    // Migrate live registration into the new group BEFORE releasing the old
    // standalone/group slot so `active_spillable_trackers_` never dips to 0.
    if (group != nullptr) {
      group->OnMemberActivate();
    } else if (manager_ != nullptr) {
      manager_->RegisterSpillableTracker();
    }

    if (stage_group_ != nullptr) {
      stage_group_->OnMemberDeactivate();
    } else if (manager_ != nullptr) {
      manager_->UnregisterSpillableTracker();
    }
  }

  stage_group_ = std::move(group);
}

std::shared_ptr<SpillableStageGroup>
MemoryTracker::EnsureStageGroup() noexcept {
  if (manager_ == nullptr || work_mem_bytes_ == 0) {
    return nullptr;
  }
  if (stage_group_ == nullptr) {
    AttachStageGroup(std::make_shared<SpillableStageGroup>(manager_));
  }
  return stage_group_;
}

void MemoryTracker::MaybeRegisterSpillable() noexcept {
  if (!registered_spillable_ && manager_ != nullptr &&
      manager_->MaxQueryMemoryBytes() > 0 && work_mem_bytes_ > 0 &&
      used_bytes_ > 0) {
    if (stage_group_ != nullptr) {
      stage_group_->OnMemberActivate();
    } else {
      manager_->RegisterSpillableTracker();
    }
    registered_spillable_ = true;
  }
}

void MemoryTracker::MaybeUnregisterSpillable() noexcept {
  if (registered_spillable_ && used_bytes_ == 0) {
    if (stage_group_ != nullptr) {
      stage_group_->OnMemberDeactivate();
    } else if (manager_ != nullptr) {
      manager_->UnregisterSpillableTracker();
    }
    registered_spillable_ = false;
  }
}

uint64_t MemoryTracker::ProtectedFloorBytes(
    uint64_t additional_bytes) const noexcept {
  if (work_mem_bytes_ == 0) {
    return 0;
  }

  const uint64_t base_floor = std::min<uint64_t>(
      work_mem_bytes_, MemoryManager::kMinArbitratedWorkMemBytes);
  if (mem_class_ != MemoryClass::OLTP_SHIELDED || manager_ == nullptr ||
      manager_->OltpShieldBytes() == 0) {
    return base_floor;
  }

  const uint64_t cur_oltp = manager_->OltpShieldedBytes();
  if (cur_oltp > manager_->OltpShieldBytes() ||
      additional_bytes > (manager_->OltpShieldBytes() - cur_oltp)) {
    return base_floor;
  }

  uint64_t oltp_floor = manager_->OltpProtectedFloor(work_mem_bytes_);
  if (stage_group_ != nullptr) {
    const uint32_t members =
        std::max<uint32_t>(1u, stage_group_->ActiveMemberCount());
    if (members > 1u) {
      oltp_floor = std::max<uint64_t>(base_floor, oltp_floor / members);
    }
  }
  return std::max<uint64_t>(base_floor, oltp_floor);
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
    manager_->ForceReserve(delta, Bucket());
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

  const MemoryBucket bucket = Bucket();
  bool allow_oltp_shield_bypass = false;
  if (bucket == MemoryBucket::OLTP_SHIELDED && manager_ != nullptr &&
      manager_->OltpShieldBytes() > 0) {
    const uint64_t oltp_floor = ProtectedFloorBytes(bytes);
    allow_oltp_shield_bypass =
        (used_bytes_ <= oltp_floor && bytes <= (oltp_floor - used_bytes_));
  }

  if (manager_ != nullptr &&
      !manager_->TryReserve(bytes, bucket, allow_oltp_shield_bypass)) {
    return false;
  }

  used_bytes_ += bytes;
  if (used_bytes_ > peak_bytes_) {
    peak_bytes_ = used_bytes_;
  }
  MaybeRegisterSpillable();
  return true;
}

bool MemoryTracker::TryReserveNonSpillable(uint64_t bytes) noexcept {
  if (bytes == 0) {
    return true;
  }

  if (bytes > std::numeric_limits<uint64_t>::max() - used_bytes_) {
    return false;
  }

  const bool oltp_tiny_grace =
      (mem_class_ == MemoryClass::OLTP_SHIELDED &&
       used_bytes_ <= MemoryManager::kMinArbitratedWorkMemBytes &&
       bytes <= (MemoryManager::kMinArbitratedWorkMemBytes - used_bytes_));

  if (manager_ != nullptr &&
      !manager_->TryReserveNonSpillable(bytes, oltp_tiny_grace)) {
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
    manager_->Release(delta, Bucket());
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
    // Same-manager transfer: move bytes directly across disjoint buckets
    // without touching `CurrentBytes()` or inflating `PeakBytes()`.
    const MemoryBucket src_bucket = Bucket();
    const MemoryBucket dst_bucket = dst->Bucket();

    used_bytes_ -= delta;
    const uint64_t dst_headroom =
        std::numeric_limits<uint64_t>::max() - dst->used_bytes_;
    const uint64_t dst_delta = std::min(delta, dst_headroom);
    dst->used_bytes_ += dst_delta;
    if (dst->used_bytes_ > dst->peak_bytes_) {
      dst->peak_bytes_ = dst->used_bytes_;
    }

    if (src_bucket != dst_bucket) {
      manager_->TransferCategoryBytes(dst_delta, src_bucket, dst_bucket);
    }

    // Register `dst` before unregistering `this` so `active_spillable_trackers_`
    // never transiently dips to 0 during a handoff (and stays untouched when
    // both trackers share a `SpillableStageGroup`).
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

uint64_t MemoryTracker::StageWorkMemBytes() const noexcept {
  if (work_mem_bytes_ == 0 || manager_ == nullptr ||
      manager_->MaxQueryMemoryBytes() == 0) {
    return work_mem_bytes_;
  }
  return manager_->ComputeArbitratedBudget(work_mem_bytes_, used_bytes_,
                                           mem_class_);
}

uint64_t MemoryTracker::EffectiveWorkMemBytes() const noexcept {
  if (work_mem_bytes_ == 0 || manager_ == nullptr ||
      manager_->MaxQueryMemoryBytes() == 0) {
    return work_mem_bytes_;
  }

  const uint64_t stage_budget = StageWorkMemBytes();
  if (stage_group_ == nullptr) {
    return stage_budget;
  }

  // Divide the stage's arbitrated budget across its active worker/partition
  // members so a `W`-worker parallel stage stays bounded to `1 * stage_budget`
  // instead of overshooting `W * pool`.
  const uint32_t members =
      std::max<uint32_t>(1u, stage_group_->ActiveMemberCount());
  if (members <= 1u) {
    return stage_budget;
  }

  const uint64_t member_floor = ProtectedFloorBytes();
  return std::clamp<uint64_t>(stage_budget / members, member_floor,
                              work_mem_bytes_);
}

bool MemoryTracker::ShouldSpill(uint64_t additional_bytes) const noexcept {
  if (work_mem_bytes_ > 0) {
    const uint64_t eff_budget = EffectiveWorkMemBytes();
    if (used_bytes_ > eff_budget ||
        additional_bytes > (eff_budget - used_bytes_)) {
      return true;
    }

    // Honor the guaranteed floor (`64 KiB` for `STANDARD`, up to `512 KiB`
    // within `oltp_shield_bytes_` for `OLTP_SHIELDED`) against transient global
    // saturation so neither 1-row spill thrash nor OLAP-induced OLTP mini-breaker
    // spilling occurs.
    const uint64_t floor = ProtectedFloorBytes(additional_bytes);
    if (used_bytes_ <= floor && additional_bytes <= (floor - used_bytes_)) {
      return false;
    }
  }

  if (manager_ != nullptr &&
      manager_->WouldExceedLimit(additional_bytes, mem_class_)) {
    return true;
  }

  return false;
}

}  // namespace rocksql
