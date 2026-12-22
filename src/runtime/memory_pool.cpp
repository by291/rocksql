// =============================================================================
// runtime/memory_pool.cpp — Hierarchical HTAP Memory Governance & RAII Buffers
// =============================================================================
//
// Implements `RootMemoryPool`, `SpillableStageGroup`, `QueryMemoryPool`,
// `OperatorMemoryPool`, `TrackedByteBuffer`, and `TrackedReservation`:
//   - Single `alignas(64) std::atomic<uint64_t> total_tracked_bytes_` ceiling
//     counter shared across all 5 memory tiers, preventing cross-tier
//     non-spillable overshoot races.
//   - Full `oltp_shield_bytes_` isolation for `MemoryClass::OLTP_SHIELDED`
//     queries (both spillable and non-spillable) even when OLAP or `TXN_WRITE`
//     saturates the rest of the global budget.
//   - Thread-safe `QueryMemoryPool::ReparentToOlap()` using `std::shared_mutex`
//     for zero-drift runtime demotion from `OLTP_SHIELDED` to `STANDARD`.
//   - Throttled elastic BlockCache resize hook (`100ms` monotonic interval,
//     `>= max(4 MiB, max_cache / 32)` hysteresis, lock-free fast skip).
// =============================================================================

#include "runtime/memory_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <utility>

#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"

namespace rocksql {
namespace {

[[nodiscard]] const char* MemoryPoolKindName(MemoryPoolKind kind) noexcept {
  switch (kind) {
    case MemoryPoolKind::ROOT:
      return "root";
    case MemoryPoolKind::OLTP_SHIELDED:
      return "oltp_shielded";
    case MemoryPoolKind::OLAP_SPILLABLE:
      return "olap_spillable";
    case MemoryPoolKind::NON_SPILLABLE:
      return "non_spillable";
    case MemoryPoolKind::TXN_WRITE:
      return "txn_write";
    case MemoryPoolKind::COLUMNAR_CACHE:
      return "columnar_cache";
    case MemoryPoolKind::VECTOR_INDEX:
      return "vector_index";
    case MemoryPoolKind::TEXT_INDEX:
      return "text_index";
    case MemoryPoolKind::GRAPH_INDEX:
      return "graph_index";
    case MemoryPoolKind::SPATIAL_INDEX:
      return "spatial_index";
    case MemoryPoolKind::QUERY:
      return "query";
    case MemoryPoolKind::OPERATOR:
      return "operator";
  }
  return "unknown";
}

}  // namespace

// =============================================================================
// SpillableStageGroup
// =============================================================================

void SpillableStageGroup::OnMemberActivate() noexcept {
  // Lock-free fast path whenever at least one sibling already keeps this stage
  // registered in `RootMemoryPool::active_spillable_groups_`.
  uint32_t cur = active_members.load(std::memory_order_relaxed);
  while (cur >= 1u) {
    if (active_members.compare_exchange_weak(cur, cur + 1u,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      return;
    }
  }

  // Boundary `0 -> 1` transition (or race near 0): serialize under `edge_mu`
  // so `RegisterSpillableGroup()` strictly matches `active_members`.
  std::lock_guard<std::mutex> lk(edge_mu);
  const uint32_t prev = active_members.fetch_add(1u, std::memory_order_acq_rel);
  if (prev == 0u && root != nullptr) {
    root->RegisterSpillableGroup();
  }
}

void SpillableStageGroup::OnMemberDeactivate() noexcept {
  // Lock-free fast path whenever another sibling keeps the stage active.
  uint32_t cur = active_members.load(std::memory_order_relaxed);
  while (cur >= 2u) {
    if (active_members.compare_exchange_weak(cur, cur - 1u,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      return;
    }
  }

  // Boundary `1 -> 0` transition (or race near 1): serialize under `edge_mu`
  // so `UnregisterSpillableGroup()` can never overtake a sibling's `0 -> 1`
  // registration and leave `active_spillable_groups_` permanently leaked.
  std::lock_guard<std::mutex> lk(edge_mu);
  uint32_t latest = active_members.load(std::memory_order_relaxed);
  while (latest > 0u) {
    if (active_members.compare_exchange_weak(latest, latest - 1u,
                                             std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
      if (latest == 1u && root != nullptr) {
        root->UnregisterSpillableGroup();
      }
      return;
    }
  }
}

// =============================================================================
// RootMemoryPool
// =============================================================================

RootMemoryPool::RootMemoryPool(uint64_t max_query_memory_bytes,
                               uint64_t oltp_shield_bytes) noexcept
    : global_limit_(max_query_memory_bytes),
      oltp_shield_bytes_((max_query_memory_bytes > 0)
                             ? std::min<uint64_t>(oltp_shield_bytes,
                                                  max_query_memory_bytes / 2u)
                             : 0u) {
  // Precompute the 85% soft spillable OLAP cap once at construction using
  // overflow-safe integer arithmetic (both `global_limit_` and
  // `oltp_shield_bytes_` are immutable for the lifetime of `RootMemoryPool`).
  const uint64_t olap_cap = OlapCapBytes();
  olap_soft_cap_ =
      (olap_cap / kOlapSpillSoftRatioDen) * kOlapSpillSoftRatioNum +
      ((olap_cap % kOlapSpillSoftRatioDen) * kOlapSpillSoftRatioNum) /
          kOlapSpillSoftRatioDen;
}

uint64_t RootMemoryPool::SaturatingAddVal(uint64_t a, uint64_t b) noexcept {
  return (b > std::numeric_limits<uint64_t>::max() - a)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

uint64_t RootMemoryPool::SaturatingAdd(std::atomic<uint64_t>* counter,
                                       uint64_t bytes) noexcept {
  uint64_t current = counter->load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t next = SaturatingAddVal(current, bytes);
    if (counter->compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                       std::memory_order_relaxed)) {
      return next;
    }
  }
}

uint64_t RootMemoryPool::SaturatingSub(std::atomic<uint64_t>* counter,
                                       uint64_t bytes) noexcept {
  uint64_t current = counter->load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t delta = std::min(bytes, current);
    const uint64_t next = current - delta;
    if (counter->compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                       std::memory_order_relaxed)) {
      return delta;
    }
  }
}

void RootMemoryPool::UpdateMax(std::atomic<uint64_t>& peak,
                               uint64_t candidate) noexcept {
  uint64_t observed = peak.load(std::memory_order_relaxed);
  while (candidate > observed &&
         !peak.compare_exchange_weak(observed, candidate,
                                     std::memory_order_relaxed,
                                     std::memory_order_relaxed)) {}
}

uint64_t RootMemoryPool::SteadyNowNs() noexcept {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  return (ns > 0) ? static_cast<uint64_t>(ns) : 1u;
}

MemoryPoolKind RootMemoryPool::TierForClass(MemoryClass cls,
                                            bool is_spillable) noexcept {
  if (cls == MemoryClass::OLTP_SHIELDED) {
    return MemoryPoolKind::OLTP_SHIELDED;
  }
  return is_spillable ? MemoryPoolKind::OLAP_SPILLABLE
                      : MemoryPoolKind::NON_SPILLABLE;
}

std::atomic<uint64_t>* RootMemoryPool::TierCounter(
    MemoryPoolKind tier) noexcept {
  switch (tier) {
    case MemoryPoolKind::OLTP_SHIELDED:
      return &oltp_bytes_;
    case MemoryPoolKind::OLAP_SPILLABLE:
      return &olap_bytes_;
    case MemoryPoolKind::NON_SPILLABLE:
      return &non_spillable_bytes_;
    case MemoryPoolKind::TXN_WRITE:
      return &txn_write_bytes_;
    case MemoryPoolKind::COLUMNAR_CACHE:
      return &columnar_cache_bytes_;
    case MemoryPoolKind::VECTOR_INDEX:
    case MemoryPoolKind::TEXT_INDEX:
    case MemoryPoolKind::GRAPH_INDEX:
    case MemoryPoolKind::SPATIAL_INDEX: {
      if (auto slot = SidecarTierSlot(tier); slot.has_value()) {
        return &sidecar_index_tiers_[*slot].bytes;
      }
      return nullptr;
    }
    case MemoryPoolKind::ROOT:
    case MemoryPoolKind::QUERY:
    case MemoryPoolKind::OPERATOR:
      return nullptr;
  }
  return nullptr;
}

std::atomic<uint64_t>* RootMemoryPool::TierPeakCounter(
    MemoryPoolKind tier) noexcept {
  switch (tier) {
    case MemoryPoolKind::OLTP_SHIELDED:
      return &oltp_peak_bytes_;
    case MemoryPoolKind::OLAP_SPILLABLE:
      return &olap_peak_bytes_;
    case MemoryPoolKind::NON_SPILLABLE:
      return &non_spillable_peak_bytes_;
    case MemoryPoolKind::TXN_WRITE:
      return &txn_write_peak_bytes_;
    case MemoryPoolKind::COLUMNAR_CACHE:
      return &columnar_cache_peak_bytes_;
    case MemoryPoolKind::VECTOR_INDEX:
    case MemoryPoolKind::TEXT_INDEX:
    case MemoryPoolKind::GRAPH_INDEX:
    case MemoryPoolKind::SPATIAL_INDEX: {
      if (auto slot = SidecarTierSlot(tier); slot.has_value()) {
        return &sidecar_index_tiers_[*slot].peak_bytes;
      }
      return nullptr;
    }
    case MemoryPoolKind::ROOT:
    case MemoryPoolKind::QUERY:
    case MemoryPoolKind::OPERATOR:
      return nullptr;
  }
  return nullptr;
}

void RootMemoryPool::SetElasticCacheHook(ElasticCacheConfig cfg) {
  std::lock_guard<std::mutex> lk(elastic_mu_);
  const uint64_t init_cache =
      std::max(cfg.min_cache_bytes, cfg.max_cache_bytes);
  elastic_cfg_ = std::move(cfg);
  current_elastic_cache_bytes_.store(init_cache, std::memory_order_relaxed);
  last_adjust_ns_.store(0u, std::memory_order_relaxed);
  has_elastic_hook_.store(elastic_cfg_.resize_fn != nullptr,
                          std::memory_order_release);
}

void RootMemoryPool::ClearElasticCacheHook() noexcept {
  std::lock_guard<std::mutex> lk(elastic_mu_);
  has_elastic_hook_.store(false, std::memory_order_release);
  elastic_cfg_ = ElasticCacheConfig{};
  current_elastic_cache_bytes_.store(0u, std::memory_order_relaxed);
  last_adjust_ns_.store(0u, std::memory_order_relaxed);
}

void RootMemoryPool::SetElasticCacheThrottleForTest(
    std::chrono::nanoseconds interval) noexcept {
  const auto raw = interval.count();
  elastic_throttle_ns_.store((raw > 0) ? static_cast<uint64_t>(raw) : 0u,
                             std::memory_order_relaxed);
}

void RootMemoryPool::MaybeAdjustElasticCache() noexcept {
  if (!has_elastic_hook_.load(std::memory_order_acquire)) {
    return;
  }

  const uint64_t now_ns = SteadyNowNs();
  const uint64_t prev_ns = last_adjust_ns_.load(std::memory_order_relaxed);
  const uint64_t throttle_ns =
      elastic_throttle_ns_.load(std::memory_order_relaxed);
  if (prev_ns != 0u && (now_ns < prev_ns || (now_ns - prev_ns) < throttle_ns)) {
    return;
  }

  if (adjust_lock_.test_and_set(std::memory_order_acquire)) {
    return;
  }
  struct FlagGuard {
    std::atomic_flag& flag;
    ~FlagGuard() noexcept { flag.clear(std::memory_order_release); }
  } guard{adjust_lock_};

  const uint64_t locked_prev_ns =
      last_adjust_ns_.load(std::memory_order_relaxed);
  const uint64_t locked_now_ns = SteadyNowNs();
  if (locked_prev_ns != 0u &&
      (locked_now_ns < locked_prev_ns ||
       (locked_now_ns - locked_prev_ns) < throttle_ns)) {
    return;
  }
  last_adjust_ns_.store(locked_now_ns, std::memory_order_relaxed);

  bool resize_succeeded = false;
  bool resize_failed = false;
  uint64_t resized_old_bytes = 0;
  uint64_t resized_new_bytes = 0;
  uint64_t resized_query_used = 0;
  uint64_t resized_shared_budget = 0;
  char failed_msg_buf[256] = {};

  {
    std::lock_guard<std::mutex> lk(elastic_mu_);
    if (!has_elastic_hook_.load(std::memory_order_relaxed) ||
        !elastic_cfg_.resize_fn) {
      return;
    }

    const uint64_t min_c = elastic_cfg_.min_cache_bytes;
    const uint64_t max_c = std::max(min_c, elastic_cfg_.max_cache_bytes);
    const uint64_t shared = elastic_cfg_.shared_budget_bytes;
    const uint64_t query_used =
        total_tracked_bytes_.load(std::memory_order_relaxed);
    const uint64_t avail = (shared > query_used) ? (shared - query_used) : 0u;
    const uint64_t target_cache = std::clamp(avail, min_c, max_c);
    const uint64_t cur_cache =
        current_elastic_cache_bytes_.load(std::memory_order_relaxed);
    const uint64_t hysteresis = std::max<uint64_t>(4ULL << 20, max_c / 32u);
    const uint64_t diff = (target_cache >= cur_cache)
                              ? (target_cache - cur_cache)
                              : (cur_cache - target_cache);
    if (diff >= hysteresis) {
      current_elastic_cache_bytes_.store(target_cache,
                                         std::memory_order_relaxed);
      resized_old_bytes = cur_cache;
      resized_new_bytes = target_cache;
      resized_query_used = query_used;
      resized_shared_budget = shared;

      // Guard the user/storage resize callback inside `noexcept`
      // `MaybeAdjustElasticCache()`: on exception, roll back the tracked cache
      // target and copy the diagnostic into a stack buffer (zero heap alloc)
      // so we can log strictly AFTER releasing `elastic_mu_`.
      try {
        elastic_cfg_.resize_fn(static_cast<size_t>(target_cache));
        resize_succeeded = true;
      } catch (const std::exception& ex) {
        current_elastic_cache_bytes_.store(cur_cache,
                                           std::memory_order_relaxed);
        resize_failed = true;
        const char* what = ex.what() != nullptr ? ex.what() : "std::exception";
        std::snprintf(failed_msg_buf, sizeof(failed_msg_buf), "%s", what);
      } catch (...) {
        current_elastic_cache_bytes_.store(cur_cache,
                                           std::memory_order_relaxed);
        resize_failed = true;
        std::snprintf(failed_msg_buf, sizeof(failed_msg_buf), "%s",
                      "unknown exception");
      }
    }
  }

  if (resize_succeeded) {
    RecordFlightEvent(LogComp::GOVERNANCE, FlightEvent::ELASTIC_CACHE_RESIZED,
                      static_cast<int64_t>(resized_old_bytes),
                      static_cast<int64_t>(resized_new_bytes),
                      static_cast<int64_t>(resized_query_used));
    RSQL_LOG(GOVERNANCE, INFO, "elastic_cache_resized",
             KV("old_bytes", resized_old_bytes),
             KV("new_bytes", resized_new_bytes),
             KV("query_used_bytes", resized_query_used),
             KV("shared_budget_bytes", resized_shared_budget));
  } else if (resize_failed) {
    RSQL_LOG(GOVERNANCE, ERROR, "elastic_cache_resize_exception",
             KV("old_bytes", resized_old_bytes),
             KV("target_bytes", resized_new_bytes),
             KV("msg", static_cast<const char*>(failed_msg_buf)));
  }
}

void RootMemoryPool::RecordTierAddition(uint64_t bytes, MemoryPoolKind tier,
                                        uint64_t known_total) noexcept {
  std::atomic<uint64_t>* tier_counter = TierCounter(tier);
  std::atomic<uint64_t>* tier_peak = TierPeakCounter(tier);
  if (tier_counter != nullptr) {
    const uint64_t next_tier = SaturatingAdd(tier_counter, bytes);
    if (tier_peak != nullptr) {
      UpdateMax(*tier_peak, next_tier);
    }
  }
  UpdateMax(total_peak_bytes_, known_total);
  if (tier == MemoryPoolKind::OLTP_SHIELDED ||
      tier == MemoryPoolKind::OLAP_SPILLABLE ||
      tier == MemoryPoolKind::NON_SPILLABLE) {
    UpdateMax(query_peak_bytes_, QueryCurrentBytes());
  }
}

void RootMemoryPool::SetSidecarIndexMemoryBudget(
    MemoryPoolKind kind, uint64_t budget_bytes) noexcept {
  const auto slot = SidecarTierSlot(kind);
  if (!slot.has_value()) {
    return;
  }

  sidecar_index_tiers_[*slot].limit.store(budget_bytes,
                                          std::memory_order_release);
}

uint64_t RootMemoryPool::SidecarIndexBytes(MemoryPoolKind kind) const noexcept {
  const auto slot = SidecarTierSlot(kind);
  if (!slot.has_value()) {
    return 0u;
  }

  return sidecar_index_tiers_[*slot].bytes.load(std::memory_order_relaxed);
}

uint64_t RootMemoryPool::SidecarIndexLimitBytes(
    MemoryPoolKind kind) const noexcept {
  const auto slot = SidecarTierSlot(kind);
  if (!slot.has_value()) {
    return 0u;
  }

  const uint64_t configured =
      sidecar_index_tiers_[*slot].limit.load(std::memory_order_acquire);
  const uint64_t olap_cap = OlapCapBytes();
  if (configured > 0u) {
    return (olap_cap > 0u) ? std::min<uint64_t>(configured, olap_cap)
                           : configured;
  }
  if (olap_cap > 0u) {
    return olap_cap / 4u;
  }
  return 0u;
}

bool RootMemoryPool::ReserveSidecarIndex(MemoryPoolKind kind,
                                         uint64_t bytes) noexcept {
  const auto slot = SidecarTierSlot(kind);
  if (!slot.has_value()) {
    return false;
  }
  if (bytes == 0u) {
    return true;
  }

  const uint64_t tier_limit = SidecarIndexLimitBytes(kind);
  if (global_limit_ == 0u && tier_limit == 0u) {
    ForceReserve(bytes, kind);
    return true;
  }

  SidecarIndexTier& tier = sidecar_index_tiers_[*slot];
  bool reserved = false;
  uint64_t snap_tier = 0;
  uint64_t snap_total = 0;
  {
    std::lock_guard<std::mutex> lk(tier.reserve_mu);

    const uint64_t cur_tier = tier.bytes.load(std::memory_order_acquire);
    snap_tier = cur_tier;
    if (tier_limit > 0u &&
        (bytes > tier_limit || cur_tier > tier_limit - bytes)) {
      snap_total = total_tracked_bytes_.load(std::memory_order_relaxed);
    } else if (global_limit_ == 0u) {
      const uint64_t next_total = SaturatingAdd(&total_tracked_bytes_, bytes);
      RecordTierAddition(bytes, kind, next_total);
      reserved = true;
      snap_total = next_total;
    } else {
      uint64_t cur_total = total_tracked_bytes_.load(std::memory_order_relaxed);
      for (;;) {
        const uint64_t eff_cap = EffectiveStandardTotalCapBytes();
        if (bytes > eff_cap || cur_total > eff_cap - bytes) {
          snap_total = cur_total;
          break;
        }
        const uint64_t next_total = cur_total + bytes;
        if (total_tracked_bytes_.compare_exchange_weak(
                cur_total, next_total, std::memory_order_acq_rel,
                std::memory_order_relaxed)) {
          RecordTierAddition(bytes, kind, next_total);
          reserved = true;
          snap_total = next_total;
          break;
        }
      }
    }
  }

  if (!reserved) {
    RSQL_LOG_EVERY_N_MS(
        GOVERNANCE, WARN, 5000, "sidecar_index_memory_budget_exceeded",
        KV("pool", MemoryPoolKindName(kind)), KV("requested_bytes", bytes),
        KV("tier_used_bytes", snap_tier), KV("tier_limit_bytes", tier_limit),
        KV("total_bytes", snap_total), KV("global_limit_bytes", global_limit_));
    return false;
  }

  MaybeAdjustElasticCache();
  return true;
}

bool RootMemoryPool::TryReserve(uint64_t bytes, MemoryClass cls,
                                bool is_spillable) noexcept {
  if (bytes == 0u) {
    return true;
  }

  const MemoryPoolKind tier = TierForClass(cls, is_spillable);
  if (global_limit_ == 0u) {
    ForceReserve(bytes, tier);
    return true;
  }

  if (cls == MemoryClass::STANDARD) {
    uint64_t cur_total = total_tracked_bytes_.load(std::memory_order_relaxed);
    for (;;) {
      const uint64_t eff_cap = EffectiveStandardTotalCapBytes();
      if (bytes > eff_cap || cur_total > eff_cap - bytes) {
        // Spillable `STANDARD` probes routinely return `false` to drive normal
        // `SpillEngine` LRU eviction loops; only emit `WARN` when a
        // non-spillable reservation is exhausted.
        if (!is_spillable) {
          RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "memory_pool_exhausted",
                              KV("tier", MemoryPoolKindName(tier)),
                              KV("requested_bytes", bytes),
                              KV("total_bytes", cur_total),
                              KV("global_limit_bytes", global_limit_));
        }
        return false;
      }
      const uint64_t next_total = cur_total + bytes;
      if (total_tracked_bytes_.compare_exchange_weak(
              cur_total, next_total, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        RecordTierAddition(bytes, tier, next_total);
        MaybeAdjustElasticCache();
        return true;
      }
    }
  }

  // `OLTP_SHIELDED`: serialize fast-path vs shield-bypass checks under
  // `oltp_reserve_mu_` so concurrent OLTP callers cannot both observe an
  // un-updated `oltp_bytes_` and overshoot `oltp_shield_bytes_`.
  bool reserved = false;
  bool used_shield_bypass = false;
  uint64_t snap_oltp = 0;
  uint64_t snap_total = 0;
  {
    std::lock_guard<std::mutex> lk(oltp_reserve_mu_);

    uint64_t cur_total = total_tracked_bytes_.load(std::memory_order_relaxed);
    while (bytes <= global_limit_ && cur_total <= global_limit_ - bytes) {
      const uint64_t next_total = cur_total + bytes;
      if (total_tracked_bytes_.compare_exchange_weak(
              cur_total, next_total, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        RecordTierAddition(bytes, MemoryPoolKind::OLTP_SHIELDED, next_total);
        reserved = true;
        break;
      }
    }

    if (!reserved) {
      // Shield bypass: allowed strictly within `oltp_shield_bytes_` even if
      // `TXN_WRITE` or forward-progress `ForceReserve` pushed total above cap.
      const uint64_t cur_oltp = oltp_bytes_.load(std::memory_order_acquire);
      snap_oltp = cur_oltp;
      snap_total = total_tracked_bytes_.load(std::memory_order_relaxed);
      if (oltp_shield_bytes_ > 0u && bytes <= oltp_shield_bytes_ &&
          cur_oltp <= oltp_shield_bytes_ - bytes) {
        // Always increment `total_tracked_bytes_` BEFORE `oltp_bytes_` so
        // `total_tracked_bytes_ >= sum(tiers)` holds at every instant.
        const uint64_t next_total = SaturatingAdd(&total_tracked_bytes_, bytes);
        RecordTierAddition(bytes, MemoryPoolKind::OLTP_SHIELDED, next_total);
        reserved = true;
        used_shield_bypass = true;
        snap_total = next_total;
      }
    }
  }

  if (used_shield_bypass) {
    RSQL_LOG_EVERY_N_MS(
        GOVERNANCE, WARN, 5000, "oltp_shield_activated",
        KV("requested_bytes", bytes), KV("oltp_used_bytes", snap_oltp),
        KV("oltp_shield_bytes", oltp_shield_bytes_),
        KV("total_bytes", snap_total), KV("global_limit_bytes", global_limit_));
  } else if (!reserved) {
    RSQL_LOG_EVERY_N_MS(
        GOVERNANCE, WARN, 5000, "memory_pool_exhausted",
        KV("tier", MemoryPoolKindName(tier)), KV("requested_bytes", bytes),
        KV("total_bytes", snap_total), KV("global_limit_bytes", global_limit_));
  }

  if (reserved) {
    MaybeAdjustElasticCache();
  }
  return reserved;
}

bool RootMemoryPool::TryReserveColumnarCache(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return true;
  }
  if (global_limit_ == 0u) {
    ForceReserve(bytes, MemoryPoolKind::COLUMNAR_CACHE);
    return true;
  }

  uint64_t cur_total = total_tracked_bytes_.load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t eff_cap = EffectiveStandardTotalCapBytes();
    if (bytes > eff_cap || cur_total > eff_cap - bytes) {
      return false;
    }
    const uint64_t next_total = cur_total + bytes;
    if (total_tracked_bytes_.compare_exchange_weak(cur_total, next_total,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
      RecordTierAddition(bytes, MemoryPoolKind::COLUMNAR_CACHE, next_total);
      MaybeAdjustElasticCache();
      return true;
    }
  }
}

void RootMemoryPool::ForceReserve(uint64_t bytes,
                                  MemoryPoolKind tier) noexcept {
  if (bytes == 0u || TierCounter(tier) == nullptr) {
    return;
  }

  uint64_t next_total = 0;
  if (tier == MemoryPoolKind::OLTP_SHIELDED) {
    {
      std::lock_guard<std::mutex> lk(oltp_reserve_mu_);
      next_total = SaturatingAdd(&total_tracked_bytes_, bytes);
      RecordTierAddition(bytes, tier, next_total);
    }
  } else {
    next_total = SaturatingAdd(&total_tracked_bytes_, bytes);
    RecordTierAddition(bytes, tier, next_total);
  }

  if (global_limit_ > 0u && next_total > global_limit_) {
    RSQL_LOG_EVERY_N_MS(GOVERNANCE, WARN, 5000, "memory_pool_force_overshoot",
                        KV("tier", MemoryPoolKindName(tier)),
                        KV("bytes", bytes), KV("total_bytes", next_total),
                        KV("global_limit_bytes", global_limit_));
  }

  MaybeAdjustElasticCache();
}

void RootMemoryPool::Release(uint64_t bytes, MemoryPoolKind tier) noexcept {
  if (bytes == 0u) {
    return;
  }

  std::atomic<uint64_t>* tier_counter = TierCounter(tier);
  if (tier_counter == nullptr) {
    return;
  }

  // Subtract from the tier counter BEFORE `total_tracked_bytes_` using the
  // exact delta removed so `total_tracked_bytes_` never underflows or drifts.
  const uint64_t actual_delta = SaturatingSub(tier_counter, bytes);
  if (actual_delta > 0u) {
    SaturatingSub(&total_tracked_bytes_, actual_delta);
    MaybeAdjustElasticCache();
  }
}

void RootMemoryPool::TransferTierBytes(uint64_t bytes, MemoryPoolKind from,
                                       MemoryPoolKind to) noexcept {
  if (bytes == 0u || from == to) {
    return;
  }

  std::atomic<uint64_t>* from_counter = TierCounter(from);
  std::atomic<uint64_t>* to_counter = TierCounter(to);
  if (from_counter == nullptr || to_counter == nullptr) {
    return;
  }

  // Subtract from source BEFORE adding to destination so `QueryCurrentBytes()`
  // and `TotalTrackedBytes()` never transiently spike or inflate peaks.
  const uint64_t actual = SaturatingSub(from_counter, bytes);
  if (actual == 0u) {
    return;
  }

  const uint64_t next_to = SaturatingAdd(to_counter, actual);
  if (std::atomic<uint64_t>* to_peak = TierPeakCounter(to);
      to_peak != nullptr) {
    UpdateMax(*to_peak, next_to);
  }
  if (to == MemoryPoolKind::OLTP_SHIELDED ||
      to == MemoryPoolKind::OLAP_SPILLABLE ||
      to == MemoryPoolKind::NON_SPILLABLE) {
    UpdateMax(query_peak_bytes_, QueryCurrentBytes());
  }
}

void RootMemoryPool::ReparentOltpToOlap(uint64_t spillable_bytes,
                                        uint64_t non_spillable_bytes) noexcept {
  const uint64_t total_move =
      SaturatingAddVal(spillable_bytes, non_spillable_bytes);
  if (total_move == 0u) {
    return;
  }

  // Subtract from `oltp_bytes_` BEFORE adding to `olap_bytes_` /
  // `non_spillable_bytes_` so `QueryCurrentBytes()` stays monotonic and exact.
  const uint64_t actual_removed = SaturatingSub(&oltp_bytes_, total_move);
  if (actual_removed == 0u) {
    return;
  }

  const uint64_t actual_spill = std::min(spillable_bytes, actual_removed);
  const uint64_t actual_non_spill = actual_removed - actual_spill;

  if (actual_spill > 0u) {
    const uint64_t next_olap = SaturatingAdd(&olap_bytes_, actual_spill);
    UpdateMax(olap_peak_bytes_, next_olap);
  }
  if (actual_non_spill > 0u) {
    const uint64_t next_non_spill =
        SaturatingAdd(&non_spillable_bytes_, actual_non_spill);
    UpdateMax(non_spillable_peak_bytes_, next_non_spill);
  }
}

uint64_t RootMemoryPool::OltpProtectedFloor(
    uint64_t work_mem_bytes) const noexcept {
  if (work_mem_bytes == 0u) {
    return 0u;
  }
  if (oltp_shield_bytes_ == 0u) {
    return std::min<uint64_t>(work_mem_bytes, kMinArbitratedWorkMemBytes);
  }
  const uint64_t capped_shield = std::min<uint64_t>(
      kMaxOltpProtectedFloorBytes,
      std::max<uint64_t>(kMinArbitratedWorkMemBytes, oltp_shield_bytes_));
  return std::min<uint64_t>(work_mem_bytes, capped_shield);
}

uint64_t RootMemoryPool::ComputeArbitratedBudget(
    uint64_t work_mem_bytes, uint64_t self_used_bytes,
    MemoryClass cls) const noexcept {
  (void)self_used_bytes;
  if (work_mem_bytes == 0u || global_limit_ == 0u) {
    return work_mem_bytes;
  }

  const uint64_t base_min_floor =
      std::min<uint64_t>(work_mem_bytes, kMinArbitratedWorkMemBytes);

  uint64_t eff_floor = base_min_floor;
  if (cls == MemoryClass::OLTP_SHIELDED && oltp_shield_bytes_ > 0u &&
      oltp_bytes_.load(std::memory_order_relaxed) <= oltp_shield_bytes_) {
    eff_floor =
        std::max<uint64_t>(base_min_floor, OltpProtectedFloor(work_mem_bytes));
  }

  // `STANDARD` targets the precomputed 85% soft spillable ceiling of
  // `olap_cap`, reserving a 15% cushion inside `olap_cap` for small
  // non-spillable buffers and spill I/O scratch.
  const uint64_t eff_cap =
      (cls == MemoryClass::STANDARD) ? olap_soft_cap_ : global_limit_;

  const uint64_t non_spill =
      non_spillable_bytes_.load(std::memory_order_relaxed);
  const uint64_t txn_write = txn_write_bytes_.load(std::memory_order_relaxed);
  const uint64_t col_cache =
      columnar_cache_bytes_.load(std::memory_order_relaxed);
  uint64_t sidecar_index_bytes = 0;
  for (const SidecarIndexTier& tier : sidecar_index_tiers_) {
    sidecar_index_bytes = SaturatingAddVal(
        sidecar_index_bytes, tier.bytes.load(std::memory_order_relaxed));
  }
  const uint64_t non_spill_pressure = SaturatingAddVal(
      SaturatingAddVal(SaturatingAddVal(non_spill, txn_write), col_cache),
      sidecar_index_bytes);

  const uint64_t oltp_used = oltp_bytes_.load(std::memory_order_relaxed);
  const uint64_t spill =
      SaturatingAddVal(olap_bytes_.load(std::memory_order_relaxed), oltp_used);
  const uint32_t active_n = std::max<uint32_t>(
      1u, active_spillable_groups_.load(std::memory_order_relaxed));

  // `STANDARD` reservations compete against `olap_cap` on unified
  // `total_tracked_bytes_`, so live `OLTP_SHIELDED` bytes reduce the headroom
  // available to `STANDARD` spillable operators. Subtracting `oltp_used` lets
  // `STANDARD` operators spill proactively instead of pushing
  // `total_tracked_bytes_` over `olap_cap` and tripping non-spillable OOMs.
  const uint64_t pool_pressure =
      (cls == MemoryClass::STANDARD)
          ? SaturatingAddVal(non_spill_pressure, oltp_used)
          : non_spill_pressure;
  const uint64_t pool =
      (eff_cap > pool_pressure) ? (eff_cap - pool_pressure) : 0u;

  if (active_n == 1u) {
    return std::clamp<uint64_t>(pool, eff_floor, work_mem_bytes);
  }

  const uint64_t fair_share =
      std::clamp<uint64_t>(pool / active_n, eff_floor, work_mem_bytes);

  const uint64_t total_used = SaturatingAddVal(spill, non_spill_pressure);
  if (total_used < (eff_cap / 2u)) {
    const uint64_t elastic = std::max<uint64_t>(fair_share, pool / 2u);
    return std::clamp<uint64_t>(elastic, eff_floor, work_mem_bytes);
  }

  return fair_share;
}

bool RootMemoryPool::WouldExceedLimit(uint64_t additional_bytes,
                                      MemoryClass cls) const noexcept {
  if (global_limit_ == 0u) {
    return false;
  }

  const uint64_t eff_cap = (cls == MemoryClass::STANDARD)
                               ? EffectiveStandardTotalCapBytes()
                               : global_limit_;
  const uint64_t total = TotalTrackedBytes();
  if (total > eff_cap) {
    return true;
  }
  return additional_bytes > (eff_cap - total);
}

uint64_t RootMemoryPool::QueryCurrentBytes() const noexcept {
  const uint64_t oltp = oltp_bytes_.load(std::memory_order_relaxed);
  const uint64_t olap = olap_bytes_.load(std::memory_order_relaxed);
  const uint64_t non_spill =
      non_spillable_bytes_.load(std::memory_order_relaxed);
  return SaturatingAddVal(SaturatingAddVal(oltp, olap), non_spill);
}

std::vector<MemoryPoolTierStats> RootMemoryPool::SnapshotTiers() const {
  const uint64_t olap_cap = OlapCapBytes();
  const uint64_t oltp_limit =
      (oltp_shield_bytes_ > 0u) ? oltp_shield_bytes_ : global_limit_;

  return {
      MemoryPoolTierStats{
          MemoryPoolKind::ROOT,
          "root",
          TotalTrackedBytes(),
          total_peak_bytes_.load(std::memory_order_relaxed),
          global_limit_,
      },
      MemoryPoolTierStats{
          MemoryPoolKind::OLTP_SHIELDED,
          "oltp_shielded",
          OltpShieldedBytes(),
          oltp_peak_bytes_.load(std::memory_order_relaxed),
          oltp_limit,
      },
      MemoryPoolTierStats{
          MemoryPoolKind::OLAP_SPILLABLE,
          "olap_spillable",
          OlapSpillableBytes(),
          olap_peak_bytes_.load(std::memory_order_relaxed),
          olap_cap,
      },
      MemoryPoolTierStats{
          MemoryPoolKind::NON_SPILLABLE,
          "non_spillable",
          NonSpillableBytes(),
          non_spillable_peak_bytes_.load(std::memory_order_relaxed),
          olap_cap,
      },
      MemoryPoolTierStats{
          MemoryPoolKind::TXN_WRITE,
          "txn_write",
          TxnWriteBytes(),
          txn_write_peak_bytes_.load(std::memory_order_relaxed),
          global_limit_,
      },
      MemoryPoolTierStats{
          MemoryPoolKind::COLUMNAR_CACHE,
          "columnar_cache",
          ColumnarCacheBytes(),
          columnar_cache_peak_bytes_.load(std::memory_order_relaxed),
          global_limit_,
      },
      MemoryPoolTierStats{
          MemoryPoolKind::VECTOR_INDEX,
          "vector_index",
          VectorIndexBytes(),
          sidecar_index_tiers_[0].peak_bytes.load(std::memory_order_relaxed),
          VectorIndexLimitBytes(),
      },
      MemoryPoolTierStats{
          MemoryPoolKind::TEXT_INDEX,
          "text_index",
          TextIndexBytes(),
          sidecar_index_tiers_[1].peak_bytes.load(std::memory_order_relaxed),
          TextIndexLimitBytes(),
      },
      MemoryPoolTierStats{
          MemoryPoolKind::GRAPH_INDEX,
          "graph_index",
          GraphIndexBytes(),
          sidecar_index_tiers_[2].peak_bytes.load(std::memory_order_relaxed),
          GraphIndexLimitBytes(),
      },
      MemoryPoolTierStats{
          MemoryPoolKind::SPATIAL_INDEX,
          "spatial_index",
          SpatialIndexBytes(),
          sidecar_index_tiers_[3].peak_bytes.load(std::memory_order_relaxed),
          SpatialIndexLimitBytes(),
      },
  };
}

void RootMemoryPool::RegisterSpillableGroup() noexcept {
  active_spillable_groups_.fetch_add(1u, std::memory_order_relaxed);
}

void RootMemoryPool::UnregisterSpillableGroup() noexcept {
  uint32_t current = active_spillable_groups_.load(std::memory_order_relaxed);
  while (current > 0u && !active_spillable_groups_.compare_exchange_weak(
                             current, current - 1u, std::memory_order_relaxed,
                             std::memory_order_relaxed)) {}
}

// =============================================================================
// QueryMemoryPool
// =============================================================================

QueryMemoryPool::QueryMemoryPool(RootMemoryPool* root,
                                 MemoryClass initial_class) noexcept
    : root_(root), mem_class_(initial_class) {}

void QueryMemoryPool::ReparentToOlap() noexcept {
  std::unique_lock<std::shared_mutex> lk(reparent_mu_);
  if (mem_class_.load(std::memory_order_acquire) == MemoryClass::STANDARD) {
    return;
  }

  if (root_ != nullptr) {
    const uint64_t spill = spillable_used_.load(std::memory_order_relaxed);
    const uint64_t non_spill =
        non_spillable_used_.load(std::memory_order_relaxed);
    root_->ReparentOltpToOlap(spill, non_spill);
  }
  mem_class_.store(MemoryClass::STANDARD, std::memory_order_release);
}

// =============================================================================
// OperatorMemoryPool
// =============================================================================

OperatorMemoryPool::OperatorMemoryPool(
    std::shared_ptr<QueryMemoryPool> query_pool, uint64_t work_mem_bytes,
    bool is_spillable,
    std::shared_ptr<SpillableStageGroup> stage_group) noexcept
    : root_(query_pool != nullptr ? query_pool->root() : nullptr),
      query_pool_(std::move(query_pool)),
      work_mem_bytes_(work_mem_bytes),
      is_spillable_(is_spillable),
      static_class_(query_pool_ != nullptr ? query_pool_->mem_class()
                                           : MemoryClass::STANDARD),
      stage_group_(std::move(stage_group)) {}

OperatorMemoryPool::OperatorMemoryPool(
    RootMemoryPool* root, uint64_t work_mem_bytes, bool is_spillable,
    MemoryClass cls, std::shared_ptr<SpillableStageGroup> stage_group) noexcept
    : root_(root),
      work_mem_bytes_(work_mem_bytes),
      is_spillable_(is_spillable),
      static_class_(cls),
      stage_group_(std::move(stage_group)) {}

OperatorMemoryPool::~OperatorMemoryPool() noexcept {
  std::lock_guard<std::mutex> op_lk(op_mu_);
  std::shared_lock<std::shared_mutex> qp_lk;
  if (query_pool_ != nullptr) {
    qp_lk = std::shared_lock<std::shared_mutex>(query_pool_->reparent_mu_);
  }

  const MemoryClass cls =
      (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;

  const uint64_t spill =
      spillable_used_bytes_.exchange(0u, std::memory_order_relaxed);
  if (spill > 0u) {
    if (query_pool_ != nullptr) {
      UpdateQueryPoolCounter(&query_pool_->spillable_used_, spill,
                             /*add=*/false);
    }
    if (root_ != nullptr) {
      root_->Release(spill, RootMemoryPool::TierForClass(cls, true));
    }
  }

  const uint64_t non_spill =
      non_spillable_used_bytes_.exchange(0u, std::memory_order_relaxed);
  if (non_spill > 0u) {
    if (query_pool_ != nullptr) {
      UpdateQueryPoolCounter(&query_pool_->non_spillable_used_, non_spill,
                             /*add=*/false);
    }
    if (root_ != nullptr) {
      root_->Release(non_spill, RootMemoryPool::TierForClass(cls, false));
    }
  }

  MaybeUnregisterSpillableLocked();
}

void OperatorMemoryPool::UpdateQueryPoolCounter(std::atomic<uint64_t>* counter,
                                                uint64_t delta,
                                                bool add) noexcept {
  if (delta == 0u) {
    return;
  }
  if (add) {
    counter->fetch_add(delta, std::memory_order_relaxed);
    return;
  }
  uint64_t cur = counter->load(std::memory_order_relaxed);
  for (;;) {
    const uint64_t sub = std::min(cur, delta);
    const uint64_t next = cur - sub;
    if (counter->compare_exchange_weak(cur, next, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
      return;
    }
  }
}

void OperatorMemoryPool::RecordPeakLocked(uint64_t total_used) noexcept {
  uint64_t observed = peak_bytes_.load(std::memory_order_relaxed);
  if (total_used > observed) {
    peak_bytes_.store(total_used, std::memory_order_relaxed);
  }
}

void OperatorMemoryPool::AttachStageGroupLocked(
    std::shared_ptr<SpillableStageGroup> group) noexcept {
  if (group == stage_group_) {
    return;
  }

  if (registered_spillable_) {
    // Activate the new group BEFORE deactivating the old slot so
    // `active_spillable_groups_` never dips transiently to 0.
    if (group != nullptr) {
      group->OnMemberActivate();
    } else if (root_ != nullptr) {
      root_->RegisterSpillableGroup();
    }

    if (stage_group_ != nullptr) {
      stage_group_->OnMemberDeactivate();
    } else if (root_ != nullptr) {
      root_->UnregisterSpillableGroup();
    }
  }

  stage_group_ = std::move(group);
}

void OperatorMemoryPool::AttachStageGroup(
    std::shared_ptr<SpillableStageGroup> group) noexcept {
  std::lock_guard<std::mutex> op_lk(op_mu_);
  AttachStageGroupLocked(std::move(group));
}

std::shared_ptr<SpillableStageGroup>
OperatorMemoryPool::EnsureStageGroup() noexcept {
  std::lock_guard<std::mutex> op_lk(op_mu_);
  if (root_ == nullptr || !is_spillable_ || work_mem_bytes_ == 0u) {
    return nullptr;
  }
  if (stage_group_ == nullptr) {
    AttachStageGroupLocked(std::make_shared<SpillableStageGroup>(root_));
  }
  return stage_group_;
}

void OperatorMemoryPool::MaybeRegisterSpillableLocked() noexcept {
  const uint64_t spill_used =
      spillable_used_bytes_.load(std::memory_order_relaxed);
  if (!registered_spillable_ && IsSpillableTracked() && spill_used > 0u) {
    if (stage_group_ != nullptr) {
      stage_group_->OnMemberActivate();
    } else if (root_ != nullptr) {
      root_->RegisterSpillableGroup();
    }
    registered_spillable_ = true;
  }
}

void OperatorMemoryPool::MaybeUnregisterSpillableLocked() noexcept {
  const uint64_t spill_used =
      spillable_used_bytes_.load(std::memory_order_relaxed);
  if (registered_spillable_ && spill_used == 0u) {
    if (stage_group_ != nullptr) {
      stage_group_->OnMemberDeactivate();
    } else if (root_ != nullptr) {
      root_->UnregisterSpillableGroup();
    }
    registered_spillable_ = false;
  }
}

uint64_t OperatorMemoryPool::ProtectedFloorBytes(
    MemoryClass cls, uint64_t additional_bytes) const noexcept {
  if (work_mem_bytes_ == 0u || !is_spillable_) {
    return 0u;
  }

  const uint64_t base_floor = std::min<uint64_t>(
      work_mem_bytes_, RootMemoryPool::kMinArbitratedWorkMemBytes);
  if (cls != MemoryClass::OLTP_SHIELDED || root_ == nullptr ||
      root_->OltpShieldBytes() == 0u) {
    return base_floor;
  }

  const uint64_t cur_oltp = root_->OltpShieldedBytes();
  if (cur_oltp > root_->OltpShieldBytes() ||
      additional_bytes > (root_->OltpShieldBytes() - cur_oltp)) {
    return base_floor;
  }

  uint64_t oltp_floor = root_->OltpProtectedFloor(work_mem_bytes_);
  if (stage_group_ != nullptr) {
    const uint32_t members =
        std::max<uint32_t>(1u, stage_group_->ActiveMemberCount());
    if (members > 1u) {
      oltp_floor = std::max<uint64_t>(base_floor, oltp_floor / members);
    }
  }
  return std::max<uint64_t>(base_floor, oltp_floor);
}

uint64_t OperatorMemoryPool::EffectiveWorkMemBytesForClass(
    MemoryClass cls) const noexcept {
  if (work_mem_bytes_ == 0u || root_ == nullptr ||
      root_->MaxQueryMemoryBytes() == 0u) {
    return work_mem_bytes_;
  }

  const uint64_t used = UsedBytes();
  const uint64_t stage_budget =
      root_->ComputeArbitratedBudget(work_mem_bytes_, used, cls);
  if (stage_group_ == nullptr) {
    return stage_budget;
  }

  const uint32_t members =
      std::max<uint32_t>(1u, stage_group_->ActiveMemberCount());
  if (members <= 1u) {
    return stage_budget;
  }

  const uint64_t member_floor = ProtectedFloorBytes(cls);
  return std::clamp<uint64_t>(stage_budget / members, member_floor,
                              work_mem_bytes_);
}

uint64_t OperatorMemoryPool::StageWorkMemBytes() const noexcept {
  if (work_mem_bytes_ == 0u || root_ == nullptr ||
      root_->MaxQueryMemoryBytes() == 0u) {
    return work_mem_bytes_;
  }
  return root_->ComputeArbitratedBudget(work_mem_bytes_, UsedBytes(),
                                        MemClass());
}

uint64_t OperatorMemoryPool::EffectiveWorkMemBytes() const noexcept {
  return EffectiveWorkMemBytesForClass(MemClass());
}

bool OperatorMemoryPool::TryReserve(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return true;
  }
  if (!is_spillable_) {
    return TryReserveNonSpillable(bytes);
  }

  std::lock_guard<std::mutex> op_lk(op_mu_);
  std::shared_lock<std::shared_mutex> qp_lk;
  if (query_pool_ != nullptr) {
    qp_lk = std::shared_lock<std::shared_mutex>(query_pool_->reparent_mu_);
  }

  const uint64_t cur_spill =
      spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_non_spill =
      non_spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_total = cur_spill + cur_non_spill;
  if (bytes > std::numeric_limits<uint64_t>::max() - cur_total) {
    return false;
  }

  const MemoryClass cls =
      (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;

  if (work_mem_bytes_ > 0u) {
    const uint64_t eff_budget = EffectiveWorkMemBytesForClass(cls);
    if (cur_total > eff_budget || bytes > (eff_budget - cur_total)) {
      return false;
    }
  }

  if (root_ != nullptr &&
      !root_->TryReserve(bytes, cls, /*is_spillable=*/true)) {
    return false;
  }

  spillable_used_bytes_.store(cur_spill + bytes, std::memory_order_relaxed);
  RecordPeakLocked(cur_total + bytes);
  if (query_pool_ != nullptr) {
    UpdateQueryPoolCounter(&query_pool_->spillable_used_, bytes, /*add=*/true);
  }
  MaybeRegisterSpillableLocked();
  return true;
}

bool OperatorMemoryPool::TryReserveNonSpillable(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return true;
  }

  std::lock_guard<std::mutex> op_lk(op_mu_);
  std::shared_lock<std::shared_mutex> qp_lk;
  if (query_pool_ != nullptr) {
    qp_lk = std::shared_lock<std::shared_mutex>(query_pool_->reparent_mu_);
  }

  const uint64_t cur_spill =
      spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_non_spill =
      non_spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_total = cur_spill + cur_non_spill;
  if (bytes > std::numeric_limits<uint64_t>::max() - cur_total) {
    return false;
  }

  const MemoryClass cls =
      (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;

  // Enforce per-operator `work_mem_bytes_` for explicitly bounded non-spillable
  // operators (e.g. `PhysicalTableFuncSource` executing in-memory graph/TVF
  // traversals). Spillable operators calling `TryReserveNonSpillable()` for
  // auxiliary spill I/O scratch remain governed solely by the global cap.
  if (!is_spillable_ && work_mem_bytes_ > 0u) {
    if (cur_total > work_mem_bytes_ || bytes > (work_mem_bytes_ - cur_total)) {
      return false;
    }
  }

  if (root_ != nullptr &&
      !root_->TryReserve(bytes, cls, /*is_spillable=*/false)) {
    return false;
  }

  non_spillable_used_bytes_.store(cur_non_spill + bytes,
                                  std::memory_order_relaxed);
  RecordPeakLocked(cur_total + bytes);
  if (query_pool_ != nullptr) {
    UpdateQueryPoolCounter(&query_pool_->non_spillable_used_, bytes,
                           /*add=*/true);
  }
  return true;
}

void OperatorMemoryPool::Reserve(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return;
  }

  std::lock_guard<std::mutex> op_lk(op_mu_);
  std::shared_lock<std::shared_mutex> qp_lk;
  if (query_pool_ != nullptr) {
    qp_lk = std::shared_lock<std::shared_mutex>(query_pool_->reparent_mu_);
  }

  const uint64_t cur_spill =
      spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_non_spill =
      non_spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_total = cur_spill + cur_non_spill;
  const uint64_t headroom = std::numeric_limits<uint64_t>::max() - cur_total;
  const uint64_t delta = std::min(bytes, headroom);
  if (delta == 0u) {
    return;
  }

  const MemoryClass cls =
      (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;

  if (root_ != nullptr) {
    root_->ForceReserve(delta,
                        RootMemoryPool::TierForClass(cls, is_spillable_));
  }

  if (is_spillable_) {
    spillable_used_bytes_.store(cur_spill + delta, std::memory_order_relaxed);
    if (query_pool_ != nullptr) {
      UpdateQueryPoolCounter(&query_pool_->spillable_used_, delta,
                             /*add=*/true);
    }
    MaybeRegisterSpillableLocked();
  } else {
    non_spillable_used_bytes_.store(cur_non_spill + delta,
                                    std::memory_order_relaxed);
    if (query_pool_ != nullptr) {
      UpdateQueryPoolCounter(&query_pool_->non_spillable_used_, delta,
                             /*add=*/true);
    }
  }
  RecordPeakLocked(cur_total + delta);
}

void OperatorMemoryPool::Release(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return;
  }

  std::lock_guard<std::mutex> op_lk(op_mu_);
  std::shared_lock<std::shared_mutex> qp_lk;
  if (query_pool_ != nullptr) {
    qp_lk = std::shared_lock<std::shared_mutex>(query_pool_->reparent_mu_);
  }

  const uint64_t cur_spill =
      spillable_used_bytes_.load(std::memory_order_relaxed);
  const uint64_t cur_non_spill =
      non_spillable_used_bytes_.load(std::memory_order_relaxed);
  if (cur_spill == 0u && cur_non_spill == 0u) {
    return;
  }

  const MemoryClass cls =
      (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;

  const uint64_t spill_rel = std::min(bytes, cur_spill);
  const uint64_t non_spill_rel = std::min(bytes - spill_rel, cur_non_spill);

  if (spill_rel > 0u) {
    spillable_used_bytes_.store(cur_spill - spill_rel,
                                std::memory_order_relaxed);
    if (query_pool_ != nullptr) {
      UpdateQueryPoolCounter(&query_pool_->spillable_used_, spill_rel,
                             /*add=*/false);
    }
    if (root_ != nullptr) {
      root_->Release(spill_rel, RootMemoryPool::TierForClass(cls, true));
    }
  }

  if (non_spill_rel > 0u) {
    non_spillable_used_bytes_.store(cur_non_spill - non_spill_rel,
                                    std::memory_order_relaxed);
    if (query_pool_ != nullptr) {
      UpdateQueryPoolCounter(&query_pool_->non_spillable_used_, non_spill_rel,
                             /*add=*/false);
    }
    if (root_ != nullptr) {
      root_->Release(non_spill_rel, RootMemoryPool::TierForClass(cls, false));
    }
  }

  MaybeUnregisterSpillableLocked();
}

void OperatorMemoryPool::TransferTo(OperatorMemoryPool& dst,
                                    uint64_t bytes) noexcept {
  if (&dst == this || bytes == 0u) {
    return;
  }

  if (root_ != nullptr && root_ == dst.root_) {
    // Lock `op_mu_` in canonical pointer order, then `QueryMemoryPool`
    // `reparent_mu_` in canonical pointer order to avoid AB-BA deadlocks.
    const bool this_first = std::less<const OperatorMemoryPool*>{}(this, &dst);
    std::unique_lock<std::mutex> lk1(this_first ? op_mu_ : dst.op_mu_);
    std::unique_lock<std::mutex> lk2(this_first ? dst.op_mu_ : op_mu_);

    std::shared_lock<std::shared_mutex> qp_lk1;
    std::shared_lock<std::shared_mutex> qp_lk2;
    QueryMemoryPool* qp_a = query_pool_.get();
    QueryMemoryPool* qp_b = dst.query_pool_.get();
    if (qp_a != nullptr && qp_a == qp_b) {
      qp_lk1 = std::shared_lock<std::shared_mutex>(qp_a->reparent_mu_);
    } else if (qp_a != nullptr && qp_b != nullptr) {
      const bool a_first = std::less<const QueryMemoryPool*>{}(qp_a, qp_b);
      qp_lk1 = std::shared_lock<std::shared_mutex>(
          a_first ? qp_a->reparent_mu_ : qp_b->reparent_mu_);
      qp_lk2 = std::shared_lock<std::shared_mutex>(
          a_first ? qp_b->reparent_mu_ : qp_a->reparent_mu_);
    } else if (qp_a != nullptr) {
      qp_lk1 = std::shared_lock<std::shared_mutex>(qp_a->reparent_mu_);
    } else if (qp_b != nullptr) {
      qp_lk1 = std::shared_lock<std::shared_mutex>(qp_b->reparent_mu_);
    }

    const uint64_t cur_spill =
        spillable_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t cur_non_spill =
        non_spillable_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t cur_total = cur_spill + cur_non_spill;
    if (cur_total == 0u) {
      return;
    }

    const uint64_t dst_cur_spill =
        dst.spillable_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dst_cur_non_spill =
        dst.non_spillable_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dst_cur_total = dst_cur_spill + dst_cur_non_spill;
    const uint64_t dst_headroom =
        std::numeric_limits<uint64_t>::max() - dst_cur_total;

    const uint64_t delta = std::min({bytes, cur_total, dst_headroom});
    if (delta == 0u) {
      return;
    }

    const uint64_t spill_take = std::min(delta, cur_spill);
    const uint64_t non_spill_take = delta - spill_take;

    if (spill_take > 0u) {
      spillable_used_bytes_.store(cur_spill - spill_take,
                                  std::memory_order_relaxed);
      if (query_pool_ != nullptr) {
        UpdateQueryPoolCounter(&query_pool_->spillable_used_, spill_take,
                               /*add=*/false);
      }
    }
    if (non_spill_take > 0u) {
      non_spillable_used_bytes_.store(cur_non_spill - non_spill_take,
                                      std::memory_order_relaxed);
      if (query_pool_ != nullptr) {
        UpdateQueryPoolCounter(&query_pool_->non_spillable_used_,
                               non_spill_take, /*add=*/false);
      }
    }

    if (dst.is_spillable_) {
      dst.spillable_used_bytes_.store(dst_cur_spill + delta,
                                      std::memory_order_relaxed);
      if (dst.query_pool_ != nullptr) {
        UpdateQueryPoolCounter(&dst.query_pool_->spillable_used_, delta,
                               /*add=*/true);
      }
    } else {
      dst.non_spillable_used_bytes_.store(dst_cur_non_spill + delta,
                                          std::memory_order_relaxed);
      if (dst.query_pool_ != nullptr) {
        UpdateQueryPoolCounter(&dst.query_pool_->non_spillable_used_, delta,
                               /*add=*/true);
      }
    }
    dst.RecordPeakLocked(dst_cur_total + delta);

    const MemoryClass src_cls =
        (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;
    const MemoryClass dst_cls = (dst.query_pool_ != nullptr)
                                    ? dst.query_pool_->mem_class()
                                    : dst.static_class_;
    const MemoryPoolKind dst_tier =
        RootMemoryPool::TierForClass(dst_cls, dst.is_spillable_);

    if (spill_take > 0u) {
      root_->TransferTierBytes(
          spill_take, RootMemoryPool::TierForClass(src_cls, true), dst_tier);
    }
    if (non_spill_take > 0u) {
      root_->TransferTierBytes(non_spill_take,
                               RootMemoryPool::TierForClass(src_cls, false),
                               dst_tier);
    }

    // Register `dst` before unregistering `this` so `active_spillable_groups_`
    // never transiently dips to 0 during handoff.
    dst.MaybeRegisterSpillableLocked();
    MaybeUnregisterSpillableLocked();
    return;
  }

  // Distinct (or null) roots: reserve on `dst` first, then release from `this`.
  const uint64_t delta = std::min(bytes, UsedBytes());
  if (delta == 0u) {
    return;
  }
  dst.Reserve(delta);
  Release(delta);
}

bool OperatorMemoryPool::ShouldSpill(uint64_t additional_bytes) const noexcept {
  if (work_mem_bytes_ == 0u && root_ == nullptr) {
    return false;
  }

  // Load `cls` and `used` once for the entire check to avoid redundant atomic
  // reads across `EffectiveWorkMemBytesForClass` and `ProtectedFloorBytes`.
  const MemoryClass cls = MemClass();
  const uint64_t used = UsedBytes();

  if (work_mem_bytes_ > 0u && is_spillable_) {
    const uint64_t base_floor = std::min<uint64_t>(
        work_mem_bytes_, RootMemoryPool::kMinArbitratedWorkMemBytes);
    uint64_t eff_budget = work_mem_bytes_;
    uint64_t shortcut_floor = base_floor;

    if (root_ != nullptr && root_->MaxQueryMemoryBytes() > 0u) {
      const uint64_t stage_budget =
          root_->ComputeArbitratedBudget(work_mem_bytes_, used, cls);
      const uint32_t members =
          (stage_group_ != nullptr)
              ? std::max<uint32_t>(1u, stage_group_->ActiveMemberCount())
              : 1u;

      // Preserve bit-exact `EffectiveWorkMemBytesForClass(cls)` +
      // `ProtectedFloorBytes(cls, additional_bytes)` semantics with a single
      // load of `OltpShieldedBytes()` and `ActiveMemberCount()`:
      //   - `member_floor_0` clamps `stage_budget / members` using
      //     `additional_bytes == 0` (`cur_oltp <= shield`).
      //   - `shortcut_floor` governs the protected-floor early exit using the
      //     caller's `additional_bytes` (`additional_bytes <= shield -
      //     cur_oltp`).
      // On `STANDARD` queries both floors equal `base_floor` with zero extra
      // atomic loads.
      uint64_t member_floor_0 = base_floor;
      if (cls == MemoryClass::OLTP_SHIELDED) {
        const uint64_t shield = root_->OltpShieldBytes();
        if (shield > 0u) {
          const uint64_t cur_oltp = root_->OltpShieldedBytes();
          if (cur_oltp <= shield) {
            uint64_t oltp_floor = root_->OltpProtectedFloor(work_mem_bytes_);
            if (members > 1u) {
              oltp_floor = std::max<uint64_t>(base_floor, oltp_floor / members);
            }
            member_floor_0 = std::max<uint64_t>(base_floor, oltp_floor);
            if (additional_bytes <= (shield - cur_oltp)) {
              shortcut_floor = member_floor_0;
            }
          }
        }
      }

      eff_budget = (members <= 1u)
                       ? stage_budget
                       : std::clamp<uint64_t>(stage_budget / members,
                                              member_floor_0, work_mem_bytes_);
    }

    if (used > eff_budget || additional_bytes > (eff_budget - used)) {
      return true;
    }

    if (used <= shortcut_floor && additional_bytes <= (shortcut_floor - used)) {
      return false;
    }
  }

  if (root_ != nullptr && root_->WouldExceedLimit(additional_bytes, cls)) {
    return true;
  }
  return false;
}

void OperatorMemoryPool::RecordSpill(uint64_t raw_bytes, uint64_t disk_bytes,
                                     uint32_t runs) noexcept {
  spilled_bytes_raw_.fetch_add((raw_bytes > 0u) ? raw_bytes : disk_bytes,
                               std::memory_order_relaxed);
  spilled_bytes_disk_.fetch_add(disk_bytes, std::memory_order_relaxed);
  spill_count_.fetch_add(runs, std::memory_order_relaxed);

  // Propagate spill signal onto the owning `QueryMemoryPool` so
  // `QueryExecutionBudget` demotes the query straight to `L2_OLAP`.
  if (query_pool_ != nullptr) {
    query_pool_->MarkSpilled();
  }
}

// =============================================================================
// TrackedByteBuffer
// =============================================================================

TrackedByteBuffer::TrackedByteBuffer(TrackedByteBuffer&& other) noexcept
    : pool_(other.pool_),
      data_(std::move(other.data_)),
      size_(other.size_),
      capacity_(other.capacity_) {
  other.size_ = 0;
  other.capacity_ = 0;
}

TrackedByteBuffer& TrackedByteBuffer::operator=(
    TrackedByteBuffer&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  Reset();
  pool_ = other.pool_;
  data_ = std::move(other.data_);
  size_ = other.size_;
  capacity_ = other.capacity_;
  other.size_ = 0;
  other.capacity_ = 0;
  return *this;
}

Status TrackedByteBuffer::Reserve(size_t n, bool force) {
  if (n <= capacity_) {
    return Status::Ok();
  }

  const size_t delta = n - capacity_;
  if (pool_ != nullptr) {
    if (force) {
      pool_->Reserve(static_cast<uint64_t>(delta));
    } else {
      const bool ok =
          pool_->IsSpillable()
              ? pool_->TryReserve(static_cast<uint64_t>(delta))
              : pool_->TryReserveNonSpillable(static_cast<uint64_t>(delta));
      if (!ok) {
        return Status::Errorf(
            SqlState::OUT_OF_MEMORY,
            "memory pool exhausted reserving {} bytes (requested capacity {})",
            delta, n);
      }
    }
  }

  std::unique_ptr<uint8_t[]> next(new (std::nothrow) uint8_t[n]);
  if (!next) {
    if (pool_ != nullptr) {
      pool_->Release(static_cast<uint64_t>(delta));
    }
    RSQL_LOG(GOVERNANCE, ERROR, "os_heap_alloc_failed",
             KV("requested_bytes", n));
    return Status::Errorf(SqlState::OUT_OF_MEMORY,
                          "failed to allocate {} bytes for TrackedByteBuffer",
                          n);
  }

  if (size_ > 0 && data_) {
    std::memcpy(next.get(), data_.get(), size_);
  }
  data_ = std::move(next);
  capacity_ = n;
  return Status::Ok();
}

Status TrackedByteBuffer::Resize(size_t n, bool force) {
  if (n > capacity_) {
    Status st = Reserve(n, force);
    if (!st.ok()) {
      return st;
    }
  }
  if (n > size_ && data_) {
    std::memset(data_.get() + size_, 0, n - size_);
  }
  size_ = n;
  return Status::Ok();
}

void TrackedByteBuffer::ShrinkToFit(size_t max_keep) noexcept {
  const size_t target_cap = std::max(size_, max_keep);
  if (target_cap >= capacity_) {
    return;
  }
  if (target_cap == 0) {
    Reset();
    return;
  }

  std::unique_ptr<uint8_t[]> shrunk(new (std::nothrow) uint8_t[target_cap]);
  if (!shrunk) {
    return;
  }

  if (size_ > 0 && data_) {
    std::memcpy(shrunk.get(), data_.get(), size_);
  }
  const size_t freed = capacity_ - target_cap;
  data_ = std::move(shrunk);
  capacity_ = target_cap;
  if (pool_ != nullptr && freed > 0) {
    pool_->Release(static_cast<uint64_t>(freed));
  }
}

void TrackedByteBuffer::RebindPool(OperatorMemoryPool* new_pool) noexcept {
  if (pool_ == new_pool) {
    return;
  }

  if (capacity_ > 0) {
    const uint64_t bytes = static_cast<uint64_t>(capacity_);
    if (pool_ != nullptr && new_pool != nullptr) {
      pool_->TransferTo(*new_pool, bytes);
    } else if (new_pool != nullptr) {
      new_pool->Reserve(bytes);
    } else if (pool_ != nullptr) {
      pool_->Release(bytes);
    }
  }
  pool_ = new_pool;
}

void TrackedByteBuffer::Reset() noexcept {
  if (capacity_ > 0 && pool_ != nullptr) {
    pool_->Release(static_cast<uint64_t>(capacity_));
  }
  data_.reset();
  size_ = 0;
  capacity_ = 0;
}

// =============================================================================
// TrackedReservation
// =============================================================================

TrackedReservation::TrackedReservation(TrackedReservation&& other) noexcept
    : pool_(other.pool_), reserved_bytes_(other.reserved_bytes_) {
  other.reserved_bytes_ = 0;
}

TrackedReservation& TrackedReservation::operator=(
    TrackedReservation&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  Reset();
  pool_ = other.pool_;
  reserved_bytes_ = other.reserved_bytes_;
  other.reserved_bytes_ = 0;
  return *this;
}

Status TrackedReservation::TryAdd(uint64_t bytes) {
  if (bytes == 0u) {
    return Status::Ok();
  }
  if (bytes > std::numeric_limits<uint64_t>::max() - reserved_bytes_) {
    return Status::Error(SqlState::OUT_OF_MEMORY,
                         "tracked reservation byte overflow");
  }

  if (pool_ != nullptr) {
    const bool ok = pool_->IsSpillable() ? pool_->TryReserve(bytes)
                                         : pool_->TryReserveNonSpillable(bytes);
    if (!ok) {
      return Status::Errorf(SqlState::OUT_OF_MEMORY,
                            "memory pool exhausted reserving {} tracked bytes",
                            bytes);
    }
  }

  reserved_bytes_ += bytes;
  return Status::Ok();
}

void TrackedReservation::ForceAdd(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return;
  }
  const uint64_t headroom =
      std::numeric_limits<uint64_t>::max() - reserved_bytes_;
  const uint64_t delta = std::min(bytes, headroom);
  if (delta == 0u) {
    return;
  }
  if (pool_ != nullptr) {
    pool_->Reserve(delta);
  }
  reserved_bytes_ += delta;
}

void TrackedReservation::Release(uint64_t bytes) noexcept {
  const uint64_t delta = std::min(bytes, reserved_bytes_);
  if (delta == 0u) {
    return;
  }
  reserved_bytes_ -= delta;
  if (pool_ != nullptr) {
    pool_->Release(delta);
  }
}

void TrackedReservation::Reset() noexcept {
  if (reserved_bytes_ > 0u && pool_ != nullptr) {
    pool_->Release(reserved_bytes_);
  }
  reserved_bytes_ = 0u;
}

}  // namespace rocksql
