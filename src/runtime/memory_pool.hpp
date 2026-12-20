#pragma once

// =============================================================================
// runtime/memory_pool.hpp — Hierarchical HTAP Memory Governance & RAII Buffers
// =============================================================================
//
// Provides tree-structured, cache-line-aligned instance-wide memory governance
// across query execution, non-spillable buffers, transaction write buffers,
// and columnar caching:
//
//   RootMemoryPool (Database-wide atomic ceiling + elastic BlockCache hook)
//    ├── oltp_pool            (OLTP_SHIELDED  — protected floor `oltp_shield`)
//    │     └── QueryMemoryPool (reparentable to STANDARD via `ReparentToOlap()`)
//    │           └── OperatorMemoryPool (per operator / portal / cache)
//    ├── olap_pool            (OLAP_SPILLABLE — capped at `global - shield`)
//    │     └── QueryMemoryPool
//    │           ├── SpillableStageGroup (binds parallel stage to 1 slot)
//    │           └── OperatorMemoryPool
//    ├── non_spillable_pool   (NON_SPILLABLE  — OLAP non-spillable breakdown)
//    ├── txn_write_pool       (TXN_WRITE      — live TxnWriteBuffer memory)
//    └── columnar_cache_pool  (COLUMNAR_CACHE — columnar block cache tier)
//
// Unified Concurrency Invariants:
//   - `RootMemoryPool::total_tracked_bytes_` is the single atomic ceiling
//     counter enforced across all 5 tiers (`oltp + olap + non_spillable +
//     txn_write + columnar_cache`), preventing cross-tier overshoot races.
//   - `QueryMemoryPool::ReparentToOlap()` acquires `std::unique_lock` on
//     `reparent_mu_` while child `OperatorMemoryPool` reservations/releases
//     acquire `std::shared_lock`, shifting `spillable_used_` and
//     `non_spillable_used_` atomically out of `oltp_bytes_` without altering
//     `total_tracked_bytes_`.
//   - `OperatorMemoryPool` is non-copyable and non-movable so child containers
//     may safely hold a raw `OperatorMemoryPool*`. Always declare
//     `OperatorMemoryPool` BEFORE its child containers inside an operator state
//     struct so child destructors release tracked bytes while the pool lives.
// =============================================================================

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <vector>

#include "common/base/status.hpp"

namespace rocksql {

// Workload isolation class attached to a `QueryMemoryPool` or standalone
// `OperatorMemoryPool`.
//   - `STANDARD`: default/OLAP queries; enforced against `olap_cap`
//     (`global_limit - oltp_shield_bytes`) with an 85% cooperative spill soft
//     cushion reserving 15% headroom for small non-spillable buffers.
//   - `OLTP_SHIELDED`: light non-OLAP queries shielded up to the full
//     `oltp_shield_bytes_` slice even under OLAP saturation or transient
//     `TXN_WRITE` pressure.
enum class MemoryClass : uint8_t {
  STANDARD = 0,
  OLTP_SHIELDED = 1,
};

// Pool tier / node kind reported in telemetry snapshots and tier accounting.
enum class MemoryPoolKind : uint8_t {
  ROOT = 0,
  OLTP_SHIELDED = 1,
  OLAP_SPILLABLE = 2,
  NON_SPILLABLE = 3,
  TXN_WRITE = 4,
  COLUMNAR_CACHE = 5,
  QUERY = 6,
  OPERATOR = 7,
  VECTOR_INDEX = 8,
  TEXT_INDEX = 9,
  GRAPH_INDEX = 10,
  SPATIAL_INDEX = 11,
};

// Configuration for lazy, hysteresis-guarded elastic BlockCache coordination.
struct ElasticCacheConfig {
  uint64_t min_cache_bytes = 0;
  uint64_t max_cache_bytes = 0;
  uint64_t shared_budget_bytes = 0;
  std::function<void(size_t)> resize_fn;
};

// Point-in-time usage and limit snapshot for one pool tier.
struct MemoryPoolTierStats {
  MemoryPoolKind kind = MemoryPoolKind::ROOT;
  const char* name = "";
  uint64_t used_bytes = 0;
  uint64_t peak_bytes = 0;
  uint64_t limit_bytes = 0;
};

class RootMemoryPool;
class QueryMemoryPool;
class OperatorMemoryPool;

// Shared stage-level token binding a parallel coordinator `OperatorMemoryPool`
// and all of its worker/partition child pools to one global arbitration slot
// in `RootMemoryPool::active_spillable_groups_`.

// Concurrency invariant: steady-state activations (`active_members >= 1`) and
// deactivations (`active_members >= 2`) run lock-free via CAS; only `0 <-> 1`
// boundary transitions acquire `edge_mu` so global slot registration matches
// `active_members` atomically with zero lost decrements or transient 0-dips.
struct SpillableStageGroup {
  explicit SpillableStageGroup(RootMemoryPool* root) noexcept : root(root) {}

  RootMemoryPool* root = nullptr;
  mutable std::mutex edge_mu;
  alignas(64) std::atomic<uint32_t> active_members{0};

  [[nodiscard]] uint32_t ActiveMemberCount() const noexcept {
    return active_members.load(std::memory_order_relaxed);
  }

  void OnMemberActivate() noexcept;
  void OnMemberDeactivate() noexcept;
};

// Database-wide root memory pool enforcing the unified atomic RAM ceiling and
// coordinating elastic BlockCache sizing.
class RootMemoryPool {
 public:
  // Guaranteed minimum arbitrated working budget (`64 KiB`) so cooperative
  // tightening never returns `0` (`UNLIMITED`) or triggers 1-row spill thrash.
  static constexpr uint64_t kMinArbitratedWorkMemBytes = 64ULL << 10;

  // Per-operator protected RAM floor for `OLTP_SHIELDED` queries (`512 KiB`),
  // further bounded by each operator's `work_mem` and `oltp_shield_bytes_`.
  static constexpr uint64_t kMaxOltpProtectedFloorBytes = 512ULL << 10;

  // Maximum instance-wide OLTP shield slice (`16 MiB`).
  static constexpr uint64_t kMaxOltpShieldReserveBytes = 16ULL << 20;

  // Soft spillable OLAP arbitration ratio (`85%` of `olap_cap`), reserving a
  // `15%` cushion for small non-spillable OLAP buffers and spill scratch RAM.
  static constexpr uint64_t kOlapSpillSoftRatioNum = 85;
  static constexpr uint64_t kOlapSpillSoftRatioDen = 100;

  // Constructs a root pool with an optional global memory ceiling (`0` =
  // unlimited) and an optional reserved OLTP shield slice (`0` = disabled).
  explicit RootMemoryPool(uint64_t max_query_memory_bytes = 0,
                          uint64_t oltp_shield_bytes = 0) noexcept;

  ~RootMemoryPool() = default;

  RootMemoryPool(const RootMemoryPool&) = delete;
  RootMemoryPool& operator=(const RootMemoryPool&) = delete;
  RootMemoryPool(RootMemoryPool&&) = delete;
  RootMemoryPool& operator=(RootMemoryPool&&) = delete;

  // Attaches or replaces the elastic BlockCache resize callback.
  void SetElasticCacheHook(ElasticCacheConfig cfg);

  // Drains any in-flight resize callback and detaches the elastic hook.
  void ClearElasticCacheHook() noexcept;

  // Overrides the default `100ms` elastic cache throttle interval (tests).
  void SetElasticCacheThrottleForTest(
      std::chrono::nanoseconds interval) noexcept;

  // ---------------------------------------------------------------------------
  // Unified Sidecar Index Memory Sub-Caps (`VECTOR_INDEX`, `TEXT_INDEX`,
  // `GRAPH_INDEX`, `SPATIAL_INDEX`)
  // ---------------------------------------------------------------------------

  // Configures an explicit memory sub-cap for a secondary-index sidecar tier
  // (`VECTOR_INDEX`, `TEXT_INDEX`, `GRAPH_INDEX`, or `SPATIAL_INDEX`). Passing
  // `0` reverts to the automatic default (`25%` of `OlapCapBytes()` when
  // `global_limit_ > 0`, or unlimited when `global_limit_ == 0`).
  void SetSidecarIndexMemoryBudget(MemoryPoolKind kind,
                                   uint64_t budget_bytes) noexcept;

  // Effective ceiling for a secondary-index sidecar tier (`0` = unlimited).
  [[nodiscard]] uint64_t SidecarIndexLimitBytes(
      MemoryPoolKind kind) const noexcept;

  // Attempts to atomically reserve `bytes` in a secondary-index sidecar tier,
  // enforcing BOTH the tier sub-cap (`SidecarIndexLimitBytes(kind)`) and the
  // instance-wide `OlapCapBytes()` ceiling so resident sidecar indexes never
  // crowd out `OLTP_SHIELDED` or spillable OLAP queries.
  [[nodiscard]] bool ReserveSidecarIndex(MemoryPoolKind kind,
                                         uint64_t bytes) noexcept;

  // Releases `bytes` previously reserved in a secondary-index sidecar tier.
  void ReleaseSidecarIndex(MemoryPoolKind kind, uint64_t bytes) noexcept {
    Release(bytes, kind);
  }

  // Current resident bytes tracked in a secondary-index sidecar tier.
  [[nodiscard]] uint64_t SidecarIndexBytes(MemoryPoolKind kind) const noexcept;

  // Typed convenience wrappers forwarding to the unified sidecar tier table.
  void SetVectorIndexMemoryBudget(uint64_t budget_bytes) noexcept {
    SetSidecarIndexMemoryBudget(MemoryPoolKind::VECTOR_INDEX, budget_bytes);
  }
  [[nodiscard]] uint64_t VectorIndexLimitBytes() const noexcept {
    return SidecarIndexLimitBytes(MemoryPoolKind::VECTOR_INDEX);
  }
  [[nodiscard]] bool ReserveVectorIndex(uint64_t bytes) noexcept {
    return ReserveSidecarIndex(MemoryPoolKind::VECTOR_INDEX, bytes);
  }
  void ReleaseVectorIndex(uint64_t bytes) noexcept {
    ReleaseSidecarIndex(MemoryPoolKind::VECTOR_INDEX, bytes);
  }

  void SetTextIndexMemoryBudget(uint64_t budget_bytes) noexcept {
    SetSidecarIndexMemoryBudget(MemoryPoolKind::TEXT_INDEX, budget_bytes);
  }
  [[nodiscard]] uint64_t TextIndexLimitBytes() const noexcept {
    return SidecarIndexLimitBytes(MemoryPoolKind::TEXT_INDEX);
  }
  [[nodiscard]] bool ReserveTextIndex(uint64_t bytes) noexcept {
    return ReserveSidecarIndex(MemoryPoolKind::TEXT_INDEX, bytes);
  }
  void ReleaseTextIndex(uint64_t bytes) noexcept {
    ReleaseSidecarIndex(MemoryPoolKind::TEXT_INDEX, bytes);
  }

  void SetGraphIndexMemoryBudget(uint64_t budget_bytes) noexcept {
    SetSidecarIndexMemoryBudget(MemoryPoolKind::GRAPH_INDEX, budget_bytes);
  }
  [[nodiscard]] uint64_t GraphIndexLimitBytes() const noexcept {
    return SidecarIndexLimitBytes(MemoryPoolKind::GRAPH_INDEX);
  }
  [[nodiscard]] bool ReserveGraphIndex(uint64_t bytes) noexcept {
    return ReserveSidecarIndex(MemoryPoolKind::GRAPH_INDEX, bytes);
  }
  void ReleaseGraphIndex(uint64_t bytes) noexcept {
    ReleaseSidecarIndex(MemoryPoolKind::GRAPH_INDEX, bytes);
  }

  void SetSpatialIndexMemoryBudget(uint64_t budget_bytes) noexcept {
    SetSidecarIndexMemoryBudget(MemoryPoolKind::SPATIAL_INDEX, budget_bytes);
  }
  [[nodiscard]] uint64_t SpatialIndexLimitBytes() const noexcept {
    return SidecarIndexLimitBytes(MemoryPoolKind::SPATIAL_INDEX);
  }
  [[nodiscard]] bool ReserveSpatialIndex(uint64_t bytes) noexcept {
    return ReserveSidecarIndex(MemoryPoolKind::SPATIAL_INDEX, bytes);
  }
  void ReleaseSpatialIndex(uint64_t bytes) noexcept {
    ReleaseSidecarIndex(MemoryPoolKind::SPATIAL_INDEX, bytes);
  }

  // Attempts to atomically reserve `bytes` under `cls` and `is_spillable`.
  //   - `STANDARD`: enforces `total_tracked_bytes_ + bytes <= olap_cap`.
  //   - `OLTP_SHIELDED`: charges `oltp_bytes_`; succeeds when
  //     `total_tracked_bytes_ + bytes <= global_limit_`, or via shield bypass
  //     when `oltp_bytes_ + bytes <= oltp_shield_bytes_`.
  // Always succeeds and tracks counters when `max_query_memory_bytes == 0`.
  [[nodiscard]] bool TryReserve(uint64_t bytes, MemoryClass cls,
                                bool is_spillable) noexcept;

  // Attempts to atomically reserve `bytes` under `MemoryPoolKind::COLUMNAR_CACHE`
  // strictly within `EffectiveStandardTotalCapBytes()` (so resident PAX caches
  // and lazy PK Bloom filters never encroach on `OLTP_SHIELDED` or breach
  // `global_limit_`). Always succeeds and tracks counters when
  // `global_limit_ == 0`.
  [[nodiscard]] bool TryReserveColumnarCache(uint64_t bytes) noexcept;

  // Unconditionally reserves `bytes` in `tier` (e.g., spill scratch forward
  // progress or resident `TXN_WRITE` buffers) and updates peak watermarks.
  void ForceReserve(uint64_t bytes, MemoryPoolKind tier) noexcept;

  // Releases `bytes` from `tier` and `total_tracked_bytes_` via saturating
  // subtraction.
  void Release(uint64_t bytes, MemoryPoolKind tier) noexcept;

  // Transfers `bytes` between two tier counters without altering
  // `TotalTrackedBytes()`.
  void TransferTierBytes(uint64_t bytes, MemoryPoolKind from,
                         MemoryPoolKind to) noexcept;

  // Computes the cooperative dynamic working-memory budget for a spillable
  // operator stage configured with `work_mem_bytes`.
  [[nodiscard]] uint64_t ComputeArbitratedBudget(
      uint64_t work_mem_bytes, uint64_t self_used_bytes,
      MemoryClass cls) const noexcept;

  // Returns `true` iff adding `additional_bytes` on top of
  // `TotalTrackedBytes()` would exceed the effective ceiling for `cls`.
  [[nodiscard]] bool WouldExceedLimit(uint64_t additional_bytes,
                                      MemoryClass cls) const noexcept;

  // Computes the per-operator OLTP protected floor for `work_mem_bytes`.
  [[nodiscard]] uint64_t OltpProtectedFloor(
      uint64_t work_mem_bytes) const noexcept;

  // Unified resident memory across all 5 tiers.
  [[nodiscard]] uint64_t TotalTrackedBytes() const noexcept {
    return total_tracked_bytes_.load(std::memory_order_relaxed);
  }

  // Query-execution + portal resident bytes (excludes `TXN_WRITE` and
  // `COLUMNAR_CACHE` so idle query-leak checks stay exact).
  [[nodiscard]] uint64_t QueryCurrentBytes() const noexcept;

  [[nodiscard]] uint64_t OltpShieldedBytes() const noexcept {
    return oltp_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t OlapSpillableBytes() const noexcept {
    return olap_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t NonSpillableBytes() const noexcept {
    return non_spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t TxnWriteBytes() const noexcept {
    return txn_write_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t ColumnarCacheBytes() const noexcept {
    return columnar_cache_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t VectorIndexBytes() const noexcept {
    return SidecarIndexBytes(MemoryPoolKind::VECTOR_INDEX);
  }

  [[nodiscard]] uint64_t TextIndexBytes() const noexcept {
    return SidecarIndexBytes(MemoryPoolKind::TEXT_INDEX);
  }

  [[nodiscard]] uint64_t GraphIndexBytes() const noexcept {
    return SidecarIndexBytes(MemoryPoolKind::GRAPH_INDEX);
  }

  [[nodiscard]] uint64_t SpatialIndexBytes() const noexcept {
    return SidecarIndexBytes(MemoryPoolKind::SPATIAL_INDEX);
  }

  [[nodiscard]] uint64_t QueryPeakBytes() const noexcept {
    return query_peak_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint32_t ActiveSpillableGroups() const noexcept {
    return active_spillable_groups_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t MaxQueryMemoryBytes() const noexcept {
    return global_limit_;
  }

  [[nodiscard]] uint64_t OltpShieldBytes() const noexcept {
    return oltp_shield_bytes_;
  }

  [[nodiscard]] uint64_t OlapCapBytes() const noexcept {
    if (global_limit_ == 0) {
      return 0;
    }
    return (global_limit_ > oltp_shield_bytes_)
               ? (global_limit_ - oltp_shield_bytes_)
               : 0u;
  }

  // Effective unified ceiling for `MemoryClass::STANDARD` (and sidecar index)
  // reservations on `total_tracked_bytes_`. Holds back strictly the UNCLAIMED
  // portion of `oltp_shield_bytes_` (`max(0, oltp_shield_bytes_ - cur_oltp)`)
  // so active `OLTP_SHIELDED` bytes are never double-counted against
  // `OlapCapBytes()`, while simultaneously preserving BOTH:
  //   1. `total_tracked_bytes_ <= global_limit_`
  //   2. `non_oltp_bytes <= OlapCapBytes()`
  [[nodiscard]] uint64_t EffectiveStandardTotalCapBytes() const noexcept {
    if (global_limit_ == 0u) {
      return 0u;
    }
    const uint64_t cur_oltp = oltp_bytes_.load(std::memory_order_acquire);
    const uint64_t unclaimed_shield =
        (oltp_shield_bytes_ > cur_oltp) ? (oltp_shield_bytes_ - cur_oltp) : 0u;
    return global_limit_ - unclaimed_shield;
  }

  // Precomputed 85% soft spillable ceiling of `OlapCapBytes()`, initialized
  // once in the constructor using exact overflow-safe integer arithmetic.
  [[nodiscard]] uint64_t OlapSoftCapBytes() const noexcept {
    return olap_soft_cap_;
  }

  [[nodiscard]] uint64_t CurrentElasticCacheBytes() const noexcept {
    return current_elastic_cache_bytes_.load(std::memory_order_relaxed);
  }

  // Returns an instantaneous telemetry snapshot across root and all 5 tiers.
  [[nodiscard]] std::vector<MemoryPoolTierStats> SnapshotTiers() const;

  void RegisterSpillableGroup() noexcept;
  void UnregisterSpillableGroup() noexcept;

  void ResetQueryPeakBytes() noexcept {
    query_peak_bytes_.store(QueryCurrentBytes(), std::memory_order_relaxed);
  }

  [[nodiscard]] static MemoryPoolKind TierForClass(MemoryClass cls,
                                                   bool is_spillable) noexcept;

 private:
  friend class QueryMemoryPool;
  std::atomic<uint64_t>* TierCounter(MemoryPoolKind tier) noexcept;
  std::atomic<uint64_t>* TierPeakCounter(MemoryPoolKind tier) noexcept;
  static uint64_t SaturatingAddVal(uint64_t a, uint64_t b) noexcept;
  static uint64_t SaturatingAdd(std::atomic<uint64_t>* counter,
                                uint64_t bytes) noexcept;
  static uint64_t SaturatingSub(std::atomic<uint64_t>* counter,
                                uint64_t bytes) noexcept;
  static void UpdateMax(std::atomic<uint64_t>& peak,
                        uint64_t candidate) noexcept;
  static uint64_t SteadyNowNs() noexcept;

  void RecordTierAddition(uint64_t bytes, MemoryPoolKind tier,
                          uint64_t known_total) noexcept;
  void ReparentOltpToOlap(uint64_t spillable_bytes,
                          uint64_t non_spillable_bytes) noexcept;
  void MaybeAdjustElasticCache() noexcept;

  // Read-mostly configuration fields placed before padded hot atomics.
  uint64_t global_limit_ = 0;
  uint64_t oltp_shield_bytes_ = 0;
  uint64_t olap_soft_cap_ = 0;

  // Per-tier state for secondary-index sidecar sub-pools (`VECTOR_INDEX`,
  // `TEXT_INDEX`, `GRAPH_INDEX`, `SPATIAL_INDEX`). Each slot owns independent
  // cache-line-aligned counters and a leaf serialization mutex so concurrent
  // builds/loads on one sidecar tier never contend with or overshoot another
  // tier's sub-cap.
  struct alignas(64) SidecarIndexTier {
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint64_t> limit{0};
    std::atomic<uint64_t> peak_bytes{0};
    mutable std::mutex reserve_mu;
  };

  static constexpr size_t kSidecarIndexTierCount = 4;

  [[nodiscard]] static std::optional<size_t> SidecarTierSlot(
      MemoryPoolKind kind) noexcept {
    switch (kind) {
      case MemoryPoolKind::VECTOR_INDEX:
        return size_t{0};
      case MemoryPoolKind::TEXT_INDEX:
        return size_t{1};
      case MemoryPoolKind::GRAPH_INDEX:
        return size_t{2};
      case MemoryPoolKind::SPATIAL_INDEX:
        return size_t{3};
      default:
        return std::nullopt;
    }
  }

  // Independently cache-line-aligned atomic counters (zero false sharing).
  alignas(64) std::atomic<uint64_t> total_tracked_bytes_{0};
  alignas(64) std::atomic<uint64_t> oltp_bytes_{0};
  alignas(64) std::atomic<uint64_t> olap_bytes_{0};
  alignas(64) std::atomic<uint64_t> non_spillable_bytes_{0};
  alignas(64) std::atomic<uint64_t> txn_write_bytes_{0};
  alignas(64) std::atomic<uint64_t> columnar_cache_bytes_{0};

  alignas(64) std::atomic<uint64_t> total_peak_bytes_{0};
  alignas(64) std::atomic<uint64_t> query_peak_bytes_{0};
  alignas(64) std::atomic<uint64_t> oltp_peak_bytes_{0};
  alignas(64) std::atomic<uint64_t> olap_peak_bytes_{0};
  alignas(64) std::atomic<uint64_t> non_spillable_peak_bytes_{0};
  alignas(64) std::atomic<uint64_t> txn_write_peak_bytes_{0};
  alignas(64) std::atomic<uint64_t> columnar_cache_peak_bytes_{0};

  // Unified secondary-index sidecar sub-pools (`VECTOR`, `TEXT`, `GRAPH`,
  // `SPATIAL`).
  std::array<SidecarIndexTier, kSidecarIndexTierCount> sidecar_index_tiers_{};

  alignas(64) std::atomic<uint32_t> active_spillable_groups_{0};

  // Serializes OLTP fast-path vs shield-bypass checks without blocking OLAP.
  mutable std::mutex oltp_reserve_mu_;

  // Elastic BlockCache coordination state.
  std::atomic<bool> has_elastic_hook_{false};
  std::atomic<uint64_t> current_elastic_cache_bytes_{0};
  std::atomic<uint64_t> last_adjust_ns_{0};
  std::atomic<uint64_t> elastic_throttle_ns_{100'000'000ULL};
  std::atomic_flag adjust_lock_ = ATOMIC_FLAG_INIT;
  mutable std::mutex elastic_mu_;
  ElasticCacheConfig elastic_cfg_;
};

// Per-query memory pool owned via `std::shared_ptr<QueryMemoryPool>` on
// execution contexts and suspended portals, supporting thread-safe runtime
// demotion from `OLTP_SHIELDED` to `STANDARD`.
class QueryMemoryPool {
 public:
  QueryMemoryPool(RootMemoryPool* root, MemoryClass initial_class) noexcept;

  QueryMemoryPool(const QueryMemoryPool&) = delete;
  QueryMemoryPool& operator=(const QueryMemoryPool&) = delete;
  QueryMemoryPool(QueryMemoryPool&&) = delete;
  QueryMemoryPool& operator=(QueryMemoryPool&&) = delete;

  [[nodiscard]] RootMemoryPool* root() const noexcept { return root_; }

  [[nodiscard]] MemoryClass mem_class() const noexcept {
    return mem_class_.load(std::memory_order_acquire);
  }

  [[nodiscard]] uint64_t SpillableUsedBytes() const noexcept {
    return spillable_used_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t NonSpillableUsedBytes() const noexcept {
    return non_spillable_used_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t TotalUsedBytes() const noexcept {
    return spillable_used_.load(std::memory_order_relaxed) +
           non_spillable_used_.load(std::memory_order_relaxed);
  }

  // Atomically demotes this query from `OLTP_SHIELDED` to `STANDARD`, moving
  // accumulated spillable and non-spillable usage out of `oltp_bytes_` into
  // `olap_bytes_` and `non_spillable_bytes_` with `TotalTrackedBytes()`
  // unchanged. Idempotent if already `STANDARD`.
  void ReparentToOlap() noexcept;

  // Marks that at least one operator bound to this query has spilled to disk.
  // Observed lock-free by `QueryExecutionBudget` to demote directly to
  // `WorkloadTier::L2_OLAP`.
  void MarkSpilled() noexcept {
    has_spilled_.store(true, std::memory_order_relaxed);
  }

  [[nodiscard]] bool HasSpilled() const noexcept {
    return has_spilled_.load(std::memory_order_relaxed);
  }

 private:
  friend class OperatorMemoryPool;

  RootMemoryPool* root_ = nullptr;
  mutable std::shared_mutex reparent_mu_;
  std::atomic<MemoryClass> mem_class_{MemoryClass::STANDARD};
  std::atomic<uint64_t> spillable_used_{0};
  std::atomic<uint64_t> non_spillable_used_{0};
  std::atomic<bool> has_spilled_{false};
};

// Per-operator RAII memory & spill pool bound to either a `QueryMemoryPool` or
// directly to a `RootMemoryPool`. Non-copyable and non-movable so child
// containers can retain raw `OperatorMemoryPool*` pointers safely.
class OperatorMemoryPool {
 public:
  OperatorMemoryPool(
      std::shared_ptr<QueryMemoryPool> query_pool, uint64_t work_mem_bytes,
      bool is_spillable = true,
      std::shared_ptr<SpillableStageGroup> stage_group = nullptr) noexcept;

  explicit OperatorMemoryPool(
      RootMemoryPool* root = nullptr, uint64_t work_mem_bytes = 0,
      bool is_spillable = true, MemoryClass cls = MemoryClass::STANDARD,
      std::shared_ptr<SpillableStageGroup> stage_group = nullptr) noexcept;

  explicit OperatorMemoryPool(
      std::nullptr_t, uint64_t work_mem_bytes = 0, bool is_spillable = true,
      MemoryClass cls = MemoryClass::STANDARD,
      std::shared_ptr<SpillableStageGroup> stage_group = nullptr) noexcept
      : OperatorMemoryPool(static_cast<RootMemoryPool*>(nullptr),
                           work_mem_bytes, is_spillable, cls,
                           std::move(stage_group)) {}

  ~OperatorMemoryPool() noexcept;

  OperatorMemoryPool(const OperatorMemoryPool&) = delete;
  OperatorMemoryPool& operator=(const OperatorMemoryPool&) = delete;
  OperatorMemoryPool(OperatorMemoryPool&&) = delete;
  OperatorMemoryPool& operator=(OperatorMemoryPool&&) = delete;

  // Attaches a shared `SpillableStageGroup` so sibling workers share one
  // global arbitration slot. Safe before or after bytes are reserved.
  void AttachStageGroup(std::shared_ptr<SpillableStageGroup> group) noexcept;

  // Lazily creates and attaches a `SpillableStageGroup` when bound to a
  // capped `RootMemoryPool` and `is_spillable_ && work_mem_bytes_ > 0`.
  [[nodiscard]] std::shared_ptr<SpillableStageGroup>
  EnsureStageGroup() noexcept;

  // Attempts to reserve `bytes` respecting `EffectiveWorkMemBytes()` (when
  // `is_spillable_ && work_mem_bytes_ > 0`) and `RootMemoryPool::TryReserve`.
  [[nodiscard]] bool TryReserve(uint64_t bytes) noexcept;

  // Attempts to reserve `bytes` as non-spillable memory ignoring `work_mem`,
  // enforcing the root pool's non-spillable / OLTP shield cap.
  [[nodiscard]] bool TryReserveNonSpillable(uint64_t bytes) noexcept;

  // Unconditionally reserves `bytes` (used for forward-progress guarantees).
  void Reserve(uint64_t bytes) noexcept;

  // Releases `bytes` (clamped to `UsedBytes()`) back to parent pools.
  void Release(uint64_t bytes) noexcept;

  // Transfers `bytes` (clamped to `UsedBytes()`) to `dst`, preserving exact
  // tier accounting without inflating `QueryPeakBytes()`.
  void TransferTo(OperatorMemoryPool& dst, uint64_t bytes) noexcept;

  // Returns `true` iff keeping `additional_bytes` would exceed this operator's
  // arbitrated budget or the root ceiling (honoring the protected floor).
  [[nodiscard]] bool ShouldSpill(uint64_t additional_bytes = 0) const noexcept;

  // Current per-member arbitrated working-memory budget (divided across active
  // `stage_group_` members when parallel).
  [[nodiscard]] uint64_t EffectiveWorkMemBytes() const noexcept;

  // Whole-stage arbitrated working-memory budget without dividing by members.
  [[nodiscard]] uint64_t StageWorkMemBytes() const noexcept;

  [[nodiscard]] uint64_t UsedBytes() const noexcept {
    return spillable_used_bytes_.load(std::memory_order_relaxed) +
           non_spillable_used_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t PeakBytes() const noexcept {
    return peak_bytes_.load(std::memory_order_relaxed);
  }

  void RecordSpill(uint64_t raw_bytes, uint64_t disk_bytes,
                   uint32_t runs = 1) noexcept;

  [[nodiscard]] uint32_t SpillCount() const noexcept {
    return spill_count_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t SpilledBytesRaw() const noexcept {
    return spilled_bytes_raw_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t SpilledBytesDisk() const noexcept {
    return spilled_bytes_disk_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] RootMemoryPool* Root() const noexcept { return root_; }

  [[nodiscard]] const std::shared_ptr<QueryMemoryPool>& QueryPool()
      const noexcept {
    return query_pool_;
  }

  [[nodiscard]] MemoryClass MemClass() const noexcept {
    return (query_pool_ != nullptr) ? query_pool_->mem_class() : static_class_;
  }

  [[nodiscard]] bool IsSpillable() const noexcept { return is_spillable_; }

  [[nodiscard]] uint64_t WorkMemBytes() const noexcept {
    return work_mem_bytes_;
  }

  [[nodiscard]] const std::shared_ptr<SpillableStageGroup>& StageGroup()
      const noexcept {
    return stage_group_;
  }

 private:
  [[nodiscard]] bool IsSpillableTracked() const noexcept {
    return root_ != nullptr && root_->MaxQueryMemoryBytes() > 0 &&
           is_spillable_ && work_mem_bytes_ > 0;
  }

  [[nodiscard]] uint64_t ProtectedFloorBytes(
      MemoryClass cls, uint64_t additional_bytes = 0) const noexcept;
  [[nodiscard]] uint64_t EffectiveWorkMemBytesForClass(
      MemoryClass cls) const noexcept;

  void AttachStageGroupLocked(
      std::shared_ptr<SpillableStageGroup> group) noexcept;
  void MaybeRegisterSpillableLocked() noexcept;
  void MaybeUnregisterSpillableLocked() noexcept;
  void RecordPeakLocked(uint64_t total_used) noexcept;

  static void UpdateQueryPoolCounter(std::atomic<uint64_t>* counter,
                                     uint64_t delta, bool add) noexcept;

  RootMemoryPool* root_ = nullptr;
  std::shared_ptr<QueryMemoryPool> query_pool_;
  uint64_t work_mem_bytes_ = 0;
  bool is_spillable_ = true;
  MemoryClass static_class_ = MemoryClass::STANDARD;
  std::shared_ptr<SpillableStageGroup> stage_group_;

  mutable std::mutex op_mu_;
  std::atomic<uint64_t> spillable_used_bytes_{0};
  std::atomic<uint64_t> non_spillable_used_bytes_{0};
  std::atomic<uint64_t> peak_bytes_{0};
  std::atomic<uint64_t> spilled_bytes_raw_{0};
  std::atomic<uint64_t> spilled_bytes_disk_{0};
  std::atomic<uint32_t> spill_count_{0};
  bool registered_spillable_ = false;
};

// RAII owned byte buffer backed by an `OperatorMemoryPool*` that bills exact
// allocated capacity via `Status` (`SqlState::OUT_OF_MEMORY` on failure, zero
// exceptions) and releases remaining bytes on shrink, reset, or destruction.
class TrackedByteBuffer {
 public:
  explicit TrackedByteBuffer(OperatorMemoryPool* pool = nullptr) noexcept
      : pool_(pool) {}

  ~TrackedByteBuffer() noexcept { Reset(); }

  TrackedByteBuffer(const TrackedByteBuffer&) = delete;
  TrackedByteBuffer& operator=(const TrackedByteBuffer&) = delete;

  TrackedByteBuffer(TrackedByteBuffer&& other) noexcept;
  TrackedByteBuffer& operator=(TrackedByteBuffer&& other) noexcept;

  // Ensures `capacity() >= n`, reserving any capacity delta against `pool_`
  // (`Reserve` when `force == true`, else `TryReserve`/`TryReserveNonSpillable`).
  // On failure, leaves prior contents and capacity intact with zero leak.
  [[nodiscard]] Status Reserve(size_t n, bool force = false);

  // Resizes logical `size()` to `n`, growing capacity via `Reserve(n, force)`
  // when needed and zero-initializing any newly exposed trailing bytes.
  [[nodiscard]] Status Resize(size_t n, bool force = false);

  // Shrinks allocated capacity down to `max(size(), max_keep)` and releases
  // the freed byte delta back to `pool_`.
  void ShrinkToFit(size_t max_keep = 0) noexcept;

  // Rebinds this buffer to `new_pool`, transferring any already-allocated
  // capacity between pools without inflating `QueryPeakBytes()`.
  void RebindPool(OperatorMemoryPool* new_pool) noexcept;

  // Frees the backing buffer and releases all tracked capacity to `pool_`.
  void Reset() noexcept;

  [[nodiscard]] uint8_t* data() noexcept { return data_.get(); }
  [[nodiscard]] const uint8_t* data() const noexcept { return data_.get(); }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] OperatorMemoryPool* pool() const noexcept { return pool_; }

 private:
  OperatorMemoryPool* pool_ = nullptr;
  std::unique_ptr<uint8_t[]> data_;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

// Move-only RAII reservation guard for variable-layout containers, ensuring
// tracked bytes are released deterministically on early return or error.
class TrackedReservation {
 public:
  explicit TrackedReservation(OperatorMemoryPool* pool = nullptr) noexcept
      : pool_(pool) {}

  ~TrackedReservation() noexcept { Reset(); }

  TrackedReservation(const TrackedReservation&) = delete;
  TrackedReservation& operator=(const TrackedReservation&) = delete;

  TrackedReservation(TrackedReservation&& other) noexcept;
  TrackedReservation& operator=(TrackedReservation&& other) noexcept;

  // Attempts to reserve `bytes` (`TryReserve` or `TryReserveNonSpillable`
  // according to `pool_->IsSpillable()`), returning `53200` on cap overflow.
  [[nodiscard]] Status TryAdd(uint64_t bytes);

  // Unconditionally accounts for `bytes` on `pool_`.
  void ForceAdd(uint64_t bytes) noexcept;

  // Releases `bytes` (clamped to `reserved_bytes()`) back to `pool_`.
  void Release(uint64_t bytes) noexcept;

  // Releases all remaining reserved bytes back to `pool_`.
  void Reset() noexcept;

  [[nodiscard]] uint64_t reserved_bytes() const noexcept {
    return reserved_bytes_;
  }
  [[nodiscard]] OperatorMemoryPool* pool() const noexcept { return pool_; }

 private:
  OperatorMemoryPool* pool_ = nullptr;
  uint64_t reserved_bytes_ = 0;
};

}  // namespace rocksql
