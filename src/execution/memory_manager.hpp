#pragma once

// =============================================================================
// execution/memory_manager.hpp — Unified Query Memory Manager & Operator Tracker
// =============================================================================
//
// Provides HTAP-aware, cache-line-aligned global memory governance across
// blocking query operators (`Sort`, `TopN`, `Distinct`, `HashAgg`, `HashJoin`,
// `Window`, `CTE`, `MergeJoin`, `RangeJoin`, `SetOp`, `DmlTargetPkSet`),
// non-spillable buffers (`QueryResultSink`, `Portal`, `SubqueryExecCache`), and
// live `TxnWriteBuffer` resident memory:
//
//   1. `MemoryManager` (Database-wide):
//      Splits resident query memory into three disjoint `alignas(64)` atomic
//      buckets (`olap_spillable_bytes_`, `oltp_shielded_bytes_`,
//      `non_spillable_bytes_`) plus an independent `TxnWriteMemoryCounter`
//      shared with the transaction layer. Disjoint single-atomic updates
//      eliminate both cache-line false sharing and cross-bucket TOCTOU races.
//
//      - `CurrentBytes()` = `olap_spillable_bytes_ + oltp_shielded_bytes_ +
//        non_spillable_bytes_` (strictly query-execution & portal RAM).
//      - `TxnWriteBytes()` = live resident `TxnWriteBuffer` bytes across open
//        transactions.
//      - `TotalTrackedBytes()` = `CurrentBytes() + TxnWriteBytes()` (unified
//        pressure signal used for cooperative arbitration and ceiling checks).
//
//   2. `SpillableStageGroup` (Per-stage parallel arbitration token):
//      Binds a parallel coordinator `MemoryTracker` and all of its worker /
//      radix-partition child trackers to ONE arbitration slot in
//      `MemoryManager::active_spillable_trackers_`, preventing an 8-worker OLAP
//      stage from shrinking concurrent OLTP sessions' fair share by 8x while
//      still dividing the stage's budget across its active worker members.
//
//   3. `MemoryTracker` (Per-operator RAII budget):
//      Tracks resident bytes, peak bytes, and spill telemetry against
//      `work_mem`, `MemoryClass` (`STANDARD` vs `OLTP_SHIELDED`), optional
//      `SpillableStageGroup`, and the instance-wide `MemoryManager` ceiling.
//      Automatically releases all residual reservations on destruction.
//
// Ownership Invariant:
//   `MemoryTracker` is non-copyable and non-movable so child containers
//   (`TupleDataCollection`, `LinearProbingHashTable`) may safely hold a raw
//   `MemoryTracker*`. Always declare `MemoryTracker` BEFORE its child
//   containers inside an operator state struct so child destructors release
//   their tracked bytes while the tracker is still alive.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

#include "common/memory_accounting.hpp"

namespace rocksql {

// Workload isolation class attached to a `MemoryTracker`.
//   - `STANDARD`: heavy OLAP or default operators; cooperatively spill before
//     consuming `MemoryManager::oltp_shield_bytes_`.
//   - `OLTP_SHIELDED`: light non-OLAP queries shielded up to
//     `kMaxOltpProtectedFloorBytes` (capped by `oltp_shield_bytes_`) so
//     concurrent OLAP storms do not force tiny OLTP `TopN` / `MultiIndexScan`
//     / `HashAgg` operators to spill or fall back to `SeqScan`.
enum class MemoryClass : uint8_t {
  STANDARD = 0,
  OLTP_SHIELDED = 1,
};

// Disjoint resident accounting bucket inside `MemoryManager`.
enum class MemoryBucket : uint8_t {
  OLAP_SPILLABLE = 0,
  OLTP_SHIELDED = 1,
  NON_SPILLABLE = 2,
};

class MemoryManager;

// Shared stage-level token binding a coordinator `MemoryTracker` and all of
// its parallel worker / partition child trackers to a single arbitration slot
// in `MemoryManager::active_spillable_trackers_`.
//
// Concurrency invariant: steady-state activations (`active_members >= 1`) and
// deactivations (`active_members >= 2`) run completely lock-free via CAS; only
// `0 <-> 1` boundary transitions acquire `edge_mu` so `RegisterSpillableTracker`
// and `UnregisterSpillableTracker` match the `active_members` state machine
// atomically with zero lost decrements or transient 0-dips.
struct SpillableStageGroup {
  explicit SpillableStageGroup(MemoryManager* mgr) noexcept : manager(mgr) {}

  MemoryManager* manager = nullptr;
  mutable std::mutex edge_mu;
  alignas(64) std::atomic<uint32_t> active_members{0};

  [[nodiscard]] uint32_t ActiveMemberCount() const noexcept {
    return active_members.load(std::memory_order_relaxed);
  }

  void OnMemberActivate() noexcept;
  void OnMemberDeactivate() noexcept;
};

// Instance-wide lock-free memory manager owned by `Database`.
class MemoryManager {
 public:
  // Guaranteed minimum arbitrated working budget (`64 KiB`, safely above one
  // minimum `TupleDataCollection` data + heap block pair) so cooperative
  // tightening never returns `0` (`UNLIMITED`) or triggers 1-row spill thrash.
  static constexpr uint64_t kMinArbitratedWorkMemBytes = 64ULL * 1024ULL;

  // Per-operator protected RAM floor for `OLTP_SHIELDED` queries (`512 KiB`),
  // further bounded by each tracker's `work_mem` and `oltp_shield_bytes_`.
  static constexpr uint64_t kMaxOltpProtectedFloorBytes = 512ULL * 1024ULL;

  // Maximum instance-wide OLTP shield reserve automatically carved out of
  // `max_query_memory_bytes_` (`16 MiB`).
  static constexpr uint64_t kMaxOltpShieldReserveBytes =
      16ULL * 1024ULL * 1024ULL;

  // Constructs a memory manager with an optional global query memory ceiling
  // (`0` = unlimited) and an optional reserved OLTP shield slice (`0` = disabled,
  // preserving exact legacy single-pool arbitration math for unit tests).
  explicit MemoryManager(uint64_t max_query_memory_bytes = 0,
                         uint64_t oltp_shield_bytes = 0) noexcept;

  MemoryManager(const MemoryManager&) = delete;
  MemoryManager& operator=(const MemoryManager&) = delete;
  MemoryManager(MemoryManager&&) = delete;
  MemoryManager& operator=(MemoryManager&&) = delete;

  // Attempts to atomically reserve `bytes` in `bucket`.
  //   - `OLAP_SPILLABLE`: enforces `TotalTrackedBytes() + bytes <= olap_cap`.
  //   - `OLTP_SHIELDED`: enforces `TotalTrackedBytes() + bytes <= global_cap`,
  //     or (when `allow_oltp_shield_bypass` is true) succeeds strictly within
  //     `oltp_shielded_bytes_ + bytes <= oltp_shield_bytes_`.
  //   - `NON_SPILLABLE`: enforces `TotalTrackedBytes() + bytes <= global_cap`.
  [[nodiscard]] bool TryReserve(uint64_t bytes, MemoryBucket bucket,
                                bool allow_oltp_shield_bypass = false) noexcept;

  // Backward-compatible overload mapping `is_spillable` to `OLAP_SPILLABLE` vs
  // `NON_SPILLABLE`.
  [[nodiscard]] bool TryReserve(uint64_t bytes,
                                bool is_spillable = false) noexcept {
    return TryReserve(bytes,
                      is_spillable ? MemoryBucket::OLAP_SPILLABLE
                                   : MemoryBucket::NON_SPILLABLE,
                      /*allow_oltp_shield_bypass=*/false);
  }

  // Reserves `bytes` in `NON_SPILLABLE` enforcing ONLY the non-spillable hard
  // ceiling (`non_spillable_bytes_ + bytes <= hard_cap`) so concurrent
  // spillable OLAP usage never causes spurious `53200` OOM failures on small
  // result/cache buffers while runaway non-spillable buffers are strictly
  // bounded. When `max_query_memory_bytes_ == 0`, always succeeds.
  [[nodiscard]] bool TryReserveNonSpillable(
      uint64_t bytes, bool oltp_tiny_grace = false) noexcept;

  // Unconditionally accounts for `bytes` already committed by an operator and
  // updates `peak_bytes_`.
  void ForceReserve(uint64_t bytes, MemoryBucket bucket) noexcept;
  void ForceReserve(uint64_t bytes, bool is_spillable = false) noexcept {
    ForceReserve(bytes, is_spillable ? MemoryBucket::OLAP_SPILLABLE
                                     : MemoryBucket::NON_SPILLABLE);
  }

  // Releases `bytes` from `bucket` using saturating subtraction.
  void Release(uint64_t bytes, MemoryBucket bucket) noexcept;
  void Release(uint64_t bytes, bool is_spillable = false) noexcept {
    Release(bytes, is_spillable ? MemoryBucket::OLAP_SPILLABLE
                                : MemoryBucket::NON_SPILLABLE);
  }

  // Moves `bytes` between two disjoint buckets without changing
  // `CurrentBytes()` or inflating `PeakBytes()`.
  void TransferCategoryBytes(uint64_t bytes, MemoryBucket from,
                             MemoryBucket to) noexcept;
  void TransferCategoryBytes(uint64_t bytes, bool from_spillable,
                             bool to_spillable) noexcept {
    TransferCategoryBytes(
        bytes,
        from_spillable ? MemoryBucket::OLAP_SPILLABLE
                       : MemoryBucket::NON_SPILLABLE,
        to_spillable ? MemoryBucket::OLAP_SPILLABLE
                     : MemoryBucket::NON_SPILLABLE);
  }

  // Registers / unregisters an active spillable stage slot (called strictly on
  // `0 -> >0` and `>0 -> 0` transitions when `max_query_memory_bytes_ > 0`).
  void RegisterSpillableTracker() noexcept;
  void UnregisterSpillableTracker() noexcept;

  // Computes the cooperative dynamic working-memory budget for a spillable
  // operator stage configured with `work_mem_bytes`.
  //   - `STANDARD`: arbitrates against `olap_cap = global_cap - oltp_shield_bytes_`,
  //     tightening cleanly before touching the OLTP shield headroom.
  //   - `OLTP_SHIELDED`: arbitrates against full `global_cap` with protected
  //     floor `min(work_mem, 512 KiB, max(64 KiB, oltp_shield_bytes_))` while
  //     aggregate OLTP shielded usage stays within `oltp_shield_bytes_`.
  [[nodiscard]] uint64_t ComputeArbitratedBudget(
      uint64_t work_mem_bytes, uint64_t self_used_bytes = 0,
      MemoryClass mem_class = MemoryClass::STANDARD) const noexcept;

  // Returns `true` iff adding `additional_bytes` on top of
  // `TotalTrackedBytes()` would exceed the effective ceiling for `mem_class`
  // (`olap_cap` for `STANDARD` when `oltp_shield_bytes_ > 0`, `global_cap` for
  // `OLTP_SHIELDED`). Always returns `false` when `max_query_memory_bytes_ == 0`.
  [[nodiscard]] bool WouldExceedLimit(
      uint64_t additional_bytes = 0,
      MemoryClass mem_class = MemoryClass::STANDARD) const noexcept;

  // Query-execution + materialized-portal resident bytes (strictly excludes
  // `TxnWriteBytes()` to preserve legacy query-leak assertion semantics).
  [[nodiscard]] uint64_t CurrentBytes() const noexcept {
    return olap_spillable_bytes_.load(std::memory_order_relaxed) +
           oltp_shielded_bytes_.load(std::memory_order_relaxed) +
           non_spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t SpillableBytes() const noexcept {
    return olap_spillable_bytes_.load(std::memory_order_relaxed) +
           oltp_shielded_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t OlapSpillableBytes() const noexcept {
    return olap_spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t OltpShieldedBytes() const noexcept {
    return oltp_shielded_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t NonSpillableBytes() const noexcept {
    return non_spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t TxnWriteBytes() const noexcept {
    return (txn_write_counter_ != nullptr) ? txn_write_counter_->Load() : 0u;
  }

  // Unified resident memory across query execution, materialized portals, and
  // active transaction write buffers.
  [[nodiscard]] uint64_t TotalTrackedBytes() const noexcept;

  [[nodiscard]] uint32_t ActiveSpillableTrackers() const noexcept {
    return active_spillable_trackers_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t PeakBytes() const noexcept {
    return peak_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t MaxQueryMemoryBytes() const noexcept {
    return max_query_memory_bytes_;
  }

  [[nodiscard]] uint64_t OltpShieldBytes() const noexcept {
    return oltp_shield_bytes_;
  }

  [[nodiscard]] const std::shared_ptr<TxnWriteMemoryCounter>&
  txn_write_counter() const noexcept {
    return txn_write_counter_;
  }

  // Resets the high-water mark to the current resident usage (for tests).
  void ResetPeakBytes() noexcept {
    peak_bytes_.store(CurrentBytes(), std::memory_order_relaxed);
  }

  // Computes the per-operator OLTP protected floor for a given `work_mem_bytes`.
  [[nodiscard]] uint64_t OltpProtectedFloor(
      uint64_t work_mem_bytes) const noexcept;

 private:
  [[nodiscard]] std::atomic<uint64_t>* BucketCounter(
      MemoryBucket bucket) noexcept;
  [[nodiscard]] uint64_t OtherBucketsSum(MemoryBucket exclude) const noexcept;
  [[nodiscard]] uint64_t EffectiveCapForClass(
      MemoryClass mem_class) const noexcept;
  void UpdatePeak(uint64_t candidate) noexcept;
  static uint64_t SaturatingAddVal(uint64_t a, uint64_t b) noexcept;
  static uint64_t SaturatingAdd(std::atomic<uint64_t>* counter,
                                uint64_t bytes) noexcept;
  static void SaturatingSub(std::atomic<uint64_t>* counter,
                            uint64_t bytes) noexcept;

  // Read-mostly configuration fields placed before padded hot atomics.
  uint64_t max_query_memory_bytes_ = 0;
  uint64_t oltp_shield_bytes_ = 0;
  std::shared_ptr<TxnWriteMemoryCounter> txn_write_counter_;

  // Independently cache-line-aligned hot atomic counters (zero false sharing).
  alignas(64) std::atomic<uint64_t> olap_spillable_bytes_{0};
  alignas(64) std::atomic<uint64_t> oltp_shielded_bytes_{0};
  alignas(64) std::atomic<uint64_t> non_spillable_bytes_{0};
  alignas(64) std::atomic<uint32_t> active_spillable_trackers_{0};
  alignas(64) std::atomic<uint64_t> peak_bytes_{0};
};

// Per-operator RAII memory & spill tracker bound to a single `work_mem` budget,
// `MemoryClass`, optional parallel `SpillableStageGroup`, and `MemoryManager`.
class MemoryTracker {
 public:
  explicit MemoryTracker(
      MemoryManager* manager = nullptr, uint64_t work_mem_bytes = 0,
      MemoryClass mem_class = MemoryClass::STANDARD,
      std::shared_ptr<SpillableStageGroup> stage_group = nullptr) noexcept
      : manager_(manager),
        work_mem_bytes_(work_mem_bytes),
        mem_class_(mem_class),
        stage_group_(std::move(stage_group)) {}

  ~MemoryTracker() noexcept;

  MemoryTracker(const MemoryTracker&) = delete;
  MemoryTracker& operator=(const MemoryTracker&) = delete;
  MemoryTracker(MemoryTracker&&) = delete;
  MemoryTracker& operator=(MemoryTracker&&) = delete;

  // Attaches a shared `SpillableStageGroup` to this tracker so it shares a
  // single global arbitration slot with sibling parallel workers/partitions.
  // Safe whether called before or after bytes have been reserved (migrates an
  // existing standalone slot into the group without dipping to 0).
  void AttachStageGroup(std::shared_ptr<SpillableStageGroup> group) noexcept;

  // Lazily creates (if not already attached) and returns the shared
  // `SpillableStageGroup` for this stage (`nullptr` when `manager_ == nullptr`
  // or `work_mem_bytes_ == 0`). Zero allocation on single-threaded operators.
  // Precondition: MUST be called strictly on the single coordinator thread
  // before launching parallel workers (never concurrently across threads).
  [[nodiscard]] std::shared_ptr<SpillableStageGroup>
  EnsureStageGroup() noexcept;

  // Accounts for `bytes` of newly allocated resident memory in this operator
  // and propagates the reservation to the parent `MemoryManager` (if any).
  void Reserve(uint64_t bytes) noexcept;

  // Attempts to reserve `bytes` respecting both `EffectiveWorkMemBytes()`
  // (when `work_mem_bytes_ > 0`) and `MemoryManager::TryReserve` (honoring
  // OLTP shield headroom when `mem_class_ == OLTP_SHIELDED`). Returns `false`
  // with zero state mutation if either limit would be exceeded.
  [[nodiscard]] bool TryReserve(uint64_t bytes) noexcept;

  // Attempts to reserve `bytes` for a non-spillable buffer (`work_mem_bytes_ ==
  // 0`) enforcing `MemoryManager::TryReserveNonSpillable()`. Returns `false`
  // with zero state mutation when the non-spillable ceiling would be exceeded.
  [[nodiscard]] bool TryReserveNonSpillable(uint64_t bytes) noexcept;

  // Releases `bytes` of freed resident memory (clamped to `used_bytes_`) and
  // returns them to the parent `MemoryManager`.
  void Release(uint64_t bytes) noexcept;

  // Transfers `bytes` (clamped to `used_bytes_`) to `dst`. When both trackers
  // share the same `MemoryManager`, updates per-tracker usage and disjoint
  // bucket totals in place with ZERO `PeakBytes()` doubling.
  void TransferBytesTo(MemoryTracker* dst, uint64_t bytes) noexcept;

  // Records a spill event: actual on-disk bytes written (`bytes`), run/file
  // count (`runs`), and optional logical pre-compression bytes
  // (`uncompressed_bytes`; defaults to `bytes` when `0`).
  void RecordSpill(uint64_t bytes, uint32_t runs = 1,
                   uint64_t uncompressed_bytes = 0) noexcept;

  // Returns the current cooperative effective working-memory budget for this
  // tracker, automatically dividing a parallel stage's fair share across all
  // active members of `stage_group_` so `W` workers never overshoot `W * pool`.
  [[nodiscard]] uint64_t EffectiveWorkMemBytes() const noexcept;

  // Returns the whole-stage arbitrated working-memory budget WITHOUT dividing
  // by `stage_group_->ActiveMemberCount()`. Used by parallel combine stages
  // (`SortSink::CombineAndFinalizeParallel`, `HashJoinBuildSink`, `TopNSink`)
  // comparing the stage-wide aggregate across all workers against one stage
  // share.
  [[nodiscard]] uint64_t StageWorkMemBytes() const noexcept;

  // Returns `true` iff keeping `additional_bytes` in RAM would exceed either
  // this operator's `EffectiveWorkMemBytes()` budget or the instance-wide
  // ceiling (while honoring the guaranteed OLAP/OLTP protected floor).
  [[nodiscard]] bool ShouldSpill(uint64_t additional_bytes = 0) const noexcept;

  [[nodiscard]] MemoryBucket Bucket() const noexcept {
    if (work_mem_bytes_ == 0) {
      return MemoryBucket::NON_SPILLABLE;
    }
    return (mem_class_ == MemoryClass::OLTP_SHIELDED)
               ? MemoryBucket::OLTP_SHIELDED
               : MemoryBucket::OLAP_SPILLABLE;
  }

  [[nodiscard]] MemoryClass mem_class() const noexcept { return mem_class_; }
  [[nodiscard]] const std::shared_ptr<SpillableStageGroup>& stage_group()
      const noexcept {
    return stage_group_;
  }
  [[nodiscard]] uint64_t used_bytes() const noexcept { return used_bytes_; }
  [[nodiscard]] uint64_t peak_bytes() const noexcept { return peak_bytes_; }
  [[nodiscard]] uint64_t spilled_bytes() const noexcept {
    return spilled_bytes_;
  }
  [[nodiscard]] uint64_t spilled_uncompressed_bytes() const noexcept {
    return spilled_uncompressed_bytes_;
  }
  [[nodiscard]] uint32_t spill_count() const noexcept { return spill_count_; }
  [[nodiscard]] uint64_t work_mem_bytes() const noexcept {
    return work_mem_bytes_;
  }
  [[nodiscard]] MemoryManager* manager() const noexcept { return manager_; }

 private:
  [[nodiscard]] bool IsSpillableTracked() const noexcept {
    return manager_ != nullptr && work_mem_bytes_ > 0;
  }

  // Returns the guaranteed floor for this tracker (respecting `OLTP_SHIELDED`
  // headroom and dividing cleanly across active `stage_group_` members).
  [[nodiscard]] uint64_t ProtectedFloorBytes(
      uint64_t additional_bytes = 0) const noexcept;

  void MaybeRegisterSpillable() noexcept;
  void MaybeUnregisterSpillable() noexcept;

  MemoryManager* manager_ = nullptr;
  uint64_t work_mem_bytes_ = 0;
  MemoryClass mem_class_ = MemoryClass::STANDARD;
  std::shared_ptr<SpillableStageGroup> stage_group_;
  uint64_t used_bytes_ = 0;
  uint64_t peak_bytes_ = 0;
  uint64_t spilled_bytes_ = 0;
  uint64_t spilled_uncompressed_bytes_ = 0;
  uint32_t spill_count_ = 0;
  bool registered_spillable_ = false;
};

}  // namespace rocksql
