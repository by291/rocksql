#pragma once

// =============================================================================
// execution/memory_manager.hpp — Query Memory Manager & Per-Operator Tracker
// =============================================================================
//
// Provides two-tier memory governance for buffering/blocking query operators
// (`Sort`, `TopN`, `Distinct`, `HashAgg`, `HashJoin`, `NestedLoopJoin`, etc.):
//
//   1. `MemoryManager` (Database-wide):
//      Lock-free atomic accounting of total resident operator memory across all
//      concurrent sessions, enforcing an optional instance-wide soft ceiling
//      (`DbConfig::max_query_memory_bytes`, 0 = unlimited).
//
//   2. `MemoryTracker` (Per-operator RAII budget):
//      Tracks a single operator's resident memory (`used_bytes_`, `peak_bytes_`)
//      and spill telemetry (`spilled_bytes_`, `spill_count_`) against both the
//      session's `work_mem` limit and the instance-wide `MemoryManager` limit.
//      Automatically releases any residual reservation on destruction so early
//      `LIMIT` termination, query cancellation (`57014`), or runtime errors
//      never leak memory accounting.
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

namespace rocksql {

// Instance-wide lock-free memory manager owned by `Database`.
//
// Splits resident accounting into two independent atomic buckets
// (`spillable_bytes_` for operators with `work_mem_bytes > 0` and
// `non_spillable_bytes_` for non-spillable buffers such as `QueryResultSink`
// and materialized `Portal`s) plus `active_spillable_trackers_`, enabling
// wait-free cooperative dynamic budget arbitration when
// `max_query_memory_bytes_ > 0` with zero overhead when `0`.
class MemoryManager {
 public:
  // Guaranteed minimum arbitrated working budget (`64 KiB`, safely above one
  // minimum `TupleDataCollection` data + heap block pair) so cooperative
  // tightening never returns `0` (`UNLIMITED`) or triggers 1-row spill thrash.
  static constexpr uint64_t kMinArbitratedWorkMemBytes = 64ULL * 1024ULL;

  // Constructs a memory manager with an optional global query memory budget
  // (`0` means no instance-wide cap; per-operator `work_mem` still applies).
  explicit MemoryManager(uint64_t max_query_memory_bytes = 0) noexcept;

  MemoryManager(const MemoryManager&) = delete;
  MemoryManager& operator=(const MemoryManager&) = delete;
  MemoryManager(MemoryManager&&) = delete;
  MemoryManager& operator=(MemoryManager&&) = delete;

  // Attempts to atomically reserve `bytes` without exceeding
  // `max_query_memory_bytes_` (when non-zero). Returns `true` and updates
  // `peak_bytes_` on success; leaves counters unchanged on failure.
  [[nodiscard]] bool TryReserve(uint64_t bytes,
                                bool is_spillable = false) noexcept;

  // Unconditionally accounts for `bytes` already committed by an operator
  // (e.g., an unavoidable minimum block allocation) and updates `peak_bytes_`.
  void ForceReserve(uint64_t bytes, bool is_spillable = false) noexcept;

  // Releases `bytes` back to the global pool using saturating subtraction.
  void Release(uint64_t bytes, bool is_spillable = false) noexcept;

  // Moves `bytes` between `spillable_bytes_` and `non_spillable_bytes_`
  // without changing `CurrentBytes()` or inflating `PeakBytes()`.
  void TransferCategoryBytes(uint64_t bytes, bool from_spillable,
                             bool to_spillable) noexcept;

  // Registers / unregisters an active spillable `MemoryTracker` (called
  // strictly on `0 -> >0` and `>0 -> 0` transitions when
  // `max_query_memory_bytes_ > 0`).
  void RegisterSpillableTracker() noexcept;
  void UnregisterSpillableTracker() noexcept;

  // Computes the cooperative dynamic working-memory budget for a spillable
  // operator configured with `work_mem_bytes` and currently holding
  // `self_used_bytes`. Always returns a value in `[min(W, 64 KiB), W]` when
  // `work_mem_bytes > 0` (never `0`), and returns `work_mem_bytes` verbatim
  // with zero extra work when `max_query_memory_bytes_ == 0`.
  [[nodiscard]] uint64_t ComputeArbitratedBudget(
      uint64_t work_mem_bytes, uint64_t self_used_bytes = 0) const noexcept;

  // Returns `true` iff reserving `additional_bytes` on top of current global
  // usage would exceed `max_query_memory_bytes_` (always `false` when `0`).
  [[nodiscard]] bool WouldExceedLimit(
      uint64_t additional_bytes = 0) const noexcept;

  [[nodiscard]] uint64_t CurrentBytes() const noexcept {
    return spillable_bytes_.load(std::memory_order_relaxed) +
           non_spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t SpillableBytes() const noexcept {
    return spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t NonSpillableBytes() const noexcept {
    return non_spillable_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint32_t ActiveSpillableTrackers() const noexcept {
    return active_spillable_trackers_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t PeakBytes() const noexcept {
    return peak_bytes_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t MaxQueryMemoryBytes() const noexcept {
    return max_query_memory_bytes_;
  }

  // Resets the high-water mark to the current resident usage (for tests).
  void ResetPeakBytes() noexcept {
    peak_bytes_.store(CurrentBytes(), std::memory_order_relaxed);
  }

 private:
  void UpdatePeak(uint64_t candidate) noexcept;
  static uint64_t SaturatingAdd(std::atomic<uint64_t>* counter,
                                uint64_t bytes) noexcept;
  static void SaturatingSub(std::atomic<uint64_t>* counter,
                            uint64_t bytes) noexcept;

  uint64_t max_query_memory_bytes_ = 0;
  std::atomic<uint64_t> spillable_bytes_{0};
  std::atomic<uint64_t> non_spillable_bytes_{0};
  std::atomic<uint32_t> active_spillable_trackers_{0};
  std::atomic<uint64_t> peak_bytes_{0};
};

// Per-operator RAII memory & spill tracker bound to a single `work_mem` budget
// and an optional global `MemoryManager`.
class MemoryTracker {
 public:
  explicit MemoryTracker(MemoryManager* manager = nullptr,
                         uint64_t work_mem_bytes = 0) noexcept
      : manager_(manager), work_mem_bytes_(work_mem_bytes) {}

  ~MemoryTracker() noexcept;

  MemoryTracker(const MemoryTracker&) = delete;
  MemoryTracker& operator=(const MemoryTracker&) = delete;
  MemoryTracker(MemoryTracker&&) = delete;
  MemoryTracker& operator=(MemoryTracker&&) = delete;

  // Accounts for `bytes` of newly allocated resident memory in this operator
  // and propagates the reservation to the parent `MemoryManager` (if any).
  void Reserve(uint64_t bytes) noexcept;

  // Attempts to reserve `bytes` respecting both `EffectiveWorkMemBytes()`
  // (when `work_mem_bytes_ > 0`) and `MemoryManager::TryReserve` (when
  // non-null). Returns `false` with zero state mutation if either limit would
  // be exceeded.
  [[nodiscard]] bool TryReserve(uint64_t bytes) noexcept;

  // Releases `bytes` of freed resident memory (clamped to `used_bytes_`) and
  // returns them to the parent `MemoryManager`.
  void Release(uint64_t bytes) noexcept;

  // Transfers `bytes` (clamped to `used_bytes_`) to `dst`. When both trackers
  // share the same `MemoryManager`, updates per-tracker usage and spillability
  // categories in place with ZERO `PeakBytes()` doubling.
  void TransferBytesTo(MemoryTracker* dst, uint64_t bytes) noexcept;

  // Records a spill event: actual on-disk bytes written (`bytes`), run/file
  // count (`runs`), and optional logical pre-compression bytes
  // (`uncompressed_bytes`; defaults to `bytes` when `0`).
  void RecordSpill(uint64_t bytes, uint32_t runs = 1,
                   uint64_t uncompressed_bytes = 0) noexcept;

  // Returns the current cooperative effective working-memory budget for this
  // tracker (`work_mem_bytes_` verbatim when `manager_ == nullptr`,
  // `max_query_memory_bytes_ == 0`, or `work_mem_bytes_ == 0`).
  [[nodiscard]] uint64_t EffectiveWorkMemBytes() const noexcept;

  // Returns `true` iff keeping `additional_bytes` in RAM would exceed either
  // this operator's `EffectiveWorkMemBytes()` budget or the instance-wide
  // `MemoryManager::max_query_memory_bytes_` ceiling (while honoring the
  // guaranteed `min_floor` to prevent 1-row spill thrash).
  [[nodiscard]] bool ShouldSpill(uint64_t additional_bytes = 0) const noexcept;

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

  void MaybeRegisterSpillable() noexcept;
  void MaybeUnregisterSpillable() noexcept;

  MemoryManager* manager_ = nullptr;
  uint64_t work_mem_bytes_ = 0;
  uint64_t used_bytes_ = 0;
  uint64_t peak_bytes_ = 0;
  uint64_t spilled_bytes_ = 0;
  uint64_t spilled_uncompressed_bytes_ = 0;
  uint32_t spill_count_ = 0;
  bool registered_spillable_ = false;
};

}  // namespace rocksql
