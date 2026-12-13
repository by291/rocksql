#pragma once

// =============================================================================
// runtime/resource/workload_budget.hpp — Runtime MLFQ Demotion & Cooperative Yield Budget
// =============================================================================
//
// Tracks cumulative per-query execution cost (`scanned_rows_`, `cpu_ns_`, and
// spill transitions) across operators, parallel workers, and streaming portal
// batches, driving monotonic runtime tier demotion:
//
//   WorkloadTier::L0_OLTP
//       --[cpu >= 5ms OR rows >= 4,096]--> WorkloadTier::L1_INTERACTIVE
//                                          + QueryMemoryPool::ReparentToOlap()
//                                          + SessionActivity::SetWorkloadTier()
//       --[cpu >= 25ms OR rows >= 65,536 OR spill]--> WorkloadTier::L2_OLAP
//
// Hot-Path Cost:
//   - Single-row / short OLTP queries pay ZERO `steady_clock::now()` syscalls
//     inside `OnBatchCheckpoint()` (clock sampling is amortized by
//     `kPollChunkStride = 16`, large batches `>= 512` rows, spills, or an
//     already-demoted worker observing `ShouldYieldFast() == true`).
//   - Off-pool callers (e.g. direct embedded `Session::Execute`) still perform
//     full tier demotion, `ReparentToOlap()`, and `SessionActivity` tier
//     updates without touching scheduler compute-token counters.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

#include "runtime/resource/cooperative_scheduler.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/observability/session_activity.hpp"

namespace rocksql {

// Fixed runtime classification thresholds for dynamic MLFQ workload demotion.
struct WorkloadDemotionThresholds {
  static constexpr uint64_t kL0ToL1CpuNs = 5'000'000ULL;     // 5 ms CPU
  static constexpr uint64_t kL0ToL1ScanRows = 4'096ULL;      // 4,096 rows
  static constexpr uint64_t kL1ToL2CpuNs = 25'000'000ULL;    // 25 ms CPU
  static constexpr uint64_t kL1ToL2ScanRows = 65'536ULL;     // 65,536 rows
  static constexpr uint64_t kYieldQuantumNs = 2'000'000ULL;  // 2 ms slice
  static constexpr uint32_t kPollChunkStride = 16u;          // clock stride
};

// Shared per-query runtime workload budget owned via `std::shared_ptr` by
// execution state and retained across streaming batches and parallel helpers.
class QueryExecutionBudget {
 public:
  QueryExecutionBudget(CooperativeScheduler* scheduler,
                       std::weak_ptr<QueryMemoryPool> query_memory_pool,
                       SessionActivity* activity,
                       WorkloadTier initial_tier = WorkloadTier::L0_OLTP,
                       const std::atomic<bool>* cancel_flag = nullptr) noexcept;

  QueryExecutionBudget(const QueryExecutionBudget&) = delete;
  QueryExecutionBudget& operator=(const QueryExecutionBudget&) = delete;
  QueryExecutionBudget(QueryExecutionBudget&&) = delete;
  QueryExecutionBudget& operator=(QueryExecutionBudget&&) = delete;

  [[nodiscard]] WorkloadTier tier() const noexcept {
    return tier_.load(std::memory_order_acquire);
  }

  // Returns `true` once demoted to `L1_INTERACTIVE` or `L2_OLAP`. Used by scan
  // operators to dynamically switch subsequent cold scans to `fill_cache=false`.
  [[nodiscard]] bool IsDemoted() const noexcept {
    return tier_.load(std::memory_order_acquire) >=
           WorkloadTier::L1_INTERACTIVE;
  }

  [[nodiscard]] uint64_t scanned_rows() const noexcept {
    return scanned_rows_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t cpu_ns() const noexcept {
    return cpu_ns_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] bool has_spilled() const noexcept {
    return spilled_.load(std::memory_order_relaxed);
  }

  // Hot-path operator/pipeline checkpoint. Accumulates `rows_delta`, amortizes
  // monotonic clock polling via `local_chunk_counter` and `local_last_clock_ns`,
  // applies monotonic tier demotions (reparenting memory & updating activity),
  // and cooperatively yields when demoted and `ShouldYieldFast()` is true.
  void OnBatchCheckpoint(uint64_t rows_delta, bool spilled_now,
                         int64_t* local_last_clock_ns,
                         uint32_t* local_chunk_counter);

  // Immediately marks the query as spilled and demotes straight to `L2_OLAP`
  // (reparenting memory if still `OLTP_SHIELDED`).
  void OnSpillTriggered() noexcept;

  // Cooperatively yields this worker's compute token if `tier >= L1_INTERACTIVE`,
  // `ShouldYieldFast(tier)` is true, and at least `kYieldQuantumNs` has elapsed
  // since the prior yield.
  void MaybeYield(int64_t now_ns);

 private:
  void EvaluateDemotion(uint64_t total_rows, uint64_t total_cpu_ns,
                        bool did_spill) noexcept;
  void ApplyDemotionSideEffects(WorkloadTier old_tier,
                                WorkloadTier new_tier) noexcept;

  CooperativeScheduler* scheduler_ = nullptr;
  std::weak_ptr<QueryMemoryPool> query_memory_pool_;
  SessionActivity* activity_ = nullptr;
  const std::atomic<bool>* cancel_flag_ = nullptr;

  int64_t created_ns_ = 0;

  std::atomic<WorkloadTier> tier_{WorkloadTier::L0_OLTP};
  std::atomic<uint64_t> scanned_rows_{0};
  std::atomic<uint64_t> cpu_ns_{0};
  std::atomic<bool> spilled_{false};
  std::atomic<int64_t> last_yield_ns_{0};

  // Serializes rare demotion publications to `SessionActivity::SetWorkloadTier`
  // so concurrent `L0->L1` and `L1->L2` transitions on sibling parallel workers
  // can never overwrite `workload_tier_` backward.
  std::mutex activity_tier_mu_;
};

}  // namespace rocksql
