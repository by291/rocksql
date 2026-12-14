// =============================================================================
// runtime/workload_budget.cpp — Runtime MLFQ Demotion & Cooperative Yield Budget
// =============================================================================
//
// Implements `rocksql::QueryExecutionBudget` monotonic `L0 -> L1 -> L2`
// runtime demotion, atomic `QueryMemoryPool::ReparentToOlap()` triggering,
// `SessionActivity::SetWorkloadTier()` publication, and `2ms` cooperative
// yielding.
// =============================================================================

#include "runtime/workload_budget.hpp"

#include "common/obs/logging.hpp"

#include <utility>

namespace rocksql {

static_assert(WorkloadDemotionThresholds::kPollChunkStride > 0u &&
                  (WorkloadDemotionThresholds::kPollChunkStride &
                   (WorkloadDemotionThresholds::kPollChunkStride - 1u)) == 0u,
              "kPollChunkStride must be a non-zero power of two");

QueryExecutionBudget::QueryExecutionBudget(
    CooperativeScheduler* scheduler,
    std::weak_ptr<QueryMemoryPool> query_memory_pool, SessionActivity* activity,
    WorkloadTier initial_tier, const std::atomic<bool>* cancel_flag) noexcept
    : scheduler_(scheduler),
      query_memory_pool_(std::move(query_memory_pool)),
      activity_(activity),
      cancel_flag_(cancel_flag),
      created_ns_(NowSteadyNs()),
      tier_(initial_tier) {
  if (activity_ != nullptr) {
    activity_->SetWorkloadTier(WorkloadTierName(initial_tier));
  }
}

void QueryExecutionBudget::OnBatchCheckpoint(uint64_t rows_delta,
                                             bool spilled_now,
                                             int64_t* local_last_clock_ns,
                                             uint32_t* local_chunk_counter) {
  const uint64_t total_rows =
      (rows_delta > 0)
          ? (scanned_rows_.fetch_add(rows_delta, std::memory_order_relaxed) +
             rows_delta)
          : scanned_rows_.load(std::memory_order_relaxed);

  uint32_t chunk_idx = 0;
  if (local_chunk_counter != nullptr) {
    chunk_idx = ++(*local_chunk_counter);
  }

  WorkloadTier cur_tier = tier_.load(std::memory_order_acquire);

  // Sync sibling parallel workers' thread-local scheduler tier whenever
  // another worker sharing this budget already demoted `tier_`, BEFORE probing
  // `ShouldYieldFast()` so core caps (`olap_max_cores`, `interactive_max_cores`)
  // reflect all active siblings accurately.
  if (cur_tier >= WorkloadTier::L1_INTERACTIVE && scheduler_ != nullptr) {
    scheduler_->SyncCurrentThreadTier(cur_tier);
  }

  bool did_spill = spilled_now || spilled_.load(std::memory_order_relaxed);
  if (spilled_now) {
    spilled_.store(true, std::memory_order_relaxed);
  } else if (!did_spill && cur_tier < WorkloadTier::L2_OLAP) {
    if (auto qpool = query_memory_pool_.lock();
        qpool != nullptr && qpool->HasSpilled()) {
      did_spill = true;
      spilled_.store(true, std::memory_order_relaxed);
    }
  }

  // Amortize `steady_clock::now()` syscalls so 1-row / short OLTP queries pay
  // zero clock overhead inside `OnBatchCheckpoint()`.
  constexpr uint32_t kStrideMask =
      WorkloadDemotionThresholds::kPollChunkStride - 1u;
  const bool yield_hint =
      (cur_tier >= WorkloadTier::L1_INTERACTIVE && scheduler_ != nullptr &&
       scheduler_->ShouldYieldFast(cur_tier));
  const bool should_poll_clock = ((chunk_idx & kStrideMask) == 0u) ||
                                 (rows_delta >= 512u) || did_spill ||
                                 yield_hint;

  uint64_t total_cpu_ns = cpu_ns_.load(std::memory_order_relaxed);
  int64_t sampled_now_ns = 0;

  if (should_poll_clock) {
    sampled_now_ns = NowSteadyNs();
    const int64_t prev_ns =
        (local_last_clock_ns != nullptr && *local_last_clock_ns > 0)
            ? *local_last_clock_ns
            : created_ns_;
    if (sampled_now_ns > prev_ns) {
      const uint64_t delta_ns = static_cast<uint64_t>(sampled_now_ns - prev_ns);
      total_cpu_ns =
          cpu_ns_.fetch_add(delta_ns, std::memory_order_relaxed) + delta_ns;
    }
    if (local_last_clock_ns != nullptr) {
      *local_last_clock_ns = sampled_now_ns;
    }
  }

  EvaluateDemotion(total_rows, total_cpu_ns, did_spill);

  cur_tier = tier_.load(std::memory_order_acquire);
  if (cur_tier >= WorkloadTier::L1_INTERACTIVE && scheduler_ != nullptr) {
    scheduler_->SyncCurrentThreadTier(cur_tier);
    if (scheduler_->ShouldYieldFast(cur_tier)) {
      const int64_t yield_now_ns =
          (sampled_now_ns != 0) ? sampled_now_ns : NowSteadyNs();
      MaybeYield(yield_now_ns);
      if (local_last_clock_ns != nullptr) {
        // Refresh local clock after yielding so parked wait time is never
        // billed to cumulative query CPU time.
        *local_last_clock_ns = NowSteadyNs();
      }
    }
  }
}

void QueryExecutionBudget::OnSpillTriggered() noexcept {
  spilled_.store(true, std::memory_order_relaxed);
  if (auto qpool = query_memory_pool_.lock(); qpool != nullptr) {
    qpool->MarkSpilled();
  }

  EvaluateDemotion(scanned_rows_.load(std::memory_order_relaxed),
                   cpu_ns_.load(std::memory_order_relaxed),
                   /*did_spill=*/true);
}

void QueryExecutionBudget::MaybeYield(int64_t now_ns) {
  const WorkloadTier cur = tier_.load(std::memory_order_acquire);
  if (cur < WorkloadTier::L1_INTERACTIVE || scheduler_ == nullptr) {
    return;
  }

  scheduler_->SyncCurrentThreadTier(cur);

  if (!scheduler_->ShouldYieldFast(cur)) {
    return;
  }

  // Enforce the `2ms` quantum slice for `L0` preemption, but never defer
  // yielding when this worker's tier or total compute actively breaches its
  // hard core cap (e.g., sibling parallel workers demoting concurrently).
  if (!scheduler_->IsOverCoreCapFast(cur)) {
    const int64_t last_yield = last_yield_ns_.load(std::memory_order_relaxed);
    if (last_yield != 0 && now_ns > last_yield &&
        static_cast<uint64_t>(now_ns - last_yield) <
            WorkloadDemotionThresholds::kYieldQuantumNs) {
      return;
    }
  }

  scheduler_->YieldIfHigherPriorityWaiting(cur, activity_, cancel_flag_);
  last_yield_ns_.store(NowSteadyNs(), std::memory_order_relaxed);
}

void QueryExecutionBudget::EvaluateDemotion(uint64_t total_rows,
                                            uint64_t total_cpu_ns,
                                            bool did_spill) noexcept {
  WorkloadTier cur = tier_.load(std::memory_order_acquire);

  if (cur == WorkloadTier::L0_OLTP) {
    if (did_spill ||
        total_rows >= WorkloadDemotionThresholds::kL0ToL1ScanRows ||
        total_cpu_ns >= WorkloadDemotionThresholds::kL0ToL1CpuNs) {
      const WorkloadTier target =
          (did_spill ||
           total_rows >= WorkloadDemotionThresholds::kL1ToL2ScanRows ||
           total_cpu_ns >= WorkloadDemotionThresholds::kL1ToL2CpuNs)
              ? WorkloadTier::L2_OLAP
              : WorkloadTier::L1_INTERACTIVE;

      if (tier_.compare_exchange_strong(cur, target, std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        ApplyDemotionSideEffects(WorkloadTier::L0_OLTP, target);
        cur = target;
      }
    }
  }

  if (cur == WorkloadTier::L1_INTERACTIVE) {
    if (did_spill ||
        total_rows >= WorkloadDemotionThresholds::kL1ToL2ScanRows ||
        total_cpu_ns >= WorkloadDemotionThresholds::kL1ToL2CpuNs) {
      if (tier_.compare_exchange_strong(cur, WorkloadTier::L2_OLAP,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        ApplyDemotionSideEffects(WorkloadTier::L1_INTERACTIVE,
                                 WorkloadTier::L2_OLAP);
      }
    }
  }
}

void QueryExecutionBudget::ApplyDemotionSideEffects(
    WorkloadTier old_tier, WorkloadTier new_tier) noexcept {
  // Reparent query memory from `OLTP_SHIELDED` to `STANDARD` immediately on
  // leaving `L0_OLTP` so OLTP shield headroom is restored atomically.
  if (old_tier < WorkloadTier::L1_INTERACTIVE &&
      new_tier >= WorkloadTier::L1_INTERACTIVE) {
    if (auto qpool = query_memory_pool_.lock(); qpool != nullptr) {
      qpool->ReparentToOlap();
    }
  }

  if (activity_ != nullptr) {
    // Serialize publication and re-read `tier_` so concurrent `L0->L1` and
    // `L1->L2` transitions on sibling parallel workers can never overwrite
    // `SessionActivity::workload_tier_` backward.
    std::lock_guard<std::mutex> lk(activity_tier_mu_);
    const WorkloadTier latest = tier_.load(std::memory_order_acquire);
    activity_->SetWorkloadTier(WorkloadTierName(latest));
  }

  const WorkloadTier latest_tier = tier_.load(std::memory_order_acquire);
  ScopedLogContext::SetWorkloadTier(WorkloadTierName(latest_tier));

  if (scheduler_ != nullptr) {
    scheduler_->OnThreadTierDemoted(old_tier, new_tier);
  }
}

}  // namespace rocksql
