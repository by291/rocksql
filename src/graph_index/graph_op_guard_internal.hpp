#pragma once

// =============================================================================
// graph_index/graph_op_guard_internal.hpp — Shared Cooperative Graph Op Guard
// =============================================================================
//
// Private internal header shared strictly between `graph_traversal.cpp` and
// `graph_analytics.cpp`. Unifies amortized cancellation (`cancel_flag` +
// `SessionActivity::CheckCancelled()` for both `pg_cancel_backend()` and
// deadline-based `statement_timeout`), MLFQ cooperative yielding
// (`QueryExecutionBudget::OnBatchCheckpoint()`), and `OperatorMemoryPool`
// reservation (`ReserveOrOom`) so all 10 graph operations obey identical
// resource-governance and cancellation contracts with zero duplicated logic.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/`, `runtime/`, and `graph_index/graph_types.hpp`.
// =============================================================================

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/type.hpp"
#include "graph_index/graph_types.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/workload_budget.hpp"

namespace rocksql::graph_detail {

inline constexpr uint64_t kCoopCheckStride = 4096u;

// Amortized cooperative cancellation and MLFQ yielding helper shared by all
// graph traversal and analytics algorithms.
struct GraphOpGuard {
  const GraphExecContext& ctx;
  uint64_t ops_since_check = 0;
  int64_t last_clock_ns = 0;
  uint32_t chunk_counter = 0;

  explicit GraphOpGuard(const GraphExecContext& exec_ctx) noexcept
      : ctx(exec_ctx) {}

  // Checks both explicit `cancel_flag` and `SessionActivity` cancellation /
  // `statement_timeout` immediately (called at algorithm entry).
  [[nodiscard]] Status CheckImmediate() const {
    if (ctx.cancel_flag != nullptr &&
        ctx.cancel_flag->load(std::memory_order_relaxed)) {
      return Status::Error(SqlState::QUERY_CANCELED,
                           "graph query execution canceled");
    }
    if (ctx.activity != nullptr) {
      if (Status st = ctx.activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  // Amortized per-step checkpoint (`kCoopCheckStride` stride) polling
  // cancellation/timeout and yielding to higher-priority OLTP work via MLFQ.
  [[nodiscard]] Status Step(uint64_t delta = 1u) {
    ops_since_check += delta;
    if (ops_since_check < kCoopCheckStride) {
      return Status::Ok();
    }

    const uint64_t batch = ops_since_check;
    ops_since_check = 0;
    if (Status st = CheckImmediate(); !st.ok()) {
      return st;
    }

    if (ctx.budget != nullptr) {
      ctx.budget->OnBatchCheckpoint(batch, /*spilled_now=*/false,
                                    &last_clock_ns, &chunk_counter);
    }
    return Status::Ok();
  }
};

// Batches small per-vertex / per-edge memory reservations locally before
// committing them to `OperatorMemoryPool` via `TrackedReservation::TryAdd()`,
// eliminating per-step mutex contention on `op_mu_` while still enforcing
// strict `work_mem` OOM (`53200`) on tight budgets.
//
// Flush threshold adapts to `pool->work_mem_bytes()`:
//   - Normal budgets (`work_mem >= 256 KiB` or unlimited `0`): 32 KiB batches.
//   - Tight budgets (`work_mem < 256 KiB`): `min(work_mem, max(512 B,
//     work_mem / 8))` so tight-cap queries fail fast without overshooting.
class BufferedGraphReservation {
 public:
  static constexpr uint64_t kDefaultBatchBytes = 32ULL * 1024ULL;
  static constexpr uint64_t kMinAdaptiveBatchBytes = 512ULL;

  explicit BufferedGraphReservation(OperatorMemoryPool* pool) noexcept
      : pool_(pool),
        res_(pool),
        flush_threshold_(ComputeFlushThreshold(pool)) {}

  BufferedGraphReservation(const BufferedGraphReservation&) = delete;
  BufferedGraphReservation& operator=(const BufferedGraphReservation&) = delete;

  // Buffers `bytes` locally and flushes to `OperatorMemoryPool` once the
  // pending watermark reaches `flush_threshold_`.
  [[nodiscard]] Status Reserve(uint64_t bytes, std::string_view op_name) {
    if (pool_ == nullptr || bytes == 0u) {
      return Status::Ok();
    }

    if (bytes > std::numeric_limits<uint64_t>::max() - pending_bytes_) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "{}: memory reservation overflow while reserving {} bytes", op_name,
          bytes);
    }

    pending_bytes_ += bytes;
    if (pending_bytes_ < flush_threshold_) {
      return Status::Ok();
    }
    return Flush(op_name);
  }

  // Commits any remaining buffered bytes to `OperatorMemoryPool` immediately
  // (invoked before materializing large output vectors so final memory usage
  // never escapes `work_mem`).
  [[nodiscard]] Status Flush(std::string_view op_name) {
    if (pool_ == nullptr || pending_bytes_ == 0u) {
      pending_bytes_ = 0u;
      return Status::Ok();
    }

    const uint64_t batch = pending_bytes_;
    pending_bytes_ = 0u;
    Status st = res_.TryAdd(batch);
    if (!st.ok()) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "{}: memory budget exceeded while reserving {} bytes", op_name,
          batch);
    }
    return Status::Ok();
  }

 private:
  [[nodiscard]] static uint64_t ComputeFlushThreshold(
      const OperatorMemoryPool* pool) noexcept {
    if (pool == nullptr) {
      return kDefaultBatchBytes;
    }

    uint64_t cap = pool->WorkMemBytes();
    const uint64_t root_cap =
        (pool->Root() != nullptr) ? pool->Root()->MaxQueryMemoryBytes() : 0u;
    if (cap == 0u) {
      cap = root_cap;
    } else if (root_cap > 0u) {
      cap = std::min(cap, root_cap);
    }
    if (cap == 0u) {
      return kDefaultBatchBytes;
    }

    const uint64_t eighth =
        std::max<uint64_t>(kMinAdaptiveBatchBytes, cap / 8u);
    return std::min<uint64_t>(kDefaultBatchBytes,
                              std::min<uint64_t>(cap, eighth));
  }

  OperatorMemoryPool* pool_ = nullptr;
  TrackedReservation res_;
  uint64_t flush_threshold_ = kDefaultBatchBytes;
  uint64_t pending_bytes_ = 0u;
};

// Resolves the effective intra-algorithm worker count for clean-segment whole-
// graph analytics, strictly respecting `CooperativeScheduler::InParallelWorker`
// (zero nested fanout deadlock), `IsStopping()`, `parallel_min_edges`, session
// `max_parallel_workers`, and scheduler `olap_max_cores` caps.
[[nodiscard]] inline uint32_t ResolveGraphParallelWorkers(
    const GraphExecContext& ctx, uint64_t work_edges) noexcept {
  if (ctx.scheduler == nullptr || ctx.max_parallel_workers <= 1u ||
      work_edges < ctx.parallel_min_edges ||
      CooperativeScheduler::InParallelWorker() || ctx.scheduler->IsStopping()) {
    return 1u;
  }

  const WorkloadTier tier =
      (ctx.budget != nullptr) ? ctx.budget->tier() : WorkloadTier::L0_OLTP;
  return ctx.scheduler->RecommendedParallelWorkers(tier,
                                                   ctx.max_parallel_workers);
}

// Partitions vertices `[0, num_nodes)` into `workers` contiguous, disjoint
// slices `[bounds[w], bounds[w + 1])` balanced by CSR/CSC edge count in
// O(W log V) time so power-law hubs stay load-balanced with zero false sharing
// inside each worker's vertex range.
[[nodiscard]] inline std::vector<size_t> BuildEdgeBalancedRanges(
    std::span<const uint64_t> offsets, size_t num_nodes, uint32_t workers) {
  const uint32_t eff_workers = std::max<uint32_t>(1u, workers);
  std::vector<size_t> bounds(static_cast<size_t>(eff_workers) + 1u, 0u);
  bounds[eff_workers] = num_nodes;

  if (num_nodes == 0u || eff_workers <= 1u) {
    return bounds;
  }

  const uint64_t total_edges =
      (offsets.size() > num_nodes) ? offsets[num_nodes] : 0u;
  if (total_edges == 0u) {
    for (uint32_t w = 1u; w < eff_workers; ++w) {
      bounds[w] = (num_nodes * w) / eff_workers;
    }
    return bounds;
  }

  const auto begin_it = offsets.begin();
  const auto end_it = offsets.begin() + static_cast<std::ptrdiff_t>(num_nodes);
  for (uint32_t w = 1u; w < eff_workers; ++w) {
    const uint64_t target = static_cast<uint64_t>(
        (static_cast<UInt128>(total_edges) * w) / eff_workers);
    const auto it = std::lower_bound(begin_it, end_it, target);
    bounds[w] = static_cast<size_t>(it - begin_it);
  }
  return bounds;
}

}  // namespace rocksql::graph_detail
