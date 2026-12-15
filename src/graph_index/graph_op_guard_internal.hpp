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

#include <atomic>
#include <cstdint>
#include <string_view>

#include "common/base/status.hpp"
#include "common/obs/session_activity.hpp"
#include "graph_index/graph_types.hpp"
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

// Accounts `bytes` against `res` (`OperatorMemoryPool`), translating breaches
// into a descriptive `53200 OUT_OF_MEMORY` status.
[[nodiscard]] inline Status ReserveOrOom(TrackedReservation* res,
                                         uint64_t bytes,
                                         std::string_view op_name) {
  if (bytes == 0u || res == nullptr) {
    return Status::Ok();
  }

  Status st = res->TryAdd(bytes);
  if (!st.ok()) {
    return Status::Errorf(SqlState::OUT_OF_MEMORY,
                          "{}: memory budget exceeded while reserving {} bytes",
                          op_name, bytes);
  }
  return Status::Ok();
}

}  // namespace rocksql::graph_detail
