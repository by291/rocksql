#pragma once

// =============================================================================
// execution/olap_admission_gate.hpp — HTAP Analytical Concurrency Isolation
// =============================================================================
//
// Bounds the number of concurrent heavy analytical (OLAP) queries executing
// simultaneously across all sessions so at least half of `WorkerPool`'s core
// compute threads stay immediately available to low-latency OLTP traffic.
//
// Key Invariants:
//   1. Non-blocking WorkerPool Integration: waiters park inside
//      `ScopedBlockingWait` (strictly outside `mu_`, avoiding any lock nesting
//      with `WorkerPool::mu_`), immediately freeing compute slots for OLTP.
//   2. Bounded Waiter Queue: rejects excess burst beyond `max_queued_waiters_`
//      with PostgreSQL `53300` (`too_many_connections`) so an OLAP flood can
//      never exhaust `WorkerPool::max_threads_` and starve `Priority::NORMAL`
//      auto-commit OLTP.
//   3. Zero Self-Deadlock Re-Entrancy: tracks admission on BOTH
//      `ExecContext::olap_slot_acquired` (propagated across `ParallelExecutor`
//      helper workers and `bg_stages`) AND a `thread_local` depth counter so
//      nested `PipelineExecutor` / `Pipeline` calls (`subquery_executor`,
//      `dependent_join`, `cte`, `adaptive_join`) never re-acquire a second slot
//      even when `max_concurrent_ == 1`.
//   4. Streaming Burst Discipline: `OlapAdmissionGuard` is scoped strictly to
//      active execution bursts (`Execute()`, `ExecuteDependencies()`, and
//      active wire batch pulls) — NEVER stored across `PortalSuspended` idle
//      client think-time.
//   5. Cancellation Responsiveness: contended waiters wake in 10ms slices and
//      poll `exec_ctx->CheckCancelled()` so `statement_timeout` and
//      `CancelRequest` interrupt queued OLAP queries promptly.
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>

#include "common/blocking_wait_scope.hpp"
#include "common/status.hpp"
#include "execution/exec_context.hpp"

namespace rocksql {

class OlapAdmissionGate;

namespace detail {

// Per-thread nesting counter tracking whether the current OS thread already
// holds an `OlapAdmissionGate` slot (prevents nested pipeline re-entry from
// deadlocking even if a nested caller constructs a fresh `ExecContext`).
inline uint32_t& ThreadOlapSlotDepth() noexcept {
  thread_local uint32_t depth = 0;
  return depth;
}

}  // namespace detail

// Move-only RAII slot handle returned by `OlapAdmissionGate::Acquire()`.
class OlapAdmissionGuard {
 public:
  OlapAdmissionGuard() noexcept = default;
  ~OlapAdmissionGuard() noexcept { Release(); }

  OlapAdmissionGuard(const OlapAdmissionGuard&) = delete;
  OlapAdmissionGuard& operator=(const OlapAdmissionGuard&) = delete;

  OlapAdmissionGuard(OlapAdmissionGuard&& other) noexcept
      : gate_(std::exchange(other.gate_, nullptr)),
        weak_exec_ctx_(std::move(other.weak_exec_ctx_)),
        raw_exec_ctx_(std::exchange(other.raw_exec_ctx_, nullptr)),
        prev_ctx_acquired_(std::exchange(other.prev_ctx_acquired_, false)) {
    other.weak_exec_ctx_.reset();
  }

  OlapAdmissionGuard& operator=(OlapAdmissionGuard&& other) noexcept {
    if (this != &other) {
      Release();
      gate_ = std::exchange(other.gate_, nullptr);
      weak_exec_ctx_ = std::move(other.weak_exec_ctx_);
      other.weak_exec_ctx_.reset();
      raw_exec_ctx_ = std::exchange(other.raw_exec_ctx_, nullptr);
      prev_ctx_acquired_ = std::exchange(other.prev_ctx_acquired_, false);
    }
    return *this;
  }

  [[nodiscard]] bool holds_slot() const noexcept { return gate_ != nullptr; }

  void Release() noexcept;

 private:
  friend class OlapAdmissionGate;

  // When `weak_exec_ctx` is non-empty, `Release()` locks the `weak_ptr` before
  // touching `olap_slot_acquired` so destroying `PipelineExecutor` early can
  // never cause a heap-use-after-free. `raw_exec_ctx_` is used ONLY for
  // callers with a stack-allocated `ExecContext` (e.g., unit tests).
  OlapAdmissionGuard(OlapAdmissionGate* gate, ExecContext* exec_ctx,
                     std::weak_ptr<ExecContext> weak_exec_ctx) noexcept
      : gate_(gate),
        weak_exec_ctx_(std::move(weak_exec_ctx)),
        raw_exec_ctx_(weak_exec_ctx_.expired() ? exec_ctx : nullptr) {
    if (gate_ != nullptr) {
      ++detail::ThreadOlapSlotDepth();
      if (exec_ctx != nullptr) {
        prev_ctx_acquired_ = exec_ctx->state.olap_slot_acquired;
        exec_ctx->state.olap_slot_acquired = true;
      }
    }
  }

  OlapAdmissionGate* gate_ = nullptr;
  std::weak_ptr<ExecContext> weak_exec_ctx_;
  ExecContext* raw_exec_ctx_ = nullptr;
  bool prev_ctx_acquired_ = false;
};

// Instance-wide analytical concurrency gate owned by `Database`.
class OlapAdmissionGate {
 public:
  explicit OlapAdmissionGate(uint32_t max_concurrent,
                             uint32_t max_queued_waiters = 16) noexcept
      : max_concurrent_(std::max<uint32_t>(1u, max_concurrent)),
        max_queued_waiters_(std::max<uint32_t>(1u, max_queued_waiters)) {}

  OlapAdmissionGate(const OlapAdmissionGate&) = delete;
  OlapAdmissionGate& operator=(const OlapAdmissionGate&) = delete;

  // Preferred lifetime-safe overload for `PipelineExecutor`-owned contexts:
  // stores a `std::weak_ptr<ExecContext>` in the returned `OlapAdmissionGuard`
  // so `Release()` can never write to a destroyed `ExecContext`.
  [[nodiscard]] Result<OlapAdmissionGuard> Acquire(
      const std::shared_ptr<ExecContext>& exec_ctx) {
    return AcquireImpl(exec_ctx.get(), std::weak_ptr<ExecContext>(exec_ctx));
  }

  // Raw-pointer overload for stack-allocated `ExecContext` objects (callers
  // must ensure `*exec_ctx` outlives the returned `OlapAdmissionGuard`).
  [[nodiscard]] Result<OlapAdmissionGuard> Acquire(ExecContext* exec_ctx) {
    return AcquireImpl(exec_ctx, std::weak_ptr<ExecContext>{});
  }

 private:
  [[nodiscard]] Result<OlapAdmissionGuard> AcquireImpl(
      ExecContext* exec_ctx, std::weak_ptr<ExecContext> weak_exec_ctx) {
    // Re-entrancy fast path (zero lock, zero atomic): nested subqueries, CTEs,
    // `DependentJoin`, `AdaptiveJoin`, and `bg_stages` inherit the outer
    // query's slot instead of competing for a second one.
    if ((exec_ctx != nullptr && exec_ctx->state.olap_slot_acquired) ||
        detail::ThreadOlapSlotDepth() > 0) {
      return OlapAdmissionGuard{};
    }

    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    std::unique_lock<std::mutex> lk(mu_);
    if (active_ < max_concurrent_) {
      ++active_;
      active_atomic_.store(active_, std::memory_order_relaxed);
      total_admitted_.fetch_add(1, std::memory_order_relaxed);
      return OlapAdmissionGuard(this, exec_ctx, std::move(weak_exec_ctx));
    }

    // Enforce bounded waiter queue so queued OLAP bursts cannot exhaust
    // `WorkerPool::max_threads_` and starve `Priority::NORMAL` OLTP requests.
    if (waiting_ >= max_queued_waiters_) {
      total_rejected_.fetch_add(1, std::memory_order_relaxed);
      return Status::Error(
          SqlState::TOO_MANY_CONNECTIONS,
          "too many concurrent analytical queries queued; retry later");
    }

    ++waiting_;
    waiting_atomic_.store(waiting_, std::memory_order_relaxed);
    total_waited_.fetch_add(1, std::memory_order_relaxed);

    // Release `mu_` strictly BEFORE entering `ScopedBlockingWait` so
    // `WorkerPool::mu_` NEVER nests inside `OlapAdmissionGate::mu_`.
    lk.unlock();
    Status wait_err = Status::Ok();
    bool acquired = false;
    {
      ScopedBlockingWait blocking_wait;
      lk.lock();
      while (active_ >= max_concurrent_) {
        if (exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            wait_err = std::move(st);
            break;
          }
        }
        (void)cv_.wait_for(lk, std::chrono::milliseconds(10),
                           [&]() { return active_ < max_concurrent_; });
      }

      --waiting_;
      waiting_atomic_.store(waiting_, std::memory_order_relaxed);
      if (wait_err.ok()) {
        ++active_;
        active_atomic_.store(active_, std::memory_order_relaxed);
        total_admitted_.fetch_add(1, std::memory_order_relaxed);
        acquired = true;
      }
      lk.unlock();
    }

    if (!acquired) {
      return wait_err;
    }
    return OlapAdmissionGuard(this, exec_ctx, std::move(weak_exec_ctx));
  }

 public:

  // Computes a fair per-query intra-query worker cap so multiple concurrent
  // OLAP queries partition `ParallelExecutor` helper threads proportionally
  // instead of oversubscribing CPU cores alongside OLTP.
  [[nodiscard]] uint32_t RecommendedWorkerCap(
      uint32_t pool_threads) const noexcept {
    const uint32_t eff_pool = std::max<uint32_t>(1u, pool_threads);
    const uint32_t active = std::max<uint32_t>(
        1u, active_atomic_.load(std::memory_order_relaxed));
    return std::max<uint32_t>(1u, eff_pool / active);
  }

  [[nodiscard]] uint32_t max_concurrent() const noexcept {
    return max_concurrent_;
  }
  [[nodiscard]] uint32_t max_queued_waiters() const noexcept {
    return max_queued_waiters_;
  }
  [[nodiscard]] uint32_t active_count() const noexcept {
    return active_atomic_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint32_t waiting_count() const noexcept {
    return waiting_atomic_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t total_admitted() const noexcept {
    return total_admitted_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t total_waited() const noexcept {
    return total_waited_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t total_rejected() const noexcept {
    return total_rejected_.load(std::memory_order_relaxed);
  }

 private:
  friend class OlapAdmissionGuard;

  void ReleaseSlot() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (active_ > 0) {
        --active_;
      }
      active_atomic_.store(active_, std::memory_order_relaxed);
    }
    cv_.notify_one();
  }

  const uint32_t max_concurrent_;
  const uint32_t max_queued_waiters_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  uint32_t active_ = 0;
  uint32_t waiting_ = 0;

  std::atomic<uint32_t> active_atomic_{0};
  std::atomic<uint32_t> waiting_atomic_{0};
  std::atomic<uint64_t> total_admitted_{0};
  std::atomic<uint64_t> total_waited_{0};
  std::atomic<uint64_t> total_rejected_{0};
};

inline void OlapAdmissionGuard::Release() noexcept {
  if (gate_ == nullptr) {
    return;
  }

  // Restore `olap_slot_acquired` only while the target `ExecContext` is still
  // alive. Production `PipelineExecutor` callers bind `weak_exec_ctx_` so early
  // stream teardown cannot write into freed memory.
  if (auto owned_ctx = weak_exec_ctx_.lock()) {
    owned_ctx->state.olap_slot_acquired = prev_ctx_acquired_;
  } else if (raw_exec_ctx_ != nullptr) {
    raw_exec_ctx_->state.olap_slot_acquired = prev_ctx_acquired_;
  }
  weak_exec_ctx_.reset();
  raw_exec_ctx_ = nullptr;

  uint32_t& depth = detail::ThreadOlapSlotDepth();
  if (depth > 0) {
    --depth;
  }

  OlapAdmissionGate* gate = std::exchange(gate_, nullptr);
  gate->ReleaseSlot();
}

}  // namespace rocksql
