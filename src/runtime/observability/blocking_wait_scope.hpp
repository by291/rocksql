#pragma once

// =============================================================================
// runtime/observability/blocking_wait_scope.hpp — Zero-Dependency Blocking Wait Hooks
// =============================================================================
//
// Provides a strictly unidirectional, zero-dependency signaling bridge between
// blocking engine wait sites (`SessionActivity`, `LockManager`, `SsiManager`,
// `TxnManager`, `CooperativeScheduler::RunParallel`) and `CooperativeScheduler`
// worker threads (covering both session tasks and parallel helper morsels
// uniformly):
//   - Layering invariant: depends ONLY on the C++ standard library (zero
//     Asio, RocksDB, `txn/`, or `server/` includes) so `runtime/` and `txn/`
//     never depend upward on `server/`.
//   - Non-pool fast path: embedded callers, unit tests without installed hooks,
//     and the Asio I/O thread leave the `thread_local` `on_enter` pointer
//     `nullptr` and pay only a single branch-predicted check with zero atomics
//     or mutex acquisitions.
//   - Re-entrancy: nested `ScopedBlockingWait` scopes on the same OS thread
//     maintain a `thread_local` depth counter so only the outermost `0 -> 1`
//     transition calls `on_enter` and the matching `1 -> 0` transition calls
//     `on_exit`.
// =============================================================================

namespace rocksql {

// Per-thread callback table installed by `CooperativeScheduler` on each worker
// OS thread. Kept POD with raw function pointers + opaque `void* ctx` so
// `thread_local` storage stays trivial, lock-free, and zero-overhead when
// `on_enter == nullptr`.
//
// Lock-Ordering Contract:
//   `on_enter` and `on_exit` MAY execute while a caller holds an engine wait
//   mutex (`LockManager::State::mu`, `SsiManager::State::mu`,
//   `SessionActivity::mu_`). Therefore `on_exit` MUST be strictly non-blocking
//   (never parking on any scheduler condition variable while a caller wait
//   mutex may be held).
struct BlockingWaitHooks {
  void (*on_enter)(void* ctx) noexcept = nullptr;
  void (*on_exit)(void* ctx) noexcept = nullptr;
  void* ctx = nullptr;
};

// RAII installer invoked once at the top of each `CooperativeScheduler` worker
// thread's main loop (and in test harnesses). Restores the prior thread-local
// hooks on exit so nested test scopes remain completely hermetic.
class ScopedBlockingWaitHooks {
 public:
  explicit ScopedBlockingWaitHooks(BlockingWaitHooks hooks) noexcept;
  ~ScopedBlockingWaitHooks();

  ScopedBlockingWaitHooks(const ScopedBlockingWaitHooks&) = delete;
  ScopedBlockingWaitHooks& operator=(const ScopedBlockingWaitHooks&) = delete;
  ScopedBlockingWaitHooks(ScopedBlockingWaitHooks&&) = delete;
  ScopedBlockingWaitHooks& operator=(ScopedBlockingWaitHooks&&) = delete;

 private:
  BlockingWaitHooks prev_{};
};

// RAII guard placed strictly around sleeping `cv.wait` / `cv.wait_until`
// calls in `SessionActivity`, `LockManager`, and `SsiManager`
// (never around uncontended fast paths or zero-duration sleeps).
//
// Tracks re-entrant nesting via a `thread_local uint32_t` depth counter so
// nested engine waits never double-count blocked scheduler capacity. Outside a
// `CooperativeScheduler` worker (when `on_enter == nullptr`),
// construction/destruction is a pure branch-predicted no-op.
class ScopedBlockingWait {
 public:
  ScopedBlockingWait() noexcept;
  ~ScopedBlockingWait();

  ScopedBlockingWait(const ScopedBlockingWait&) = delete;
  ScopedBlockingWait& operator=(const ScopedBlockingWait&) = delete;
  ScopedBlockingWait(ScopedBlockingWait&&) = delete;
  ScopedBlockingWait& operator=(ScopedBlockingWait&&) = delete;

 private:
  bool active_ = false;
};

}  // namespace rocksql
