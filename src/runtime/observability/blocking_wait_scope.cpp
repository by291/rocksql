// =============================================================================
// runtime/observability/blocking_wait_scope.cpp — Thread-Local Blocking Wait Hook State
// =============================================================================
//
// Houses the per-thread `BlockingWaitHooks` table and re-entrant nesting depth
// counter strictly inside this translation unit so `common/`, `txn/`, and
// embedded callers never depend on `server/` or Asio.
// =============================================================================

#include "runtime/observability/blocking_wait_scope.hpp"

#include <cstdint>

namespace rocksql {
namespace {

// Per-thread active callback table (`on_enter == nullptr` on non-pool threads).
thread_local BlockingWaitHooks tls_hooks{};

// Per-thread nesting depth across active `ScopedBlockingWait` guards.
// Only `0 -> 1` invokes `on_enter` and only `1 -> 0` invokes `on_exit` so
// nested blocking calls cannot over-report blocked threads to
// `CooperativeScheduler`.
thread_local uint32_t tls_depth = 0;

}  // namespace

ScopedBlockingWaitHooks::ScopedBlockingWaitHooks(
    BlockingWaitHooks hooks) noexcept
    : prev_(tls_hooks) {
  tls_hooks = hooks;
}

ScopedBlockingWaitHooks::~ScopedBlockingWaitHooks() {
  tls_hooks = prev_;
}

ScopedBlockingWait::ScopedBlockingWait() noexcept {
  // Single branch-predicted fast path: non-pool threads leave
  // `tls_hooks.on_enter == nullptr` and return immediately without touching any
  // atomic variable or mutex.
  if (tls_hooks.on_enter == nullptr) {
    return;
  }

  active_ = true;
  if (tls_depth++ == 0) {
    tls_hooks.on_enter(tls_hooks.ctx);
  }
}

ScopedBlockingWait::~ScopedBlockingWait() {
  if (!active_) {
    return;
  }

  // Only the outermost `1 -> 0` exit invokes `on_exit`, balancing the outermost
  // `0 -> 1` `on_enter`.
  if (--tls_depth == 0 && tls_hooks.on_exit != nullptr) {
    tls_hooks.on_exit(tls_hooks.ctx);
  }
}

}  // namespace rocksql
