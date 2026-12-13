#pragma once

// =============================================================================
// common/base/scope_exit.hpp — Generic RAII Scope Exit Guard
// =============================================================================
//
// Executes an arbitrary callable unconditionally when the enclosing scope
// exits (normal return, early error return, or exception unwind), unless
// explicitly disarmed via `Dismiss()`.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <utility>

namespace rocksql {

template <typename Fn>
class ScopeExit {
 public:
  explicit ScopeExit(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>)
      : fn_(std::move(fn)) {}

  ~ScopeExit() {
    if (active_) {
      fn_();
    }
  }

  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;
  ScopeExit(ScopeExit&&) = delete;
  ScopeExit& operator=(ScopeExit&&) = delete;

  // Disarms the guard so `fn_` will NOT execute on scope exit.
  void Dismiss() noexcept { active_ = false; }

 private:
  Fn fn_;
  bool active_ = true;
};

template <typename Fn>
ScopeExit(Fn) -> ScopeExit<Fn>;

}  // namespace rocksql
